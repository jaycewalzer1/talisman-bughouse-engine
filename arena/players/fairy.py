"""Fairy-Stockfish bughouse over CECP (XBoard) as an arena opponent: the external floor (audit eval 9, D3 item 4).

Binary: ``third_party/Fairy-Stockfish/src/stockfish`` (``make -C third_party/Fairy-Stockfish/src build
ARCH=apple-silicon``; NOTES.md). One process per seat: Fairy plays one board and talks to its partner with
``tellics ptell <word>``, as on FICS. Probed 2026-11-17 on this build (Fairy-Stockfish 181026):

* Handshake ``xboard`` / ``protover 2`` (features, ``done=1``), ``variant bughouse``, ``easy`` (no pondering),
  ``partner fairy`` (so it ptells in its engine dialect and does not chat), ``cores 1``.
* Each decision: ``new`` (clears the hash and the partner state, so nothing carries over between searches; the
  partner state we know is re-sent below), ``variant bughouse``, ``force``, ``setboard <bracket FEN>`` (the
  arena's FEN, holdings in ``[...]``), ``level 0 <base min> 0``, ``time``/``otim`` (our and our opponent's clocks,
  centiseconds), ``ptell time``/``ptell otim`` (the partner's and the partner's opponent's clocks, which Fairy's
  sitting rules compare), ``ptell dead``/``ptell fast`` when the partner told us so, then ``go`` -> ``move <m>``.
  Thinking lines are ``depth score time(cs) nodes seldepth nps tbhits <tab> pv``.
* Time: Fairy's own time manager on wall time, or a fixed ``move_s`` per move (``st``; Fairy then has no clock
  limit, so its clock-comparing sit rules see zero clocks of its own) charged as exactly ``move_s`` (``charge="move"``). The charged think time is the engine's wall time for the search
  (``charge="wall"``, default) or ``nodes x ms_per_node`` (``charge="nodes"``, a fixed cost model). Fairy's
  ``nodestime`` option (nodes as time) was tried and stops after a few hundred nodes on this build, so it is not used.
* Spec v8 3.2, ``charge="pace"`` with ``pace_k``: equal maximum think time per move on real clocks. Fairy gets its
  real clocks (as with ``charge="wall"``) and ``go``; if no move has come ``T = own clock / pace_k`` wall-ms after
  ``go``, the wrapper sends ``?`` (move now; measured ~30 ms to answer on the M4 Max) and charges ``min(wall, T)``.
  Fairy may move sooner when its own time manager wants to. Telemetry per player: ``wall_ms_total``,
  ``charged_ms_total``, ``nodes_total``, ``nps``. ``cpus`` pins a process with ``taskset -c`` (Linux; "auto" = this
  seat's share of the job's CPUs, ``cpu_plan``); elsewhere it is ignored with a warning. docs/fairy_equal_pace.md.
* Sitting is never left to the engine (its sit loops busy-wait on the wall clock, which the simulated arena cannot
  give it). Instead the wrapper reads Fairy's own ptells from each search: ``dead`` (it is mated without help) ->
  this seat sits (a wait until the next move lands, at most ``sit_ms``) while its clock has more than 1 s, as Fairy
  would; ``sit`` -> the PARTNER seat sits until told ``x``/``go`` or its clock falls under 1 s (Fairy's ``sit`` when it
  mates by force and the opponent is shorter on time). Every ptell is relayed to the partner as an arena message
  (token ``fairy_<word>``); the partner re-sends ``dead``/``fast`` to its engine before its next search.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import random
import re
import subprocess
import threading
import time

from arena.interfaces import BOARD_OF, OPPONENT, PARTNER, Decision, Message, Observation
from arena.players.heuristic import evaluate_moves, parse_board, team_seats

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FAIRY_BINARY = os.environ.get("FAIRY_BINARY",
                              os.path.join(REPO_ROOT, "third_party", "Fairy-Stockfish", "src", "stockfish"))
FAIRY_EVAL_FILE_ENV = "FAIRY_EVAL_FILE"  # optional path to a bughouse .nnue (or "auto" to scan Fairy's dir)
FAIRY_MS_PER_NODE = 0.0005  # ~2 M nodes/s single thread on the M4 Max (bench 1.8 M, bughouse startpos 2.0 M)
SIT_FLOOR_MS = 1000  # Fairy sits only while its clock has more than this left (search.cpp sit loop)
_THINK_RE = re.compile(r"^\s*(\d+)\s+(-?\d+)\s+(\d+)\s+(\d+)")
XBOARD_MATE = 100000  # Fairy prints mate scores as +-(XBOARD_VALUE_MATE + moves), far above any cp score


# Spec v8 6.6: a Fairy team of two processes x threads needs that many cores plus 2 for our engine and Python.
PACE_TELEMETRY_ENV = "ARENA_PACE_TELEMETRY"  # a JSONL path: each pace player appends its totals when it closes
RESERVED_ENV = "FAIRY_RESERVED_THREADS"  # set (threads per Fairy seat): our engine is pinned to the other cores


def job_cpus() -> list[int] | None:
    """The CPUs this process may run on (Linux), else None."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    return sorted(os.sched_getaffinity(0))


SYSFS_CPU_ENV = "FAIRY_SYSFS_CPU"  # tests point it at a fake /sys/devices/system/cpu


def _parse_cpu_list(text: str) -> list[int]:
    """'0,40' or '0-1' or '3' -> [0, 40] / [0, 1] / [3]."""
    out: list[int] = []
    for part in text.strip().split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def core_groups(cpus: list[int], sysfs: str | None = None) -> list[list[int]]:
    """``cpus`` grouped by physical core (``topology/thread_siblings_list``; review finding 9: with SMT on, two CPUs
    of one core must not go to the two sides), each group the job's CPUs of one core, ordered by their lowest CPU.
    Where the topology cannot be read (no sysfs: the Mac, a container) every CPU is its own group."""
    root = sysfs or os.environ.get(SYSFS_CPU_ENV) or "/sys/devices/system/cpu"
    mine = set(cpus)
    groups: dict[tuple[int, ...], list[int]] = {}
    for c in sorted(mine):
        try:
            with open(os.path.join(root, f"cpu{c}", "topology", "thread_siblings_list")) as f:
                sib = tuple(sorted(x for x in _parse_cpu_list(f.read()) if x in mine)) or (c,)
        except (OSError, ValueError):
            sib = (c,)
        if c not in sib:
            sib = (c,)
        groups.setdefault(sib, []).append(c)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def _flat(groups: list[list[int]]) -> list[int]:
    return [c for g in groups for c in g]


def worker_plans(workers: int, threads: int, cpus: list[int] | None = None, sysfs: str | None = None) -> list | None:
    """One ``cpu_plan`` per concurrent game: worker w's Fairy seats get ``threads`` whole physical cores each, all
    workers share the rest ("rest", our engine and Python). Each plan's "topology" says how: "cores" (whole cores,
    SMT siblings kept together), or "cpus" when there are not enough physical cores but enough CPUs (the old split
    of the sorted CPU list: SMT siblings may then be shared across the two sides, reported). None off Linux. Raises
    below ``workers x 2 x threads + 2`` CPUs."""
    cpus = job_cpus() if cpus is None else sorted(cpus)
    if cpus is None:
        return None
    t, w = int(threads), int(workers)
    span = 2 * t
    need = w * span + 2
    if len(cpus) < need:
        if w == 1:
            raise RuntimeError(f"Fairy at {threads} threads per seat needs {need} cores (2 x {threads} for the Fairy "
                               f"team, 2 for our engine and Python); this job has {len(cpus)}: {cpus}")
        raise RuntimeError(f"{w} workers x 2 seats x {t} threads need {need} cores; this job has {len(cpus)}")
    groups = core_groups(cpus, sysfs)
    rest_groups = groups[w * span:]
    if len(groups) >= w * span + 1 and len(_flat(rest_groups)) >= 2:
        rest = _flat(rest_groups)
        return [{"fairy": [_flat(groups[k * span:k * span + t]), _flat(groups[k * span + t:(k + 1) * span])],
                 "rest": rest, "topology": "cores"} for k in range(w)]
    smt = any(len(g) > 1 for g in groups)
    if smt:
        print(f"warning: {len(groups)} physical cores for {w * span} Fairy cores plus ours: SMT siblings are split "
              f"between the two sides (topology 'cpus'; {groups})", file=sys.stderr, flush=True)
    return [{"fairy": [cpus[k * span:k * span + t], cpus[k * span + t:(k + 1) * span]], "rest": cpus[w * span:],
             "topology": "cpus"} for k in range(w)]


def cpu_plan(threads: int, cpus: list[int] | None = None, sysfs: str | None = None) -> dict | None:
    """{"fairy": [seat 0 cpus, seat 1 cpus], "rest": [...], "topology": "cores" | "cpus"} out of ``cpus`` (default:
    the job's): ``threads`` whole physical cores per Fairy seat, the rest ours (``worker_plans`` with one worker);
    None off Linux. Raises when fewer than ``2 x threads + 2`` CPUs are there."""
    plans = worker_plans(1, threads, cpus, sysfs)
    return None if plans is None else plans[0]


def cpu_topology(cpus: list[int] | None = None, sysfs: str | None = None) -> dict | None:
    """The job's CPUs as physical cores, plus the CPU model (``/proc/cpuinfo``), for the reports; None off Linux."""
    cpus = job_cpus() if cpus is None else sorted(cpus)
    if cpus is None:
        return None
    groups = core_groups(cpus, sysfs)
    model = None
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpus": cpus, "cores": groups, "smt": any(len(g) > 1 for g in groups), "model": model}


def reserved_rest_cpus() -> list[int] | None:
    """Our engine's cores when ``FAIRY_RESERVED_THREADS`` is set (the gate's fairy arm), else None."""
    threads = os.environ.get(RESERVED_ENV)
    if not threads:
        return None
    plan = cpu_plan(int(threads))
    return None if plan is None else plan["rest"]


def pinned_command(cmd: list[str], cpus) -> list[str]:
    """``cmd`` under ``taskset -c <cpus>`` (Linux with taskset), else ``cmd`` (with a warning when cpus were asked)."""
    if not cpus:
        return cmd
    if not sys.platform.startswith("linux") or shutil.which("taskset") is None:
        print(f"warning: cpu pinning {cpus} ignored (no taskset on {sys.platform})", file=sys.stderr, flush=True)
        return cmd
    text = cpus if isinstance(cpus, str) else ",".join(str(c) for c in cpus)
    return ["taskset", "-c", text, *cmd]


def append_telemetry(record: dict) -> None:
    """One line into ``$ARENA_PACE_TELEMETRY`` (unset: nothing). Lines are short single writes (O_APPEND)."""
    path = os.environ.get(PACE_TELEMETRY_ENV)
    if not path:
        return
    try:
        with open(path, "a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
    except OSError as error:
        print(f"warning: pace telemetry not written to {path}: {error}", file=sys.stderr, flush=True)


def fairy_available(binary: str = FAIRY_BINARY) -> bool:
    return os.path.isfile(binary) and os.access(binary, os.X_OK)


def resolve_fairy_eval_file(binary: str = FAIRY_BINARY, eval_file: str | None = None) -> str | None:
    """Resolve an explicit ``eval_file`` (or ``$FAIRY_EVAL_FILE``; ``"auto"`` scans ``dirname(binary)`` for
    ``bughouse-*.nnue``). Returns None when unset so existing runs send the exact pre-v9 handshake."""
    raw = eval_file if eval_file is not None else (os.environ.get(FAIRY_EVAL_FILE_ENV) or None)
    if not raw:
        return None
    if raw == "auto":
        import glob

        src_dir = os.path.dirname(os.path.abspath(binary))
        candidates = sorted(glob.glob(os.path.join(src_dir, "bughouse-*.nnue")))
        if not candidates:
            candidates = sorted(glob.glob(os.path.join(src_dir, "*.nnue")))
        if not candidates:
            raise FileNotFoundError(f"no Fairy NNUE file found in {src_dir} (run FAIRY_FETCH_NNUE=1 bash cluster/build_fairy.sh)")
        return os.path.abspath(candidates[-1])
    path = os.path.abspath(raw)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Fairy NNUE EvalFile missing: {path}")
    return path


class FairyResult:
    def __init__(self) -> None:
        self.move: str | None = None
        self.score: int | None = None  # centipawns from the mover's side; mates beyond +-XBOARD_MATE
        self.depth = 0
        self.nodes = 0
        self.wall_ms = 0
        self.ptells: list[str] = []
        self.lines: list[str] = []
        self.stopped = False  # pace mode: the wrapper sent "?" at the deadline
        self.wants_piece = False  # it waited for a virtual drop: the wrapper sits instead


class FairyProcess:
    """One Fairy-Stockfish process in XBoard mode, playing one bughouse board."""

    def __init__(self, binary: str = FAIRY_BINARY, *, threads: int = 1, hash_mb: int = 64,
                 timeout_s: float = 120.0, cpus=None, eval_file: str | None = None,
                 use_nnue: bool | None = None) -> None:
        self.binary = binary
        self.cpus = cpus  # a core list for taskset -c (Linux), or None
        self.threads = int(threads)
        self.hash_mb = int(hash_mb)
        self.timeout_s = timeout_s
        self.eval_file = resolve_fairy_eval_file(binary, eval_file)
        self.use_nnue = use_nnue
        self._proc: subprocess.Popen | None = None
        self._q: queue.Queue[str | None] = queue.Queue()
        self.closed = False

    def start(self) -> None:
        if self._proc is not None:
            return
        if self.closed:
            raise RuntimeError("FairyProcess is closed")
        if not fairy_available(self.binary):
            raise FileNotFoundError(f"Fairy-Stockfish binary missing: {self.binary}")
        self._proc = subprocess.Popen(pinned_command([self.binary], self.cpus), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()
        self._send("xboard")
        self._send("protover 2")
        self._wait_for(lambda l: "done=1" in l)
        for cmd in ("variant bughouse", "easy", "partner fairy", f"cores {self.threads}", f"memory {self.hash_mb}"):
            self._send(cmd)
        if self.eval_file is not None:
            self._send(f"option EvalFile={self.eval_file}")
            if self.use_nnue is None:
                self._send("option Use NNUE=true")
        if self.use_nnue is not None:
            self._send(f"option Use NNUE={'true' if self.use_nnue else 'false'}")
        self._ping()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            self._q.put(line.rstrip("\n"))
        self._q.put(None)

    def _send(self, cmd: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def _wait_for(self, pred, collect: list[str] | None = None, timeout_s: float | None = None) -> str:
        deadline = time.monotonic() + (timeout_s or self.timeout_s)
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("fairy-stockfish did not answer in time")
            try:
                line = self._q.get(timeout=left)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("fairy-stockfish exited")
            if collect is not None:
                collect.append(line)
            if pred(line):
                return line

    def _ping(self, n: int = 1) -> None:
        self._send(f"ping {n}")
        self._wait_for(lambda l: l.strip() == f"pong {n}")

    def think(self, fen: str, *, base_ms: int, own_ms: int, opp_ms: int, partner_ms: int, partner_opp_ms: int,
              partner_tells: tuple[str, ...] = (), move_s: int = 0, stop_ms: int = 0) -> FairyResult:
        """Search ``fen`` (side to move = this seat) under Fairy's own time manager, or for a fixed ``move_s`` whole
        seconds (CECP ``st``, sent after the clocks: it zeroes Fairy's clock limits); return its move and ptells.
        ``stop_ms`` > 0 (spec v8 pace): send ``?`` that many wall-ms after ``go`` if no move has come."""
        self.start()
        self._send("new")
        self._send("variant bughouse")
        self._send("force")
        self._send(f"setboard {fen}")
        self._send(f"level 0 {max(1, round(base_ms / 60000))} 0")
        self._send(f"time {max(1, own_ms // 10)}")
        self._send(f"otim {max(1, opp_ms // 10)}")
        self._send(f"ptell time {max(0, partner_ms // 10)}")
        self._send(f"ptell otim {max(0, partner_opp_ms // 10)}")
        if move_s > 0:
            self._send(f"st {int(move_s)}")
        for word in partner_tells:
            self._send(f"ptell {word}")
        self._ping(2)  # all of the above applied before go
        res = FairyResult()
        t0 = time.perf_counter()
        self._send("go")
        stopped = []

        def done(l: str) -> bool:
            # Fairy busy-waits on the wall clock after announcing "dead" (it sits for its partner) and while waiting
            # for a virtual drop. The wrapper models both as arena waits, so release the engine at once: "ptell dead"
            # (partner dead) ends both loops. Not "?": that blocks Fairy's input thread until the search returns.
            if l.startswith("tellics ptell dead") and not stopped:
                stopped.append(True)
                self._send("ptell dead")
            # "fast" makes its wait for a virtual drop (a piece it does not hold yet) end at once; the wrapper turns
            # that wait into an arena sit (FairyResult.wants_piece) instead.
            if l.startswith("tellics ptell fast"):
                self._send("ptell fast")
            return l.startswith(("move ", "resign", "1-0", "0-1", "1/2"))

        try:
            if stop_ms > 0:
                try:
                    line = self._wait_for(done, collect=res.lines, timeout_s=stop_ms / 1000)
                except TimeoutError:
                    res.stopped = True
                    # "ptell fast" BEFORE "?": "?" blocks Fairy's input thread until the search returns
                    # (xboard.cpp stop -> wait_for_search_finished), and if its best move is a virtual drop it then
                    # busy-waits for the piece until "fast" (search.cpp), which it could no longer read. "fast" is
                    # only read in that wait (timeman read it at go), and "new" clears it before the next search.
                    self._send("ptell fast")
                    self._send("?")
                    line = self._wait_for(done, collect=res.lines, timeout_s=max(5.0, own_ms / 1000 + 5))
            else:
                line = self._wait_for(done, collect=res.lines,
                                      timeout_s=max(5.0, (move_s if move_s > 0 else own_ms / 1000) + 5))
        except TimeoutError:
            self._send("ptell fast")  # ends a virtual-drop wait, which "?" alone cannot (see the pace stop above)
            self._send("?")  # move now (stops a sit loop, if one ever starts)
            line = self._wait_for(lambda l: l.startswith("move "), collect=res.lines, timeout_s=10)
        res.wall_ms = int((time.perf_counter() - t0) * 1000)
        self._send("force")
        if line.startswith("move "):
            res.move = line.split()[1]
        after_last_think: list[str] = []
        for l in res.lines:
            if l.startswith("tellics ptell "):
                word = l[len("tellics ptell "):].strip()
                res.ptells.append(word)
                after_last_think.append(word.split()[0] if word else "")
                continue
            m = _THINK_RE.match(l)
            if m:
                res.depth, res.score, res.nodes = int(m.group(1)), int(m.group(2)), int(m.group(4))
                after_last_think = []
        # search.cpp: after the search, a best move that drops a piece not in hand makes Fairy ptell "fast", wait for
        # the piece, then ptell "x" and play its best real move.
        res.wants_piece = "fast" in after_last_think
        return res

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


# A busy middlegame (Fairy searches it at full speed for as long as asked): the load measurement's position.
LOAD_FEN = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R[Pp] w KQkq - 6 5"
MEASURE_UNDER_FAIRY_ENV = "MEASURE_UNDER_FAIRY"  # threads per seat: wave 2 ms/node is measured beside the Fairy team
MEASURE_FAIRY_MODE_ENV = "MEASURE_FAIRY_MODE"  # "idle" (default) or "load": which of the two measurements is charged


class FairyLoad:
    """The Fairy team (two processes x ``threads``, pinned as in the games, hash allocated) beside a measurement of
    our engine: searching ``LOAD_FEN`` while the block runs (``search=True``, the load measurement), or started and
    idle (``search=False``), which is how it sits during our searches in the games: the simulator asks the players one
    at a time (arena/sim.py), so Fairy never searches while our engine does (review finding 2).

        with FairyLoad(threads=2, search=False):
            ms = measure_wave2_ms_per_node(...)
    """

    def __init__(self, threads: int = 2, *, hash_mb: int = 256, binary: str | None = None, cpus=None,
                 fen: str = LOAD_FEN, search: bool = True, eval_file: str | None = None,
                 use_nnue: bool | None = None) -> None:
        if cpus is None:
            plan = cpu_plan(threads)
            cpus = None if plan is None else plan["fairy"]
        self.procs = [FairyProcess(binary or FAIRY_BINARY, threads=threads, hash_mb=hash_mb,
                                   cpus=cpus[i] if cpus else None, eval_file=eval_file, use_nnue=use_nnue)
                      for i in range(2)]
        self.fen = fen
        self.search = bool(search)
        self.nodes = 0

    def __enter__(self) -> "FairyLoad":
        for p in self.procs:
            p.start()
            for cmd in ("new", "variant bughouse", "force", f"setboard {self.fen}", "st 3600"):
                p._send(cmd)
            p._ping(3)
            if self.search:
                p._send("go")
        return self

    def __exit__(self, *exc) -> None:
        for p in self.procs:
            try:
                if self.search:
                    p._send("?")
                    lines: list[str] = []
                    p._wait_for(lambda l: l.startswith("move "), collect=lines, timeout_s=10)
                    last = [int(m.group(4)) for m in map(_THINK_RE.match, lines) if m]
                    self.nodes += last[-1] if last else 0  # what the load searched (evidence it ran)
            except Exception:  # noqa: BLE001 - the load is best effort; closing below kills it anyway
                pass
            finally:
                p.close()


def holdings_fen(fen: str) -> str:
    """The arena's bracket FEN is what Fairy's setboard reads for bughouse; promoted markers ``~`` included."""
    return fen


class FairyPlayer:
    """One seat played by its own Fairy-Stockfish process (an independent, ptell-talking seat)."""

    kind = "fairy"

    def __init__(self, seat: str, process: FairyProcess, *, base_ms: int = 60000, sit_ms: int = 1000,
                 charge: str = "wall", ms_per_node: float = FAIRY_MS_PER_NODE, move_s: int = 0,
                 pace_k: float | None = None) -> None:
        if charge not in ("wall", "nodes", "move", "pace"):
            raise ValueError(f"charge must be 'wall', 'nodes', 'move' or 'pace', got {charge!r}")
        if charge == "move" and move_s <= 0:
            raise ValueError("charge='move' needs move_s > 0")
        if charge == "pace":
            if isinstance(pace_k, bool) or not isinstance(pace_k, (int, float)) or not pace_k > 0:
                raise ValueError(f"charge='pace' needs pace_k > 0, got {pace_k!r}")
        elif pace_k is not None:
            raise ValueError("pace_k needs charge='pace'")
        self.pace_k = None if pace_k is None else float(pace_k)
        self.charged_ms_total = 0
        self.stops = 0  # pace: searches the wrapper stopped with "?"
        self.move_s = max(0, int(move_s))
        self.seat = seat
        self.process = process
        self.base_ms = int(base_ms)
        self.sit_ms = int(sit_ms)
        self.charge = charge
        self.ms_per_node = float(ms_per_node)
        self.name = f"Fairy-{seat}"
        self.searches = self.sits = self.fallback_moves = 0
        self.nodes_total = self.wall_ms_total = 0
        self._dead = False  # our last search said we are mated without help
        self._partner_sit = False  # partner asked us to sit
        self._partner_state: dict[str, bool] = {"dead": False, "fast": False}
        self._last_sent_ptells: tuple[str, ...] = ()
        self._last_wait_fens: tuple[str, str] | None = None

    def _msg(self, word: str) -> Message:
        return Message(from_seat=self.seat, to_seat=PARTNER[self.seat], token=f"fairy_{word.split()[0]}", sent_ms=0,
                       text=f"ptell {word}", payload={"ptell": word})

    def _read_inbox(self, obs: Observation) -> None:
        for m in obs.inbox:
            word = (m.payload or {}).get("ptell") or ""
            w = word.split()[0] if word else ""
            if w == "sit":
                self._partner_sit = True
            elif w in ("x", "go"):
                self._partner_sit = False
                self._partner_state["dead"] = False
            elif w == "dead":
                self._partner_state["dead"] = True
            elif w == "fast":
                self._partner_state["fast"] = True
            elif w == "slow":
                self._partner_state["fast"] = False

    def decide(self, obs: Observation) -> Decision:
        self._read_inbox(obs)
        if not obs.legal_moves:
            return Decision(kind="wait", wait_ms=200, stall_reason="no_moves")
        own = int(obs.clocks_ms[self.seat])
        if self._partner_sit and own > SIT_FLOOR_MS:
            self.sits += 1
            return Decision(kind="wait", wait_ms=min(self.sit_ms, own - SIT_FLOOR_MS), stall_reason="partner_sit")
        board = BOARD_OF[self.seat]
        partner = PARTNER[self.seat]
        tells = tuple(w for w, on in self._partner_state.items() if on)
        budget = max(1, int(own / self.pace_k)) if self.charge == "pace" else 0
        res = self.process.think(holdings_fen(obs.fens[board]), base_ms=self.base_ms, own_ms=own,
                                 opp_ms=int(obs.clocks_ms[OPPONENT[self.seat]]),
                                 partner_ms=int(obs.clocks_ms[partner]),
                                 partner_opp_ms=int(obs.clocks_ms[OPPONENT[partner]]), partner_tells=tells,
                                 move_s=self.move_s, stop_ms=budget)
        self.searches += 1
        self.nodes_total += res.nodes
        self.wall_ms_total += res.wall_ms
        if self.charge == "wall":
            think = res.wall_ms
        elif self.charge == "move":
            think = self.move_s * 1000  # the fixed per-move budget, whatever the loaded machine gave the search
        elif self.charge == "pace":
            think = min(res.wall_ms, budget)  # what it used, at most T (the "?" latency is not charged)
            self.stops += int(res.stopped)
        else:
            think = int(round(res.nodes * self.ms_per_node))
        self.charged_ms_total += think
        words = [w.split()[0] for w in res.ptells if w]
        will_sit_for_piece = res.wants_piece and own - think > int(obs.clocks_ms[OPPONENT[partner]])
        filtered_ptells = []
        for w in res.ptells:
            head = w.split()[0] if w else ""
            if head not in ("sit", "x", "dead", "fast", "slow", "go"):
                continue
            if will_sit_for_piece and head == "x":
                continue
            if not filtered_ptells or filtered_ptells[-1] != w:
                filtered_ptells.append(w)
        ptell_tuple = tuple(filtered_ptells)
        cur_fens = (obs.fens["A"], obs.fens["B"])
        if (will_sit_for_piece or (self._dead and own - think > SIT_FLOOR_MS)) and self._last_wait_fens == cur_fens and ptell_tuple == self._last_sent_ptells:
            msgs = ()
        else:
            msgs = tuple(self._msg(w) for w in ptell_tuple)
            self._last_sent_ptells = ptell_tuple
        if "dead" in words:
            self._dead = True
        if "x" in words and not will_sit_for_piece:
            self._dead = False
        if will_sit_for_piece:
            # Fairy waits for the piece while its clock exceeds the partners opponents (search.cpp)
            self.sits += 1
            self._last_wait_fens = cur_fens
            return Decision(kind="wait", think_ms=think, wait_ms=think + self.sit_ms, nodes=res.nodes,
                            messages=msgs, stall_reason="fairy_wants_piece")
        if self._dead and own - think > SIT_FLOOR_MS:
            self.sits += 1
            self._last_wait_fens = cur_fens
            return Decision(kind="wait", think_ms=think, wait_ms=think + self.sit_ms, nodes=res.nodes,
                            messages=msgs, stall_reason="fairy_dead")
        self._last_wait_fens = None
        move = res.move
        if move not in obs.legal_moves:
            alt = {"e1h1": "e1g1", "e1a1": "e1c1", "e8h8": "e8g8", "e8a8": "e8c8"}.get(move or "")
            move = alt if alt in obs.legal_moves else None
        if move is None:
            self.fallback_moves += 1
            b = parse_board(obs.fens[board])
            move = evaluate_moves(b, list(obs.legal_moves), wanted=None, rng=random.Random(obs.ply))[0].uci
        q = None
        if res.score is not None:
            q = 1.0 if res.score >= XBOARD_MATE else -1.0 if res.score <= -XBOARD_MATE else \
                max(-1.0, min(1.0, res.score / 1000.0))
        return Decision(kind="move", uci=move, think_ms=think, nodes=res.nodes, eval=q, messages=msgs)

    @property
    def nps(self) -> float | None:
        """Nodes per wall second over this player's searches (None before any)."""
        return self.nodes_total * 1000.0 / self.wall_ms_total if self.wall_ms_total else None

    def telemetry(self) -> dict:
        out = {"kind": "fairy", "seat": self.seat, "charge": self.charge, "pace_k": self.pace_k,
               "threads": self.process.threads, "searches": self.searches, "stops": self.stops,
               "wall_ms_total": self.wall_ms_total, "charged_ms_total": self.charged_ms_total,
               "nodes_total": self.nodes_total, "nps": self.nps}
        if self.process.eval_file is not None:
            out["eval_file"] = os.path.basename(self.process.eval_file)
        return out

    def close(self) -> None:
        if self.charge == "pace" and not self.process.closed:
            append_telemetry(self.telemetry())
        self.process.close()


def fairy_team(team: str, *, seed: int = 0, nodes: int = 0, **kw) -> dict:
    """{seat: FairyPlayer} for one team (``kind="fairy"``): two processes, each seat on its own board. ``nodes`` is
    ignored (Fairy runs its own time manager); options ``binary``, ``threads``, ``hash_mb``, ``base_ms``,
    ``sit_ms``, ``charge``, ``ms_per_node``, ``move_s`` (fixed whole seconds per move, CECP ``st``; with
    ``charge="move"`` each search costs exactly that on the arena clock: the matched-time setting), spec v8's
    ``pace_k`` (with ``charge="pace"``) and ``cpus``: "auto" (this team's seats get the first 2 x threads of the
    job's CPUs, ``cpu_plan``; refused below 2 x threads + 2 cores), or [[seat 0 cores], [seat 1 cores]]."""
    pkw = {k: kw[k] for k in ("threads", "hash_mb", "eval_file", "use_nnue") if kw.get(k) is not None}
    fkw = {k: kw[k] for k in ("base_ms", "sit_ms", "charge", "ms_per_node", "move_s", "pace_k")
           if kw.get(k) is not None}
    seats = team_seats(team)
    cpus = kw.get("cpus")
    if cpus == "auto":
        plan = cpu_plan(int(kw.get("threads") or 1))
        cpus = None if plan is None else plan["fairy"]
        if plan is None:
            print("warning: cpus 'auto' ignored (no CPU affinity on this platform)", file=sys.stderr, flush=True)
    elif cpus is not None and (len(cpus) != len(seats) or any(not isinstance(c, (list, tuple)) for c in cpus)):
        raise ValueError(f"cpus must be 'auto' or one core list per seat, got {cpus!r}")
    return {s: FairyPlayer(s, FairyProcess(kw.get("binary") or FAIRY_BINARY, cpus=cpus[i] if cpus else None, **pkw),
                           **fkw) for i, s in enumerate(seats)}


__all__ = ["FairyProcess", "FairyPlayer", "FairyResult", "fairy_team", "fairy_available", "FAIRY_BINARY", "cpu_plan",
           "job_cpus", "pinned_command", "reserved_rest_cpus", "append_telemetry", "PACE_TELEMETRY_ENV", "RESERVED_ENV", "FairyLoad", "MEASURE_UNDER_FAIRY_ENV",
           "MEASURE_FAIRY_MODE_ENV", "core_groups", "worker_plans", "cpu_topology"]
