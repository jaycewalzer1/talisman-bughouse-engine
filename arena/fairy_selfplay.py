"""Exploiter training data vs Fairy-Stockfish at equal pace (docs/custom_engine_spec_v8_exploiters.md 6.3).

    python -m arena.fairy_selfplay --segment-dir SEG --data-dir DATA --generator G.onnx --seed 1001 --games 40 \
        --wave2-json RUN/gate2/wave2.json [--k 110 --threads 2 --workers 1 --base-ms 60000]

(``cluster/fairy_segment.sh`` is the cluster entry: ``bash cluster/fairy_segment.sh SEGMENT_DIR DATA_DIR GENERATOR
SEED GAMES WAVE2_JSON``.) The learner is the wave 2 contender: the engine options of ``WAVE2_JSON`` mapped onto
arena options exactly as ``cluster/gate2_match.sh`` maps them, the wave 2 pool's contender settings, ``model`` =
GENERATOR, ``clock_k`` = K, ``opp_sit_pace`` observed and ``record`` (each main search the decision is made from is
kept as the HDST record self-play writes). The opponent is the Fairy-Stockfish team at equal pace (``charge="pace"``,
``pace_k`` = K, ``threads`` per seat, hash 256 MB, pinned to its own cores on Linux; docs/fairy_equal_pace.md).
Rules v3, base ``--base-ms``, the ``train`` openings (never the gate's ``bughouse`` set), colour-swapped pairs from
SEED (``paired_schedule``: the learner team alternates).

Before the first game the learner's ms/node is measured warm twice, with the Fairy team started on its cores and idle
and while it searches there; the idle one is charged (``--measure-mode``; the simulator never runs both sides at
once), both are kept in ``SEGMENT_DIR/ms_per_node.json``, reused on resume in the same job on the same host and
measured again elsewhere. Per finished game: the learner's records go into
``DATA_DIR/fairy_<seed>_<game>.dst`` (one HDST chunk, written atomically by the engine; games that end aborted or at
the ply cap are discarded: no chunk) and one line into ``SEGMENT_DIR/games.jsonl``. A game whose player crashed is
replayed with the next schedule entry, at most ``GAMES // 10 + 2`` times in all, then the script exits 1. Resumable:
games in ``games.jsonl`` whose chunk is there are skipped. Last, ``SEGMENT_DIR/segment.json`` (atomic); exit 0 only
when ``games == GAMES``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from arena.openings import OPENING_SETS, paired_schedule

OPENINGS = "train"  # never the gate's "bughouse" set
HASH_MB = 256
UNFAIR_BAND = (0.9, 1.1)  # our wall / charged outside this: the row is flagged pace_unfair
# The wave 2 pool's contender settings (arena/pools/wave2.json), as the gate plays it.
POOL_CONTENDER = {"max_nodes": 100000, "serial": True, "charge": "searched", "root_min_ms": 100, "root_lag_ms": 75}
NODES = 800  # the pool's node budget (unused with clock_k)


def learner_kw(wave2_json: str, generator: str, k: float) -> dict:
    """The learner's arena options: WAVE2_JSON's engine flags, only those off the arena's wave 2 values, exactly as
    cluster/gate2_match.sh maps them, plus the pool's contender settings, the model and the v8 options."""
    from arena.players.upstream import WAVE2_FLAGS, wave2_flag_options

    with open(wave2_json) as f:
        gate = json.load(f)
    kw = {key: v for key, v in gate.items() if key in WAVE2_FLAGS and v != WAVE2_FLAGS[key][1]}
    full = {key: v for key, v in gate.items() if key in WAVE2_FLAGS}
    if wave2_flag_options(**kw) != wave2_flag_options(**full):
        raise SystemExit(f"the reduced options {kw} send other engine options than {full}")
    return {**POOL_CONTENDER, **kw, "model": os.path.abspath(generator), "clock_k": float(k),
            "opp_sit_pace": "observed", "record": True}


def flags_of(kw: dict) -> dict:
    from arena.players.upstream import WAVE2_FLAGS

    return {key: v for key, v in kw.items() if key in WAVE2_FLAGS}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json_atomic(path: str, value) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(value, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)


def read_games(path: str) -> list[dict]:
    rows = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass  # a line cut off by a crash
    return rows


def chunk_name(seed: int, game: int) -> str:
    return f"fairy_{seed}_{game:04d}.dst"


# ------------------------------------------------------------------------------------------------ players


def real_learner(team: str, seed: int, kw: dict, binary: str | None):
    """{seat: player} and the controller of the learner team (wave 2, recording)."""
    from arena.players.upstream import wave2_team

    players = wave2_team(team, seed=seed, nodes=NODES, **({"binary": binary} if binary else {}), **kw)
    return players, next(iter(players.values())).controller


def real_fairy(team: str, seed: int, k: float, threads: int, base_ms: int, cpus, binary: str | None) -> dict:
    from arena.players.fairy import fairy_team

    return fairy_team(team, seed=seed, charge="pace", pace_k=float(k), threads=threads, hash_mb=HASH_MB,
                      base_ms=base_ms, cpus=cpus, **({"binary": binary} if binary else {}))


MEASURE_MODES = ("idle", "load")


def real_measure(kw: dict, binary: str | None, threads: int, cpus, nodes: int, repeats: int, warm_ms: int,
                 mode: str = "idle") -> dict:
    """The learner's warm ms/node (arena.pool's wave 2 measurement) twice: with the Fairy team started, pinned and
    idle ("idle"), and while it searches on its cores ("load"). ``mode`` picks the one charged in the games. Default
    idle: the simulator asks the players one at a time (arena/sim.py), so Fairy never searches while our engine does,
    and a load measurement would overcharge us on shared cache, memory bandwidth and turbo (review finding 2). Both
    are recorded; the games' wall over charged checks the choice in both directions."""
    from arena.players.fairy import FairyLoad
    from arena.players.upstream import WAVE2_BINARY
    from arena.pool import measure_upstream_arm

    if mode not in MEASURE_MODES:
        raise ValueError(f"measure mode {mode!r} not in {MEASURE_MODES}")
    fb = os.environ.get("FAIRY_BINARY") or None
    out = {}
    for m in MEASURE_MODES:
        with FairyLoad(threads=threads, hash_mb=HASH_MB, cpus=cpus, binary=fb, search=(m == "load")) as load:
            out[m] = measure_upstream_arm(binary or WAVE2_BINARY, kw["model"], nodes=nodes, repeats=repeats,
                                          wave2=flags_of(kw), warm_ms=warm_ms)
        out[m]["load"] = {"fairy_threads": threads, "fairy_seats": 2, "fairy_searching": m == "load",
                          "fairy_nodes": load.nodes}
    rec = dict(out[mode])
    rec.update({"mode": mode, "ms_per_node_idle": out["idle"]["ms_per_node"],
                "ms_per_node_load": out["load"]["ms_per_node"], "measurements": out})
    return rec


def measure_place() -> dict:
    """Where a measurement is made: the host and the Slurm job (None off Slurm)."""
    return {"host": os.uname().nodename, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}


def same_place(rec: dict, where: dict) -> bool:
    """A stored measurement is reused only on the same host in the same job (a record without the keys: a measurement
    by this script before the check, reused only off Slurm on the same host)."""
    return rec.get("host", where["host"]) == where["host"] and rec.get("slurm_job_id") == where["slurm_job_id"]


# ------------------------------------------------------------------------------------------------ one game


def outcome_of(result: str, learner: str) -> int:
    return 0 if result == "draw" else (1 if result == learner else -1)


def play_game(spec: dict, factories: dict) -> dict:
    """One game; returns its games.jsonl line. Raises when a player crashed (the caller replays)."""
    from arena.sim import Simulator, rules_profile
    from arena.state import BughouseState, state_rules

    t0 = time.perf_counter()
    learner, opp = spec["learner_team"], spec["fairy_team"]
    lplayers, ctl = factories["learner"](learner, spec["seed"])
    fplayers = factories["fairy"](opp, spec["seed"] + 1)
    players = {**lplayers, **fplayers}
    # The simulator closes the players when the game ends; the learner's engine must outlive that until its
    # records are finished and saved, so this holds one more reference to it.
    proc = getattr(ctl, "process", None)
    if proc is not None:
        proc.acquire()
    try:
        rules = spec.get("rules", "v3")  # "real": docs/real_rules.md
        state = BughouseState(spec["base_ms"], 0, fens=spec["fens"], **state_rules(rules))
        sim = Simulator(state, players, game_id=spec["game_id"], setup="fairy-exploit",
                        **rules_profile(rules, spec["seed"], spec["base_ms"]))
        result = sim.run()  # a player's exception propagates: a crash, replayed by the caller
        end = "discard" if result.reason in ("aborted", "max_plies") else "normal"
        path = os.path.join(spec["data_dir"], chunk_name(spec["run_seed"], spec["game"]))
        saved = ctl.finish_record(outcome_of(result.result, learner), end, path, decisions=sim.plies)
        lt = ctl.telemetry()
        fts = [p.telemetry() for p in fplayers.values()]
    finally:
        for p in list(lplayers.values()) + list(fplayers.values()):
            try:
                p.close()
            except Exception:  # noqa: BLE001 - best effort
                pass
        if proc is not None:
            proc.release()
    wall_s = time.perf_counter() - t0
    f_searches = sum(t["searches"] for t in fts)
    f_wall = sum(t["wall_ms_total"] for t in fts)
    f_nodes = sum(t["nodes_total"] for t in fts)
    return {"game": spec["game"], "entry": spec["entry"], "seed": spec["seed"], "opening_id": spec["opening_id"],
            "learner_team": learner, "result": result.result, "reason": result.reason,
            "outcome": outcome_of(result.result, learner), "end": end, "plies": sim.plies,
            "records": saved["records"], "chunk": os.path.basename(saved["path"]) if saved["path"] else None,
            "learner": {"searches": lt["searches"], "kept": lt.get("records_kept", 0),
                        "dropped": lt.get("records_dropped", 0), "wall_ms": lt["wall_ms_total"],
                        "charged_ms": lt["charged_ms_total"]},
            "fairy": {"searches": f_searches, "wall_ms": f_wall,
                      "charged_ms": sum(t["charged_ms_total"] for t in fts), "nodes": f_nodes,
                      "stops": sum(t.get("stops", 0) for t in fts), "nps": f_nodes * 1000.0 / f_wall if f_wall else None},
            "wall_s": round(wall_s, 3)}


# ------------------------------------------------------------------------------------------------ segment


def summarize(args, games: list[dict], errors: int, ms_rec: dict) -> dict:
    wins = sum(g["outcome"] == 1 for g in games)
    draws = sum(g["outcome"] == 0 for g in games)
    losses = sum(g["outcome"] == -1 for g in games)
    n = len(games)

    def ratio(side):
        w = sum(g[side]["wall_ms"] for g in games)
        c = sum(g[side]["charged_ms"] for g in games)
        return round(w / c, 4) if c else None

    wall_s = sum(g["wall_s"] for g in games)
    nps = [g["fairy"]["nps"] for g in games if g["fairy"].get("nps")]
    learner_ratio = ratio("learner")
    out = {"theta": f"exploit:fairy:k{args.k:g}", "games": n, "learner_games": n, "wins": wins, "draws": draws,
           "losses": losses, "score": (wins + 0.5 * draws) / n if n else None,
           "mean_k": args.k, "mean_k_learner": args.k, "mean_k_opponent": args.k, "mean_s": 1.0,
           "records": sum(g["records"] for g in games), "errors": errors, "wall_s": round(wall_s, 1),
           "fairy_cpu_s": round(wall_s * args.threads * 2, 1),
           "fairy_nps_mean": round(sum(nps) / len(nps)) if nps else None,
           "learner_ms_per_node": ms_rec["ms_per_node"],
           "learner_ms_per_node_mode": ms_rec.get("mode"),
           "learner_ms_per_node_idle": ms_rec.get("ms_per_node_idle"),
           "learner_ms_per_node_load": ms_rec.get("ms_per_node_load"),
           "measured_on": {"host": ms_rec.get("host"), "slurm_job_id": ms_rec.get("slurm_job_id")},
           "remeasured": len(ms_rec.get("previous") or []),
           "cpu_topology": ms_rec.get("topology"),
           "wall_over_charged": {"learner": learner_ratio, "fairy": ratio("fairy")},
           "learner_gpu_busy_share": round(sum(g["learner"]["wall_ms"] for g in games) / 1000 / wall_s, 4)
           if wall_s else None,
           "pace_unfair": learner_ratio is not None and not UNFAIR_BAND[0] <= learner_ratio <= UNFAIR_BAND[1],
           "fairy_threads": args.threads, "fairy_hash_mb": HASH_MB, "workers": args.workers, "base_ms": args.base_ms,
           "rules": args.rules,
           "openings": OPENINGS, "seed": args.seed, "generator": os.path.abspath(args.generator),
           "generator_sha256": sha256(args.generator) if os.path.isfile(args.generator) else None,
           "fairy_stops": sum(g["fairy"]["stops"] for g in games)}
    return out


def run(args, factories: dict | None = None, measure=None) -> int:
    """The segment; ``factories`` ({"learner": f(team, seed) -> (players, controller), "fairy": f(team, seed) ->
    players}) and ``measure`` (f() -> {"ms_per_node": ...}) replace the real players and measurement (tests)."""
    from arena.players.fairy import cpu_topology, worker_plans

    os.makedirs(args.segment_dir, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    games_path = os.path.join(args.segment_dir, "games.jsonl")
    seg_path = os.path.join(args.segment_dir, "segment.json")
    kw = learner_kw(args.wave2_json, args.generator, args.k) if factories is None else {}

    plan = None
    topology = None
    if factories is None:
        # Spec v8 6.6: the Fairy team gets 2 x threads whole cores per game at a time, we keep the rest (at least 2).
        try:
            plans = worker_plans(args.workers, args.threads) or [None] * args.workers
        except RuntimeError as error:
            print(f"fairy_selfplay: refused: {error}", file=sys.stderr)
            return 2
        plan = plans
        if plans[0] is not None:
            os.sched_setaffinity(0, plans[0]["rest"])  # this process and our engines keep off the Fairy cores
            topology = {**(cpu_topology() or {}), "plan": plans[0]["topology"],
                        "fairy": [p["fairy"] for p in plans], "rest": plans[0]["rest"]}
            print(f"cpus: {json.dumps(topology, separators=(',', ':'))}", flush=True)

    # ms/node: measured once per host and job, then reused on resume in the same job (review finding 8: a job resumed
    # after the 16 h limit may land on another node; it re-measures there, the old record kept under "previous").
    ms_path = os.path.join(args.segment_dir, "ms_per_node.json")
    where = measure_place()
    previous = None
    if args.ms_per_node:
        ms_rec = {"ms_per_node": float(args.ms_per_node), "source": "--ms-per-node"}
    else:
        ms_rec = None
        if os.path.exists(ms_path):
            with open(ms_path) as f:
                old = json.load(f)
            if same_place(old, where):
                ms_rec = old
                print(f"ms/node {ms_rec['ms_per_node']:.4f} from {ms_path}", flush=True)
            else:
                previous = old
                print(f"ms/node in {ms_path} was measured on {old.get('host')} job {old.get('slurm_job_id')}, this "
                      f"is {where['host']} job {where['slurm_job_id']}: measuring again", flush=True)
        if ms_rec is None:
            if measure is None:
                cpus = plan[0]["fairy"] if plan and plan[0] else None
                ms_rec = real_measure(kw, args.wave2_binary, args.threads, cpus, args.measure_nodes,
                                      args.measure_repeats, args.measure_warm_ms, args.measure_mode)
            else:
                ms_rec = measure()
            ms_rec = {**ms_rec, **where}
            if previous is not None:
                ms_rec["previous"] = [*(previous.pop("previous", None) or []), previous]
            write_json_atomic(ms_path, ms_rec)
            print(f"ms/node {ms_rec['ms_per_node']:.4f} measured ({ms_rec.get('mode', 'given')})", flush=True)
    if topology is not None:
        ms_rec = {**ms_rec, "topology": topology}

    if factories is None:
        kw = {**kw, "ms_per_node": float(ms_rec["ms_per_node"])}
        fairy_binary = args.fairy_binary or os.environ.get("FAIRY_BINARY") or None

        def factories_for(worker: int) -> dict:
            cpus = plan[worker]["fairy"] if plan and plan[worker] else None
            return {"learner": lambda team, seed: real_learner(team, seed, kw, args.wave2_binary),
                    "fairy": lambda team, seed: real_fairy(team, seed, args.k, args.threads, args.base_ms, cpus,
                                                           fairy_binary)}
    else:
        def factories_for(worker: int) -> dict:
            return factories

    # Resume: games whose chunk is there (or that saved none) are done; crashes count against the cap.
    rows = read_games(games_path)
    done: dict[int, dict] = {}
    errors = 0
    used_entries = -1
    for r in rows:
        used_entries = max(used_entries, int(r.get("entry", -1)))
        if "error" in r:
            errors += 1
            continue
        if r.get("chunk") is None or os.path.exists(os.path.join(args.data_dir, r["chunk"])):
            done[int(r["game"])] = r
        else:
            done.pop(int(r["game"]), None)
    cap = args.games // 10 + 2
    schedule = list(paired_schedule(args.games + cap + 2, args.seed, OPENING_SETS[OPENINGS]))
    todo = [g for g in range(args.games) if g not in done]
    if done:
        print(f"resuming: {len(done)} of {args.games} games done, {errors} crashes so far", flush=True)
    lock = threading.Lock()
    state = {"next_entry": used_entries + 1, "errors": errors, "failed": False}

    def append(row: dict) -> None:
        with open(games_path, "a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")

    def worker(w: int, games: list[int]) -> None:
        facs = factories_for(w)
        for g in games:
            while True:
                with lock:
                    if state["failed"]:
                        return
                    e = state["next_entry"]
                    state["next_entry"] += 1
                if e >= len(schedule):
                    with lock:
                        state["failed"] = True
                    return
                pair, swap = schedule[e]
                learner = "T2" if swap else "T1"
                spec = {"game": g, "entry": e, "game_id": f"f{args.seed}_{g:04d}", "seed": args.seed * 100003 + e,
                        "run_seed": args.seed, "learner_team": learner, "fairy_team": "T1" if swap else "T2",
                        "opening_id": pair.id, "fens": pair.fens, "base_ms": args.base_ms, "data_dir": args.data_dir,
                        "rules": args.rules}
                try:
                    row = play_game(spec, facs)
                except Exception as exc:  # noqa: BLE001 - replayed with the next schedule entry
                    with lock:
                        state["errors"] += 1
                        append({"game": g, "entry": e, "error": f"{type(exc).__name__}: {exc}"})
                        print(f"game {g} (entry {e}) crashed: {exc}\n{traceback.format_exc()}", file=sys.stderr,
                              flush=True)
                        if state["errors"] > cap:
                            state["failed"] = True
                            return
                    continue
                with lock:
                    append(row)
                    done[g] = row
                    print(f"[{len(done)}/{args.games}] game {g} learner {learner}: {row['result']} by "
                          f"{row['reason']} in {row['plies']} plies, {row['records']} records, "
                          f"wall/charged ours {row['learner']['wall_ms']}/{row['learner']['charged_ms']} ms, "
                          f"Fairy nps {row['fairy']['nps'] or 0:.0f}", flush=True)
                break

    t0 = time.perf_counter()
    if args.workers <= 1:
        worker(0, todo)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for fut in [ex.submit(worker, w, todo[w::args.workers]) for w in range(args.workers)]:
                fut.result()
    finished = [done[g] for g in sorted(done)]
    if state["failed"] or len(finished) != args.games:
        print(f"fairy_selfplay: {len(finished)} of {args.games} games, {state['errors']} crashes (cap {cap}); "
              "not complete", file=sys.stderr)
        return 1
    summary = summarize(args, finished, state["errors"], ms_rec)
    summary["run_wall_s"] = round(time.perf_counter() - t0, 1)
    write_json_atomic(seg_path, summary)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return 0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="python -m arena.fairy_selfplay", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--segment-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--generator", required=True, help="the learner's network (ONNX)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--wave2-json", required=True, help="the run's gate2/wave2.json (engine options)")
    ap.add_argument("--k", type=float, default=110.0, help="equal pace: think at most own clock / k (both teams)")
    ap.add_argument("--threads", type=int, default=2, help="threads per Fairy seat process")
    ap.add_argument("--workers", type=int, default=1, help="games at a time")
    ap.add_argument("--base-ms", type=int, default=60000)
    ap.add_argument("--rules", choices=("v3", "real"), default="v3",
                    help="arena rules profile: v3 (RULES_V3) or real (RULES_REAL, docs/real_rules.md)")
    ap.add_argument("--wave2-binary", default=None)
    ap.add_argument("--fairy-binary", default=None)
    ap.add_argument("--ms-per-node", type=float, default=None, help="skip the measurement (tests)")
    ap.add_argument("--measure-nodes", type=int, default=800)
    ap.add_argument("--measure-repeats", type=int, default=10)
    ap.add_argument("--measure-warm-ms", type=int, default=3000)
    ap.add_argument("--measure-mode", choices=MEASURE_MODES, default="idle",
                    help="the ms/node charged in the games: measured with the Fairy team idle (default; the simulator "
                         "never runs both sides at once) or searching (both are measured and recorded)")
    args = ap.parse_args(argv)
    for name in ("games", "threads", "workers", "base_ms"):
        if getattr(args, name) <= 0:
            ap.error(f"--{name.replace('_', '-')} must be > 0")
    if args.k <= 0:
        ap.error("--k must be > 0")
    return args


def main(argv=None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
