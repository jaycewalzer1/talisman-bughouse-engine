"""Upstream aminwoo/hivemind v3 (twin-s-clock, clock model) as an arena opponent: ``upstream-v3``.

Build: ``sh tools/build_upstream.sh`` (clones the v3.0.x tag into ``third_party/upstream-hivemind``, builds the ONNX
Runtime engine, fetches twin-s-clock it13 and converts it to FP32). Versions and checks: ``docs/upstream/v3_arm.md``.

Upstream's dialect differs from our fork's (theory 06 section 2.2, upstream ``engine/src/interface/uci.cc``):
* ``position fen <A> | <B>`` only: no ``clocks``/``elapsed``/``pace`` suffix.
* Time is ``setoption`` state, set before every search:
  ``TimeModel clock``; ``TimeLeadMs`` = our team's lead over the diagonal opponents (``lead_ms`` below);
  ``TeamMoveTimeMs`` / ``OpponentMoveTimeMs`` = what one action costs each team (EMAs of observed move times,
  ``MoveTimeTracker``); ``RootMoveTimeMs`` = the budget of the move being searched (v3.0.1 "charges the searched
  move its clock budget"). Sitting is the engine's own rule (``can_sit = lead > 0`` at every node); we never send
  ``RequireMoveOn`` or ``TimeAdvantage``.
* ``go nodes N`` -> ``bestmove (<a>,<b>)``, ``pass`` for no move; then a permanent-brain search runs until the next
  command, so we ``stop`` straight after bestmove, as for our fork. ``BackgroundSearch false``, ``Ponder false``.
* ``policy`` prints the raw network priors (softmax over the legal actions plus pass) for the current position and
  time options; ``UpstreamHivemindProcess.raw_policy`` parses it (tools/upstream_check.py compares it with an
  independent ONNX Runtime evaluation).

Sign of the lead (upstream ``environment/time_state.h``): without increment one clock runs on each board, so the white
team's (our T1: A_white + B_black) lead is ``Aw - Bw = Bb - Ab``, and T2's is its negation. We send the mean of the two
expressions, which is exact while the board sums are equal and splits any difference (move-landing lag) evenly.
Equivalently ``lead_ms = team_time_edge / 2``.

Arena cost model (spec v3 D2, "equal wall-clock as nodes-as-time"): each search's think time is ``nodes_searched x
ms_per_node`` (the nodes the engine reports, not the nodes requested; ``charge="requested"`` restores the old rule),
with ``ms_per_node`` this arm's own (measured for this binary+network, see ``docs/upstream/v3_arm.md``).
Budget: fixed ``nodes`` per search, or ``clock_k``: remaining clock / k converted to nodes (clamped). Upstream itself
has no two-board time manager (``wtime``/``btime`` are ignored for bughouse; budget = nodes else movetime), so a
front end has to choose; these are the same two rules our centralized controller offers.

Wave 2 (``kind="wave2"``, ``Wave2TeamController``/``wave2_team``): the spec v4 durative tree built into upstream v3
(``third_party/wave2-hivemind``, branch talisman/wave2). Same dialect and network; it also gets the four real
clocks, per-seat paces and the on-turn seats' elapsed times per search, and the engine flags (``WAVE2_FLAGS``:
DurativeTree, SitGate, FlagLoss, InstantTransfer, MateRaceByLanding, PassCapK). Contract and test round:
``docs/wave2_tests.md``.
"""

from __future__ import annotations

import logging
import os
import random
import re
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from dataclasses import replace as _dc_replace

from arena.interfaces import BOARD_OF, SEATS, TEAM_OF, Decision, Observation
from arena.players.heuristic import evaluate_moves, parse_board, team_seats
from arena.players.hivemind import HivemindProcess, SearchResult, _legalize

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPSTREAM_DIR = os.environ.get("UPSTREAM_HIVEMIND_DIR", os.path.join(REPO_ROOT, "third_party", "upstream-hivemind"))
UPSTREAM_ENGINE_DIR = os.path.join(UPSTREAM_DIR, "engine")
UPSTREAM_BINARY = os.environ.get("UPSTREAM_BINARY", os.path.join(UPSTREAM_ENGINE_DIR, "build-ninja", "hivemind.bin"))
UPSTREAM_MODEL = os.environ.get("UPSTREAM_MODEL",
                                os.path.join(UPSTREAM_ENGINE_DIR, "models", "twin-s-clock-fp32.onnx"))
UPSTREAM_NETWORK = "twin-s-clock it13 (HF aminwoo/bughouse-twin-s-clock@edaa246, sha256 f4ac25e3...)"
# Simulated ms per searched node for this arm: measure_upstream_ms_per_node on the M4 Max, ONNX Runtime CPU provider
# (HIVEMIND_COREML=off, the provider our stock MS_PER_NODE = 5.5 was measured on): 0.78 / 0.69 / 0.62 at
# 100 / 400 / 1600 nodes. The engine's default Core ML provider measures 0.26 / 0.21 / 0.20. docs/upstream/v3_arm.md.
# Spec v3 D2 wants the gate GPU's numbers for both arms; override per run with ms_per_node.
UPSTREAM_MS_PER_NODE = 0.65
DEFAULT_MOVE_MS = 100  # upstream TimeState::DEFAULT_MOVE_TIME_MS ("the fastest possible move")

# Wave 2 (spec v4, durative tree): branch talisman/wave2 of the hivemind fork, based on upstream v3.0.3, built by
# WAVE2=1 sh tools/build_upstream.sh into third_party/wave2-hivemind. Same twin-s-clock network and inputs; its own
# engine dir (cwd) and its own measured ms_per_node (the durative tree may cost differently per node).
WAVE2_DIR = os.environ.get("WAVE2_HIVEMIND_DIR", os.path.join(REPO_ROOT, "third_party", "wave2-hivemind"))
WAVE2_ENGINE_DIR = os.path.join(WAVE2_DIR, "engine")
WAVE2_BINARY = os.environ.get("WAVE2_BINARY", os.path.join(WAVE2_ENGINE_DIR, "build-ninja", "hivemind.bin"))
_WAVE2_OWN_MODEL = os.path.join(WAVE2_ENGINE_DIR, "models", "twin-s-clock-fp32.onnx")
# The wave 2 build fetches its own copy of it13; before that, stock upstream's file (same sha256) stands in.
WAVE2_MODEL = os.environ.get("WAVE2_MODEL", _WAVE2_OWN_MODEL if os.path.isfile(_WAVE2_OWN_MODEL) else UPSTREAM_MODEL)
WAVE2_MS_PER_NODE = UPSTREAM_MS_PER_NODE  # placeholder until measured (MEASURE=1 measures it per row)
# The UCI contract of wave 2 (docs/wave2_tests.md): player option -> (engine option, wave 2 value). The engine's
# defaults are stock v3.0.3 (DurativeTree false, SitGate true, FlagLoss false, InstantTransfer true,
# MateRaceByLanding false, PassCapK 8); the wave 2 arm sends every flag explicitly, so an ablation row switches one
# off with its player option (e.g. {"sit_gate": true}). MateRaceByLanding stays off in wave 2: it switches off the
# root mate provers, and with the gate off the tree then passed instead of mating in won positions (drop mates 68/80
# at 800 nodes against 80/80 with it off or the gate on; docs/wave2_local_check.md). Row racewin switches it on.
WAVE2_FLAGS = {"durative_tree": ("DurativeTree", True), "sit_gate": ("SitGate", False),
               "flag_loss": ("FlagLoss", True), "instant_transfer": ("InstantTransfer", False),
               "mate_race_by_landing": ("MateRaceByLanding", False), "pass_cap_k": ("PassCapK", 8)}
# Wave 2c (spec v5, docs/custom_engine_spec_v5_continuity.md): three tree switches, all off, and their knobs at the
# engine's defaults, plus the three switches of the durative diagnosis (docs/durative_diagnosis.md), all off:
# own_pace_below_root (D1: below the root our seats act at their SeatPaceMs, RootMoveTimeMs only for the root
# action), wait_node_acting_eval (D3: a forced-wait node is evaluated from the acting team and negated) and
# blockable_check_not_mate (D5: a drop-blockable check is never mate, as in the arena's rules). Unlike the six above they are sent only when set to something other than the engine default,
# so a row without them sends exactly the options it sent before (and still runs on a pre-2c binary, which does not
# know them). A row that sets one checks at start-up that the binary advertises it (UpstreamHivemindProcess.start).
WAVE2_CONTINUITY_FLAGS = {"team_tree_reuse": ("TeamTreeReuse", False), "joint_plans": ("JointPlans", False),
                          "plan_carry": ("PlanCarry", False),
                          "team_tree_reuse_tolerance_ms": ("TeamTreeReuseToleranceMs", 250),
                          "joint_plan_free_permille": ("JointPlanFreePermille", 500),
                          "plan_carry_permille": ("PlanCarryPermille", 300),
                          "own_pace_below_root": ("OwnPaceBelowRoot", False),
                          "wait_node_acting_eval": ("WaitNodeActingEval", False),
                          "blockable_check_not_mate": ("BlockableCheckNotMate", False)}
WAVE2_FLAGS.update(WAVE2_CONTINUITY_FLAGS)
# Spec v6, the hybrid (docs/custom_engine_spec_v6_hybrid.md): HybridMode off and its knobs at the engine's defaults.
# Like the wave 2c flags they are sent only when not default, so a row without them sends what it sent before; a
# row that sets one checks at start-up that the binary advertises it. The mode acts only on the v3 tree: a row
# with the hybrid sets durative_tree false (and sit_gate true, nodur's gate; wave2_flag_options refuses the mode
# with DurativeTree true).
WAVE2_HYBRID_FLAGS = {"hybrid_mode": ("HybridMode", "off"), "hybrid_event_lands": ("HybridEventLands", "all"),
                      "hybrid_max_wait_ms": ("HybridMaxWaitMs", 1000),
                      "hybrid_min_clock_ms": ("HybridMinClockMs", 3000),
                      "hybrid_margin_permille": ("HybridMarginPermille", 20),
                      "hybrid_pass_prior_permille": ("HybridPassPriorPermille", 150)}
WAVE2_FLAGS.update(WAVE2_HYBRID_FLAGS)
# Real rules (docs/real_rules.md): SitPlane always puts 1 in the network's sit plane for every team (any seat may
# wait, whatever the clocks); FiftyMoveDraw false drops the fifty-move draw from the tree, as the arena has none.
# Sent only when not the engine default, like the wave 2c flags.
WAVE2_REAL_RULES_FLAGS = {"sit_plane": ("SitPlane", "lead"), "fifty_move_draw": ("FiftyMoveDraw", True)}
WAVE2_FLAGS.update(WAVE2_REAL_RULES_FLAGS)
# Search options (docs/strength_plan_2026-11-28.md ranks 4, 11 and 12), at the engine's defaults: cPUCT init and base,
# the dynamic FPU and its reduction, policy temperature and the Gumbel root (both older options), variance-scaled
# cPUCT, enhanced checks and root epsilon-greedy (all three off). Sent only when not the engine default, like the
# wave 2c flags, so a row without them sends what it sent before; a row that sets one checks at start-up that the
# binary advertises it.
WAVE2_SEARCH_FLAGS = {"cpuct_init_permille": ("CPUCTInitPermille", 3000), "cpuct_base": ("CPUCTBase", 19652),
                      "fpu_reduction_permille": ("FPUReductionPermille", 1000), "dynamic_fpu": ("DynamicFPU", True),
                      "policy_temperature_permille": ("PolicyTemperaturePermille", 1000),
                      "gumbel_root_search": ("GumbelRootSearch", False),
                      "variance_scaled_cpuct": ("VarianceScaledCpuct", False),
                      "enhanced_checks_permille": ("EnhancedChecksPermille", 0),
                      "root_epsilon_greedy_permille": ("RootEpsilonGreedyPermille", 0),
                      "variance_cpuct_scale_permille": ("VarianceCpuctScalePermille", 850),
                      "enhanced_checks_first_visit": ("EnhancedChecksFirstVisit", False)}
WAVE2_FLAGS.update(WAVE2_SEARCH_FLAGS)
# The time-only run's wait head (docs/time_strength_runs.md sections 8 and 11): UseWaitHead adds the network's "wait"
# output to each board's pass logit; a network without the output plays as before. Sent only when not the engine
# default (false), like the wave 2c flags; a row that sets it checks at start-up that the binary advertises it.
WAVE2_TIME_FLAGS = {"wait_head": ("UseWaitHead", False)}
WAVE2_FLAGS.update(WAVE2_TIME_FLAGS)
TIME_UCI_OPTIONS = frozenset(uci for uci, _ in WAVE2_TIME_FLAGS.values())
# Spec v9: real-rules joint tree (RealJointTree), inline zero-inference wait-node collapse (CollapseWaitNodes),
# and go-nodes early stopping (SmartPruningPermille). Sent only when off their engine defaults.
WAVE2_V9_FLAGS = {"real_joint_tree": ("RealJointTree", False),
                  "collapse_wait_nodes": ("CollapseWaitNodes", False),
                  "smart_pruning_permille": ("SmartPruningPermille", 0)}
WAVE2_FLAGS.update(WAVE2_V9_FLAGS)
V9_UCI_OPTIONS = frozenset(uci for uci, _ in WAVE2_V9_FLAGS.values())
# The ones added with them (CPUCTInitPermille, PolicyTemperaturePermille and GumbelRootSearch are older than wave 2).
SEARCH_UCI_OPTIONS = frozenset({"CPUCTBase", "FPUReductionPermille", "DynamicFPU", "VarianceScaledCpuct",
                                "EnhancedChecksPermille", "RootEpsilonGreedyPermille", "VarianceCpuctScalePermille",
                                "EnhancedChecksFirstVisit"})
# Combo flags and their values (the engine's combo options; probe and priced are specified, not built).
WAVE2_COMBO_VALUES = {"HybridMode": ("off", "gate"), "HybridEventLands": ("all", "sit", "none"),
                      "SitPlane": ("lead", "always")}
# Integer flags and their ranges (the engine's spin limits); every other flag is a check (true/false).
WAVE2_INT_RANGES = {"PassCapK": (1, 64), "TeamTreeReuseToleranceMs": (0, 5000), "JointPlanFreePermille": (0, 1000),
                    "PlanCarryPermille": (0, 1000), "HybridMaxWaitMs": (0, 10000), "HybridMinClockMs": (0, 600000),
                    "HybridMarginPermille": (0, 1000), "HybridPassPriorPermille": (0, 1000),
                    "CPUCTInitPermille": (1, 10000), "CPUCTBase": (1, 1000000000), "FPUReductionPermille": (0, 10000),
                    "PolicyTemperaturePermille": (100, 10000), "EnhancedChecksPermille": (0, 1000),
                    "RootEpsilonGreedyPermille": (0, 1000), "VarianceCpuctScalePermille": (0, 10000),
                    "SmartPruningPermille": (0, 5000)}
HYBRID_UCI_OPTIONS = frozenset({*(uci for uci, _ in WAVE2_HYBRID_FLAGS.values()), "Hybrid"})
# Player-option presets, expanded in Python (no preset option is sent, so option order never matters): "continuity"
# true/false sets the switches it names that the row does not set itself: the three wave 2c fixes and the two
# correctness fixes of the durative diagnosis (D1, D5); the knobs and wait_node_acting_eval (D3, no shown gain) are
# untouched.
WAVE2_PRESETS = {"continuity": ("team_tree_reuse", "joint_plans", "plan_carry", "own_pace_below_root",
                                "blockable_check_not_mate"),
                 # spec v6: "hybrid" true/false sets hybrid_mode gate/off (WAVE2_PRESET_VALUES), unless the row
                 # sets hybrid_mode itself
                 "hybrid": ("hybrid_mode",)}
# What a preset's true/false sets its switches to when they are not checks.
WAVE2_PRESET_VALUES = {"hybrid": {True: "gate", False: "off"}}
# Switches whose engine state carries from one search to the next (the team tree, the carried plans). With one on,
# the process keeps its tree between searches (no ucinewgame per search) and the controller sends one ucinewgame at
# its first search instead. JointPlans works inside one search and does not imply it (spec v5, review change 11).
WAVE2_STATE_FLAGS = ("TeamTreeReuse", "PlanCarry")
# The engine's own preset option: it sets TeamTreeReuse, JointPlans, PlanCarry, OwnPaceBelowRoot and
# BlockableCheckNotMate at once. wave2_flag_options never
# sends it, but a row may pass it raw through engine_options.
CONTINUITY_PRESET_OPTION = "Continuity"
CONTINUITY_UCI_OPTIONS = frozenset({*(uci for uci, _ in WAVE2_CONTINUITY_FLAGS.values()), CONTINUITY_PRESET_OPTION})
# The switches the raw preset sets. A continuity-round binary built before the diagnosis fixes also advertises
# Continuity but sets only the first three there, so a row that sends Continuity raw also needs the binary to
# advertise every switch here (UpstreamHivemindProcess.start), or it would run without D1 and D5.
CONTINUITY_PRESET_SWITCHES = tuple(WAVE2_FLAGS[k][0] for k in WAVE2_PRESETS["continuity"])
TEAM_OPTION = {"T1": "white", "T2": "black"}
MAX_LEAD_MS = 1 << 30

_LOG = logging.getLogger(__name__)


def upstream_available(binary: str = UPSTREAM_BINARY, model: str = UPSTREAM_MODEL) -> bool:
    return os.path.isfile(binary) and os.access(binary, os.X_OK) and os.path.isfile(model)


def lead_ms(clocks_ms: dict, team: str) -> int:
    """``team``'s lead over its diagonal opponents in ms (positive: ahead), as upstream's ``TimeLeadMs`` wants it.
    T1 = A_white + B_black: ``((Aw - Bw) + (Bb - Ab)) / 2``; T2 is the negation."""
    aw, ab, bw, bb = (int(clocks_ms[s]) for s in ("A_white", "A_black", "B_white", "B_black"))
    t1 = ((aw - bw) + (bb - ab)) / 2.0
    lead = int(round(t1 if team == "T1" else -t1))
    return max(-MAX_LEAD_MS, min(MAX_LEAD_MS, lead))


def _moves_made(fen: str, seat: str, start_fullmove: int, start_white_to_move: bool) -> int:
    """Moves ``seat`` has made on its board since the game's start FEN, from the FEN's move counter and side."""
    parts = fen.split()
    white_to_move = parts[1] == "w"
    full = int(parts[5]) if len(parts) > 5 else 1
    plies = 2 * (full - start_fullmove) + (0 if white_to_move else 1) - (0 if start_white_to_move else 1)
    if seat.endswith("white"):
        return (plies + 1) // 2 if start_white_to_move else plies // 2
    return plies // 2 if start_white_to_move else (plies + 1) // 2


class MoveTimeTracker:
    """Per-team and per-seat EMAs of the time one action costs, read off the clocks.

    A seat's clock only runs while it is on turn, so between two observations where the seat is NOT on turn its clock
    drop divided by the moves it made in between is its mean time per move, sitting included (which is what upstream's
    move time means: what an action costs the acting team). Each such sample updates its team's EMA and its seat's
    EMA once per move (``seat_ms``: wave 2's ``SeatPaceMs``). ``default_ms`` stands in until a team has a sample
    (None: use the caller's fallback)."""

    def __init__(self, alpha: float = 0.3, default_ms: int | None = None) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self.alpha = float(alpha)
        self.default_ms = default_ms
        self.ema: dict[str, float] = {}
        self.samples: dict[str, int] = {"T1": 0, "T2": 0}
        self.seat_ema: dict[str, float] = {}
        self.seat_samples: dict[str, int] = {s: 0 for s in SEATS}
        self._start: dict[str, tuple[int, bool]] = {}
        self._last: dict[str, tuple[int, int]] = {}  # seat -> (moves made, clock) at its last off-turn observation

    def observe(self, fens: dict, clocks_ms: dict, to_move: dict) -> None:
        for board in ("A", "B"):
            parts = fens[board].split()
            if board not in self._start:
                self._start[board] = (int(parts[5]) if len(parts) > 5 else 1, parts[1] == "w")
        for seat in SEATS:
            board = BOARD_OF[seat]
            if to_move.get(board) == seat:
                continue  # its clock is running: no clean reading
            start_full, start_white = self._start[board]
            made = _moves_made(fens[board], seat, start_full, start_white)
            clock = int(clocks_ms[seat])
            prev = self._last.get(seat)
            self._last[seat] = (made, clock)
            if prev is None or made <= prev[0]:
                continue
            n = made - prev[0]
            per_move = max(1.0, (prev[1] - clock) / n)
            team = TEAM_OF[seat]
            ema, sema = self.ema.get(team), self.seat_ema.get(seat)
            for _ in range(n):
                ema = per_move if ema is None else (1 - self.alpha) * ema + self.alpha * per_move
                sema = per_move if sema is None else (1 - self.alpha) * sema + self.alpha * per_move
            self.ema[team], self.seat_ema[seat] = ema, sema
            self.samples[team] += n
            self.seat_samples[seat] += n

    def move_ms(self, team: str, fallback: int) -> int:
        v = self.ema.get(team)
        if v is None:
            v = self.default_ms if self.default_ms is not None else fallback
        return max(1, int(round(v)))

    def seat_ms(self, seat: str, fallback: int) -> int:
        """The seat's own EMA; before its first sample its team's (``move_ms``), else ``fallback``."""
        v = self.seat_ema.get(seat)
        return max(1, int(round(v))) if v is not None else self.move_ms(TEAM_OF[seat], fallback)


@dataclass
class RawPolicy:
    value: float
    wdl: tuple[float, float, float]  # win, draw, loss
    board_a: dict[str, float]  # move (engine UCI, "pass") -> prior; empty when not our turn there
    board_b: dict[str, float]
    lines: list[str]


def parse_policy(lines: list[str]) -> RawPolicy:
    value, wdl = 0.0, (0.0, 0.0, 0.0)
    boards: dict[str, dict[str, float]] = {"A": {}, "B": {}}
    current = None
    for line in lines:
        s = line.strip()
        if s.startswith("Value:"):
            value = float(s.split()[1])
        elif s.startswith("WDL:"):
            w, d, l = (float(x) for x in s.split()[1:4])
            wdl = (w, d, l)
        elif s.startswith("Board A"):
            current = "A"
        elif s.startswith("Board B"):
            current = "B"
        elif current and ":" in s and not s.startswith("("):
            mv, p = s.rsplit(":", 1)
            try:
                boards[current][mv.strip()] = float(p)
            except ValueError:
                pass
    return RawPolicy(value, wdl, boards["A"], boards["B"], lines)


class UpstreamHivemindProcess(HivemindProcess):
    """One upstream engine subprocess (``hivemind.bin --model <onnx>``, cwd = upstream engine dir).

    ``coreml``: value of ``HIVEMIND_COREML`` for the engine (None: the engine's default, the Neural Engine on macOS;
    ``"off"`` forces the CPU provider, which matches Python ONNX Runtime CPU to ~1e-6). ``cwd``: the engine dir the
    binary runs in (default upstream's; the wave 2 engine runs in ``WAVE2_ENGINE_DIR``)."""

    def __init__(self, binary: str = UPSTREAM_BINARY, model: str = UPSTREAM_MODEL, *, options: dict | None = None,
                 reset_tree: bool = True, timeout_s: float = 120.0, refs: int = 1,
                 coreml: str | None = None, cwd: str | None = None) -> None:
        super().__init__(binary, model, options=options, reset_tree=reset_tree, timeout_s=timeout_s, refs=refs)
        self.coreml = coreml
        self.cwd = cwd or UPSTREAM_ENGINE_DIR

    def start(self) -> None:
        if self._proc is not None:
            return
        if self.closed:
            raise RuntimeError("UpstreamHivemindProcess is closed")
        if not upstream_available(self.binary, self.model):
            raise FileNotFoundError(f"upstream binary/model missing: {self.binary} / {self.model} "
                                    "(run sh tools/build_upstream.sh)")
        env = dict(os.environ)
        if self.coreml is not None:
            env["HIVEMIND_COREML"] = self.coreml
        from arena.players.fairy import pinned_command, reserved_rest_cpus

        # Spec v8 3.2: in a Fairy job (FAIRY_RESERVED_THREADS set) our engine keeps off the Fairy team's cores.
        cmd = pinned_command([self.binary, "--model", self.model], reserved_rest_cpus())
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                      cwd=self.cwd, env=env)
        threading.Thread(target=self._reader, daemon=True).start()
        self._send("uci")
        handshake: list[str] = []
        self._wait_for(lambda l: l == "uciok", collect=handshake)
        advertised = {l[len("option name "):].split(" type ", 1)[0] for l in handshake if l.startswith("option name ")}
        wanted = {k for k in self.extra_options if k in CONTINUITY_UCI_OPTIONS}
        if CONTINUITY_PRESET_OPTION in wanted:  # a stale binary's preset sets fewer switches than this one's
            wanted.update(CONTINUITY_PRESET_SWITCHES)
        missing = sorted(k for k in wanted if k not in advertised)
        if missing:  # a pre-2c binary would ignore them and the row would measure nothing (spec v5)
            self.close()
            raise RuntimeError(f"{self.binary} does not advertise {missing}: build the wave 2c engine")
        missing = sorted(k for k in self.extra_options if k in HYBRID_UCI_OPTIONS and k not in advertised)
        if missing:  # a pre-2d binary would ignore them: the row would be nodur under another name (spec v6)
            self.close()
            raise RuntimeError(f"{self.binary} does not advertise {missing}: build the wave 2d (hybrid) engine")
        missing = sorted(k for k in self.extra_options if k in SEARCH_UCI_OPTIONS and k not in advertised)
        if missing:  # an older binary would ignore them: the row would measure the default search
            self.close()
            raise RuntimeError(f"{self.binary} does not advertise {missing}: build the strength-plan search engine")
        missing = sorted(k for k in self.extra_options if k in TIME_UCI_OPTIONS and k not in advertised)
        if missing:  # an older binary would ignore it: the time policy's arm would play without its wait head
            self.close()
            raise RuntimeError(f"{self.binary} does not advertise {missing}: build the wait-head engine (fork 1c0cfde)")
        missing = sorted(k for k in self.extra_options if k in V9_UCI_OPTIONS and k not in advertised)
        if missing:
            self.close()
            raise RuntimeError(f"{self.binary} does not advertise {missing}: build the v9 engine")
        if "RecordSearches" in self.extra_options and "RecordSearches" not in advertised:
            self.close()  # a pre-v8 binary would ignore it and record nothing
            raise RuntimeError(f"{self.binary} does not advertise RecordSearches: build the spec v8 engine")
        self._opts = {}
        for k, v in {"Ponder": "false", "BackgroundSearch": "false", "TimeModel": "clock",
                     **self.extra_options}.items():
            self.set_option(k, v)
        self._sync()

    def _set_time(self, team: str, lead: int, team_move_ms: int, opp_move_ms: int, root_move_ms: int) -> None:
        self.set_option("Team", TEAM_OPTION[team])
        self.set_option("TimeLeadMs", int(lead))
        self.set_option("TeamMoveTimeMs", max(1, int(team_move_ms)))
        self.set_option("OpponentMoveTimeMs", max(1, int(opp_move_ms)))
        self.set_option("RootMoveTimeMs", max(0, int(root_move_ms)))

    def search_clock(self, fen_a: str, fen_b: str, *, team: str, nodes: int, lead: int, team_move_ms: int,
                     opp_move_ms: int, root_move_ms: int = 0, multipv: int = 1,
                     options: dict | None = None, new_game: bool = False) -> SearchResult:
        """Joint search for ``team`` under the clock model. ``lead`` is ``TimeLeadMs`` (see ``lead_ms``).
        ``new_game`` sends ``ucinewgame`` before this search even when the process keeps its tree (``reset_tree``
        False): a controller whose engine carries state between searches starts each game clean with it."""
        with self._lock:
            self.start()
            self._set_time(team, lead, team_move_ms, opp_move_ms, root_move_ms)
            self.set_option("MultiPV", int(multipv))
            for k, v in (options or {}).items():
                self.set_option(k, v)
            if self.reset_tree or new_game:
                self._send("ucinewgame")
            self._send(f"position fen {fen_a} | {fen_b}")
            self._sync()
            lines: list[str] = []
            t0 = time.perf_counter()
            self._send(f"go nodes {max(1, int(nodes))}")
            best = self._wait_for(lambda l: l.startswith("bestmove"), collect=lines)
            wall_ms = int((time.perf_counter() - t0) * 1000)
            self._send("stop")  # end the permanent brain
            self._sync()
        return self._parse(lines, best, wall_ms)

    def record(self, command: str) -> list[str]:
        """Spec v8 6.1: one ``record ...`` command (RecordSearches on); returns its ``info string record`` lines."""
        with self._lock:
            self.start()
            lines: list[str] = []
            self._send(f"record {command}")
            self._send("isready")  # the engine answers record commands in order: readyok marks the end
            self._wait_for(lambda l: l == "readyok", collect=lines)
        return [l for l in lines if l.startswith("info string record")]

    def raw_policy(self, fen_a: str, fen_b: str, *, team: str, lead: int, team_move_ms: int, opp_move_ms: int,
                   root_move_ms: int = 0, options: dict | None = None) -> RawPolicy:
        """The engine's own ``policy`` command under exactly the options a search would get."""
        with self._lock:
            self.start()
            self._set_time(team, lead, team_move_ms, opp_move_ms, root_move_ms)
            for k, v in (options or {}).items():
                self.set_option(k, v)
            self._send(f"position fen {fen_a} | {fen_b}")
            self._sync()
            lines: list[str] = []
            self._send("policy")
            self._send("isready")  # policy prints no terminator: readyok marks its end
            self._wait_for(lambda l: l == "readyok", collect=lines)
        return parse_policy(lines)

    def _parse(self, lines: list[str], best: str, wall_ms: int) -> SearchResult:
        return parse_hybrid(lines, parse_continuity(lines, HivemindProcess._parse(lines, best, wall_ms)))

    def search(self, *a, **k):  # our fork's dialect (TimeAdvantage, clocks suffix) does not apply
        raise NotImplementedError("UpstreamHivemindProcess speaks upstream's UCI: use search_clock()")


TEAM_TREE_REUSE_PREFIX = "info string Team tree reuse: "
PLAN_CARRY_PREFIX = "info string Plan carry: "
_REUSED_RE = re.compile(r"^(\d+) visits recovered")
_REFUSED_RE = re.compile(r"^none \(([^)]*)\)")


def parse_continuity(lines: list[str], res: SearchResult) -> SearchResult:
    """Fill ``res.reused_visits``/``reuse_refusal``/``plan_carried`` from the wave 2c info strings (spec v5 fix 1
    step 4 and fix 3 step 4):
    ``Team tree reuse: <visits> visits recovered, clock diff <ms> ms, <pruned> pruned`` or ``... none (<reason>)``;
    ``Plan carry: <board> <move> weight <w>`` (one per biased board) or ``... dropped (<reason>)``. The last reuse
    line wins; engines that print neither leave the defaults (None, None, 0)."""
    for line in lines:
        if line.startswith(TEAM_TREE_REUSE_PREFIX):
            rest = line[len(TEAM_TREE_REUSE_PREFIX):].strip()
            m, r = _REUSED_RE.match(rest), _REFUSED_RE.match(rest)
            if m:
                res.reused_visits, res.reuse_refusal = int(m.group(1)), None
            elif r:
                res.reused_visits, res.reuse_refusal = 0, r.group(1)
        elif line.startswith(PLAN_CARRY_PREFIX):
            rest = line[len(PLAN_CARRY_PREFIX):]
            if " weight " in f" {rest} " and "dropped" not in rest:
                res.plan_carried += 1
    return res


HYBRID_PREFIX = "info string Hybrid: "
_HYBRID_SIT_RE = re.compile(r"^sit boards (A|B|AB|-) event (\S+)/(\S+) mode (\S+)(?: \(([^)]*)\))?")
_HYBRID_CHOSE_RE = re.compile(r"^chose (sit A|sit B|act) .*? \(([^()]*)")
_HYBRID_QV_RE = re.compile(r"q_sit (\S+) q_act (\S+) visits (\d+)/(\d+)")


def parse_hybrid(lines: list[str], res: SearchResult) -> SearchResult:
    """Fill ``res.hybrid`` from the wave 2 engine's spec v6 info strings: ``Hybrid: sit boards <A|B|-> event
    <msA>/<msB> mode <mode> [(<reason>)]`` (the trigger, once per search) and ``Hybrid: chose <sit A|sit B|act>
    q_sit <q> q_act <q> visits <n>/<n> (<reason>[ (assumes event)])`` (only when it fired). Engines that
    print neither leave None."""
    for line in lines:
        if not line.startswith(HYBRID_PREFIX):
            continue
        rest = line[len(HYBRID_PREFIX):].strip()
        m, c = _HYBRID_SIT_RE.match(rest), _HYBRID_CHOSE_RE.match(rest)
        if m:
            board = None if m.group(1) == "-" else m.group(1)
            event = m.group(2) if board == "A" else m.group(3) if board == "B" else "-"
            res.hybrid = {"sit_board": board, "event_ms": int(event) if event.isdigit() else None,
                          "mode": m.group(4), "reason": m.group(5), "chose": None, "choice_reason": None}
        elif c and res.hybrid is not None:
            res.hybrid["chose"], res.hybrid["choice_reason"] = c.group(1), c.group(2).strip()
            qv = _HYBRID_QV_RE.search(rest)
            if qv:  # the root's comparison, for the harness (q in the deciding team's view, visits sit/total)
                try:
                    res.hybrid.update(q_sit=float(qv.group(1)), q_act=float(qv.group(2)),
                                      visits_sit=int(qv.group(3)), visits_total=int(qv.group(4)))
                except ValueError:
                    pass
    return res


MEASURE_WARM_MAX_SEARCHES = 500  # cap on the warm-up searches of warm_ms (a hung or very slow engine still ends)


def measure_upstream_ms_per_node(nodes: int = 800, repeats: int = 3, warm_ms: int = 0, **kw) -> float:
    """Wall ms per *searched* node from startpos (team T1, level lead, 100 ms move times).

    ``warm_ms`` > 0: after the 64-node warm-up, keep searching ``nodes``-node searches (not measured) until that much
    search wall time has passed, then measure. 0 (default) is the old procedure. On PACE an arm measured cold (first
    in its job, the GPU idle before it) read 0.050-0.054 ms/node while the same binary and engine file read 0.043
    when measured warm, as did stock upstream (job 16047669, docs/speed_gap.md)."""
    start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
    p = UpstreamHivemindProcess(**kw)
    try:
        args = dict(team="T1", lead=0, team_move_ms=DEFAULT_MOVE_MS, opp_move_ms=DEFAULT_MOVE_MS)
        p.search_clock(start, start, nodes=64, **args)  # warm-up
        if warm_ms > 0:
            t0 = time.perf_counter()
            for _ in range(MEASURE_WARM_MAX_SEARCHES):
                p.search_clock(start, start, nodes=nodes, **args)
                if (time.perf_counter() - t0) * 1000 >= warm_ms:
                    break
        rs = [p.search_clock(start, start, nodes=nodes, **args) for _ in range(repeats)]
    finally:
        p.close()
    return sum(r.wall_ms for r in rs) / max(1, sum(r.nodes for r in rs))


class UpstreamTeamController:
    """One upstream engine process per team, searching joint actions for both seats (like our centralized
    ``HivemindTeamController``): one search serves both seats when they are asked at the same position.

    Every search sends ``TimeLeadMs`` from the four clocks, ``TeamMoveTimeMs``/``OpponentMoveTimeMs`` from the
    clock-read EMAs (``MoveTimeTracker``; before a team has a sample, this search's own budget stands in, i.e. equal
    speeds), and ``RootMoveTimeMs`` = this search's charged budget in ms. A pass on the seat's board becomes a wait
    that ends when the next move lands (any board) or after ``sit_ms`` (default: the team's move time, at least
    100 ms), then the controller searches again. ``serial`` (default True): the team has one machine.

    ``reuse_tree=True`` keeps the tree between searches (no ``ucinewgame``); off by default so every decision gets
    exactly its budget. Under the arena's seat clocks upstream reuses nothing anyway: 0 of 522 searches started from
    a reused subtree (docs/continuity_baseline.md), because its reuse key includes the clock state.
    """

    kind = "upstream"
    label = "Upstream-v3"

    def __init__(self, team: str, process: UpstreamHivemindProcess, nodes: int = 400,
                 ms_per_node: float = UPSTREAM_MS_PER_NODE, *, clock_k: float | None = None, min_nodes: int = 16,
                 max_nodes: int = 20000, serial: bool = True, sit_ms: int | None = None,
                 charge: str = "searched", ema_alpha: float = 0.3, seed: int = 0) -> None:
        if clock_k is not None and clock_k <= 0:
            raise ValueError(f"clock_k must be > 0, got {clock_k}")
        if charge not in ("searched", "requested"):
            raise ValueError(f"charge must be 'searched' or 'requested', got {charge!r}")
        self.team = team
        self.opp_team = "T2" if team == "T1" else "T1"
        self.process = process
        self.nodes = int(nodes)
        self.ms_per_node = float(ms_per_node)
        self.clock_k = clock_k
        self.min_nodes, self.max_nodes = int(min_nodes), int(max_nodes)
        self.serial = bool(serial)
        self.sit_ms = sit_ms
        self.charge = charge
        self.tracker = MoveTimeTracker(alpha=ema_alpha)
        self._rng = random.Random(f"{seed}:{team}")
        self.searches = 0
        self.passes = 0
        self.no_root_results = 0
        self.fallback_moves = 0
        self.nodes_requested = 0
        self.nodes_searched = 0
        self.last_options: dict = {}
        self._busy_until = 0
        self._cache: tuple[tuple[str, str], SearchResult, int, int] | None = None
        self._seats: dict[str, "UpstreamSeat"] = {}
        self._capped = False  # budget() clamped to max_nodes during the current decision
        # Spec v8 3.2: the wall time of each decision's search(es) next to what the arena clock was charged.
        self.wall_ms_total = 0
        self.charged_ms_total = 0

    def budget(self, clock_ms: int) -> int:
        if self.clock_k is None:
            return self.nodes
        n = int(round(max(0, clock_ms) / self.clock_k / self.ms_per_node))
        self._capped = self._capped or n > self.max_nodes
        return min(self.max_nodes, max(self.min_nodes, n))

    def player(self, seat: str) -> "UpstreamSeat":
        if seat not in self._seats:
            if self._seats:
                self.process.acquire()
            self._seats[seat] = UpstreamSeat(seat, self)
        return self._seats[seat]

    def time_options(self, obs: Observation, budget_ms: int) -> dict:
        self.tracker.observe(obs.fens, obs.clocks_ms, obs.to_move)
        return {"lead": lead_ms(obs.clocks_ms, self.team),
                "team_move_ms": self.tracker.move_ms(self.team, budget_ms),
                "opp_move_ms": self.tracker.move_ms(self.opp_team, budget_ms),
                "root_move_ms": budget_ms}

    def default_sit_ms(self, opts: dict) -> int:
        """How long a pass waits (unless an event wakes it) when ``sit_ms`` is not set: the team's move time."""
        return max(DEFAULT_MOVE_MS, int(opts["team_move_ms"]))

    def _search(self, seat: str, obs: Observation, budget: int, opts: dict) -> tuple[SearchResult, int, int]:
        """One decision's search: (result, nodes requested, nodes searched). The wave 2 controller's think head
        adds a quick look here (both searches' nodes count)."""
        res = self.process.search_clock(obs.fens["A"], obs.fens["B"], team=self.team, nodes=budget, **opts)
        self.searches += 1
        return res, budget, (res.nodes if res.nodes > 0 else budget)

    def decide(self, seat: str, obs: Observation) -> Decision:
        if not obs.legal_moves:
            return Decision(kind="wait", wait_ms=200, stall_reason="no_moves")
        board = BOARD_OF[seat]
        key = (obs.fens["A"], obs.fens["B"])
        cached = self._cache
        if cached and cached[0] == key and _legalize(cached[1].move_for(board), list(obs.legal_moves)):
            res, ready, sit_default = cached[1], cached[2], cached[3]
            think, nodes = max(0, ready - obs.now_ms), 0
            self.tracker.observe(obs.fens, obs.clocks_ms, obs.to_move)
        else:
            eff_clock = int(obs.clocks_ms[seat])
            if self.serial and self.clock_k is not None:
                partner_clocks = [int(obs.clocks_ms[s]) for s in team_seats(self.team) if s != seat]
                if partner_clocks and 0 < min(partner_clocks) < 3000:
                    eff_clock = min(eff_clock, max(250, 2 * min(partner_clocks)))
            budget = self.budget(eff_clock)
            budget_ms = int(round(budget * self.ms_per_node))
            opts = self.time_options(obs, budget_ms)
            self.last_options = dict(opts)
            res, requested, searched = self._search(seat, obs, budget, opts)
            self.nodes_requested += requested
            self.nodes_searched += searched
            charged = searched if self.charge == "searched" else requested
            own = int(round(charged * self.ms_per_node))
            self.wall_ms_total += int(res.wall_ms or 0)
            self.charged_ms_total += own
            queued = max(0, self._busy_until - obs.now_ms) if self.serial else 0
            think, nodes = queued + own, charged
            self._busy_until = obs.now_ms + think
            sit_default = self.default_sit_ms(opts)
            self._cache = (key, res, obs.now_ms + think, sit_default)
            if res.no_root:
                self.no_root_results += 1
                _LOG.error("upstream returned bestmove (none) for %s (%s) with %d legal moves; fenA=%s fenB=%s "
                           "clocks=%s", seat, self.team, len(obs.legal_moves), obs.fens["A"], obs.fens["B"],
                           obs.clocks_ms)
        move = _legalize(res.move_for(board), list(obs.legal_moves))
        if move is None and res.move_for(board) is None and not res.no_root:
            rem_after_think = int(obs.clocks_ms[seat]) - int(think)
            lead = lead_ms(obs.clocks_ms, self.team)
            if not (self.clock_k is not None and rem_after_think <= 1500 and lead < 2500):
                self.passes += 1
                sit = int(self.sit_ms if self.sit_ms is not None else sit_default)
                if self.clock_k is not None and lead < 2500 and rem_after_think > 1500:
                    sit = min(sit, max(1, rem_after_think - 1200))
                return Decision(kind="wait", think_ms=think, wait_ms=think + sit, nodes=nodes, eval=res.q,
                                stall_reason="upstream_pass")
        if move is None:
            self.fallback_moves += 1
            b = parse_board(obs.fens[board])
            move = evaluate_moves(b, list(obs.legal_moves), wanted=None, rng=random.Random(obs.ply))[0].uci
        return Decision(kind="move", uci=move, think_ms=think, nodes=nodes, eval=res.q)


class UpstreamSeat:
    kind = "upstream"

    def __init__(self, seat: str, controller: UpstreamTeamController) -> None:
        self.seat = seat
        self.controller = controller
        self.kind = controller.kind
        c = controller
        self.name = f"{c.label}-{seat}-" + (f"k{c.clock_k:g}" if c.clock_k is not None else f"{c.nodes}n")
        self._closed = False

    def decide(self, obs: Observation) -> Decision:
        self.controller._capped = False
        dec = self.controller.decide(self.seat, obs)
        if self.controller._capped and dec.nodes > 0:
            dec = _dc_replace(dec, capped=True)
        return dec

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            c = self.controller
            if not getattr(c, "_pace_reported", True) and c.searches:
                from arena.players.fairy import append_telemetry

                c._pace_reported = True  # once per controller (game), not once per seat
                append_telemetry({"kind": c.kind, "team": c.team, "searches": c.searches,
                                  "wall_ms_total": c.wall_ms_total, "charged_ms_total": c.charged_ms_total,
                                  "ms_per_node": c.ms_per_node})
            c.process.release()


CONTROLLER_KW = ("clock_k", "min_nodes", "max_nodes", "serial", "sit_ms", "charge", "ema_alpha")


def upstream_team(team: str, *, seed: int = 0, nodes: int = 400, **kw) -> dict:
    """{seat: Player} for one team played by upstream v3 (``kind="upstream"``; the setup is always centralized:
    upstream's engine searches joint actions for a team). Options: ``binary``, ``model``, ``ms_per_node``,
    ``coreml``, ``reuse_tree``, ``engine_options`` and the controller's ``CONTROLLER_KW``."""
    proc = UpstreamHivemindProcess(kw.get("binary") or UPSTREAM_BINARY, kw.get("model") or UPSTREAM_MODEL,
                                   options=kw.get("engine_options"), reset_tree=not kw.get("reuse_tree", False),
                                   coreml=kw.get("coreml"))
    ckw = {k: kw[k] for k in CONTROLLER_KW if kw.get(k) is not None}
    ctl = UpstreamTeamController(team, proc, nodes=nodes,
                                 ms_per_node=float(kw.get("ms_per_node") or UPSTREAM_MS_PER_NODE), seed=seed, **ckw)
    return {s: ctl.player(s) for s in team_seats(team)}


# ---------------------------------------------------------------------------------------------- wave 2


def seat_values(values: dict) -> str:
    """``"<Aw> <Ab> <Bw> <Bb>"`` (whole ms, >= 0), the seat order of ``SeatClocksMs``/``SeatPaceMs``/``SeatElapsedMs``."""
    return " ".join(str(max(0, int(round(values[s])))) for s in SEATS)


def expand_wave2_presets(overrides: dict) -> dict:
    """``overrides`` with each preset of ``WAVE2_PRESETS`` replaced by the switches it names. A switch the row sets
    itself (not None) wins over the preset, so ``{"continuity": true, "joint_plans": false}`` is fixes 1 and 3."""
    out = {k: v for k, v in overrides.items() if k not in WAVE2_PRESETS}
    for preset, keys in WAVE2_PRESETS.items():
        v = overrides.get(preset)
        if v is None:
            continue
        if not isinstance(v, bool):
            raise ValueError(f"{preset} must be true or false, got {v!r}")
        for key in keys:
            if out.get(key) is None:
                out[key] = WAVE2_PRESET_VALUES.get(preset, {}).get(v, v)
    return out


def wave2_flag_options(**overrides) -> dict:
    """The wave 2 engine flags as UCI options; ``overrides`` (player option names of ``WAVE2_FLAGS`` or a preset of
    ``WAVE2_PRESETS``, None = keep) switch single flags for ablation rows. The wave 2c flags
    (``WAVE2_CONTINUITY_FLAGS``) appear only when set to something other than the engine's default."""
    bad = set(overrides) - set(WAVE2_FLAGS) - set(WAVE2_PRESETS)
    if bad:
        raise ValueError(f"unknown wave 2 flag(s) {sorted(bad)}; expected some of "
                         f"{sorted(WAVE2_FLAGS) + sorted(WAVE2_PRESETS)}")
    overrides = expand_wave2_presets(overrides)
    out = {}
    for key, (uci, value) in WAVE2_FLAGS.items():
        v = overrides.get(key)
        out[uci] = value if v is None else v
    for uci, (lo, hi) in WAVE2_INT_RANGES.items():
        k = out[uci]
        name = next(key for key, (u, _) in WAVE2_FLAGS.items() if u == uci)
        try:
            n = None if isinstance(k, bool) else int(k)
        except (TypeError, ValueError):
            n = None
        if n is None or not lo <= n <= hi:
            raise ValueError(f"{name} must be in {lo}..{hi}, got {k!r}")
        out[uci] = n
    for uci, values in WAVE2_COMBO_VALUES.items():
        if out[uci] not in values:
            name = next(key for key, (u, _) in WAVE2_FLAGS.items() if u == uci)
            raise ValueError(f"{name} must be one of {values}, got {out[uci]!r}")
    for uci in out:
        if uci not in WAVE2_INT_RANGES and uci not in WAVE2_COMBO_VALUES and not isinstance(out[uci], bool):
            raise ValueError(f"{uci} must be true or false, got {out[uci]!r}")
    if out["HybridMode"] != "off" and out["DurativeTree"] is True:
        # The hybrid adds a root sit to the v3 tree; the engine would only say it is inert.
        raise ValueError("hybrid_mode needs durative_tree false (the hybrid acts on the v3 tree only)")
    if out["HybridMode"] == "off" and any(out[u] != d for u, d in list(WAVE2_HYBRID_FLAGS.values())[1:]):
        raise ValueError("a hybrid knob needs hybrid_mode gate")
    if out["RealJointTree"] is True and out["DurativeTree"] is True:
        raise ValueError("real_joint_tree needs durative_tree false")
    if out["RealJointTree"] is True and out["HybridMode"] != "off":
        raise ValueError("real_joint_tree cannot be combined with hybrid_mode")
    if out["CollapseWaitNodes"] is True and out["DurativeTree"] is False:
        raise ValueError("collapse_wait_nodes needs durative_tree true")
    for uci, default in (*WAVE2_CONTINUITY_FLAGS.values(), *WAVE2_HYBRID_FLAGS.values(),
                         *WAVE2_REAL_RULES_FLAGS.values(), *WAVE2_SEARCH_FLAGS.values(),
                         *WAVE2_TIME_FLAGS.values(), *WAVE2_V9_FLAGS.values()):
        if out[uci] == default and type(out[uci]) is type(default):
            del out[uci]
    return out


def wave2_carries_state(options: dict) -> bool:
    """True when the engine options (``wave2_flag_options`` output, plus any ``engine_options``) switch on a fix whose
    state carries between searches (``WAVE2_STATE_FLAGS``). They are read in the order the engine receives them, so
    the raw ``Continuity`` preset sets both switches and a later explicit switch overrides it, as in the engine."""
    state = dict.fromkeys(WAVE2_STATE_FLAGS, False)
    for uci, value in options.items():
        on = str(value).lower() == "true"
        if uci == CONTINUITY_PRESET_OPTION:
            if str(value).lower() in ("true", "false"):
                state = dict.fromkeys(WAVE2_STATE_FLAGS, on)
        elif uci in state:
            state[uci] = on
    return any(state.values())


def seat_on_turn_ms(obs: Observation) -> dict:
    """{seat: ms} since the last landing on the board of the seat on turn there (``now - last landing``: how long
    that board has been handed to it), 0 for the seats not on turn and for every seat when the observation has no
    landing times. Self-play's board elapsed (``SeatClockGame::board_elapsed_ms``), not its ``SeatElapsedMs``."""
    out = {s: 0 for s in SEATS}
    if obs.last_move_ms is not None:
        for board, seat in obs.to_move.items():
            if seat in out:
                out[seat] = max(0, int(obs.now_ms) - int(obs.last_move_ms[board]))
    return out


# An opponent seat on turn that has gone SIT_INFER_FACTOR x its expected thinking time without moving is taken to be
# sitting. The arena, like a human, sees only that seat's clock running, not whether it thinks or waits; without
# this the tree prices that seat as landing at max(1, pace - elapsed) ms, so waiting it out looks free and the engine
# sits into sit-offs it loses on the lower clock (spec v4 sit-off rule: the lower clock must move). The expected time
# is min(seat pace, that seat's own budget): a pace EMA counts that seat's earlier sits too and runs high, while both
# arms think about clock / clock_k, so the budget is the seat's own clock at its decision start (now + elapsed) /
# clock_k (this search's budget only without clock_k). When the other team is on turn on both boards it is doubled:
# a serial brain searches its second seat after the first (queued + own). Our own budget is not the opponent's: with
# it, an opponent with more clock than us read as sitting exactly when we were behind (review finding).
# A wave 2 pass also re-checks after SIT_INFER_FACTOR x budget (default_sit_ms):
# a sitting opponent lands nothing, so no event would wake us before RULES v3 adjudicates the sit-off (5 s), and
# the seat's clock runs whether it sits or searches.
# Spec v7 4.1 (audit #3): ``clock_k`` there is OUR pace, so an opponent that thinks slower than we do reads as
# sitting while it still thinks. ``opp_k`` gives each opponent seat its own pace (the wave 2 controller's
# ``opp_sit_pace``: "observed" estimates it from that seat's landed decisions, ``OppPaceEstimator``; "fixed" takes
# ``opp_clock_k``); None (and "own_k", the default) keeps the old rule bit for bit. Self-play needs no change: its
# C++ side (SeatClockGame) hands the engine the true SeatSitting/SeatElapsedMs and observed paces, and nothing there
# mirrors this estimate; tools/strength_harness.py, the only other caller, keeps the default.
SIT_INFER_FACTOR = 1.5


def seat_decisions(obs: Observation, team: str, paces: dict, budget_ms: int,
                   factor: float = SIT_INFER_FACTOR, clock_k: float | None = None, *,
                   opp_k: dict | None = None) -> tuple[dict, dict]:
    """``({seat: SeatElapsedMs}, {seat: SeatSitting})`` with self-play's meaning (``SeatClockGame``,
    ``engine/src/tools/seat_clock_game.h`` in wave2-hivemind; durative diagnosis D4), inferred from what the arena
    sees. Self-play sends both for the other team's seats on turn only: ``elapsed_ms`` = ms since the seat's
    current decision began, which is when its board was handed to it (``come_on_turn``) or when a pass of its own
    ended (1 ms after the next landing on the other board, ``landed``, or at its cap); a sitting seat's decision
    begins at its wake time, so it reads 0 while it sits (``commit_pass``), and ``sitting`` stays 1 from its pass to
    its next move.

    The arena cannot see an opponent pass, so for each seat of the other team on turn, with ``L`` its board's last
    landing and ``L'`` the other board's: it is sitting when the time since ``L`` exceeds its sit threshold,
    ``factor x min(its pace, its budget)``, the budget being its clock at ``L`` (its clock + elapsed) / ``clock_k``
    (``budget_ms`` without ``clock_k``), doubled while the other team is on turn on both boards; or when ``L'``
    came after ``L`` and the seat had by then already gone past that threshold. That landing woke it, but in
    self-play ``landed`` moves only its decision start (to ``L' + 1``) and leaves ``sitting_`` set: only
    ``commit_move`` clears it, so at the landing instant self-play sends sitting 1, elapsed 0, and a woken seat that
    passes again stays at 1. The arena cannot tell a re-pass from a woken seat that thinks about a move (self-play:
    sitting 0, elapsed since ``L' + 1``), so a seat once inferred sitting stays sitting until its own board lands.
    A sitting seat sends elapsed 0, as in self-play (its decision starts at its wake, which is never in the past
    while it sits). A seat that thought through a landing on the other board keeps its start at ``L``.

    Our own seats: sitting 0, elapsed ``seat_on_turn_ms`` (the tree ignores the root team's elapsed; through UCI the
    wide planes read it as the board's time since its last landing, self-play's ``boardElapsedMs``). All 0 when
    the observation has no landing times.

    ``opp_k`` ({seat: k}, spec v7 4.1): a seat in it uses its own ``k`` in place of ``clock_k`` for its budget
    (clock at ``L`` / ``opp_k[seat]``); seats not in it, and every seat when it is None, keep ``clock_k``."""
    elapsed = seat_on_turn_ms(obs)
    sitting = {s: 0 for s in SEATS}
    if obs.last_move_ms is None:
        return elapsed, sitting
    now = int(obs.now_ms)
    on_turn = {b: s for b, s in obs.to_move.items() if s in sitting and TEAM_OF[s] != team}

    def threshold(seat: str, start: int) -> float:
        k = opp_k[seat] if opp_k is not None and seat in opp_k else clock_k
        if k:
            own = (max(0, int(obs.clocks_ms[seat])) + max(0, now - start)) / float(k)
        else:
            own = float(budget_ms)
        if len(on_turn) == 2:
            own *= 2
        return factor * max(1.0, min(float(paces[seat]), own))

    for board, seat in on_turn.items():
        handed = int(obs.last_move_ms[board])
        woke = int(obs.last_move_ms["B" if board == "A" else "A"])
        since = max(0, now - handed)
        sat_before_wake = woke > handed and woke - handed > threshold(seat, handed)
        if sat_before_wake or since > threshold(seat, handed):
            sitting[seat], elapsed[seat] = 1, 0
        else:
            elapsed[seat] = since
    return elapsed, sitting


def seat_elapsed_ms(obs: Observation, team: str, paces: dict, budget_ms: int,
                    factor: float = SIT_INFER_FACTOR, clock_k: float | None = None) -> dict:
    """{seat: ms} for ``SeatElapsedMs``, self-play's meaning (``seat_decisions``)."""
    return seat_decisions(obs, team, paces, budget_ms, factor, clock_k)[0]


def seat_sitting(obs: Observation, team: str, paces: dict, budget_ms: int,
                 factor: float = SIT_INFER_FACTOR, clock_k: float | None = None) -> dict:
    """{seat: 0/1} for ``SeatSitting`` (``seat_decisions``): 1 for a seat of the other team on turn that has gone
    longer than its sit threshold since its current decision began; 0 for every other seat (the engine ignores
    our own)."""
    return seat_decisions(obs, team, paces, budget_ms, factor, clock_k)[1]


# Wave 2b: the UCI names of the seats' pockets (SeatArrivalsMs) and how long a landing counts as recent (the engine's
# RECENT_LANDING_WINDOW_MS; older ones are dropped by the engine too).
UCI_SEAT = {"A_white": "Aw", "A_black": "Ab", "B_white": "Bw", "B_black": "Bb"}
ARRIVAL_WINDOW_MS = 5000
POCKET_PIECES = "PNBRQ"


def fen_pockets(fen: str) -> dict:
    """{"white": {piece: n}, "black": {piece: n}} of a crazyhouse FEN's ``[...]`` pocket (P N B R Q; kings and
    anything else ignored). A FEN without brackets has empty pockets."""
    board = fen.split()[0] if fen else ""
    inside = board[board.find("[") + 1:board.find("]")] if "[" in board and "]" in board else ""
    out = {"white": {p: 0 for p in POCKET_PIECES}, "black": {p: 0 for p in POCKET_PIECES}}
    for ch in inside:
        if ch.upper() in POCKET_PIECES:
            out["white" if ch.isupper() else "black"][ch.upper()] += 1
    return out


class PocketLandingTracker:
    """Recent pocket landings for ``SeatArrivalsMs``, inferred from the pockets the controller sees: a piece more in a
    seat's pocket than at the previous observation landed when the last move landed on the other board (the capture
    that sent it), else at ``now``. Only the arena's observations at our own decisions are seen, so two captures on
    the other board between them both get the later landing time, and a capture undone by a drop of the same piece
    in between is missed; the landings themselves are exact otherwise. The first observation (and a clock going
    back: a new game) only records the pockets."""

    def __init__(self, window_ms: int = ARRIVAL_WINDOW_MS) -> None:
        self.window_ms = int(window_ms)
        self._pockets: dict | None = None
        self._now = None
        self.landings: list[tuple[int, str, str]] = []  # (landed at ms, seat, piece)

    def observe(self, fens: dict, now_ms: int, last_move_ms: dict | None = None) -> None:
        now = int(now_ms)
        if self._now is not None and now < self._now:
            self._pockets, self.landings = None, []
        pockets = {}
        for board in ("A", "B"):
            parsed = fen_pockets(fens[board])
            for color in ("white", "black"):
                pockets[f"{board}_{color}"] = parsed[color]
        if self._pockets is not None:
            for seat in SEATS:
                other = "B" if BOARD_OF[seat] == "A" else "A"
                landed = now if last_move_ms is None else min(now, int(last_move_ms[other]))
                for piece in POCKET_PIECES:
                    for _ in range(pockets[seat][piece] - self._pockets[seat][piece]):
                        self.landings.append((landed, seat, piece))
        self._pockets, self._now = pockets, now
        self.landings = [x for x in self.landings if now - x[0] < self.window_ms]

    def value(self, now_ms: int) -> str:
        """``SeatArrivalsMs``: ``"<pocket>:<piece>:<ms_ago>,..."``, newest first; "" when nothing landed lately."""
        now = int(now_ms)
        recent = sorted((x for x in self.landings if 0 <= now - x[0] < self.window_ms), key=lambda x: -x[0])
        return ",".join(f"{UCI_SEAT[seat]}:{piece}:{now - at}" for at, seat, piece in recent)


# Spec v7 4.1: the wave 2 controller's ``opp_sit_pace`` values, and the observed estimator's window and minimum.
OPP_SIT_PACES = ("own_k", "observed", "fixed")
OPP_PACE_WINDOW = 12
OPP_PACE_MIN_SAMPLES = 3
OPP_PACE_QUANTILE = 0.75
# Fallback levels of OppPaceEstimator.estimate, in order (telemetry keys).
OPP_PACE_LEVELS = ("seat", "seat_q75", "team", "opp_clock_k", "own_k")


def _quantile(xs: list, q: float) -> float:
    """Linear-interpolated quantile (numpy's default) of a non-empty list."""
    v = sorted(float(x) for x in xs)
    pos = (len(v) - 1) * float(q)
    lo = int(pos)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


class OppPaceEstimator:
    """Per opponent seat, the pace ``k`` it plays at (think time = clock / k), from its landed decisions (spec v7
    4.1, audit #3).

    A decision's sample is ``(clock_at_handoff_ms, think_ms)``: handoff is the landing that put the seat on turn (its
    board's previous landing), think its own landing minus that. The arena only shows the seat's clock, which runs
    only while it is on turn and has no increment, so two off-turn readings with exactly one move of the seat between
    them give both: the earlier reading is its clock at the handoff (it stood still since), the drop is its think
    (lag and minimum move time included, as in the observed paces the threshold compares with). Readings with more
    than one move between them are skipped (which decision took how long is unknown). A decision during which
    ``seat_decisions`` called the seat sitting (``mark_sitting``) is tagged ``sat``: it took a sit's time, not a
    think's.

    ``estimate``: median of ``clock_at_handoff / max(1, think)`` over the last ``OPP_PACE_WINDOW`` untagged samples;
    with fewer than ``OPP_PACE_MIN_SAMPLES`` untagged, the 75th percentile of all its samples (sits read slow, so a
    high quantile skips them); with fewer samples than that, the same two rules on the opponent team's pooled
    samples; then ``opp_clock_k``; then our own ``clock_k`` (the old rule)."""

    def __init__(self, team: str, window: int = OPP_PACE_WINDOW, min_samples: int = OPP_PACE_MIN_SAMPLES,
                 quantile: float = OPP_PACE_QUANTILE) -> None:
        self.opp_team = "T2" if team == "T1" else "T1"
        self.seats = tuple(s for s in SEATS if TEAM_OF[s] == self.opp_team)
        self.window, self.min_samples, self.quantile = int(window), int(min_samples), float(quantile)
        self.samples: dict[str, list[tuple[int, int, bool]]] = {s: [] for s in self.seats}  # (clock, think, sat)
        self._start: dict[str, tuple[int, bool]] = {}
        self._last: dict[str, tuple[int, int]] = {}  # seat -> (moves made, clock) at its last off-turn reading
        self._sat: dict[str, set[int]] = {s: set() for s in self.seats}  # decisions (moves made before) sat in

    def _made(self, fens: dict, seat: str) -> int:
        board = BOARD_OF[seat]
        if board not in self._start:
            parts = fens[board].split()
            self._start[board] = (int(parts[5]) if len(parts) > 5 else 1, parts[1] == "w")
        start_full, start_white = self._start[board]
        return _moves_made(fens[board], seat, start_full, start_white)

    def observe(self, fens: dict, clocks_ms: dict, to_move: dict) -> None:
        for seat in self.seats:
            made = self._made(fens, seat)
            if to_move.get(BOARD_OF[seat]) == seat:
                continue  # its clock is running: no clean reading
            clock = int(clocks_ms[seat])
            prev = self._last.get(seat)
            self._last[seat] = (made, clock)
            if prev is not None and made == prev[0] + 1:
                self.samples[seat].append((prev[1], max(0, prev[1] - clock), prev[0] in self._sat[seat]))
                self._sat[seat].discard(prev[0])

    def mark_sitting(self, fens: dict, to_move: dict, sitting: dict) -> None:
        """Tag the current decision of each opponent seat on turn that ``sitting`` calls sitting."""
        for seat in self.seats:
            if sitting.get(seat) and to_move.get(BOARD_OF[seat]) == seat:
                self._sat[seat].add(self._made(fens, seat))

    def _rule(self, samples: list) -> tuple[float, str] | None:
        ratios = [c / max(1, t) for c, t, _ in samples]
        untagged = [c / max(1, t) for c, t, sat in samples if not sat][-self.window:]
        if len(untagged) >= self.min_samples:
            return statistics.median(untagged), "seat"
        if len(ratios) >= self.min_samples:
            return _quantile(ratios, self.quantile), "seat_q75"
        return None

    def estimate(self, seat: str, opp_clock_k: float | None = None,
                 own_k: float | None = None) -> tuple[float | None, str]:
        """(k, level) for ``seat``, level one of ``OPP_PACE_LEVELS``; k None only at "own_k" without a clock_k."""
        got = self._rule(self.samples[seat])
        if got is not None:
            return got
        pooled = [x for s in self.seats for x in self.samples[s]]
        got = self._rule(pooled)
        if got is not None:
            return got[0], "team"
        if opp_clock_k:
            return float(opp_clock_k), "opp_clock_k"
        return (float(own_k) if own_k else None), "own_k"


class Wave2TeamController(UpstreamTeamController):
    """The wave 2 engine (spec v4 durative tree in upstream v3) as a team brain: everything ``UpstreamTeamController``
    sends, plus per search ``SeatClocksMs`` (the arena's four clocks, current at ``now``: the on-turn seats are
    already charged their thinking so far), ``SeatPaceMs`` (per-seat EMA of observed action times; a seat without a
    sample uses its team's EMA, then this search's budget), ``SeatElapsedMs`` and ``SeatSitting``
    (``seat_decisions``: self-play's meaning, inferred; an opponent seat on turn well past its expected thinking
    time since its decision began is sitting, so the sit-off rule applies, and sends elapsed 0) and
    ``SeatArrivalsMs`` (``PocketLandingTracker``: pieces that landed in each pocket in the last 5 s; the wide planes
    read them only with a wave 2b wide network; without InstantTransfer any network's tree holds an opponent seat's
    landings younger than its elapsed time as not yet droppable). The flags
    (``WAVE2_FLAGS``) are set once when the engine starts (``engine_options``).

    A pass waits ``min(PassCapK, SIT_INFER_FACTOR) x`` this search's budget unless an event (a landing on either
    board) wakes it first: the tree's "a pass lasts until the next event on the other board, capped at k x
    RootMoveTimeMs", re-checked sooner because a sitting opponent lands nothing; ``sit_ms`` overrides it.

    ``RootMoveTimeMs`` (what each of our actions costs in the tree) is ``max(budget, root_min_ms) + root_lag_ms``:
    under arena rules v3 a landing costs at least ``min_move_ms`` (100) plus a lag of 0..150 ms (mean 75), so the
    wave 2 pool sets 100 and 75; the opponents' paces, read off the clocks, already include both. Both 0 (the
    default) send the bare budget. ``SeatElapsedMs`` was ``now - last landing`` on the board until durative
    diagnosis D4 (docs/durative_diagnosis.md): for a sitting opponent the tree then landed it at
    ``max(1, pace - elapsed)``, often 1 ms, where self-play (and so training) lands it a full pace later.

    Spec v7 (both off by default, so a row without them sends exactly what it sent before):
    ``opp_sit_pace`` picks the pace in each opponent seat's sit threshold (``seat_decisions``' ``opp_k``):
    ``"own_k"`` our own ``clock_k`` (the old rule), ``"observed"`` that seat's pace read off its landed decisions
    (``OppPaceEstimator``; ``opp_clock_k`` is its first fallback), ``"fixed"`` ``opp_clock_k`` for both seats.
    ``think_head`` (learned time policy, 4.2): before each new search a ``QUICK_LOOK_NODES`` look under the same
    options reads the network's ``think_gain`` for the deciding seat's board, and the main search gets
    ``arena.think_policy.budget(clock budget, p, ...)`` nodes; both searches are charged (nodes and time). Without a
    ``think_gain`` line the clock budget is used unchanged (``think_head_missing``). ``RootMoveTimeMs`` stays the
    clock budget's, for both searches. ``telemetry()`` returns these counters with the hybrid and continuity ones."""

    kind = "wave2"
    label = "Wave2"

    def __init__(self, team: str, process: UpstreamHivemindProcess, nodes: int = 400,
                 ms_per_node: float = WAVE2_MS_PER_NODE, *, pass_cap_k: int = 8, root_min_ms: int = 0,
                 root_lag_ms: int = 0, new_game_at_start: bool = False, opp_sit_pace: str = "own_k",
                 opp_clock_k: float | None = None, think_head: bool = False, record: bool = False,
                 **kw) -> None:
        super().__init__(team, process, nodes, ms_per_node, **kw)
        # Spec v8 6.2: keep the HDST record of each main search the decision is made from (RecordSearches).
        if not isinstance(record, bool):
            raise ValueError(f"record must be true or false, got {record!r}")
        if record and think_head:
            raise ValueError("record is refused with think_head (exploiter data is played at equal pace)")
        self.record = record
        self.records_kept = 0
        self.records_dropped = 0
        self.record_errors = 0
        self._record_key: tuple[str, str] | None = None
        self._record_passed: set[str] = set()  # boards the last kept search passed on
        # Pace telemetry (ARENA_PACE_TELEMETRY): written once, when the first seat closes.
        self._pace_reported = False
        self.pass_cap_k = int(pass_cap_k)
        if root_min_ms < 0 or root_lag_ms < 0:
            raise ValueError(f"root_min_ms and root_lag_ms must be >= 0, got {root_min_ms}, {root_lag_ms}")
        self.root_min_ms, self.root_lag_ms = int(root_min_ms), int(root_lag_ms)
        # Spec v7 4.1: the opponents' pace in the sit threshold.
        if opp_sit_pace not in OPP_SIT_PACES:
            raise ValueError(f"opp_sit_pace must be one of {OPP_SIT_PACES}, got {opp_sit_pace!r}")
        if opp_clock_k is not None:
            if isinstance(opp_clock_k, bool) or not isinstance(opp_clock_k, (int, float)) or not opp_clock_k > 0:
                raise ValueError(f"opp_clock_k must be a number > 0, got {opp_clock_k!r}")
            if opp_sit_pace == "own_k":
                raise ValueError("opp_clock_k needs opp_sit_pace 'observed' or 'fixed' (own_k ignores it)")
        elif opp_sit_pace == "fixed":
            raise ValueError("opp_sit_pace 'fixed' needs opp_clock_k")
        self.opp_sit_pace = opp_sit_pace
        self.opp_clock_k = None if opp_clock_k is None else float(opp_clock_k)
        self.opp_pace = OppPaceEstimator(team)
        self.opp_k_estimates: dict[str, float] = {}  # last k used per opponent seat (observed, fixed)
        self.opp_k_levels: dict[str, int] = dict.fromkeys(OPP_PACE_LEVELS, 0)  # observed: estimates per level
        # Spec v7 4.2: the learned time policy. Imported only when on, so a missing module matters only then.
        if not isinstance(think_head, bool):
            raise ValueError(f"think_head must be true or false, got {think_head!r}")
        self.think_head = think_head
        self._think_policy = None
        if think_head:
            from arena import think_policy

            self._think_policy = think_policy
        self.think_looks = 0  # quick looks run
        self.think_head_missing = 0  # looks without a think_gain line (clock budget used unchanged)
        self.think_gain_sum = 0.0  # sum of the p values used (mean = sum / (looks - missing))
        self.think_scale_sum = 0.0  # sum of their budget scales
        self.landings = PocketLandingTracker()
        # Wave 2c (spec v5): with an engine that keeps its tree between searches, one ucinewgame at this
        # controller's first search starts the game with no tree and no carried plan. Telemetry per search.
        self.new_game_at_start = bool(new_game_at_start)
        self._new_game_pending = self.new_game_at_start
        self.reuse_hits = 0  # searches that adopted a node of the team tree
        self.reused_visits = 0  # visits those searches recovered
        self.reuse_refusals: dict[str, int] = {}  # "none (<reason>)" lines by reason
        self.plan_carries = 0  # boards whose carried plan biased a root
        # Spec v6 (the hybrid): searches whose trigger fired, hybrid sits kept, and hybrid sits whose event did not
        # land by the wake. ``_hybrid_wait``: the last kept sit (our seat, the event board, that board's last
        # landing then); ``_missed``: event seats marked sitting until their board lands ({seat: that landing}).
        self.hybrid_triggers = 0
        self.hybrid_sits = 0
        self.hybrid_missed = 0
        self._hybrid_wait: tuple[str, str, int] | None = None
        self._missed: dict[str, int] = {}

    def time_options(self, obs: Observation, budget_ms: int) -> dict:
        opts = super().time_options(obs, budget_ms)  # observes the clocks first
        paces = {s: self.tracker.seat_ms(s, budget_ms) for s in SEATS}
        self.landings.observe(obs.fens, obs.now_ms, obs.last_move_ms)
        opp_k = self._opp_k(obs)
        elapsed, sitting = seat_decisions(obs, self.team, paces, budget_ms, clock_k=self.clock_k, opp_k=opp_k)
        # Spec v6: an event seat a hybrid sit waited for in vain is sitting until its board lands (then T3 fails
        # and the gate makes us move), whatever seat_decisions infers.
        for seat, landed in list(self._missed.items()):
            board = BOARD_OF[seat]
            if obs.last_move_ms is None or int(obs.last_move_ms[board]) != landed or obs.to_move.get(board) != seat:
                del self._missed[seat]
            else:
                sitting[seat], elapsed[seat] = 1, 0
        if self.opp_sit_pace == "observed":
            self.opp_pace.mark_sitting(obs.fens, obs.to_move, sitting)
        opts["options"] = {
            "SeatClocksMs": seat_values(obs.clocks_ms),
            "SeatPaceMs": seat_values(paces),
            "SeatElapsedMs": seat_values(elapsed),
            "SeatSitting": seat_values(sitting),
            "SeatArrivalsMs": self.landings.value(obs.now_ms),
        }
        opts["root_move_ms"] = max(int(budget_ms), self.root_min_ms) + self.root_lag_ms
        if self._new_game_pending:
            opts["new_game"] = True
            self._new_game_pending = False
        return opts

    def _opp_k(self, obs: Observation) -> dict | None:
        """Spec v7 4.1: ``seat_decisions``' ``opp_k`` for the opponent seats on turn (None for "own_k"). A seat
        whose estimate falls through to our own clock_k without one is left out (the old budget rule)."""
        if self.opp_sit_pace == "own_k":
            return None
        if self.opp_sit_pace == "observed":
            self.opp_pace.observe(obs.fens, obs.clocks_ms, obs.to_move)
        out = {}
        for board, seat in obs.to_move.items():
            if TEAM_OF.get(seat) != self.opp_pace.opp_team:
                continue
            if self.opp_sit_pace == "fixed":
                k = self.opp_clock_k
            else:
                k, level = self.opp_pace.estimate(seat, self.opp_clock_k, self.clock_k)
                self.opp_k_levels[level] += 1
            if k is not None:
                out[seat] = self.opp_k_estimates[seat] = float(k)
        return out

    def _search(self, seat: str, obs: Observation, budget: int, opts: dict) -> tuple[SearchResult, int, int]:
        """Spec v7 4.2: with ``think_head``, a quick look reads ``think_gain`` and scales the main budget."""
        tp = self._think_policy
        team_min_clock = min(int(obs.clocks_ms[s]) for s in team_seats(self.team))
        if tp is None or (self.serial and self.clock_k is not None and 0 < team_min_clock < 3000):
            out = super()._search(seat, obs, budget, opts)
            if self.record:
                self._record_search(seat, obs, out[0])
            return out
        look = self.process.search_clock(obs.fens["A"], obs.fens["B"], team=self.team, nodes=tp.QUICK_LOOK_NODES,
                                         **opts)
        self.think_looks += 1
        p = None
        if look.think_gain is None or look.no_root:
            self.think_head_missing += 1
        else:
            p = min(1.0, max(0.0, float(look.think_gain[0 if BOARD_OF[seat] == "A" else 1])))
            self.think_gain_sum += p
            self.think_scale_sum += tp.scale(p)
            if round(budget * tp.scale(p)) - tp.QUICK_LOOK_NODES > self.max_nodes:
                self._capped = True
        main = tp.budget(budget, p, self.min_nodes, self.max_nodes)
        main_opts = {k: v for k, v in opts.items() if k != "new_game"}  # the look already started the game
        res = self.process.search_clock(obs.fens["A"], obs.fens["B"], team=self.team, nodes=main, **main_opts)
        self.searches += 1
        looked = look.nodes if look.nodes > 0 else tp.QUICK_LOOK_NODES
        return res, tp.QUICK_LOOK_NODES + main, looked + (res.nodes if res.nodes > 0 else main)

    def _record_search(self, seat: str, obs: Observation, res: SearchResult) -> None:
        """Spec v8 6.2: keep this main search's record, numbered by the game's ply, unless it re-looks at the
        position of the last kept one (a sitting seat searching again) or found no root; else drop it. The search
        where a seat that passed there stops sitting and moves is kept (the pass->move transition, audit
        2026-11-17 #12: the decisive sample)."""
        key = (obs.fens["A"], obs.fens["B"])
        board = BOARD_OF[seat]
        transition = key == self._record_key and board in self._record_passed and res.move_for(board) is not None
        if res.no_root or (key == self._record_key and not transition):
            self.process.record("drop")
            self.records_dropped += 1
            return
        lines = self.process.record(f"keep {int(obs.ply)}")
        if any("record error" in l for l in lines):
            self.record_errors += 1
            _LOG.warning("record keep failed for %s: %s", self.team, lines)
            return
        self._record_key = key
        self._record_passed = {b for b in ("A", "B") if res.move_for(b) is None}
        self.records_kept += 1

    def finish_record(self, outcome: int, end: str, path: str, decisions: int | None = None) -> dict:
        """Spec v8 6.2: finish the game's kept records (``outcome`` -1/0/1 for this team; ``end`` normal, resigned
        or discard; ``decisions`` = the game's plies, for moves-left as self-play's league games) and save them to
        ``path`` as one HDST chunk (the engine writes it atomically). Returns {"records": n, "path": path or None}."""
        if not self.record:
            raise RuntimeError("finish_record needs record=True")
        if outcome not in (-1, 0, 1) or end not in ("normal", "resigned", "discard"):
            raise ValueError(f"finish_record: outcome -1/0/1 and end normal/resigned/discard, got {outcome}, {end}")
        tail = f" {int(decisions)}" if decisions is not None else ""
        self.process.record(f"game {outcome} {end}{tail}")
        self._record_key = None
        self._record_passed = set()
        if end == "discard":
            return {"records": 0, "path": None}
        lines = self.process.record(f"save {path}")
        saved = [l for l in lines if l.startswith("info string record saved ")]
        if saved:
            return {"records": int(saved[0].split()[4]), "path": path}
        if any("nothing to save" in l for l in lines):
            return {"records": 0, "path": None}
        raise RuntimeError(f"record save failed: {lines}")

    def telemetry(self) -> dict:
        """The controller's counters (spec v5 continuity, v6 hybrid, v7 opponent pace and think head)."""
        return {"searches": self.searches, "passes": self.passes, "no_root_results": self.no_root_results,
                "reuse_hits": self.reuse_hits, "reused_visits": self.reused_visits,
                "plan_carries": self.plan_carries, "hybrid_triggers": self.hybrid_triggers,
                "hybrid_sits": self.hybrid_sits, "hybrid_missed": self.hybrid_missed,
                "opp_sit_pace": self.opp_sit_pace, "opp_k_estimates": dict(self.opp_k_estimates),
                "opp_k_levels": dict(self.opp_k_levels), "think_looks": self.think_looks,
                "think_head_missing": self.think_head_missing, "think_gain_sum": self.think_gain_sum,
                "think_scale_sum": self.think_scale_sum, "records_kept": self.records_kept,
                "records_dropped": self.records_dropped, "record_errors": self.record_errors,
                "wall_ms_total": self.wall_ms_total, "charged_ms_total": self.charged_ms_total}

    def decide(self, seat: str, obs: Observation) -> Decision:
        missed = self._check_hybrid_wake(seat, obs)
        before = self.searches
        dec = super().decide(seat, obs)
        if missed:
            dec = _dc_replace(dec, hybrid_missed=1)
        if self.searches == before or self._cache is None:  # served from the last search: nothing new to count
            return dec
        res = self._cache[1]
        dec = self._hybrid_decision(seat, obs, res, dec)
        if res.reused_visits:
            self.reuse_hits += 1
            self.reused_visits += res.reused_visits
        elif res.reuse_refusal is not None:
            self.reuse_refusals[res.reuse_refusal] = self.reuse_refusals.get(res.reuse_refusal, 0) + 1
        self.plan_carries += res.plan_carried
        if res.reused_visits or res.plan_carried:
            dec = _dc_replace(dec, reused_visits=int(res.reused_visits or 0), plan_carried=int(res.plan_carried))
        return dec

    def default_sit_ms(self, opts: dict) -> int:
        budget = int(opts["root_move_ms"])
        return max(DEFAULT_MOVE_MS, min(self.pass_cap_k * budget, int(SIT_INFER_FACTOR * budget) + 1))

    def _check_hybrid_wake(self, seat: str, obs: Observation) -> bool:
        """Spec v6, arena wake: at our seat's first decision after a kept hybrid sit, whether the event seat's
        board has landed since. If not (the opponent sat instead of moving), mark that seat sitting until its
        board lands and count a missed event."""
        wait = self._hybrid_wait
        if wait is None or wait[0] != seat:
            return False
        self._hybrid_wait = None
        _, board, landed = wait
        if obs.last_move_ms is None or int(obs.last_move_ms[board]) != landed:
            return False
        event_seat = obs.to_move.get(board)
        if event_seat is None or TEAM_OF.get(event_seat) == self.team:
            return False
        self._missed[event_seat] = landed
        self.hybrid_missed += 1
        return True

    def _hybrid_decision(self, seat: str, obs: Observation, res: SearchResult, dec: Decision) -> Decision:
        """Spec v6: count the search's trigger and kept sit, and cap a kept hybrid sit's wait at the expected
        event time + 100 ms (a landing still wakes it sooner); remember it for _check_hybrid_wake."""
        h = res.hybrid
        if not h or h.get("sit_board") is None:
            return dec
        self.hybrid_triggers += 1
        dec = _dc_replace(dec, hybrid_trigger=1)
        if dec.kind != "wait" or not str(h.get("chose") or "").startswith("sit"):
            return dec
        self.hybrid_sits += 1
        board = h["sit_board"]
        event_board = "B" if board == "A" else "A"
        wait = int(dec.wait_ms) - int(dec.think_ms)
        if h.get("event_ms") is not None:
            wait = min(wait, int(h["event_ms"]) + HYBRID_WAKE_SLACK_MS)
        landed = int(obs.last_move_ms[event_board]) if obs.last_move_ms is not None else -1
        self._hybrid_wait = (seat, event_board, landed)
        return _dc_replace(dec, wait_ms=int(dec.think_ms) + max(1, wait), hybrid_sit=1,
                           stall_reason="hybrid_sit")


# Spec v6: a hybrid sit waits at most its expected event time plus this (spec v6, "Wake and missed events").
HYBRID_WAKE_SLACK_MS = 100

# Wave 2 controller options beyond CONTROLLER_KW (Wave2TeamController: our own action cost in the tree; spec v7:
# the opponents' pace in the sit threshold and the learned time policy). The first two are whole ms; the others are
# passed as given and validated by the controller.
WAVE2_CONTROLLER_KW = ("root_min_ms", "root_lag_ms", "opp_sit_pace", "opp_clock_k", "think_head", "record")
_WAVE2_INT_KW = ("root_min_ms", "root_lag_ms")


def wave2_team(team: str, *, seed: int = 0, nodes: int = 400, **kw) -> dict:
    """{seat: Player} for one team played by the wave 2 engine (``kind="wave2"``, always one team brain). Options as
    ``upstream_team`` (``binary``/``model`` default to ``WAVE2_BINARY``/``WAVE2_MODEL``) plus the flags of
    ``WAVE2_FLAGS`` (``durative_tree``, ``sit_gate``, ``flag_loss``, ``instant_transfer``, ``mate_race_by_landing``,
    ``pass_cap_k``, wave 2c's ``team_tree_reuse``, ``joint_plans``, ``plan_carry`` with their knobs, the
    durative diagnosis' ``own_pace_below_root``, ``wait_node_acting_eval``, ``blockable_check_not_mate``, and spec
    v6's ``hybrid_mode`` with its knobs) and the presets ``continuity`` and ``hybrid`` (``WAVE2_PRESETS``; a hybrid
    row also sets ``durative_tree: false``); ``engine_options`` are sent after the flags, so they win.
    ``team_tree_reuse`` or ``plan_carry`` on implies ``reuse_tree`` plus one ``ucinewgame`` at the first search.
    Controller options: ``CONTROLLER_KW`` and ``WAVE2_CONTROLLER_KW`` (spec v7: ``opp_sit_pace``, ``opp_clock_k``,
    ``think_head``)."""
    flags = wave2_flag_options(**{k: kw.get(k) for k in (*WAVE2_FLAGS, *WAVE2_PRESETS)})
    options = {**flags, **(kw.get("engine_options") or {})}
    if kw.get("record") is True:
        options["RecordSearches"] = "true"  # spec v8 6.2 (only when on, so other rows send what they sent)
    # Fix 1 or fix 3 on: the engine's state must survive between searches, so no ucinewgame per search; the
    # controller sends one at its first search instead (spec v5, arena section).
    reuse = bool(kw.get("reuse_tree", False)) or wave2_carries_state(options)
    proc = UpstreamHivemindProcess(kw.get("binary") or WAVE2_BINARY, kw.get("model") or WAVE2_MODEL,
                                   options=options, reset_tree=not reuse, coreml=kw.get("coreml"),
                                   cwd=WAVE2_ENGINE_DIR)
    ckw = {k: kw[k] for k in CONTROLLER_KW if kw.get(k) is not None}
    ckw.update({k: int(kw[k]) if k in _WAVE2_INT_KW else kw[k]
                for k in WAVE2_CONTROLLER_KW if kw.get(k) is not None})
    ctl = Wave2TeamController(team, proc, nodes=nodes, ms_per_node=float(kw.get("ms_per_node") or WAVE2_MS_PER_NODE),
                              seed=seed, pass_cap_k=flags["PassCapK"], new_game_at_start=reuse, **ckw)
    return {s: ctl.player(s) for s in team_seats(team)}


# The last measurement beside the Fairy team (MEASURE_UNDER_FAIRY): {mode, ms_per_node_idle, ms_per_node_load,
# fairy_threads}; arena.pool's measurement record carries it.
LAST_FAIRY_MEASURE: dict = {}


def measure_wave2_ms_per_node(nodes: int = 800, repeats: int = 3, *, flags: dict | None = None, **kw) -> float:
    """``measure_upstream_ms_per_node`` for the wave 2 binary with the wave 2 flags set (``flags``: overrides as for
    ``wave2_flag_options``), at level clocks of 60 s and 100 ms paces (``warm_ms`` passes through)."""
    kw.setdefault("binary", WAVE2_BINARY)
    kw.setdefault("model", WAVE2_MODEL)
    kw.setdefault("cwd", WAVE2_ENGINE_DIR)
    kw["options"] = {**wave2_flag_options(**(flags or {})), "SeatClocksMs": "60000 60000 60000 60000",
                     "SeatPaceMs": "100 100 100 100", "SeatElapsedMs": "0 0 0 0", **(kw.get("options") or {})}
    threads = os.environ.get("MEASURE_UNDER_FAIRY")
    if threads:  # spec v8 3.2: measured beside the Fairy team on its own cores, idle and searching (both recorded)
        from arena.players.fairy import MEASURE_FAIRY_MODE_ENV, FairyLoad

        mode = os.environ.get(MEASURE_FAIRY_MODE_ENV) or "idle"
        if mode not in ("idle", "load"):
            raise ValueError(f"{MEASURE_FAIRY_MODE_ENV}={mode!r}: idle or load")
        got = {}
        for m in ("idle", "load"):
            with FairyLoad(threads=int(threads), search=(m == "load")) as load:
                got[m] = measure_upstream_ms_per_node(nodes=nodes, repeats=repeats, **kw)
            print(f"  ms/node {got[m]:.4f} with the Fairy team {'searching' if m == 'load' else 'idle'} ({threads} "
                  f"threads x 2 seats, {load.nodes} Fairy nodes)", flush=True)
        LAST_FAIRY_MEASURE.clear()
        LAST_FAIRY_MEASURE.update({"mode": mode, "ms_per_node_idle": got["idle"], "ms_per_node_load": got["load"],
                                   "fairy_threads": int(threads)})
        print(f"  charged: {mode} (review finding 2: the games never run both sides at once)", flush=True)
        return got[mode]
    return measure_upstream_ms_per_node(nodes=nodes, repeats=repeats, **kw)


__all__ = ["UpstreamHivemindProcess", "UpstreamTeamController", "UpstreamSeat", "MoveTimeTracker", "RawPolicy",
           "lead_ms", "parse_policy", "upstream_team", "upstream_available", "measure_upstream_ms_per_node",
           "UPSTREAM_BINARY", "UPSTREAM_MODEL", "UPSTREAM_MS_PER_NODE", "UPSTREAM_NETWORK",
           "Wave2TeamController", "wave2_team", "wave2_flag_options", "seat_values", "seat_elapsed_ms", "seat_sitting",
           "seat_decisions", "seat_on_turn_ms",
           "measure_wave2_ms_per_node", "PocketLandingTracker", "fen_pockets", "WAVE2_BINARY", "WAVE2_MODEL", "WAVE2_MS_PER_NODE", "WAVE2_FLAGS",
           "WAVE2_ENGINE_DIR", "WAVE2_CONTINUITY_FLAGS", "WAVE2_PRESETS", "WAVE2_STATE_FLAGS", "CONTINUITY_PRESET_OPTION",
           "expand_wave2_presets", "wave2_carries_state", "parse_continuity", "parse_hybrid", "WAVE2_HYBRID_FLAGS",
           "HYBRID_UCI_OPTIONS", "HYBRID_WAKE_SLACK_MS", "OppPaceEstimator", "OPP_SIT_PACES", "OPP_PACE_LEVELS",
           "WAVE2_CONTROLLER_KW"]
