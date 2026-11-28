# Equal pace against Fairy-Stockfish

How the exploiter arm vs Fairy-Stockfish (spec v8, `docs/custom_engine_spec_v8_exploiters.md` sections 3.2 and 6) makes
"equal pace" concrete, what was rejected, the hardware, and the first measured numbers (Mac smoke, 2026-11-27).

The arm's honest headline is **"beats Fairy-Stockfish at equal pace"**, not general strength: the exploiter is trained
only against this one frozen opponent.

## Definition

`K_EQ = 110`. Every decision of either team may think at most

    T = own seat clock / K_EQ   (ms, the seat's clock when it is put on turn)

and is charged what it used, at most `T`.

* **Our side** (wave 2 engine, MCTS on the GPU): `nodes = T / ms_per_node`, the arena's `clock_k` rule (`clock_k
  110`), charged the searched nodes x `ms_per_node`. `ms_per_node` is measured warm twice beside the Fairy team on its
  pinned cores (`FairyLoad` in `arena/players/fairy.py`): with the two Fairy processes started (hash allocated) and
  **idle**, and while they **search**. The idle one is charged (review 2026-11-27, finding 2): the simulator asks the
  players one at a time (`arena/sim.py`, `decide` is synchronous) and Fairy does not ponder (`easy`), so Fairy never
  searches while our engine does, and a measurement under Fairy's load overcharges us whenever the two sides share
  cache, memory bandwidth or turbo headroom. (Spec v8 3.2 said "an idle-machine measurement would undercharge us";
  that holds only if the two sides searched at the same moment, which they never do here.) Both numbers are recorded
  (`ms_per_node.json`, `segment.json` `learner_ms_per_node_idle` / `_load`, the gate arm's `fairy_measure`);
  `--measure-mode load` / `MEASURE_FAIRY_MODE=load` charges the load one instead. The wall over charged band below
  checks the choice in both directions. A segment resumed in another job or on another host measures again
  (`ms_per_node.json` carries `host` and `slurm_job_id`; finding 8).
* **Fairy-Stockfish** (alpha-beta on the CPU): `FairyPlayer(charge="pace", pace_k=110)`. It gets its **real** clocks,
  exactly as in `charge="wall"` (`level 0 <base min> 0`, `time`/`otim`, partner `ptell time`/`ptell otim`), so its
  bughouse logic (sit rules, `dead`, `fast`) sees the true game; then `go`. If no move has come `T` wall-ms after `go`,
  the wrapper sends `ptell fast` and then `?` (move now). `fast` first because `?` blocks Fairy's input thread until
  the search returns (`xboard.cpp` `stop` waits for it), and when the best move at the stop is a drop of a piece not
  yet in hand Fairy then busy-waits for it until it reads `fast` or its clock falls to the partner's opponent's
  (`search.cpp`): sent after `?`, `fast` could not be read and the wait could last up to a minute of wall time
  (finding 1; Fairy reads `fast` only in that wait at this point, and `new` clears it before the next search).
  Charged `min(wall_ms, T)`. Fairy may move earlier when its own time manager wants
  to (a single reply, an easy move): that is its choice and only saves it clock. The latency of `?` (about 30 ms on the
  M4 Max, measured below) is not charged to it.
* Sitting is handled exactly as in the other Fairy modes (the wrapper models `dead`, `sit`, `fast` as arena waits).
* Each side's mean actual wall time per search over its mean charged time is logged per game (`games.jsonl`), per
  segment (`segment.json` `wall_over_charged`) and per gate arm (`summary.json`). A learner ratio outside [0.9, 1.1] is
  flagged `pace_unfair` (not silently scored). A candidate whose target arm is `pace_unfair` keeps its promotion
  decision (both networks are compared under the same conditions) but its `beats_target` is false and the headline is
  held back (`headline_held` in `gate2.done` and in `pilot_status.py`; finding 3).

## Alternatives rejected

| Alternative | Why not |
|---|---|
| Fairy's own time manager on equal clocks (`charge="wall"`) | Time management decides the game again (our tune r1 already wins 0.994 that way vs it13); it is not "equal pace" |
| CECP `st <seconds>` (`charge="move"`) | Whole seconds only, while equal pace at a 60 s base is 0.55 s at the start and falls with the clock; and with `st` Fairy sees zero clocks of its own, which breaks its clock-comparing sit rules |
| Equal nodes | No common unit: an alpha-beta node on the CPU and an MCTS playout with a network evaluation on the GPU cost orders of magnitude apart |
| Fairy `nodestime` | Tried earlier on this build: stops after a few hundred nodes (fairy.py header) |

Equal maximum wall time per decision on the real clocks is the fairest equivalent left: both engines get the same
budget rule, each on the hardware it is built for, and the residual asymmetries are measured (wall over charged,
Fairy nps) rather than assumed away.

## Hardware (stated in every report)

* PACE: one job `-n6 --gres=gpu:rtx_6000:1`. Our team: the RTX 6000 plus the job's remaining CPU threads. Fairy team:
  two processes (one per seat) x `threads` (default 2) = 4 cores, hash 256 MB each, no pondering (`easy`). One game
  at a time per job. On Linux both sides are pinned: the Fairy seats with `taskset -c` to `threads` whole physical
  cores each (`cpu_plan` / `worker_plans` group the job's CPUs by `topology/thread_siblings_list`, so with SMT on the
  two threads of one core never go to both sides; finding 9), our engine (and in the data generator our Python) to
  the rest (`FAIRY_RESERVED_THREADS` / `sched_setaffinity`). When the job has enough CPUs but too few whole cores the
  old split of the sorted CPU list is used, with a warning and `topology: "cpus"` in the plan; the segment logs the
  cores, SMT and the CPU model (`segment.json` `cpu_topology`). Fewer than `2 x threads + 2` CPUs: the segment script
  and the gate's games refuse to start and say so. Whether PACE's rtx_6000 nodes run SMT is not known here: read
  `cpu_topology` in the first segment.
* Fairy build: the submodule commit `9f778da`, `cluster/build_fairy.sh` (arch `x86-64-bmi2` on Intel with bmi2, else
  `x86-64-avx2`; bench nps and the CPU model into `third_party/Fairy-Stockfish/src/build_check.json`), in its own job
  `fb_xfairya` on the game jobs' node class (`--gres=gpu:rtx_6000:1`), so the arch is chosen on the CPU the games run
  on (finding 11); the submodule is checked out on the login node by the launcher. **No NNUE network** is in the
  submodule (`src/*.nnue` absent), so Fairy plays bughouse with its classical evaluation (spec v8 11.2: reported).
* GPU-hours: Fairy games run inside the run's own GPU jobs (segments, gate parts), so the watchdog counts them;
  `fairy_cpu_s` (game wall x threads x 2 seats) is reported, not capped.

### Residual asymmetries (stated, not corrected)

* **Our two seats share one engine; Fairy's two seats think in parallel** (finding 10). Our team is one wave 2 process
  (`serial`, `arena/players/upstream.py`): when both our seats are on turn at once, the second waits for the first
  search and is charged the queued time plus its own (`think = queued + own`), while Fairy's two processes search on
  their own cores at the same time and each is charged only its own search. This is against us; it is the same
  team-level budget our side has in every arena match, and it is not corrected here.
* Fairy may move before `T` when its time manager wants (only saves it clock), and the `?` latency (about 30 ms) is
  not charged to it: both small and in Fairy's favour.
* Fairy plays with its **classical evaluation** (no bughouse NNUE network in the submodule). Every headline names the
  opponent exactly: "Fairy-Stockfish `9f778da`, classical eval, 2 threads per seat, equal maximum think time per move
  (k 110)" (`pilot_status.py` prints it from `build_check.json`), never "the strongest bughouse engine".

## Mac smoke (2026-11-27)

Setup: `bash cluster/fairy_segment.sh` with `FAIRY_BASE_MS=30000 FAIRY_K=110 FAIRY_THREADS=2 FAIRY_WORKERS=1`, 4 games,
seed 1, `train` openings, rules v3. Learner: **it13** (`engine/models/twin-s-clock-it13.onnx`, sha256 `f4ac25e3...`)
on the wave 2 engine `W2:engine/build-x2/hivemind.bin` (fork `a1fad1c`, ONNX Runtime with the Core ML EP, 4 search
workers), hybrid flags (`durative_tree false`, `sit_gate true`, `hybrid_mode gate`), `opp_sit_pace observed`,
`record true`. Opponent: the Mac Fairy-Stockfish build (`third_party/Fairy-Stockfish/src/stockfish`, apple-silicon,
classical eval), 2 threads per seat, hash 256 MB. Not pinned (macOS has no `taskset`). The Mac was shared: load 35-45
from other agents' jobs (an old-stack hivemind engine at ~340% CPU) during the run.

| Quantity | Value |
|---|---|
| Learner ms/node, warm under the Fairy load (800 nodes, 10 repeats, 3 s warm-up; the smoke predates the idle measurement) | 0.150 (a first attempt minutes earlier read 0.267: this machine's load moves it a lot) |
| Games, result | 4, learner **4-0** (3 checkmates, 1 sit-off adjudication); 0 crashes |
| Records written (= searches kept) | 179 of 189 searches (10 re-looks while sitting dropped) |
| Our side: mean charged ms per search / wall over charged | 232 ms / **1.28** (per game 1.38, 1.18, 1.14, 1.37): flagged `pace_unfair` |
| Fairy: searches, stopped by `?` | 197, 156 (79%) |
| Fairy: mean charged ms per search / wall over charged | 222 ms / 1.09 (the `?` latency, not charged by design) |
| Fairy nps (2 threads, mean over games) | 821,000 (738k-1,014k) |
| Fairy CPU (wall x 2 threads x 2 seats) | 605 s for 151 s of games |
| Learner GPU busy share (search wall / game wall) | 0.37 |
| Chunks | 4 HDST chunks, `hivemind.distill.data.chunk_problem` None for each; outcome +1 throughout; moves-left = game plies from the record / 100 (0.97 at ply 0 of a 97-ply game); WDL one-hot |
| Trainer | `hivemind distill-train --init twin-s-clock-it13.pt --search-fraction 1`, 3 chunks train / 1 val, **2 steps**, batch 64: ran and exported `distill-twin-s-v3.0.onnx` (search loss 3.55, 3.74) |

Reading:

* The plumbing works end to end: UCI recording, the controller's keep/drop, `?` at `T`, the charge rule, the chunk
  format the trainer reads, resume files and `segment.json`.
* Both sides were charged about the same per decision (232 vs 222 ms), which is what equal pace means.
* **Our side's wall over charged is 1.28, outside the band**: our searches took 28% more wall time than the measured
  ms/node charges, i.e. on this machine our side got more real compute per decision than Fairy. Two causes are
  plausible and not separated here: the load swings of the shared Mac (two measurements 0.15 and 0.27 ms/node minutes
  apart), and the measurement itself (800-node searches from the start position; game searches are smaller late in
  the game, so fixed per-search costs weigh more, and game positions are tactically busier). The flag is there for
  exactly this. On PACE (dedicated job, pinned cores) the first gate parts' `wall_over_charged` will show which one it
  is; if it stays above 1.1 there, measuring at game-sized searches (or charging a fitted per-search overhead) is the
  fix, and the 4-0 here must not be read as a result.
* Note on the direction: this smoke charged the load measurement and still read 1.28, i.e. our searches were *slower*
  than charged. The idle measurement now charged gives a lower ms/node, so on its own it would push this ratio up, not
  down: finding 2 is right about the mechanism (the sides never search at once), but the Mac's 1.28 comes from
  something else (the load swings or fixed per-search costs at game-sized searches). Both measurements are now
  recorded, so the first PACE parts show the size of each effect; `MEASURE_FAIRY_MODE=load` is one switch away.
* 4 games say nothing about strength. The first real number is the incumbent's `fairy` gate arm (100 pairs at 60 s).

## Engine checks (fork `a1fad1c`)

* `W2:engine/build-x2` (Ninja, Release, ONNX Runtime, 4 search workers), `nice`, `-j4`: `hivemind_tests` 659 tests,
  657 passed, 1 skipped (`MateRaceTest.MeasureFrozenRaceOnTheGame`), 1 failed
  (`SearchBalanceSelfPlay.StateDumpDoesNotChangeTheRunAndReanalyseReproducesIt`, which fails in every 4-worker build
  since before v7, `docs/wave2_local_check.md` 12.2). The 4 new tests (`UciRecord.*`, `RootRecord.*`) pass: 3 it13
  searches recorded, 2 kept, saved, read back by `distill::read_chunk` and by the fork's Python `read_chunk` /
  `chunk_problem` (clean); planes equal self-play's encoding of the same root; outcome, WDL, moves-left per `record
  game`; resigned -> moves-left unknown; discard writes nothing; option off -> no record and no new output.
* **Off-mode self-play identity after the helper move: not shown on this machine.** Both one-worker builds (`60e94fa`
  from `git archive`, and `a1fad1c` in `build-x2-1w`), it13, hybrid flags, base mix 60/120 s, seat move times, 4 games,
  50 nodes, seed 4242, state dump on. Base vs mine: `games.pgn` and every `selfplay game` line identical; in the HDST
  chunk (383 records each) planes, WDL, moves-left, ply, outcome and policy indices identical in every record, root Q
  different in 12 records and visit distributions in 8 (one `seat_clocks.tsv` row: 60 vs 58 visits). The control,
  **the unchanged `60e94fa` binary run twice**, differed from itself more (its `games.pgn` too): at load 20-65 the
  searches are not reproducible run to run (wall-clock backstops in the probes), so this check cannot separate code
  from load here. The moved code only builds records from a finished search; it does not touch the search. Rerun on a
  quiet machine (as `wave2_local_check.md` 12.3 asks for the parity scripts) before calling it byte-identical.

## Where it lives

| Piece | File |
|---|---|
| UCI recording (`RecordSearches`, `record keep/drop/game/save/clear`) | `W2:engine/src/interface/uci.cc`, `W2:engine/src/tools/root_record.{h,cc}` |
| Recording controller (`record`, `finish_record`), our engine's pinning, the measurement beside Fairy (`MEASURE_UNDER_FAIRY`, `MEASURE_FAIRY_MODE`) | `arena/players/upstream.py` |
| `charge="pace"`, `FairyLoad` (idle or searching), `cpu_plan` / `worker_plans` / `core_groups`, pace telemetry (`ARENA_PACE_TELEMETRY`) | `arena/players/fairy.py` |
| Data generator | `arena/fairy_selfplay.py`, `cluster/fairy_segment.sh` |
| Gate arm `fairy` | `cluster/gate2_match.sh`, `arena/pools/wave2_fairy.json` |
| Fairy build on PACE | `cluster/build_fairy.sh` |
