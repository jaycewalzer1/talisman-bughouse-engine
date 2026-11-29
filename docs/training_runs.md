# Training runs: where each one is documented, and the gaps

Written 2026-11-28 (the user asked on 11-27: how have all the training runs been documented). Read-only survey of
this repo at `5a76a62`, the local `runs/` tree and the git log. Nothing on PACE was read for this file.

How to read it:

* **PACE root** below means `/storage/project/ps-bughouse-0/jwalzer3/talisman-bughouse-engine` (the path recorded
  in `runs/study/full/hybrid1/anchors/it2/config.json`). ab2 ran from a second clone next to it,
  `/storage/project/ps-bughouse-0/jwalzer3/talisman-ab2` (`cluster/training_curve.py` docstring:
  `../talisman-ab2/runs/wave2/ab2/narrow`).
* **PACE only, not checked** marks a file or a number that exists only on PACE. Such numbers were read off PACE in
  earlier sessions and are repeated here with the PACE file they came from; they were not re-read for this survey.
* Every number has its source file next to it. A run with no number has none recorded anywhere local.
* `runs/` is git-ignored (`.gitignore`), so **no result file of any run is in git**. The repo holds launchers,
  specs and write-ups; the local `runs/` holds smokes plus a few synced copies of PACE data.

## 1. The rules every run played under

`docs/real_rules.md` (the audit of 2026-11-28) is the reference. In plain words:

* **Every run before 2026-11-28 was played under rules real bughouse does not have.** From the wave 2 round on
  (2026-11-19) every arena match used rules v3: a mutual sit of 5 s is adjudicated as a **loss for the lower clock**
  (A8; `arena/sim.py` `RULES_V3`, `sitoff_ms` 5000, 10% of games left unadjudicated by `sitoff_unadjudicated` 0.1)
  and a ply cap scored on the clocks (A9).
* **The sit gate** (a team may sit only when ahead on the clock, T1) was on for our engine in every hybrid and nodur
  run: ab2, the wave 2c `c_nodur_120` and `h_best_120` rows, the long test, hybrid1, tune r1, chk1, the anchors and
  league1. The durative-tree rows (wave 2 `ref_120`, the wave 2c continuity rows, ab1) had our gate off but still the
  tree's own sit-off rule and the arena's 5 s adjudication. The opponent, stock upstream it13, gates itself in every
  match (O1). So no score so far comes from a game where both sides could wait freely.
* **Self-play training data** of hybrid1 and league1 also used the 5 s sit-off (S1), the stock mate rule where a
  drop-blockable check is mate (S2) and the fifty-move draw (S3) (`docs/real_rules.md`, "What changes for results").
  ab1 and ab2 ran the same wave 2 self-play generator without `--blockable-check-not-mate` or `--fifty-move-draw
  false` (flags in `cluster/resume_ab2.sh`), so the same defaults applied there too; `docs/real_rules.md` does not
  name them.
* Before 2026-11-19 (the phase-1 scheduler, beat-stock checks, the custom-engine loop, the D1 harness round) the
  arena ran rules v2 or older with the it04-era engines. `docs/real_rules.md` does not audit those rules; none of
  them is real bughouse either (`docs/audit_2026-11-17.md`).
* The real-rules switches exist only since `5a76a62` (2026-11-28): `--real-rules` in rl-loop, `--rules real` /
  `GATE2_RULES=real` / `FAIRY_RULES=real` in the arena. Only `rescore_real` (section 3.12) uses them so far.

## 2. Where a run's files go (by launcher)

| Launcher | Run root | Config | Results | Logs |
|---|---|---|---|---|
| `cluster/iterate.sh` (custom engine, it04 clock net) | `runs/custom/<RUN>/` | env of the call | `results.tsv` (one row per iteration) | `runs/custom/<RUN>.log` |
| `cluster/launch_checks.sh <group>` -> `eval.sbatch` (match rows) | `runs/<group>/<row>/` | `specs.jsonl`, `ms_per_node.json` | `results.jsonl`, `game_*.jsonl`; read with `tools/sprt.py`, `bash cluster/results.sh` | `eval_<job name>_<id>.log` in the repo root |
| `cluster/wave2_iterate.sbatch` (wave 2 rl-loop) | `runs/wave2/<RUN>/` (AB: `<RUN>/{narrow,wide}`) | `init.txt`, env of the call | `results.tsv` (+ `results_ab.tsv`), `runs/rl-itN/stages/*.done` | `runs/rl-loop.log`, `wave2_<job>_<id>.log` |
| `cluster/launch_full_run.sh` (full runs, pilots) | `runs/full/<RUN>/` | `launch_settings.txt`, `launch_settings.history` | `results.tsv`, `runs/rl-itN/stages/` (`match_generator.done`, `match_it0.done`, `promote.done`, `gate2.done`), `metrics/itN.json`, `alerts.tsv` | `watchdog.log`, `runs/rl-loop.log`, `metrics/logs/` |
| `cluster/launch_wave2c.sh`, `launch_long_test.sh` | `runs/wave2c/rN/` (`LATEST` names it) | `engine.ref`, `jobs.tsv` | `rows/<row>/`, `long/<row>/part<k>/`, `bench/*/bench.json`, `smoke_*/`, `gpu_check.json`; `decide_full_run.py` prints GO/NO-GO (not saved) | `watchdog.log`, `build_w2c_<id>.log` |
| `cluster/launch_anchor_match.sh` | `runs/full/<RUN>/anchors/itN/` | `config.json` | `<anchor>/part<k>/`, `summary.json` | `jobs.tsv` |
| `cluster/tune_round.py` + `tune_match.sh` | `runs/tune/<round>/` | `round.json`, `space.json`, `candidates/*.json`, `launch.sh` | `<cand>/part<k>/`; `cluster/tune_status.py` | `<cand>/jobs.tsv` |
| `cluster/launch_league_pilot.sh`, `launch_exploit_pilot.sh` | `runs/full/<RUN>/` as a full run | `launch_settings.txt`, `gate2/wave2.json`, `gate2/settings.json` | `gate2/nets/<sha16>/<arm>/`, `stages/gate2.done`; `cluster/league_pilot_status.py`, `cluster/pilot_status.py` | `pilot_jobs.tsv` (build, think check ids), `watchdog.log` |
| `cluster/launch_real_rescore.sh` | `runs/rescore_real/<row>/` | `launch_settings.txt`, `gate2/wave2.json` | `gate2/nets/<sha16>/equal/summary.json` | `lb_rescore_real_<id>.log` |

`results.tsv` is written from the stage markers **only when a `wave2_iterate.sbatch` job ends normally**
(`cluster/wave2_iterate.sbatch` lines 270-297: the results block runs after `rl-loop ... || die`). A job whose rl-loop fails never rewrites
it, even for iterations it finished. Its `vs_it13` column is `match_it0`: the it13 network **in our engine** at
100 ms with the run's own flags, not stock upstream it13 (`cluster/README.md`, "Wave 2 loop").

Write-ups: one spec per round (`docs/custom_engine_spec*.md`), test plans (`docs/wave2_tests.md`), the local check
log (`docs/wave2_local_check.md`), analyses (`docs/elo_hunt_analysis.md`, `docs/fairness_audit_2026-11-25.md`,
`docs/hoarding_diagnosis.md`, `docs/speed_gap.md`), the plan (`docs/plan_league_2026-11-25.md`) and the rules audit
(`docs/real_rules.md`). The game study (`tools/study_games.py` -> `runs/study/study.json`, page `viewer/study.html`)
covers tune r1, chk1, the r4 long test and the hybrid1 it2 anchor.

## 3. Run lineages

### 3.0 Upstream networks it04 and twin-s-clock it0-it13 (not ours)

| | |
|---|---|
| What | The starting points. it04 = `aminwoo/bughouse-rise-v3` @ `eac7b7a`, RISEv3.3 cross-board, 14.18M params (`NOTES.md`, "Baseline status"). it13 = twin-s-clock iteration 13, HF `aminwoo/bughouse-twin-s-clock@edaa246c`, sha256 `f4ac25e3...` (`docs/upstream/v3_arm.md`); release v3.0.3 ships it10 |
| Rules | Trained by upstream: it04 lockstep with no clocks (`docs/theory/08_hivemind_paper_and_engines.md`, `selfplay.cc` ~657, ~704); twin-s-clock on sampled clocks with `can_sit = lead > 0`, no flag loss (same file, table row "Hivemind upstream v3") |
| Config / results / logs | Upstream's; we hold only the weights and the model card |
| Write-up | `docs/theory/06_engines_and_ai.md`, `docs/theory/08_hivemind_paper_and_engines.md`, `docs/upstream/v3_arm.md` |
| Headline | +156 Elo over its own it0 at 100 ms; it13 vs it10 -1 Elo (CI -33..+31, 461 games) (`docs/theory/06_engines_and_ai.md` lines 14, 119-120: the card's self-relative numbers) |
| Gaps | Self-relative Elo from the model card only; none of it is our measurement |

### 3.1 Before the custom engine (2026-11-02 to 2026-11-18)

| Lineage | What | Rules | Where | Headline (source) | Gaps |
|---|---|---|---|---|---|
| Phase-1 scheduler waves `control`, `signal`, `wave1`-`wave3` | REINFORCE scheduler around frozen it04 (split teammates), 30 iterations each; retired 2026-11-17 | old arena, stock it04 rules | config/results `runs/waves/<wave>` (not on this Mac: PACE only, not checked); write-up `docs/phase1_scheduler.md`; report `runs/waves_report.txt` | vs stock-centralized, iterations 21-30, 500 games each: control 0.454, signal 0.470, wave1 0.334, wave2 0.468, wave3 0.484 (`runs/waves_report.txt`) | the run folders are not local; only the report |
| Beat-stock checks (`runs/beat/*`) | evaluation, not training: one it04 team with a different time budget vs stock it04 | old arena, it04 TimeAdvantage flag | PACE `runs/beat/` (PACE only, not checked); local `runs/beat_check_1118.txt`, `runs/cluster_check_final.txt`; write-up `docs/beat_stock.md` | control `same_100_v100` 0.535 [0.514, 0.558], `c50_v100` 0.636 (`runs/beat_check_1118.txt`); reseeded controls 0.489 / 0.504 / 0.510 (`runs/cluster_check_final.txt`) | `docs/beat_stock.md` was written before the results and never updated with them |
| Custom engine loop `local1h` (+ `smoke`, `v2smoke`, `w1smoke`) | it04 widened to the clock planes, self-play + training on the Mac (spec v1/v2) | arena v2 free mode with the spec v2 sit-off (lower clock loses) | `runs/custom/local1h/results.tsv`, `it01/`, `it02/` | it01 gate 0.667 over 6 games, it02 0.500 over 6, flag rate 0.583 (`runs/custom/local1h/results.tsv`) | 6-game gates are noise; no PACE run of `iterate.sh` is recorded in the repo or the git log |
| D1 harness round (`runs/harness/*`, 2026-11-18) | the network decision: it04 vs upstream it13 (`m0_upstream_120/180`), plus controls | arena rules v2 (`docs/wave2_tests.md` section 4) | PACE `runs/harness/` (PACE only, not checked); local `runs/cluster_check_final.txt`; write-up `docs/audit_2026-11-17.md` D1, `docs/wave2_tests.md` line 4 | it04 0.165 at 120 s (1185 games), 0.139 at 180 s (1169) (`runs/cluster_check_final.txt`, rows still running when the file was written) | **the "equal clock" label is false** (below) |

The D1 rows are described as "at equal clock" (`docs/wave2_tests.md` line 4). They were not: it04 played at
`clock_k 110`, charged its searched nodes, while it13 played a fixed 800 nodes charged at an unmeasured 0.65 ms/node
(`arena/pools/upstream_v3.json`; `cluster/launch_checks.sh` lines 167-171: "not measured here"). The warm figure
measured later on the same GPU class is about 0.043 ms/node (`docs/speed_gap.md` table), so it13 was charged roughly
15 times its real cost per node. The error handicapped it13, so the D1 decision (start from it13) only gets stronger;
the 0.165 / 0.139 are not equal-clock numbers. `cluster/launch_checks.sh` line 188 repeats the claim in a comment.

### 3.2 Wave 2 test round (2026-11-19)

| | |
|---|---|
| What | Untrained wave 2 engine (it13 network) vs stock it13: headline rows, ablations, control. Evaluation, no training |
| Rules | arena v3 (5 s sit-off adjudication); `ref_120` durative tree with our gate off; `nodur` gate on; it13 gated |
| Config | `cluster/launch_checks.sh wave2` (11 rows), `cluster/launch_wave2.sh` |
| Results | PACE `runs/wave2/<row>/` (PACE only, not checked); local copies of three rows in `runs/pace_wave2/{ref_120,nodur,same_120}` |
| Logs | PACE `eval_w2_<row>_<id>.log`, `runs/wave2/watchdog.log` (PACE only, not checked) |
| Write-up | `docs/wave2_tests.md` sections 1-6, `docs/durative_diagnosis.md` |
| Headline | `ref_120` 0.227 (300 games), `nodur` 0.436 (266), control `same_120` 0.518 (334): `tools/sprt.py runs/pace_wave2/<row>` run for this survey |
| Gaps | The other 8 rows (`vs_it13_120`, `vs_it13_180`, `vs_it04_120`, the ablations) have no local copy and no table in any doc |

### 3.3 ab1 and ab2 (narrow vs wide A/B, 2026-11-19 to 2026-11-22)

| | |
|---|---|
| What | Two lineages from it13: narrow (`twin-s-clock`) and wide (`twin-s-clock-wide`, 26 more planes per board). ab1 (durative tree, gate off) was cancelled on 2026-11-19/20; ab2 reran it with `--durative-tree false --sit-gate true`, 10,000 games an iteration, 2 iterations per arm |
| Rules | self-play S1, S2, S3 (section 1) and our gate on; gates at 100 ms under the same flags |
| Config | `cluster/launch_wave2.sh`, `cluster/resume_ab2.sh` (settings line 33); PACE clone `talisman-ab2` |
| Results | PACE `runs/wave2/ab2/{narrow,wide}/results.tsv`, `runs/wave2/ab2/results_ab.tsv` (PACE only, not checked). `decide_full_run.py` reads `results_ab.tsv` for the width rule |
| Logs | PACE `wave2_ab2_w0_<id>.log`, `wave2_ab2_w1_<id>.log`, `runs/wave2/ab2/<arm>/runs/rl-loop.log` (PACE only, not checked) |
| Write-up | none of its own; mentioned in `cluster/README.md` ("Wave 2b"), `docs/wave2_tests.md` section 8 (width rule), `docs/search_balance.md` section 2 (cost measured on ab2/narrow it1) |
| Headline | Read off PACE `results_ab.tsv` in sessions (PACE only, not checked): wide it1 0.519 vs it13 (in our engine, 100 ms) and 0.5025 vs its generator; narrow it1 0.5075, promoted; wide it2 0.534 vs it13, not promoted; narrow it2 0.5525 vs it13 over 400 games and 0.504 vs its generator |
| Gaps | **ab2 narrow it2 (0.5525 vs it13) was never reported to the user** (found by the 11-27 claims audit). No doc holds any ab2 number. The ab1 run folder's fate is not recorded |

### 3.4 Wave 2c readiness rounds r1-r4 and the long test (2026-11-21 to 2026-11-22)

| | |
|---|---|
| What | 12 match rows (continuity fixes, nodur, the hybrid, a control), self-play bench R, six training smokes, then the long test: `l_hybrid_120`, `l_nodur_120` vs stock it13 and `l_same_120` (hybrid vs itself), 5 parts of 8 h a row |
| Rules | arena v3; continuity rows durative tree with gate off; nodur and hybrid gate on; smokes self-play S1-S3 |
| Config | `cluster/launch_wave2c.sh`, `cluster/launch_long_test.sh`, PACE `runs/wave2c/rN/engine.ref`, `jobs.tsv` |
| Results | PACE `runs/wave2c/r4/{rows,long,bench,smoke_*}` (PACE only, not checked); local copy of the long test only: `runs/study/wave2c/r4/long/` |
| Logs | PACE `runs/wave2c/r4/watchdog.log`, `build_w2c_<id>.log` (PACE only, not checked) |
| Write-up | `docs/wave2_tests.md` sections 7-8, `docs/elo_hunt_analysis.md` (the long test), `docs/speed_gap.md`, `docs/fairness_audit_2026-11-25.md` |
| Headline | long test: `l_hybrid_120` 0.514 [0.487, 0.540] over 1345 games, `l_nodur_120` 0.451 [0.423, 0.478] over 1244, control `l_same_120` 0.503 [0.476, 0.529] over 1367 (`runs/study/study.json`); 0 flags in 3956 games (`docs/elo_hunt_analysis.md`) |
| Gaps | The 12 r4 rows, the benches and the smokes have no local copy and no results table in any doc. Rounds r1-r3 are not described anywhere (PACE only, not checked). The GO/NO-GO output of `decide_full_run.py` is printed, never saved |

### 3.5 hybrid1 (the first full training run, 2026-11-22 to 2026-11-24)

| | |
|---|---|
| What | `CONFIG=hybrid`, narrow it13, 10,000 games an iteration; switched from it3 on to 5 workers, 2000-game segments, `BALANCE=1` (search balance), 20 iterations (`cluster/README.md`, "Concurrent self-play") |
| Rules | self-play S1, S2, S3 (`docs/real_rules.md`); gate on (`--sit-gate true`); 100 ms gate in our engine |
| Config | PACE `runs/full/hybrid1/launch_settings.txt`, `launch_settings.history` (PACE only, not checked) |
| Results | PACE `runs/full/hybrid1/results.tsv`, `runs/rl-itN/stages/`, `metrics/itN.json`, `balance/` (PACE only, not checked) |
| Logs | PACE `runs/full/hybrid1/watchdog.log`, `runs/rl-loop.log`, `wave2_full_hybrid1_<id>.log` (PACE only, not checked) |
| Write-up | `docs/plan_league_2026-11-25.md` ("Why", "State at handoff"), `docs/search_balance.md`, `docs/hoarding_diagnosis.md` |
| Headline | it1 flat; it2 passed the 100 ms gate at 0.525; stopped 2026-11-24 00:05 at 48.3 of 450 GPU-hours (`docs/plan_league_2026-11-25.md`); died in it3 seg04, fixed in fork `d5802ee` (commit `ccb8c1f`), never restarted |
| Gaps | **`results.tsv` has no it2 row** (11-27 claims audit; PACE only, not checked). Likely cause: the job that finished it2 died in it3, and `results.tsv` is rewritten only when a job ends normally (section 2). The search-balance prior jobs (`cluster/balance_prior.sbatch`) have no recorded outcome. it1's gate numbers are in no doc |

### 3.6 Anchors (hybrid1 it2, 2026-11-23)

| | |
|---|---|
| What | hybrid1 it2's network at 120 s against anchor `hybrid-it13` only: the it13 network **in our engine** with the same hybrid options (`wave2-self`), 400 games, seed base 5000 |
| Rules | arena v3, gate on in both arms |
| Config | `runs/study/full/hybrid1/anchors/it2/config.json` (local copy; engine `0839774`) |
| Results | local copy `runs/study/full/hybrid1/anchors/it2/hybrid-it13/part{1,2}`; PACE `runs/full/hybrid1/anchors/it2/` |
| Logs | `runs/study/full/hybrid1/anchors/it2/jobs.tsv` (jobs 16066789, 16066791) |
| Write-up | `docs/hoarding_diagnosis.md`, `docs/fairness_audit_2026-11-25.md` section 4 |
| Headline | 0.365 [0.319, 0.413] over 400 games (`runs/study/study.json`); 0.365 [0.318, 0.411], part1 0.345, part2 0.385 (`docs/hoarding_diagnosis.md`) |
| Gaps | The headline anchor `upstream-it13` (stock it13) was never played for any hybrid1 iteration. The run measured ms/node cold (3 repeats, no warm-up): part1 0.0523 for it2 against 0.0403 for hybrid-it13 (`docs/fairness_audit_2026-11-25.md` section 4), so it2 got fewer nodes per move. On 11-25 the score was reported as "against upstream it13"; the opponent was hybrid-it13 (11-27 ops audit) |

### 3.7 tune r1 (clock_k sweep, 2026-11-23)

| | |
|---|---|
| What | Our hybrid at `clock_k` 55 / 110 (base) / 160 / 220 / 440 / 1000 vs stock it13 at 110, 120 s, 4 parts of 150 pairs, both charged a fixed 0.0432 ms/node. A match sweep, not training |
| Rules | arena v3, gate on in both engines |
| Config | local copy `runs/study/tune/r1/{round.json,space.json,launch.sh,candidates/}`; `cluster/tune_space.json` |
| Results | local copy `runs/study/tune/r1/<cand>/part<k>/`; PACE `runs/tune/r1/` |
| Logs | `runs/study/tune/r1/<cand>/jobs.tsv` |
| Write-up | `docs/tuning.md`, `docs/fairness_audit_2026-11-25.md` section 1, `docs/plan_league_2026-11-25.md` |
| Headline | base 0.516 (923 games), k 160 0.994, k 220 0.988, k 440 0.979, k 1000 0.907 (1200 each), k 55 0.004 (843) (`runs/study/study.json`) |
| Gaps | The sweep measures who holds the clock lead under the sit gate, not strength (`docs/fairness_audit_2026-11-25.md`, "Bottom line"). Under real rules it is not comparable |

### 3.8 chk1 (equal-pace check, 2026-11-25)

| | |
|---|---|
| What | `sym160`: both sides at k 160; `rev_opp160`: us 110, it13 160; 100 games each |
| Rules | arena v3, gate on |
| Config / results | local copy `runs/study/tune/chk1/{candidates,sym160,rev_opp160}`; PACE `runs/tune/chk1/`; sync script `cluster/phase0_chk1.sh` |
| Logs | `runs/study/tune/chk1/<cand>/jobs.tsv` (job 16153523 for sym160) |
| Write-up | `docs/plan_league_2026-11-25.md` phase 0; `docs/custom_engine_spec_v7_league.md` |
| Headline | `sym160` 0.45 [0.356, 0.548], `rev_opp160` 0.02 [0.006, 0.07] (`runs/study/study.json`) |
| Gaps | 100 games a row; the plan doc still shows the early 4-0 / 0-6 reading, not the final numbers |

### 3.9 league1 (league pilot, spec v7, 2026-11-27 to 2026-11-28)

| | |
|---|---|
| What | 2 iterations on narrow it13, hybrid config plus `--pace --league --think-labels --think-policy --think-weight 0.1 --gate2`; two-score gate (equal and free pace vs stock it13) |
| Rules | self-play S1, S2, S3 (`docs/real_rules.md`); gate on; gate2 at arena v3 |
| Config | `cluster/launch_league_pilot.sh`; PACE `runs/full/league1/launch_settings.txt`, `gate2/wave2.json`, `pilot_jobs.tsv` (PACE only, not checked) |
| Results | PACE `runs/full/league1/runs/rl-itN/stages/gate2.done`, `gate2/nets/<sha16>/{equal,free}/`; read with `python3 cluster/league_pilot_status.py runs/full/league1` (PACE only, not checked) |
| Logs | PACE `runs/full/league1/watchdog.log`, `runs/rl-loop.log` (PACE only, not checked) |
| Write-up | `docs/custom_engine_spec_v7_league.md`; local smoke `docs/wave2_local_check.md` section 12.4 |
| Headline | Read off PACE on 11-28 (PACE only, not checked): equal pace vs stock it13, incumbent 0.531, it1 0.499 (not promoted), it2 0.516 (promoted on the gate sum); 62.8 of 100 GPU-hours |
| Gaps | No doc holds the result. it2 was promoted although its equal-pace score fell: the sum rule (`d_equal + d_free >= 0`, spec v7 3.2) lets the free arm outweigh it. The cap was 100 at launch, not the 75 of spec v8 7.1 |

### 3.10 Exploiter pilot xit13a and xfairya (spec v8, planned)

| | |
|---|---|
| What | `xit13a`: trained only against frozen it13 (cap 38 GPU-h); `xfairya`: only against Fairy-Stockfish at equal pace (cap 42) (`docs/custom_engine_spec_v8_exploiters.md` 7.1, 8) |
| Rules | as designed: hybrid flags (gate on), arena v3; a real-rules variant is being added in today's swarm |
| Config / results / logs | would be PACE `runs/full/{xit13a,xfairya}/`, launched by `cluster/launch_exploit_pilot.sh` from a separate clone |
| Write-up | `docs/custom_engine_spec_v8_exploiters.md`, `docs/fairy_equal_pace.md`, `docs/wave2_local_check.md` section 13 |
| Headline | none: not launched. The Mac smoke (`runs/smoke_x8/`) is plumbing only (4-game gates) |
| Gaps | Every Fairy row of the smoke read `pace_unfair` (`docs/wave2_local_check.md` 13.3); unresolved until PACE gate parts are read |

### 3.11 Planned real-rules training pilot

| | |
|---|---|
| What | A training pilot with rl-loop `--real-rules` (durative tree, no gate, no sit-off, drop-blockable never mate, no fifty-move draw) and `GATE2_RULES=real`, plus real-rules exploiter arms |
| Where | Its launcher is being written in today's swarm; it was not in the tree when this file was written |
| Gaps | It must not mix with hybrid1 or league1 data (`docs/real_rules.md`, "What changes for results") |

### 3.12 rescore_real (real-rules re-score, launched on PACE 2026-11-28)

| | |
|---|---|
| What | One gate2 equal arm per row: our engine with it13 at k 110 vs stock it13 at k 110, 400 games at 60 s. Rows `gated` (the hybrid as trained so far), `real` (`--real-rules`), `real_cont` (`--real-rules --continuity`) |
| Rules | arena `real` (no sit-off adjudication, real ply cap); our engine: gate on in `gated`, off in `real*`; it13 keeps its own gate and mate rule (O1) |
| Config | `cluster/launch_real_rescore.sh`; PACE `runs/rescore_real/<row>/launch_settings.txt`, `gate2/wave2.json` (PACE only, not checked) |
| Results | PACE `runs/rescore_real/<row>/gate2/nets/<sha16>/equal/summary.json`; merged by rerunning `bash cluster/launch_real_rescore.sh` (PACE only, not checked) |
| Logs | PACE `lb_rescore_real_<id>.log`, part logs `eval_<id>.log` in each part folder (PACE only, not checked) |
| Write-up | `docs/real_rules.md` |
| Headline | none yet; the launcher estimates about 7 GPU-hours a row plus the build |

### 3.13 Local smokes (not results)

`runs/wave2/{local-int,int-ab,int-shared}`, `runs/wave2_local/*`, `runs/smoke_league/{e2e1,e2e_fix}`,
`runs/smoke_x8/{league1,xit13a,xfairya}`, `runs/smoke_fairy/x2`, `runs/think_gain_check/local_11525`,
`runs/tune_local/local1`, `runs/strength/match_*`: Mac plumbing checks with 2-8 game gates or small local matches,
written up in `docs/wave2_local_check.md` and `docs/strength_harness.md`. The local `runs/smoke_x8/league1` is not
the PACE league1 run; it shares only the name. None of them is a training result.

## 4. Gaps, in one list

1. **No result is in git.** `runs/` is ignored. PACE holds the only copy of every training run's results; a few
   evaluation rows are synced into `runs/study` and `runs/pace_wave2`.
2. **Most PACE results are in no doc.** ab2, hybrid1's it1 gate, league1, the wave 2c r4 rows, benches and smokes,
   and 8 of the 11 wave 2 rows exist only as PACE files and earlier session reads.
3. **ab2 narrow it2, 0.5525 vs it13 over 400 games, was never reported** (11-27 claims audit).
4. **hybrid1 `results.tsv` misses its it2 row**; the file is rewritten only when a job ends normally.
5. **The D1 "equal clock" claim is false** (section 3.1): it13 played fixed 800 nodes at an unmeasured 0.65 ms/node.
   It still stands in `docs/wave2_tests.md` line 4 and the `cluster/launch_checks.sh` line 188 comment.
6. **`vs_it13` in `results.tsv` and anchor `hybrid-it13` are the it13 network in our engine**, not stock upstream
   it13; one 11-25 report mixed them up. hybrid1 never played the `upstream-it13` anchor.
7. **Every score and every training sample so far comes from rules real bughouse lacks** (section 1): the sit gate,
   the 5 s sit-off adjudication, and in self-play also the stock mate rule and the fifty-move draw.
8. **The hybrid1 it2 anchor measured ms/node cold** (part1 0.0523 vs 0.0403, `docs/fairness_audit_2026-11-25.md`).
9. **league1 promoted it2 with a lower equal-pace score**, through the sum rule.
10. **No saved GO/NO-GO**: `decide_full_run.py` prints its decision, and no round folder keeps it.
11. **Undescribed runs**: wave 2c rounds r1-r3, ab1's end, the search-balance prior jobs, the phase-1 wave folders
    (only `runs/waves_report.txt` is local).
12. **Stale write-ups**: `docs/beat_stock.md` has no results section; the chk1 line in
    `docs/plan_league_2026-11-25.md` shows the early reading.
13. The 11-27 claims and ops audits that found items 3, 4 and 6 are not in this repo.
