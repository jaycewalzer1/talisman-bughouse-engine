# Strength plan: better moves at equal pace, under real rules (2026-11-28)

Scope: how to spend the GPU budget so our engine **chooses better moves** than stock upstream it13 when both get the
same think time per move. Time management and the waiting strategy are a separate workflow running alongside this one.
They come up here only where they share the budget or the gate.

Read-only survey of the repo at `fe069fb` (fork `third_party/wave2-hivemind` at `ba6a48b`). The lit-review inputs
came from three research agents and one code inventory. Paper claims are repeated with their citation as those agents
gave it. Where I did not check a claim myself, it says **not verified**. The critique pass (last section) checked
the paper claims against the sources where they could be fetched: Wu 2019 (arXiv 1902.10565), Tian et al. 2019
(arXiv 1902.04522), Czech, Korus, Kersting 2021 (arXiv 2012.11045), Wang et al. 2023 (arXiv 2211.00241),
KataGoMethods.md, and Braun 2026 (arXiv 2609.37447, read from its arXiv HTML). The three 2026 papers exist on arXiv:
Braun, "Engineering Efficient Self-Play Chess" (2609.37447); Monroe et al., "Chessformer" (2605.19091); Muppidi et al.,
"Finding the Time to Think" (2606.26463). AlphaStar's Fig. 3 numbers (Nature is paywalled) are still **not verified**.

Short names: `W2:` = path inside `third_party/wave2-hivemind/`; "it13" = stock upstream hivemind v3.0.3 with the it13
net, unless it says "it13 in our engine".

---

## 1. Diagnosis

### 1.1 Why no run gained equal-pace strength

| # | Cause | Evidence |
|---|---|---|
| 1 | **Training targets come from searches ~25x shallower than the match.** Self-play searches 800 nodes. A 120 s match search gets about 20k nodes (120 s / 110 / 0.053 ms), or about 25k at the warm 0.043 ms/node. The net learns to predict a weak search, and the deep playout cap that could close the gap never produced a measured arm. | `docs/strength_harness.md:187`; `docs/speed_gap.md:18-23`; `W2:src/hivemind/cli/selfplay.py` (800 nodes, per inventory); `docs/training_runs.md:146` |
| 2 | **Self-play cannot punish a shared habit.** hybrid1 it2 learned to hoard pieces: drop rate 0.301 against 0.362, and 35.5% of pieces never dropped against 23.3%. Its search eval was 0.17-0.25 too optimistic. Both sides of a self-play game share the trait, so the value targets see it as neutral. | `docs/hoarding_diagnosis.md:51-68, 77-80` |
| 3 | **The gates could not see the target, or let a loss through.** The 100 ms gate passed hybrid1 it2 at 0.525, and the same net then scored 0.365 at 120 s. league1's `sum` rule promoted it2 on an equal-pace d of -0.015. | `docs/training_runs.md:145, 158, 196-197`; `docs/real_rules.md:102` |
| 4 | **Measurement bias against us.** Cold ms/node charged our engine about 20% more, so it searched 16-22% fewer nodes per game. The long test's 0.514 is about 0.493 at true speed. | `docs/speed_gap.md:37-46`; `docs/hoarding_diagnosis.md:41`; `docs/elo_hunt_analysis.md:16-20` |
| 5 | **Too few iterations, and nothing repeated.** About 8 trained iterations from it13: ab2 (narrow and wide arms, 2 each), hybrid1 (2) and league1 (2), each lineage 2 iterations long. The one high read, ab2 narrow it2 at 0.5525 over 400 games, was never reported, was against it13 **in our engine** at the 100 ms gate, under the old rules, and is PACE only (`docs/training_runs.md:119, 244`). Upstream took 13 iterations of 100k games for +156 Elo over its own it0 (self-relative). | `docs/training_runs.md:77, 113, 145, 196`; `W2:docs/training.md:29-31` |
| 6 | **The gates are too small for the effects sought.** A 400-game gate has a 95% CI of about ±0.05 (0.365 [0.318, 0.411]). league1's equal-arm d had SE 0.031. A +20 Elo change is d = +0.029, below one SE. | `docs/hoarding_diagnosis.md:40`; `docs/real_rules.md:102`; section 2.1 below |

Bottom line: the loop never measured the thing we want (equal pace vs stock it13, warm, at the match's depth) with
enough games, and the data it trained on rewarded a self-play convention. None of this shows that RL cannot improve
it13. It shows that these runs could not have shown it.

### 1.2 What real rules change

| Change | Effect on this plan | Source |
|---|---|---|
| All past training data and scores used invented rules: the sit gate (T1), 5 s sit-off adjudication (S1/A8), drop-blockable check as mate (S2) and the fifty-move draw (S3) | None of hybrid1, league1 or ab2 data may be reused for real-rules training. Every baseline has to be re-measured. | `docs/real_rules.md:46-48, 58, 79`; `docs/training_runs.md:22-35` |
| `--real-rules` forces the **durative tree**, because the v3 tree hangs without the gate | Our real-rules engine starts from the tree that scored **0.227** (gate off) and 0.206 (gate on), against 0.436 for the v3 tree, all with the it13 net. The spec's "move choice, not speed" argument is made for the gate-on row (15.7 nodes/ms against 16.0 for v3). The gate-off row, the one real rules use, searched 12.2 nodes/ms, against 20.3 for it13, so its 0.227 mixes speed and move choice. The structural cause is D2, asynchronous single-seat sequencing. In the durative tree, agreement with it13's 64k-node move does not rise with nodes (57/50/55% at 1k/4k/16k). | `docs/real_rules.md:58, 85-87`; `docs/custom_engine_spec_v5_continuity.md:9-35`; `docs/durative_diagnosis.md:40-57` |
| it13 still applies its own sit gate and its stock mate rule (O1) | Under the real referee, it13 believes some drop-blockable checks are mate and never waits when behind. The second is a waiting-strategy lever. The first is a small move-quality edge for a net trained on the real mate rule (size not verified). | `docs/real_rules.md:70` |
| The continuity fixes (team tree reuse, joint plans, plan carry) target D2 directly | Their real-rules score is the open question. `rescore_real` (rows `gated`, `real`, `real_cont`) is running on PACE with no result yet. | `docs/training_runs.md:218-228`; `docs/custom_engine_spec_v5_continuity.md:36-40` |

The most important point in this plan: **the real-rules starting score is unknown, and it could be far below 0.5.**
The 0.21-0.25 came from a network never trained in the durative tree (`docs/custom_engine_spec_v5_continuity.md`
"Why"). Training in that tree is the first thing that can fix it, and it is also the first training anyone has done
under the rules of the final.

---

## 2. Ranked candidates for move quality at equal pace

### 2.1 What a gate can detect (computed here)

Per-pair score SD: σ ≈ 0.31-0.34. 0.338 comes from the local nodur-vs-it13 pentanomial [17, 0, 45, 1, 22] over 85
pairs (`docs/strength_harness.md:179`), computed here. 0.31 is implied by league1's equal-arm SE of 0.031 for a
difference of two 200-pair arms (`docs/real_rules.md:102`). One-sided α = 0.05, power 0.8 (z sum 2.49). +20 Elo =
score 0.5288 (d = 0.0288).

| Design | Pairs | Smallest d detected | in Elo |
|---|---|---|---|
| **Head-to-head**, candidate vs control | 200 (400 games) | 0.055-0.059 | +38 to +42 |
| Head-to-head | 400 | 0.039-0.042 | +27 to +29 |
| Head-to-head, **for +20 Elo** | **720-850 (1,440-1,700 games)** | 0.029 | +20 |
| **Differenced**, each arm vs it13 (gate2 style) | 200 per arm | 0.077-0.084 | +54 to +59 |
| Differenced, for +20 Elo | 1,440-1,700 per arm (5,800-6,800 games) | 0.029 | +20 |
| Final match, one arm vs it13 | 100 (200 games) | 95% CI ±0.061-0.066 | about ±45 |

Cost: about **1.6 GPU-minutes a game at 120 s** (`cluster/launch_final_match.sh:13`). At 60 s the figures disagree:
about 1.05 per game (`cluster/launch_real_rescore.sh:15`: ~7 GPU-h per 400) or 1.6 per game
(`cluster/launch_league_pilot.sh:83`: 10.7 per 400). Real-rules games end only by mate or flag, so they may run longer
(not measured). Planning figure: **a fixed-sample +20 Elo head-to-head test costs 25-45 GPU-h** (1,440-1,700 games at
1.05-1.6 GPU-min a game); differencing against it13 costs four times as much.

The SPRT that exists is not the one the screening needs. rl-loop `--gate2-rule sprt` (`docs/real_rules.md:104`;
`W2:src/hivemind/gate2.py:165-176, 303-313`) runs on the *differenced* design (candidate arm vs it13 minus incumbent arm
vs it13). It is evaluated once, at the gate's last game, so it does not stop early, and "continue" counts as not
promoted. A sequential head-to-head SPRT harness (candidate vs control, early stop at ±2.94) was not found in this
pass (**not verified** that `arena.pool` lacks one). It has to be built or confirmed before P1.

Simulated here (normal approximation per pair, σ = 0.31-0.338, 20k runs, a throwaway script of the critique pass, not in the repo): a sequential
head-to-head SPRT [0, +20], α = β = 0.05, truncated at 850 pairs (1,700 games) with "cap = reject":

| True change | Accepted | Mean games used |
|---|---|---|
| 0 Elo | 3.3-3.5% | 1,070-1,170 |
| +10 Elo | 23-27% | 1,300-1,380 |
| +20 Elo | **67-73%** | 1,060-1,160 |
| +30 Elo | 95-97% | 690-800 |
| +40 Elo | ~100% | 470-550 |

So a test averages about 1,100 games (19-30 GPU-h at 1.05-1.6 GPU-min a game). The cap means a true +20 Elo arm is
missed about 3 times in 10, and a true +10 Elo arm about 3 times in 4.

Consequences for the method:
- **Screen with head-to-head SPRTs** (candidate vs control, same binary, warm-measured, 60 s), and **confirm against
  stock it13 at 120 s** only for the survivors and for the combined net. Head-to-head can mislead if strength is
  non-transitive. The it13 confirmation catches that.
- Effects below about +15 Elo are not worth chasing one by one. Stack them, then measure the stack.

### 2.2 The ranked list

"Elo (est.)" is my judgement from the cited evidence, transferred to bughouse at about 25k match nodes and 800-3,200
self-play nodes. None of these sizes is measured for bughouse, so read every one as **not verified**. "Ablation GPU-h"
includes the training or data the arm needs plus a +20 Elo head-to-head test (38-45 GPU-h), unless noted.

| Rank | Change | Evidence | Built? | Work left | Ablation GPU-h | Elo (est.), uncertainty |
|---|---|---|---|---|---|---|
| **0** | **Real-rules tree baseline: plain durative vs continuity fixes** (prerequisite) | v3 0.436 vs durative 0.227 with the it13 net (`custom_engine_spec_v5_continuity.md:11-16`); D2 structural (`durative_diagnosis.md:48-51`) | Yes: `--real-rules`, `--continuity` (`W2:src/hivemind/wave2.py:16-45`); `rescore_real` running | Read `rescore_real`. Add a 400-game `real_cont` vs `real` head-to-head if the gap is under 0.06 | ~21 (running) + 11 | Sets the floor. The gap between rows could be 0 to +150 Elo |
| **1** | **Train under real rules in the durative tree, with a fixed it13 opponent share** | Hoarding not punished by pure self-play (`hoarding_diagnosis.md:77-80`); AlphaStar: league anchors stop forgetting, small mean gain (Vinyals et al. 2019, Nature 575:350, Fig. 3; panel letters and numbers **not verified**). Neither KataGo nor ELF gates against fixed anchors: KataGo gates against the *current* net, at least 100 of 200 games at 300 visits (Wu 2019, arXiv 1902.10565, App. E), and ELF trains AlphaZero-style without a gate (Tian et al. 2019, arXiv 1902.04522, sec. 2, 5.3). league1 already ran a fixed it13 share of 0.25 (`W2:src/hivemind/league.py:29`) and gained nothing at equal pace (`docs/training_runs.md:196`) | Yes: `cluster/launch_real_pilot.sh` (real1, `LEAGUE=1` for `--league`); shares in `W2:src/hivemind/league.py:26-36` | Real-rules self-play rate is unmeasured (`launch_real_pilot.sh:44-45`): bench first. Settle A10/A12 before any data (`real_rules.md:89-93`) | 2 iterations ~70-100 + test 45 | Largest and least certain item. With a net that has never seen the durative tree, +0 to +150. hybrid1/league1 under old rules gained nothing |
| **2** | **Deeper targets: playout cap (f, k, b) or reanalyse at 4-8x 800 nodes** | KataGo PCR: 1.37x training-time factor (Wu 2019, arXiv 1902.10565, Table 2; verified). But KataGo's PCR makes most searches *cheaper* (p = 0.25 full searches at N = 600, the rest at n = 100, sec. 3.1). It buys more value data, not deeper policy targets, so the 1.37x is not evidence for this arm's k = 4 deep searches. Braun 2026 (arXiv 2609.37447, sec. 4.1.2): PCR was dropped in chess for throughput and target density, and no Elo is reported. ELF: doubling rollouts ≈ +200 Elo at play time (Tian et al. 2019, arXiv 1902.04522, sec. 5.4; verified). That is Go at 800-25,600 rollouts, and as black only 35-200. Our targets are ~25x shallower than the match (1.1 #1), but in the durative tree a deeper search did not move closer to it13's move (`docs/custom_engine_spec_v5_continuity.md:29-31`), so "deeper = better target" is not shown there | PCR yes, off: `--deep-fraction/--deep-multiplier/--fast-nodes` (`W2:engine/src/tools/selfplay.h:116-135`, `selfplay.cc:1423`). Controller: `cluster/search_balance.py`. Reanalyse built, masked until its fidelity test (`docs/search_balance.md:38`) | Measure the durative tree's γ(k·800) cost. Run the reanalyse fidelity test under real rules (clock state restore, `custom_engine_spec_v7_league.md:52`) | Arm ~80 (2 iterations at f = 1/8, k = 4, about 1.4x cost per game, `search_balance.md:78-80`) + 45 | +10 to +60 over the plain arm at the same GPU-h. It addresses the most concrete defect we have, but the transfer from Go is uncertain |
| **3** | **KL penalty toward it13's policy during RL** | AlphaStar ablation: +Supervised KL 1020 → 1400 test Elo (Vinyals et al. 2019, Nature; the text puts the component ablations in Fig. 3f, not 3E; numbers **not verified**). StarCraft agents trained from human data, a different regime from fine-tuning it13. Hoarding = policy drifting from it13's drop prior (`hoarding_diagnosis.md:70-73`) | **No**: no KL term in `W2:src/hivemind/distill/` (grep) | Trainer loss: KL(π_θ ‖ π_it13) on recorded positions. it13's policy is computed at training time (one extra forward per batch) or stored. Weight schedule | Trainer-only: ~2 train + 45 test, on shared real1 data | +0 to +40. Mainly insurance against hoarding-type drift. Too much weight freezes it13 in place |
| **4** | **Search-parameter SPRTs at the final pace: cpuct, policy temperature, FPU, search workers × batch, Gumbel root on/off** | Leaf parallelism: −19 Elo at 4 leaves per tree, −45 at 16, against 1 leaf, at 1,000 searches per move in chess. Braun says the differences are inside overlapping intervals, and a sweep gives 6.4 ± 4.7 Elo per doubling (Braun 2026, arXiv 2609.37447, sec. 4.1.4, Table 2; verified). The equal-time trade, nodes against leaf quality, is not measured. Our search runs 8 × 4 = 32 leaves in flight (`W2:engine/src/search/search_params.h:29-38`). Policy temperature fitted by cross-entropy, "an Elo question" (`search_params.h:140-146`). KataGo: tuned constant cpuct ≈ +25 (KataGoMethods.md, v1.9.0; verified, at KataGo's playout counts in Go). Repo ranks search params 0..+20 (`docs/elo_hunt_analysis.md:30-34`) | Mostly: UCI `PolicyTemperaturePermille` (`W2:engine/src/interface/uci.cc:584`), `GumbelRootSearch` (`uci.cc:650`; a tiny 2-action pool, `search_params.h:875-891`, not Danihelka's full method), tournament `--contender-cpuct-init` (`W2:engine/src/main.cc:834`). Workers are compile-time (`-DHIVEMIND_SEARCH_WORKERS`, `search_params.h:33-36`), so each value is a build | A UCI/arena path for cpuct and FPU if not exposed (not checked). Builds for 1, 2 and 8 workers | No training. ~20-30 per SPRT on average, cap 30-45 (1,700 games at 60 s). It is one SPRT per *value*, not per knob: cpuct, temperature and FPU each need 2+ values, and workers × batch needs 3 builds, so 10-15 SPRTs ≈ 250-450 | +0 to +30 in total. Must be re-run on the final net, because the best settings move when the net changes |
| **5** | **Q-vs-outcome value blend λ** | CrazyAra ratio 0.15 "lowered value loss" (`docs/theory/08_hivemind_paper_and_engines.md:248`, Czech thesis; not verified). Lc0 q/z blog (Cyanogenoid 2018-10-10). Flags make z noisy (`docs/audit_2026-11-17.md:112-113`) | Yes: `distill-train --search-q-blend` (`W2:src/hivemind/distill/train.py:79-99, 276`), default 0, never run. `--q-value-ratio` in selfplay is a dead flag (`W2:engine/src/tools/selfplay.h:74`, `main.cc:393`, no other use) | Nothing but the run. First screen on held-out real-rules value loss | ~2 train + 45 | +0 to +20. Cheap. Root Q at 800 nodes in the durative tree has unmeasured bias |
| **6** | **Policy surprise weighting** (sample rows by KL(target ‖ prior)) | KataGoMethods.md "one of the larger improvements" (no Elo figure) | No: fixed per-source weights (`W2:src/hivemind/distill/train.py:127-150`, per inventory) | Store the prior or recompute it. Weighted sampler. Use only on deep-search rows | ~2 train + 45 | +0 to +30. No published number |
| **7** | **Auxiliary heads: opponent-reply policy; end-of-game pocket/material per board** | KataGo Table 2: aux policy 1.30x, ownership/score 1.65x (Wu 2019, arXiv 1902.10565). Go-specific, from scratch. Our earlier bughouse aux heads were mis-scaled (`docs/audit_2026-11-17.md:112-116`) | Partly: arrivals head (`W2:src/hivemind/architectures/twin_board.py:142`), WDL and moves-left exist. No opponent-reply head | Head, labels from the next record, loss weight 0.15. Drop from the play ONNX so ms/node is unchanged | ~3 train + 45 | +0 to +30. The Go factors may not carry over to fine-tuning a converged net |
| **8** | **Exploiter vs frozen it13 (victim-play) under real rules** | Wang et al. 2023, ICML (arXiv 2211.00241): >97% vs superhuman KataGo, but the cyclic adversary took 14.0% of the compute used to train KataGo (App. D; verified). Timbers et al. 2022 (as quoted there): 90% vs no-search AlphaZero, 65% at 800 visits (verified as quoted) | Yes: `--exploit it13` (`W2:src/hivemind/exploit.py`), `REAL_RULES=1` on `cluster/launch_exploit_pilot.sh` (commit `70b2be9`). Not launched (`docs/training_runs.md:199-208`) | Victim at its match budget (curriculum up to k 110 at 120 s). Mix in some self-play against forgetting. The earlier "plasticity, Muppidi et al." cite was wrong: arXiv 2606.26463 is about learning planning budgets in real-time RL | Pilot cap ~40 (spec v8 7.1) + 45 | Bimodal: likely 0 to +30, with a small chance of much more if it13 has a real-rules blind spot. Headline must say "beats it13", not general strength |
| **9** | **Forced playouts + policy-target pruning, extended from pass edges to drops** | KataGo 1.25x factor (arXiv 1902.10565, Table 2). Low-prior joint actions are hidden by progressive widening (`docs/audit_2026-11-17.md:68-73`) | Partly: PassExploration for pass edges only (`docs/custom_engine_spec_v3_engine.md:28`) | C++ in the self-play writer for drop edges | ~80 (needs its own self-play) + 45 | +0 to +25 |
| **10** | **Human real-rules data (FICS ~3.7M BPGN with clocks; chess.com) as a supervised mix-in** | CrazyAra: a RISEv2 net trained on ≈0.5M lichess human games, then improved by 436 ± 30 Elo over ≈2.37M **self-play** games (Czech, Korus, Kersting 2021, arXiv 2012.11045, evaluation section, citing Czech 2019; verified). That is an RL gain over an SL start, not the gain from mixing human data into an RL-trained net, so it says nothing about this arm's size. Corpus: `docs/theory/08_hivemind_paper_and_engines.md:218-220` | No: BPGN reader not written (`theory/08:252`) | Parser, rating filter, plane fill from clocks, check of board-swap augmentation (`theory/08:255`) | ~20 SL + 45 | +0 to +40 as a mix-in or regulariser. A full SL restart would likely start below it13 (FICS is weaker), so it is not recommended |
| **11** | **Enhanced checks / ε-greedy search** | MCGS paper: crazyhouse at 5 s a move (100k-800k nodes), MCGS ~+110, ε-greedy ~+100, all add-ons ~+310; "for a small amount of nodes the benefit … is relatively small" (Czech, Korus, Kersting 2021, arXiv 2012.11045, Fig. 6; verified). Single board: "enhanced checks" in a joint two-board action under progressive widening is not defined yet | No: only Dirichlet ε in the code (grep `W2:engine/src/main.cc:407`, per inventory). MCGS already on (`search_params.h:96-100`) | C++ options, off by default | No training. ~40 each | +0 to +20 at ~25k nodes. Our match nodes are 4-30x below the paper's |
| **12** | **Variance-scaled cPUCT** | KataGo v1.9.0 with uncertainty weighting: ~+50 against tuned cpuct (KataGoMethods.md) | No | C++ only, no retrain | ~40 | +0 to +20 |
| 13 | Bigger or transformer trunk | Lc0 BT4 "nearly 300" (elsewhere in the post 270) raw-policy Elo over T78, no search, at much larger scale (lczero.org blog "Transformer Progress", 2024-02-28; the author is **not verified** as Monroe). `docs/speed_gap.md:26-29` gives 1,874 batches/s raw inference at batch 8, and a CPU-side cost of ~0.011 of ~0.043 ms/node. It does not say "latency-bound". The plan of 11-25 says skip (`docs/plan_league_2026-11-25.md:36`) | twin-m/l defined (`twin_board.py:317-322`), never trained | Only a speed probe now: ms/node of an untrained twin-m in TensorRT (~1 GPU-h). Decide afterwards | 1 (probe) | Not this budget unless the probe shows twin-m costs ≤ 1.2x ms/node |

Left out on purpose: WDL eval at play time (draws are rare; `search_params.h:153`); MCGS (already on); the
think_gain head and pace (time management, other workflow); population-based training (gate noise of ±0.05 swamps
most hyperparameter effects, `docs/hoarding_diagnosis.md:40`).

### 2.3 How the arms are built so most are cheap

- **One shared real-rules base.** Run `real1` (rank 1) for 3 iterations. Its self-play data is the common input for
  every trainer-only arm (ranks 3, 5, 6, 7, 10). Each of those arms is one retrain from the same generator on the same
  data (~1.7 GPU-h, `docs/search_balance.md:57`) plus its test. Seeds and step counts are matched.
- **Self-play arms** (ranks 2 and 9) need their own data. Each is 2 iterations from the same generator at the same
  GPU-h cap as a control continuation.
- **Search arms** (ranks 0, 4, 11, 12) need no training: same net, two settings, head-to-head.
- Every test uses the same binary on both sides, `MEASURE_WARM_MS=3000 MEASURE_REPEATS=10` (`docs/speed_gap.md:54-55`),
  real-rules arena (`GATE2_RULES=real`), equal k 110, think head off (`docs/custom_engine_spec_v7_league.md:89`).

---

## 3. Schedule (about 6,700 GPU-h)

The waiting-strategy workflow shares this budget. The split below gives it 1,000 GPU-h (open decision 1).

| Phase | What | GPU-h | Gate / output |
|---|---|---|---|
| **P0 Baselines** | Read `rescore_real` (running). Bench real-rules self-play games per GPU-h. Control: it13-in-our-engine vs itself under real rules (200 pairs, checks the harness reads 0.50). twin-m speed probe | 60 | Real-rules starting score S0 vs stock it13; real games/GPU-h; tree choice (`real` or `real_cont`) |
| **P1 Search SPRTs on the it13 net** | Ranks 4 (cpuct, temperature, FPU, workers × batch, Gumbel), 11, 12 if built. Head-to-head at 60 s, SPRT [0, +20], cap 1,700 games each. Needs the sequential head-to-head harness (2.1). 300 covers about 10-15 SPRTs, so prioritise values rather than sweeping grids | 300 | Best search settings, used by all self-play from here on |
| **P2 Shared base** | `real1`: 3 iterations of 10k games, `--league` with a fixed it13 share ≥ 0.25, gate rule `equal_first` (the `launch_real_pilot.sh` default), **not** `sprt` (see the P4 stop rule). About 40 + 29 + 29 GPU-h by the launcher's estimate (`cluster/launch_real_pilot.sh:44-45`) plus a 10.7 GPU-h anchor read | 150 | Base net B3 and shared data. B3 vs it13, 200 pairs at 120 s |
| **P3a Trainer-only arms** | Ranks 3, 5, 6, 7 (and 10 if the parser exists): retrain from B2 on B-data, head-to-head vs the control retrain | 250 | Each arm accepted or rejected |
| **P3b Self-play arms** | Rank 2 (PCR, or reanalyse if the fidelity test passes), rank 9, rank 8 (exploiter pilot): 2 iterations each from B3 vs a control continuation | 500 | Each arm accepted or rejected |
| **P3c Stack check** | All accepted changes together, 2 iterations from B3, vs the control continuation and vs stock it13 at 120 s (400 pairs) | 150 | Go / no-go for P4 |
| **P4 Scale-up** | One long run with the stack. At ~40-50 GPU-h per 20k-game iteration that is about 70-90 iterations. The parts: 27.5 self-play at 726/GPU-h (`cluster/gpu_budget.py:100`, a v3-tree, 800-node bench, not real rules); ~3 for val and train (`gpu_budget.py:136`); 7-10.7 for the candidate's 400-game gate arm (the incumbent's arm is not replayed while it stays the incumbent: `cluster/launch_league_pilot.sh:83-84` charges both arms in iteration 1 and ~11 GPU-h less in iteration 2; `docs/real_rules.md:107`); ~2 for the anchor reads. Deep targets cost more per game: 1.385x at f = 1/8, k = 4 (`docs/search_balance.md:78-80`), which gives about 55-60 iterations | 3,600 | Incumbent net |
| **P5 Final tuning** | Re-run the P1 SPRTs that won, on the final net. 400 pairs vs stock it13 at 120 s as the pre-final read | 230 | Final net + settings |
| **Final match** | 200 games at 120 s (~5.3 GPU-h a pairing; `cluster/launch_final_match.sh` is a three-engine round robin, ~16 GPU-h, `:13`) plus slack. **The launcher hard-codes `RULES=v3` (`cluster/launch_final_match.sh:73`)**, so it needs a real-rules switch before the final | 30 (reserve) | Headline |
| Waiting-strategy workflow | other workflow | 1,000 | — |
| Contingency | reruns, crashes, PACE build jobs | 430 | — |
| **Total** | | **6,700** | |

### Stop rules

- **P0:** if both `real` and `real_cont` score below 0.35 vs stock it13, do not start P1/P3. Give P2 the first
  claim on P3's hours, because the net has to learn the durative tree before anything else matters. If B3 is still
  below 0.40, raise it with the user: the real-rules final may need a tree change, not more training.
- **Each SPRT:** stop at LLR ±2.94 (α = β = 0.05, `docs/real_rules.md:104`) or at the 1,700-game cap. A cap hit
  counts as rejected.
- **P3c:** go to P4 only if the stack beats the control continuation (SPRT accepted) **and** its 120 s score vs stock
  it13 is not below B3's minus 1 SE. Otherwise drop the arm with the smallest single gain and run P3c again, at most
  twice. Then scale up the best single accepted arm, or the control if none was accepted.
- **P4, every iteration:** never `sum`. **Do not use `sprt` as the per-iteration promotion rule at the gate's 200
  pairs.** It takes a single look at the last game (`W2:src/hivemind/gate2.py:303-313`) on the differenced design, and
  in simulation (σ = 0.31-0.338) it promotes a true +20 Elo candidate 0.1-0.4% of the time, +60 Elo 9-19%, and +80 Elo
  29-50%. The generator would almost never change. Use `equal_first` with its defaults: promote at d ≥ 0, refuse a
  significant drop (`docs/real_rules.md:103`). That is close to KataGo's rule, at least 100 of 200 games against the
  current net (Wu 2019, App. E), and upstream's, replace unless below 50% (`W2:docs/training.md:33`). Let the anchor
  reads below guard against drift.
  Every 5 iterations, play 200 pairs vs stock it13 at 120 s.
  - If 3 anchor reads in a row are not above the best so far, stop and diagnose before spending more.
  - If one anchor read falls more than 0.06 (about 2 SE) below the best, revert to the best net.
  - If the hoarding monitor (`tools/hoarding_diagnosis.py`) shows a drop rate below the it13-vs-it13 reference, raise
    the KL weight or the it13 share. The 0.33 reference (`docs/hoarding_diagnosis.md:51-52`) is from old-rules games
    with the sit gate on. Re-measure it under real rules in P0 before using it as a threshold. Part of hybrid1's gap
    came from the positions reached, not the policy (`docs/hoarding_diagnosis.md:70-73`).
  - Hard cap from the watchdog: `GPU_HOURS`.
- **Reserve:** the 30 GPU-h for the final match are never assigned to an arm (`cluster/gpu_budget.py:98`).

---

## 4. What is realistic

Final 200-game score vs stock it13 at 120 s, move quality only (no waiting-strategy gains included):

| Case | Assumption | Score range | Why |
|---|---|---|---|
| Bad | The real-rules tree stays near its old level, and training does not fix D2 | 0.25-0.40 | `ref_120` 0.227 with the old net (`custom_engine_spec_v5_continuity.md:11`); no fix of D1/D3 raised agreement (`durative_diagnosis.md:66-70`) |
| Middle | Training adapts the net to the durative tree and reaches parity; search tuning and one or two training changes add +10 to +30 Elo | 0.48-0.56 | The best equal-pace reads so far are 0.49-0.53 (`elo_hunt_analysis.md:16-20`; league1 incumbent 0.531, `training_runs.md:196`); repo ranks search params 0..+20 (`elo_hunt_analysis.md:30-34`) |
| Good | Deep targets plus a fixed-it13 share turn into real RL gain at scale, as upstream got from its own 13 iterations | 0.58-0.65 | Upstream +156 Elo over it0 in 13 × 100k games (`training_runs.md:77`, self-relative, so inflated against a different opponent); P4 buys a similar or larger number of games |

My central estimate is **0.50-0.56**, with about one chance in four of the bad case. That probability is a judgement,
not a computation. The final itself adds ±0.06-0.07 of sampling noise (2.1). Stock it13's own beliefs under the real
referee (O1) are a separate edge, and the waiting workflow is the one that takes it.

What would make it fail:
1. The durative tree cannot be learned around (D2), so no net trained in it plays as well as the v3 tree did.
2. Real-rules self-play is much slower than 726 games/GPU-h (unmeasured, `cluster/launch_real_pilot.sh:44-45`),
   which shrinks P4.
3. Another shared self-play convention, like hoarding, appears and the gates miss it because the it13 share is too
   small.
4. Accepting arms on noise, and missing real gains. If every arm were null, a truncated SPRT accepts about 3.5%
   (2.1), so 8-10 arms plus 10-15 search SPRTs give about 0.6-0.9 false accepts in expectation. A true +20 Elo arm
   is missed about 30% of the time, and a true +10 arm about 75%, so most of the "stack small effects" plan rests on
   arms the screen cannot see. Trainer-only arms also differ from their control by training seed. One seed-only
   retrain (same data, new seed) tested like an arm would show that noise floor. It is not in the plan. P3c is there
   to catch false accepts.
5. A different measurement artifact (cold ms/node, mislabelled anchor) biases the gate again (`training_runs.md:240-259`).
6. Engineering collisions with the other workflow editing the same tree delay ranks 3, 6, 7 and 9 past the window.

---

## 5. Open decisions for the user

1. **Budget split** between this plan and the waiting-strategy workflow. I assumed 1,000 GPU-h for waiting.
2. **Repetition and latency rules (A10/S4, A12)** must be fixed before any real-rules data is generated: drop the
   arena's drop-reset of the repetition count or keep it, and keep or zero the 100 ms minimum and 0-150 ms lag
   (`docs/real_rules.md:89-93`). Changing either later throws away the data.
3. **Screening by head-to-head** (candidate vs control) instead of vs it13. It is 4x cheaper, and only survivors get the
   it13 check. Yes or no?
4. **Tree for the final:** `real` or `real_cont`, decided by P0. Or should the final keep any non-durative option open
   (the v3 tree needs the gate, which real rules forbid)?
5. **Which unbuilt pieces to build:** the KL anchor (rank 3), surprise weighting (6), the opponent-reply head (7),
   forced playouts on drops (9), the FICS parser (10), the C++ search add-ons (11, 12). Each needs engineering in the
   tree the other workflow is editing.
6. **Exploiter framing:** is "beats it13 at equal pace" an acceptable headline if the exploiter arm (rank 8) is what
   wins?
7. **What "equal pace" means in the final:** fixed clock/k per move with the think head off (the gate's equal arm), or
   equal clocks with each side free to allocate. This plan assumes the first.
8. **Network size:** stay at twin-s, unless the speed probe in P0 shows twin-m nearly free at batch 8.

---

## Critique notes (skeptical review, 2026-11-28)

Read-only review: every repo citation was opened at the cited lines, and the paper claims were checked against the
papers where they could be fetched. Nothing was built, run on PACE, staged or committed. The only computation was a
local normal-approximation simulation of the SPRTs (20k runs each, σ = 0.31 and 0.338 per pair).

### What was changed

1. **Header:** the three 2026 papers exist on arXiv and Braun's claims were checked. Muppidi et al. is about planning
   budgets, not plasticity, so that cite was removed from rank 8. AlphaStar's Fig. 3 numbers are still not verified.
2. **1.1 #5:** 6 → 8 trained iterations, because ab2 had two arms. Added ab2 narrow it2 at 0.5525 (it13 in our
   engine, 100 ms, old rules, PACE only, `docs/training_runs.md:119, 244`), which the plan had left out.
3. **1.2, durative row:** the spec's "not speed" argument covers the gate-on row only. The gate-off real-rules row
   ran at 12.2 nodes/ms against it13's 20.3 (`docs/custom_engine_spec_v5_continuity.md:13-16`). Added that durative
   agreement with it13 does not rise with nodes (`:29`).
4. **2.1, cost:** a +20 Elo fixed-sample test costs 25-45 GPU-h, not 38-45. The low end was dropped although the
   plan cites the 1.05 GPU-min rate itself.
5. **2.1, SPRT:** the built `sprt` rule is differenced and takes a single look at the last game
   (`W2:src/hivemind/gate2.py:165-176, 303-313`). It is not a sequential head-to-head test, so the plan's "built"
   overclaimed. Added the truncated-SPRT power table (+20 Elo found 67-73%, +10 Elo 23-27%, false accept 3.3-3.5%,
   about 1,100 games on average).
6. **Rank 1:** "KataGo/ELF gate against fixed anchors" was wrong. KataGo gates ≥ 100/200 against the current net (Wu
   2019, App. E). ELF has no gate, and its sec. 5.3 has AZ-style training beat AGZ-style training 100:0 on small nets.
   Noted that league1 already tried a 0.25 fixed it13 share.
7. **Rank 2:** KataGo's 1.37x comes from PCR making most searches *cheaper* (p = 0.25, N = 600 / n = 100). It is
   not evidence for k = 4 deeper targets. Braun's chess "counter-result" was checked: PCR was dropped for throughput
   and target density, with no Elo reported. ELF's +200 Elo per doubling was checked, with its range and colour
   asymmetry.
8. **Rank 3:** the panel is 3f, not 3E (per the paper's text as quoted in search results; numbers not verified).
9. **Rank 4:** Braun's −19 / −45 were checked. They are at 1,000 searches a move, inside overlapping intervals, about
   6.4 ± 4.7 Elo per doubling. P1's cost is one SPRT per *value*: 10-15 SPRTs ≈ 250-450 GPU-h, not 200-250 for 5-6
   knobs.
10. **Rank 8:** 14% is "of the compute used to train KataGo" (App. D). Timbers's 90% / 65% was checked as quoted.
11. **Rank 10:** CrazyAra's +436 is RL self-play gain over an SL start. It does not support an SL mix-in estimate.
12. **Rank 11:** checked, at 5 s a move. Added that "enhanced checks" is single-board and undefined for joint
    two-board actions.
13. **Rank 13:** `docs/speed_gap.md:26-29` does not say "latency-bound". The BT4 figure is "nearly 300" or 270
    raw-policy Elo, with no search, and the author is not verified as Monroe.
14. **P2 / P4 gate rule:** `sprt` at 200 pairs would promote a true +20 Elo net with probability 0.1-0.4%, and +80
    Elo only 29-50%, so P4 would freeze the generator. Switched to `equal_first` (d ≥ 0, refuse a significant drop),
    which is close to KataGo's and upstream's rules, with the anchor reads as the guard.
15. **P4 arithmetic:** 40-50 GPU-h per iteration holds only because the incumbent's gate arm is not replayed. The
    726 games/GPU-h is a v3-tree bench. Deep targets (1.385x) give about 55-60 iterations, not 70-90.
16. **Final match:** `cluster/launch_final_match.sh:73` hard-codes `RULES=v3`, and the launcher is a three-engine
    round robin (~16 GPU-h, `:13`). A real-rules switch is missing.
17. **Hoarding threshold:** 0.33 is an old-rules reference. Re-measure it under real rules before using it.
18. **Section 4 #4:** "about one false accept" corrected to about 0.6-0.9 across all screens. Added the missed-gain
    rate and the missing seed-only null arm.

### Checked and correct

- `cluster/gpu_budget.py:98` (reserve 30) and `:100` (726 games/GPU-h).
- 20000 / 726 = 27.5 GPU-h of self-play per iteration.
- The schedule sums to 6,700.
- σ = 0.338 from the pentanomial [17, 0, 45, 1, 22].
- σ = 0.31 implied by league1's SE of 0.031 at 200 pairs a side.
- The detectable-d table: 0.055-0.059 at 200 pairs; 720-850 pairs for +20 Elo; differenced 0.077-0.084; final ±0.061-0.066.
- +20 Elo is a score of 0.5288.
- The other code citations: `selfplay.h:116-135`, `search_params.h:29-38/96-100/140-146/153/875-891`, `uci.cc:584/650`,
  `main.cc:393/834`, the dead `--q-value-ratio` (`selfplay.h:74`, `main.cc:393` only), no KL term in `distill/`,
  `twin_board.py:142/317-322`, `league.py` shares (0.5, 0.25, 0.25), commit `70b2be9`.

### Still uncertain

- σ comes from a 30 s, old-rules, gate-on local match and from old-rules league1 gates. Under real rules, where
  games end only by mate or flag, the spread, the game length and the GPU-min per game are all unmeasured.
- Why 60 s and 120 s games both cost ~1.6 GPU-min (`launch_league_pilot.sh:83` against `launch_final_match.sh:13`)
  while `launch_real_rescore.sh:15` implies 1.05 is not explained.
- AlphaStar Fig. 3 numbers and the Cyanogenoid q/z blog are not verified. The Czech thesis's "lowered value loss"
  is known only through `docs/theory/08_hivemind_paper_and_engines.md:248`.
- Whether `arena.pool` already has a sequential head-to-head SPRT.
- What rl-loop does when a candidate is not promoted (whether training continues from the candidate or from the
  generator). This matters for P2 and P4 and was not checked.
- All "Elo (est.)" sizes in 2.2 are still judgements. The search add-ons (ranks 4, 11, 12) are measured in single-board
  games at 1k-800k nodes, and their transfer to joint two-board actions at ~20-25k nodes is not shown.
- Every evidence base is Go, chess or crazyhouse, mostly training from scratch. None of it is fine-tuning a
  converged net in a tree it was not trained in.
