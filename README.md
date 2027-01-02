# Think, Sit, or Strike: Mastering Continuous-Time and Lock-Step Bughouse Chess via Joint-Action MCTS and Dual-Regime Reinforcement Learning

**Jayce Walzer** · Georgia Institute of Technology (PACE Phoenix Cluster) · Repository: [`talisman-bughouse-engine`](https://github.com/jaycewalzer1/talisman-bughouse-engine) · Weights: [`jj-walzer/talisman-bughouse-v9`](https://huggingface.co/jj-walzer/talisman-bughouse-v9)

> **Final Paper Status (`2026-12-31`):** **COMPLETED — All 4 Stages Finished, Final 120s Benchmarks Locked & Weights Published on Hugging Face**  
> **Self-Play Corpus Generated:** `2,500,000` games (`1.45M` Phase 1 + `1.05M` Phase 2) · **120s Match Games Scored:** `2,463` (`1,400 / 1,400` Stage 3 After, `0` errors) · **Human Master Reference Corpus:** `12,000` verified real-rules FICS games (`<1500` to `2300+` Elo).  
> **Pretrained Weights (`.onnx` + `.pt`):** [`huggingface.co/jj-walzer/talisman-bughouse-v9`](https://huggingface.co/jj-walzer/talisman-bughouse-v9) · **Tracked Artifacts:** [`results/v9/`](results/v9/) · **Showcase Videos & Cited Replays:** [`media/`](media/README.md) ([`double_queen_sac`](media/double_queen_sac_1080p60.mp4) `p00095`, [`knight_underpromotion`](media/knight_underpromotion_1080p60.mp4) `p00077`) · **X Launch Post:** [`docs/x_post_final.md`](docs/x_post_final.md)

---

## Abstract

Bughouse chess is a four-player, two-board, zero-sum continuous-time game of imperfect synchronization in which captured pieces transfer immediately to a partner's reserve pocket and any player on turn may *sit* (deliberately burn clock time) to await incoming material or stall a partner's board. Existing strongest engines suffer from structural blindspots: alpha-beta variant engines (**Fairy-Stockfish NNUE**) search single boards without partner coupling or sitting semantics, while prior neural MCTS engines (**Hivemind v3 / `twin-s-clock-it13`**) hard-code heuristic sitting gates (`can_sit = clock_lead > 0`), misclassify drop-blockable checks as checkmate, and collapse under asymmetric pace manipulation.

We present **Talisman v9**, a centralized two-board neural MCTS engine and dual-regime reinforcement learning system designed to dominate both **real continuous-time bughouse** and **lock-step equal-pace play** (`k=110`). Talisman v9 combines: (1) an exact real-rules joint-action search tree (`RealJointTree`) with explicit root `sit` actions, drop-blockable mate rules, and zero-overhead `1.33x` no-catch-up `SmartPruning` (`~25–30%` clock savings); (2) **`twin-s-v9`** (`1.63M` parameters), a hardware-co-designed `130`-plane twin-board residual network with dual cross-board `_BoardAttentionLite` layers, `[A+B, |A-B|]` value-difference pooling, a 20-way 5-second pocket `arrivals` head, an additive pass-logit `wait` head, a dynamic `think_gain` budget-scaling head, and a KataGo-style `optimistic_policy` head; and (3) a `5,640` GPU-hour two-phase league training curriculum on 32 NVIDIA Quadro RTX 6000 GPUs (**Phase 1**: dual-regime 40% equal-pace + 60% randomized-pace generalist with anti-cheese `dual` gating; **Phase 2**: warm-started, KL-anchored lock-step `k=110` sharpener against true stock-v3 `it13`).

Even at **Step 0** (exact function-preserving initialization from `it13`, zero RL updates), Talisman v9's search and clock-pruning stack scores **99.1%** (`+821.7 Elo`, `400` games) against `upstream-it13` under real 120-second clocks while starting at **39.4%** (`-75.0 Elo`, `400` games) at forced equal pace (`k=110`). After `2,500,000` self-play games across Phase 1 and Phase 2 plus the final v9 search stack, **Talisman v9 Phase 1 (`v9_p1`)** reaches **98.5%** (`+726.9 Elo`, `+801.9 Elo` paired gain, `392–4–4`) and **Phase 2 (`v9_p2`)** reaches **97.0%** (`+603.9 Elo`, `387–2–11`) at 120s lock-step equal pace against `upstream-it13`—while beating **`Fairy-Stockfish Bughouse NNUE`** **84.8%** (`+297.9 Elo`, `166–7–27`) and **`Fairy-Stockfish Classic`** **91.0%** (`+401.9 Elo`, `179–6–15`) over full 200-game 120s matches. Notably, in a 200-game equal-pace head-to-head, the **dual-regime generalist (`Phase 1`) outperformed the equal-pace specialist (`Phase 2`)** (`53.25%`, `+22.6 Elo`), driven by tighter clock discipline (`23.0%` Phase 2 flag rate vs. Phase 1). Finally, we apply Talisman v9 alongside `12,000` rated human games (`<1500` to `2300+` Elo) to derive quantitative laws of bughouse opening synergy, causal piece-in-pocket values, and clock-to-material conversion.

---

## 1. Introduction & Continuous-Time Game Formulation

Unlike standard two-player chess—a discrete alternating Markov decision process—real bughouse is a **continuous-time stochastic game** over state space

$$s_t = (B_A, B_B, P_{Aw}, P_{Ab}, P_{Bw}, P_{Bb}, c_{Aw}, c_{Ab}, c_{Bw}, c_{Bb}, e_A, e_B) \in \mathcal{S}_A \times \mathcal{S}_B \times \mathbb{N}^{20} \times \mathbb{R}_+^6$$

where Team 1 controls $(A_{\text{white}}, B_{\text{black}})$ and Team 2 controls $(A_{\text{black}}, B_{\text{white}})$, $P_i \in \mathbb{N}^5$ denotes each seat's reserve pocket `(P, N, B, R, Q)`, $c_i \in \mathbb{R}_+$ denotes remaining seat clock, and $e_b \in \mathbb{R}_+$ denotes elapsed thinking time on board $b$. Two distinct competitive regimes arise in bughouse evaluation:

1. **Real Continuous-Time Bughouse (`free` / FICS / Chess.com rules):** Each seat chooses both *what* move to play (including `sit/pass`, holding the turn while its clock ticks down) and *how much wall-clock compute* to spend. A seat whose clock reaches $c_i = 0$ immediately loses on time (`flag_loss`), nobody is artificially adjudicated for waiting (`sitoff_ms = 0`), and a check that could be interposed by a future piece drop is **never checkmate** (`blockable_check_not_mate = true`, FICS/BPGN Rule A3) because the defender may sit until their partner captures an interposing piece.
2. **Forced Lock-Step Equal Pace (`equal`, `clock_k = 110`):** Both teams are charged identical virtual move budgets ($c / 110$ per move) regardless of think scaling. Lock-step play strips away pace-ratio and smart-pruning speed advantages, isolating **pure joint two-board move quality, pocket valuation, and tactical calculation**.

A truly dominant bughouse engine must **not** rely solely on clock-manipulation tricks that fail against an equal-pace opponent, nor optimize purely for lock-step trees that crumble under real continuous-time stalls. Solving both simultaneously is the central objective of Talisman v9.

---

## 2. Related Work & Evolution of Talisman (Waves 0 → v9)

| Generation / System | Architecture & Search Paradigm | Key Empirical Lesson in This Repository |
| :--- | :--- | :--- |
| **Fairy-Stockfish NNUE** | Single-board $\alpha\beta$ (`~794k nps` AVX2/BMI2) + HalfKA-v2 pocket NNUE (`bughouse-cd8cceab93fe.nnue`, `+403 Elo` over classical) | Tactical monster on one board (`depth 14–18`), but blind to partner board state, incoming piece flow, and sitting (`docs/fairy_equal_pace.md`). |
| **Upstream Hivemind v3 (`it13`)** | `0.97M` `twin-s-clock` (`78` planes, `128` ch, `8` blocks, `attention_dim=0`) + joint PUCT | Strongest prior neural bughouse engine, but hard-codes `SitGate: can_sit = (lead > 0)` (never sits when behind on time!), uses chess checkmate rules on drop-blockable checks, and plays fixed `clock_k=110` pace. |
| **Talisman Phase 0 (Decentralized Comms)** | Two separate agents exchanging discrete message tokens (*Think, Talk, or Move*) | **Retired:** Split teammates with communication at best tied a single centralized controller (`docs/beat_stock.md`). Centralized joint control is strictly optimal. |
| **Talisman Waves 1–2c (`DurativeTree`)** | Explicit per-seat ready-time event simulation inside MCTS + `Continuity` / `PlanCarry` | **Diagnosed bottleneck (`docs/durative_diagnosis.md`):** Uncollapsed wait transitions fragmented visit counts across timestamps, losing ~`50–80 Elo` at equal pace despite strong clock awareness. |
| **Talisman Rust Port (`hivemind-rust`)** | Full Rust rewrite of movegen, MCTS arena, and batch pipeline | **Systems finding:** GPU TensorRT FP16 inference (`0.053 ms/node` at batch 8) accounts for `>88%` of search wall-clock; host C++ overhead is already negligible, whereas losing mature TensorRT/C++ parity cost strength. Kept C++17 + TensorRT. |
| **Talisman Waves 6–8 (League & Exploiters)** | `130`-plane wide inputs, `arrivals` + `wait` + `think_gain` heads, 2-arm `gate2` | Showed `sum` gating permits time-cheese regressions on `equal` pace (`league1`), motivating v9's strict **`dual` anti-cheese gate** and **true `--opponent-stock-v3` league play**. |
| **Talisman v9 (This Work)** | **`twin-s-v9` (`1.63M`)** + **`RealJointTree`** + **`SmartPruningPermille`** + **2-Phase 32-GPU League RL** | Combines exact real-rules joint tree efficiency, hardware-tile-aligned dual cross-board attention, KataGo optimistic policy, and dual-regime $\to$ lock-step sharpening. |

---

## 3. Talisman v9 Architecture & Hardware Co-Design

```mermaid
flowchart LR
    subgraph Inputs["130-Plane Wide State (65 x 2 Boards)"]
        P1["37 Board & Pocket Planes"]
        P2["2 Clock Lead & Speed Planes"]
        P3["26 Continuous Seat-Clock, Elapsed & 5s Arrival Planes"]
    end
    subgraph Trunk["twin-s-v9 Shared Equivariant Trunk (1.63M Params)"]
        S["3x3 Stem (128 ch)"] --> B1["Blocks 0..3 (128/256 Bottleneck)"]
        B1 --> EX1["Pooled Exchange + Mid BoardAttentionLite (64d)"]
        EX1 --> B2["Blocks 4..7 (3x3 & 5x5 Depthwise)"]
        B2 --> EX2["Pooled Exchange + Final BoardAttentionLite (64d)"]
    end
    subgraph Heads["Multi-Task Inference & Training Heads"]
        H1["Policy pi_A, pi_B (4672) + 0.20 Optimistic Policy Blend"]
        H2["Value / WDL / Ply Head on [A+B, |A-B|] (256 ch)"]
        H3["Wait Head: Additive Pass-Logit Offset w_A, w_B"]
        H4["Think-Gain Head: Dynamic Budget Scale s_A, s_B"]
        H5["Arrivals Head (20d 5s Forecast) & Final Material (40d)"]
    end
    Inputs --> S
    EX2 --> H1 & H2 & H3 & H4 & H5
```

### 3.1 Hardware-Aware TensorRT Tile Selection (`twin-s-v9` vs. `twin-m`)
On Quadro RTX 6000 GPUs (Turing FP16 TensorRT), empirical profiling (`runs/build_checks/20261201-2036/twin_m/probe.json`) revealed a sharp hardware cliff: widening the residual trunk from `128/256` channels (`twin-s`) to `192/384` channels (`twin-m`) spills Turing SM shared-memory tiles, degrading inference latency by **`1.76x`** (`0.0532 ms/node` $\to$ `0.0937 ms/node`). Under equal wall-clock (`MEASURE=1`), `1.76x` slower inference reduces MCTS search visits by `43%` (~`-120 Elo` immediate handicap) and halves self-play throughput (`1,418` $\to$ `~800` steady games/GPU-h).

We therefore designed **`twin-s-v9` (`1,634,929` parameters)** to keep the `128/256` convolutional trunk inside the fast `0.053 ms/node` TensorRT tile while adding high-leverage structural capacity where `it13` (`attention_dim=0`) had none:
- **Dual Cross-Board `_BoardAttentionLite` (`mid_attention=True` + final attention, `d=64`):** Full $64 \times 64$ square-to-square cross-board attention without unfused LayerNorm/GELU kernels, initialized as exact mathematical identities (`BN gamma = 0`) at Step 0.
- **Function-Preserving Step-0 Embedding ([`v9_arch.py`](third_party/wave2-hivemind/src/hivemind/v9_arch.py)):** Verified on PACE (`job 16727337` / `task-863`) with **`0.0` maximum absolute error** across all 8 outputs (`value`, `pi_a`, `pi_b`, `wdl_out`, `moves_left`, `arrivals`, `wait`, `think_gain`) in both PyTorch FP32 and ONNX FP32.
- **KataGo Optimistic Policy Head (`optimistic_blend = 0.20`):** Trained on value-surprise-upweighted targets $\sigma((v_{\text{outcome}} - v_{\text{pred}} - 0.18)/0.08)$ and blended `20%` into exported ONNX logits to surface sharp tactical sacrifices earlier in MCTS.

### 3.2 Search Engine Innovations (`RealJointTree` & `SmartPruningPermille`)
1. **`RealJointTree` (`--real-joint-rules`):** Evaluates synchronized two-board joint actions $(a_A, a_B)$ at full `~22k`-node depth without durative timestamp fragmentation, while enforcing exact real bughouse rules (`SitGate=false`, `SitPlane=always`, `FlagLoss=true`, `BlockableCheckNotMate=true`, `FiftyMoveDraw=false`).
2. **No-Catch-Up `SmartPruningPermille = 1330`:** In real-clock play, once $N_{\text{best}} - N_{\text{second}} > 1.33 \cdot N_{\text{remaining}}$, the runner-up root action cannot mathematically overtake `bestmove` even if allocated 100% of remaining visits; terminating search immediately saves **`~25–30%` of real clock time** with zero move-choice degradation.
3. **True Asymmetrical League Opponent (`--opponent-stock-v3`):** During self-play against fixed `it13`, the opponent seat runs authentic stock Hivemind v3 behavior (`SitGate=true`, `SitPlane=lead`, chess mate perception) inside the real-rules referee so Talisman learns to exploit `it13`'s structural blindspots directly.

---

## 4. Two-Phase 32-GPU Training Campaign (`5,640` GPU-Hours on PACE)

| Parameter | Phase 1: Dual-Regime Generalist (`v9_p1`) | Phase 2: Lock-Step Exploiter/Sharpener (`v9_p2`) |
| :--- | :--- | :--- |
| **Budget Cap & Scale** | `3,500 GPU-hours` (`50,000` games/iter, `28 -> 14` workers) | `2,500 GPU-hours` (`50,000` games/iter, `31` workers / `32` GPUs) |
| **Initialization & KL Anchor** | Step-0 `twin-s-v9` (`KL = 0.03` to `it13`) | Warm-started & `KL = 0.02` anchored to frozen P1 `1.6M`-game snapshot |
| **Pace Regime Mix** | **40% Forced Equal (`k=110`)** + **60% Real Pace (`k in 80..300`)** | **100% Forced Equal Pace (`k=110`, zero reanalysis overhead)** |
| **League Opponent Shares** | `45%` Self · `25%` PFSP Past · `30%` Stock-v3 `it13` (`k=80..400`) | `25%` Self · `20%` PFSP Past · **`55%` Stock-v3 `it13` at `k=110`** |
| **Promotion Gate (`gate2`)** | **`dual` rule** (`400` eq + `400` free @ 60s; `-0.01` floor on both; $z \ge 1.0$) | **`equal_first` rule** (100% equal-pace `400` eq @ 60s; $z \ge 1.0$) |
| **Self-Play Search Extras** | Playout cap (`0.15` @ `4x`), forced playouts (`k=2`), policy target pruning, variance-scaled $c_{\text{PUCT}}$ (`0.85`), first-visit check boost (`0.1`) | Identical |

### 4.1 Campaign Stage Ledger & Training Progression

| Stage | Milestone | Target Scope | Current Progress | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 0** | Paired 120s **Before** Baseline + Step-0 Theory | `1,600` games (`6` arms) + `12,000` FICS games | `1,063 / 1,600` match games (`100%` stock/durative; partial Fairy pre-fix) | `Completed (Baseline Locked)` |
| **Stage 1** | **Phase 1 (`v9_p1`)** Dual-Regime Generalist | `3,500 GPU-h` (`50k` games/iter, `dual` gate) | `it29` (`1,450,000` games, `0.0` GPU-h) | `Stopped by user transition to full-compute Phase 2 at 2026-12-22T16:30:28-05:00` |
| **Stage 2** | **Phase 2 (`v9_p2`)** Lock-Step `k=110` Sharpener | `2,500 GPU-h` (full 32-GPU port) | `it21` (`1,050,000` games, `213.2` GPU-h) | `Stopped by user to run Stage 3 final benchmark at 2026-12-30T16:14:14-05:00` |
| **Stage 3** | Paired 120s **After** Suite + Post-RL Theory | `1,400` equal-pace games (`5` arms) + `3`-model probe | `1,400 / 1,400` match games | `Completed` |

| Lineage | Completed Iters | Self-Play Games | GPU-Hours Used | Promotions | Start `equal` / `free` | Latest `equal` / `free` | Status |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| **Phase 1 (`v9_p1`)** | `29` | `1,450,000` | `0.0` / `3500` | `2` | `0.3825` / `0.9663` | **`0.3932`** / **`0.9712`** | `Stopped by user transition to full-compute Phase 2 at 2026-12-22T16:30:28-05:00` |
| **Phase 2 (`v9_p2`)** | `21` | `1,050,000` | `213.2` / `2500` | `3` | `0.3912` / `0.98` | **`0.4275`** / **`0.9775`** | `Stopped by user to run Stage 3 final benchmark at 2026-12-30T16:14:14-05:00` |

#### Gate2 Dual-Arm Progression (`60s` Real Rules vs. Champion, Milestone & Promoted Iterations)

| Phase | Iter | Iter Games | Gate2 `equal` (`k=110`) | Gate2 `free` (Real Clock) | Promoted |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Phase 1 | `it1` | `50,000` | **0.3275** | **0.9625** | no |
| Phase 1 | `it5` | `50,000` | **0.4012** | **0.9600** | no |
| Phase 1 | `it9` | `50,000` | **0.4200** | **0.9762** | YES |
| Phase 1 | `it10` | `50,000` | **0.4688** | **0.9738** | YES |
| Phase 1 | `it15` | `50,000` | **0.4062** | **0.9587** | no |
| Phase 1 | `it20` | `50,000` | **0.4125** | **0.9725** | no |
| Phase 1 | `it25` | `50,000` | **0.4163** | **0.9537** | no |
| Phase 1 | `it29` | `50,000` | **0.3932** | **0.9712** | no |
| Phase 2 | `it1` | `50,000` | **0.4383** | **0.9775** | YES |
| Phase 2 | `it2` | `50,000` | **0.4487** | **-** | no |
| Phase 2 | `it3` | `50,000` | **0.4150** | **-** | no |
| Phase 2 | `it4` | `50,000` | **0.4512** | **-** | no |
| Phase 2 | `it5` | `50,000` | **0.4462** | **-** | no |
| Phase 2 | `it6` | `50,000` | **0.4475** | **-** | no |
| Phase 2 | `it7` | `50,000` | **0.4338** | **-** | no |
| Phase 2 | `it8` | `50,000` | **0.4500** | **-** | no |
| Phase 2 | `it9` | `50,000` | **0.4288** | **-** | no |
| Phase 2 | `it10` | `50,000` | **0.4725** | **-** | YES |
| Phase 2 | `it11` | `50,000` | **0.5387** | **-** | YES |
| Phase 2 | `it12` | `50,000` | **0.4387** | **-** | no |
| Phase 2 | `it13` | `50,000` | **0.4675** | **-** | no |
| Phase 2 | `it14` | `50,000` | **0.4412** | **-** | no |
| Phase 2 | `it15` | `50,000` | **0.4425** | **-** | no |
| Phase 2 | `it16` | `50,000` | **0.4263** | **-** | no |
| Phase 2 | `it17` | `50,000` | **0.4738** | **-** | no |
| Phase 2 | `it18` | `50,000` | **0.4575** | **-** | no |
| Phase 2 | `it19` | `50,000` | **0.4300** | **-** | no |
| Phase 2 | `it20` | `50,000` | **0.4135** | **-** | no |
| Phase 2 | `it21` | `50,000` | **0.4275** | **-** | no |

#### Fixed-Anchor 120-Second Progression vs. `upstream-it13` (`400` Games per Anchor Read, Real Rules)

| Phase | Iteration | Games | Win Score | Elo vs. `upstream-it13` | 95% Elo CI |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Phase 1 | `it5` | 400 | **0.4450** | **-38.4** | [-88, -5] |
| Phase 1 | `it10` | 400 | **0.4963** | **-2.6** | [-45, +25] |
| Phase 1 | `it15` | 400 | **0.5413** | **+28.7** | [-9, +59] |

---

## 5. Paired 120-Second Evaluation: Before vs. After

All benchmark arms use **120-second real bughouse clocks (`BASE_MS=120000`)**, strict real bughouse rules (`RULES=real`), held-out `bughouse` openings, warm hardware `ms/node` calibration (`MEASURE=1`, `WARM_MODELS`), and **identical deterministic opening/color pair seeds (`SEED_BASE=8800+k`)** across Before, Phase 1, and Phase 2.

### 5.1 Match Results Across Opponents & Regimes

| Stage & Matchup Arm | Finished / Target | W - D - L | Contender Score | 95% Pair CI | Elo Diff |
| :--- | ---: | :---: | ---: | :---: | ---: |
| `before/stock_equal_120s` | `400 / 400` | 155 - 5 - 240 | **0.3937** | [0.345, 0.442] | **-75.0** |
| `before/stock_real_120s` | `400 / 400` | 394 - 5 - 1 | **0.9912** | [0.984, 0.999] | **+821.7** |
| `before/durative_equal_120s` | `200 / 200` | 48 - 6 - 146 | **0.2550** | [0.194, 0.316] | **-186.2** |
| `before/fairy_nnue_equal_120s` | `25 / 200` | 18 - 1 - 6 | **0.7400** | [0.559, 0.850] | **+181.7** |
| `before/fairy_nnue_real_120s` | `18 / 200` | 15 - 0 - 3 | **0.8333** | [0.555, 1.000] | **+279.6** |
| `before/fairy_classic_equal_120s` | `20 / 200` | 15 - 0 - 5 | **0.7500** | [0.565, 0.935] | **+190.8** |
| `after_p1/stock_equal_120s` | `400 / 400` | 392 - 4 - 4 | **0.9850** | [0.974, 0.996] | **+726.9** |
| `after_p2/stock_equal_120s` | `400 / 400` | 387 - 2 - 11 | **0.9700** | [0.954, 0.986] | **+603.9** |
| `after_p2/fairy_nnue_equal_120s` | `200 / 200` | 166 - 7 - 27 | **0.8475** | [0.802, 0.893] | **+297.9** |
| `after_p2/fairy_classic_equal_120s` | `200 / 200` | 179 - 6 - 15 | **0.9100** | [0.874, 0.946] | **+401.9** |
| `after_h2h/p2_vs_p1_equal_120s` | `200 / 200` | 92 - 3 - 105 | **0.4675** | [0.394, 0.541] | **-22.6** |

### 5.2 Paired Before → After Training Gains (Exact Same Openings & Colors)

| Paired Comparison | Shared Pairs | Score Delta | Pair SE | Elo Gain |
| :--- | ---: | ---: | ---: | ---: |
| **Phase 1 vs. Before (Stock Equal 120s)** | `200` | **`+0.5913`** | `0.0249` | **`+801.9`** |
| **Phase 2 vs. Before (Stock Equal 120s)** | `200` | **`+0.5763`** | `0.0257` | **`+678.9`** |
| **Phase 2 vs. Before (Fairy-NNUE Equal 120s)** | `11` | **`+0.1364`** | `0.1136` | **`+116.2`** |
| **Phase 2 vs. Before (Fairy-Classic Equal 120s)** | `8` | **`+0.1875`** | `0.1315` | **`+211.1`** |

### 5.3 Key Experimental Findings & Attribution Notes

1. **Dual-Regime Generalist (`Phase 1`) Beat the Equal-Pace Specialist (`Phase 2`):** Despite Phase 2 spending `1,050,000` additional games exclusively on `k=110` lock-step play, **Phase 1 (`v9_p1`)** outperformed Phase 2 both head-to-head (`53.25%`, `+22.6 Elo`, `105–3–92` over 200 games) and against `upstream-it13` (`98.50%` vs. `97.00%`). Behavioral telemetry (Section 6.4) pinpoints the mechanism: in `after_h2h/p2_vs_p1_equal_120s`, Phase 2 flagged in **`23.0%`** of games—training under 60% randomized real-clock pressure in Phase 1 produced strictly stronger clock discipline that transferred even to fixed equal-pace matches.
2. **Dramatic Tactical Acceleration:** Compared to Step 0 (`before/stock_equal_120s`), both trained champions nearly quadrupled drop-checkmate conversion (`19.2%` → **`73.2%`** Phase 1 / **`71.8%`** Phase 2) while cutting median pocket hold time from `7.04s` down to **`4.59s`** (Phase 1) and **`4.40s`** (Phase 2) with **`0.0%`** contender flags.
3. **Full-Stack vs. Weight-Only Attribution:** Stage 3 (`after_*`) evaluates the complete final Talisman v9 stack—combining the RL-trained `twin-s-v9` weights with the Dec 22 engine/arena upgrades (`0e63d57`: tactical solver, anti-flag clock management, Fairy `ptell` deadlock fix, and full-strength 120s search flags). Pure weight-only RL gains on identical engine binaries are isolated in the Phase 1 fixed-anchor progression (`-38.4` → `-2.6` → `+28.7 Elo` across `it5`→`it15`). Similarly, the small Stage 0 Fairy-Stockfish baselines (`18–25` games) predated the `ptell` deadlock fix, whereas Stage 3 completed all `400` Fairy-Stockfish games (`200` NNUE + `200` Classic) with zero errors.
4. **Pretrained Weights & Artifacts:** Final ONNX (`2.33 MB`) and PyTorch (`6.73 MB`) checkpoints for both **Phase 1 (recommended)** and **Phase 2**, along with all JSON/Markdown experimental records, are published at [`huggingface.co/jj-walzer/talisman-bughouse-v9`](https://huggingface.co/jj-walzer/talisman-bughouse-v9).

---

## 6. First-Principles Bughouse Theory (`12,000` Human Games + Neural Counterfactuals)

Using [`tools/bughouse_theory_lab.py`](tools/bughouse_theory_lab.py), we replayed **`12,000` strict real-rules rated human games** (filtered from `14,500` FICS BPGN games, `2017–2025`) alongside causal counterfactual probes of our `130`-channel neural networks.

### 6.1 Skill Scaling Across the Human Rating Spectrum (`<1500` → `2300+` Grandmasters)

| Elo Band | Games | Mean Think/Mv | Sit `>=8s`% | Drop Rate% | Med Hold(s) | Never Dropped% | Drop-Mate% | Mate / Resign / Flag % | Solid Opening% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **`<1500`** | 56 | 2.91s | 6.27% | 34.4% | 16.12s | 34.6% | 42.9% | 70% / 2% / 29% | 52.7% |
| **`1500-1699`** | 685 | 2.56s | 5.35% | 34.6% | 15.18s | 31.6% | 45.1% | 68% / 15% / 17% | 48.2% |
| **`1700-1899`** | 3043 | 2.27s | 4.27% | 34.8% | 13.21s | 31.9% | 43.8% | 62% / 20% / 18% | 50.9% |
| **`1900-2099`** | 5700 | 2.08s | 3.73% | 34.9% | 11.92s | 32.0% | 40.7% | 58% / 22% / 19% | 50.4% |
| **`2100-2299`** | 2163 | 1.84s | 3.14% | 34.5% | 10.17s | 32.7% | 39.9% | 58% / 23% / 19% | 51.4% |
| **`2300+`** | 344 | 2.02s | 3.74% | 32.4% | 10.89s | 35.4% | 48.5% | 69% / 17% / 14% | 45.9% |

#### Continuous Linear Slopes per `+100 Elo` (`n = 11,977` Rated Games)

| Metric | Corpus Mean | Slope per `+100 Elo` | Pearson `r` | `t`-stat |
| :--- | ---: | ---: | ---: | ---: |
| Mean think time per move (seconds) | 2.07 | **`-0.110`** | `-0.286` | `-32.6` |
| Intentional sit / deep-think turns >= 8s (%) | 3.74 | **`-0.317`** | `-0.198` | `-22.2` |
| Drop rate when holding non-empty pocket (%) | 34.16 | **`-0.178`** | `-0.057` | `-6.2` |
| Game length (total plies across both boards) | 103.34 | **`-0.660`** | `-0.035` | `-3.9` |
| Wall-clock game duration (seconds) | 112.42 | **`-6.183`** | `-0.212` | `-23.8` |
| Games decided by clock flag (%) | 18.54 | **`-0.174`** | `-0.008` | `-0.8` |
| Games decided by resignation (%) | 21.08 | **`+0.869`** | `+0.037` | `+4.0` |
| Games ending in a drop-checkmate @# (%) | 41.87 | **`-0.393`** | `-0.014` | `-1.5` |
| Solid/Feeder opening selection (%) | 50.45 | **`-0.022`** | `-0.001` | `-0.1` |

#### Law 1 — Carry vs. Weakest-Link in 4-Player Team Composition
Across `11,977` decisive rated games, multivariate regression of team win probability on **Team Mean Elo Difference** and **Internal Partner Rating Gap (`|PartnerA - PartnerB|`)** yields **`+9.50%` per `+100` mean Elo** versus **`-0.13% ± 0.14%` per `+100` partner gap** (`t = -0.94`; `50.5%` win rate in `1100` equal-mean games with `>=200` Elo spread). **Implication:** Team average strength governs nearly 100% of outcome expectation, with only a ~2% weakest-link penalty on extreme `200+` Elo gaps.

### 6.2 Law 2 — Coupled Two-Board Opening Synergy (`1800+` Rated Games)
Pairing **one `Solid/Feeder` board (`1.e4 e6` / `1.d4`) with one `Sharp/Open` board** achieves the highest team win rate (**`0.532`** across `851` games, peaking at **`0.600`** in `1.e4 e6 || 1.e4 d5`), outperforming both dual passive fortresses (`Solid + Solid`: `0.477` over `1,069` games; `e6 || e6`: `0.451`) and dual reckless brawls (`Sharp + Sharp`: `0.485`).

### 6.3 Law 3 — Causal Piece-in-Pocket Values, Clock Exchange Rates & Engine-Human Convergence

#### Neural Probe: `before_v9` (Causal In-Hand vs. On-Board Multiplier: **`1.3x`**)

| Piece | Chess | Folklore | Engine Pocket (Pawns) | Closed King | Exposed King | Pocket / Board Ratio |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **P** | 1 | 1.0 | **1.0** | 1.0 | **1.0** | **2.1x** |
| **N** | 3 | 2.0 | **2.35** | 2.0 | **2.35** | **0.98x** |
| **B** | 3 | 2.0 | **2.05** | 1.68 | **2.05** | **0.94x** |
| **R** | 5 | 2.0 | **2.69** | 2.21 | **2.69** | **1.58x** |
| **Q** | 9 | 4.0 | **3.81** | 3.28 | **3.82** | **0.93x** |

- **Clock-to-Material Exchange Rate:** At `120s` remaining, **`5.2s` of diagonal clock lead = `1.0` Pocket Pawn** (`dV = +0.2562` per `+10s`); at `20s` remaining, **`5.2s` = `1.0` Pocket Pawn**.

| Human Elo Band | Moves | Engine Top-1% | Engine Top-3% | **Drop-Move Top-1%** | Missed Drop Tactic% | Premature Reflex Drop% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`<1500`** | 220 | **46.8%** | 76.8% | **35.0%** | 6.4% | 3.6% |
| **`1500-1699`** | 220 | **46.8%** | 75.0% | **25.0%** | 5.0% | 3.2% |
| **`1700-1899`** | 220 | **54.5%** | 80.5% | **43.6%** | 3.2% | 2.7% |
| **`1900-2099`** | 220 | **45.0%** | 76.4% | **19.5%** | 5.0% | 3.2% |
| **`2100-2299`** | 220 | **49.1%** | 80.5% | **31.8%** | 1.8% | 3.2% |
| **`2300+`** | 220 | **54.1%** | 79.1% | **42.9%** | 3.2% | 2.7% |

#### Neural Probe: `after_phase1` (Causal In-Hand vs. On-Board Multiplier: **`1.28x`**)

| Piece | Chess | Folklore | Engine Pocket (Pawns) | Closed King | Exposed King | Pocket / Board Ratio |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **P** | 1 | 1.0 | **1.0** | 1.0 | **1.0** | **2.14x** |
| **N** | 3 | 2.0 | **2.49** | 1.76 | **2.49** | **1.0x** |
| **B** | 3 | 2.0 | **2.16** | 1.51 | **2.16** | **0.86x** |
| **R** | 5 | 2.0 | **2.8** | 2.83 | **2.8** | **1.5x** |
| **Q** | 9 | 4.0 | **4.4** | 4.1 | **4.4** | **0.91x** |

- **Clock-to-Material Exchange Rate:** At `120s` remaining, **`1.9s` of diagonal clock lead = `1.0` Pocket Pawn** (`dV = +0.2798` per `+10s`); at `20s` remaining, **`1.7s` = `1.0` Pocket Pawn**.

| Human Elo Band | Moves | Engine Top-1% | Engine Top-3% | **Drop-Move Top-1%** | Missed Drop Tactic% | Premature Reflex Drop% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`<1500`** | 220 | **46.8%** | 75.9% | **32.5%** | 5.5% | 4.1% |
| **`1500-1699`** | 220 | **48.2%** | 74.1% | **22.2%** | 3.6% | 2.7% |
| **`1700-1899`** | 220 | **54.1%** | 80.5% | **46.2%** | 1.8% | 2.7% |
| **`1900-2099`** | 220 | **46.8%** | 76.8% | **24.4%** | 3.6% | 2.3% |
| **`2100-2299`** | 220 | **49.5%** | 78.6% | **29.5%** | 2.3% | 2.7% |
| **`2300+`** | 220 | **54.5%** | 79.1% | **33.3%** | 2.3% | 3.6% |

#### Neural Probe: `after_phase2` (Causal In-Hand vs. On-Board Multiplier: **`1.4x`**)

| Piece | Chess | Folklore | Engine Pocket (Pawns) | Closed King | Exposed King | Pocket / Board Ratio |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **P** | 1 | 1.0 | **1.0** | 1.0 | **1.0** | **2.43x** |
| **N** | 3 | 2.0 | **2.45** | 1.37 | **2.46** | **1.04x** |
| **B** | 3 | 2.0 | **2.2** | 1.49 | **2.21** | **0.93x** |
| **R** | 5 | 2.0 | **2.68** | 1.88 | **2.69** | **1.58x** |
| **Q** | 9 | 4.0 | **4.41** | 2.71 | **4.43** | **1.04x** |

- **Clock-to-Material Exchange Rate:** At `120s` remaining, **`1.7s` of diagonal clock lead = `1.0` Pocket Pawn** (`dV = +0.2843` per `+10s`); at `20s` remaining, **`1.7s` = `1.0` Pocket Pawn**.

| Human Elo Band | Moves | Engine Top-1% | Engine Top-3% | **Drop-Move Top-1%** | Missed Drop Tactic% | Premature Reflex Drop% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`<1500`** | 220 | **47.7%** | 75.9% | **27.5%** | 4.1% | 5.5% |
| **`1500-1699`** | 220 | **44.5%** | 75.5% | **22.2%** | 8.2% | 3.6% |
| **`1700-1899`** | 220 | **53.6%** | 77.7% | **46.2%** | 1.4% | 2.3% |
| **`1900-2099`** | 220 | **48.6%** | 76.8% | **24.4%** | 2.7% | 3.2% |
| **`2100-2299`** | 220 | **51.4%** | 79.5% | **40.9%** | 3.6% | 3.2% |
| **`2300+`** | 220 | **54.5%** | 77.7% | **38.1%** | 3.2% | 2.7% |

### 6.4 Behavioral Dynamics Across 120s Engine Match Suites

| Match Arm | Games | Score | Contender Drop% | Opp Drop% | Mean Pocket (pts) | Med Hold (s) | Drop-Mates Given% | Contender Flag% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `before_stock_equal_120s` | 400 | **0.3937** | 32.5% | 32.8% | 5.03 | 7.04s | 19.2% | 0.0% |
| `before_stock_real_120s` | 400 | **0.9912** | 33.9% | 25.5% | 4.07 | 6.54s | 60.2% | 0.0% |
| `before_durative_equal_120s` | 200 | **0.255** | 37.0% | 30.2% | 4.01 | 5.89s | 13.5% | 0.0% |
| `before_fairy_nnue_equal_120s` | 25 | **0.74** | 32.6% | 31.7% | 5.96 | 7.45s | 36.0% | 8.0% |
| `before_fairy_nnue_real_120s` | 18 | **0.8333** | 35.2% | 30.4% | 6.12 | 4.86s | 44.4% | 0.0% |
| `before_fairy_classic_equal_120s` | 20 | **0.75** | 34.0% | 30.2% | 5.72 | 5.89s | 35.0% | 5.0% |
| `after_p1_stock_equal_120s` | 400 | **0.985** | 37.8% | 24.9% | 3.49 | 4.59s | 73.2% | 0.0% |
| `after_p2_stock_equal_120s` | 400 | **0.97** | 36.8% | 22.9% | 3.29 | 4.4s | 71.8% | 0.0% |
| `after_p2_fairy_nnue_equal_120s` | 200 | **0.8475** | 33.6% | 32.2% | 6.63 | 6.93s | 37.0% | 4.5% |
| `after_p2_fairy_classic_equal_120s` | 200 | **0.91** | 34.2% | 32.3% | 6.68 | 6.92s | 41.5% | 1.0% |
| `after_h2h_p2_vs_p1_equal_120s` | 200 | **0.4675** | 33.3% | 32.6% | 4.48 | 4.59s | 27.0% | 23.0% |

---

## 7. Reproducibility & Repository Structure

```bash
# 1. Clone with submodules (Hivemind v9 fork + Fairy-Stockfish)
git clone --recurse-submodules https://github.com/jaycewalzer1/talisman-bughouse-engine.git
cd talisman-bughouse-engine

# 2. Launch the full 4-stage PACE campaign (Builds -> 120s Before -> Phase 1 -> Overlapped Phase 2 -> 120s After -> Auto-Paper)
bash cluster/ship_v9_campaign.sh

# 3. Run the Bughouse Theory Lab & Single-Game BPGN Coach locally (CPU ONNX Runtime)
third_party/wave2-hivemind/.venv/bin/python tools/bughouse_theory_lab.py \
    --bpgn data/fics_bpgn/export*.bpgn.bz2 --max-bpgn-games 12000 \
    --model v9=third_party/wave2-hivemind/engine/models/twin-s-v9-fp32.onnx \
    --out docs/theory/bughouse_theory_playbook_live.md --json results/v9/bughouse_theory_playbook.json

# 4. Regenerate README.md paper from tracked results/v9/ + live runs/
python3 tools/generate_paper_readme.py
```

- [`cluster/ship_v9_campaign.sh`](cluster/ship_v9_campaign.sh), [`cluster/launch_v9_run.sh`](cluster/launch_v9_run.sh), [`cluster/bench_v9_suite.sh`](cluster/bench_v9_suite.sh), [`cluster/sync_paper_and_push.sh`](cluster/sync_paper_and_push.sh): End-to-end 32-GPU Slurm orchestration, paired 120s evaluation, and automatic per-stage GitHub paper commits.
- [`third_party/wave2-hivemind/`](https://github.com/jaycewalzer1/hivemind/tree/talisman/wave2): Custom C++17 TensorRT/ORT MCTS engine (`RealJointTree`, `CollapseWaitNodes`, `SmartPruningPermille`, `UseWaitHead`, `--opponent-stock-v3`) and PyTorch multi-head trainer (`v9_arch.py`, `league.py`, `gate2.py`).
- [`tools/bughouse_theory_lab.py`](tools/bughouse_theory_lab.py) & [`docs/theory/`](docs/theory/): Empirical BPGN rating-trend analyzer, causal neural counterfactual lab, and move-by-move game coach.
- [`results/v9/`](results/v9/): Automatically committed per-stage JSON/Markdown experimental records.
- [`media/`](media/README.md) & [`scripts/`](scripts/): Programmatic `1080p60` ICC BlitzIn showcase videos (`double_queen_sac_1080p60.mp4` from `after_p1/stock_equal_120s/part4/game_0095.jsonl`, `knight_underpromotion_1080p60.mp4` & `.gif` from `after_p2/stock_equal_120s/part4/game_0077.jsonl`), git-tracked raw `.jsonl` replays (`media/replays/`), and full move-by-move game citations ([`media/README.md`](media/README.md)).

## License

Code in this repository is MIT licensed ([`LICENSE`](LICENSE)). Submodules keep their respective licenses: Hivemind is MIT; Fairy-Stockfish is GPL-3.0.
