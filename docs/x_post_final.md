# Final X Launch Post — Talisman v9 (`392 W · 4 D · 4 L`)

> **Status:** Final copy-paste-ready draft (`2027-01-01`)  
> **Primary Video (Attach to Post 1):** [`media/double_queen_sac_1080p60.mp4`](../media/double_queen_sac_1080p60.mp4) (`1080p60`, H.264 + AAC chess SFX)  
> **Secondary Clip (Attach to Reply 1 / Post 2):** [`media/knight_underpromotion_1080p60.mp4`](../media/knight_underpromotion_1080p60.mp4) or [`media/knight_underpromotion.gif`](../media/knight_underpromotion.gif)  
> **Full Game Citations & Raw Replays:** [`media/README.md`](../media/README.md) · [`media/replays/`](../media/replays/)

---

## Visual Preview

| Post 1 Hero Video — `double queen sac` ([MP4](../media/double_queen_sac_1080p60.mp4)) | Reply / Clip 2 — `knight under-promotion` ([MP4](../media/knight_underpromotion_1080p60.mp4) · [GIF](../media/knight_underpromotion.gif)) |
| :---: | :---: |
| [![double queen sac frame 0](../media/double_queen_sac_frame0.png)](../media/double_queen_sac_1080p60.mp4) | ![knight under-promotion gif](../media/knight_underpromotion.gif) |
| *Game `p00095` (`after_p1/stock_equal_120s/part4/game_0095.jsonl`, Plies 60–66): Board 1 sacrifices **both Queens** on `f2` amid 14 hanging pieces while Board 2 sits `1.25s` waiting to drop the captured Rook for `R@d8#`.* | *Game `p00077` (`after_p2/stock_equal_120s/part4/game_0077.jsonl`, Plies 95–104): Board 1 sacrifices its **only Queen for a Pawn** (`Qxg7+!!`) to feed 1 pawn to Board 2, which drops `P@f2+!`, **under-promotes `f1=N+!!`** while the opponent holds 2 Queens, and smothers `Ke1` with 3 Knights (`Ng2#`).* |

---

## Option A (Recommended): Single Long-Form X Post + Self-Reply With Links

> *Why this format performs best on X:* Native `1080p60` video + zero external URLs in Post 1 maximizes autoplay retention and feed distribution; Reply 1 carries the second clip (`knight under-promotion`) plus the GitHub & Hugging Face links.

### Post 1 — Attach [`media/double_queen_sac_1080p60.mp4`](../media/double_queen_sac_1080p60.mp4)

```text
Almost every AI benchmark lives in a turn-based illusion: the world freezes while the model thinks.

Bughouse chess breaks that completely.

4 players. 2 boards. Continuous clocks that burn while you compute. Pieces you capture teleport into your partner's hand — and deliberately sitting (burning your own clock to wait for a piece) is a first-class move.

Watch what our 2.3 MB neural engine (Talisman v9) just did in benchmark game p00095:
- Board 1 sacrifices BOTH of its Queens back-to-back on f2 (Qfxf2+!, Qxf2+!!) with 14 pieces hanging across the two boards
- Board 2 literally sits on its hands waiting for one specific piece: White's f2 Rook
- The millisecond that Rook transfers across boards, joint win probability snaps from 52.4% -> 99.9% and Board 2 drops R@d8#

Across 2.5M self-play games on 32 GPUs, Talisman v9 scored:
• 392 W · 4 D · 4 L (98.5%, +727 Elo) vs. prior neural SOTA (Hivemind v3) at locked equal pace
• 99.1% (+822 Elo) under real continuous-time 120s clocks
• 84.8% (+298 Elo) vs. Fairy-Stockfish Bughouse NNUE & 91.0% (+402 Elo) vs. Classic

5 counterintuitive things this run taught me about building real-time AI in 2027:

1. Making the neural net bigger immediately cost us -120 Elo.
Widening the residual trunk from 128 -> 192 channels spilled GPU TensorRT FP16 shared-memory tiles, slowing inference 1.76x (0.053ms -> 0.094ms/node) and cutting real-time MCTS visits by 43%. Keeping a 1.63M-param (2.33 MB) trunk locked inside the fast SM tile + surgical 64d cross-board attention crushed bigger networks. In live loops, latency IS intelligence.

2. Fine-tuning 100% on our exact eval distribution made the model WORSE on our eval distribution.
Phase 1 trained on a messy mix (40% locked equal-pace + 60% chaotic real-clock pressure). Phase 2 spent +1.05M extra RL games specializing 100% on the locked equal-pace eval. In a 200-game equal-pace head-to-head, the generalist beat the specialist (53.25%, +22.6 Elo) — because removing chaotic time pressure eroded budget discipline, causing Phase 2 to flag in 23% of games.

3. Harness & action-space semantics beat blind RL scaling 10:1.
Before a single gradient update (Step 0), fixing continuous-time joint search (RealJointTree), drop-blockable mate rules, and exact no-catch-up early stopping (SmartPruning, saving ~28% clock with zero move loss) jumped real-clock score to 99.1% (+822 Elo). RL then compounded drop-mate conversion from 19.2% -> 73.2%.

4. As intelligence rises, time gets 3x more expensive relative to material.
Probing our trained value head alongside 12,000 rated human games (<1500 to 2300+ Elo) revealed exact exchange rates: at Step 0, 5.2s of clock lead equaled 1 pocket pawn; after 2.5M RL games, 1.7s = 1 pocket pawn. And a pawn in hand is worth 2.43x a pawn on the board, while a Queen in hand is worth just 4.41 pawns.

5. Portfolio barbell beats symmetry.
Across 1800+ Elo matches, pairing one solid/feeder board with one sharp/open board wins 53.2% (peaking at 60.0%), outperforming both double-solid fortresses (47.7%) and double-sharp brawls (48.5%).

Open-sourced the full C++17/TensorRT engine, 2.33 MB ONNX weights, 12k-game theory lab, and cited benchmark replays below 👇
```

### Reply 1 (Immediate Self-Reply) — Attach [`media/knight_underpromotion_1080p60.mp4`](../media/knight_underpromotion_1080p60.mp4) *(or [`knight_underpromotion.gif`](../media/knight_underpromotion.gif))*

```text
One more favorite clip from the benchmark suite (p00077 — #1 out of 76 Knight under-promotions played by Talisman v9 across 1,400 Stage 3 games):

Opponent on Board 2 is holding TWO Queens + 7 minor pieces in hand — one non-check move away from instant counter-mate.

So Board 1 sacrifices its ONLY Queen for a pawn (Qxg7+!!) purely to feed 1 pawn across to Board 2, which drops P@f2+!, under-promotes to a KNIGHT with check (f1=N+!! — f1=Q isn't check and loses on the spot), and delivers a 3-Knight smothered mate (Ng2#).

Code, paper & cited game replays:
https://github.com/jaycewalzer1/talisman-bughouse-engine/tree/custom-engine

2.33 MB ONNX + PyTorch weights:
https://huggingface.co/jj-walzer/talisman-bughouse-v9
```

---

## Option B: Classic 7-Post X Thread

1. **Tweet `1/7` (Attach [`double_queen_sac_1080p60.mp4`](../media/double_queen_sac_1080p60.mp4)):**
   > Almost every AI benchmark lives in a turn-based illusion where the world freezes while the model thinks.
   >
   > Real life doesn't. Neither does bughouse chess (4 players, 2 boards, continuous clocks — where *doing nothing* is a move).
   >
   > We trained a **2.33 MB** neural engine (**Talisman v9**) across **2.5M games** on 32 GPUs — going **392 W · 4 D · 4 L (`+727 Elo`)** vs. prior neural SOTA and **84.8% (`+298 Elo`)** vs. Fairy-Stockfish NNUE.
   >
   > Watch Board 1 sac **both Queens** on `f2` just to feed Board 2 a Rook for `R@d8#` — and 5 lessons for real-time AI in 2027: 🧵

2. **Tweet `2/7` (Attach [`knight_underpromotion_1080p60.mp4`](../media/knight_underpromotion_1080p60.mp4) or [`knight_underpromotion.gif`](../media/knight_underpromotion.gif)):**
   > First, my other favorite combination from the 1,400-game Stage 3 suite (`p00077`):
   >
   > Opponent on Board 2 holds **2 Queens + 7 minors** in hand (1 non-check move = instant death).
   >
   > Board 1 sacs its **only Queen for a pawn (`Qxg7+!!`)** purely to pass 1 pawn to Board 2 $\rightarrow$ `P@f2+!` $\rightarrow$ **forced Knight under-promotion `f1=N+!!`** (`f1=Q` isn't check and loses!) $\rightarrow$ 3-Knight smothered mate `Ng2#`.

3. **Tweet `3/7` (The 1.76× Silicon Tile Cliff):**
   > **1/ Making our neural net bigger immediately lost `-120 Elo`.**
   >
   > Widening `128 -> 192` channels spilled Quadro RTX 6000 TensorRT FP16 shared-memory tiles: latency jumped **`1.76x`** (`0.053 -> 0.094 ms/node`), cutting MCTS visits by `43%`.
   >
   > Keeping a `1.63M`-param (`2.33 MB`) trunk inside the fast SM tile + fused `64d` cross-board attention crushed bigger models. In real-time loops, latency *is* intelligence.

4. **Tweet `4/7` (The Specialization Paradox):**
   > **2/ Fine-tuning 100% on our eval distribution made the model WORSE on our eval distribution.**
   >
   > Phase 1 trained on 40% equal-pace + 60% chaotic real-clock pressure. Phase 2 trained +1.05M extra games 100% on equal-pace (`k=110`).
   >
   > In a 200-game equal-pace H2H, **Phase 1 beat Phase 2 (`53.25%`)** — because removing chaotic budget pressure eroded clock discipline (`23%` flag rate). Adversarial budget pressure is a regularizer.

5. **Tweet `5/7` (Harness > Blind RL):**
   > **3/ Action-space & stopping-rule engineering beat blind RL scaling 10:1.**
   >
   > At Step 0 (zero RL updates), replacing heuristic waiting (`can_sit = lead > 0`) with an exact joint tree (`RealJointTree`), drop-blockable mate semantics, and mathematical no-catch-up early stopping (`SmartPruning`, `~28%` clock saved) scored **`99.1%` (`+822 Elo`)** on real clocks.
   >
   > Fix the harness first; let RL compound on a higher floor (`19.2% -> 73.2%` drop-mates).

6. **Tweet `6/7` (Micro-Models as Causal Microscopes):**
   > **4/ Superhuman micro-models let you price hidden laws of multi-agent systems.**
   >
   > Probing our value head + `12,000` human games (`<1500` to `2300+` Elo):
   > • Time got **3× pricier** with RL (`5.2s -> 1.7s` clock lead = `1` pocket pawn)
   > • A pawn in hand = **`2.43×`** a board pawn; a Queen in hand = only **`4.41`** pawns
   > • `1` solid feeder board + `1` sharp open board (`53.2%`, peak `60.0%`) beats symmetric pairings (`47.7%`).

7. **Tweet `7/7` (Open-Source Release & Citations):**
   > Everything is MIT open-source — C++17 TensorRT/ONNX engine, 32-GPU league RL scripts, 12k-game theory lab, `2.33 MB` weights, and the raw `.jsonl` replays for both clips above:
   >
   > • GitHub + Paper + Cited Replays: https://github.com/jaycewalzer1/talisman-bughouse-engine/tree/custom-engine
   > • Pretrained Weights (`v9_p1` & `v9_p2`): https://huggingface.co/jj-walzer/talisman-bughouse-v9

---

## Cited Benchmark Games & Verification

- **Clip 1 (`double queen sac`):** `runs/bench_v9/after_p1/stock_equal_120s/part4/game_0095.jsonl` (`game_id: p00095`, Plies `60–66`) — tracked at [`media/replays/after_p1_stock_equal_120s_part4_game_0095.jsonl`](../media/replays/after_p1_stock_equal_120s_part4_game_0095.jsonl) (`SHA-256: f4a299e0e4af74cc…`).
- **Clip 2 (`knight under-promotion`):** `runs/bench_v9/after_p2/stock_equal_120s/part4/game_0077.jsonl` (`game_id: p00077`, Plies `95–104`) — tracked at [`media/replays/after_p2_stock_equal_120s_part4_game_0077.jsonl`](../media/replays/after_p2_stock_equal_120s_part4_game_0077.jsonl) (`SHA-256: 3ff2545073aa025a…`).
- Full millisecond-timestamped ply breakdowns and reproduction commands: [`media/README.md`](../media/README.md).
