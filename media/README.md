# Talisman v9 Showcase Videos & Verifiable Game Citations

This directory contains programmatic `1080p60` MP4 (with frame-accurate stereo AAC chess sound effects) and looping GIF renders of two cross-board combinations played by **Talisman v9** during its final 120-second Stage 3 benchmark evaluation against **Hivemind v3 (`upstream-it13`)** on Georgia Tech's PACE Phoenix cluster, along with git-tracked copies of the unmodified raw arena `.jsonl` game logs.

---

## Summary Index

| Clip | Media Assets | Cited Benchmark Arm & Match Score | Game ID & Tracked Replay Log | Combination Summary |
| :--- | :--- | :--- | :--- | :--- |
| **1. `double queen sac`** | [`double_queen_sac_1080p60.mp4`](double_queen_sac_1080p60.mp4)<br>[`double_queen_sac_frame0.png`](double_queen_sac_frame0.png) | `after_p1/stock_equal_120s`<br>**`392 W – 4 D – 4 L`** (`98.5%`, `+726.9 Elo`) | `part4/game_0095.jsonl` (`p00095`)<br>[`replays/after_p1_stock_equal_120s_part4_game_0095.jsonl`](replays/after_p1_stock_equal_120s_part4_game_0095.jsonl) | Board B (`B_black`) sacrifices **both Queens** on `f2` (`Qfxf2+!`, `Qxf2+!!`) amid 14 hanging pieces while Board A (`A_white`) sits `1.25s` waiting to drop the captured Rook for `R@d8#`. |
| **2. `knight under-promotion`** | [`knight_underpromotion_1080p60.mp4`](knight_underpromotion_1080p60.mp4)<br>[`knight_underpromotion.gif`](knight_underpromotion.gif)<br>[`knight_underpromotion_frame0.png`](knight_underpromotion_frame0.png) | `after_p2/stock_equal_120s`<br>**`387 W – 2 D – 11 L`** (`97.0%`, `+603.9 Elo`) | `part4/game_0077.jsonl` (`p00077`)<br>[`replays/after_p2_stock_equal_120s_part4_game_0077.jsonl`](replays/after_p2_stock_equal_120s_part4_game_0077.jsonl) | Board A (`A_white`) sacrifices its only Queen for a pawn (`Qxg7+!!`) to feed 1 Black pawn to Board B (`B_black`), which drops `P@f2+!`, **under-promotes `f1=N+!!`** (while opponent holds 2 Queens in hand), and delivers 3-Knight smothered mate `Ng2#!!`. |

---

## Clip 1 Citation — `double queen sac` (`p00095`)

- **Video:** [`media/double_queen_sac_1080p60.mp4`](double_queen_sac_1080p60.mp4) (`1920×1080`, `60 fps`, H.264 `yuv420p` + `192 kbps` 44.1 kHz stereo AAC)
- **Benchmark Suite:** Stage 3 Paired 120s After Evaluation — `runs/bench_v9/after_p1/stock_equal_120s/part4/game_0095.jsonl`
- **Tracked Raw Replay:** [`media/replays/after_p1_stock_equal_120s_part4_game_0095.jsonl`](replays/after_p1_stock_equal_120s_part4_game_0095.jsonl)
  - **Replay SHA-256:** `f4a299e0e4af74ccbcb3b94e9b9365ba2cc0b17a445c692cd20ef318e89391b9`
- **Time Control & Rules:** `120s + 0s` (`base_ms = 120000`, `channel_delay_ms = 0`), strict real bughouse rules (`RULES=real`, `BlockableCheckNotMate=true`, `FlagLoss=true`), lock-step equal pace (`clock_k = 110`).
- **Engines & Seat Assignment:**
  - **Team 1 (`OUR TEAM` — Talisman v9 Phase 1):** Controls `A_white` (rendered on **Right / Board 2**) and `B_black` (rendered on **Left / Board 1**).
    - Checkpoint: `talisman-v9-phase1.onnx` ([`jj-walzer/talisman-bughouse-v9`](https://huggingface.co/jj-walzer/talisman-bughouse-v9)), SHA-256 `d798f727c17c2c8a964190866d8f866cdfabd7544ffb16c115e8a8333b2d62dc`
  - **Team 2 (`OPPONENT` — Hivemind v3):** Controls `A_black` (**Right / Board 2**) and `B_white` (**Left / Board 1**).
    - Checkpoint: `upstream-it13` (`twin-s-clock-it13`, `k=110`)
- **Opening Seed FENs (`seq = 0`):**
  - `Arena A`: `r1bqkbnr/ppp2ppp/2n1p3/3pP3/3P4/8/PPP2PPP/RNBQKBNR[] w KQkq - 1 4`
  - `Arena B`: `rnbqkbnr/p1pp1ppp/1p2p3/8/3PP3/8/PPP2PPP/RNBQKBNR[] w KQkq - 0 3`
- **Outcome:** `T1` (`Talisman v9`) wins by checkmate on `Arena A` (`loserSeat: A_black`) at `ts = 43,031 ms` (total length: `66` plies / `246` arena events).

### Timestamped Move-by-Move Breakdown (Global Plies 60–66)

| Global Ply | Arena `ts` | Arena Seat (`Video Board`) | Team | SAN (`UCI`) | Tactical Role & Cross-Board Causal Link |
| ---: | ---: | :--- | :--- | :--- | :--- |
| **60** | `40,757 ms` | `A_white` (`Board 2 White`) | **Talisman (`T1`)** | `P@b7!` (`P@b7`) | Drops pawn on `b7`, pinning/deflecting queenside defenders and preparing the `d8` mating net. |
| **61** | `40,878 ms` | `B_black` (`Board 1 Black`) | **Talisman (`T1`)** | **`Qfxf2+!`** (`f4f2`) | **Queen Sacrifice #1:** Sacrifices the `f4` Queen on `f2` (`121 ms` after `P@b7`) to drag White's `f1` Rook onto `f2`. |
| **62** | `41,780 ms` | `A_black` (`Board 2 Black`) | Hivemind (`T2`) | `Bxc5` (`f8c5`) | Vacates `f8`, leaving `e8` boxed in (`14` total hanging pieces across both boards). `A_white` now **sits for `1,251 ms`** awaiting a Rook. |
| **63** | `42,650 ms` | `B_white` (`Board 1 White`) | Hivemind (`T2`) | `Rxf2` (`f1f2`) | Forced to capture Talisman's first sacrificed Queen with the Rook. |
| **64** | `42,815 ms` | `B_black` (`Board 1 Black`) | **Talisman (`T1`)** | **`Qxf2+!!`** (`d4f2`) | **Queen Sacrifice #2:** Sacrifices its **second Queen** on `f2` to capture White's `f2` Rook, immediately transferring **`R` → `A_white`'s pocket** (`99.9%` joint win-prob cliff). |
| **65** | `43,001 ms` | `B_white` (`Board 1 White`) | Hivemind (`T2`) | `Kxf2` (`g1f2`) | Captures Talisman's second Queen (Hivemind on `A_black` now holds `3` Queens in pocket, one move too late). |
| **66** | `43,031 ms` | `A_white` (`Board 2 White`) | **Talisman (`T1`)** | **`R@d8#`** (`R@d8`) | **`30 ms` after `Kxf2`:** Drops the transferred Rook on `d8` for instant checkmate (`1–0`). |

---

## Clip 2 Citation — `knight under-promotion` (`p00077`)

- **Video & GIF:** [`media/knight_underpromotion_1080p60.mp4`](knight_underpromotion_1080p60.mp4) (`1920×1080`, `60 fps`, H.264 + `192 kbps` AAC SFX) · [`media/knight_underpromotion.gif`](knight_underpromotion.gif) (`1280×720`, `25 fps`, 2-pass palette loop)
- **Benchmark Suite:** Stage 3 Paired 120s After Evaluation — `runs/bench_v9/after_p2/stock_equal_120s/part4/game_0077.jsonl`
- **Tracked Raw Replay:** [`media/replays/after_p2_stock_equal_120s_part4_game_0077.jsonl`](replays/after_p2_stock_equal_120s_part4_game_0077.jsonl)
  - **Replay SHA-256:** `3ff2545073aa025a3308d7e42e8eb5a8e27cfe704500e904fb2302d534ed1a94`
- **Time Control & Rules:** `120s + 0s` (`base_ms = 120000`, `channel_delay_ms = 0`), strict real bughouse rules (`RULES=real`), lock-step equal pace (`clock_k = 110`).
- **Engines & Seat Assignment:**
  - **Team 1 (`OUR TEAM` — Talisman v9 Phase 2):** Controls `A_white` (rendered on **Left / Board 1**) and `B_black` (rendered on **Right / Board 2**).
    - Checkpoint: `talisman-v9-phase2.onnx` ([`jj-walzer/talisman-bughouse-v9`](https://huggingface.co/jj-walzer/talisman-bughouse-v9)), SHA-256 `33199102a7d887d91d5ed47e6e6d83a2762bb5b8069615cfe26999951c579b24`
  - **Team 2 (`OPPONENT` — Hivemind v3):** Controls `A_black` (**Left / Board 1**) and `B_white` (**Right / Board 2**).
    - Checkpoint: `upstream-it13` (`twin-s-clock-it13`, `k=110`)
- **Opening Seed FENs (`seq = 0`):**
  - `Arena A`: `r1bqk1nr/ppppbppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R[] w KQkq - 4 4`
  - `Arena B`: `rnbqkb1r/ppp1pppp/5n2/3pP3/8/8/PPPP1PPP/RNBQKBNR[] w KQkq d6 0 3`
- **Outcome:** `T1` (`Talisman v9`) wins by checkmate on `Arena B` (`loserSeat: B_white`) at `ts = 63,125 ms` (total length: `104` plies / `384` arena events).

### Timestamped Move-by-Move Breakdown (Global Plies 95–104)

| Global Ply | Arena `ts` | Arena Seat (`Video Board`) | Team | SAN (`UCI`) | Tactical Role & Cross-Board Causal Link |
| ---: | ---: | :--- | :--- | :--- | :--- |
| **95** | `60,902 ms` | `B_white` (`Board 2 White`) | Hivemind (`T2`) | `Kf1` (`g2f1`) | Steps to `f1` holding `[Q, B, B, B, N, N, N, N, P, P]` in pocket — one non-check turn away from overwhelming counter-attack. |
| **96** | `61,378 ms` | `B_black` (`Board 2 Black`) | **Talisman (`T1`)** | `P@e2+!` (`P@e2`) | Drops its **last reserve pawn** with check on `e2`, emptying `B_black`'s pocket. |
| **97** | `61,404 ms` | `A_white` (`Board 1 White`) | **Talisman (`T1`)** | **`Qxg7+!!`** (`g3g7`) | **`26 ms` later:** Sacrifices its **only Queen for a Pawn** on `g7` purely to transfer **`p` → `B_black`'s empty pocket** (`+M3`). |
| **98** | `62,282 ms` | `B_white` (`Board 2 White`) | Hivemind (`T2`) | `Ke1` (`f1e1`) | Forced to `e1`; `B_black` waits briefly until the `g7` capture completes / pawn settles. |
| **99** | `62,459 ms` | `A_black` (`Board 1 Black`) | Hivemind (`T2`) | `Kxg7` (`h8g7`) | Captures Talisman's Queen (`B_white` now holds **2 Queens + 7 minor pieces** `[Q, Q, B×3, N×4, P×2]` in pocket!). |
| **100** | `62,560 ms` | `B_black` (`Board 2 Black`) | **Talisman (`T1`)** | **`P@f2+!`** (`P@f2`) | Drops the exact transferred pawn on `f2` with check, forcing the White King forward. |
| **101** | `62,694 ms` | `B_white` (`Board 2 White`) | Hivemind (`T2`) | `Kd2` (`e1d2`) | Only legal move (`e1` is attacked, `d1` is occupied by Black's Bishop `Bd1`). |
| **102** | `62,892 ms` | `B_black` (`Board 2 Black`) | **Talisman (`T1`)** | **`f1=N+!!`** (`f2f1n`) | **Forced Knight Under-Promotion with Check:** `f1=Q??` is *not* check on `Kd2` and loses on the spot to White's 2 pocket Queens; `f1=N+!!` checks `Kd2` and seals `d2`/`g3`. |
| **103** | `63,006 ms` | `B_white` (`Board 2 White`) | Hivemind (`T2`) | `Ke1` (`d2e1`) | Forced back into the `e1` pocket cage. |
| **104** | `63,125 ms` | `B_black` (`Board 2 Black`) | **Talisman (`T1`)** | **`Ng2#!!`** (`f4g2`) | **3-Knight Smothered Checkmate:** `Nf1~`, `Ng2`, `Nh3`, `Bd1`, and `pe2` smother `Ke1` while White dies holding 2 Queens in hand (`0–1`). |

---

## Reproducing Both Videos & Scanning All 392 Wins

```bash
# Re-scan all 392 Phase-1 equal-pace wins & rank top cross-board sacrifices
third_party/wave2-hivemind/.venv/bin/python scripts/find_insane_sac.py \
    --games-dir runs/bench_v9/after_p1/stock_equal_120s \
    --onnx runs/release_v9/talisman-v9-phase1.onnx

# Re-render Clip 1 (`double queen sac` — 1080p60 MP4 w/ ICC BlitzIn theme + stereo AAC SFX)
.venv/bin/python scripts/render_viral_clip.py

# Re-render Clip 2 (`knight under-promotion` — 1080p60 MP4 w/ SFX + 1280x720 looping GIF)
.venv/bin/python scripts/render_knight_underpromo_gif.py
```
