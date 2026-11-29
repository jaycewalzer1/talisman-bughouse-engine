# Real rules: audit of every rule the arena, self-play and the engine apply (2026-11-28)

Goal (the user, 2026-11-28): every result comes from the rules of real bughouse, nothing an engine or the
harness invented. "We can wait regardless of whether or not we are ahead on the clock."

## Sources

| Short | Source | Read |
|---|---|---|
| FICS | `help bughouse`, https://www.freechess.org/Help/HelpFiles/bughouse.html | 2026-11-28 |
| chess.com | "What is Bughouse?", https://support.chess.com/en/articles/8615092-what-is-bughouse (2024-11-06) | 2026-11-28 |
| OTB | "Laws of BUGHOUSE chess (OTB)", WCCC 2007, https://www.chessfed.gr/old_site/wccc2007/files/bughouse_chess_complete_rules.pdf | 2026-11-28 |

ICC's page (chessclub.com/help/bughouse) now redirects to a help-centre home page and was not read.

## Verdicts

Status: **real** = matches the sources; **fixed** = was not real, now a switch (on in the `real` profile /
`--real-rules`); **model** = not a game rule (a search or simulation choice), kept and named; **open** = the
sources do not settle it.

### The referee (arena: `arena/state.py`, `arena/sim.py`)

| # | Rule | Sources | Status |
|---|---|---|---|
| A1 | Captured piece goes to the partner at once, keeps its colour; a promoted piece goes as a pawn | FICS, chess.com, OTB 1.6 | real |
| A2 | Drops on empty squares only; no pawn drops on rank 1 or 8; a pawn dropped on its 2nd rank may double-step | FICS, chess.com | real |
| A3 | Check that a drop could block (one slider, an empty square between) is never mate, even with an empty pocket; mate needs contact, knight, pawn or double check | FICS, chess.com, OTB 1.5 | real |
| A4 | A side with no legal move that is not mated waits until a piece arrives or it flags; no stalemate draw | none says; follows from A3 | real (unsourced) |
| A5 | Mate or flag on one board ends the whole game | FICS, chess.com | real |
| A6 | A clock at 0 loses at once; both out in the same millisecond = draw | chess.com (timeout), OTB 7.10 | real |
| A7 | **Any seat may sit (wait) at any time** | no source restricts waiting | real (the arena never had a sit gate) |
| A8 | Sit-off adjudication: both on-turn seats sitting 5 s at once -> the lower clock **loses** | none; in a real game the lower clock must move, it does not lose | **fixed**: `RULES_REAL` has none (`--rules real`, `GATE2_RULES=real`, `FAIRY_RULES=real`) |
| A9 | Ply cap, scored on the clocks: 400 plies at 60 s, 1200 at 180 s | none | **fixed** in `real`: the cap is 4 x base / min move time + 4 (`real_max_plies`), so every clock is out before it can bind |
| A10 | Threefold repetition of one board's position = draw; the arena resets the count on any drop | OTB 2.2b has threefold (on claim) and no reset; FICS, chess.com say nothing | **open**: the drop reset is not in any source we have; the engine does not reset (see S4) |
| A11 | No fifty-move rule, insufficient material or draw by agreement | none of the three has a fifty-move rule for bughouse | real |
| A12 | Minimum 100 ms per move plus 0-150 ms random lag, charged to the mover | none (online play has latency) | model: symmetric, kept; say if you want it 0 |
| A13 | OTB-only: a player mated just after capturing may have the partner drop that piece as a last move; simultaneous results counted per board (OTB 1.9, 1.10, 2.2c) | OTB only | not applied: the arena follows the online sites, first decisive event ends the game |

### The self-play game (training data: `engine/src/tools/seat_clock_game.h`, `selfplay.cc`)

Every game the network trains on is ended by these, not by the arena.

| # | Rule | Status before | Now |
|---|---|---|---|
| S1 | Sit-off adjudication after 5 s (lower clock loses) | not real | **fixed**: `--sitoff-ms 0` (needs `--flag-loss true`) |
| S2 | Mate rule: a drop-blockable check **is mate** unless the partner has a capture of a blocking piece right now (stock hivemind, `Board::can_partner_provide_blocking_piece`) | **not real**, and it differs from the arena (A3): hybrid1 and league1 self-play ran this way | **fixed**: `--blockable-check-not-mate true` (D5) in `--real-rules` |
| S3 | Fifty-move draw (`rule50_count >= 100`) | not real, not in the arena | **fixed**: `--fifty-move-draw false` |
| S4 | Threefold repetition per board, board only (no pockets), no reset on drops | matches OTB's text; differs from the arena's drop reset (A10) | open with A10 |
| S5 | Resignation at a low root value (training only) | not a rule; data choice | model, kept |
| S6 | Macro-ply limit | safety | model, kept |
| S7 | Min move time / lag / pace jitter as the arena | same as A12 | model |

### Our engine's tree (what it assumes while searching)

| # | Assumption | Status before | Now |
|---|---|---|---|
| T1 | **SitGate**: a team may sit only when ahead on the clock (upstream's `can_sit = lead > 0`) | **not real**; it was on in every hybrid run (`--sit-gate true`), and it is what decided the timed matches (docs/fairness_audit_2026-11-25.md row 1) | **fixed**: `--real-rules` turns it off; it needs the durative tree (the v3 tree hangs without the gate) |
| T2 | **Sit plane**: the network is told "may sit" only when ahead on the clock, also with the gate off | not real | **fixed**: `SitPlane always` (1 for every team); the lead and speed planes still carry the clocks |
| T3 | Mate rule in the tree (S2's stock rule) | not real | fixed with S2 (`BlockableCheckNotMate`) |
| T4 | Fifty-move draw in the tree | not real | fixed with S3 (`FiftyMoveDraw false`) |
| T5 | Durative sit-off: when the other team's seat sits and ours has the lower clock, ours may not sit too | model: a mutual sit changes nothing but the clocks, so the lower clock gains nothing by waiting and must move before it flags | kept; it is the real consequence of A8's removal, not a loss |
| T6 | Pass cap (a pass lasts at most k x the root move time before the seat re-decides) | model: when the engine looks again | kept |
| T7 | Delayed transfer in the tree (a piece that arrives mid-think is used from the next decision) | model of thinking | kept |

### The opponents

| # | Opponent | What it assumes | Note |
|---|---|---|---|
| O1 | upstream it13 (stock hivemind v3.0.3) | its own SitGate (sits only when ahead), its own stock mate rule (S2) | the arena referees real rules, so these are its own beliefs, not rules. A win that comes from them is a win against its weaknesses; every report names it (see "What changes for results") |
| O2 | Fairy-Stockfish | its own bughouse variant rules | as O1 |

## What changes for results

* Every score before 2026-11-28 was played with T1 on for our engine and, in the arena, A8 and A9 as above.
  The 0.97-0.99 free-pace scores come from T1 + A8 against an opponent that also gates itself (O1).
* Under `real` rules a game between two engines that both sit forever ends on the flag (A8 gone). Stock it13
  still never sits when behind, by its own choice.
* Training data from hybrid1 and league1 used S1, S2 and S3. A real-rules run must not mix with it.

## Switches

* Arena / matches: `--rules real` (`arena.pool`), `GATE2_RULES=real` (`cluster/gate2_match.sh`), `FAIRY_RULES=real`
  (`cluster/fairy_segment.sh`), `arena.fairy_selfplay --rules real`.
* Engine and rl-loop: `--real-rules` (fork `hivemind.wave2`): `--durative-tree true --sit-gate false
  --sit-plane always --sitoff-ms 0 --flag-loss true --blockable-check-not-mate true --fifty-move-draw false`.
  UCI: `SitGate false`, `SitPlane always`, `BlockableCheckNotMate true`, `FiftyMoveDraw false`, `DurativeTree true`.

## Open decisions

1. A10 / S4, repetition: keep threefold on one board (OTB) and drop the arena's drop reset so the referee and the
   engine agree, or keep the reset. No online source we read states either.
2. A12, latency: keep the 100 ms minimum and 0-150 ms lag (symmetric) or set both to 0.
