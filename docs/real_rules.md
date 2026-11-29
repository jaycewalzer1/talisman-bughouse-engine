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
| A10 | Threefold repetition of one board's position = draw; the arena resets the count on any drop | OTB 2.2b has threefold (on claim) and no reset; FICS, chess.com say nothing | **fixed** (the user, 2026-11-29: no reset): `real` counts every occurrence since the start (`repetition_drop_reset=False`), as OTB and the engine (S4) do; v3 keeps the reset |
| A11 | No fifty-move rule, insufficient material or draw by agreement | none of the three has a fifty-move rule for bughouse | real |
| A12 | Minimum 100 ms per move plus 0-150 ms random lag, charged to the mover | none (online play has latency) | model: symmetric, kept (the user, 2026-11-29: keep) |
| A13 | OTB-only: a player mated just after capturing may have the partner drop that piece as a last move; simultaneous results counted per board (OTB 1.9, 1.10, 2.2c) | OTB only | not applied: the arena follows the online sites, first decisive event ends the game |

### The self-play game (training data: `engine/src/tools/seat_clock_game.h`, `selfplay.cc`)

Every game the network trains on is ended by these, not by the arena.

| # | Rule | Status before | Now |
|---|---|---|---|
| S1 | Sit-off adjudication after 5 s (lower clock loses) | not real | **fixed**: `--sitoff-ms 0` (needs `--flag-loss true`) |
| S2 | Mate rule: a drop-blockable check **is mate** unless the partner has a capture of a blocking piece right now (stock hivemind, `Board::can_partner_provide_blocking_piece`) | **not real**, and it differs from the arena (A3): hybrid1 and league1 self-play ran this way | **fixed**: `--blockable-check-not-mate true` (D5) in `--real-rules` |
| S3 | Fifty-move draw (`rule50_count >= 100`) | not real, not in the arena | **fixed**: `--fifty-move-draw false` |
| S4 | Threefold repetition per board, board only (no pockets), no reset on drops | matches OTB's text | real; the `real` arena now counts the same way (A10) |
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

## Decisions (the user, 2026-11-29)

1. A10 / S4, repetition: **no reset on drops.** Threefold on one board counts every occurrence since the start, in
   the `real` arena as in the engine and the OTB laws.
2. A12, latency: **kept**: the 100 ms minimum and 0-150 ms lag, the same for both sides.

### Open (review, 2026-11-28)

3. A10 / S4, what "the same position" is: the arena (`repetition_key`) and the engine compare one board's placement,
   side to move, castling and en passant and ignore the pockets, so with no drop reset a position whose possible
   drops differ (a piece passed to or from the partner meanwhile) counts as a repeat. OTB 2.2b reads "any identical
   position ... on the chessboard at least three times" (it does not mention the pockets); FIDE 9.2, written for
   chess, calls positions the same only when the same moves are possible, which in bughouse would include the
   pockets. Nothing was changed: board only, or board and pockets, is the user's call. Under v3 the drop reset
   hides most of the difference. Every arm under `real` uses the board-only key (`REAL_RULES_REV` 2).

## Promotion gate

Not a game rule, but it decides what "better" means, so it is recorded here. Fork `hivemind.gate2.decide`, chosen
with rl-loop `--gate2-rule` (and `python -m hivemind.gate2 decide --rule`); the default is unchanged.

| Rule | Promotes when | Note |
|---|---|---|
| `sum` (default, spec v7 3.2) | both arms complete, neither drops, `d_equal + d_free >= 0` | the free arm (time management) can carry a fall at equal pace: league1 it2 promoted on equal d -0.015 (SE 0.031), free d +0.019 (SE 0.009), sum +0.004 |
| `equal_first` | equal arm complete, no drop (d < -0.02 and d + 1.645 SE < 0), and a gain `d - z SE >= --gate2-min-gain` (z `--gate2-promote-z`; defaults 0, 0: d >= 0) | the free arm only blocks: a drop, not merged, the candidate's own free arm under `--gate2-min-pairs` pairs (0 included), or under that many shared with an incumbent arm that has them. It never adds to d. league1 it2 is refused |
| `sprt` | Wald's SPRT on the equal arm's paired results accepts H1 | fishtest's GSPRT, exact constrained-MLE LLR. One observation per pair both networks finished: z = (1 + x - y) / 2 (nine outcomes on 1/8 steps; fishtest's pentanomial is the same over one engine's pairs), every outcome regularized to at least 1e-3 as fishtest does. H0 E z = L(`--gate2-sprt-elo0`, 0), H1 L(`--gate2-sprt-elo1`, 10: d +0.029), bounds from `--gate2-sprt-alpha`/`-beta` (0.05, 0.05: +-2.944). Reject, and continue at the gate's fixed game count, do not promote. `--gate2-min-pairs` does not apply to the equal arm. A pair difference off the 1/4 grid (not two finished games) makes the test "invalid", never a promotion. The free arm blocks as in `equal_first`. With `--exploit` it replaces the target arm's significance test (`equal_first` is refused there) |
| `time_first` | the free arm gains, `d - z SE >= --gate2-min-gain` (z `--gate2-promote-z`; defaults 0, 0: d >= 0), with both arms merged on both sides and complete (`--gate2-min-pairs` shared) and the equal arm not dropping (the v7 test) | the time-only run (docs/time_strength_runs.md): trunk, policy and value frozen, so equal pace may only block, never carry. Either arm with no pairs on either side is named and cannot promote. Refused with `--exploit`. Marker `rule`: `free_d_low`, `free_gain`, `equal_d`, `equal_se`, `equal_drop`, `equal` ("no drop" or why it blocks) |

Arms with no pairs (audit NEW-2): `gate2_match.sh` merges an arm in which every game errored, or every part gave
up, as 0 pairs. That is final, and the incumbent's net dir is cached while it stays the incumbent. Under `sum` this
makes every later candidate "incomplete: free 0 of 150 pairs", and this rule keeps that behaviour. Under
`equal_first` and `sprt` each arm reports `candidate_pairs`, `incumbent_pairs`, `missing` (merged with 0 pairs) and
`unmerged`:

* a missing equal arm is named and cannot promote (to replay it, move `<net>/equal` aside);
* the incumbent's missing (or short) free arm is reported and does not block;
* the candidate's missing or short free arm blocks (review 2026-11-28: a short one used to pass).

The markers under a rule other than `sum` gain `settings.rule` plus its knobs and `"rule"` (the numbers). Under
`sum` they are as before. `cluster/full_run_watchdog.sh` reads the candidate's equal arm (against the gate2 pool)
in place of vs_it13 only for such a marker (`settings.rule` equal_first, sprt or time_first, not an `--exploit` gate). `cluster/league_pilot_status.py` and `cluster/pilot_status.py` print the rule and its
numbers, and their provisional decisions use the run's rule flags. Off `sum` (or with `--trend`) they also print the
judged arm's per-iteration trend (time_first: free; otherwise equal), each step paired with the row before.
