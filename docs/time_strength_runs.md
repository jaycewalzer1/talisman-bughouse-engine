# Time and strength runs (strength1, time1): heads, trainer modes, contracts

Started 2026-11-29. Other agents add their sections below. This first section is the network and trainer side
(fork `third_party/wave2-hivemind`, Python only): the wait head, the think_gain head's timing inputs,
`distill-train --train-heads`, the KL anchor, and rl-loop's flags for them. All of it is off by default. Without the
flags, commands, markers, checkpoints and ONNX files are the same as before, byte for byte (tests below).

The two runs:

- **strength1** learns move choice and evaluation only: `rl-loop --train-heads strength` (optionally
  `--kl-anchor-weight W`). The think policy is off and no wait head is used.
- **time1** learns when to wait and how long to think only: `rl-loop --train-heads time --wait-head`, plus
  `--think-labels --think-timing` for the think_gain head. The trunk, policy and value are frozen.

## 1. The wait head

**Where.** `src/hivemind/architectures/twin_board.py`, `_WaitHead`; variant key `"wait_head": true`.

**Inputs, per board.** The board's pooled trunk features, the other board's pooled features, then the board's own
timing values and the other board's, all through the same weights. Swapping the boards swaps the two outputs.
The timing values (`timing_values`) are the constant planes after the 37 board planes of each board's block, read
from the network input itself, so the head can learn while the trunk is frozen:

- narrow clocked network: 2 values per board (lead and speed);
- wide network (WIDE=1, 65 planes per board): 28 values per board. That is lead and speed plus the 26 extras of
  `hivemind/domain/wide_planes.py`: our and the opponent's seat clock (two encodings each), the time the side on
  turn has been thinking (two encodings), pocket presence for ours and theirs (P..Q), and pieces that landed in the
  last 5 s for ours and theirs (P..Q).

**Shape.** Linear(2C + 2T, 64), ReLU, Linear(64, 1), applied per board. C is the trunk width and T the timing count.

**Init = no change.** The last layer's weight and bias are zero, so a fresh head outputs exactly 0 on every board.
Every other output (value, pi_a, pi_b, wdl, moves_left, arrivals, think_gain) is unchanged bit for bit, because the
head only reads tensors the network already computes.

**Output, PyTorch.** The forward output order is
`value, (pi_a, pi_b), auxiliary, wdl, moves_left, [arrivals], [wait], [think_gain]`. think_gain stays last, so
existing readers of `outputs[-1]` keep working. `twin_board.extra_outputs(model, outputs)` returns the optional
outputs by name.

### ONNX contract (for the engine agent)

| Output | Shape | Present when | Meaning |
|---|---|---|---|
| `wait` | `[batch, 2]` float32 (board A, board B) | the net has the wait head (variant `wait_head`) | Additive offset `w` for the **pass logit** of that board's policy: the engine adds `w[b]` to `pi_b[..., 0]` (`pi_a` for b = 0; index 0 is the pass, `get_fast_policy_index(MOVE_NONE)`), as read from the network, before the legal-move mask, the policy temperature and the softmax. **0 = no change.** |

- Order of outputs in the file: `value, pi_a, pi_b, wdl_out, moves_left, [arrivals], [wait], [think_gain]`
  (`auxiliary_out` is dropped as before). The engine matches outputs by name.
- A net without the head exports exactly as before. There is no `wait` output then, and the engine must treat a
  missing `wait` as 0.
- Board indices match `think_gain`: column 0 is board A of the input, column 1 is board B. Both are from the
  searching team's point of view, as in the input planes.
- What the offset means: with z = pass logit − logsumexp(legal non-pass logits), the network's P(pass) is
  sigmoid(z), and after the offset it is sigmoid(z + w). The ratios between moves are unchanged. The head was
  trained for softmax temperature 1 (the engine default, `POLICY_TEMPERATURE = 1.0`). Under another temperature
  T, adding `w` before dividing by T gives an effective offset of w / T.
- Under real rules the pass is always a legal action (any seat may wait at any time), so the offset always has
  an entry to act on.

### The wait label

Per record, per board on turn (the record's policy for that board is not empty): **label = the recorded search
policy's pass entry**. That entry is the share of root visits on joint actions whose component on that board is a
pass. The engine writes each board's search policy as the marginal of the joint root visits over that board's
component (`engine/src/tools/root_record.cc`, `distill_search_policy`: `visitsByMove[edge.action.moveA or moveB]`),
and the pass is `MOVE_NONE` at policy index 0. No new data is needed: the label is read from the existing HDST
policy targets (`DistillDataset.policy_targets`, renormalised to sum 1).

Loss (`distill/train.py` `wait_loss`), term name `wait`:
BCE(sigmoid(z.detach() + w), label), averaged over the valid boards of each row. z is computed from the policy
head's logits as above and detached, so this term trains the wait head only. A board counts when it is on turn,
the pass is legal and at least one other action is legal. Weight `--wait-weight` (default 1.0) applies on search
rows only (the label is root visits), and the weight on raw teacher rows is 0. Under `--train-heads strength` the
term is off.

## 2. The think_gain head with timing inputs

Variant key `"think_gain_timing": true` (`distill-train --think-timing`, rl-loop `--think-timing`, which needs
`--think-labels`). The head keeps its spec v7 layers (`body.0`, `body.2`, same names and shapes) and adds
`think_gain_head.timing_input` (Linear(2T, 64), no bias). It is applied to (own timing, other board's timing) and
added to `body.0`'s output before the ReLU. `timing_input` starts at zero, so a spec v7 head given the timing
inputs computes the same logits bit for bit (adding 0.0 is exact).

- Spec v7 think nets without the key load, train and export exactly as before.
- A checkpoint whose head has the timing inputs keeps them. `think_gain_timing=False` on such a checkpoint is
  refused, because it would drop trained weights.
- The ONNX output `think_gain` keeps its contract (`[batch, 2]` logits, p = sigmoid, engine scale
  clamp(0.5 + 1.5 p, 0.5, 2.0)). A fresh head still says −ln 2 (p = 1/3, scale 1).

## 3. `distill-train` flags

| Flag | Default | Meaning |
|---|---|---|
| `--train-heads {all,strength,time}` | `all` | `all`: everything trains, as before. `strength`: trunk, policy and value (and arrivals) train. The policy loss is over **non-pass actions only**: per board, the pass entry of the target is zeroed and the rest renormalised, the pass is taken out of the legal set of the log-softmax, and rows whose search put all visits on the pass (or whose only legal action is the pass) are masked. The pass logit gets no gradient. The wait and think_gain heads are frozen and their terms are at weight 0. `time`: only `wait_head.*` and `think_gain_head.*` train. Everything else has `requires_grad` off, is left out of the optimizer (so no step and no weight decay) and stays in eval mode, so BatchNorm statistics do not move either. All other terms are at weight 0, so the validation loss used to pick `best.pt` is the head terms. Refused without a wait or think_gain head. |
| `--wait-head` | off | Add a fresh wait head (offsets 0) to a net without one. A net that has one keeps it without the flag. |
| `--wait-weight W` | 1.0 when the net has a wait head | Weight of the `wait` term on search rows. |
| `--think-timing` | off | Section 2. |
| `--kl-anchor-weight W` | 0 (off) | Adds W · KL(π_θ ‖ π_anchor) per batch (strength plan rank 3), term `kl_anchor`. Per board on turn it is computed over the legal actions, and under `strength` over the non-pass ones (same mask and renormalisation as the policy loss). The anchor is one extra frozen forward (no grad, eval). It applies on raw and search rows alike. Refused with `time`. |
| `--kl-anchor-model PATH` | twin-s-clock it13's checkpoint (`hivemind.network.DESTINATIONS["clock-it13-checkpoint"]`) | The anchor. A narrow anchor (it13 itself) under a wide network reads the 78 narrow planes of the wide input, which is exactly it13. |

The trunk/heads learning-rate split (`--trunk-lr`) puts `wait_head.*` with the heads. Under `time`, `NewInputRate`
(the wide stem's new-plane rate) is inactive, because the stem is frozen.

## 4. rl-loop flags (`src/hivemind/time_strength.py` hooks)

| Flag | Default | Passes to distill-train |
|---|---|---|
| `--train-heads` | `all` | `--train-heads MODE` when not `all` |
| `--wait-head` | off | `--wait-head` (the trainer adds the zero head to the iteration's starting checkpoint at iteration 1 if it has none; later iterations carry it) |
| `--wait-weight` | none (trainer default 1.0) | `--wait-weight W`, needs `--wait-head` |
| `--think-timing` | off | `--think-timing`, needs `--think-labels` |
| `--kl-anchor-weight` | 0 | `--kl-anchor-weight W` when > 0 |
| `--kl-anchor-model` | the it13 checkpoint path above, checked at startup | `--kl-anchor-model PATH` (resolved) |

Refused at startup: `--train-heads time` without `--wait-head` or `--think-labels`; `--train-heads strength` with
`--think-labels` or `--think-policy` (strength runs play with the think policy off, and the head is frozen);
`--kl-anchor-weight` with `time`; `--kl-anchor-model` without a weight, or pointing at a missing file;
`--wait-weight` without `--wait-head`; `--think-timing` without `--think-labels`.

When any of these flags is on, the train marker (`stages/train.done`) gets `heads_trainer_args`. With all of them at
their defaults, the trainer command and the marker are unchanged.

Gap, not handled here: the generator's self-play ONNX at iteration 1 has no `wait` output. That is equivalent,
because a fresh head is 0. From iteration 2 the trained candidate has the head, and the engine must read `wait` for
it to have any effect in self-play or the gate.

## 5. Tool

`python -m hivemind.time_strength add-heads --checkpoint X.pt --out DIR [--wait] [--think] [--think-timing]`
writes `DIR/X-heads.pt` and `.onnx` with fresh heads and checks parity against X. Every other output must be equal
(PyTorch exactly, ONNX within 1e-4), wait must be 0 and think_gain −ln 2. The record goes to `DIR/X-heads.json`.
It gives the engine agent a test net with a `wait` output.

## 6. Tests (fork, `tests/test_time_strength.py`)

Parity is against the fork before these changes (`57f90d7`, via `git show`): headless nets compute, load and
export **byte-identically**, FP16 and FP32 ONNX alike, for narrow, wide and think-headed nets. A default
distill-train run gives the same weights and history, and an rl-loop iteration with the flags at their defaults
gives the same commands and files. A fresh wait head changes no other output. The head is swap-equivariant and
reads the timing planes. The think head with timing inputs is bit-identical at init. `time` leaves every trunk,
policy and value weight and BatchNorm buffer bit-identical after 3 steps. `strength` gives the pass logit zero
gradient, and its policy loss does not move when the pass share of the targets is changed. The KL is 0 against
itself and against narrow it13 under its widened copy. The ONNX `wait` output is in place, zero, `[N, 2]`.

## 7. Human data: FICS bughouse BPGN (strength plan rank 10)

Fork module `src/hivemind/data/bpgn.py` (CLI `hivemind bpgn check|convert`), trainer hook
`distill-train --human-data DIR... --human-weight W [--human-fraction F]` (default off: weight 0, no data).

### Format and sources

BPGN is PGN for bughouse: `[WhiteA "x"][WhiteAElo "1719"]` for the four seats, `[TimeControl "120+0"]`,
`[Lag "..."]` (one value per move, ms), `[Result]` from WhiteA's team's side; movetext `1A. d4{117.674} 1a. Nf6{119.900}
1B. e4{116.768} ... N@g4+{113.279}`, the brace being the mover's clock after the move (three decimals before about
2018, whole seconds later), `{C:...}` comments inside the movetext, and a last comment naming the ending
(`{nonspiego resigns} 1-0`). Read 2026-11-29: the CCIF examples page (https://ccif.sourceforge.net/examples.html,
game 3141831 verbatim; it is the inline test sample) and the 2022 and 2025 exports themselves. The original BPGN
standard (bughouse.be, later bughousedb.com/Lieven_BPGN_Standard.txt) is no longer online. Files are latin-1 with CRLF.

### Download (by hand; tests never download)

```
mkdir -p data/fics_bpgn && cd data/fics_bpgn
for y in $(seq 2005 2025); do curl -fLO http://www.bughouse-db.org/dl/export$y.bpgn.bz2; done
```

About 3.7 M games (theory/08 section 4 has the counts per year); 2022 is 94 KB compressed, the busy years are much
larger. Licence and terms of the archive are not stated anywhere we found. The reader takes the `.bz2` files as they are.

### Check and convert

```
hivemind bpgn check data/fics_bpgn/export2014.bpgn.bz2            # counts and reject reasons, JSON
hivemind bpgn convert data/fics_bpgn/export2014.bpgn.bz2 --out runs/human/2014 \
    --time-control 120+0 --time-control 180+0 --min-rating 1800
```

One output dir per year (a dir that already has chunks is refused), `human_<n>.dst` (HDST v3: 78 planes plus the
timing block) and `manifest.json` (options, games, accepted, records, rejects by reason). Throughput, measured on the
Mac: about 0.4 ms per record, one process (19,104 records of 2025 in 8.3 s), so the whole archive (~300 M records) is
some 35 CPU-hours: run years in parallel, or thin with `--every`.

Converter flags (defaults): `--include-unrated` (off: rated only), `--time-control TC` (any), `--min-rating`
(0: every player at least this), `--min-mover-rating` (0: records only for movers at least this),
`--allow-missing-clocks` (off: reject), `--no-repetition-check` (off), `--max-skew-ms` (10000), `--every` (1),
`--skip-plies` (0), `--board-swap` (off: also write each record with the boards swapped), `--speed-plane`
(observed: each team's mean think time so far in the game, 100 ms for both until both teams have moved; fixed:
`--move-time-ms`, 100), `--sit-plane` (always: SitPlane always, as `--real-rules`; lead: lead > 0),
`--limit-games`, `--chunk-positions` (16384).

### The real-rules check (docs/real_rules.md)

A game is rejected when: a move does not parse or is illegal, or a label's side is not on turn; the result is `*`;
the ending is one real bughouse lacks (forfeit by disconnection, abort, adjournment, adjudication, draw by agreement,
"no material to mate", stalemate, fifty moves) or unknown; "X checkmated" is not a mate under A3 (a drop-blockable
check is never mate: double, contact, knight and pawn checks only); a real mate or a board-only threefold repetition
(no reset on drops, A10/S4) happens before the last move; the result disagrees with the ending (mated, resigned or
flagged seat's team must lose; a flagged seat must be on turn; repetition and "both ran out of time" are draws, A6);
the clocks put the movetext's order more than `--max-skew-ms` out of step.

Measured on 2022 + 2025 (520 games): 375 accepted, 134 unrated, 4 disconnections, 4 `*`, 2 played on past a
real-rules threefold, 1 without moves. All 368 "checkmated" games were real mates (FICS uses the same rule).
The order skew is real: the two boards' times come from their own clocks (lag, whole seconds), median 2 s, up to
8 s in 2025; 5 s rejected 10% of games, so the default is 10 s. Landings out of order by the skew count as 0 ms ago.

### What a record is

One per human move, from the mover's team's side, just before the move lands: the engine's 78 planes (pieces,
pockets, promoted, en passant only when an enemy pawn attacks the square as Fairy-Stockfish keeps it, last move,
halfmove, board-only repetition count, sit plane, lead plane from the four clocks `((Aw-Bw)+(Bb-Ab))/2`, speed
plane), the timing block (seat clocks running, time since each board's last move, pieces landed in the last 5 s,
arrivals in the next 5 s as the label), so `read_chunk(layout="wide")` gives the WIDE=1 extras. Policy: the move
played, one-hot over every legal representable move plus the pass (pass never labelled; under
`--train-heads strength` the pass drops out anyway); the partner's board has no target. Value and WDL: the result.
Moves left: the game's moves from this one (/100, capped); unknown after a resignation, as the engine writes it.
Rook and bishop underpromotions get no record (not in the policy map). Tests check the planes against the engine
(`dumpplanes --wide-planes`, skipped without a build; FEN lines cannot carry last move, en passant and repetition,
so those are not compared) and that `--board-swap` equals converting the relabelled game, clocks included
(theory/08 5.1 #12).

### Trainer

`--human-weight W` multiplies the teacher-row weight of each term (policy, WDL, value, moves left, arrivals;
think_gain 0) for the human rows, which are normalised on their own (source 2); `--human-fraction F` (0.125) adds
round(F x batch size) human rows to every batch, so the other streams are untouched. With no flag, a run is
bit-identical to the trainer before the hook (test). The search q blend leaves human rows on their outcome.

Not done: no rl-loop wiring (pass the flags through the trainer args); no player-concentration cap (theory/08 #12);
the `Lag` tag is parsed (`BpgnGame.lag_ms`) but not used; human moves are single-board actions, so moves left
counts moves, not team decisions; no run has used the data.

## 8. The wait head in the engine (fork C++, `engine/`)

Off by default. Without the switch, or with a network that has no `wait` output, every search, self-play file and
UCI line is as before; the one visible addition is the option line `option name UseWaitHead type check default
false` in the `uci` listing (and the help text).

**Switches.** UCI `setoption name UseWaitHead value true|false` (default false; changing it drops the retained
tree, since its priors were made the other way). `hivemind selfplay --wait-head <bool>` (default false; every
search of the game, both teams: a league opponent without the output, it13, adds nothing; the end-of-run line
`selfplay wait head: on, the network has [no] wait output` says whether it did anything). `hivemind reanalyse
--wait-head <bool>`: pass the source run's value (not in the state file). Field: `SearchParams::RuntimeConfig::
useWaitHead`. The arena / gate2 side must send `setoption name UseWaitHead value true` to a candidate that should
play with its head; nothing in the Python or the cluster scripts does that yet.

**Reading the output.** Matched by name, `wait` (exact, case-insensitive), `[batch, 2]`, read in every backend:

- ONNX Runtime (`src/nn/engine_ort.cc`, Mac and CPU, FP32 or FP16): `Engine::hasWait()`, handed out as
  `HalfInferenceOutputs::wait`; `runInference(..., thinkGain, wait)` copies it when given a buffer.
- TensorRT (`src/nn/engine.cc`, PACE): the shared output-binding code in `initializeResources` now accepts a
  `wait` tensor of 2 values per row (before this change, a network with an unknown output was refused with
  "Unexpected TensorRT output tensor", so a time1 candidate would not have loaded on PACE at all). It gets a device
  buffer, two pinned host buffers (swapped like the others), its tensor address, and a copy after every
  inference. Not compiled or run here (no CUDA on the Mac): it mirrors the think_gain binding line for line, and
  needs a PACE build (ctest) and one load of a headed network to confirm.

**Where it acts.** One place: `SearchThread::process_batch` (`src/search/searchthread.cc`), where every expansion
turns the network's policy into per-board priors. That is the root's first evaluation and every node below (the
root is expanded by the same code; the only other root expansions, `return_proven_mate` / `return_proven_loss` in
agent.cc, are one-edge proof roots with prior 1). For a board with more than one action, w[b] is added to the
logit at policy index 0 (the pass, MOVE_NONE) as read from the network, then the temperature and the softmax run
as before (`get_normalized_probability_with_pass_offset`, `src/common/utils.h`). A joint action's prior is the
product of its two board priors (joint_action.h), so every joint action that passes on board b has its prior
multiplied by exp(w[b] / T) before the joint priors are normalised, and the ratios between moves are unchanged.
The steps after it (planned-half shaping, enhanced checks, joint factors, and whatever the node applies at the
root, such as the hybrid pass floor and Dirichlet noise) are unchanged and take the shifted priors as input.

Not shifted: a board whose only action is the pass (not on turn, a forced wait); the planned board of a joint-plan
node (wave 2c fix 2, below the root only, whose MOVE_NONE entries mean "decide later"); a zero or non-finite
offset (treated as 0, so a fresh head is exact). Not used by the raw-policy opening moves of self-play
(`sample_raw_policy_action`), the single-board search or gendistill/teacher data; UCI
`policy` prints `Wait offset: a b (applied|not applied)` and, with UseWaitHead true, the shifted pass prior at
temperature 1.

**Tests** (`engine/tests/test_wait_head.cc`, networks from `engine/tests/data/make_wait_probe.py`: one small
input-dependent net without `wait`, with `wait` = [0, 0] and with [3, 3]): the helper is bit-identical at offset 0
or non-finite and multiplies the pass odds by exp(w / T) at T = 0.5, 1, 2 with move ratios kept; the ORT engine
reads `wait` and leaves the buffer alone without it; a deterministic one-thread search (400 nodes, start position,
white may sit) gives the same root edges, visits, Q (bit for bit) and best move for the net without `wait`
(switch off and on), the zero net (off and on) and the [3, 3] net with the switch off; with it on, the [3, 3]
net's pass share of the root visits is higher; `uci` lists UseWaitHead and setoption sets it. By hand: on the
heads agent's real wide it13 with fresh heads, the UCI `policy` priors are identical with and without its `wait`
output (switch on); the probe's start-position pass prior goes from 0.104 to 0.699 with the switch (odds x e^3);
a 2-game self-play smoke with `--wait-head true` runs and reports the output.

## 9. Gate rule, status trend and cluster harness (main repo cluster/, fork gate2.py)

**Gate rule `time_first`** (fork `hivemind.gate2.decide --rule time_first`, rl-loop `--gate2-rule time_first`, the time1
run): promote only when the free arm gains (`d - z SE >= --gate2-min-gain`, z `--gate2-promote-z`, defaults 0 and 0)
and the equal arm does not drop (d < -0.02 and d + 1.645 SE < 0 refuses), with both arms merged on both sides and at
least `--gate2-min-pairs` shared pairs each. The reason string reads like `equal_first`'s:
`promoted [time_first]: free d - 0 SE +0.025 (>= 0); equal d +0.000 SE 0.000 no drop; equal d ... over N pairs, free ...`.
The marker's `rule` holds `free_d_low`, `free_gain`, `equal_d`, `equal_se`, `equal_drop` and `equal`. Refused with
`--exploit`. strength1 keeps `equal_first`. `cluster/launch_real_pilot.sh` takes `GATE2_RULE=time_first`, and the
watchdog's 0.40 floor reads the equal arm under it as under `equal_first`.

**Trend** (`cluster/league_pilot_status.py`, `cluster/pilot_status.py`; shown for any rule but `sum`, or with `--trend`):
one row for it1's incumbent (the start, it13 widened) and one per iteration, all for the judged arm (free under
`time_first`, else equal). Each row gives the candidate's score vs upstream-it13 with its 95% range and pairs, then
the step from the row before. The step is paired over the pairs both networks played (same seeds and openings): d, SE,
"rose" (d > 0) and DROP (the gate's own test). Then come the gate's d vs its incumbent and the promotion. The last line
is `overall: start -> itN d .. SE ..; rose in a of b steps; significant drops: ..; steady | not steady`. Steady means
the last row is above the start and no step dropped significantly.

**Head-to-head SPRT** (`cluster/sprt_match.sh OUT CANDIDATE.onnx CONTROL.onnx`, `cluster/sprt_match.py status OUT`):
candidate vs control, both our engine (pool contender vs `wave2-self`), warm-measured, both at clock_k `SPRT_K` (110),
no think head, `SPRT_RULES=real` by default. It plays parts of `SPRT_PART_PAIRS` (50) pairs, `SPRT_INFLIGHT` (4) at a
time. After each part, in order, it looks with the fork's `gate2.llr` on the pentanomial pair scores ([0, 20]
logistic Elo, alpha = beta = 0.05, bounds +-2.944). It stops at a bound or at `SPRT_MAX_GAMES` (1700), and the cap
counts as a reject. Once decided it cancels its leftover jobs. A search-setting test uses one network on both sides
with `SPRT_CANDIDATE_KW` (e.g. `{"cpuct_init_permille": 2500}`). The P0 harness check (it13 in our engine vs itself)
is the same network on both sides with no options. Note: the exact GSPRT LLR at [0, 20] grows at most about 0.056 a
pair, so even a sweep needs about 53 pairs to accept.

**Final match**: `REAL_RULES=1 bash cluster/launch_final_match.sh` plays `RULES=real`, writes `rules.json` and puts
every wave2 engine on the engine's real rules (an option that sets an invented rule is refused). The default is v3
as before.

**P0 jobs**: `cluster/real_selfplay_bench.sbatch` gives real-rules self-play games per GPU-hour on the wide net (the
rl-loop segment command under `--real-rules --pace`, `bench.json` under `runs/cluster/real_selfplay_bench/wide`).
`cluster/twin_m_probe.sbatch` gives the warm ms/node of an untrained twin-m vs twin-s wide in the wave 2 build
(`probe.json`: `ratio_to_base`, `within_bar` at 1.2). Both have `DRY_RUN=1`.

Known gap (not fixed here): it13 as a fixed league opponent in self-play runs inside our engine, not upstream's, so
self-play's "vs it13" is not the gate's stock-upstream it13. The gate2 arms are the only per-iteration score against
stock upstream it13.

## 10. Strength plan extras: ranks 5, 6, 7 and the seed-only null arm (fork Python)

All off by default. With every flag below at its default, the trainer command, the train marker, the files and
the exported network are as before (fork `tests/test_trainer_extras.py`, parity against fork `1c0cfde`). Code:
fork `src/hivemind/trainer_extras.py` (rl-loop hooks), `src/hivemind/distill/opp_reply.py` (labels, dataset),
`src/hivemind/distill/train.py`, `src/hivemind/architectures/twin_board.py`.

| rl-loop flag | distill-train flag | Default | What it does |
|---|---|---|---|
| `--search-q-blend L` | `--search-q-blend L` | 0 (off) | Rank 5. WDL target of search rows with a policy and a result = (1 - L) outcome + L root-Q WDL (win (1 + q) / 2, loss (1 - q) / 2). Validation keeps the outcome. rl-loop refuses an iteration whose search balance plan also passes `--search-q-blend` |
| `--surprise-weight S` | `--surprise-weight S` [`--surprise-prior PT`] | 0 (off) | Rank 6. Search rows (source 1) that carry a policy get loss weight (1 - S) + S KL_i / mean KL over the batch's such rows; every other row 1. Fast playout-cap records carry no policy, so only full-search rows are weighted. A weighted mean within each source, so the mean weight is 1; validation is unweighted |
| `--opp-reply-head` [`--opp-reply-weight W`] | same | off; W 0.15 when on | Rank 7. Training-only opponent-reply policy head, never in the ONNX |
| `--train-seed S` | (`--seed S`) | the iteration number | Null arm: the trainer's seed is S. A seed-only retrain is the same command with another S (or `hivemind train --seed S` for one retrain) |

When any of these is on, the train marker gets `extras_trainer_args` (the trainer flags) and `train_seed`.
`--opp-reply-head` and `--surprise-weight` are refused with `--train-heads time`. They work with `--train-heads
strength` (the KL in surprise weighting then uses the non-pass targets, like the policy loss).

**Surprise prior.** HDST v3 stores no network prior, so the prior is recomputed: one extra frozen forward per batch
of `--surprise-prior` (default `--init`; in rl-loop that is the iteration's starting checkpoint, the generator,
whose raw policy was self-play's prior). Known approximation: replay rows from older iterations are scored
against the current generator's prior, not the one that searched them. The engine's policy temperature is not
applied (softmax at temperature 1). It weights rows, it does not resample them (KataGo resamples); in expectation
that is the same mix.

**Opponent-reply head.** Twin-board variant key `opp_reply_head`: a second policy head (same shape as the policy
head, 4672 entries per board, board-swap equivariant), built after every other module so the other weights
initialise as without it. `forward(x)` is unchanged (same signature and outputs, so the ONNX traces byte for
byte as before); the trainer calls `forward_with_opp_reply(x)`. `distill.train.export` loads every checkpoint
with `opp_reply_head=False`, so the play network, its outputs and ms/node are the same with or without the head
(test: a headed checkpoint and the same one without the head export to identical bytes). A checkpoint keeps the
head across iterations (`load_twin_board_checkpoint` default keeps it).

Label, for a record of team T and a board X that T is on turn on with a policy: the search policy on X of the
first later record of the same game whose team is not T and whose seat on X is on turn. If that record has no
policy (a fast record), the board is unlabelled; a later record is never used instead. On-turn comes from the
colour plane (channel 25 of each 39-plane block, checked equal to "has a policy" on every int-shared record).
Team and game per record come from the segment's `seat_clocks.tsv` (every seat-clock game) or else
`states.jsonl`; either must list exactly the chunk dir's records. League games write only our records, so they get
no labels. The label is in the opponent's own frame (one fixed flip of ours, whatever T's colour). Loss:
cross-entropy over all 4672 entries (the opponent's legal set is not known at our record), mean over labelled
boards, weight W on every source (only search rows have labels). The trainer writes
`opp_reply_labels.npz` next to the chunks of every `--search-data`, `--replay-data` and `--search-val` dir that
lacks one, or `python -m hivemind.distill.opp_reply labels DIR...` does it beforehand. A dir without seat rows or
a state dump stops the trainer with a message.

Not built: a stored prior in HDST (it would need an engine format change); end-of-game pocket/material aux heads
(rank 7's second half).

## 11. The two runs: strength1 and time1 (launchers, engine wait head in the loop)

Both runs play stock upstream it13 under real bughouse rules only (docs/real_rules.md: any seat may wait at any time),
start from it13 widened (WIDE=1, zero-init extra planes, so it plays as it13), and are thin wrappers of
`cluster/launch_real_pilot.sh` (same preflight, build, chain, watchdog and incumbent arms as real1).

| | strength1 (`cluster/launch_strength_run.sh`) | time1 (`cluster/launch_time_run.sh`) |
|---|---|---|
| Learns | move choice and evaluation | when to wait, how long to think |
| Trainer | `--train-heads strength`: trunk, policy, value, arrivals; policy loss over non-pass actions | `--train-heads time --wait-head`: only the wait head and the think_gain head; trunk, policy, value and BatchNorm statistics frozen |
| Think | off (no labels, no think policy) | `--think-labels --think-policy --think-weight 0.1` (as league1), `--think-timing` (THINK_TIMING=1, default), think check `tg_time1` first |
| Wait head | none (`--engine-wait-head` stays false) | trained (`--wait-head`) and used by the engine (`--engine-wait-head true`) |
| Gate | `--gate2-rule equal_first`: judged on the equal arm | `--gate2-rule time_first`: judged on the free arm, the equal arm must not drop |
| Shared | `--real-rules --pace --league --league-shares 0.5,0,0.5 --league-fixed-model <it13 widened> --gate2 --gate2-game-rules real`; ITERS 3, GAMES_PER_ITER 10000, WORKERS 3, SEGMENT_GAMES 500, CHAIN 2, GPU_HOURS 130 each (more than 150 refused; both 260 < 300) | same |

**League share.** `--league-shares 0.5,0,0.5` (self, past, fixed): half the self-play segments of every iteration
are against the fixed opponent, half self against self, none against past generators. 10000 games / 500 = 20
segments: 10 self, 10 fixed, the fixed ones cycling the default k list 80, 110, 160, 250, 400 (PFSP weights). A
fixed-opponent game writes only our team's records, so the fixed share of the *records* is below one half.
The fixed opponent is `--league-fixed-model` = the widened it13 (`$W2/engine/models/twin-s-clock-wide.onnx`, the
same file and sha as the incumbent), not rl-loop's default `<lineage>-it0.onnx`: under WIDE=1 that is narrow it13,
and the engine refuses it ("The opponent network must match the learner's inputs (wide or not)"). The Mac smoke
found this; real1 never combined WIDE with the league. **Known gap:** that it13 plays inside our engine, not
upstream's; only the gate2 arms (200 pairs, real rules) are against stock upstream it13.

**Strength-plan items in strength1.** On: real rules, WIDE, pace, league, `--train-heads strength`. Off: KL anchor
(`KL_ANCHOR=0.05` turns it on, `KL_ANCHOR_MODEL` sets the anchor; off by default until an integration smoke shows it
working in rl-loop), playout cap (rank 2: only through `--search-balance`, which rl-loop refuses together with
`--league/--pace`, so it cannot be on in this run at all), search options (4, 11, 12), q blend (5), surprise
weighting (6), opponent-reply head (7), forced playouts (9), human data (10). `EXTRA` adds rl-loop flags for an
ablation (under another RUN); flags either run fixes are refused, including abbreviations.

**The engine side of the wait head in the loop** (fork `5edc683`, main `eb1dab2`), off by default:

- `rl-loop --engine-wait-head true` (in `hivemind.wave2`, so `gate2 wave2-json` takes it too) sets
  `Options.wait_head`. `engine_args()` then ends with `--wait-head true` for selfplay (every segment, both teams,
  validation) and reanalyse (the think labels rebuild the options from the segment marker). The 100 ms tournament
  match never gets it (`wave2.tournament_args`; the tournament command has no such option), so the it0 / generator
  matches play without the head.
- `as_dict()` lists `wait_head` only when true, so markers and `wave2.json` of every other run are unchanged.
- Arena player option `wait_head` -> UCI `UseWaitHead` (`WAVE2_TIME_FLAGS`), sent only when true, refused at start-up
  by a binary that does not advertise it. `gate2_match.sh` copies it from `wave2.json` into both arms' contender
  options, so time1's candidate plays the equal and the free arm with its wait head. The incumbent (no `wait`
  output) and the iteration-1 generator play as before.

**One checkout, two runs.** The first launch pulls the main repo (refused while any job of yours is queued:
ALLOW_BUSY=1 overrides) and BUILD=1 submits the build `lb_<RUN>` (moving the fork checkout to the pin). The second
launch takes `BUILD_FROM=<first RUN>` (the build row of its `pilot_jobs.tsv`) or `BUILD_ID=<id>`; that path
(`launch_real_pilot.sh BUILD_ID`) never pulls or moves the checkout, refuses a checkout off the pin or an rl-loop
without the flags, checks the job with sacct (COMPLETED: no dependency; queued: afterok; failed/unknown: refused),
makes the chain, the think check and the incumbent's arms wait on it, and writes its build row into the second
run's `pilot_jobs.tsv` (the watchdog cancels the run if that build fails). Each run keeps its own run root, chain
(`full_<RUN>`), workers, gate jobs and cap.

```
DRY_RUN=1 BUILD=1 bash cluster/launch_strength_run.sh                 # print everything
BUILD=1 bash cluster/launch_strength_run.sh                           # on PACE: pull, build lb_strength1, chain
BUILD_FROM=strength1 bash cluster/launch_time_run.sh                  # then: time1 waits on that build
python3 cluster/league_pilot_status.py runs/full/strength1            # trend of the equal arm per iteration
python3 cluster/league_pilot_status.py runs/full/time1                # trend of the free arm, equal beside it
```

Preflight of the pin (`cluster/wave2_engine.ref`, now `5edc683`): strength1 needs fork `474a4ea` and `625f97f`;
time1 needs `474a4ea`, `4c82a8b`, `1c0cfde` and `5edc683`. Tests: `tests/cluster/test_strength_time_runs.py`
(dry-run commands, the two-runs-one-build sequence against the fake Slurm, refusals), fork
`tests/test_engine_wait_head.py`, main `arena/tests/test_wait_head_flag.py`.

### 11.1 Mac smoke (2026-11-29, `runs/smoke_ts/{time1s,strength1s,strength1kl}`, git-ignored)

rl-loop end to end from the fork's `.venv`, engine `W2:engine/build-wait/hivemind` (at `1c0cfde`; `engine/` is
unchanged up to the pin `5edc683`) for self-play, think-label reanalyse and the 100 ms match, `build-wait/hivemind.bin`
for the arena. Network: it13 widened (`twin-s-clock-wide.onnx`, sha `42588f4c...`), lineage `twin-s-clock-w2w`.
Each run's launcher flags exactly, plus the smoke settings `--base-mix 20000:1 --pace-nodes 32:96 --games 4
--segment-games 2 --val-games 2 --match-games 2`, gate `--gate2-games 4 --gate2-parts 1 --gate2-base-ms 15000
--gate2-min-pairs 2`. The gate is the real `gate2_match.sh` against the fake Slurm; a wrapper then plays each
queued `g2_` job here with `eval.sbatch`'s `arena.pool run` line and the job's saved environment (warm 500 ms x 2;
`env.sh`, `warm_engine.py`, `engine_parity.py` skipped, they are PACE-only). 2 iterations each (KL: 1).

| Run | What ran | Markers |
|---|---|---|
| time1s | it1, it2: league plan `self 1, past 0, fixed 1` (fixed:k80 = the widened it13), every self-play and validation log `selfplay wait head: on`, think labels, 8 / 14 steps | `train.done` `heads_trainer_args` = `--train-heads time --wait-head --think-timing`; candidates' ONNX outputs end `wait, think_gain` (the incumbent has neither); `wave2.json` `"wait_head": true`; both arms' `contender_kw` `wait_head: true`; gate it1 not promoted ("drop in free [time_first]", free d -0.750), it2 not promoted ("no free gain", free d -0.250, equal d +0.500 no drop) |
| strength1s | it1, it2, same league plan, no think, no wait head (`wave2.json` has no `wait_head`), 8 / 14 steps | `heads_trainer_args` = `--train-heads strength`; ONNX outputs as the incumbent's; it1 not promoted ("no equal gain", d -0.500), it2 promoted ([equal_first], equal d +0.000) |
| strength1kl | it1 with `--kl-anchor-weight 0.05` (anchor `artifacts/distill/twin-s-clock-it13/best.pt`) | `heads_trainer_args` adds `--kl-anchor-weight 0.05 --kl-anchor-model ...`; `search_kl_anchor` 0.0048, all losses finite; promoted |

`python3 cluster/league_pilot_status.py runs/smoke_ts/time1s` prints the trend table on the free arm under
`time_first` (start 1.000, it1 0.250 DROP, it2 0.750, "not steady"), and strength1s on the equal arm under
`equal_first`; the rule is read from `launch_settings.txt`'s `wave2_extra`, which the smoke wrote by hand (on PACE
`launch_full_run.sh` writes it). With 2 pairs per arm these scores show the plumbing, not strength.

Also checked by hand: `selfplay --wait-head true` on time1s's trained it1 candidate prints "the network has wait
output" (in the smoke no candidate was promoted, so self-play itself only ran networks without the output). Found by
the smoke and fixed: the default fixed league opponent was narrow it13 (engine refusal, see above). Not exercised:
the promoted time1 path (a generator with a wait output in self-play), anything on PACE or TensorRT.

## Queueing (2026-11-29)

`bash cluster/queue_time_strength.sh` on PACE (no job of yours queued) submits, from one checkout and one build:
strength1 (`BUILD=1`), time1 (`BUILD_FROM=strength1`), and the real-rules rescore (`launch_real_rescore.sh`, its
matches `afterok` the same build; the failed-build dir is set aside as `runs/rescore_real.dead_build16313766`).
Both runs pass `GATE2_PROMOTE_Z=1` (a candidate promotes only when d - 1 SE >= 0). This was chosen overnight, not
by the user: at the launchers' default 0, a candidate with no effect promotes about half the time, so a "steady"
lineage would be noise; at 1 the false-promotion rate is about 16%. A real +0.02 gain at SE 0.03 promotes only about
a third of the time, so an unpromoted iteration is not evidence of no gain; read the status trend's d and SE.
Budget: 130 + 130 GPU-hour caps plus ~21 for the rescore.
