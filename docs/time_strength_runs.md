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
