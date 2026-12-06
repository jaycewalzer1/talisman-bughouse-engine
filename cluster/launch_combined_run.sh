#!/bin/bash
# The combined run (docs/time_strength_runs.md section 12.2): the "final large run", strength and time in one lineage,
# on PACE from the repo root:
#   DRY_RUN=1 BUILD=1 bash cluster/launch_combined_run.sh                     # prints every sbatch line
#   BUILD_ID=<lb_ job> bash cluster/launch_combined_run.sh                    # short run (3 iterations, 130 GPU-h cap)
#   LONG=1 GPU_HOURS=1000 BUILD_FROM=strength1 bash cluster/launch_combined_run.sh   # the long run (~22-25 iterations)
#   EXTRA_ON="surprise aux_heads" ...                                         # optional features that passed the checks
# A thin wrapper of cluster/launch_real_pilot.sh (as launch_strength_run.sh / launch_time_run.sh) with:
#   RUN combined1, WIDE=1 (it13 widened), PACE=1, real rules, LEAGUE=1 with --league-shares 0.5,0,0.5 (LEAGUE_SHARES)
#     and the fixed opponent it13 widened (--league-fixed-model, as strength1/time1; it plays inside our engine:
#     only the gate2 arms and the anchors are stock upstream it13)
#   --train-heads all --wait-head --engine-wait-head true: trunk, policy (pass included), value, arrivals, the wait
#     head and the think_gain head all train; the engine uses the wait head in self-play, labels and the gate
#   THINK=1: --think-labels --think-policy --think-weight 0.1, --think-timing (THINK_TIMING=1), think check tg_<RUN>
#     with WAIT_PROBE=1 (the wait head on TensorRT) before iteration 1
#   KL anchor on: --kl-anchor-weight KL_ANCHOR (0.05; 0 = off), KL_ANCHOR_MODEL (default: third_party/wave2-hivemind/artifacts/distill/twin-s-clock-it13/twin-s-clock-it13.pt)
#   gate: --gate2-rule equal_first --gate2-promote-z GATE2_PROMOTE_Z (1): promote only when the equal arm's
#     d - 1 SE >= 0 (so an equal-arm drop never promotes), the free arm (time policy) blocks on a drop or too few
#     pairs, exactly as time_first guards its equal arm. No new rule: gate2.py's rules are sum (no z; the plan says
#     never sum), equal_first, sprt (the plan says not per iteration) and time_first (judges the free arm)
#   anchors: every ANCHOR_EVERY (5) iterations, ANCHOR_GAMES (400 = 200 pairs) at 120 s vs stock upstream-it13 under
#     real rules (cluster/launch_anchor_match.sh ANCHOR_RULES=real), by the watchdog; ANCHOR_STOP=1: the P4 anchor
#     rules (cluster/anchor_stop_rule.py: 3 reads not above the best -> stop; one read > 0.06 below the best ->
#     stop, revert by hand). ANCHOR_READS=0 turns both off
#   watchdog: GPU_HOURS cap (CAP_CANCEL_RUNNING=1), EQUAL_FLOOR=relative, the cancels of every real-rules run
#   P4 stop rules not in the watchdog: the hoarding monitor (drop rate under the real-rules reference of
#     cluster/build_check.sbatch CHECK=hoarding -> raise the KL weight or the it13 share) is read by hand
#     (tools/hoarding_diagnosis.py on the anchor matches); the drop rule's revert is by hand
# Parameters: ITERS (3; 25 with LONG=1), GAMES_PER_ITER (10000), WORKERS (3), SEGMENT_GAMES (500), CHAIN (enough
#   2-iteration jobs: ITERS/2 + 1), GPU_HOURS (130; more than 150 refused unless LONG=1, which allows up to 3600).
# EXTRA_ON: space-separated optional features (default none), each mapped to rl-loop flags and/or engine selfplay
#   flags in the block below: cpuct_factor first_visit_checks playout_cap forced_playouts (engine selfplay flags,
#   through SELFPLAY_ENGINE_ARGS), record_prior surprise aux_heads (rl-loop flags; aux_heads = the final material
#   head). rl-loop refuses --selfplay-engine-args and --record-prior with --think-labels (fork 771473d), so those five
#   are refused here (this run has the think head) unless SELFPLAY_WITH_THINK=1,
#   human_data (rl-loop --human-data HUMAN_DATA --human-weight HUMAN_WEIGHT; HUMAN_DATA must exist).
# EXTRA adds rl-loop flags (an ablation under another RUN); it may not set what this run fixes or a feature's flags.
# One checkout, several runs: BUILD=1 pulls and builds (refused while jobs of yours are queued: ALLOW_BUSY=1);
#   BUILD_ID=<lb_ job> or BUILD_FROM=<RUN> waits on another launch's build (cluster/queue_all_runs.sh).
# Status: python3 cluster/league_pilot_status.py runs/full/<RUN>; anchors: runs/full/<RUN>/anchors/itN/upstream-it13.
# Local checks only: COMBINED_PILOT (the wrapped launcher), PILOT_REF, PILOT_W2, PILOT_PY.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# ------------------------------------------------------------------ provisional option names
# TODO(provisional): the other agents are adding these to the fork (engine/ and src/) now; the names and values
# below are guesses until they finish. Reconcile here (and in cluster/queue_build_checks.sh's block) only.
FEAT_cpuct_factor_ENGINE="${FEAT_cpuct_factor_ENGINE:---variance-scaled-cpuct true --variance-cpuct-scale 0.85}"  # allowlisted at fork 771473d
FEAT_first_visit_checks_ENGINE="${FEAT_first_visit_checks_ENGINE:---enhanced-checks 0.1 --enhanced-checks-first-visit true}"  # allowlisted at 771473d
FEAT_playout_cap_ENGINE="${FEAT_playout_cap_ENGINE:---deep-fraction 0.125 --deep-multiplier 4}"   # fork 366ad78 allowlist
FEAT_forced_playouts_ENGINE="${FEAT_forced_playouts_ENGINE:---forced-playouts-k 2 --policy-target-pruning true}"  # 366ad78
FEAT_record_prior_LOOP="${FEAT_record_prior_LOOP:---record-prior}"   # fork 771473d (rl-loop; refused with --think-labels)
FEAT_surprise_LOOP="${FEAT_surprise_LOOP:---surprise-weight 0.5}"                              # fork a6745b8
FEAT_aux_heads_LOOP="${FEAT_aux_heads_LOOP:---final-material-head --final-material-weight 0.1}"   # fork 771473d
HUMAN_WEIGHT="${HUMAN_WEIGHT:-0.1}"                                                            # fork 366ad78 flags
SELFPLAY_WITH_THINK="${SELFPLAY_WITH_THINK:-0}"   # TODO provisional: 1 once the fork lets --selfplay-engine-args and --record-prior run with --think-labels
THINK_BLOCKED="cpuct_factor first_visit_checks playout_cap forced_playouts record_prior"   # refused by rl-loop with --think-labels (771473d)
FEATURES="cpuct_factor first_visit_checks playout_cap forced_playouts record_prior surprise aux_heads human_data"

RUN="${RUN:-combined1}"
DRY_RUN="${DRY_RUN:-0}"; BUILD="${BUILD:-0}"; LONG="${LONG:-0}"
for v in DRY_RUN BUILD LONG; do case "${!v}" in 0|1) ;; *) echo "$v is 0 or 1" >&2; exit 1 ;; esac; done
if [ "$LONG" = 1 ]; then ITERS="${ITERS:-25}"; else ITERS="${ITERS:-3}"; fi
GAMES_PER_ITER="${GAMES_PER_ITER:-10000}"; GPU_HOURS="${GPU_HOURS:-130}"
case "$ITERS" in ''|*[!0-9]*|0) echo "ITERS must be a positive whole number" >&2; exit 1 ;; esac
CHAIN="${CHAIN:-$(( (ITERS + 1) / 2 + 1 ))}"
LEAGUE_SHARES="${LEAGUE_SHARES:-0.5,0,0.5}"
THINK_TIMING="${THINK_TIMING:-1}"
KL_ANCHOR="${KL_ANCHOR:-0.05}"; KL_ANCHOR_MODEL="${KL_ANCHOR_MODEL:-}"
EXTRA_ON="${EXTRA_ON:-}"; EXTRA="${EXTRA:-}"; HUMAN_DATA="${HUMAN_DATA:-}"
CAP_CANCEL_RUNNING="${CAP_CANCEL_RUNNING:-1}"; EQUAL_FLOOR="${EQUAL_FLOOR:-relative}"; GATE2_PROMOTE_Z="${GATE2_PROMOTE_Z:-1}"
ANCHOR_READS="${ANCHOR_READS:-1}"; ANCHOR_EVERY="${ANCHOR_EVERY:-5}"; ANCHOR_GAMES="${ANCHOR_GAMES:-400}"
PILOT="${COMBINED_PILOT:-cluster/launch_real_pilot.sh}"
REF="${PILOT_REF:-cluster/wave2_engine.ref}"
W2="${PILOT_W2:-third_party/wave2-hivemind}"
W2PY="${PILOT_PY:-$W2/.venv/bin/python}"
case "$W2PY" in /*) ;; *) W2PY="$PWD/$W2PY" ;; esac   # run from inside $W2
RUNS_DIR="${FULL_RUNS:-runs/full}"
# heads + trainer modes, the KL NaN fix, the engine reading "wait", rl-loop --engine-wait-head, --selfplay-engine-args/--human-data
COMBINED_NEED="474a4ea:--train-heads/--wait-head 625f97f:KL-anchor-NaN-fix 1c0cfde:engine-wait-output 5edc683:--engine-wait-head 366ad78:--selfplay-engine-args/--human-data"

for v in CAP_CANCEL_RUNNING THINK_TIMING ANCHOR_READS SELFPLAY_WITH_THINK; do
  case "${!v}" in 0|1) ;; *) echo "$v is 0 or 1" >&2; exit 1 ;; esac
done
for v in GAMES_PER_ITER GPU_HOURS CHAIN ANCHOR_EVERY ANCHOR_GAMES; do
  case "${!v}" in ''|*[!0-9]*) echo "$v must be a whole number" >&2; exit 1 ;; esac
done
case "$EQUAL_FLOOR" in abs) EQUAL_FLOOR="" ;; relative|relative:[0-9]*) ;; *) echo "EQUAL_FLOOR is relative[:M] or abs" >&2; exit 1 ;; esac
for v in GATE2_PROMOTE_Z KL_ANCHOR HUMAN_WEIGHT; do
  case "${!v}" in 0) ;; *[!0-9.]*|.|'') echo "$v is a number >= 0" >&2; exit 1 ;; esac
done
if [ "$LONG" = 1 ]; then
  [ "$GPU_HOURS" -le 3600 ] || { echo "refused: GPU_HOURS $GPU_HOURS > 3600 even with LONG=1" >&2; exit 1; }
else
  [ "$GPU_HOURS" -le 150 ] || { echo "refused: GPU_HOURS $GPU_HOURS > 150 without LONG=1 (LONG=1 allows up to 3600)" >&2; exit 1; }
fi
[ -n "$KL_ANCHOR_MODEL" ] && [ "$KL_ANCHOR" = 0 ] && { echo "KL_ANCHOR_MODEL needs KL_ANCHOR > 0" >&2; exit 1; }
# rl-loop's default anchor path (artifacts/distill/twin-s-clock-it13/best.pt) is not what the distill wrote: use it13's .pt.
[ "$KL_ANCHOR" != 0 ] && [ -z "$KL_ANCHOR_MODEL" ] \
  && KL_ANCHOR_MODEL="$PWD/third_party/wave2-hivemind/artifacts/distill/twin-s-clock-it13/twin-s-clock-it13.pt"

# ------------------------------------------------------------------ optional features (EXTRA_ON)
feat_loop=""; feat_engine=""; feat_flags=()
for f in $EXTRA_ON; do
  case " $FEATURES " in *" $f "*) ;; *) echo "EXTRA_ON: unknown feature '$f' (one of: $FEATURES)" >&2; exit 1 ;; esac
done
for f in $FEATURES; do
  e="FEAT_${f}_ENGINE"; l="FEAT_${f}_LOOP"
  fl="${!e:-}${!l:-}"; [ "$f" = human_data ] && fl="--human-data --human-weight"
  for w in $fl; do case "$w" in --*) feat_flags+=("$w") ;; esac; done
  case " $EXTRA_ON " in *" $f "*) ;; *) continue ;; esac
  if [ "$f" = human_data ]; then
    [ -n "$HUMAN_DATA" ] || { echo "EXTRA_ON human_data needs HUMAN_DATA (FICS BPGN chunks, docs/time_strength_runs.md 7)" >&2; exit 1; }
    [ -e "$HUMAN_DATA" ] || { echo "refused: HUMAN_DATA $HUMAN_DATA does not exist" >&2; exit 1; }
    case "$HUMAN_DATA" in /*) ;; *) HUMAN_DATA="$PWD/$HUMAN_DATA" ;; esac
    feat_loop="$feat_loop --human-data $HUMAN_DATA --human-weight $HUMAN_WEIGHT"
  elif [ -n "${!e:-}" ]; then
    feat_engine="${feat_engine:+$feat_engine }${!e}"
  else
    feat_loop="$feat_loop ${!l}"
  fi
done
blocked=""
for f in $EXTRA_ON; do case " $THINK_BLOCKED " in *" $f "*) blocked="$blocked $f" ;; esac; done
if [ -n "$blocked" ] && [ "$SELFPLAY_WITH_THINK" != 1 ]; then
  echo "refused: EXTRA_ON$blocked: rl-loop refuses --selfplay-engine-args and --record-prior with --think-labels" \
       "(this run's think head; fork 771473d); SELFPLAY_WITH_THINK=1 once the fork allows it" >&2
  exit 1
fi
# What this run fixes, and the features' own flags, may not come back through EXTRA.
for a in $EXTRA; do
  w="${a%%=*}"
  case "$w" in --) continue ;; --*) ;; *) continue ;; esac
  for f in --train-heads --wait-head --engine-wait-head --think-labels --think-policy --think-weight --think-timing \
           --league-shares --league-past --league-fixed-k --league-fixed-model --kl-anchor-weight --kl-anchor-model \
           --search-balance --league --pace --gate2-promote-z --selfplay-engine-args --pass-anchor-weight \
           ${feat_flags[@]+"${feat_flags[@]}"}; do
    if [[ "$f" == "$w"* ]]; then  # the flag itself or an abbreviation argparse would resolve to it
      echo "refused: EXTRA sets $w ($f); the combined run fixes it (LEAGUE_SHARES, KL_ANCHOR, THINK_TIMING, EXTRA_ON)" >&2
      exit 1
    fi
  done
done

# ------------------------------------------------------------------ the shared build
BUILD_ID="${BUILD_ID:-}"
if [ -n "${BUILD_FROM:-}" ]; then
  [ -z "$BUILD_ID" ] || { echo "BUILD_FROM or BUILD_ID, not both" >&2; exit 1; }
  if [ "$DRY_RUN" = 1 ] && [ -n "${DRY_BUILD_LINE:-}" ]; then
    BUILD_ID=$(sed -n 's/^build: \([^ ]*\) .*/\1/p' <<<"$DRY_BUILD_LINE" | tail -1)
  else
    BUILD_ID=$(awk -F'\t' '$1 == "build" { id = $2 } END { print id }' "$RUNS_DIR/$BUILD_FROM/pilot_jobs.tsv" 2>/dev/null || true)
  fi
  [ -n "$BUILD_ID" ] || { echo "no build id from $BUILD_FROM ($RUNS_DIR/$BUILD_FROM/pilot_jobs.tsv)" >&2; exit 1; }
  echo "shared build: $BUILD_ID (from $BUILD_FROM)"
fi
[ -n "$BUILD_ID" ] && [ "$BUILD" = 1 ] && { echo "BUILD=1 builds again: with BUILD_ID/BUILD_FROM leave BUILD=0" >&2; exit 1; }
if [ "$DRY_RUN" != 1 ] && [ -z "$BUILD_ID" ] && [ "${NO_PULL:-0}" != 1 ] && [ -z "${PILOT_PULLED:-}" ] \
   && [ "${ALLOW_BUSY:-0}" != 1 ]; then
  names=$(squeue -h -u "$USER" -o "%j") || { echo "squeue failed" >&2; exit 1; }
  busy=$(grep -v -e "^$" <<<"$names" | sort -u | tr "\n" " " || true)
  if [ -n "$busy" ]; then
    echo "refused: jobs of yours are queued ($busy); the pull would move the code under them." >&2
    echo "  launch with BUILD_FROM=<RUN> (or BUILD_ID=<lb_ job>), or ALLOW_BUSY=1" >&2
    exit 1
  fi
  git fetch -q origin
  git checkout -q custom-engine
  git pull -q --ff-only
  PILOT_PULLED=1 exec bash "$0"
fi

# ------------------------------------------------------------------ pin
pin=$(tr -d '[:space:]' < "$REF")
if ! git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null && [ "$DRY_RUN" != 1 ]; then
  git -C "$W2" fetch -q fork talisman/wave2 2>/dev/null || git -C "$W2" fetch -q origin 2>/dev/null || true
fi
git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null \
  || { echo "the pin $pin ($REF) is not in $W2: git -C $W2 fetch fork talisman/wave2" >&2; exit 1; }
for need in $COMBINED_NEED; do
  if ! git -C "$W2" merge-base --is-ancestor "${need%%:*}" "$pin" 2>/dev/null; then
    echo "refused: the pin $pin ($REF) does not contain ${need%%:*} (${need#*:}); the combined run needs it" >&2
    exit 1
  fi
done
# rl-loop must list the flags of the features switched on (the pilot checks only its own switches).
want_loop=(--train-heads --wait-head --engine-wait-head --kl-anchor-weight --league-fixed-model)
for w in $feat_loop; do case "$w" in --*) want_loop+=("$w") ;; esac; done
[ -n "$feat_engine" ] && want_loop+=(--selfplay-engine-args)
if [ -x "$W2PY" ]; then
  help=$(cd "$W2" && "$W2PY" -m hivemind rl-loop --help 2>&1 || true)
  lacking=()
  for o in "${want_loop[@]}"; do grep -qF -- "$o" <<<"$help" || lacking+=("$o"); done
  if [ "${#lacking[@]}" -gt 0 ]; then
    echo "refused: rl-loop at $(git -C "$W2" rev-parse --short HEAD) lists no ${lacking[*]} (EXTRA_ON $EXTRA_ON)" >&2
    exit 1
  fi
  if [ -n "$blocked" ] && [ "$SELFPLAY_WITH_THINK" = 1 ] && grep -qF -- "--think-forward-extras" <<<"$help"; then
    feat_loop="$feat_loop --think-forward-extras"
  fi
else
  [ "$DRY_RUN" = 1 ] || { echo "$W2PY missing: cannot check rl-loop's flags" >&2; exit 1; }
  echo "DRY_RUN warning: $W2PY missing, rl-loop's flags not checked" >&2
fi

FIXED="${WIDE_ONNX:-$W2/engine/models/twin-s-clock-wide.onnx}"
case "$FIXED" in /*) ;; *) FIXED="$PWD/$FIXED" ;; esac
flags="--league-shares $LEAGUE_SHARES --league-fixed-model $FIXED --train-heads all --wait-head --engine-wait-head true"
[ "$THINK_TIMING" = 1 ] && flags="$flags --think-timing"
[ "$KL_ANCHOR" != 0 ] && flags="$flags --kl-anchor-weight $KL_ANCHOR"
[ -n "$KL_ANCHOR_MODEL" ] && flags="$flags --kl-anchor-model $KL_ANCHOR_MODEL"
[ "$GATE2_PROMOTE_Z" != 0 ] && flags="$flags --gate2-promote-z $GATE2_PROMOTE_Z"
[ -n "$feat_loop" ] && flags="$flags$feat_loop"
[ -n "$EXTRA" ] && flags="$flags $EXTRA"

echo "combined run $RUNS_DIR/$RUN: $ITERS iterations of $GAMES_PER_ITER games, WIDE=1, league shares $LEAGUE_SHARES" \
     "(self,past,fixed it13), --train-heads all, wait head trained and used, think labels + policy (timing" \
     "$THINK_TIMING), KL anchor $KL_ANCHOR, gate2 equal_first z $GATE2_PROMOTE_Z (real rules), cap $GPU_HOURS GPU-hours" \
     "(LONG $LONG), CHAIN $CHAIN${BUILD_ID:+, shared build $BUILD_ID}"
off=""
for f in $FEATURES; do case " $EXTRA_ON " in *" $f "*) ;; *) off="${off:+$off, }$f" ;; esac; done
echo "on: real rules, WIDE=1, pace, league, --train-heads all, wait head, think head, KL anchor $KL_ANCHOR${EXTRA_ON:+, EXTRA_ON $EXTRA_ON}${EXTRA:+, EXTRA $EXTRA}; off: ${off:-none}"
[ -n "$feat_engine" ] && echo "self-play engine args (SELFPLAY_ENGINE_ARGS, rl-loop --selfplay-engine-args): $feat_engine"
if [ "$ANCHOR_READS" = 1 ]; then
  echo "anchors: it$ANCHOR_EVERY, it$((2 * ANCHOR_EVERY)), ... $ANCHOR_GAMES games at 120 s vs stock upstream-it13, real rules;" \
       "stop rules on (3 reads not above the best: stop; > 0.06 below the best: stop, revert by hand)"
else
  echo "anchors: off (ANCHOR_READS=0); the P4 anchor stop rules are off with them"
fi
echo "cost: about 40 GPU-hours an iteration (league1's 31 with league and think labels, plus the wait/think check and" \
     "the anchors' ~11 GPU-h every $ANCHOR_EVERY iterations); $ITERS iterations ~ $((ITERS * 40)) GPU-h; the watchdog stops at $GPU_HOURS"
cr="on"; [ "$CAP_CANCEL_RUNNING" = 1 ] || cr="off (pending only)"
echo "watchdog: cap cancels running jobs $cr, equal floor ${EQUAL_FLOOR:-0.40 absolute}; gate2 promote z $GATE2_PROMOTE_Z" \
     "$([ "$GATE2_PROMOTE_Z" = 0 ] && echo "(d >= 0 promotes: a promotion is not evidence of a gain)")"
anchor_env=(ANCHORS= ANCHOR_STOP=0)
[ "$ANCHOR_READS" = 1 ] && anchor_env=(ANCHORS=upstream-it13 ANCHOR_EVERY="$ANCHOR_EVERY" ANCHOR_GAMES="$ANCHOR_GAMES"
                                       ANCHOR_PARTS=2 ANCHOR_RULES=real ANCHOR_STOP=1)
rc=0
env -u GATE2_PROMOTE_Z -u THINK_TIMING -u LEAGUE_SHARES -u BUILD_FROM -u DRY_BUILD_LINE -u KL_ANCHOR -u KL_ANCHOR_MODEL \
    -u EXTRA_ON -u HUMAN_DATA -u LONG \
  "${anchor_env[@]}" SELFPLAY_ENGINE_ARGS="$feat_engine" WAIT_PROBE=1 CAP_CANCEL_RUNNING="$CAP_CANCEL_RUNNING" \
  EQUAL_FLOOR="$EQUAL_FLOOR" RUN="$RUN" DRY_RUN="$DRY_RUN" BUILD="$BUILD" BUILD_ID="$BUILD_ID" WIDE=1 ITERS="$ITERS" \
  GAMES_PER_ITER="$GAMES_PER_ITER" GPU_HOURS="$GPU_HOURS" CHAIN="$CHAIN" PACE=1 LEAGUE=1 THINK=1 GATE2=1 \
  GATE2_RULE=equal_first EXTRA="$flags" NO_PULL=1 PILOT_PULLED=1 bash "$PILOT" || rc=$?
[ "$rc" = 0 ] || { echo "launch_real_pilot.sh failed ($rc)" >&2; exit "$rc"; }
echo "status (trend of the judged equal arm per iteration, the free arm beside it): python3 cluster/league_pilot_status.py $RUNS_DIR/$RUN"
[ "$ANCHOR_READS" = 1 ] && echo "anchor rules now: python3 cluster/anchor_stop_rule.py $RUNS_DIR/$RUN --verbose"
exit 0
