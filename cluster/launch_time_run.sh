#!/bin/bash
# The time-only run time1 (docs/time_strength_runs.md section 11) on PACE from the repo root:
#   DRY_RUN=1 BUILD=1 bash cluster/launch_time_run.sh       # prints every sbatch line and the status command
#   BUILD=1 bash cluster/launch_time_run.sh                 # first launch after a pin bump: build, then the run
#   BUILD_FROM=strength1 bash cluster/launch_time_run.sh    # second launch: wait on strength1's build (or BUILD_ID=<id>)
# It learns when to wait and how long to think only, against stock upstream it13 under real bughouse rules
# (docs/real_rules.md; any seat may wait at any time). A thin wrapper of cluster/launch_real_pilot.sh with:
#   RUN time1, WIDE=1 (it13 widened), ITERS=3, GAMES_PER_ITER=10000, WORKERS=3, SEGMENT_GAMES=500, CHAIN=2 (2 iterations a job),
#   GPU_HOURS=130 (the watchdog's cap; strength1 + time1 at their defaults = 260 < 300; more than 150 is refused)
#   LONG=1: the large time-only run (RUN timelong1, ITERS 25, GPU_HOURS 1000, up to 3600, CHAIN ITERS/2 + 1)
#   PACE=1 (--pace), LEAGUE=1 (--league) with --league-shares 0.5,0,0.5: half the self-play segments are against the
#     fixed opponent (--league-fixed-model: it13 widened, WIDE_ONNX, the same file as the incumbent; the lineage's
#     it0 is narrow it13, which the engine refuses opposite a wide learner) at the default k list 80,110,160,250,400 (cycled, PFSP
#     weights), half self against self; past generators get no share. Known gap: that it13 plays inside our engine,
#     not upstream's; only the gate2 arms are scored against stock upstream it13.
#   THINK=1: --think-labels --think-policy --think-weight 0.1 (as league1) and the think check tg_<RUN> first;
#     THINK_TIMING=1 (default) adds --think-timing (the think_gain head also reads the timing planes, zero start)
#   --train-heads time --wait-head: trunk, policy and value frozen (BatchNorm statistics too); only the new wait
#     head (per board P(wait), the pass share of the search prior; zero start = no change) and the think_gain head
#     train
#   --engine-wait-head true: the engine adds the network's "wait" output to the pass logits in self-play, validation,
#     the think labels' reanalyse and the gate's contender (both arms, UCI UseWaitHead); it13 and the iteration-1
#     generator have no such output and play as before. The 100 ms tournament match cannot (no such option there).
#   --gate2 --gate2-rule time_first --gate2-game-rules real: the free arm (our time policy, k160 + think head vs
#     upstream-it13 k110) is the judged score; the equal arm must be complete and not drop
#   CAP_CANCEL_RUNNING, EQUAL_FLOOR, GATE2_PROMOTE_Z: as cluster/launch_strength_run.sh (defaults 1, relative, 0)
#   the think check tg_<RUN> runs with WAIT_PROBE=1: the wait head on the TensorRT engine (cluster/think_gain_check.sbatch:
#     zero wait = it13, a random wait probe vs ONNX Runtime, UseWaitHead applies it) before any iteration starts
# Strength-plan items are all off here (they change the trunk or the search, which this run must not).
# One checkout, two runs (time1 and strength1 at the same time): the first launch pulls and BUILD=1 builds (refused
# while any job of yours is queued: the pull and the checkout move would change the code under it; ALLOW_BUSY=1
# overrides); the second takes BUILD_ID=<that lb_ job> or BUILD_FROM=<that RUN> (reads RUN_ROOT/pilot_jobs.tsv, or
# a dry run's "build:" line from DRY_BUILD_LINE), which never pulls or moves the checkout (launch_real_pilot.sh
# BUILD_ID). Preflight: the pin (cluster/wave2_engine.ref) must contain the commits this run needs (TIME_NEED).
# Status (the per-iteration trend of the free arm, the equal arm beside it): python3 cluster/league_pilot_status.py runs/full/<RUN>
# Local checks only: TIME_PILOT (the wrapped launcher), PILOT_REF, PILOT_W2 (as launch_real_pilot.sh).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DRY_RUN="${DRY_RUN:-0}"; BUILD="${BUILD:-0}"; LONG="${LONG:-0}"
case "$LONG" in 0|1) ;; *) echo "LONG is 0 or 1" >&2; exit 1 ;; esac
if [ "$LONG" = 1 ]; then
  RUN="${RUN:-timelong1}"; ITERS="${ITERS:-25}"; GPU_HOURS="${GPU_HOURS:-1000}"
  case "$ITERS" in ''|*[!0-9]*|0) echo "ITERS must be a positive whole number" >&2; exit 1 ;; esac
  CHAIN="${CHAIN:-$(( (ITERS + 1) / 2 + 1 ))}"
else
  RUN="${RUN:-time1}"; ITERS="${ITERS:-3}"; GPU_HOURS="${GPU_HOURS:-130}"; CHAIN="${CHAIN:-2}"
fi
GAMES_PER_ITER="${GAMES_PER_ITER:-10000}"
LEAGUE_SHARES="${LEAGUE_SHARES:-0.5,0,0.5}"
THINK_TIMING="${THINK_TIMING:-1}"
EXTRA="${EXTRA:-}"
CAP_CANCEL_RUNNING="${CAP_CANCEL_RUNNING:-1}"; EQUAL_FLOOR="${EQUAL_FLOOR:-relative}"; GATE2_PROMOTE_Z="${GATE2_PROMOTE_Z:-0}"
PILOT="${TIME_PILOT:-cluster/launch_real_pilot.sh}"
REF="${PILOT_REF:-cluster/wave2_engine.ref}"
W2="${PILOT_W2:-third_party/wave2-hivemind}"
RUNS_DIR="${FULL_RUNS:-runs/full}"
# heads + trainer modes, gate rule time_first, the engine reading "wait", rl-loop --engine-wait-head
TIME_NEED="474a4ea:--train-heads/--wait-head 4c82a8b:gate2-time_first 1c0cfde:engine-wait-output 5edc683:--engine-wait-head"

for v in DRY_RUN BUILD CAP_CANCEL_RUNNING THINK_TIMING; do case "${!v}" in 0|1) ;; *) echo "$v is 0 or 1" >&2; exit 1 ;; esac; done
for v in ITERS GAMES_PER_ITER GPU_HOURS CHAIN; do
  case "${!v}" in ''|*[!0-9]*) echo "$v must be a whole number" >&2; exit 1 ;; esac
done
case "$EQUAL_FLOOR" in abs) EQUAL_FLOOR="" ;; relative|relative:[0-9]*) ;; *) echo "EQUAL_FLOOR is relative[:M] or abs" >&2; exit 1 ;; esac
case "$GATE2_PROMOTE_Z" in 0) ;; *[!0-9.]*|.|'') echo "GATE2_PROMOTE_Z is a number >= 0" >&2; exit 1 ;; esac
if [ "$LONG" = 1 ]; then
  [ "$GPU_HOURS" -le 3600 ] || { echo "refused: GPU_HOURS $GPU_HOURS > 3600 even with LONG=1" >&2; exit 1; }
else
  [ "$GPU_HOURS" -le 150 ] || { echo "refused: GPU_HOURS $GPU_HOURS > 150 (strength1 + time1 must stay under 300; LONG=1 allows up to 3600)" >&2; exit 1; }
fi
# What this run fixes may not come back through EXTRA (the pilot refuses the rule switches itself).
for a in $EXTRA; do
  w="${a%%=*}"
  case "$w" in --) continue ;; --*) ;; *) continue ;; esac
  for f in --train-heads --wait-head --wait-weight --engine-wait-head --think-labels --think-policy --think-weight \
           --think-timing --league-shares --league-past --league-fixed-k --league-fixed-model --kl-anchor-weight \
           --kl-anchor-model --search-balance --league --pace --gate2-promote-z --surprise-weight --surprise-prior --opp-reply-head \
           --opp-reply-weight --search-q-blend --human-data --human-weight --selfplay-engine-args \
           --pass-anchor-weight --non-pass-mass-weight; do
    if [[ "$f" == "$w"* ]]; then  # the flag itself or an abbreviation argparse would resolve to it
      echo "refused: EXTRA sets $w ($f); time1 fixes it (LEAGUE_SHARES, THINK_TIMING; the trunk stays frozen)" >&2
      exit 1
    fi
  done
done

# ------------------------------------------------------------------ the shared build (second launch)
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
# The first launch pulls (here, then launch_real_pilot.sh never does) and BUILD=1 moves the fork checkout: never under queued jobs.
if [ "$DRY_RUN" != 1 ] && [ -z "$BUILD_ID" ] && [ "${NO_PULL:-0}" != 1 ] && [ -z "${PILOT_PULLED:-}" ] \
   && [ "${ALLOW_BUSY:-0}" != 1 ]; then
  names=$(squeue -h -u "$USER" -o "%j") || { echo "squeue failed" >&2; exit 1; }
  busy=$(grep -v -e "^$" <<<"$names" | sort -u | tr "\n" " " || true)
  if [ -n "$busy" ]; then
    echo "refused: jobs of yours are queued ($busy); the pull would move the code under them." >&2
    echo "  launch the second run with BUILD_FROM=<first RUN> (or BUILD_ID=<lb_ job>), or ALLOW_BUSY=1" >&2
    exit 1
  fi
  # The pull, then this script again from the pulled copy (bash reads a script as it runs).
  git fetch -q origin
  git checkout -q custom-engine
  git pull -q --ff-only
  PILOT_PULLED=1 exec bash "$0"
fi

# ------------------------------------------------------------------ pin
pin=$(tr -d '[:space:]' < "$REF")
# The fork is its own clone that the main-repo pull does not update: fetch the pin before checking its ancestry
# (as launch_real_pilot.sh does, which would only fetch after these checks).
if ! git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null && [ "$DRY_RUN" != 1 ]; then
  git -C "$W2" fetch -q fork talisman/wave2 2>/dev/null || git -C "$W2" fetch -q origin 2>/dev/null || true
fi
git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null \
  || { echo "the pin $pin ($REF) is not in $W2: git -C $W2 fetch fork talisman/wave2" >&2; exit 1; }
for need in $TIME_NEED; do
  if ! git -C "$W2" merge-base --is-ancestor "${need%%:*}" "$pin" 2>/dev/null; then
    echo "refused: the pin $pin ($REF) does not contain ${need%%:*} (${need#*:}); time1 needs it" >&2
    exit 1
  fi
done

# The fixed opponent: it13 widened (the incumbent's file), not the lineage's it0 (narrow it13): the engine refuses a
# league opponent whose inputs differ from the learner's ("must match the learner's inputs (wide or not)").
FIXED="${WIDE_ONNX:-$W2/engine/models/twin-s-clock-wide.onnx}"
case "$FIXED" in /*) ;; *) FIXED="$PWD/$FIXED" ;; esac
flags="--league-shares $LEAGUE_SHARES --league-fixed-model $FIXED --train-heads time --wait-head --engine-wait-head true"
[ "$THINK_TIMING" = 1 ] && flags="$flags --think-timing"
[ "$GATE2_PROMOTE_Z" != 0 ] && flags="$flags --gate2-promote-z $GATE2_PROMOTE_Z"
[ -n "$EXTRA" ] && flags="$flags $EXTRA"
echo "time1 run $RUNS_DIR/$RUN: $ITERS iterations of $GAMES_PER_ITER games, WIDE=1, league shares $LEAGUE_SHARES" \
     "(self,past,fixed it13), --train-heads time --wait-head (engine UseWaitHead on), think labels + policy" \
     "(timing $THINK_TIMING), gate2 time_first (real rules), cap $GPU_HOURS GPU-hours${BUILD_ID:+, shared build $BUILD_ID}"
echo "on: real rules, WIDE=1, pace, league (half vs fixed it13), wait head (trained and used), think head" \
     "$([ "$THINK_TIMING" = 1 ] && echo "with timing inputs")${EXTRA:+, EXTRA $EXTRA}; off: every strength-plan item"
echo "cost: about 35 GPU-hours an iteration at league1's measured rate (62.8 GPU-h for 2 iterations with league and" \
     "think labels), plus the incumbent's arms (~11) once: ~115 for 3 iterations; real-rules self-play speed under" \
     "pace is not measured on PACE yet, so the watchdog stops the run at $GPU_HOURS"

cr="on"; [ "$CAP_CANCEL_RUNNING" = 1 ] || cr="off (pending only)"
echo "watchdog: cap cancels running jobs $cr," \
     "equal floor ${EQUAL_FLOOR:-0.40 absolute}; gate2 promote z $GATE2_PROMOTE_Z" \
     "$([ "$GATE2_PROMOTE_Z" = 0 ] && echo "(d >= 0 promotes: a promotion is not evidence of a gain)")"
rc=0
env -u GATE2_PROMOTE_Z -u THINK_TIMING -u LEAGUE_SHARES -u BUILD_FROM -u DRY_BUILD_LINE -u LONG \
  WAIT_PROBE=1 CAP_CANCEL_RUNNING="$CAP_CANCEL_RUNNING" EQUAL_FLOOR="$EQUAL_FLOOR" RUN="$RUN" DRY_RUN="$DRY_RUN" BUILD="$BUILD" BUILD_ID="$BUILD_ID" WIDE=1 ITERS="$ITERS" \
  GAMES_PER_ITER="$GAMES_PER_ITER" GPU_HOURS="$GPU_HOURS" CHAIN="$CHAIN" PACE=1 LEAGUE=1 THINK=1 GATE2=1 \
  GATE2_RULE=time_first EXTRA="$flags" NO_PULL=1 PILOT_PULLED=1 bash "$PILOT" || rc=$?
[ "$rc" = 0 ] || { echo "launch_real_pilot.sh failed ($rc)" >&2; exit "$rc"; }
echo "status (trend of the judged free arm per iteration, the equal arm beside it): python3 cluster/league_pilot_status.py $RUNS_DIR/$RUN"
