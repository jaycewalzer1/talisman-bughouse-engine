#!/bin/bash
# The strength-only run strength1 (docs/time_strength_runs.md section 11) on PACE from the repo root:
#   DRY_RUN=1 BUILD=1 bash cluster/launch_strength_run.sh   # prints every sbatch line and the status command
#   BUILD=1 bash cluster/launch_strength_run.sh             # first launch after a pin bump: build, then the run
#   BUILD_FROM=time1 bash cluster/launch_strength_run.sh    # second launch: wait on time1's build (or BUILD_ID=<id>)
# It learns move choice and evaluation only, against stock upstream it13 under real bughouse rules
# (docs/real_rules.md). A thin wrapper of cluster/launch_real_pilot.sh with:
#   RUN strength1, WIDE=1 (it13 widened), ITERS=3, GAMES_PER_ITER=10000, WORKERS=3, SEGMENT_GAMES=500, CHAIN=2 (2 iterations a job),
#   GPU_HOURS=130 (the watchdog's cap; strength1 + time1 at their defaults = 260 < 300; more than 150 is refused)
#   CAP_CANCEL_RUNNING=1 (default here): at the cap the watchdog cancels running jobs too (workers, main job, gate2
#     arms), so the two runs cannot spend past 260 by more than one 30-minute poll (0 = pending jobs only, as before)
#   EQUAL_FLOOR=relative (default here): the watchdog's equal-arm floor is min(0.40, start - 0.10), start = it1's
#     incumbent equal score, not the absolute 0.40 (the real-rules incumbent may score under 0.40 vs stock it13);
#     EQUAL_FLOOR=abs keeps 0.40
#   GATE2_PROMOTE_Z=Z (default 0 = rl-loop's default: promote on d >= 0, so a no-effect candidate promotes about
#     half the time): passes --gate2-promote-z Z (e.g. 1.0 or 1.645: d - Z SE >= 0)
#   PACE=1 (--pace), LEAGUE=1 (--league) with --league-shares 0.5,0,0.5: half the self-play segments are against the
#     fixed opponent (--league-fixed-model: it13 widened, WIDE_ONNX, the same file as the incumbent; the lineage's
#     it0 is narrow it13, which the engine refuses opposite a wide learner) at the default k list 80,110,160,250,400 (cycled, PFSP
#     weights), half self against self; past generators get no share. Known gap: that it13 plays inside our engine,
#     not upstream's; only the gate2 arms are scored against stock upstream it13.
#   THINK=0 (no think labels, no think policy), no wait head (--engine-wait-head stays false)
#   --train-heads strength: trunk, policy, value (and arrivals) train; the policy loss is over non-pass actions only
#     (the pass-vs-move split is not learned); the wait and think_gain heads, if any, are frozen
#   PASS_ANCHOR=W (default 1): --pass-anchor-weight W, a binary KL holding each board's P(pass) at the iteration's
#     generator (the non-pass loss alone lets it drift: the pass is plane 0 of the shared policy conv; audit
#     2026-11-29 measured +36% board-A P(pass) after 8 smoke steps); 0 = off. MASS_WEIGHT=1 (default):
#     --non-pass-mass-weight, each policy row weighted by its target's non-pass share; 0 = off
#   --gate2 --gate2-rule equal_first --gate2-game-rules real: the equal arm (k110 vs upstream-it13, 200 pairs) is the
#     judged score; the free arm can only block
#   KL_ANCHOR=W (default 0 = off): --kl-anchor-weight W (KL to it13's policy, non-pass actions); KL_ANCHOR_MODEL=PATH
#     passes --kl-anchor-model (default with KL_ANCHOR > 0: the distill.s twin-s-clock-it13.pt).
# Strength-plan items OFF here (all built behind flags; the run stays attributable): playout cap (rank 2) and forced
# playouts (9) (rl-loop --selfplay-engine-args '--deep-fraction F ...' / '--forced-playouts-k 2 ...'), KL anchor
# (unless KL_ANCHOR), search options (4, 11, 12), q blend (5), surprise weighting (6), opponent-reply head (7), human
# data (10: rl-loop --human-data DIR --human-weight W). EXTRA adds rl-loop flags (e.g. --surprise-weight 0.5) for an
# ablation under another RUN; it may not set what this run fixes.
# One checkout, two runs (strength1 and time1 at the same time): the first launch pulls and BUILD=1 builds (refused
# while any job of yours is queued: the pull and the checkout move would change the code under it; ALLOW_BUSY=1
# overrides); the second takes BUILD_ID=<that lb_ job> or BUILD_FROM=<that RUN> (reads RUN_ROOT/pilot_jobs.tsv, or
# a dry run's "build:" line from DRY_BUILD_LINE), which never pulls or moves the checkout (launch_real_pilot.sh
# BUILD_ID). Preflight: the pin (cluster/wave2_engine.ref) must contain the commits this run needs (STRENGTH_NEED).
# Status (the per-iteration trend of the equal arm): python3 cluster/league_pilot_status.py runs/full/<RUN>
# Local checks only: STRENGTH_PILOT (the wrapped launcher), PILOT_REF, PILOT_W2 (as launch_real_pilot.sh).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
RUN="${RUN:-strength1}"
DRY_RUN="${DRY_RUN:-0}"; BUILD="${BUILD:-0}"
ITERS="${ITERS:-3}"; GAMES_PER_ITER="${GAMES_PER_ITER:-10000}"; GPU_HOURS="${GPU_HOURS:-130}"; CHAIN="${CHAIN:-2}"
LEAGUE_SHARES="${LEAGUE_SHARES:-0.5,0,0.5}"
KL_ANCHOR="${KL_ANCHOR:-0}"; KL_ANCHOR_MODEL="${KL_ANCHOR_MODEL:-}"
PASS_ANCHOR="${PASS_ANCHOR:-1}"; MASS_WEIGHT="${MASS_WEIGHT:-1}"
EXTRA="${EXTRA:-}"
CAP_CANCEL_RUNNING="${CAP_CANCEL_RUNNING:-1}"; EQUAL_FLOOR="${EQUAL_FLOOR:-relative}"; GATE2_PROMOTE_Z="${GATE2_PROMOTE_Z:-0}"
PILOT="${STRENGTH_PILOT:-cluster/launch_real_pilot.sh}"
REF="${PILOT_REF:-cluster/wave2_engine.ref}"
W2="${PILOT_W2:-third_party/wave2-hivemind}"
RUNS_DIR="${FULL_RUNS:-runs/full}"
# heads + trainer modes, the KL NaN fix, the pass anchor and mass weighting
STRENGTH_NEED="474a4ea:--train-heads 625f97f:KL-anchor-NaN-fix 366ad78:--pass-anchor-weight"

for v in DRY_RUN BUILD CAP_CANCEL_RUNNING MASS_WEIGHT; do case "${!v}" in 0|1) ;; *) echo "$v is 0 or 1" >&2; exit 1 ;; esac; done
for v in ITERS GAMES_PER_ITER GPU_HOURS CHAIN; do
  case "${!v}" in ''|*[!0-9]*) echo "$v must be a whole number" >&2; exit 1 ;; esac
done
case "$EQUAL_FLOOR" in abs) EQUAL_FLOOR="" ;; relative|relative:[0-9]*) ;; *) echo "EQUAL_FLOOR is relative[:M] or abs" >&2; exit 1 ;; esac
case "$GATE2_PROMOTE_Z" in 0) ;; *[!0-9.]*|.|'') echo "GATE2_PROMOTE_Z is a number >= 0" >&2; exit 1 ;; esac
[ "$GPU_HOURS" -le 150 ] || { echo "refused: GPU_HOURS $GPU_HOURS > 150 (strength1 + time1 must stay under 300)" >&2; exit 1; }
case "$KL_ANCHOR" in 0) ;; *[!0-9.]*|.|'') echo "KL_ANCHOR is a weight >= 0" >&2; exit 1 ;; esac
case "$PASS_ANCHOR" in 0) ;; *[!0-9.]*|.|'') echo "PASS_ANCHOR is a weight >= 0" >&2; exit 1 ;; esac
[ -n "$KL_ANCHOR_MODEL" ] && [ "$KL_ANCHOR" = 0 ] && { echo "KL_ANCHOR_MODEL needs KL_ANCHOR > 0" >&2; exit 1; }
# rl-loop's default anchor path (artifacts/distill/twin-s-clock-it13/best.pt) is not what the distill wrote: use it13's .pt.
[ "$KL_ANCHOR" != 0 ] && [ -z "$KL_ANCHOR_MODEL" ] \
  && KL_ANCHOR_MODEL="$PWD/third_party/wave2-hivemind/artifacts/distill/twin-s-clock-it13/twin-s-clock-it13.pt"
# What this run fixes may not come back through EXTRA (the pilot refuses the rule switches itself).
for a in $EXTRA; do
  w="${a%%=*}"
  case "$w" in --) continue ;; --*) ;; *) continue ;; esac
  for f in --train-heads --wait-head --wait-weight --engine-wait-head --think-labels --think-policy --think-weight \
           --think-timing --league-shares --league-past --league-fixed-k --league-fixed-model --kl-anchor-weight \
           --kl-anchor-model --search-balance --league --pace --gate2-promote-z --pass-anchor-weight \
           --pass-anchor-model --non-pass-mass-weight; do
    if [[ "$f" == "$w"* ]]; then  # the flag itself or an abbreviation argparse would resolve to it
      echo "refused: EXTRA sets $w ($f); strength1 fixes it (LEAGUE_SHARES, KL_ANCHOR, KL_ANCHOR_MODEL, PASS_ANCHOR, MASS_WEIGHT)" >&2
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
for need in $STRENGTH_NEED; do
  if ! git -C "$W2" merge-base --is-ancestor "${need%%:*}" "$pin" 2>/dev/null; then
    echo "refused: the pin $pin ($REF) does not contain ${need%%:*} (${need#*:}); strength1 needs it" >&2
    exit 1
  fi
done

# The fixed opponent: it13 widened (the incumbent's file), not the lineage's it0 (narrow it13): the engine refuses a
# league opponent whose inputs differ from the learner's ("must match the learner's inputs (wide or not)").
FIXED="${WIDE_ONNX:-$W2/engine/models/twin-s-clock-wide.onnx}"
case "$FIXED" in /*) ;; *) FIXED="$PWD/$FIXED" ;; esac
flags="--league-shares $LEAGUE_SHARES --league-fixed-model $FIXED --train-heads strength"
[ "$PASS_ANCHOR" != 0 ] && flags="$flags --pass-anchor-weight $PASS_ANCHOR"
[ "$MASS_WEIGHT" = 1 ] && flags="$flags --non-pass-mass-weight"
[ "$KL_ANCHOR" != 0 ] && flags="$flags --kl-anchor-weight $KL_ANCHOR"
[ -n "$KL_ANCHOR_MODEL" ] && flags="$flags --kl-anchor-model $KL_ANCHOR_MODEL"
[ "$GATE2_PROMOTE_Z" != 0 ] && flags="$flags --gate2-promote-z $GATE2_PROMOTE_Z"
[ -n "$EXTRA" ] && flags="$flags $EXTRA"
echo "strength1 run $RUNS_DIR/$RUN: $ITERS iterations of $GAMES_PER_ITER games, WIDE=1, league shares $LEAGUE_SHARES" \
     "(self,past,fixed it13), --train-heads strength, KL anchor ${KL_ANCHOR}, gate2 equal_first (real rules)," \
     "cap $GPU_HOURS GPU-hours${BUILD_ID:+, shared build $BUILD_ID}"
on="real rules, WIDE=1, pace, league (half vs fixed it13), --train-heads strength"
[ "$PASS_ANCHOR" != 0 ] && on="$on, pass anchor $PASS_ANCHOR (P(pass) held at the generator's)"
[ "$MASS_WEIGHT" = 1 ] && on="$on, policy rows weighted by non-pass share"
[ "$KL_ANCHOR" != 0 ] && on="$on, KL anchor $KL_ANCHOR"
[ -n "$EXTRA" ] && on="$on, EXTRA $EXTRA"
echo "on: $on; off: playout cap, search options, q blend, surprise, opp-reply head, forced playouts, human data," \
     "think policy, wait head"
echo "cost: about 35 GPU-hours an iteration at league1's measured rate (62.8 GPU-h for 2 iterations with league and" \
     "think labels), plus the incumbent's arms (~11) once: ~115 for 3 iterations; real-rules self-play speed under" \
     "pace is not measured on PACE yet, so the watchdog stops the run at $GPU_HOURS"

cr="on"; [ "$CAP_CANCEL_RUNNING" = 1 ] || cr="off (pending only)"
echo "watchdog: cap cancels running jobs $cr," \
     "equal floor ${EQUAL_FLOOR:-0.40 absolute}; gate2 promote z $GATE2_PROMOTE_Z" \
     "$([ "$GATE2_PROMOTE_Z" = 0 ] && echo "(d >= 0 promotes: a promotion is not evidence of a gain)")"
rc=0
env -u GATE2_PROMOTE_Z -u PASS_ANCHOR -u MASS_WEIGHT -u KL_ANCHOR -u KL_ANCHOR_MODEL -u LEAGUE_SHARES -u BUILD_FROM -u DRY_BUILD_LINE \
  CAP_CANCEL_RUNNING="$CAP_CANCEL_RUNNING" EQUAL_FLOOR="$EQUAL_FLOOR" RUN="$RUN" DRY_RUN="$DRY_RUN" BUILD="$BUILD" BUILD_ID="$BUILD_ID" WIDE=1 ITERS="$ITERS" \
  GAMES_PER_ITER="$GAMES_PER_ITER" GPU_HOURS="$GPU_HOURS" CHAIN="$CHAIN" PACE=1 LEAGUE=1 THINK=0 GATE2=1 \
  GATE2_RULE=equal_first EXTRA="$flags" NO_PULL=1 PILOT_PULLED=1 bash "$PILOT" || rc=$?
[ "$rc" = 0 ] || { echo "launch_real_pilot.sh failed ($rc)" >&2; exit "$rc"; }
echo "status (trend of the judged equal arm per iteration): python3 cluster/league_pilot_status.py $RUNS_DIR/$RUN"
