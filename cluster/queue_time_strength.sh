#!/bin/bash
# Queues the two small runs (strength1, time1) and the real-rules rescore on PACE from one checkout and one build:
#   bash cluster/queue_time_strength.sh             # on PACE, from the repo root, with no job of yours queued
#   DRY_RUN=1 bash cluster/queue_time_strength.sh   # prints every sbatch line, submits nothing
# 1. strength1 BUILD=1 (pulls, moves the fork to the pin, submits lb_strength1, then its chain);
# 2. time1 BUILD_FROM=strength1 (waits on that build, never moves the checkout);
# 3. the rescore (cluster/launch_real_rescore.sh, no BUILD) with its matches after the same build.
# Both runs use GATE2_PROMOTE_Z=1 (d - 1 SE >= 0 promotes; at 0 a no-effect candidate promotes about half the time).
# A rescore dir from the failed build 16313766 lacks rules_rev and is set aside first.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DRY_RUN="${DRY_RUN:-0}"
Z="${GATE2_PROMOTE_Z:-1}"
if [ -d runs/rescore_real ] && [ ! -d runs/rescore_real.dead_build16313766 ] && [ "$DRY_RUN" != 1 ]; then
  mv runs/rescore_real runs/rescore_real.dead_build16313766
fi
log=$(mktemp)
DRY_RUN="$DRY_RUN" BUILD=1 GATE2_PROMOTE_Z="$Z" bash cluster/launch_strength_run.sh 2>&1 | tee "$log"
build=$(grep -o "build: [a-z]*[0-9]*" "$log" | head -1 | awk '{print $2}')
[ -n "$build" ] || { echo "no build line from strength1" >&2; exit 1; }
if [ "$DRY_RUN" = 1 ]; then
  DRY_RUN=1 GATE2_PROMOTE_Z="$Z" DRY_BUILD_LINE="build: $build (lb_strength1)" BUILD_FROM=strength1 bash cluster/launch_time_run.sh
  DRY_RUN=1 SBATCH_DEPENDENCY="afterok:$build" bash cluster/launch_real_rescore.sh
else
  GATE2_PROMOTE_Z="$Z" BUILD_FROM=strength1 bash cluster/launch_time_run.sh
  SBATCH_DEPENDENCY="afterok:$build" bash cluster/launch_real_rescore.sh
  squeue -u "$USER" -o "%.10i %.24j %.8T %.10M %R"
fi
rm -f "$log"
