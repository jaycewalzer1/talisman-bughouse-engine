#!/bin/bash
# Queues strength1, time1, the combined long run combined1 and the real-rules rescore on PACE from ONE build, after
# the build checks passed (docs/time_strength_runs.md section 12.4):
#   python3 cluster/build_checks_status.py                       # every check PASS (feature_* lines aside)
#   DRY_RUN=1 bash cluster/queue_all_runs.sh                     # prints every launch and the budget check
#   bash cluster/queue_all_runs.sh                               # on PACE, from the repo root
# The build is the check round's bc_build (CHECKS_DIR, default the newest runs/build_checks/<stamp>), so nothing is
# rebuilt or pulled and the fork is not moved: each launcher gets BUILD_ID=<that job> (COMPLETED: no dependency).
# Refused unless `cluster/build_checks_status.py CHECKS_DIR --core` says PASS and the round's pin is the current pin.
# NO_CHECKS=1 skips that and builds instead (strength1 BUILD=1, the others BUILD_FROM=strength1, as
# cluster/queue_time_strength.sh), for when the checks cannot be run.
#   strength1  cluster/launch_strength_run.sh   GPU_HOURS S_HOURS (130), GATE2_PROMOTE_Z=1
#   time1      cluster/launch_time_run.sh       GPU_HOURS T_HOURS (130), GATE2_PROMOTE_Z=1
#   combined1  cluster/launch_combined_run.sh   LONG=1 GPU_HOURS C_HOURS (1000), ITERS C_ITERS (25),
#              EXTRA_ON C_EXTRA_ON (default none: name only features whose checks passed)
#   combinedvo cluster/launch_combined_run.sh   the combined run trained against the original: RUN=combinedvo,
#              LEAGUE_SHARES=0.05,0,0.95 (19 of 20 segments vs fixed it13; rl-loop keeps at least one self-play
#              segment), LONG=1 GPU_HOURS V_HOURS (C_HOURS), ITERS V_ITERS (C_ITERS), EXTRA_ON C_EXTRA_ON;
#              V_HOURS=0 leaves it out
#   rescore    cluster/launch_real_rescore.sh   (~21 GPU-h); a runs/rescore_real from the failed build 16313766 is
#              set aside first, as queue_time_strength.sh does
# Budget: the caps (S_HOURS + T_HOURS + C_HOURS + V_HOURS + 21) plus the 30 GPU-h final-match reserve must fit the spendable
# GPU-hours of `cluster/gpu_budget.py --split it13=0,fairy=0,reserve=30 --json` (BUDGET_SPENDABLE=N gives them
# instead, e.g. when pace-quota is down); refused otherwise. The checks' own ~37 GPU-h are already spent by then.
# Local checks only: QA_STRENGTH, QA_TIME, QA_COMBINED, QA_RESCORE (the launchers), CHECKS_REF.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DRY_RUN="${DRY_RUN:-0}"; NO_CHECKS="${NO_CHECKS:-0}"
for v in DRY_RUN NO_CHECKS; do case "${!v}" in 0|1) ;; *) echo "$v is 0 or 1" >&2; exit 1 ;; esac; done
S_HOURS="${S_HOURS:-130}"; T_HOURS="${T_HOURS:-130}"; C_HOURS="${C_HOURS:-1000}"; C_ITERS="${C_ITERS:-25}"
C_EXTRA_ON="${C_EXTRA_ON:-}"; RESCORE_HOURS=21; RESERVE=30
V_HOURS="${V_HOURS:-$C_HOURS}"; V_ITERS="${V_ITERS:-$C_ITERS}"
for v in S_HOURS T_HOURS C_HOURS C_ITERS V_HOURS V_ITERS; do case "${!v}" in ''|*[!0-9]*) echo "$v must be a whole number" >&2; exit 1 ;; esac; done
LS="${QA_STRENGTH:-cluster/launch_strength_run.sh}"; LT="${QA_TIME:-cluster/launch_time_run.sh}"
LC="${QA_COMBINED:-cluster/launch_combined_run.sh}"; LR="${QA_RESCORE:-cluster/launch_real_rescore.sh}"
REF="${CHECKS_REF:-cluster/wave2_engine.ref}"
pin=$(tr -d '[:space:]' < "$REF")

# ------------------------------------------------------------------ the checks
B=""
if [ "$NO_CHECKS" != 1 ]; then
  CHECKS_DIR="${CHECKS_DIR:-$( (ls -d runs/build_checks/*/ 2>/dev/null || true) | sort | tail -1)}"
  CHECKS_DIR="${CHECKS_DIR%/}"
  [ -n "$CHECKS_DIR" ] && [ -d "$CHECKS_DIR" ] \
    || { echo "refused: no build-check round (bash cluster/queue_build_checks.sh first, or NO_CHECKS=1)" >&2; exit 1; }
  if ! python3 cluster/build_checks_status.py "$CHECKS_DIR" --core; then
    echo "refused: the build checks in $CHECKS_DIR have not all passed (above); fix and re-check, or NO_CHECKS=1" >&2
    exit 1
  fi
  have=$(tr -d '[:space:]' < "$CHECKS_DIR/pin.txt" 2>/dev/null || true)
  [ "$have" = "$pin" ] || { echo "refused: $CHECKS_DIR checked the pin ${have:-?}, the pin is now $pin: check again" >&2; exit 1; }
  B=$(python3 cluster/build_checks_status.py "$CHECKS_DIR" --build-id)
  echo "checks: $CHECKS_DIR passed (pin $pin); shared build $B"
fi

# ------------------------------------------------------------------ budget
need=$((S_HOURS + T_HOURS + C_HOURS + V_HOURS + RESCORE_HOURS + RESERVE))
spend="${BUDGET_SPENDABLE:-}"
if [ -z "$spend" ]; then
  spend=$(python3 cluster/gpu_budget.py --split it13=0,fairy=0,reserve=$RESERVE --json 2>/dev/null \
            | python3 -c 'import json, sys; print(int(json.load(sys.stdin)["spendable"]))' 2>/dev/null || true)
fi
if [ -z "$spend" ]; then
  if [ "$DRY_RUN" = 1 ]; then echo "budget: not checked (gpu_budget.py gave nothing here; BUDGET_SPENDABLE=N to check)"
  else echo "refused: no spendable GPU-hours from cluster/gpu_budget.py (BUDGET_SPENDABLE=N overrides)" >&2; exit 1; fi
else
  echo "budget: caps $S_HOURS + $T_HOURS + $C_HOURS + $V_HOURS + rescore ~$RESCORE_HOURS + reserve $RESERVE = $need of $spend spendable GPU-hours"
  [ "$need" -le "$spend" ] || { echo "refused: $need GPU-hours needed, $spend spendable" >&2; exit 1; }
fi

# ------------------------------------------------------------------ the runs
if [ -d runs/rescore_real ] && [ ! -d runs/rescore_real.dead_build16313766 ] && [ "$DRY_RUN" != 1 ]; then
  mv runs/rescore_real runs/rescore_real.dead_build16313766
fi
log=$(mktemp)
if [ -n "$B" ]; then
  first=(BUILD_ID="$B"); rest=(BUILD_ID="$B")
else
  first=(BUILD=1)
  DRY_RUN="$DRY_RUN" BUILD=1 GATE2_PROMOTE_Z=1 GPU_HOURS="$S_HOURS" bash "$LS" 2>&1 | tee "$log"
  B=$(grep -o "build: [a-z]*[0-9]*" "$log" | head -1 | awk '{print $2}')
  [ -n "$B" ] || { echo "no build line from strength1" >&2; rm -f "$log"; exit 1; }
  rest=(BUILD_FROM=strength1); [ "$DRY_RUN" = 1 ] && rest+=(DRY_BUILD_LINE="build: $B (lb_strength1)")
  first=()
fi
[ "${#first[@]}" -gt 0 ] && env DRY_RUN="$DRY_RUN" GATE2_PROMOTE_Z=1 GPU_HOURS="$S_HOURS" "${first[@]}" bash "$LS"
env DRY_RUN="$DRY_RUN" GATE2_PROMOTE_Z=1 GPU_HOURS="$T_HOURS" "${rest[@]}" bash "$LT"
env DRY_RUN="$DRY_RUN" LONG=1 GPU_HOURS="$C_HOURS" ITERS="$C_ITERS" EXTRA_ON="$C_EXTRA_ON" "${rest[@]}" bash "$LC"
[ "$V_HOURS" = 0 ] || env DRY_RUN="$DRY_RUN" LONG=1 RUN=combinedvo LEAGUE_SHARES=0.05,0,0.95 GPU_HOURS="$V_HOURS" \
  ITERS="$V_ITERS" EXTRA_ON="$C_EXTRA_ON" "${rest[@]}" bash "$LC"
dep=""
if [ "$DRY_RUN" = 1 ]; then dep="afterok:$B"
else
  st=$(sacct -n -X -j "$B" -o State 2>/dev/null | awk 'NF { print $1; exit }' || true)
  [ "$st" = COMPLETED ] || dep="afterok:$B"
fi
env DRY_RUN="$DRY_RUN" ${dep:+SBATCH_DEPENDENCY="$dep"} bash "$LR"
rm -f "$log"
[ "$DRY_RUN" = 1 ] || squeue -u "$USER" -o "%.10i %.24j %.8T %.10M %R"
echo "queued from build $B: strength1 ($S_HOURS), time1 ($T_HOURS), combined1 (LONG, $C_HOURS, $C_ITERS iterations" \
     "${C_EXTRA_ON:+, EXTRA_ON $C_EXTRA_ON})$([ "$V_HOURS" = 0 ] || echo ", combinedvo vs the original ($V_HOURS, $V_ITERS iterations)"), rescore (~$RESCORE_HOURS)"
