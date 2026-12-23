#!/bin/bash
# Periodic watcher (polled every 15 min by v9_git_sync on PACE) that:
#   1. Detects newly completed campaign stages, EVERY RL iteration, 120s anchor reads,
#      Phase 2 completion, Stage 3 After launch, and Stage 3 FINAL After + Theory completion.
#   2. Regenerates README.md + results/v9/* and commits + pushes to GitHub at each interval.
#   3. Immediately pushes any local `paper(auto):` commits recorded on compute nodes.
set -euo pipefail

export PATH="/usr/local/bin:/usr/bin:/bin:$HOME/.local/bin:$PATH"
REPO_DIR="${1:-$HOME/ps-bughouse-0/talisman-bughouse-engine}"
cd "$REPO_DIR"
[ -e "runs/campaign_v9/MAINTENANCE" ] && exit 0

BENCH_TAG="${BENCH_TAG:-v9}"
P1_RUN="${P1_RUN:-v9_p1}"
P2_RUN="${P2_RUN:-v9_p2}"
BRANCH="${GIT_SYNC_BRANCH:-custom-engine}"
STATE_FILE="runs/campaign_${BENCH_TAG}/git_milestones_pushed.txt"
LOG_FILE="runs/campaign_${BENCH_TAG}/git_autosync.log"
mkdir -p "runs/campaign_${BENCH_TAG}"
touch "$STATE_FILE"

seen() { grep -Fxq "$1" "$STATE_FILE" 2>/dev/null; }
mark() { echo "$1" >> "$STATE_FILE"; }

count_done_iters() {
  local rdir="runs/full/$1/runs"
  [ -d "$rdir" ] || { echo 0; return; }
  find "$rdir" -maxdepth 3 -name iteration.done 2>/dev/null | wc -l | tr -d ' '
}

jobs_still_queued() {
  local jfile="$1" out ids
  [ -s "$jfile" ] || return 1
  command -v squeue >/dev/null 2>&1 || return 1
  ids=$(paste -sd, "$jfile")
  # Treat transient squeue failure (non-zero exit) as still queued so we never fire completion early.
  out=$(squeue -h -j "$ids" 2>/dev/null) || return 0
  [ -n "$out" ]
}

TRIGGER_MSG=""
TRIGGER_KEY=""

# 1. Stage 0 Before benchmark finished
if ! seen "stage0_before_done"; then
  if [ -f "runs/bench_${BENCH_TAG}/bughouse_theory_playbook.json" ] || \
     { [ -s "runs/bench_${BENCH_TAG}/before_jobs.txt" ] && ! jobs_still_queued "runs/bench_${BENCH_TAG}/before_jobs.txt"; }; then
    TRIGGER_KEY="stage0_before_done"
    TRIGGER_MSG="Stage 0 complete: 120s Before benchmark + Bughouse Theory plugged into README"
  fi
fi

# 2. Stage 1 (Phase 1) iteration milestones & completion
p1_it=$(count_done_iters "$P1_RUN")
for m in 1 5 10 15 20 25 30 32 40 50 60; do
  if [ "$p1_it" -ge "$m" ] && ! seen "p1_it_${m}"; then
    TRIGGER_KEY="p1_it_${m}"
    TRIGGER_MSG="Stage 1 milestone: Phase 1 (${P1_RUN}) reached it${p1_it} ($((p1_it * 50000)) games)"
  fi
done
if [ -f "runs/full/${P1_RUN}/STOP_WORKERS" ] && ! seen "stage1_p1_stopped"; then
  TRIGGER_KEY="stage1_p1_stopped"
  TRIGGER_MSG="Stage 1 complete: Phase 1 (${P1_RUN}) finished at it${p1_it}"
fi

# 3. Stage 1 -> Stage 2 Overlapped Handoff
if [ -f "runs/campaign_${BENCH_TAG}/p2_launched.done" ] && ! seen "stage1_to_2_handoff"; then
  TRIGGER_KEY="stage1_to_2_handoff"
  TRIGGER_MSG="Stage 1->2 overlapped handoff: Phase 2 (${P2_RUN}) launched from Phase 1 snapshot"
fi

# 4. Stage 2 (Phase 2) EVERY completed iteration, 120s anchor reads, & completion
p2_it=$(count_done_iters "$P2_RUN")
if [ "$p2_it" -ge 1 ] && ! seen "p2_it_${p2_it}"; then
  TRIGGER_KEY="p2_it_${p2_it}"
  TRIGGER_MSG="Stage 2 progress: Phase 2 (${P2_RUN}) completed it${p2_it} ($((p2_it * 50000)) equal-pace games)"
fi
if [ -d "runs/full/${P2_RUN}/anchors" ]; then
  for sfile in "runs/full/${P2_RUN}/anchors"/it*/upstream-it13/summary.json; do
    [ -f "$sfile" ] || continue
    ait=$(basename "$(dirname "$(dirname "$sfile")")")
    if ! seen "p2_anchor_${ait}"; then
      TRIGGER_KEY="p2_anchor_${ait}"
      TRIGGER_MSG="Stage 2 120s anchor: Phase 2 (${P2_RUN}) ${ait} vs upstream-it13 complete"
    fi
  done
fi
p2_max=$(sed -n 's/.*  iters \([0-9]*\).*/\1/p' "runs/full/${P2_RUN}/launch_settings.txt" 2>/dev/null | head -1)
p2_max="${p2_max:-35}"
if { [ -f "runs/full/${P2_RUN}/STOP_WORKERS" ] || [ "$p2_it" -ge "$p2_max" ]; } && [ "$p2_it" -ge 1 ] && ! seen "stage2_p2_stopped"; then
  TRIGGER_KEY="stage2_p2_stopped"
  TRIGGER_MSG="Stage 2 complete: Phase 2 (${P2_RUN}) finished at it${p2_it}"
fi

# 5. Stage 3 After Benchmark queued
if [ -f "runs/campaign_${BENCH_TAG}/after_bench.done" ] && ! seen "stage3_after_queued"; then
  TRIGGER_KEY="stage3_after_queued"
  TRIGGER_MSG="Stage 3 launched: Phase 1 & Phase 2 complete, 120s Equal-Pace After benchmark suite running"
fi

# 6. Stage 3 FINAL After Benchmark + Theory completed
# Require before_vs_after_report.json written by bv9_report AND confirm via healthy squeue that bv9_report has exited.
if ! seen "stage3_final_done"; then
  if [ -f "runs/bench_${BENCH_TAG}/before_vs_after_report.json" ]; then
    if qnames=$(squeue -u "${USER:-$(id -un)}" -h -o '%j' 2>/dev/null); then
      if ! grep -qx 'bv9_report' <<<"$qnames"; then
        TRIGGER_KEY="stage3_final_done"
        TRIGGER_MSG="Stage 3 FINAL: complete 120s Before-vs-After + Bughouse Theory research paper results"
      fi
    fi
  fi
fi

if [ -n "$TRIGGER_KEY" ]; then
  {
    echo "[$(date -Is)] Milestone triggered: $TRIGGER_KEY -> $TRIGGER_MSG"
    BENCH_TAG="$BENCH_TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" bash cluster/sync_paper_and_push.sh "$TRIGGER_MSG"
  } >> "$LOG_FILE" 2>&1 && mark "$TRIGGER_KEY"
  exit 0
fi

# Even if no new milestone fired, push any unpushed local commits created on compute nodes
ahead=$(git rev-list --count "origin/${BRANCH}..HEAD" 2>/dev/null || echo 0)
if [ "$ahead" -gt 0 ]; then
  {
    echo "[$(date -Is)] Pushing $ahead compute-node commit(s) to origin/$BRANCH..."
    BENCH_TAG="$BENCH_TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" bash cluster/sync_paper_and_push.sh "push stage results from PACE"
  } >> "$LOG_FILE" 2>&1
fi
