#!/bin/bash
#SBATCH -J v9_git_sync
#SBATCH -A paceship-bughouse
#SBATCH -q inferno
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=2G
#SBATCH -t 24:00:00
#
# Zero-GPU self-resubmitting Slurm watcher (replaces crontab, which is disabled on PACE login nodes).
# Every 15 minutes, checks for newly completed campaign stages & milestone RL iterations via
# `cluster/pace_cron_sync.sh`, regenerates the root `README.md` research paper + `results/v9/*`,
# and commits + pushes directly to GitHub (`origin/custom-engine`). Exits cleanly once
# `stage3_final_done` has been committed and pushed.
set -euo pipefail

REPO_DIR="${REPO_DIR:-/storage/project/ps-bughouse-0/jwalzer3/talisman-bughouse-engine}"
cd "$REPO_DIR"

BENCH_TAG="${BENCH_TAG:-v9}"
P1_RUN="${P1_RUN:-v9_p1}"
P2_RUN="${P2_RUN:-v9_p2}"
POLL_S="${POLL_S:-900}"
LIFE_S="${LIFE_S:-82800}" # 23h -> hand over before 24h Slurm walltime
CDIR="runs/campaign_${BENCH_TAG}"
STATE_FILE="$CDIR/git_milestones_pushed.txt"
LOG_FILE="$CDIR/git_autosync.log"
mkdir -p "$CDIR"
touch "$STATE_FILE"

echo "[$(date -Is)] v9_git_sync started on $(hostname -s) (job=${SLURM_JOB_ID:-local})" >> "$LOG_FILE"

# Verify GitHub SSH reachability once at startup for clear diagnostics
GIT_SSH_CMD="$(git config --get core.sshCommand || echo ssh) -o ConnectTimeout=10 -o BatchMode=yes"
if GIT_SSH_COMMAND="$GIT_SSH_CMD" git ls-remote --exit-code origin HEAD >/dev/null 2>&1; then
  echo "[$(date -Is)] GitHub SSH connectivity verified from compute node $(hostname -s)." >> "$LOG_FILE"
else
  echo "[$(date -Is)] WARNING: $(hostname -s) could not reach github.com on startup check." >> "$LOG_FILE"
fi

start=$SECONDS
while true; do
  BENCH_TAG="$BENCH_TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" \
    bash cluster/pace_cron_sync.sh "$REPO_DIR" || echo "[$(date -Is)] pace_cron_sync non-zero" >> "$LOG_FILE"

  bash cluster/campaign_health_check.sh >> "$LOG_FILE" 2>&1 || true

  if grep -Fxq "stage3_final_done" "$STATE_FILE" 2>/dev/null; then
    ahead=$(git rev-list --count "origin/custom-engine..HEAD" 2>/dev/null || echo 0)
    if [ "$ahead" -eq 0 ]; then
      echo "[$(date -Is)] stage3_final_done committed & pushed to GitHub! Exiting v9_git_sync." >> "$LOG_FILE"
      exit 0
    fi
  fi

  if [ $((SECONDS - start)) -ge "$LIFE_S" ]; then
    next_id=$(REPO_DIR="$REPO_DIR" BENCH_TAG="$BENCH_TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" \
                sbatch --parsable -o "$CDIR/git_sync_%j.log" "$REPO_DIR/cluster/git_sync_daemon.sbatch")
    echo "[$(date -Is)] Handed over v9_git_sync to fresh 24h job $next_id" >> "$LOG_FILE"
    exit 0
  fi

  sleep "$POLL_S"
done
