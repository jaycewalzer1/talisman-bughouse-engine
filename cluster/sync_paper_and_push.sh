#!/bin/bash
# Regenerates README.md (full research paper) + results/v9/*.json from live/saved stage outputs,
# commits any changes to git, and pushes to origin/custom-engine.
#
# Safe to call from both PACE compute nodes and login nodes:
#   - Uses an atomic directory lock so concurrent jobs/cron never collide on .git/index.lock.
#   - Stages ONLY lightweight tracked paper paths (README.md, results/v9/, docs/theory/).
#   - If a compute node has no outbound internet to github.com, keeps the local commit cleanly so
#     cluster/pace_cron_sync.sh on the login node pushes it automatically on the next tick.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

MSG="${1:-update v9 stage results and README research paper}"
BENCH_TAG="${BENCH_TAG:-v9}"
P1_RUN="${P1_RUN:-v9_p1}"
P2_RUN="${P2_RUN:-v9_p2}"
BRANCH="${GIT_SYNC_BRANCH:-custom-engine}"
DRY_RUN="${DRY_RUN:-0}"

if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN sync_paper_and_push: $MSG"
  exit 0
fi

mkdir -p runs
LOCK_DIR="runs/.sync_paper_git.lock"
acquired=0
for _ in $(seq 1 30); do
  if mkdir "$LOCK_DIR" 2>/dev/null; then
    acquired=1
    break
  fi
  # Reclaim stale lock older than 10 minutes
  if [ -d "$LOCK_DIR" ] && [ -n "$(find "$LOCK_DIR" -maxdepth 0 -mmin +10 2>/dev/null)" ]; then
    rmdir "$LOCK_DIR" 2>/dev/null || true
  fi
  sleep 2
done
if [ "$acquired" != 1 ]; then
  echo "[sync_paper] another sync holds $LOCK_DIR; skipping this invocation."
  exit 0
fi
trap 'rmdir "$LOCK_DIR" 2>/dev/null || true' EXIT

PY=".venv/bin/python"
[ -x "$PY" ] || PY="python3"

"$PY" tools/generate_paper_readme.py \
  --bench-root "runs/bench_${BENCH_TAG}" \
  --p1-root "runs/full/${P1_RUN}" \
  --p2-root "runs/full/${P2_RUN}"

git add README.md results/v9/
[ -d docs/theory ] && git add docs/theory/

if ! git diff --cached --quiet; then
  git commit -m "paper(auto): $MSG"
  echo "[sync_paper] committed: paper(auto): $MSG"
else
  echo "[sync_paper] paper & results/v9 already up to date (no new diff)."
fi

# Push any local commits if we are ahead of origin/$BRANCH (or if remote ref isn't fetched yet)
export GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-$(git config --get core.sshCommand || echo ssh)} -o ConnectTimeout=10 -o BatchMode=yes"

if git fetch origin "$BRANCH" 2>/dev/null; then
  ahead=$(git rev-list --count "origin/${BRANCH}..HEAD" 2>/dev/null || echo 0)
  behind=$(git rev-list --count "HEAD..origin/${BRANCH}" 2>/dev/null || echo 0)
  if [ "$ahead" -eq 0 ]; then
    echo "[sync_paper] nothing ahead of origin/$BRANCH."
    exit 0
  fi
  if [ "$behind" -gt 0 ]; then
    echo "[sync_paper] rebasing $ahead local commit(s) onto origin/$BRANCH..."
    if ! git rebase -X theirs "origin/${BRANCH}"; then
      git rebase --abort 2>/dev/null || true
      # Re-render paper cleanly on top of origin/$BRANCH if rebase conflicted on README.md
      git reset --soft "origin/${BRANCH}"
      "$PY" tools/generate_paper_readme.py \
        --bench-root "runs/bench_${BENCH_TAG}" \
        --p1-root "runs/full/${P1_RUN}" \
        --p2-root "runs/full/${P2_RUN}"
      git add README.md results/v9/
      [ -d docs/theory ] && git add docs/theory/
      git diff --cached --quiet || git commit -m "paper(auto): $MSG"
    fi
  fi
  if git push origin "HEAD:${BRANCH}"; then
    echo "[sync_paper] pushed to origin/$BRANCH successfully."
  else
    echo "[sync_paper] warning: git push failed (compute node offline?); login-node cron will push."
  fi
else
  echo "[sync_paper] note: cannot reach github.com from $(hostname -s) (compute node offline); local commit saved for login-node cron push."
fi
