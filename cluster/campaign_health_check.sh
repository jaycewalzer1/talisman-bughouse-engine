#!/bin/bash
# Independent 15-minute health auditor called by v9_git_sync.
# Verifies daemons (v9_coord, full_watchdog), detects repeated TIMEOUTs or >4.5h stalls,
# auto-heals v9_coord if dropped, and sends heartbeats / SMS failure alerts.
set -uo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$REPO_DIR"
[ -e "runs/campaign_v9/MAINTENANCE" ] && exit 0
CDIR="runs/campaign_v9"

q=$(squeue -h -u "$USER" -o "%i %j %T %M" 2>/dev/null) || exit 0
p1_its=$( (find runs/full/v9_p1/runs -path '*/rl-it*/stages/iteration.done' 2>/dev/null || true) | wc -l | tr -d ' ')
p2_its=$( (find runs/full/v9_p2/runs -path '*/rl-it*/stages/iteration.done' 2>/dev/null || true) | wc -l | tr -d ' ')

bash cluster/alert_notify.sh heartbeat "ok p1_it=$p1_its p2_it=$p2_its" || true

# 1. Final completion check
if grep -Fxq "stage3_final_done" "$CDIR/git_milestones_pushed.txt" 2>/dev/null; then
  if [ ! -f "$CDIR/sms_final_sent.done" ]; then
    bash cluster/alert_notify.sh alert "campaign_complete" "SUCCESS: Talisman v9 campaign Stage 3 FINAL benchmark & paper push completed!" 1 1       && touch "$CDIR/sms_final_sent.done" || true
  fi
  exit 0
fi

# 2. Ensure v9_coord is alive until after_bench.done exists
if [ ! -f "$CDIR/after_bench.done" ]; then
  if ! awk '$2 == "v9_coord"' <<<"$q" | grep -q .; then
    nid=$(sbatch --parsable -A paceship-bughouse -q inferno -N1 -n1 --mem=4G -t 24:00:00             -J "v9_coord" -o "$CDIR/coord_%j.log" "$CDIR/v9_coord.sh" 2>/dev/null || true)
    if [ -n "$nid" ]; then
      bash cluster/alert_notify.sh alert "coord_autohealed" "WARNING: v9_coord was missing from PACE queue; auto-restarted as job $nid." || true
    else
      bash cluster/alert_notify.sh alert "coord_dead" "CRITICAL: v9_coord is missing from PACE queue and auto-resubmit failed!" || true
    fi
  fi
fi

# 3. Check active runs for TIMEOUTs in last 45m, missing watchdog, or >4.5h file-progress stall
for r in v9_p1 v9_p2; do
  [ -d "runs/full/$r/runs" ] || continue
  [ -e "runs/full/$r/STOP_WORKERS" ] && continue
  if ! awk -v j="full_$r" '$2 == j' <<<"$q" | grep -q .; then
    # Run has started, not stopped by cap, yet 0 full_<run> jobs queued!
    done_i=$( (find "runs/full/$r/runs" -path '*/rl-it*/stages/iteration.done' 2>/dev/null || true) | wc -l | tr -d ' ')
    max_i=$(sed -n 's/.*  iters \([0-9]*\).*/\1/p' "runs/full/$r/launch_settings.txt" 2>/dev/null | head -1)
    if [ -n "$max_i" ] && [ "$done_i" -lt "$max_i" ]; then
      bash cluster/alert_notify.sh alert "${r}_queue_empty" "CRITICAL: $r stopped prematurely at it${done_i}/${max_i} with 0 full_${r} jobs in queue!" || true
    fi
    continue
  fi

  # Check if a full_<r> job hit TIMEOUT or FAILED or OUT_OF_MEMORY in the last 45 minutes
  bad=$(sacct -n -X -u "$USER" --starttime=now-45minutes --name="full_$r" -o JobID,State 2>/dev/null           | grep -E 'TIMEOUT|FAILED|OUT_OF_ME|NODE_FAIL' | tail -1 || true)
  if [ -n "$bad" ]; then
    bid=$(awk '{print $1}' <<<"$bad")
    if ! grep -Fxq "bad_$bid" "$CDIR/alerted_jobs.txt" 2>/dev/null; then
      echo "bad_$bid" >> "$CDIR/alerted_jobs.txt"
      bash cluster/alert_notify.sh alert "job_bad_$bid" "ALERT: PACE job full_$r ($bad) failed or timed out! Inspect runs/full/$r." || true
    fi
  fi

  # Check for >270 min (4.5h) complete file inactivity inside runs/full/<r>/runs while a job is RUNNING
  if awk -v j="full_$r" '$2 == j && $3 == "RUNNING"' <<<"$q" | grep -q .; then
    recent=$(find "runs/full/$r/runs" "runs/full/$r/gate2" -mmin -270 2>/dev/null | head -1 || true)
    if [ -z "$recent" ]; then
      bash cluster/alert_notify.sh alert "${r}_stalled" "ALERT: full_$r is RUNNING on PACE but no files updated in runs/full/$r for >4.5 hours!" || true
    fi
  fi
done

# 4. Check Stage 3 after_bench failures once after_bench.done is set
if [ -f "$CDIR/after_bench.done" ] && [ -s "runs/bench_v9/after_jobs.txt" ]; then
  aids=$(paste -sd, "runs/bench_v9/after_jobs.txt")
  abad=$(sacct -n -X -j "$aids" -o JobID,JobName,State 2>/dev/null | grep -E 'FAILED|OUT_OF_ME|TIMEOUT' | head -1 || true)
  if [ -n "$abad" ]; then
    bash cluster/alert_notify.sh alert "after_bench_job_bad" "WARNING: Stage 3 benchmark job issue on PACE: $abad" || true
  fi
fi
exit 0
