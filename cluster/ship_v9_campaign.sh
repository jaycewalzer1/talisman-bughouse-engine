#!/bin/bash
# Master end-to-end PACE 32-GPU Turbo Campaign Orchestrator for Talisman v9 (~5,640 GPU-h total, ~7.8 days):
#   DRY_RUN=1 bash cluster/ship_v9_campaign.sh
#   bash cluster/ship_v9_campaign.sh
#   SKIP_BUILD=1 SKIP_BEFORE=1 THINK_CHECK_ID=<id> bash cluster/ship_v9_campaign.sh   # hot-swap training onto built/benched state
#
# Executes and coordinates all 4 stages across PACE's 32-GPU inferno QOS:
#   Stage 0 (~80 GPU-h):  Login-node prep (Fairy submodule + Bughouse NNUE + twin-s-v9 step-0 init),
#                         TensorRT engine build (`lb_v9`), Fairy-NNUE build (`fb_v9`), and the full
#                         120s Real-Rules BEFORE Benchmark Suite (`runs/bench_v9/before/*`, 1,600 games).
#   Stage 1 (3,500 GPU-h): Phase 1 Dual-Regime Generalist (`runs/full/v9_p1`, 58 iters x 50k games,
#                         SOLO_WORKERS=28 [29 GPUs], GATE2_PARTS=10 [20 GPUs], PER_JOB=1,
#                         40% lock-step equal pace + 60% real bughouse + 30% stock-v3 league + `dual` gate).
#   Stage 2 (1,850 GPU-h): Self-resubmitting 24h Coordinator (`v9_coord`) triggers Overlapped Handoff once
#                         Phase 1 reaches P1_HANDOFF_ITER (32 iters = 1.6M games) or P1_HANDOFF_HOURS (2,050 GPU-h):
#                           1. Freezes an immutable snapshot (`runs/campaign_v9/p1_handoff_snap`) of Phase 1's champion
#                           2. Rebalances Phase 1 to OVERLAP_WORKERS (14) via `RESUME=1 REPLACE_PENDING=1`
#                           3. Launches Phase 2 (`runs/full/v9_p2`, 38 iters x 50k games, OVERLAP_WORKERS=14,
#                              warm-started & KL-anchored to the frozen P1 snapshot, 55% stock-v3 k=110 victim-play,
#                              `equal_first` gate), keeping ~30/32 GPUs packed 24/7 (and boosting the survivor back
#                              to SOLO_WORKERS=28 once the other finishes).
#   Stage 3 (~210 GPU-h): Once BOTH Phase 1 and Phase 2 finish, `v9_coord` automatically submits the 34-job
#                         120s Real-Rules AFTER Benchmark Suite + `bv9_report` (`runs/bench_v9/before_vs_after_report.md`).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

DRY_RUN="${DRY_RUN:-0}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_BEFORE="${SKIP_BEFORE:-0}"
THINK_CHECK_ID="${THINK_CHECK_ID:-}"
TAG="${TAG:-v9}"
P1_RUN="${P1_RUN:-v9_p1}"
P2_RUN="${P2_RUN:-v9_p2}"
P1_HOURS="${P1_HOURS:-3500}"
P2_HOURS="${P2_HOURS:-1850}"
P1_ITERS="${P1_ITERS:-58}"
P2_ITERS="${P2_ITERS:-38}"
GAMES_PER_ITER="${GAMES_PER_ITER:-50000}"
GATE2_PARTS="${GATE2_PARTS:-10}"
SOLO_WORKERS="${SOLO_WORKERS:-28}"
OVERLAP_WORKERS="${OVERLAP_WORKERS:-14}"
P1_HANDOFF_ITER="${P1_HANDOFF_ITER:-32}"
P1_HANDOFF_HOURS="${P1_HANDOFF_HOURS:-2050}"
W2="third_party/wave2-hivemind"
W2PY="$PWD/$W2/.venv/bin/python"
PIN=$(tr -d '[:space:]' < cluster/wave2_engine.ref)

sb() {
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN sbatch $*" >&2; echo "dry$RANDOM"; else sbatch "$@"; fi
}

echo "================================================================================"
echo " Talisman v9 32-GPU Turbo Campaign Orchestrator (pin $PIN)"
echo " Schedule: Solo P1 ($SOLO_WORKERS workers, ${GAMES_PER_ITER}/iter) -> Overlapped P1+P2 at it${P1_HANDOFF_ITER} ($OVERLAP_WORKERS+$OVERLAP_WORKERS workers) -> 120s After Bench"
echo " Total planned cap: ~$((80 + P1_HOURS + P2_HOURS + 210)) GPU-hours (~7.8 days wall-clock, target ~Dec 14)"
echo "================================================================================"

# 1. Login-node preparation
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN: login-node prep (Fairy submodule + bughouse-cd8cceab93fe.nnue + fork checkout $PIN + init-v9)"
else
  git submodule update --init third_party/Fairy-Stockfish
  NNUE_DST="third_party/Fairy-Stockfish/src/bughouse-cd8cceab93fe.nnue"
  if [ ! -s "$NNUE_DST" ]; then
    echo "Fetching Fairy-Stockfish Bughouse NNUE -> $NNUE_DST"
    curl -fsSL "https://drive.usercontent.google.com/download?id=1qZVSzm5G_KRc33YCqmsPM6Ayxo3CI4ME&export=download&confirm=t" -o "$NNUE_DST.tmp"
    mv "$NNUE_DST.tmp" "$NNUE_DST"
  fi
  git -C "$W2" fetch fork talisman/wave2 2>/dev/null || git -C "$W2" fetch origin talisman/wave2 2>/dev/null || true
  git -C "$W2" -c advice.detachedHead=false checkout --detach "$PIN"
  if ! "$W2PY" -c "import hivemind.v9_arch" >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then (cd "$W2" && uv sync)
    else "$W2PY" -m pip install --quiet -e "$W2"; fi
  fi
  (cd "$W2" && "$W2PY" -c 'from pathlib import Path; from hivemind.cli.fetch_network import fetch_network
fetch_network("clock-it13", Path("engine/models").resolve())
fetch_network("clock-it13-checkpoint", Path("artifacts/distill/twin-s-clock-it13").resolve())')
  if [ ! -f "$W2/engine/models/twin-s-v9.onnx" ] || [ ! -f "$W2/artifacts/distill/twin-s-v9/twin-s-v9.pt" ]; then
    echo "Initializing step-0 twin-s-v9 from it13 with exact parity check..."
    (cd "$W2" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       "$W2PY" -m hivemind.wave2 init-v9 --size twin-s --name twin-s-v9 --positions 32)
  fi
fi

# 2. Submit Engine Builds (unless SKIP_BUILD=1)
LB_ID=""
FB_ID=""
if [ "$SKIP_BUILD" != 1 ]; then
  build_wrap="cd $PWD && CMAKE_BUILD_PARALLEL_LEVEL=2 bash cluster/build.sh && bash -c '. cluster/env.sh && bash cluster/build_sp1.sh'"
  LB_ID=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=64G --gres=gpu:rtx_6000:1 -t 04:00:00 \
            -J "lb_${TAG}" -o "lb_${TAG}_%j.log" --wrap "$build_wrap")
  echo "Submitted TensorRT engine build: $LB_ID (lb_${TAG})"

  FB_ID=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=32G --gres=gpu:rtx_6000:1 -t 01:00:00 \
            -J "fb_${TAG}" -o "fb_${TAG}_%j.log" --wrap "cd $PWD && FAIRY_NO_FETCH=1 bash cluster/build_fairy.sh")
  echo "Submitted Fairy-Stockfish + NNUE build: $FB_ID (fb_${TAG})"
else
  echo "SKIP_BUILD=1: reusing already-completed engine builds"
fi

# 3. Submit Stage 0 BEFORE Benchmark Suite (unless SKIP_BEFORE=1)
if [ "$SKIP_BEFORE" != 1 ]; then
  dep_s=""; dep_f=""
  [ -n "$LB_ID" ] && dep_s="afterok:$LB_ID"
  [ -n "$LB_ID" ] && [ -n "$FB_ID" ] && dep_f="afterok:$LB_ID:$FB_ID"
  DRY_RUN="$DRY_RUN" BENCH_TAG="$TAG" STAGE=before MODEL="$W2/engine/models/twin-s-v9.onnx" \
    SBATCH_DEP_STOCK="$dep_s" SBATCH_DEP_FAIRY="$dep_f" \
    bash cluster/bench_v9_suite.sh
else
  echo "SKIP_BEFORE=1: keeping active runs/bench_${TAG}/before/* jobs untouched"
fi

# 4. Submit Stage 1: Phase 1 Dual-Regime Generalist (`v9_p1`, 3,500 GPU-h cap, SOLO_WORKERS=28)
DRY_RUN="$DRY_RUN" PHASE=1 RUN="$P1_RUN" LONG=1 GPU_HOURS="$P1_HOURS" ITERS="$P1_ITERS" \
  GAMES_PER_ITER="$GAMES_PER_ITER" GATE2_PARTS="$GATE2_PARTS" WORKERS="$SOLO_WORKERS" PER_JOB=1 \
  BUILD_ID="$LB_ID" THINK_CHECK_ID="$THINK_CHECK_ID" bash cluster/launch_v9_run.sh

# 5. Submit Self-Resubmitting 24h Overlapped Handoff + After-Benchmark Coordinator (`v9_coord`)
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN: would write runs/campaign_${TAG}/v9_coord.sh and submit v9_coord (24h self-resubmitting coordinator)"
else
  CDIR="runs/campaign_${TAG}"
  mkdir -p "$CDIR"
  cat > "$CDIR/v9_coord.sh" <<EOF
#!/bin/bash
set -uo pipefail
cd "$PWD"

CDIR="$CDIR"
LOG="\$CDIR/coord.log"
POLL_S=300
LIFE_S=82800   # 23h -> self-handover before 24h Slurm walltime
SP_ARGS="--deep-fraction 0.15 --deep-multiplier 4 --forced-playouts-k 2 --policy-target-pruning true --variance-scaled-cpuct true --variance-cpuct-scale 0.85 --enhanced-checks 0.1 --enhanced-checks-first-visit true"

say() { echo "\$(date '+%F %T') \$*" | tee -a "\$LOG"; }
p1_done_iters() { (find "runs/full/$P1_RUN/runs" -path '*/rl-it*/stages/iteration.done' 2>/dev/null || true) | wc -l | tr -d ' '; }
p1_gpu_hours() {
  awk '/GPU-hours [0-9.]+ of/ { for (i=1; i<=NF; i++) if (\$i == "GPU-hours") v = \$(i+1) } END { print (v ? v : "0") }' \
    "runs/full/$P1_RUN/watchdog.log" 2>/dev/null || echo 0
}
active_run() {
  local r="\$1"
  squeue -h -u "\$USER" -o "%j" 2>/dev/null | grep -E "^(full_\${r}|sp_\${r}|g2_\${r}_)" || true
}
pending_chain() {
  local r="\$1"
  squeue -h -u "\$USER" -n "full_\$r" -t PENDING -o "%i" 2>/dev/null | head -1 || true
}

say "v9_coord online (job \${SLURM_JOB_ID:-local}): watching $P1_RUN for overlap trigger (it>=$P1_HANDOFF_ITER or gpu_h>=$P1_HANDOFF_HOURS)"
start=\$SECONDS

while :; do
  if ! names=\$(squeue -h -u "\$USER" -o "%j" 2>/dev/null); then
    say "squeue transient failure; sleeping \$POLL_S s"
    sleep "\$POLL_S"
    continue
  fi

  # A. Trigger Overlapped Phase 2 Handoff once P1 hits 1.6M games (it32) or 2,050 GPU-h (with >=15 iters) or finishes
  if [ ! -f "\$CDIR/p2_launched.done" ]; then
    dit=\$(p1_done_iters)
    uh=\$(p1_gpu_hours)
    p1_act=\$(active_run "$P1_RUN")
    trig=""
    if [ "\$dit" -ge "$P1_HANDOFF_ITER" ]; then
      trig="it\${dit} >= $P1_HANDOFF_ITER ($((P1_HANDOFF_ITER * GAMES_PER_ITER)) games)"
    elif [ "\$dit" -ge 15 ] && awk -v u="\$uh" -v h="$P1_HANDOFF_HOURS" 'BEGIN { exit !(u >= h) }'; then
      trig="gpu_hours \${uh} >= $P1_HANDOFF_HOURS at it\${dit}"
    elif [ -z "\$p1_act" ] && [ "\$dit" -ge 1 ] && { [ -e "runs/full/$P1_RUN/STOP_WORKERS" ] || [ "\$dit" -ge "$P1_ITERS" ]; }; then
      trig="$P1_RUN settled cleanly at it\${dit}/$P1_ITERS"
    fi

    if [ -n "\$trig" ]; then
      say "HANDOFF TRIGGERED (\$trig): freezing $P1_RUN champion snapshot -> \$CDIR/p1_handoff_snap"
      SNAP="\$CDIR/p1_handoff_snap"
      mkdir -p "\$SNAP/models" "\$SNAP/artifacts/twin-s-clock-w2w"
      cp "runs/full/$P1_RUN/models/twin-s-clock-w2w.onnx" "\$SNAP/models/twin-s-clock-w2w.onnx.tmp"
      mv "\$SNAP/models/twin-s-clock-w2w.onnx.tmp" "\$SNAP/models/twin-s-clock-w2w.onnx"
      cp "runs/full/$P1_RUN/models/twin-s-clock-w2w-it0.onnx" "\$SNAP/models/twin-s-clock-w2w-it0.onnx.tmp"
      mv "\$SNAP/models/twin-s-clock-w2w-it0.onnx.tmp" "\$SNAP/models/twin-s-clock-w2w-it0.onnx"
      cp "runs/full/$P1_RUN/artifacts/twin-s-clock-w2w/best.pt" "\$SNAP/artifacts/twin-s-clock-w2w/best.pt.tmp"
      mv "\$SNAP/artifacts/twin-s-clock-w2w/best.pt.tmp" "\$SNAP/artifacts/twin-s-clock-w2w/best.pt"

      p2_workers="$OVERLAP_WORKERS"
      if [ -n "\$(pending_chain "$P1_RUN")" ] && [ ! -e "runs/full/$P1_RUN/STOP_WORKERS" ]; then
        say "Rebalancing $P1_RUN pending chain from $SOLO_WORKERS -> $OVERLAP_WORKERS workers for 50/50 32-GPU overlap"
        env V9=1 SELFPLAY_ENGINE_ARGS="\$SP_ARGS" GATE2_WARM_MODEL=1 ANCHOR_WARM_MODEL=1 \
          RESUME=1 REPLACE_PENDING=1 RUN="$P1_RUN" WORKERS="$OVERLAP_WORKERS" PER_JOB=1 bash cluster/launch_full_run.sh >> "\$LOG" 2>&1 \
          || say "warning: $P1_RUN worker rebalance returned non-zero (continuing)"
      else
        p2_workers="$SOLO_WORKERS"
        touch "\$CDIR/p2_boosted.done"
      fi

      say "Launching Phase 2 ($P2_RUN) with WORKERS=\$p2_workers, GAMES_PER_ITER=$GAMES_PER_ITER, cap=$P2_HOURS GPU-h..."
      if PHASE=2 RUN="$P2_RUN" START_FROM_DIR="\$SNAP" GATE2_REUSE_SRC="$P1_RUN" LONG=1 \
           GPU_HOURS="$P2_HOURS" ITERS="$P2_ITERS" GAMES_PER_ITER="$GAMES_PER_ITER" \
           GATE2_PARTS="$GATE2_PARTS" WORKERS="\$p2_workers" PER_JOB=1 \
           bash cluster/launch_v9_run.sh >> "\$LOG" 2>&1; then
        date +%FT%T > "\$CDIR/p2_launched.done"
        say "Phase 2 ($P2_RUN) launched cleanly!"
        BENCH_TAG="$TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" \
          bash cluster/sync_paper_and_push.sh "Stage 1->2 handoff: $P1_RUN snapshot + $P2_RUN launched" >> "\$LOG" 2>&1 || true
      else
        say "ERROR: Phase 2 launch failed; check \$LOG"
      fi
    elif [ -z "\$p1_act" ] && [ "\$dit" -eq 0 ]; then
      say "ABORT: $P1_RUN has 0 active jobs and 0 finished iterations; exiting coordinator."
      exit 1
    fi
  fi

  # B. Once P2 is launched, dynamically boost surviving run to SOLO_WORKERS when the other finishes, and trigger After Bench when both finish
  if [ -f "\$CDIR/p2_launched.done" ] && [ ! -f "\$CDIR/after_bench.done" ]; then
    p1_act=\$(active_run "$P1_RUN")
    p2_act=\$(active_run "$P2_RUN")

    if [ -z "\$p1_act" ] && [ -n "\$(pending_chain "$P2_RUN")" ] && [ ! -e "runs/full/$P2_RUN/STOP_WORKERS" ] && [ ! -f "\$CDIR/p2_boosted.done" ]; then
      say "$P1_RUN finished! Boosting $P2_RUN from $OVERLAP_WORKERS -> $SOLO_WORKERS workers to use full 32-GPU quota"
      env V9=1 SELFPLAY_ENGINE_ARGS="\$SP_ARGS" GATE2_WARM_MODEL=1 ANCHOR_WARM_MODEL=1 GATE2_REUSE_ROOT="$PWD/runs/full/$P1_RUN" \
        RESUME=1 REPLACE_PENDING=1 RUN="$P2_RUN" WORKERS="$SOLO_WORKERS" PER_JOB=1 bash cluster/launch_full_run.sh >> "\$LOG" 2>&1 \
        && date +%FT%T > "\$CDIR/p2_boosted.done" || true
      BENCH_TAG="$TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" \
        bash cluster/sync_paper_and_push.sh "Stage 1 complete: $P1_RUN finished, $P2_RUN boosted to $SOLO_WORKERS workers" >> "\$LOG" 2>&1 || true
    fi

    if [ -z "\$p2_act" ] && [ -n "\$(pending_chain "$P1_RUN")" ] && [ ! -e "runs/full/$P1_RUN/STOP_WORKERS" ] && [ ! -f "\$CDIR/p1_boosted.done" ]; then
      say "$P2_RUN finished! Boosting $P1_RUN from $OVERLAP_WORKERS -> $SOLO_WORKERS workers to use full 32-GPU quota"
      env V9=1 SELFPLAY_ENGINE_ARGS="\$SP_ARGS" GATE2_WARM_MODEL=1 ANCHOR_WARM_MODEL=1 \
        RESUME=1 REPLACE_PENDING=1 RUN="$P1_RUN" WORKERS="$SOLO_WORKERS" PER_JOB=1 bash cluster/launch_full_run.sh >> "\$LOG" 2>&1 \
        && date +%FT%T > "\$CDIR/p1_boosted.done" || true
      BENCH_TAG="$TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" \
        bash cluster/sync_paper_and_push.sh "Stage 2 complete: $P2_RUN finished, $P1_RUN boosted to $SOLO_WORKERS workers" >> "\$LOG" 2>&1 || true
    fi

    p2_dit=\$( (find "runs/full/$P2_RUN/runs" -path "*/rl-it*/stages/iteration.done" 2>/dev/null || true) | wc -l | tr -d " " )
    p1_dit=\$(p1_done_iters)
    if [ -z "\$p1_act" ] && [ -z "\$p2_act" ] && [ "\$p1_dit" -ge 1 ] && [ "\$p2_dit" -ge 1 ] && { [ -e "runs/full/$P1_RUN/STOP_WORKERS" ] || [ "\$p1_dit" -ge "$P1_ITERS" ]; } && { [ -e "runs/full/$P2_RUN/STOP_WORKERS" ] || [ "\$p2_dit" -ge "$P2_ITERS" ]; }; then
      if [ -f "runs/full/$P1_RUN/models/twin-s-clock-w2w.onnx" ] && [ -f "runs/full/$P2_RUN/models/twin-s-clock-w2w.onnx" ]; then
        say "BOTH $P1_RUN and $P2_RUN complete! Submitting 34-job 120s AFTER Benchmark Suite + Auto-Report..."
        BENCH_TAG="$TAG" STAGE=after \
          P1_MODEL="runs/full/$P1_RUN/models/twin-s-clock-w2w.onnx" \
          P2_MODEL="runs/full/$P2_RUN/models/twin-s-clock-w2w.onnx" \
          bash cluster/bench_v9_suite.sh >> "\$LOG" 2>&1
        date +%FT%T > "\$CDIR/after_bench.done"
        BENCH_TAG="$TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" \
          bash cluster/sync_paper_and_push.sh "Stages 1 & 2 complete: both training runs finished, Stage 3 After benchmark launched" >> "\$LOG" 2>&1 || true
        say "AFTER Benchmark + bv9_report queued! Coordinator complete."
        exit 0
      else
        say "ABORT after_bench: missing final P1 or P2 model file!"
        exit 1
      fi
    fi
  fi

  if [ -f "\$CDIR/after_bench.done" ]; then
    say "after_bench.done already present; exiting."
    exit 0
  fi

  if [ \$((SECONDS - start)) -ge "\$LIFE_S" ]; then
    next_id=\$(sbatch --parsable -A paceship-bughouse -q inferno -N1 -n1 --mem=4G -t 24:00:00 \
                -J "v9_coord" -o "\$CDIR/coord_%j.log" "\$CDIR/v9_coord.sh")
    say "Handing over coordinator to fresh 24h job \$next_id"
    exit 0
  fi

  sleep "\$POLL_S"
done
EOF
  chmod +x "$CDIR/v9_coord.sh"

  COORD_ID=$(sbatch --parsable -A paceship-bughouse -q inferno -N1 -n1 --mem=4G -t 24:00:00 \
               -J "v9_coord" -o "$CDIR/coord_%j.log" "$CDIR/v9_coord.sh")
  echo "Submitted 24h self-resubmitting Overlapped Handoff + After-Benchmark coordinator: $COORD_ID (v9_coord)"
  SYNC_ID=$(REPO_DIR="$PWD" BENCH_TAG="$TAG" P1_RUN="$P1_RUN" P2_RUN="$P2_RUN" \
              sb --parsable -o "$CDIR/git_sync_%j.log" cluster/git_sync_daemon.sbatch)
  echo "Submitted 24h self-resubmitting GitHub Paper Auto-Sync daemon: $SYNC_ID (v9_git_sync)"
  printf 'lb\t%s\nfb\t%s\ncoord\t%s\ngit_sync\t%s\n' "${LB_ID:-reused}" "${FB_ID:-reused}" "$COORD_ID" "$SYNC_ID" > "$CDIR/campaign_jobs.tsv"
fi

echo "================================================================================"
echo " Campaign shipped! Monitor live status anytime on PACE with:"
echo "   squeue -u \$USER"
echo "   tail -n 25 runs/campaign_${TAG}/coord.log"
echo "   python3 cluster/league_pilot_status.py runs/full/$P1_RUN"
echo "   python3 cluster/league_pilot_status.py runs/full/$P2_RUN"
echo "   STAGE=report BENCH_TAG=$TAG bash cluster/bench_v9_suite.sh"
echo "================================================================================"
