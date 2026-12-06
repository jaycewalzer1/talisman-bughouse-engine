#!/bin/bash
# Master end-to-end PACE campaign launcher for Talisman v9 (~5,640 GPU-h total, safely inside $881.03):
#   DRY_RUN=1 bash cluster/ship_v9_campaign.sh
#   bash cluster/ship_v9_campaign.sh
#
# Executes and chains all 4 stages automatically on PACE:
#   Stage 0 (~80 GPU-h):  Login-node prep (Fairy submodule + Bughouse NNUE + twin-s-v9 step-0 init),
#                         TensorRT engine build (`lb_v9`), Fairy-NNUE build (`fb_v9`), and the full
#                         120s Real-Rules BEFORE Benchmark Suite (`runs/bench_v9/before/*`, 1,400 games).
#   Stage 1 (3,500 GPU-h): Phase 1 Dual-Regime Generalist (`runs/full/v9_p1`, ~95 iterations x 12k games,
#                         40% lock-step equal pace + 60% real bughouse + 30% stock-v3 league + `dual` gate).
#   Stage 2 (1,850 GPU-h): Automated Handoff (`v9_handoff_p2`, triggered after Phase 1 completes/caps) ->
#                         Phase 2 Lock-Step Exploiter & Sharpener (`runs/full/v9_p2`, ~60 iterations x 12k games,
#                         warm-started & KL-anchored to Phase 1's champion, 55% stock-v3 k=110 victim-play,
#                         `equal_first` gate with `free` anti-drop guard).
#   Stage 3 (~210 GPU-h): Automated Trigger (`v9_after_trigger`, after Phase 2 completes/caps) ->
#                         120s Real-Rules AFTER Benchmark Suite on BOTH Phase 1 & Phase 2 champions +
#                         P2-vs-P1 Head-to-Head + auto-generated `runs/bench_v9/before_vs_after_report.md`.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

DRY_RUN="${DRY_RUN:-0}"
TAG="${TAG:-v9}"
P1_RUN="${P1_RUN:-v9_p1}"
P2_RUN="${P2_RUN:-v9_p2}"
P1_HOURS="${P1_HOURS:-3500}"
P2_HOURS="${P2_HOURS:-1850}"
P1_ITERS="${P1_ITERS:-95}"
P2_ITERS="${P2_ITERS:-60}"
WORKERS="${WORKERS:-7}"
W2="third_party/wave2-hivemind"
W2PY="$PWD/$W2/.venv/bin/python"
PY="$PWD/.venv/bin/python"
PIN=$(tr -d '[:space:]' < cluster/wave2_engine.ref)

sb() {
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN sbatch $*" >&2; echo "dry$RANDOM"; else sbatch "$@"; fi
}

echo "================================================================================"
echo " Talisman v9 Campaign Orchestrator (pin $PIN)"
echo " Budget plan: Stage 0 Build+Before (~80h) + Phase 1 ($P1_HOURS h) + Phase 2 ($P2_HOURS h) + After (~210h)"
echo " Total planned cap: ~$((80 + P1_HOURS + P2_HOURS + 210)) GPU-hours (fits inside \$881.03 = 5,909..6,689 GPU-h)"
echo "================================================================================"

# 1. Login-node preparation (submodule, Fairy Bughouse NNUE, Fork checkout at pin, twin-s-v9 step-0 init)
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

# 2. Submit Engine Builds (`lb_v9` TensorRT engines + `fb_v9` Fairy-Stockfish + NNUE)
build_wrap="cd $PWD && CMAKE_BUILD_PARALLEL_LEVEL=2 bash cluster/build.sh && bash -c '. cluster/env.sh && bash cluster/build_sp1.sh'"
LB_ID=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=64G --gres=gpu:rtx_6000:1 -t 04:00:00 \
          -J "lb_${TAG}" -o "lb_${TAG}_%j.log" --wrap "$build_wrap")
echo "Submitted TensorRT engine build: $LB_ID (lb_${TAG})"

FB_ID=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=32G --gres=gpu:rtx_6000:1 -t 01:00:00 \
          -J "fb_${TAG}" -o "fb_${TAG}_%j.log" --wrap "cd $PWD && FAIRY_NO_FETCH=1 bash cluster/build_fairy.sh")
echo "Submitted Fairy-Stockfish + NNUE build: $FB_ID (fb_${TAG})"

# 3. Submit Stage 0 BEFORE Benchmark Suite (120s Real Bughouse Rules, 1,400 games across Stock + Fairy NNUE/Classic)
DRY_RUN="$DRY_RUN" BENCH_TAG="$TAG" STAGE=before MODEL="$W2/engine/models/twin-s-v9.onnx" \
  SBATCH_DEP_STOCK="afterok:$LB_ID" SBATCH_DEP_FAIRY="afterok:$LB_ID:$FB_ID" \
  bash cluster/bench_v9_suite.sh

# 4. Submit Stage 1: Phase 1 Dual-Regime Generalist (`v9_p1`, 3,500 GPU-h cap)
DRY_RUN="$DRY_RUN" PHASE=1 RUN="$P1_RUN" LONG=1 GPU_HOURS="$P1_HOURS" ITERS="$P1_ITERS" \
  WORKERS="$WORKERS" BUILD_ID="$LB_ID" bash cluster/launch_v9_run.sh

# 5. Submit Automated Handoff -> Stage 2 (`v9_p2`, 1,850 GPU-h) -> Stage 3 AFTER Benchmark + Report
if [ "$DRY_RUN" = 1 ]; then
  echo "DRY_RUN: would write runs/campaign_${TAG}/{handoff_p1_to_p2.sh,trigger_after_bench.sh} and submit" \
       "v9_handoff_p2 --dependency=afterany:<full_${P1_RUN} chain>"
else
  mkdir -p "runs/campaign_${TAG}"
  cat > "runs/campaign_${TAG}/handoff_p1_to_p2.sh" <<EOF
#!/bin/bash
set -euo pipefail
cd "$PWD"
echo "\$(date +%FT%T) handoff_p1_to_p2: waiting for any active sp_${P1_RUN} or g2_${P1_RUN}_* jobs to finish..."
while :; do
  active=\$(squeue -h -u "\$USER" -o "%j" 2>/dev/null | grep -E "^(full_${P1_RUN}|sp_${P1_RUN}|g2_${P1_RUN}_)" || true)
  [ -z "\$active" ] && break
  sleep 60
done
if [ ! -f "runs/full/$P1_RUN/runs/rl-it1/stages/iteration.done" ]; then
  echo "\$(date +%FT%T) ABORT handoff: Phase 1 ($P1_RUN) finished 0 iterations; refusing to spend Phase 2 budget!" >&2
  exit 1
fi
echo "\$(date +%FT%T) Phase 1 ($P1_RUN) settled. Launching Phase 2 ($P2_RUN) warm-started from $P1_RUN..."
PHASE=2 RUN="$P2_RUN" START_FROM_RUN="$P1_RUN" LONG=1 GPU_HOURS="$P2_HOURS" ITERS="$P2_ITERS" \
  WORKERS="$WORKERS" bash cluster/launch_v9_run.sh

p2_ids=\$(tr '\n' ':' < "runs/full/$P2_RUN/jobs.txt" | sed 's/:$//')
echo "\$(date +%FT%T) Registering AFTER benchmark trigger behind Phase 2 chain (\$p2_ids)..."
sbatch --parsable -A paceship-bughouse -q inferno -N1 -n1 --mem=4G -t 12:00:00 \
  --dependency="afterany:\$p2_ids" -J "v9_after_trig" -o "runs/campaign_${TAG}/after_trigger_%j.log" \
  "runs/campaign_${TAG}/trigger_after_bench.sh"
EOF
  chmod +x "runs/campaign_${TAG}/handoff_p1_to_p2.sh"

  cat > "runs/campaign_${TAG}/trigger_after_bench.sh" <<EOF
#!/bin/bash
set -euo pipefail
cd "$PWD"
echo "\$(date +%FT%T) trigger_after_bench: waiting for any active sp_${P2_RUN} or g2_${P2_RUN}_* jobs to finish..."
while :; do
  active=\$(squeue -h -u "\$USER" -o "%j" 2>/dev/null | grep -E "^(full_${P2_RUN}|sp_${P2_RUN}|g2_${P2_RUN}_)" || true)
  [ -z "\$active" ] && break
  sleep 60
done
if [ ! -f "runs/full/$P2_RUN/models/twin-s-clock-w2w.onnx" ]; then
  echo "\$(date +%FT%T) ABORT after_bench: Phase 2 model missing!" >&2
  exit 1
fi
echo "\$(date +%FT%T) Phase 2 ($P2_RUN) settled. Submitting AFTER benchmark suite + auto-report..."
BENCH_TAG="$TAG" STAGE=after \
  P1_MODEL="runs/full/$P1_RUN/models/twin-s-clock-w2w.onnx" \
  P2_MODEL="runs/full/$P2_RUN/models/twin-s-clock-w2w.onnx" \
  bash cluster/bench_v9_suite.sh
EOF
  chmod +x "runs/campaign_${TAG}/trigger_after_bench.sh"

  p1_ids=$(tr '\n' ':' < "runs/full/$P1_RUN/jobs.txt" | sed 's/:$//')
  HO_ID=$(sbatch --parsable -A paceship-bughouse -q inferno -N1 -n1 --mem=4G -t 12:00:00 \
            --dependency="afterany:$p1_ids" -J "v9_handoff_p2" \
            -o "runs/campaign_${TAG}/handoff_p2_%j.log" "runs/campaign_${TAG}/handoff_p1_to_p2.sh")
  echo "Submitted Phase 1 -> Phase 2 -> After Benchmark handoff job: $HO_ID (v9_handoff_p2)"
  printf 'lb\t%s\nfb\t%s\nhandoff_p2\t%s\n' "$LB_ID" "$FB_ID" "$HO_ID" > "runs/campaign_${TAG}/campaign_jobs.tsv"
fi

echo "================================================================================"
echo " Campaign shipped! Monitor live status anytime on PACE with:"
echo "   squeue -u \$USER"
echo "   python3 cluster/league_pilot_status.py runs/full/$P1_RUN"
echo "   python3 cluster/league_pilot_status.py runs/full/$P2_RUN"
echo "   STAGE=report BENCH_TAG=$TAG bash cluster/bench_v9_suite.sh"
echo "================================================================================"
