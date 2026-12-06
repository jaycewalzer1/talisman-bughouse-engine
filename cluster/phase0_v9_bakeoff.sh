#!/bin/bash
# Phase 0 v9 architecture & throughput bakeoff (~100 GPU-hours on PACE):
#   DRY_RUN=1 bash cluster/phase0_v9_bakeoff.sh
#   BUILD=1 FAIRY_NNUE=1 bash cluster/phase0_v9_bakeoff.sh
#
# Runs/submits four zero-training Phase 0 validations before launching the 8,600 GPU-h v9 run:
#   1. Initializes twin-m-v9 (2.3M params, 9 blocks, 192 ch, dual cross-board attention, value_diff,
#      wide 130 planes, arrivals, wait, think_gain+timing, optimistic_policy_head) from it13 with
#      exact step-0 parity check (`python -m hivemind.wave2 init-v9`).
#   2. Submits a TensorRT/ONNX throughput + SmartPruningPermille benchmark job (`p0_bench_<TAG>`)
#      measuring ms_per_node of twin-s-clock-wide vs twin-m-v9 and searched-node savings under
#      SmartPruningPermille=1330.
#   3. Submits the 3-way real-rules search-tree bakeoff (`RULES=real`, equal clocks, 200 pairs = 400 games per arm
#      at `equal` k=110 and `free` k=160 + SmartPruningPermille=1330 vs stock upstream-it13):
#        - real_joint:        RealJointTree=true, DurativeTree=false
#        - collapsed_durative: DurativeTree=true, CollapseWaitNodes=true, OwnPaceBelowRoot=true
#        - durative_cont:     DurativeTree=true, Continuity=true
#   4. Optionally fetches Fairy-Stockfish Bughouse NNUE (`FAIRY_NNUE=1`) on the login node and submits
#      the Fairy build job (`fb_<TAG>`).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

TAG="${TAG:-v9p0}"
DRY_RUN="${DRY_RUN:-0}"
BUILD="${BUILD:-0}"
FAIRY_NNUE="${FAIRY_NNUE:-0}"
PAIRS="${PAIRS:-200}"
PARTS="${PARTS:-4}"
BASE_MS="${BASE_MS:-60000}"
SEED_BASE="${SEED_BASE:-7500}"
SMART_PRUNING="${SMART_PRUNING:-1330}"
W2="${PILOT_W2:-third_party/wave2-hivemind}"
W2PY="${PILOT_PY:-$W2/.venv/bin/python}"
case "$W2PY" in /*) ;; *) W2PY="$PWD/$W2PY" ;; esac
OUT_ROOT="${PHASE0_ROOT:-runs/phase0/$TAG}"

for v in DRY_RUN BUILD FAIRY_NNUE; do
  case "${!v}" in 0|1) ;; *) echo "phase0_v9_bakeoff: $v must be 0 or 1" >&2; exit 1 ;; esac
done
for v in PAIRS PARTS BASE_MS SEED_BASE SMART_PRUNING; do
  case "${!v}" in ''|*[!0-9]*) echo "phase0_v9_bakeoff: $v must be a whole number" >&2; exit 1 ;; esac
done
[ "$PARTS" -ge 1 ] && [ $((PAIRS % PARTS)) -eq 0 ] || { echo "PAIRS ($PAIRS) must divide evenly across PARTS ($PARTS)" >&2; exit 1; }

sb() {
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN sbatch $*" >&2; echo "dry$RANDOM"; else sbatch "$@"; fi
}

V9_ONNX="$W2/engine/models/twin-m-v9.onnx"
V9_PT="$W2/artifacts/distill/twin-m-v9/twin-m-v9.pt"
ENGINE_REF=$(git -C "$W2" rev-parse HEAD)

echo "phase0 v9 bakeoff: out=$OUT_ROOT engine=$ENGINE_REF pairs=$PAIRS parts=$PARTS base_ms=$BASE_MS smart_pruning=$SMART_PRUNING"

# 1. Build (optional) + Fairy NNUE prep (optional)
deps=()
B=""
if [ "$BUILD" = 1 ]; then
  build_wrap="cd $PWD && CMAKE_BUILD_PARALLEL_LEVEL=2 bash cluster/build.sh && bash -c '. cluster/env.sh && bash cluster/build_sp1.sh'"
  B=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=64G --gres=gpu:rtx_6000:1 -t 4:00:00 \
        -J "lb_$TAG" -o "lb_${TAG}_%j.log" --wrap "$build_wrap")
  deps+=("$B")
  echo "build: $B (lb_$TAG)"
fi

if [ "$FAIRY_NNUE" = 1 ]; then
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: FAIRY_FETCH_NNUE=1 DRY_RUN=1 bash cluster/build_fairy.sh" >&2
    FAIRY_FETCH_NNUE=1 DRY_RUN=1 bash cluster/build_fairy.sh
  else
    git submodule update --init third_party/Fairy-Stockfish
    curl -fsSL "https://drive.usercontent.google.com/download?id=1qZVSzm5G_KRc33YCqmsPM6Ayxo3CI4ME&export=download&confirm=t" \
      -o third_party/Fairy-Stockfish/src/bughouse-cd8cceab93fe.nnue.tmp
    mv third_party/Fairy-Stockfish/src/bughouse-cd8cceab93fe.nnue.tmp \
       third_party/Fairy-Stockfish/src/bughouse-cd8cceab93fe.nnue
  fi
  FB=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=32G --gres=gpu:rtx_6000:1 -t 1:00:00 \
         -J "fb_$TAG" -o "fb_${TAG}_%j.log" --wrap "cd $PWD && FAIRY_NO_FETCH=1 bash cluster/build_fairy.sh")
  echo "fairy build + nnue: $FB (fb_$TAG)"
fi

# 2. Initialize twin-m-v9 from it13 (Net2Wider + Net2Deeper step-0 parity)
if [ ! -f "$V9_ONNX" ] || [ ! -f "$V9_PT" ]; then
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: (cd $W2 && $W2PY -m hivemind.wave2 init-v9 --name twin-m-v9)" >&2
  else
    (cd "$W2" && "$W2PY" -m hivemind.wave2 init-v9 --name twin-m-v9)
  fi
fi

dep_arg=()
if [ "${#deps[@]}" -gt 0 ]; then
  dep_arg=("--dependency=afterok:$(IFS=:; echo "${deps[*]}")")
fi

# 3. GPU throughput & SmartPruningPermille benchmark
mkdir -p "$PWD/$OUT_ROOT"
bench_wrap="cd $PWD && . cluster/env.sh && .venv/bin/python -c '
import json
from arena.players.upstream import WAVE2_BINARY, measure_upstream_ms_per_node
w_s = \"$PWD/$W2/engine/models/twin-s-clock-wide.onnx\"
w_m = \"$PWD/$V9_ONNX\"
res = {}
for label, model in ((\"twin-s-wide\", w_s), (\"twin-m-v9\", w_m)):
    ms = measure_upstream_ms_per_node(nodes=800, repeats=12, warm_ms=3000, binary=WAVE2_BINARY, model=model)
    ms_sp = measure_upstream_ms_per_node(nodes=800, repeats=12, warm_ms=1000, binary=WAVE2_BINARY, model=model,
                                         options={\"SmartPruningPermille\": \"$SMART_PRUNING\"})
    res[label] = {\"ms_per_node\": round(ms, 5), \"ms_per_node_smart_pruned\": round(ms_sp, 5)}
print(json.dumps(res, indent=2))
open(\"$PWD/$OUT_ROOT/bench.json\", \"w\").write(json.dumps(res, indent=2) + \"\\n\")
'"
BENCH_ID=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=32G --gres=gpu:rtx_6000:1 -t 01:00:00 \
             ${dep_arg[@]+"${dep_arg[@]}"} -J "p0_bench_$TAG" -o "$OUT_ROOT/bench_%j.log" --wrap "$bench_wrap")
echo "throughput benchmark: $BENCH_ID -> $OUT_ROOT/bench.json"

# 4. 3-way search architecture bakeoff under real bughouse rules (equal k=110 & free k=160+smart_pruning)
submit_bakeoff_arm() {
  local mode="$1" base_json="$2"
  for regime in equal free; do
    local ckw
    if [ "$regime" = equal ]; then
      ckw=$($W2PY -c 'import json, sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=110, opp_sit_pace="observed"); print(json.dumps(d))' "$base_json" "$PWD/$V9_ONNX")
    else
      ckw=$($W2PY -c 'import json, sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=160, opp_sit_pace="observed", smart_pruning_permille=int(sys.argv[3])); print(json.dumps(d))' "$base_json" "$PWD/$V9_ONNX" "$SMART_PRUNING")
    fi
    for k in $(seq "$PARTS"); do
      local dir="$OUT_ROOT/$mode/$regime/part$k"
      [ "$DRY_RUN" = 1 ] || mkdir -p "$dir"
      local vars=(NAME="${dir#runs/}" ENGINE_REF="$ENGINE_REF" OPPONENT=upstream-it13 CONTENDER_KW="$ckw"
                  BASE_MS="$BASE_MS" PAIRS=$((PAIRS / PARTS)) SEED=$((SEED_BASE + k))
                  POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES=real MEASURE=1 MEASURE_NODES=800
                  "WARM_KINDS=upstream wave2" MEASURE_WARM_MS=3000 MEASURE_REPEATS=10)
      if [ "$DRY_RUN" = 1 ]; then
        printf 'DRY_RUN'; printf ' %q' "${vars[@]}" sbatch --parsable ${dep_arg[@]+"${dep_arg[@]}"} \
          -J "p0_${TAG}_${mode}_${regime}_p$k" -t 05:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch; echo
      else
        id=$(env "${vars[@]}" sbatch --parsable ${dep_arg[@]+"${dep_arg[@]}"} \
               -J "p0_${TAG}_${mode}_${regime}_p$k" -t 05:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch)
        echo "bakeoff $mode/$regime part$k: $id"
      fi
    done
  done
}

REAL_BASE='{"sit_gate":false,"sit_plane":"always","flag_loss":true,"blockable_check_not_mate":true,"fifty_move_draw":false}'
submit_bakeoff_arm "real_joint" \
  "{\"durative_tree\":false,\"real_joint_tree\":true,${REAL_BASE#\{}"
submit_bakeoff_arm "collapsed_durative" \
  "{\"durative_tree\":true,\"collapse_wait_nodes\":true,\"own_pace_below_root\":true,${REAL_BASE#\{}"
submit_bakeoff_arm "durative_cont" \
  "{\"durative_tree\":true,\"continuity\":true,${REAL_BASE#\{}"

echo "phase0 v9 bakeoff submitted under $OUT_ROOT"
