#!/bin/bash
# Builds extra wave 2 engines that differ only in the compile-time search-worker count (-DHIVEMIND_SEARCH_WORKERS),
# one build dir per count: third_party/wave2-hivemind/engine/build-w<N>/hivemind. Search workers are a build option,
# not a UCI option, so a workers x batch SPRT (docs/strength_plan_2026-11-28.md, rank 4) needs one binary per value.
# Default counts 1 2 8 (the stock build is 4). Each dir is stamped with the wave2-hivemind commit it was built from
# (build-w<N>/.talisman_commit) and rebuilt only when that commit's engine/ tree differs, as cluster/build_sp1.sh does.
#   bash cluster/build_workers.sh [W2 dir, default third_party/wave2-hivemind]
# Environment:
#   WORKERS="1 2 8"   the worker counts (each 1..64)
#   DRY_RUN=1         print what would be built (the cmake commands) and build nothing
#   CMAKE_BUILD_PARALLEL_LEVEL (default 2) compile jobs
# TensorRT under Slurm (source cluster/env.sh first: TensorRT_DIR, CUDA_TOOLKIT_ROOT_DIR), ONNX Runtime elsewhere.
# Nothing here submits a job; it only configures and builds.
set -uo pipefail
W2="${1:-third_party/wave2-hivemind}"
JOBS="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
WORKERS="${WORKERS:-1 2 8}"
DRY="${DRY_RUN:-0}"
want=$(git -C "$W2" rev-parse HEAD) || { echo "build_workers: $W2 is not a git checkout" >&2; exit 1; }

for n in $WORKERS; do
  case "$n" in ''|*[!0-9]*) echo "build_workers: worker count '$n' is not a whole number" >&2; exit 2 ;; esac
  if [ "$n" -lt 1 ] || [ "$n" -gt 64 ]; then
    echo "build_workers: worker count $n is outside 1..64" >&2; exit 2
  fi
done

if [ -n "${SLURM_JOB_ID:-}" ]; then
  BACKEND=(-DHIVEMIND_BACKEND=tensorrt -DTensorRT_DIR="${TensorRT_DIR:-}"
           -DCUDA_TOOLKIT_ROOT_DIR="${CUDA_TOOLKIT_ROOT_DIR:-}" -DHIVEMIND_NATIVE_ARCH=OFF)
else
  BACKEND=(-DHIVEMIND_BACKEND=onnxruntime -DONNXRuntime_ROOT="${ONNXRuntime_ROOT:-/opt/homebrew/opt/onnxruntime}")
fi

status=0
for n in $WORKERS; do
  dir="build-w$n"
  out="$W2/engine/$dir"
  stamp="$out/.talisman_commit"
  built=$(cat "$stamp" 2>/dev/null || true)
  if [ -x "$out/hivemind" ] && [ "$built" = "$want" ]; then
    echo "$dir up to date at $want"
    continue
  fi
  if [ -x "$out/hivemind" ] && [ -n "$built" ] && git -C "$W2" diff --quiet "$built" "$want" -- engine 2>/dev/null; then
    echo "$dir built at $built has the same engine/ as $want: restamped, no rebuild"
    [ "$DRY" = 1 ] || echo "$want" > "$stamp"
    continue
  fi
  configure=(cmake --preset ninja-release -B "$dir" -DHIVEMIND_SEARCH_WORKERS="$n" -DHIVEMIND_USE_CCACHE=OFF
             "${BACKEND[@]}")
  build=(cmake --build "$dir" --target hivemind -j "$JOBS")
  if [ "$DRY" = 1 ]; then
    echo "dry run: (cd $W2/engine && ${configure[*]} && ${build[*]})  # $n workers at $want"
    continue
  fi
  echo "== building $dir ($n search workers) at $want ($JOBS jobs; was ${built:-unstamped or missing})"
  exec 9>"$W2/engine/.build-w$n.lock"
  command -v flock >/dev/null && flock 9   # PACE has flock; the Mac does not
  if (cd "$W2/engine" && "${configure[@]}" && "${build[@]}"); then
    echo "$want" > "$stamp"
  else
    echo "build_workers: $dir build failed" >&2
    status=1
  fi
  exec 9>&-
done
exit "$status"
