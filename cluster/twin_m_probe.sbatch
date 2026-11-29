#!/bin/bash
#SBATCH -J twin_m_probe -A paceship-bughouse -q inferno
#SBATCH -N1 -n6 --mem=32G --gres=gpu:rtx_6000:1 -t 01:00:00
#SBATCH -o twin_m_probe_%j.log
# Strength plan P0, rank 13 (docs/strength_plan_2026-11-28.md): ms per searched node of an untrained twin-m in the
# wave 2 TensorRT build (build-ninja), against the wide twin-s it13 on the same GPU, warm-measured (about 1 GPU-hour
# with the TensorRT engine builds). Decide afterwards: the plan skips twin-m unless it costs at most BAR (1.2) times
# twin-s's ms/node.
#   sbatch cluster/twin_m_probe.sbatch
#   DRY_RUN=1 bash cluster/twin_m_probe.sbatch        # print the two commands, run nothing
# Writes OUT/<size>.pt, OUT/<size>.onnx, OUT/<size>.json (cluster/twin_m_probe.py make) and OUT/probe.json (measure:
# ms/node of each, the ratio to the base, within_bar). Settings: OUT (runs/cluster/twin_m_probe_<job id or local_<pid>>),
# SIZE (twin-m), LIKE (the wide it13 checkpoint: its variant), BASE (engine/models/twin-s-clock-wide.onnx under the
# fork), NODES (800), REPEATS (10), WARM_MS (3000), BAR (1.2), WAVE2_BINARY (arena's default: build-ninja/hivemind.bin).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
[ -n "${SLURM_JOB_ID:-}" ] && source cluster/env.sh

W2="$PWD/third_party/wave2-hivemind"
W2PY="$W2/.venv/bin/python"
PY=.venv/bin/python
OUT="${OUT:-runs/cluster/twin_m_probe_${SLURM_JOB_ID:-local_$$}}"
SIZE="${SIZE:-twin-m}"
LIKE="${LIKE:-$W2/artifacts/distill/twin-s-clock-wide/twin-s-clock-wide.pt}"
BASE="${BASE:-$W2/engine/models/twin-s-clock-wide.onnx}"
for v in NODES REPEATS WARM_MS; do
  case "${!v:-1}" in *[!0-9]*) echo "$v must be a whole number" >&2; exit 2 ;; esac
done
make=("$W2PY" cluster/twin_m_probe.py make --out "$OUT" --size "$SIZE" --like "$LIKE")
measure=("$PY" cluster/twin_m_probe.py measure --models "$OUT/$SIZE.onnx" "$BASE" --out "$OUT/probe.json"
         --nodes "${NODES:-800}" --repeats "${REPEATS:-10}" --warm-ms "${WARM_MS:-3000}" --bar "${BAR:-1.2}")
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf 'DRY_RUN'; printf ' %q' "${make[@]}"; echo
  printf 'DRY_RUN'; printf ' %q' "${measure[@]}"; echo
  exit 0
fi
echo "commit $(git rev-parse HEAD)  wave2 $(git -C "$W2" rev-parse HEAD)  pin $(cat cluster/wave2_engine.ref)"
command -v nvidia-smi >/dev/null && nvidia-smi -L
[ -f "$LIKE" ] || { echo "no $LIKE (python -m hivemind.wave2 widen makes it)" >&2; exit 1; }
[ -f "$BASE" ] || { echo "no $BASE (python -m hivemind.wave2 widen makes it)" >&2; exit 1; }
mkdir -p "$OUT"
"${make[@]}" || exit 1
# The first start of each network builds its TensorRT engine file (~200 s): keep it out of the measurement.
for m in "$OUT/$SIZE.onnx" "$BASE"; do $PY cluster/warm_engine.py --kind wave2 --model "$m" || exit 1; done
"${measure[@]}"
