#!/bin/bash
#SBATCH -J real_sp_bench -A paceship-bughouse -q inferno
#SBATCH -N1 -n6 --mem=32G --gres=gpu:rtx_6000:1 -t 01:30:00
#SBATCH -o real_sp_bench_%j.log
# Strength plan P0 (docs/strength_plan_2026-11-28.md 3, "What would make it fail" 2): real-rules self-play games per
# GPU-hour on the WIDE network (it13 widened, engine/models/twin-s-clock-wide.onnx), short. The command is the one
# rl-loop runs for a self-play segment under --real-rules --pace (cluster/wave2_selfplay_bench.py
# --wave2-extra=--real-rules --pace: the durative tree, no sit gate, sit plane always, no sit-off, flag loss, a blockable check is
# not mate, no fifty-move draw; pace k log-uniform 80:400), on the allocation a self-play segment gets (one RTX 6000,
# 6 cores, PARALLEL_GAMES games at once on build-sp1 with TensorRT). The figure the launchers plan with (726 games per
# GPU-hour, cluster/gpu_budget.py) is a v3-tree, 800-node bench; this one replaces it for real-rules runs.
#   sbatch cluster/real_selfplay_bench.sbatch                  # BENCH_GAMES 120 on the wide net, about 30-45 min
#   DRY_RUN=1 bash cluster/real_selfplay_bench.sbatch          # print the bench command, run nothing
# Writes OUT/<width>[_<job>]/bench.json (end-to-end and steady games per GPU-hour, games, exit, engine args) and
# prints it. Settings: OUT (runs/cluster/real_selfplay_bench), BENCH_GAMES (120), WIDTHS ("wide"; "narrow wide" for
# both), PARALLEL_GAMES (6), SEED (7101), REAL_EXTRA ("--real-rules": the rl-loop wave 2 flags), PACE (1: --pace;
# 0 without), ENGINE (build-sp1/hivemind under the fork's engine/).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"
[ -n "${SLURM_JOB_ID:-}" ] && source cluster/env.sh

OUT="${OUT:-runs/cluster/real_selfplay_bench}"
W2="$PWD/third_party/wave2-hivemind"
W2PY="$W2/.venv/bin/python"
PACE="${PACE:-1}"
case "$PACE" in 0|1) ;; *) echo "PACE is 0 or 1" >&2; exit 2 ;; esac
case "${BENCH_GAMES:-120}" in ''|*[!0-9]*|0) echo "BENCH_GAMES must be a positive whole number" >&2; exit 2 ;; esac
EXTRA="${REAL_EXTRA:---real-rules}"
case " $EXTRA " in *" --real-rules "*) ;; *) echo "REAL_EXTRA must keep --real-rules (this is the real-rules bench)" >&2; exit 2 ;; esac
echo "commit $(git rev-parse HEAD)  wave2 $(git -C "$W2" rev-parse HEAD 2>/dev/null || echo none)  pin $(cat cluster/wave2_engine.ref)"
command -v nvidia-smi >/dev/null && nvidia-smi -L

code=0
for width in ${WIDTHS:-wide}; do
  case "$width" in narrow|wide) ;; *) echo "unknown width '$width' (narrow, wide)" >&2; exit 2 ;; esac
  dir="$OUT/$width"
  # a resubmitted bench keeps the earlier folder and measures again next to it
  [ -e "$dir" ] && dir="${dir}_${SLURM_JOB_ID:-local_$$}"
  # --wave2-extra=...: the value starts with "--", which argparse would read as an option of its own
  cmd=("$W2PY" cluster/wave2_selfplay_bench.py "--wave2-extra=$EXTRA" --width "$width" --games "${BENCH_GAMES:-120}"
       --parallel-games "${PARALLEL_GAMES:-6}" --seed "${SEED:-7101}" --out "$dir")
  [ "$PACE" = 1 ] && cmd+=(--pace)
  [ -n "${ENGINE:-}" ] && cmd+=(--engine "$ENGINE")
  if [ "${DRY_RUN:-0}" = 1 ]; then
    printf 'DRY_RUN'; printf ' %q' "${cmd[@]}"; echo
    continue
  fi
  echo; echo "=== real rules, $width: ${BENCH_GAMES:-120} games into $dir"
  "${cmd[@]}" || code=1
done
exit $code
