#!/bin/bash
#SBATCH -J sprt_repeat -A paceship-bughouse -q inferno
#SBATCH -N1 -n1 --mem=2G -t 24:00:00
#SBATCH -o sprt_repeat_%j.log
# Calls the SPRT harness (cluster/sprt_match.sh) again and again until it decides: an LLR bound or its game cap
# (SPRT_MAX_GAMES, which the harness counts as a reject), i.e. until OUT/done. docs/wave2_local_check.md 15.5 noted
# that the repeat calls had no wrapper; this is it. CPU only: the games are the harness's eval.sbatch jobs.
#   bash cluster/sprt_repeat.sh OUT CANDIDATE.onnx CONTROL.onnx              # loops here (a login-node screen/tmux)
#   SPRT_REPEAT_SBATCH=1 bash cluster/sprt_repeat.sh OUT CAND CTRL           # submits this script as a CPU job that loops
#   DRY_RUN=1 bash cluster/sprt_repeat.sh OUT CAND CTRL                      # one harness call (DRY_RUN=1 there too)
# Every SPRT_* setting of the harness passes through unchanged (the harness refuses a change of settings in OUT).
# Wrapper settings: SPRT_REPEAT_INTERVAL (600 s between calls), SPRT_REPEAT_MAX_HOURS (48: give up, exit 3, OUT not
# decided), SPRT_REPEAT_MAX_FAILS (3 harness failures in a row: exit 1). OUT/STOP stops the harness submitting; this
# wrapper still waits for the parts in flight to finish and the harness to decide, or for MAX_HOURS.
# Exit: 0 decided (OUT/decision.json; cluster/sprt_match.py status OUT prints it), 1 the harness kept failing,
# 2 usage, 3 the wrapper's time cap. Local checks only: SPRT_MATCH_SCRIPT (the harness), SPRT_STATUS_PY.
set -uo pipefail
OUT="${1:-}"; CAND="${2:-}"; CTRL="${3:-}"
[ -n "$OUT" ] && [ -n "$CAND" ] && [ -n "$CTRL" ] || { echo "usage: sprt_repeat.sh OUT CANDIDATE.onnx CONTROL.onnx" >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}" || exit 2
HARNESS="${SPRT_MATCH_SCRIPT:-cluster/sprt_match.sh}"
INTERVAL="${SPRT_REPEAT_INTERVAL:-600}"
MAX_HOURS="${SPRT_REPEAT_MAX_HOURS:-48}"
MAX_FAILS="${SPRT_REPEAT_MAX_FAILS:-3}"
for v in INTERVAL MAX_HOURS MAX_FAILS; do
  case "${!v}" in ''|*[!0-9]*) echo "sprt_repeat: $v must be a whole number, not '${!v}'" >&2; exit 2 ;; esac
done
status() {
  if [ -n "${SPRT_STATUS_PY:-}" ]; then "$SPRT_STATUS_PY" status "$OUT"
  else .venv/bin/python cluster/sprt_match.py status "$OUT"; fi 2>/dev/null || true
}

if [ "${SPRT_REPEAT_SBATCH:-0}" = 1 ]; then
  label="${SPRT_LABEL:-$(basename "$OUT")}"
  cmd=(sbatch --parsable -J "sprtw_$label" -o "sprtw_${label}_%j.log" cluster/sprt_repeat.sh "$OUT" "$CAND" "$CTRL")
  if [ "${DRY_RUN:-0}" = 1 ]; then printf 'DRY_RUN'; printf ' %q' "${cmd[@]}"; echo; exit 0; fi
  id=$(env -u SPRT_REPEAT_SBATCH "${cmd[@]}") || { echo "sprt_repeat: sbatch failed" >&2; exit 1; }
  echo "sprt_repeat: submitted $id (sprtw_$label): calls the harness every $INTERVAL s until $OUT/done"
  exit 0
fi

if [ "${DRY_RUN:-0}" = 1 ]; then
  DRY_RUN=1 bash "$HARNESS" "$OUT" "$CAND" "$CTRL"
  echo "DRY_RUN: would call $HARNESS again every $INTERVAL s until $OUT/done (cap $MAX_HOURS h, $MAX_FAILS failures in a row)"
  exit 0
fi

start=$SECONDS; fails=0; calls=0
while :; do
  calls=$((calls + 1))
  if bash "$HARNESS" "$OUT" "$CAND" "$CTRL"; then fails=0
  else
    fails=$((fails + 1))
    echo "sprt_repeat: harness call $calls failed ($fails in a row)" >&2
    [ "$fails" -ge "$MAX_FAILS" ] && { echo "sprt_repeat: $fails failures in a row; stopped (OUT not decided)" >&2; exit 1; }
  fi
  if [ -e "$OUT/done" ]; then
    echo "sprt_repeat: decided after $calls calls"; status
    exit 0
  fi
  if [ $((SECONDS - start)) -ge $((MAX_HOURS * 3600)) ]; then
    echo "sprt_repeat: $MAX_HOURS h and not decided; stopped (the parts in flight keep running)" >&2; status
    exit 3
  fi
  sleep "$INTERVAL"
done
