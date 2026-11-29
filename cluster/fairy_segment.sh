#!/bin/bash
# One exploiter self-play segment against Fairy-Stockfish at equal pace (docs/custom_engine_spec_v8_exploiters.md
# 6.3): rl-loop --exploit fairy runs it for each planned external segment, from the repo root.
#   bash cluster/fairy_segment.sh SEGMENT_DIR DATA_DIR GENERATOR SEED GAMES WAVE2_JSON
# Env: FAIRY_K (110: both teams think at most own clock / K), FAIRY_THREADS (2 per Fairy seat process),
# FAIRY_WORKERS (1 game at a time), FAIRY_BASE_MS (60000), FAIRY_RULES (v3, or real: docs/real_rules.md), FAIRY_BINARY (default the submodule build,
# third_party/Fairy-Stockfish/src/stockfish; cluster/build_fairy.sh builds it), WAVE2_BINARY (default the arena's),
# DRY_RUN=1 (print the command, run nothing).
# Out: HDST chunks DATA_DIR/fairy_<SEED>_<game>.dst, SEGMENT_DIR/games.jsonl, ms_per_node.json and, last,
# segment.json. Exit 0 only when all GAMES are played (a finished segment exits 0 at once); resumable: run it again.
# Refuses (exit 2) with fewer than FAIRY_WORKERS x 2 x FAIRY_THREADS + 2 cores (spec v8 6.6).
set -euo pipefail
usage() { echo "usage: fairy_segment.sh SEGMENT_DIR DATA_DIR GENERATOR SEED GAMES WAVE2_JSON" >&2; exit 2; }
[ $# -eq 6 ] || usage
abs() { case "$1" in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
SEG=$(abs "$1"); DATA=$(abs "$2"); GEN=$(abs "$3"); SEED="$4"; GAMES="$5"; W2J=$(abs "$6")
cd "$(dirname "$0")/.." || exit 1
K="${FAIRY_K:-110}"
THREADS="${FAIRY_THREADS:-2}"
WORKERS="${FAIRY_WORKERS:-1}"
BASE_MS="${FAIRY_BASE_MS:-60000}"
for v in SEED GAMES THREADS WORKERS BASE_MS; do
  case "${!v}" in ''|*[!0-9]*) echo "fairy_segment: $v must be a whole number, not '${!v}'" >&2; exit 2 ;; esac
done
case "$K" in ''|*[!0-9.]*) echo "fairy_segment: FAIRY_K must be a number, not '$K'" >&2; exit 2 ;; esac
[ "$GAMES" -ge 1 ] && [ "$THREADS" -ge 1 ] && [ "$WORKERS" -ge 1 ] || { echo "fairy_segment: GAMES, FAIRY_THREADS and FAIRY_WORKERS must be >= 1" >&2; exit 2; }
[ -f "$GEN" ] || { echo "fairy_segment: no generator network at $GEN" >&2; exit 1; }
[ -f "$W2J" ] || { echo "fairy_segment: no wave2 options file at $W2J" >&2; exit 1; }
FAIRY="${FAIRY_BINARY:-third_party/Fairy-Stockfish/src/stockfish}"
[ -x "$FAIRY" ] || { echo "fairy_segment: no Fairy-Stockfish binary at $FAIRY (bash cluster/build_fairy.sh)" >&2; exit 1; }
FAIRY=$(abs "$FAIRY")

# Spec v8 6.6: the Fairy team's cores plus 2 for our engine and Python, per game at a time.
need=$((WORKERS * 2 * THREADS + 2))
have=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 0)
if [ "$have" -lt "$need" ]; then
  echo "fairy_segment: refused: $WORKERS game(s) x 2 Fairy seats x $THREADS threads + 2 need $need cores, this job has $have" >&2
  exit 2
fi

if [ -f "$SEG/segment.json" ] && .venv/bin/python -c '
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("games") == int(sys.argv[2]) else 1)' "$SEG/segment.json" "$GAMES" 2>/dev/null; then
  echo "fairy_segment: $SEG is complete ($GAMES games)"; exit 0
fi

cmd=(.venv/bin/python -m arena.fairy_selfplay --segment-dir "$SEG" --data-dir "$DATA" --generator "$GEN"
     --seed "$SEED" --games "$GAMES" --wave2-json "$W2J" --k "$K" --threads "$THREADS" --workers "$WORKERS"
     --base-ms "$BASE_MS" --fairy-binary "$FAIRY" --rules "${FAIRY_RULES:-v3}")
[ -n "${WAVE2_BINARY:-}" ] && cmd+=(--wave2-binary "$(abs "$WAVE2_BINARY")")
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf 'DRY_RUN'; printf ' %q' "${cmd[@]}"; echo
  exit 0
fi
mkdir -p "$SEG" "$DATA"
echo "fairy_segment: $GAMES games vs Fairy at k $K, $THREADS threads x 2 seats, $WORKERS at a time, base $BASE_MS ms, cores $have, fairy $FAIRY"
exec "${cmd[@]}"
