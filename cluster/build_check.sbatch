#!/bin/bash
#SBATCH -J bc_check -A paceship-bughouse -q inferno
#SBATCH -N1 -n6 --mem=32G --gres=gpu:rtx_6000:1 -t 02:00:00
#SBATCH -o bc_check_%j.log
# One build check of cluster/queue_build_checks.sh (docs/time_strength_runs.md section 12). CHECK names the check,
# DIR the stamp folder runs/build_checks/<stamp>; the check writes exactly one line to DIR/<CHECK>.result:
#   PASS|FAIL|SKIP<TAB><check><TAB><seconds><TAB><detail>
# and keeps its files under DIR/<CHECK>/ and its log in DIR/logs/<CHECK>.log. The job exits 1 on FAIL (so nothing
# waits on a failed build), 0 on PASS or SKIP. cluster/build_checks_status.py tabulates the lines.
#   build          cluster/build.sh (stock, clock, upstream and wave 2 engines; the wave 2 ctest, the wave 2 parity
#                  vs ONNX Runtime) then cluster/build_sp1.sh; the ctest summary lines go into the detail
#   wait_head      cluster/think_gain_check.sbatch WAIT_PROBE=1 WAIT_FP16=1 on build-sp1 (TensorRT): the think_gain
#                  head, the wait head (zero wait = it13, random probe vs ONNX Runtime, UseWaitHead applies it), and
#                  the same probe pre-converted to an FP16 ONNX with a wait output (the engine's "already FP16" path)
#   parity         cluster/engine_parity.py compare: raw network output (UCI policy: value, WDL, every prior) of the
#                  4-worker build-ninja, the 1-worker build-sp1 and stock upstream on the real it13 network, default
#                  options, within PARITY_TOL (default 0.001; 0 = bit-exact) of the first
#   selfplay_bench cluster/real_selfplay_bench.sbatch (real rules, pace, wide net): games per GPU-hour, also appended
#                  to runs/budget/real_selfplay_rate.tsv for cluster/gpu_budget.py --rate-per-hour-r
#   twin_m         cluster/twin_m_probe.sbatch: twin-m vs twin-s wide warm ms/node (within_bar is reported, not judged)
#   hoarding       HOARD_PAIRS (50) colour-swapped pairs at 60 s, real rules: it13 widened in our engine (pool
#                  contender, real-rules options, k 110) vs stock upstream-it13, then tools/hoarding_diagnosis.py:
#                  the real-rules drop-rate reference (strength plan critique 17), DIR/hoarding/reference.json
#   sprt           cluster/sprt_repeat.sh on a short head-to-head (it13 widened vs itself, real rules, SPRT_PART_PAIRS
#                  10, SPRT_MAX_GAMES 40): passes when the harness decides (bound or cap) and writes decision.json.
#                  Submit it CPU-only: the games are eval.sbatch jobs the harness submits
#   mini, mini_*   RUN_ROOT (runs/full/<RUN>) after a 1-iteration mini run: PASS when rl-it1 has iteration.done and
#                  every flag in EXPECT (|-separated) appears in a marker under rl-it1 (stages, segment markers)
# Local checks: DRY_RUN=1 prints the command of the check and writes nothing.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}" || exit 1
CHECK="${CHECK:?set CHECK}"
DIR="${DIR:?set DIR (runs/build_checks/<stamp>)}"
DRY_RUN="${DRY_RUN:-0}"
W2="${W2:-$PWD/third_party/wave2-hivemind}"
PY=.venv/bin/python
WIDE_ONNX="${WIDE_ONNX:-$W2/engine/models/twin-s-clock-wide.onnx}"
IT13_ONNX="${IT13_ONNX:-$W2/engine/models/twin-s-clock-it13.onnx}"
UPSTREAM_BIN="${UPSTREAM_BIN:-third_party/upstream-hivemind/engine/build-ninja/hivemind.bin}"
case "$DIR" in /*) ;; *) DIR="$PWD/$DIR" ;; esac
[ -n "${SLURM_JOB_ID:-}" ] && [ "$DRY_RUN" != 1 ] && [ -f cluster/env.sh ] && source cluster/env.sh

result() {  # status, detail
  printf '%s\t%s\t%s\t%s\n' "$1" "$CHECK" "$((SECONDS - start))" "$2" > "$DIR/$CHECK.result.tmp"
  mv "$DIR/$CHECK.result.tmp" "$DIR/$CHECK.result"
  echo "$CHECK: $1 ($2)"
  [ "$1" = FAIL ] && exit 1
  exit 0
}
run() {  # the check's command, output to its log (and here)
  if [ "$DRY_RUN" = 1 ]; then printf 'DRY_RUN %s:' "$CHECK"; printf ' %q' "$@"; echo; exit 0; fi
  "$@" 2>&1 | tee -a "$LOG"
  return "${PIPESTATUS[0]}"
}
start=$SECONDS
mkdir -p "$DIR/logs" "$DIR/$CHECK" 2>/dev/null || true
LOG="$DIR/logs/$CHECK.log"
[ "$DRY_RUN" = 1 ] || echo "check $CHECK  commit $(git rev-parse HEAD)  wave2 $(git -C "$W2" rev-parse HEAD 2>/dev/null)  job ${SLURM_JOB_ID:-local}" > "$LOG"
# A check job that is cut off (time limit) leaves no result: the status tool reads that from sacct.
trap '[ -f "$DIR/$CHECK.result" ] || [ "$DRY_RUN" = 1 ] || printf "FAIL\t%s\t%s\tkilled or crashed before a result\n" "$CHECK" "$((SECONDS - start))" > "$DIR/$CHECK.result"' EXIT

case "$CHECK" in
build)
  run bash -c "CMAKE_BUILD_PARALLEL_LEVEL=\${CMAKE_BUILD_PARALLEL_LEVEL:-2} bash cluster/build.sh && . cluster/env.sh && bash cluster/build_sp1.sh"
  rc=$?
  summary=$(grep -E "tests passed, [0-9]+ tests failed out of|wave2 check:" "$LOG" | tr '\n' ';' | sed 's/;$//')
  [ "$rc" = 0 ] && result PASS "build.sh + build_sp1.sh ok; ${summary:-no ctest summary in the log}"
  result FAIL "exit $rc; ${summary:-no ctest summary in the log}; see logs/build.log" ;;
wait_head)
  run env OUT="$DIR/wait_head" ENGINE="$W2/engine/build-sp1/hivemind" WAIT_PROBE=1 WAIT_FP16=1 \
    bash cluster/think_gain_check.sbatch
  rc=$?
  detail=$($PY -c 'import json, sys; d = json.load(open(sys.argv[1]))
print(", ".join(f"{c[\"check\"]} {c[\"status\"]}" for c in d["checks"]))' "$DIR/wait_head/think_check.json" 2>/dev/null)
  [ "$rc" = 0 ] && result PASS "${detail:-ok}"
  result FAIL "exit $rc: ${detail:-no think_check.json}" ;;
parity)
  bins=${PARITY_BINARIES:-"$W2/engine/build-ninja/hivemind $W2/engine/build-sp1/hivemind $UPSTREAM_BIN"}
  # shellcheck disable=SC2086  # one path each
  run "$PY" cluster/engine_parity.py compare --model "$IT13_ONNX" --positions "${PARITY_POSITIONS:-200}" \
    --tol "${PARITY_TOL:-0.001}" --out "$DIR/parity" $(printf -- '--binary %s ' $bins)
  # tol 0.001, not 0: build-sp1's own TensorRT engine file differed from build-ninja's on 13/200 positions by at most
  # 1.3e-4 with no move-set mismatch in job 16460748 (stock upstream stayed 200/200 bit-exact); detail keeps the counts.
  rc=$?
  detail=$($PY - "$DIR/parity/parity.json" 2>/dev/null <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("; ".join(f"{p['binary'].split('/engine/')[-1]}: {p['exact']}/{p['positions']} exact, max diff {p['max_diff']:.2e}"
                for p in d["pairs"]))
EOF
  )
  [ "$rc" = 0 ] && result PASS "${detail:-ok}"
  result FAIL "exit $rc: ${detail:-no parity.json}" ;;
selfplay_bench)
  run env OUT="$DIR/selfplay_bench" bash cluster/real_selfplay_bench.sbatch
  rc=$?
  bench=$(ls "$DIR"/selfplay_bench/wide*/bench.json 2>/dev/null | head -1)
  read -r r rs < <($PY -c 'import json, sys; d = json.load(open(sys.argv[1]))
print(d.get("games_per_gpu_hour"), d.get("games_per_gpu_hour_steady"))' "$bench" 2>/dev/null) || true
  if [ "$rc" = 0 ] && [ -n "${r:-}" ] && [ "$r" != None ]; then
    mkdir -p runs/budget
    [ -f runs/budget/real_selfplay_rate.tsv ] || printf 'time\tpin\tgames_per_gpu_hour\tsteady\tbench\n' > runs/budget/real_selfplay_rate.tsv
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date +%FT%T)" "$(git -C "$W2" rev-parse --short HEAD)" "$r" "$rs" "$bench" >> runs/budget/real_selfplay_rate.tsv
    result PASS "$r games/GPU-h end to end, $rs steady (real rules, pace, wide); gpu_budget.py --rate-per-hour-r $r"
  fi
  result FAIL "exit $rc, rate ${r:-none} ($bench)" ;;
twin_m)
  run env OUT="$DIR/twin_m" bash cluster/twin_m_probe.sbatch
  rc=$?
  detail=$($PY -c 'import json, sys; d = json.load(open(sys.argv[1]))
print({k: d[k] for k in ("ratio_to_base", "within_bar") if k in d})' "$DIR/twin_m/probe.json" 2>/dev/null)
  [ "$rc" = 0 ] && [ -n "$detail" ] && result PASS "measured $detail"
  result FAIL "exit $rc: ${detail:-no probe.json}" ;;
hoarding)
  # The gate's equal arm setup: our engine (pool contender) with rl-loop --real-rules's options on it13 widened at
  # k 110 against stock upstream-it13, real rules, 60 s, warm-measured (cluster/sprt_match.sh's options).
  kw="{\"model\": \"$WIDE_ONNX\", \"clock_k\": 110, \"durative_tree\": true, \"sit_gate\": false, \"flag_loss\": true, \"sit_plane\": \"always\", \"blockable_check_not_mate\": true, \"fifty_move_draw\": false}"
  name="${DIR#"$PWD"/runs/}/hoarding/part1"
  run env NAME="$name" POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES=real MEASURE=1 MEASURE_NODES=800 \
    "WARM_KINDS=upstream wave2" MEASURE_WARM_MS=3000 MEASURE_REPEATS=10 OPPONENT=upstream-it13 CONTENDER_KW="$kw" \
    BASE_MS=60000 PAIRS="${HOARD_PAIRS:-50}" SEED="${HOARD_SEED:-8100}" bash cluster/eval.sbatch
  rc=$?
  [ "$rc" = 0 ] || result FAIL "the match failed (exit $rc)"
  run "$PY" tools/hoarding_diagnosis.py "$DIR/hoarding" --out "$DIR/hoarding/tables.md" --json "$DIR/hoarding/hoarding.json" \
    || result FAIL "hoarding_diagnosis.py failed"
  detail=$($PY - "$DIR/hoarding/hoarding.json" "$DIR/hoarding/reference.json" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))["match"]
rates = {r["side"]: r["rate"] for r in m["drop"] if r.get("outcome") == "all"}
json.dump({"rules": "real", "drop_rate": rates, "games": m.get("n"),
           "setup": "it13 widened (our engine, real rules, k 110) vs upstream-it13, 60 s"}, open(sys.argv[2], "w"), indent=1)
print(f"drop rate us {rates.get('us')} them {rates.get('them')} over {m.get('n')} games (reference.json)")
EOF
  ) || result FAIL "no drop rates in hoarding.json"
  result PASS "$detail" ;;
sprt)
  unset SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU   # the eval jobs keep their own memory settings
  run env SPRT_PART_PAIRS="${SPRT_PART_PAIRS:-10}" SPRT_MAX_GAMES="${SPRT_MAX_GAMES:-40}" SPRT_INFLIGHT=2 \
    SPRT_LABEL="${SPRT_LABEL:-bc_sprt}" SPRT_RULES=real SPRT_TIME=02:00:00 SPRT_REPEAT_INTERVAL="${SPRT_REPEAT_INTERVAL:-300}" \
    SPRT_REPEAT_MAX_HOURS="${SPRT_REPEAT_MAX_HOURS:-7}" bash cluster/sprt_repeat.sh "$DIR/sprt" "$WIDE_ONNX" "$WIDE_ONNX"
  rc=$?
  detail=$($PY - "$DIR/sprt/decision.json" 2>/dev/null <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"decided {d.get('decision')} ({d.get('why')}), llr {d.get('llr')}, {d.get('games')} games, {d.get('errors')} errors")
EOF
  )
  errors=$($PY -c 'import json, sys; print(json.load(open(sys.argv[1])).get("errors", 1))' "$DIR/sprt/decision.json" 2>/dev/null)
  # every game must play: 26 of 40 aborted on engine start in job 16460753 and the harness still decided
  [ "$rc" = 0 ] && [ -f "$DIR/sprt/done" ] && [ -n "$detail" ] && [ "$errors" = 0 ] && result PASS "end to end: $detail"
  result FAIL "exit $rc: ${detail:-not decided}" ;;
mini|mini_*)
  ROOT="${RUN_ROOT:?set RUN_ROOT}"
  [ "$DRY_RUN" = 1 ] && { echo "DRY_RUN $CHECK: read $ROOT/runs/rl-it1 for: ${EXPECT:-}"; exit 0; }
  it="$ROOT/runs/rl-it1"
  [ -f "$it/stages/iteration.done" ] || result FAIL "no $it/stages/iteration.done (rl-loop.log: $ROOT/runs/rl-loop.log)"
  # markers keep args as JSON lists (["--train-heads", "time"]), so join each list before matching "--train-heads time"
  missing=$($PY - "$it" "${EXPECT:-}" <<'EOF'
import json, pathlib, sys
it, want = pathlib.Path(sys.argv[1]), [w for w in sys.argv[2].split("|") if w]
texts = []
def walk(v):
    if isinstance(v, list):
        if all(isinstance(x, str) for x in v): texts.append(" ".join(v))
        for x in v: walk(x)
    elif isinstance(v, dict):
        for x in v.values(): walk(x)
    elif isinstance(v, str): texts.append(v)
for p in it.rglob("*"):
    if p.suffix not in (".done", ".json", ".txt") or not p.is_file(): continue
    raw = p.read_text(errors="replace")
    texts.append(raw)
    try: walk(json.loads(raw))
    except ValueError: pass
print(" ".join(w for w in want if not any(w in t for t in texts)))
EOF
  ) || result FAIL "marker scan failed"
  gate=$($PY -c 'import json, sys; g = json.load(open(sys.argv[1])); print(g.get("reason", "")[:120])' "$it/stages/gate2.done" 2>/dev/null)
  [ -z "$missing" ] && result PASS "it1 done; markers carry: ${EXPECT//|/, }; gate: ${gate:-no gate2.done}"
  result FAIL "it1 done but no marker carries: $missing" ;;
*) echo "unknown CHECK $CHECK" >&2; exit 2 ;;
esac
