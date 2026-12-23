#!/bin/bash
# Paired Before-vs-After 120-second Real-Rules Benchmark Suite for Talisman v9:
#   STAGE=before MODEL=third_party/wave2-hivemind/engine/models/twin-s-v9.onnx bash cluster/bench_v9_suite.sh
#   STAGE=after P1_MODEL=runs/full/v9_p1/models/twin-s-clock-w2w.onnx P2_MODEL=runs/full/v9_p2/models/twin-s-clock-w2w.onnx bash cluster/bench_v9_suite.sh
#   STAGE=report bash cluster/bench_v9_suite.sh
#
# Every matchup uses BASE_MS=120000 (120s real clocks), RULES=real, OPENINGS=bughouse, warm MEASURE=1,
# WARM_MODELS, and deterministic seeds SEED_BASE + part so BEFORE, AFTER (Phase 1), and AFTER (Phase 2)
# play the EXACT same openings and colours pair-by-pair for low-variance paired comparisons.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

STAGE="${STAGE:?set STAGE=before|after|report|theory}"
BENCH_TAG="${BENCH_TAG:-v9}"
OUT_ROOT="runs/bench_${BENCH_TAG}"
BASE_MS="${BASE_MS:-120000}"
SEED_BASE="${SEED_BASE:-8800}"
SMART_PRUNING="${SMART_PRUNING:-1330}"
DRY_RUN="${DRY_RUN:-0}"
W2="third_party/wave2-hivemind"
PY=".venv/bin/python"
ENGINE_REF=$(cat cluster/wave2_engine.ref | tr -d '[:space:]')

sb() {
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN sbatch $*" >&2; echo "dry$RANDOM"; else sbatch "$@"; fi
}

dep_stock=()
[ -n "${SBATCH_DEP_STOCK:-}" ] && dep_stock=("--dependency=$SBATCH_DEP_STOCK")
dep_fairy=()
[ -n "${SBATCH_DEP_FAIRY:-}" ] && dep_fairy=("--dependency=$SBATCH_DEP_FAIRY")

REAL_BASE='{"durative_tree":false,"real_joint_tree":true,"sit_gate":false,"sit_plane":"always","flag_loss":true,"blockable_check_not_mate":true,"fifty_move_draw":false,"opp_sit_pace":"observed"}'
DUR_BASE='{"durative_tree":true,"collapse_wait_nodes":true,"own_pace_below_root":true,"sit_gate":false,"sit_plane":"always","flag_loss":true,"blockable_check_not_mate":true,"fifty_move_draw":false,"opp_sit_pace":"observed"}'

SUBMITTED_IDS=()

submit_stock_row() {
  local tag="$1" model="$2" mode="$3" pairs="$4" parts="$5" base_json="${6:-$REAL_BASE}"
  local abs_model
  case "$model" in /*) abs_model="$model" ;; *) abs_model="$PWD/$model" ;; esac
  local ckw
  if [ "$mode" = equal ]; then
    ckw=$($PY -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=110, wait_head=True, smart_pruning_permille=int(sys.argv[3]), variance_scaled_cpuct=True, variance_cpuct_scale_permille=850, enhanced_checks_permille=100, enhanced_checks_first_visit=True); print(json.dumps(d))' "$base_json" "$abs_model" "$SMART_PRUNING")
  else
    ckw=$($PY -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=160, think_head=True, wait_head=True, smart_pruning_permille=int(sys.argv[3]), variance_scaled_cpuct=True, variance_cpuct_scale_permille=850, enhanced_checks_permille=100, enhanced_checks_first_visit=True); print(json.dumps(d))' "$base_json" "$abs_model" "$SMART_PRUNING")
  fi
  for k in $(seq "$parts"); do
    local dir="$OUT_ROOT/$tag/part$k"
    [ "$DRY_RUN" = 1 ] || mkdir -p "$dir"
    local vars=(NAME="${dir#runs/}" ENGINE_REF="$ENGINE_REF" OPPONENT=upstream-it13 CONTENDER_KW="$ckw"
                BASE_MS="$BASE_MS" PAIRS=$((pairs / parts)) SEED=$((SEED_BASE + k))
                POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES=real MEASURE=1 MEASURE_NODES=800
                "WARM_KINDS=upstream wave2" "WARM_MODELS=$abs_model" MEASURE_WARM_MS=3000 MEASURE_REPEATS=10)
    if [ "$DRY_RUN" = 1 ]; then
      printf 'DRY_RUN'; printf ' %q' "${vars[@]}" sbatch --parsable ${dep_stock[@]+"${dep_stock[@]}"} \
        -J "bv9_${tag}_p$k" -t 08:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch; echo
      SUBMITTED_IDS+=("dry_${tag}_$k")
    else
      local id
      id=$(env "${vars[@]}" sbatch --parsable ${dep_stock[@]+"${dep_stock[@]}"} \
             -J "bv9_${tag}_p$k" -t 08:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch)
      SUBMITTED_IDS+=("$id")
      echo "bench $tag part$k: $id ($((2 * pairs / parts)) games @ $((BASE_MS / 1000))s)"
    fi
  done
}

submit_fairy_row() {
  local tag="$1" model="$2" mode="$3" nnue="$4" pairs="$5" parts="$6"
  local abs_model
  case "$model" in /*) abs_model="$model" ;; *) abs_model="$PWD/$model" ;; esac
  local ckw okw
  if [ "$mode" = equal ]; then
    ckw=$($PY -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=110, wait_head=True, smart_pruning_permille=int(sys.argv[3]), variance_scaled_cpuct=True, variance_cpuct_scale_permille=850, enhanced_checks_permille=100, enhanced_checks_first_visit=True); print(json.dumps(d))' "$REAL_BASE" "$abs_model" "$SMART_PRUNING")
  else
    ckw=$($PY -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=160, think_head=True, wait_head=True, smart_pruning_permille=int(sys.argv[3]), variance_scaled_cpuct=True, variance_cpuct_scale_permille=850, enhanced_checks_permille=100, enhanced_checks_first_visit=True); print(json.dumps(d))' "$REAL_BASE" "$abs_model" "$SMART_PRUNING")
  fi
  if [ "$nnue" = 1 ]; then
    okw=$($PY -c 'import json,sys; print(json.dumps({"pace_k":110,"threads":2,"base_ms":int(sys.argv[1]),"eval_file":"auto","use_nnue":True}))' "$BASE_MS")
  else
    okw=$($PY -c 'import json,sys; print(json.dumps({"pace_k":110,"threads":2,"base_ms":int(sys.argv[1]),"use_nnue":False}))' "$BASE_MS")
  fi
  for k in $(seq "$parts"); do
    local dir="$OUT_ROOT/$tag/part$k"
    [ "$DRY_RUN" = 1 ] || mkdir -p "$dir"
    local vars=(NAME="${dir#runs/}" ENGINE_REF="$ENGINE_REF" OPPONENT=fairy-equal CONTENDER_KW="$ckw" OPPONENT_KW="$okw"
                BASE_MS="$BASE_MS" PAIRS=$((pairs / parts)) SEED=$((SEED_BASE + k))
                POOL=arena/pools/wave2_fairy.json SETUP=pool OPENINGS=bughouse RULES=real MEASURE=1 MEASURE_NODES=800
                "WARM_KINDS=wave2" "WARM_MODELS=$abs_model" MEASURE_WARM_MS=3000 MEASURE_REPEATS=10
                WORKERS=1
                "ARENA_PACE_TELEMETRY=$PWD/$dir/pace_telemetry.jsonl")
    if [ "$DRY_RUN" = 1 ]; then
      printf 'DRY_RUN'; printf ' %q' "${vars[@]}" sbatch --parsable ${dep_fairy[@]+"${dep_fairy[@]}"} \
        -J "bv9_${tag}_p$k" -t 10:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch; echo
      SUBMITTED_IDS+=("dry_${tag}_$k")
    else
      local id
      id=$(env "${vars[@]}" sbatch --parsable ${dep_fairy[@]+"${dep_fairy[@]}"} \
             -J "bv9_${tag}_p$k" -t 10:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch)
      SUBMITTED_IDS+=("$id")
      echo "bench $tag part$k: $id ($((2 * pairs / parts)) games @ $((BASE_MS / 1000))s)"
    fi
  done
}

submit_h2h_row() {
  local tag="$1" cand_model="$2" ctrl_model="$3" pairs="$4" parts="$5"
  local abs_cand abs_ctrl
  case "$cand_model" in /*) abs_cand="$cand_model" ;; *) abs_cand="$PWD/$cand_model" ;; esac
  case "$ctrl_model" in /*) abs_ctrl="$ctrl_model" ;; *) abs_ctrl="$PWD/$ctrl_model" ;; esac
  local ckw okw
  ckw=$($PY -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=110, wait_head=True, smart_pruning_permille=int(sys.argv[3]), variance_scaled_cpuct=True, variance_cpuct_scale_permille=850, enhanced_checks_permille=100, enhanced_checks_first_visit=True); print(json.dumps(d))' "$REAL_BASE" "$abs_cand" "$SMART_PRUNING")
  okw=$($PY -c 'import json,sys; d=json.loads(sys.argv[1]); d.update(model=sys.argv[2], clock_k=110, wait_head=True, smart_pruning_permille=int(sys.argv[3]), variance_scaled_cpuct=True, variance_cpuct_scale_permille=850, enhanced_checks_permille=100, enhanced_checks_first_visit=True); print(json.dumps(d))' "$REAL_BASE" "$abs_ctrl" "$SMART_PRUNING")
  for k in $(seq "$parts"); do
    local dir="$OUT_ROOT/$tag/part$k"
    [ "$DRY_RUN" = 1 ] || mkdir -p "$dir"
    local vars=(NAME="${dir#runs/}" ENGINE_REF="$ENGINE_REF" OPPONENT=wave2-self CONTENDER_KW="$ckw" OPPONENT_KW="$okw"
                BASE_MS="$BASE_MS" PAIRS=$((pairs / parts)) SEED=$((SEED_BASE + k))
                POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES=real MEASURE=1 MEASURE_NODES=800
                "WARM_KINDS=wave2" "WARM_MODELS=$abs_cand $abs_ctrl" MEASURE_WARM_MS=3000 MEASURE_REPEATS=10)
    if [ "$DRY_RUN" = 1 ]; then
      printf 'DRY_RUN'; printf ' %q' "${vars[@]}" sbatch --parsable ${dep_stock[@]+"${dep_stock[@]}"} \
        -J "bv9_${tag}_p$k" -t 08:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch; echo
      SUBMITTED_IDS+=("dry_${tag}_$k")
    else
      local id
      id=$(env "${vars[@]}" sbatch --parsable ${dep_stock[@]+"${dep_stock[@]}"} \
             -J "bv9_${tag}_p$k" -t 08:00:00 -o "$dir/eval_%j.log" cluster/eval.sbatch)
      SUBMITTED_IDS+=("$id")
      echo "bench $tag part$k: $id ($((2 * pairs / parts)) games @ $((BASE_MS / 1000))s)"
    fi
  done
}

if [ "$STAGE" = before ]; then
  MODEL="${MODEL:-$W2/engine/models/twin-s-v9.onnx}"
  echo "=== Submitting BEFORE benchmark suite (model=$MODEL, out=$OUT_ROOT/before_*) ==="
  submit_stock_row "before/stock_equal_120s"        "$MODEL" equal 200 4 "$REAL_BASE"
  submit_stock_row "before/stock_real_120s"         "$MODEL" free  200 4 "$REAL_BASE"
  submit_stock_row "before/durative_equal_120s"     "$MODEL" equal 100 2 "$DUR_BASE"
  submit_fairy_row "before/fairy_nnue_equal_120s"   "$MODEL" equal 1 100 5
  submit_fairy_row "before/fairy_nnue_real_120s"    "$MODEL" free  1 100 5
  submit_fairy_row "before/fairy_classic_equal_120s" "$MODEL" equal 0 100 5
  [ "$DRY_RUN" = 1 ] || printf '%s\n' "${SUBMITTED_IDS[@]}" > "$OUT_ROOT/before_jobs.txt"
  exit 0
fi

if [ "$STAGE" = after ]; then
  P1_MODEL="${P1_MODEL:-runs/full/v9_p1/models/twin-s-clock-w2w.onnx}"
  P2_MODEL="${P2_MODEL:-runs/full/v9_p2/models/twin-s-clock-w2w.onnx}"
  echo "=== Submitting AFTER benchmark suite (P1=$P1_MODEL, P2=$P2_MODEL, out=$OUT_ROOT/after_*) ==="
  submit_stock_row "after_p1/stock_equal_120s"        "$P1_MODEL" equal 200 4 "$REAL_BASE"
  submit_stock_row "after_p1/stock_real_120s"         "$P1_MODEL" free  200 4 "$REAL_BASE"
  submit_fairy_row "after_p1/fairy_nnue_real_120s"    "$P1_MODEL" free  1 100 5
  submit_stock_row "after_p2/stock_equal_120s"        "$P2_MODEL" equal 200 4 "$REAL_BASE"
  submit_stock_row "after_p2/stock_real_120s"         "$P2_MODEL" free  200 4 "$REAL_BASE"
  submit_fairy_row "after_p2/fairy_nnue_equal_120s"   "$P2_MODEL" equal 1 100 5
  submit_fairy_row "after_p2/fairy_nnue_real_120s"    "$P2_MODEL" free  1 100 5
  submit_fairy_row "after_p2/fairy_classic_equal_120s" "$P2_MODEL" equal 0 100 5
  submit_h2h_row   "after_h2h/p2_vs_p1_equal_120s"    "$P2_MODEL" "$P1_MODEL" 100 2
  if [ "$DRY_RUN" != 1 ] && [ "${#SUBMITTED_IDS[@]}" -gt 0 ]; then
    printf '%s\n' "${SUBMITTED_IDS[@]}" > "$OUT_ROOT/after_jobs.txt"
    after_dep="afterany:$(IFS=:; echo "${SUBMITTED_IDS[*]}")"
    rep_id=$(sbatch --parsable -A paceship-bughouse -q inferno -N1 -n4 --mem=16G -t 01:30:00 \
               --dependency="$after_dep" -J "bv9_report" -o "$OUT_ROOT/report_%j.log" \
               --wrap "cd $PWD && STAGE=report BENCH_TAG=$BENCH_TAG bash cluster/bench_v9_suite.sh")
    echo "queued final before-vs-after report job: $rep_id (after all AFTER parts finish)"
  fi
  exit 0
fi

if [ "$STAGE" = report ]; then
  $PY - "$OUT_ROOT" <<'EOF'
import glob, json, math, os, sys

root = sys.argv[1]

def elo(s, n):
    if not n or s is None:
        return None
    s = min(max(s, 0.5 / n), 1.0 - 0.5 / n)
    return round(-400.0 * math.log10(1.0 / s - 1.0), 1)

def read_row(rel):
    path = os.path.join(root, rel)
    if not os.path.isdir(path):
        return None
    games, by_pair, errors = [], {}, 0
    for pdir in sorted(glob.glob(os.path.join(path, "part*"))):
        if not os.path.isdir(pdir):
            continue
        part_num = int(os.path.basename(pdir).replace("part", ""))
        rfile = os.path.join(pdir, "results.jsonl")
        if not os.path.isfile(rfile):
            continue
        for line in open(rfile):
            try:
                g = json.loads(line)
            except ValueError:
                continue
            if "error" in g:
                errors += 1
                continue
            pts = 1.0 if g.get("result") == g.get("contender_team") else 0.5 if g.get("result") == "draw" else 0.0
            games.append(pts)
            pidx = int(g.get("pair_index", (len(games) - 1) // 2))
            by_pair.setdefault((part_num, pidx), []).append(pts)
    pairs = {k: sum(v) / 2.0 for k, v in by_pair.items() if len(v) == 2}
    n_games = len(games)
    n_pairs = len(pairs)
    score = sum(games) / n_games if n_games else None
    vals = list(pairs.values())
    pm = sum(vals) / n_pairs if n_pairs else None
    se = math.sqrt(sum((x - pm) ** 2 for x in vals) / (n_pairs - 1) / n_pairs) if n_pairs > 1 else None
    ci = [round(max(0.0, pm - 1.96 * se), 4), round(min(1.0, pm + 1.96 * se), 4)] if se is not None else None
    return {"games": n_games, "pairs": n_pairs, "errors": errors,
            "wins": sum(x == 1.0 for x in games), "draws": sum(x == 0.5 for x in games),
            "losses": sum(x == 0.0 for x in games),
            "score": round(score, 4) if score is not None else None,
            "ci95": ci, "elo": elo(score, n_games), "_pair_map": pairs}

def paired_diff(a, b):
    if not a or not b:
        return None
    shared = sorted(set(a["_pair_map"]) & set(b["_pair_map"]))
    if len(shared) < 2:
        return None
    diffs = [b["_pair_map"][k] - a["_pair_map"][k] for k in shared]
    mean = sum(diffs) / len(diffs)
    se = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1) / len(diffs))
    return {"shared_pairs": len(shared), "delta_score": round(mean, 4), "se": round(se, 4),
            "delta_elo": round((b["elo"] or 0.0) - (a["elo"] or 0.0), 1)}

rows = {}
for sub in ("before/stock_equal_120s", "before/stock_real_120s", "before/durative_equal_120s",
            "before/fairy_nnue_equal_120s", "before/fairy_nnue_real_120s", "before/fairy_classic_equal_120s",
            "after_p1/stock_equal_120s", "after_p1/stock_real_120s", "after_p1/fairy_nnue_real_120s",
            "after_p2/stock_equal_120s", "after_p2/stock_real_120s",
            "after_p2/fairy_nnue_equal_120s", "after_p2/fairy_nnue_real_120s", "after_p2/fairy_classic_equal_120s",
            "after_h2h/p2_vs_p1_equal_120s"):
    r = read_row(sub)
    if r is not None:
        rows[sub] = r

comparisons = {
    "p1_vs_before_stock_equal": paired_diff(rows.get("before/stock_equal_120s"), rows.get("after_p1/stock_equal_120s")),
    "p1_vs_before_stock_real":  paired_diff(rows.get("before/stock_real_120s"),  rows.get("after_p1/stock_real_120s")),
    "p2_vs_before_stock_equal": paired_diff(rows.get("before/stock_equal_120s"), rows.get("after_p2/stock_equal_120s")),
    "p2_vs_before_stock_real":  paired_diff(rows.get("before/stock_real_120s"),  rows.get("after_p2/stock_real_120s")),
    "p2_vs_before_fairy_nnue_equal": paired_diff(rows.get("before/fairy_nnue_equal_120s"), rows.get("after_p2/fairy_nnue_equal_120s")),
    "p2_vs_before_fairy_nnue_real":  paired_diff(rows.get("before/fairy_nnue_real_120s"),  rows.get("after_p2/fairy_nnue_real_120s")),
    "p2_vs_before_fairy_classic":    paired_diff(rows.get("before/fairy_classic_equal_120s"), rows.get("after_p2/fairy_classic_equal_120s")),
}

clean_rows = {k: {kk: vv for kk, vv in v.items() if kk != "_pair_map"} for k, v in rows.items()}
report = {"rows": clean_rows, "comparisons": comparisons}
os.makedirs(root, exist_ok=True)
with open(os.path.join(root, "before_vs_after_report.json"), "w") as f:
    json.dump(report, f, indent=2)

md = ["# Talisman v9 Before vs. After Benchmark Report (120s Real Bughouse Rules)", "",
      "| Arm / Matchup | Games | W-D-L | Score | 95% CI | Elo |",
      "| :--- | ---: | :---: | ---: | :---: | ---: |"]
for name, r in clean_rows.items():
    wdl = f"{r['wins']}-{r['draws']}-{r['losses']}"
    ci = f"[{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" if r["ci95"] else "-"
    sc = f"{r['score']:.4f}" if r["score"] is not None else "-"
    el = f"{r['elo']:+.1f}" if r["elo"] is not None else "-"
    md.append(f"| `{name}` | {r['games']} | {wdl} | **{sc}** | {ci} | {el} |")
md += ["", "## Paired Before -> After Gains", "",
       "| Comparison | Shared Pairs | Score Delta | SE | Elo Gain |",
       "| :--- | ---: | ---: | ---: | ---: |"]
for cname, c in comparisons.items():
    if c:
        md.append(f"| `{cname}` | {c['shared_pairs']} | **{c['delta_score']:+.4f}** | {c['se']:.4f} | **{c['delta_elo']:+.1f}** |")
text = "\n".join(md) + "\n"
with open(os.path.join(root, "before_vs_after_report.md"), "w") as f:
    f.write(text)
print(text)
EOF
  if [ "${RUN_THEORY:-1}" = 1 ] && [ -f tools/bughouse_theory_lab.py ]; then
    echo "=== Running Bughouse Theory Lab across Online BPGN + Before + After ==="
    SYNC_LABEL="Stage 3 FINAL (120s Before-vs-After + Bughouse Theory)" \
      STAGE=theory BENCH_TAG="$BENCH_TAG" bash cluster/bench_v9_suite.sh || echo "warning: theory stage returned non-zero" >&2
  elif [ -f cluster/sync_paper_and_push.sh ]; then
    BENCH_TAG="$BENCH_TAG" bash cluster/sync_paper_and_push.sh "Stage 3 FINAL: 120s Before-vs-After benchmark report" || true
  fi
  exit 0
fi

if [ "$STAGE" = theory ]; then
  W2PY="$PWD/$W2/.venv/bin/python"
  [ -x "$W2PY" ] || W2PY="$PY"
  targs=(--threads 4 --out "$OUT_ROOT/bughouse_theory_playbook.md" --json "$OUT_ROOT/bughouse_theory_playbook.json")
  if compgen -G "data/fics_bpgn/export*.bpgn.bz2" > /dev/null; then
    targs+=(--bpgn data/fics_bpgn/export*.bpgn.bz2 --max-bpgn-games "${MAX_BPGN_GAMES:-12000}" --sample-positions "${THEORY_POSITIONS:-240}")
  fi
  for mspec in \
    "before_v9=$W2/engine/models/twin-s-v9.onnx" \
    "after_phase1=${P1_MODEL:-runs/full/v9_p1/models/twin-s-clock-w2w.onnx}" \
    "after_phase2=${P2_MODEL:-runs/full/v9_p2/models/twin-s-clock-w2w.onnx}"; do
    mp="${mspec#*=}"
    [ -f "$mp" ] && targs+=(--model "$mspec")
  done
  for sub in before/stock_equal_120s before/stock_real_120s before/durative_equal_120s \
             before/fairy_nnue_equal_120s before/fairy_nnue_real_120s before/fairy_classic_equal_120s \
             after_p1/stock_equal_120s after_p1/stock_real_120s after_p1/fairy_nnue_real_120s \
             after_p2/stock_equal_120s after_p2/stock_real_120s \
             after_p2/fairy_nnue_equal_120s after_p2/fairy_nnue_real_120s after_p2/fairy_classic_equal_120s \
             after_h2h/p2_vs_p1_equal_120s; do
    [ -d "$OUT_ROOT/$sub" ] && targs+=(--arena "${sub/\//_}=$OUT_ROOT/$sub")
  done
  "$W2PY" tools/bughouse_theory_lab.py "${targs[@]}"
  echo "Theory playbook written to $OUT_ROOT/bughouse_theory_playbook.md"
  if [ -f cluster/sync_paper_and_push.sh ]; then
    BENCH_TAG="$BENCH_TAG" bash cluster/sync_paper_and_push.sh "${SYNC_LABEL:-Stage 0 Before benchmark + Bughouse Theory results}" || true
  fi
  exit 0
fi
