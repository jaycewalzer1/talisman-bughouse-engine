#!/bin/bash
# The sequential head-to-head SPRT (docs/strength_plan_2026-11-28.md 2.1, P1): CANDIDATE vs CONTROL, both our wave 2
# engine (the same binary, the pool's contender against wave2-self), warm-measured, equal clocks and equal k, no think
# head, in parts of SPRT_PART_PAIRS colour-swapped pairs. After every call the finished parts are merged in order and
# the test looked at (cluster/sprt_match.py, the fork's hivemind.gate2 LLR on the pentanomial pair scores): it stops at
# Wald's bounds (+-2.944 at alpha = beta = 0.05) or at SPRT_MAX_GAMES (the cap: a reject). Call it again and again
# (a cron, a watchdog loop or by hand) until OUT/done:
#   bash cluster/sprt_match.sh OUT CANDIDATE.onnx CONTROL.onnx      # OUT under runs/, e.g. runs/h2h/cpuct_2p5
#   .venv/bin/python cluster/sprt_match.py status OUT
# A search-setting SPRT uses one network on both sides with other options: SPRT_CANDIDATE_KW='{"cpuct_init_permille": 2500}'.
# Settings (recorded in OUT/config.json, written once; a later call with other settings is refused):
#   SPRT_K (110, both sides' clock_k), SPRT_BASE_MS (60000), SPRT_PART_PAIRS (50: 100 games a job),
#   SPRT_MAX_GAMES (1700, a whole number of parts), SPRT_ELO0 (0), SPRT_ELO1 (20), SPRT_ALPHA (0.05), SPRT_BETA (0.05),
#   SPRT_SEED_BASE (9000; part k plays seed SPRT_SEED_BASE + k), SPRT_RULES (real: arena.sim.RULES_REAL,
#   docs/real_rules.md; v3 on request), SPRT_CANDIDATE_KW / SPRT_CONTROL_KW (JSON player options of each side; model,
#   clock_k and think_head are refused there: the networks are the arguments, k is SPRT_K, the think head stays off).
#   Under SPRT_RULES=real both sides also play the engine's real rules (rl-loop --real-rules, as launch_final_match.sh
#   REAL_RULES=1: durative_tree true, sit_gate false, flag_loss true, sit_plane always, blockable_check_not_mate true,
#   fifty_move_draw false), filled into each side's kw where it does not set them; a kw that sets one otherwise, or
#   the hybrid, is refused. Under v3 the kw are as given.
# Job settings (not recorded): SPRT_INFLIGHT (4 parts queued or running at once), SPRT_LABEL (job names
#   h2h_<label>_p<k>; default OUT's folder name), SPRT_TIME (05:00:00), MAX_TRIES (3 jobs a part, then GAVE_UP: the
#   look moves past it), DRY_RUN (1: print the sbatch commands, submit nothing), NO_SUBMIT (merge only),
#   SBATCH_DEPENDENCY (as gate2_match.sh), SPRT_CANCEL (1: once decided, cancel this match's jobs still queued or
#   running: their games would not count).
# Idempotent like gate2_match.sh: a call merges, decides or submits what is missing, one line per action. A failed
# squeue means merge only. OUT/STOP (or RUN_ROOT-style STOP_WORKERS in OUT) stops submitting.
# Cost: about 1.05-1.6 GPU-minutes a game at 60 s (the plan's 2.1), so a part is 1.8-2.7 GPU-hours and the cap 30-45.
set -euo pipefail
OUT="${1:-}"; CAND="${2:-}"; CTRL="${3:-}"
[ -n "$OUT" ] && [ -n "$CAND" ] && [ -n "$CTRL" ] || { echo "usage: sprt_match.sh OUT CANDIDATE.onnx CONTROL.onnx" >&2; exit 2; }
for f in "$CAND" "$CTRL"; do [ -f "$f" ] || { echo "sprt: no network at $f" >&2; exit 1; }; done
CAND=$(cd "$(dirname "$CAND")" && pwd -P)/$(basename "$CAND")
CTRL=$(cd "$(dirname "$CTRL")" && pwd -P)/$(basename "$CTRL")
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd -P)
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd -P)
PY=.venv/bin/python
case "$OUT/" in "$REPO/runs/"*) ;; *) echo "$OUT is not under $REPO/runs: eval.sbatch cannot write there" >&2; exit 1 ;; esac
LABEL="${SPRT_LABEL:-$(basename "$OUT")}"
case "$LABEL" in ''|*[!A-Za-z0-9._-]*) echo "sprt: SPRT_LABEL '$LABEL' must be letters, digits, . _ -" >&2; exit 2 ;; esac
INFLIGHT="${SPRT_INFLIGHT:-4}"
MAX_TRIES="${MAX_TRIES:-3}"
for v in INFLIGHT MAX_TRIES; do
  case "${!v}" in ''|*[!0-9]*|0) echo "sprt: $v must be a positive whole number, not '${!v}'" >&2; exit 2 ;; esac
done

SETTINGS=$($PY cluster/sprt_match.py settings) || exit 2
SETTINGS=$($PY - "$SETTINGS" "${SPRT_CANDIDATE_KW:-}" "${SPRT_CONTROL_KW:-}" <<'EOF'
import json, sys
s = json.loads(sys.argv[1])
for name, raw in (("candidate_kw", sys.argv[2]), ("control_kw", sys.argv[3])):
    try:
        kw = json.loads(raw or "{}")
    except ValueError:
        sys.exit(f"sprt: {name} is not JSON: {raw!r}")
    if not isinstance(kw, dict):
        sys.exit(f"sprt: {name} must be a JSON object")
    bad = sorted(set(kw) & {"model", "clock_k", "think_head"})
    if bad:
        sys.exit(f"sprt: {name} may not set {', '.join(bad)} (the networks are the arguments, k is SPRT_K, "
                 "the think head stays off)")
    if s["rules"] == "real":
        # docs/real_rules.md: the engine options of rl-loop --real-rules, as arena player options (launch_final_match.sh)
        real = {"durative_tree": True, "sit_gate": False, "flag_loss": True, "sit_plane": "always",
                "blockable_check_not_mate": True, "fifty_move_draw": False}
        off = {k: kw[k] for k in real if k in kw and kw[k] != real[k]}
        if off or kw.get("hybrid") or kw.get("hybrid_mode", "off") != "off":
            sys.exit(f"sprt: {name} {off or {'hybrid_mode': kw.get('hybrid_mode', kw.get('hybrid'))}} is not real "
                     "rules (docs/real_rules.md); SPRT_RULES=real refuses it (SPRT_RULES=v3 for the v3 tree)")
        kw = {**kw, **{k: v for k, v in real.items() if k not in kw}}
    s[name] = kw
if s["rules"] == "real":
    sys.path.insert(0, ".")
    from arena.sim import REAL_RULES_REV
    s["rules_rev"] = REAL_RULES_REV
print(json.dumps(s, sort_keys=True))
EOF
) || exit 2
sha() { (sha256sum "$1" 2>/dev/null || shasum -a 256 "$1") | cut -c1-64; }
CSHA=$(sha "$CAND"); KSHA=$(sha "$CTRL")

# The engine: the pin (cluster/wave2_engine.ref); the checkout may be at another commit only with the same engine code.
W2_DIR=third_party/wave2-hivemind
want=$(cat cluster/wave2_engine.ref)
have=$(git -C "$W2_DIR" rev-parse HEAD 2>/dev/null || echo none)
if [ "$have" != "$want" ] && ! git -C "$W2_DIR" diff --quiet "$have" "$want" -- engine 2>/dev/null; then
  echo "sprt $LABEL: $W2_DIR is at $have with other engine code than the pin $want; not submitted" >&2; exit 1
fi

if [ ! -f "$OUT/config.json" ]; then
  $PY - "$OUT" "$CAND" "$CTRL" "$CSHA" "$KSHA" "$have" "$SETTINGS" "$LABEL" > "$OUT/config.json.tmp" <<'EOF'
import json, os, shutil, sys
out, cand, ctrl, csha, ksha, ref, settings, label = sys.argv[1:]
s = json.loads(settings)
sides = {}
for role, src, sha in (("candidate", cand, csha), ("control", ctrl, ksha)):
    dst = os.path.join(out, f"{role}.onnx")
    shutil.copyfile(src, dst + ".tmp")
    os.replace(dst + ".tmp", dst)
    sides[role] = {"source": src, "sha256": sha, "model": dst,
                   "kw": {**s[f"{role}_kw"], "model": dst, "clock_k": s["k"]}}
json.dump({"label": label, "engine_ref": ref, "settings": s, "opponent": "wave2-self",
           "pool": "arena/pools/wave2.json", **sides}, sys.stdout, indent=1)
EOF
  mv "$OUT/config.json.tmp" "$OUT/config.json"
  echo "sprt $LABEL: match dir $OUT (candidate ${CSHA:0:16}, control ${KSHA:0:16})"
else
  if ! $PY - "$OUT/config.json" "$SETTINGS" "$CSHA" "$KSHA" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
same = (c["settings"] == json.loads(sys.argv[2]) and c["candidate"]["sha256"] == sys.argv[3]
        and c["control"]["sha256"] == sys.argv[4])
sys.exit(0 if same else 1)
EOF
  then
    echo "sprt $LABEL: $OUT was played with other settings or networks; refused (never mixed)" >&2; exit 1
  fi
fi

queued=""
SQUEUE_OK=1
if ! queued=$(squeue -h -u "$USER" -o "%j" 2>/dev/null); then
  SQUEUE_OK=0
  [ "${NO_SUBMIT:-0}" = 1 ] || echo "sprt $LABEL: squeue failed; merging only, nothing submitted"
  NO_SUBMIT=1
fi

$PY cluster/sprt_match.py merge "$OUT"
if [ -e "$OUT/done" ]; then
  if [ "${SPRT_CANCEL:-1}" = 1 ] && [ "$SQUEUE_OK" = 1 ]; then
    for name in $(grep -E "^h2h_${LABEL}_p[0-9]+\$" <<<"$queued" | sort -u || true); do
      if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN scancel -u $USER -n $name"
      else scancel -u "$USER" -n "$name" && echo "sprt $LABEL: decided; cancelled $name (its games would not count)"; fi
    done
  fi
  exit 0
fi

STOPPED=0
[ -e "$OUT/STOP" ] || [ -e "$OUT/STOP_WORKERS" ] && STOPPED=1
PARTS=$($PY -c 'import json, sys; s = json.load(open(sys.argv[1]))["settings"]; print(s["max_games"] // (2 * s["part_pairs"]))' "$OUT/config.json")
read -r PART_PAIRS K BASE_MS SEED_BASE RULES < <($PY -c '
import json, sys
s = json.load(open(sys.argv[1]))["settings"]
print(s["part_pairs"], s["k"], s["base_ms"], s["seed_base"], s["rules"])' "$OUT/config.json")
kw_of() { $PY -c 'import json, sys; print(json.dumps(json.load(open(sys.argv[1]))[sys.argv[2]]["kw"]))' "$OUT/config.json" "$1"; }
CKW=$(kw_of candidate); OKW=$(kw_of control)
touch "$OUT/jobs.tsv"
# Warm measurement as the gate's arms (docs/speed_gap.md): both sides are wave 2 arms measured after 3 s of search.
W2=(POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES="$RULES" MEASURE=1 MEASURE_NODES=800
    "WARM_KINDS=wave2" "MEASURE_WARM_MS=${MEASURE_WARM_MS:-3000}" "MEASURE_REPEATS=${MEASURE_REPEATS:-10}")
inflight=0
for k in $(seq "$PARTS"); do
  dir="$OUT/part$k"
  [ -f "$dir/summary.json" ] && continue
  [ -e "$dir/GAVE_UP" ] && continue
  name="h2h_${LABEL}_p$k"
  if grep -qxF "$name" <<<"$queued"; then inflight=$((inflight + 1)); continue; fi
  [ "$inflight" -ge "$INFLIGHT" ] && break
  tries=$(awk -F'\t' -v p="part$k" '$1 == p' "$OUT/jobs.tsv" | wc -l | tr -d ' ')
  if [ "$tries" -ge "$MAX_TRIES" ]; then
    mkdir -p "$dir"; echo "sprt $LABEL part$k: $tries jobs and no result; not resubmitted (see $dir)"; touch "$dir/GAVE_UP"
    continue
  fi
  [ "${NO_SUBMIT:-0}" = 1 ] && continue
  if [ "$STOPPED" = 1 ]; then echo "sprt $LABEL part$k: not submitted ($OUT/STOP)"; break; fi
  mkdir -p "$dir"
  vars=(NAME="${dir#"$REPO"/runs/}" ENGINE_REF="$have" OPPONENT=wave2-self CONTENDER_KW="$CKW" OPPONENT_KW="$OKW"
        BASE_MS="$BASE_MS" PAIRS="$PART_PAIRS" SEED=$((SEED_BASE + k)) "${W2[@]}"
        # both networks are new to the node: 26 of 40 check games timed out building them mid-game (job 16460753)
        "WARM_MODELS=$OUT/candidate.onnx $OUT/control.onnx")
  if [ "${DRY_RUN:-0}" = 1 ]; then
    printf 'DRY_RUN'; printf ' %q' "${vars[@]}" sbatch --parsable ${SBATCH_DEPENDENCY:+--dependency=$SBATCH_DEPENDENCY} -J "$name" -t "${SPRT_TIME:-05:00:00}" -o "$dir/eval_%j.log" cluster/eval.sbatch; echo
    id="dry$k"
  else
    id=$(env "${vars[@]}" sbatch --parsable ${SBATCH_DEPENDENCY:+--dependency=$SBATCH_DEPENDENCY} -J "$name" -t "${SPRT_TIME:-05:00:00}" -o "$dir/eval_%j.log" cluster/eval.sbatch)
    printf 'part%s\t%s\t%s\t%s\n' "$k" "$id" "$(date +%FT%T)" "$have" >> "$OUT/jobs.tsv"
  fi
  inflight=$((inflight + 1))
  echo "sprt $LABEL part$k: submitted $id ($((2 * PART_PAIRS)) games at $BASE_MS ms, k $K, rules $RULES, try $((tries + 1)))"
done
# A part given up just now may have been the one the looks were waiting on.
$PY cluster/sprt_match.py merge "$OUT" >/dev/null
exit 0
