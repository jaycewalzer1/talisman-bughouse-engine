#!/bin/bash
# The PACE verification suite (docs/time_strength_runs.md section 12.1): from one build of the current pin, short jobs
# that show everything built works on the cluster, each writing one PASS/FAIL/SKIP line to
# runs/build_checks/<stamp>/<check>.result (cluster/build_check.sbatch); tabulate with
#   python3 cluster/build_checks_status.py [runs/build_checks/<stamp>]
# Run on PACE from the repo root with no job of yours queued (ALLOW_BUSY=1 overrides):
#   DRY_RUN=1 bash cluster/queue_build_checks.sh      # prints every sbatch line and the GPU-hour estimate
#   bash cluster/queue_build_checks.sh                # pulls, moves the fork to the pin, submits
# Checks (CHECKS, default all; each waits afterok on the build, --kill-on-invalid-dep=yes):
#   build           bc_build: cluster/build.sh + build_sp1.sh (full wave 2 ctest inside build.sh)
#   wait_head       think_gain_check WAIT_PROBE=1 WAIT_FP16=1: the wait head's TensorRT binding, FP16 network included
#   parity          engine_parity.py compare: 4-worker build-ninja vs 1-worker build-sp1 vs stock upstream, it13, within 0.001 (PARITY_TOL)
#   selfplay_bench  real-rules self-play games/GPU-h under --real-rules --pace (recorded in runs/budget/real_selfplay_rate.tsv)
#   twin_m          twin-m vs twin-s ms/node probe
#   hoarding        the real-rules hoarding drop-rate reference (it13 widened vs upstream-it13, 100 games; critique 17)
#   sprt            a short SPRT (40 games, real rules) through cluster/sprt_repeat.sh, end to end (CPU job)
#   mini_strength   1-iteration strength1 (launch_strength_run.sh) + the engine selfplay features (SELFPLAY_ENGINE_ARGS)
#                   + record-prior and surprise weighting (EXTRA; rl-loop refuses both kinds with --think-labels)
#   mini_time       1-iteration time1 (launch_time_run.sh)
#   mini_combined   1-iteration combined run (launch_combined_run.sh) + surprise, final material head, KL anchor; human data
#                   only when FICS_DATA exists here (else human_data.result is SKIP)
# Each mini run: ITERS=1 GAMES_PER_ITER=200 SEGMENT_GAMES=100 WORKERS=1 CHAIN=1 VAL_GAMES=50 MATCH_GAMES=40
# GATE2_GAMES=40 GATE2_PARTS=1 GPU_HOURS=10 (its watchdog's cap), RUN bc<stamp>_{s,t,c} under runs/full, BUILD_ID = the
# check build; a result job (bc_mini_*, CPU) waits afterany on its chain and checks rl-it1's markers for EXPECT_*.
# A feature whose flags the pin's rl-loop does not list (or, for engine flags, not in trainer_extras' allowlist) is
# left out of its mini run and gets feature_<name>.result FAIL ("not in the pin") at queue time.
# Estimate: about 37 GPU-hours (printed per check); the three mini runs are capped at 10 each by their watchdogs.
# Local checks only: CHECKS_REF, CHECKS_W2, CHECKS_PY (wave2-hivemind python), BC_STRENGTH, BC_TIME, BC_COMBINED (the
# launchers), CHECKS_ROOT (runs/build_checks), STAMP.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

# ------------------------------------------------------------------ provisional option names
# TODO(provisional): the other agents are adding these to the fork now; names and values are guesses until they
# finish. The engine flags reach self-play through rl-loop --selfplay-engine-args (SELFPLAY_ENGINE_ARGS), the trainer
# ones through launch_combined_run.sh EXTRA_ON (whose block maps them: keep the two blocks the same).
FEAT_cpuct_factor_ENGINE="${FEAT_cpuct_factor_ENGINE:---variance-scaled-cpuct true --variance-cpuct-scale 0.85}"  # allowlisted at fork 771473d
FEAT_first_visit_checks_ENGINE="${FEAT_first_visit_checks_ENGINE:---enhanced-checks 0.1 --enhanced-checks-first-visit true}"  # allowlisted at 771473d
FEAT_playout_cap_ENGINE="${FEAT_playout_cap_ENGINE:---deep-fraction 0.125 --deep-multiplier 4}"   # fork 366ad78 allowlist
FEAT_forced_playouts_ENGINE="${FEAT_forced_playouts_ENGINE:---forced-playouts-k 2 --policy-target-pruning true}"  # 366ad78
FEAT_record_prior_LOOP="${FEAT_record_prior_LOOP:---record-prior}"   # fork 771473d (rl-loop; refused with --think-labels)
FEAT_surprise_LOOP="${FEAT_surprise_LOOP:---surprise-weight 0.5}"                              # fork a6745b8
FEAT_aux_heads_LOOP="${FEAT_aux_heads_LOOP:---final-material-head --final-material-weight 0.1}"   # fork 771473d
FICS_DATA="${FICS_DATA:-runs/human/fics}"   # TODO provisional: where the converted FICS BPGN chunks live on PACE
ENGINE_FEATURES="cpuct_factor first_visit_checks playout_cap forced_playouts"   # in mini_strength (no think labels)
LOOP_FEATURES_S="record_prior surprise"   # in mini_strength: rl-loop refuses --record-prior with --think-labels
LOOP_FEATURES="surprise aux_heads"         # in mini_combined (surprise there with the recomputed prior)

DRY_RUN="${DRY_RUN:-0}"
case "$DRY_RUN" in 0|1) ;; *) echo "DRY_RUN is 0 or 1" >&2; exit 1 ;; esac
ALL_CHECKS="build wait_head parity selfplay_bench twin_m hoarding sprt mini_strength mini_time mini_combined"
CHECKS="${CHECKS:-$ALL_CHECKS}"
for c in $CHECKS; do case " $ALL_CHECKS " in *" $c "*) ;; *) echo "unknown check '$c' (one of: $ALL_CHECKS)" >&2; exit 1 ;; esac; done
STAMP="${STAMP:-$(date +%Y%m%d-%H%M)}"
case "$STAMP" in ''|*[!0-9A-Za-z-]*) echo "STAMP is letters, digits and -" >&2; exit 1 ;; esac
ROOTDIR="${CHECKS_ROOT:-runs/build_checks}"
DIR="$ROOTDIR/$STAMP"
case "$DIR" in /*) ;; *) DIR="$PWD/$DIR" ;; esac
REF="${CHECKS_REF:-cluster/wave2_engine.ref}"
W2="${CHECKS_W2:-third_party/wave2-hivemind}"
W2PY="${CHECKS_PY:-$W2/.venv/bin/python}"
case "$W2PY" in /*) ;; *) W2PY="$PWD/$W2PY" ;; esac
LS="${BC_STRENGTH:-cluster/launch_strength_run.sh}"; LT="${BC_TIME:-cluster/launch_time_run.sh}"
LC="${BC_COMBINED:-cluster/launch_combined_run.sh}"
TAG="bc${STAMP//-/}"
gpuh() {  # the estimate per check (GPU-hours): docs/time_strength_runs.md 12.1
  case "$1" in build) echo 2 ;; wait_head|twin_m) echo 1 ;; parity) echo 0.5 ;; selfplay_bench|sprt) echo 1.5 ;;
    hoarding) echo 3 ;; mini_strength) echo 8 ;; mini_time|mini_combined) echo 9 ;; esac
}

# ------------------------------------------------------------------ busy, pull, pin
if [ "$DRY_RUN" != 1 ] && [ "${ALLOW_BUSY:-0}" != 1 ] && [ -z "${CHECKS_PULLED:-}" ]; then
  names=$(squeue -h -u "$USER" -o "%j") || { echo "squeue failed" >&2; exit 1; }
  busy=$(grep -v -e "^$" <<<"$names" | sort -u | tr "\n" " " || true)
  if [ -n "$busy" ]; then
    echo "refused: jobs of yours are queued ($busy); the pull and the build would change the code under them" \
         "(ALLOW_BUSY=1 overrides)" >&2
    exit 1
  fi
fi
if [ "$DRY_RUN" != 1 ] && [ "${NO_PULL:-0}" != 1 ] && [ -z "${CHECKS_PULLED:-}" ]; then
  git fetch -q origin
  git checkout -q custom-engine
  git pull -q --ff-only
  CHECKS_PULLED=1 exec bash "$0"
fi
pin=$(tr -d '[:space:]' < "$REF")
if ! git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null && [ "$DRY_RUN" != 1 ]; then
  git -C "$W2" fetch -q fork talisman/wave2 2>/dev/null || git -C "$W2" fetch -q origin 2>/dev/null || true
fi
git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null || { echo "the pin $pin ($REF) is not in $W2" >&2; exit 1; }
if [ "$(git -C "$W2" rev-parse HEAD)" != "$pin" ]; then
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: would move $W2 to the pin $pin" >&2
  else
    [ -z "$(git -C "$W2" status --porcelain --untracked-files=no)" ] \
      || { echo "$W2 has uncommitted changes and is not at the pin $pin: commit or move them first" >&2; exit 1; }
    git -C "$W2" -c advice.detachedHead=false checkout -q --detach "$pin"
    echo "moved $W2 to the pin $pin"
  fi
fi
[ -e "$DIR" ] && { echo "$DIR exists: pick another STAMP" >&2; exit 1; }
echo "build checks $DIR: pin $pin, main $(git rev-parse --short HEAD), checks: $CHECKS"

# ------------------------------------------------------------------ the networks the checks read
WIDE_ONNX="$W2/engine/models/twin-s-clock-wide.onnx"
WIDE_PT="$W2/artifacts/distill/twin-s-clock-wide/twin-s-clock-wide.pt"
if [ ! -f "$WIDE_ONNX" ] || [ ! -f "$WIDE_PT" ]; then
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: would widen it13 (python -m hivemind.wave2 widen) for $WIDE_ONNX" >&2
  else
    (cd "$W2" && "$W2PY" -m hivemind.wave2 widen --models "$PWD/engine/models" --artifacts "$PWD/artifacts/distill") >/dev/null \
      || echo "warning: widening failed: the sprt, hoarding and twin_m checks will fail without $WIDE_ONNX" >&2
  fi
fi

[ "$DRY_RUN" = 1 ] || { mkdir -p "$DIR/logs"; echo "$pin" > "$DIR/pin.txt"; echo "$CHECKS" > "$DIR/checks.txt"; }
sb() {  # [VAR=value ...] sbatch args: the job's own environment first (sbatch exports it)
  local envs=()
  while [ $# -gt 0 ] && [[ "$1" != -* ]] && [[ "$1" == *=* ]]; do envs+=("$1"); shift; done
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN ${envs[*]+${envs[*]} }sbatch $*" >&2; echo "dry$RANDOM"
  else env ${envs[@]+"${envs[@]}"} sbatch "$@"; fi
}
record() { [ "$DRY_RUN" = 1 ] || printf '%s\t%s\n' "$1" "$2" >> "$DIR/jobs.tsv"; }
write_result() {  # check status detail: a line written now (a check that cannot even be queued)
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: would write $DIR/$1.result: $2 $3" >&2
  else printf '%s\t%s\t0\t%s\n' "$2" "$1" "$3" > "$DIR/$1.result"; fi
  echo "$1: $2 ($3)"
}
has() { case " $CHECKS " in *" $1 "*) return 0 ;; esac; return 1; }
ACCT=(-A paceship-bughouse -q inferno)
GPU=(-N1 -n6 --gres=gpu:rtx_6000:1)

# ------------------------------------------------------------------ the build
if has build; then
  B=$(sb CHECK=build DIR="$DIR" --parsable "${ACCT[@]}" "${GPU[@]}" --mem=64G -t 4:00:00 -J bc_build \
        -o "$DIR/logs/bc_build_%j.log" cluster/build_check.sbatch)
  record build "$B"
  echo "build: $B (bc_build)"
else
  B="${BUILD_ID:?CHECKS without build needs BUILD_ID=<a finished build job of this pin>}"
  record build "$B"
  echo "build: $B (BUILD_ID, not rebuilt)"
fi
DEP=(--dependency="afterok:$B" --kill-on-invalid-dep=yes)
# Slurm refuses afterok on a job it has already purged ("Job dependency problem"): a finished BUILD_ID needs no wait.
if [ -n "${BUILD_ID:-}" ] && [ "$DRY_RUN" != 1 ] && ! squeue -h -j "$B" >/dev/null 2>&1; then
  state=$(sacct -n -X -j "$B" -o State 2>/dev/null | tr -d ' ' | head -1)
  [ "$state" = COMPLETED ] || { echo "BUILD_ID $B is not queued and not COMPLETED (${state:-unknown})" >&2; exit 1; }
  DEP=()
fi

# ------------------------------------------------------------------ the single-job checks
submit_check() {  # check time [extra sbatch args]
  local c="$1" t="$2"; shift 2
  local id
  id=$(sb CHECK="$c" DIR="$DIR" --parsable "${ACCT[@]}" "${GPU[@]}" --mem=32G -t "$t" "${DEP[@]}" -J "bc_$c" \
         -o "$DIR/logs/bc_${c}_%j.log" "$@" cluster/build_check.sbatch)
  record "$c" "$id"
  echo "$c: $id (bc_$c, after the build)"
}
has wait_head && submit_check wait_head 1:00:00
has parity && submit_check parity 1:00:00
has selfplay_bench && submit_check selfplay_bench 1:30:00
has twin_m && submit_check twin_m 1:00:00
has hoarding && submit_check hoarding 5:00:00
if has sprt; then  # CPU only: the harness submits the games as eval.sbatch jobs
  id=$(sb --parsable "${ACCT[@]}" -N1 -n1 --mem=2G -t 8:00:00 "${DEP[@]}" -J bc_sprt -o "$DIR/logs/bc_sprt_%j.log" \
         --wrap "cd $PWD && CHECK=sprt DIR=$DIR SPRT_LABEL=$TAG bash cluster/build_check.sbatch")
  record sprt "$id"
  echo "sprt: $id (bc_sprt, CPU, after the build; its parts are h2h_${TAG}_p<k>)"
fi

# ------------------------------------------------------------------ features available at the pin
loop_help=$( (cd "$W2" && "$W2PY" -m hivemind rl-loop --help) 2>&1 || true)
allowed=$( (cd "$W2" && "$W2PY" -c 'from hivemind.trainer_extras import SELFPLAY_ALLOWED as a; print(" ".join(a))') 2>&1 || true)
engine_args=""; engine_expect=""; loop_on=""; loop_expect=""
for f in $ENGINE_FEATURES; do
  v="FEAT_${f}_ENGINE"; miss=""
  for w in ${!v}; do case "$w" in --*) grep -qF -- "$w" <<<"$allowed" || miss="$miss $w" ;; esac; done
  if [ -n "$miss" ]; then has mini_strength && write_result "feature_$f" FAIL "not in the pin: rl-loop's --selfplay-engine-args allowlist has no$miss"
  else engine_args="${engine_args:+$engine_args }${!v}"; w=(${!v}); engine_expect="$engine_expect|${w[0]}"; fi
done
loop_ok() {  # feature: 0 when the pin's rl-loop lists every flag of it, else a FAIL line (once) and 1
  local v="FEAT_${1}_LOOP" w miss=""
  for w in ${!v}; do case "$w" in --*) grep -qF -- "$w" <<<"$loop_help" || miss="$miss $w" ;; esac; done
  [ -z "$miss" ] && return 0
  case " $failed_once " in *" $1 "*) ;; *) write_result "feature_$1" FAIL "not in the pin: rl-loop lists no$miss" ;; esac
  failed_once="$failed_once $1"
  return 1
}
failed_once=""; loop_s=""; expect_s=""   # mini_strength: trainer features that rl-loop refuses with --think-labels (record_prior)
for f in $LOOP_FEATURES_S; do
  has mini_strength || continue
  loop_ok "$f" || continue
  v="FEAT_${f}_LOOP"; loop_s="$loop_s ${!v}"; w=(${!v}); expect_s="$expect_s|${w[0]}"
done
for f in $LOOP_FEATURES; do
  has mini_combined || continue
  loop_ok "$f" || continue
  v="FEAT_${f}_LOOP"; loop_on="$loop_on $f"; w=(${!v}); loop_expect="$loop_expect|${w[0]}"
done
human=""
if has mini_combined; then
  if [ -e "$FICS_DATA" ]; then human="$FICS_DATA"; loop_on="$loop_on human_data"; loop_expect="$loop_expect|--human-data"
  else write_result human_data SKIP "no FICS file at $FICS_DATA on this machine (docs/time_strength_runs.md 7)"; fi
fi

# ------------------------------------------------------------------ the mini runs
FULL_ABS="${FULL_RUNS:-runs/full}"; case "$FULL_ABS" in /*) ;; *) FULL_ABS="$PWD/$FULL_ABS" ;; esac
MINI=(ITERS=1 GAMES_PER_ITER=200 SEGMENT_GAMES=100 WORKERS=1 CHAIN=1 VAL_GAMES=50 MATCH_GAMES=40 GATE2_GAMES=40
      GATE2_PARTS=1 GPU_HOURS=10 GATE2_PROMOTE_Z=1 BUILD_ID="$B" DRY_RUN="$DRY_RUN" NO_PULL=1)
mini() {  # check run launcher expect [env...]
  local c="$1" run="$2" launcher="$3" expect="$4" out rc=0 last id
  shift 4
  echo "== $c: $launcher RUN=$run $*"
  out=$(env "${MINI[@]}" RUN="$run" "$@" bash "$launcher" 2>&1) || rc=$?
  if [ "$DRY_RUN" = 1 ]; then grep -E "^(DRY_RUN|refused)" <<<"$out" >&2 || true
  else tail -n 3 <<<"$out" | sed "s/^/  [$c] /"; fi
  if [ "$rc" != 0 ]; then
    write_result "$c" FAIL "the launch was refused (exit $rc): $(grep -m1 -E 'refused|missing|lists no|not ' <<<"$out" | cut -c1-200)"
    return 0
  fi
  if [ "$DRY_RUN" = 1 ]; then last="dry$RANDOM"
  else
    last=$(squeue -h -u "$USER" -n "full_$run" -o "%i" 2>/dev/null | sort -n | tail -1 || true)
    [ -n "$last" ] || last=$(tail -1 "$FULL_ABS/$run/jobs.txt" 2>/dev/null || true)
    [ -n "$last" ] || { write_result "$c" FAIL "launched, but no full_$run job found to wait on"; return 0; }
  fi
  id=$(sb CHECK="$c" DIR="$DIR" RUN_ROOT="$FULL_ABS/$run" EXPECT="$expect" \
         --parsable "${ACCT[@]}" -N1 -n1 --mem=2G -t 0:30:00 --dependency="afterany:$last" -J "bc_$c" \
         -o "$DIR/logs/bc_${c}_%j.log" --wrap "cd $PWD && bash cluster/build_check.sbatch")
  record "$c" "$id"
  record "${c}_run" "$run"
  echo "$c: run $FULL_ABS/$run, result job $id (after its chain $last; expects ${expect//|/ })"
}
has mini_strength && mini mini_strength "${TAG}_s" "$LS" "--train-heads strength|--pass-anchor-weight$engine_expect$expect_s" \
  SELFPLAY_ENGINE_ARGS="$engine_args" EXTRA="${loop_s# }"
has mini_time && mini mini_time "${TAG}_t" "$LT" "--train-heads time|--wait-head|--think-timing"
has mini_combined && mini mini_combined "${TAG}_c" "$LC" "--train-heads all|--wait-head|--kl-anchor-weight$loop_expect" \
  EXTRA_ON="${loop_on# }" HUMAN_DATA="$human" ANCHOR_READS=0

# ------------------------------------------------------------------ estimate
total=0; line=""
for c in $CHECKS; do
  line="$line $c $(gpuh "$c"),"
  total=$(awk -v a="$total" -v b="$(gpuh "$c")" 'BEGIN { print a + b }')
done
echo "estimate (GPU-hours):${line%,}; total about $total (the minis are capped at 10 each by their watchdogs)"
awk -v t="$total" 'BEGIN { exit !(t > 40) }' && echo "warning: the estimate is over 40 GPU-hours" >&2
echo "status: python3 cluster/build_checks_status.py $DIR"
echo "then, once every check passes: bash cluster/queue_all_runs.sh   (CHECKS_DIR=$DIR)"
exit 0
