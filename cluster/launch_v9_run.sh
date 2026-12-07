#!/bin/bash
# Launches Phase 1 (dual-regime generalist) or Phase 2 (lock-step equal-pace exploiter/sharpener)
# of the Talisman v9 training campaign on PACE:
#   DRY_RUN=1 BUILD=1 bash cluster/launch_v9_run.sh
#   PHASE=1 RUN=v9_p1 LONG=1 GPU_HOURS=3500 ITERS=95 WORKERS=7 BUILD_ID=<id> bash cluster/launch_v9_run.sh
#   PHASE=2 RUN=v9_p2 START_FROM_RUN=v9_p1 LONG=1 GPU_HOURS=1850 ITERS=60 WORKERS=7 bash cluster/launch_v9_run.sh
#
# Architecture:
#   twin-s-v9 default (128 ch, 8 blocks, dual cross-board attention via mid_attention=True, [A+B, |A-B|]
#   value_diff=True, 130 wide planes, arrivals + wait + think_gain(timing) + optimistic_policy_head blended
#   at 0.20 on ONNX export), staying inside Quadro RTX 6000's fast TensorRT SM tile (~0.055 ms/node vs
#   twin-m's 1.76x 0.094 ms/node spill measured in job 16460750). Set V9_SIZE=twin-m to override.
#
# Phase 1 (PHASE=1, default): Dual-Regime Generalist
#   - 40% forced equal pace (k=110, no think scaling) + fixed:k110 vs true stock-v3 it13
#   - 60% real bughouse pace randomization (80..300) + think_policy + wait_head + fixed:k80..400 vs stock-v3
#   - Gate: --gate2-rule dual (anti-cheese -0.01 floor on both equal & free + joint gain)
#
# Phase 2 (PHASE=2): Lock-Step Equal-Pace Exploiter & Sharpener (warm-started from START_FROM_RUN)
#   - 100% forced equal pace (k=110, no think scaling, zero reanalysis overhead)
#   - 55% direct lock-step victim-play vs true stock-v3 it13 at k=110 + 20% PFSP past champions + 25% self
#   - Anchored by KL(0.02) to Phase 1's champion checkpoint to prevent forgetting general real-bughouse play
#   - Gate: --gate2-rule equal_first (judges lock-step equal arm directly; free arm blocks any time-play drop)
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

PHASE="${PHASE:-1}"
case "$PHASE" in 1|2) ;; *) echo "launch_v9_run: PHASE must be 1 or 2, got '$PHASE'" >&2; exit 1 ;; esac

if [ "$PHASE" = 1 ]; then
  RUN="${RUN:-v9_p1}"
else
  RUN="${RUN:-v9_p2}"
fi
DRY_RUN="${DRY_RUN:-0}"
BUILD="${BUILD:-0}"
LONG="${LONG:-0}"
TREE_MODE="${TREE_MODE:-real_joint}"   # real_joint | collapsed_durative
V9_SIZE="${V9_SIZE:-twin-s}"           # twin-s (RTX 6000 fast tile default) | twin-m
START_FROM_RUN="${START_FROM_RUN:-}"   # e.g. v9_p1 for Phase 2 warm-start
START_FROM_DIR="${START_FROM_DIR:-}"   # optional frozen snapshot dir for overlapped handoff
GATE2_REUSE_SRC="${GATE2_REUSE_SRC:-}" # optional run name under RUNS_DIR for gate2 reuse
RESUME="${RESUME:-0}"
BUILD_ID="${BUILD_ID:-}"
THINK_CHECK_ID="${THINK_CHECK_ID:-}"
ANCHOR_STOP="${ANCHOR_STOP:-0}"        # 0 keeps 120s anchor telemetry on without noisy 3-read early kills

for v in DRY_RUN BUILD LONG RESUME ANCHOR_STOP; do
  case "${!v}" in 0|1) ;; *) echo "launch_v9_run: $v must be 0 or 1" >&2; exit 1 ;; esac
done
case "$TREE_MODE" in
  real_joint) RULE_FLAGS="--real-joint-rules" ;;
  collapsed_durative) RULE_FLAGS="--real-rules --collapse-wait-nodes true --own-pace-below-root true" ;;
  *) echo "launch_v9_run: TREE_MODE must be real_joint or collapsed_durative, got '$TREE_MODE'" >&2; exit 1 ;;
esac
case "$V9_SIZE" in twin-s|twin-m) ;; *) echo "launch_v9_run: V9_SIZE must be twin-s or twin-m" >&2; exit 1 ;; esac

if [ "$LONG" = 1 ]; then
  if [ "$PHASE" = 1 ]; then ITERS="${ITERS:-58}"; GPU_HOURS="${GPU_HOURS:-3500}"
  else ITERS="${ITERS:-38}"; GPU_HOURS="${GPU_HOURS:-1850}"; fi
  GAMES_PER_ITER="${GAMES_PER_ITER:-50000}"
  WORKERS="${WORKERS:-28}"
  GATE2_PARTS="${GATE2_PARTS:-10}"
else
  ITERS="${ITERS:-3}"; GPU_HOURS="${GPU_HOURS:-150}"
  GAMES_PER_ITER="${GAMES_PER_ITER:-12000}"
  WORKERS="${WORKERS:-7}"
  GATE2_PARTS="${GATE2_PARTS:-4}"
fi
SEGMENT_GAMES="${SEGMENT_GAMES:-500}"
if [ "$GAMES_PER_ITER" -ge 30000 ]; then
  PER_JOB="${PER_JOB:-1}"
  THINK_LABEL_FRACTION="${THINK_LABEL_FRACTION:-0.006}"
else
  PER_JOB="${PER_JOB:-2}"
  THINK_LABEL_FRACTION="${THINK_LABEL_FRACTION:-0.02}"
fi
CHAIN="${CHAIN:-$(( (ITERS + PER_JOB - 1) / PER_JOB + 2 ))}"

if [ "$PHASE" = 1 ]; then
  PACE_K_RANGE="${PACE_K_RANGE:-80:300}"
  PACE_EQUAL_SHARE="${PACE_EQUAL_SHARE:-0.4}"
  LEAGUE_SHARES="${LEAGUE_SHARES:-0.45,0.25,0.30}"
  LEAGUE_FIXED_K="${LEAGUE_FIXED_K:-80,110,160,250,400}"
  KL_ANCHOR="${KL_ANCHOR:-0.03}"
  GATE2_RULE="${GATE2_RULE:-dual}"
  USE_THINK="${USE_THINK:-1}"
else
  PACE_K_RANGE="${PACE_K_RANGE:-110:110}"
  PACE_EQUAL_SHARE="${PACE_EQUAL_SHARE:-1.0}"
  LEAGUE_SHARES="${LEAGUE_SHARES:-0.25,0.20,0.55}"
  LEAGUE_FIXED_K="${LEAGUE_FIXED_K:-110}"
  KL_ANCHOR="${KL_ANCHOR:-0.02}"
  GATE2_RULE="${GATE2_RULE:-equal_first}"
  USE_THINK="${USE_THINK:-0}"
fi

KL_ANCHOR_MODEL="${KL_ANCHOR_MODEL:-}"
OPTIMISTIC_BLEND="${OPTIMISTIC_BLEND:-0.20}"
SEARCH_Q_BLEND="${SEARCH_Q_BLEND:-0.20}"
SURPRISE_WEIGHT="${SURPRISE_WEIGHT:-0.5}"
GATE2_PROMOTE_Z="${GATE2_PROMOTE_Z:-1.0}"
GATE2_FREE_SMART_PRUNING="${GATE2_FREE_SMART_PRUNING:-1330}"
GATE2_GAMES="${GATE2_GAMES:-400}"
GATE2_BASE_MS="${GATE2_BASE_MS:-60000}"
GATE2_FREE_K="${GATE2_FREE_K:-160}"
GATE2_EQUAL_K="${GATE2_EQUAL_K:-110}"
GATE2_SEED_BASE="${GATE2_SEED_BASE:-7000}"
GATE2_OPP_SIT="${GATE2_OPP_SIT:-observed}"
EXTRA="${EXTRA:-}"

SELFPLAY_ENGINE_ARGS="${SELFPLAY_ENGINE_ARGS:---deep-fraction 0.15 --deep-multiplier 4 --forced-playouts-k 2 --policy-target-pruning true --variance-scaled-cpuct true --variance-cpuct-scale 0.85 --enhanced-checks 0.1 --enhanced-checks-first-visit true}"

REF="${PILOT_REF:-cluster/wave2_engine.ref}"
W2="${PILOT_W2:-third_party/wave2-hivemind}"
W2PY="${PILOT_PY:-$W2/.venv/bin/python}"
case "$W2PY" in /*) ;; *) W2PY="$PWD/$W2PY" ;; esac
LAUNCH="${PILOT_LAUNCH:-cluster/launch_full_run.sh}"
GATE2_SCRIPT="${PILOT_GATE2_SCRIPT:-cluster/gate2_match.sh}"
THINK_CHECK="${PILOT_THINK_CHECK:-cluster/think_gain_check.sbatch}"
RUNS_DIR="${FULL_RUNS:-runs/full}"

V9_NAME="${V9_SIZE}-v9"
V9_ONNX="${V9_ONNX:-$W2/engine/models/${V9_NAME}.onnx}"
V9_PT="${V9_PT:-$W2/artifacts/distill/${V9_NAME}/${V9_NAME}.pt}"
IT13_ONNX="${IT13_ONNX:-$W2/engine/models/twin-s-clock-it13.onnx}"
IT13_PT="${IT13_PT:-$W2/artifacts/distill/twin-s-clock-it13/twin-s-clock-it13.pt}"

if [ -n "$START_FROM_DIR" ] || [ -n "$START_FROM_RUN" ]; then
  if [ -n "$START_FROM_DIR" ]; then
    case "$START_FROM_DIR" in /*) SRC_ROOT="$START_FROM_DIR" ;; *) SRC_ROOT="$PWD/$START_FROM_DIR" ;; esac
  else
    SRC_ROOT="$PWD/$RUNS_DIR/$START_FROM_RUN"
    [ -z "$GATE2_REUSE_SRC" ] && GATE2_REUSE_SRC="$START_FROM_RUN"
  fi
  if [ "$DRY_RUN" != 1 ]; then
    [ -f "$SRC_ROOT/models/twin-s-clock-w2w.onnx" ] || { echo "warm-start $SRC_ROOT missing models/twin-s-clock-w2w.onnx" >&2; exit 1; }
    [ -f "$SRC_ROOT/artifacts/twin-s-clock-w2w/best.pt" ] || { echo "warm-start $SRC_ROOT missing artifacts/twin-s-clock-w2w/best.pt" >&2; exit 1; }
  fi
  V9_ONNX="$SRC_ROOT/models/twin-s-clock-w2w.onnx"
  V9_PT="$SRC_ROOT/artifacts/twin-s-clock-w2w/best.pt"
  [ "$KL_ANCHOR" != 0 ] && [ -z "$KL_ANCHOR_MODEL" ] && KL_ANCHOR_MODEL="$V9_PT"
fi

[ "$KL_ANCHOR" != 0 ] && [ -z "$KL_ANCHOR_MODEL" ] \
  && KL_ANCHOR_MODEL="$PWD/$W2/artifacts/distill/twin-s-clock-it13/twin-s-clock-it13.pt"

sb() { if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN sbatch $*" >&2; echo "dry$RANDOM"; else sbatch "$@"; fi; }

pin=$(tr -d '[:space:]' < "$REF")
[ -n "$pin" ] || { echo "$REF is empty" >&2; exit 1; }
if [ -e "$RUNS_DIR/$RUN" ] && [ "$RESUME" != 1 ]; then
  echo "$RUNS_DIR/$RUN exists: pick a new RUN or set RESUME=1" >&2
  exit 1
fi

flags="$RULE_FLAGS --pace --pace-k-range $PACE_K_RANGE --pace-equal-share $PACE_EQUAL_SHARE"
flags="$flags --league --league-shares $LEAGUE_SHARES --league-fixed-k $LEAGUE_FIXED_K --league-fixed-stock-v3"
flags="$flags --train-heads all --wait-head --engine-wait-head true"
if [ "$USE_THINK" = 1 ]; then
  flags="$flags --think-labels --think-policy --think-weight 0.1 --think-timing --think-forward-extras"
  [ "$THINK_LABEL_FRACTION" != "0.02" ] && flags="$flags --think-label-fraction $THINK_LABEL_FRACTION"
fi
flags="$flags --record-prior --surprise-weight $SURPRISE_WEIGHT --search-q-blend $SEARCH_Q_BLEND"
flags="$flags --final-material-head --final-material-weight 0.1"
flags="$flags --optimistic-policy-head --optimistic-policy-weight 0.15 --optimistic-blend $OPTIMISTIC_BLEND"
[ "$KL_ANCHOR" != 0 ] && flags="$flags --kl-anchor-weight $KL_ANCHOR --kl-anchor-model $KL_ANCHOR_MODEL"
flags="$flags --gate2 --gate2-rule $GATE2_RULE --gate2-game-rules real --gate2-promote-z $GATE2_PROMOTE_Z"
[ "$GATE2_FREE_SMART_PRUNING" != 0 ] && flags="$flags --gate2-free-smart-pruning $GATE2_FREE_SMART_PRUNING"
for kv in GAMES:400 PARTS:4 BASE_MS:60000 FREE_K:160 EQUAL_K:110 SEED_BASE:7000 OPP_SIT:observed; do
  v="GATE2_${kv%%:*}"
  if [ "${!v}" != "${kv#*:}" ]; then
    flag=$(tr 'A-Z_' 'a-z-' <<<"${kv%%:*}")
    flags="$flags --gate2-$flag ${!v}"
  fi
done
[ $((GATE2_GAMES / 2)) -lt 150 ] && flags="$flags --gate2-min-pairs $((GATE2_GAMES / 2))"
[ -n "$EXTRA" ] && flags="$flags $EXTRA"

if [ -x "$W2PY" ]; then
  help=$(cd "$W2" && "$W2PY" -m hivemind rl-loop --help 2>&1 || true)
  for o in --real-joint-rules --pace-equal-share --league-fixed-stock-v3 --think-forward-extras \
           --optimistic-policy-head --optimistic-blend --gate2-free-smart-pruning; do
    grep -qF -- "$o" <<<"$help" || { echo "refused: rl-loop lacks $o" >&2; exit 1; }
  done
fi

echo "v9 phase-$PHASE run $RUNS_DIR/$RUN: $ITERS iters x $GAMES_PER_ITER games ($WORKERS workers, per_job=$PER_JOB), TREE_MODE=$TREE_MODE," \
     "backbone=$V9_NAME, equal_share=$PACE_EQUAL_SHARE, league=$LEAGUE_SHARES (stock-v3 fixed), gate2=$GATE2_RULE ($GATE2_PARTS parts)," \
     "free_smart_pruning=$GATE2_FREE_SMART_PRUNING, cap=$GPU_HOURS GPU-h${START_FROM_RUN:+, warm-start=$START_FROM_RUN}${START_FROM_DIR:+, warm-dir=$START_FROM_DIR}"
echo "WAVE2_EXTRA: $flags"
echo "SELFPLAY_ENGINE_ARGS: $SELFPLAY_ENGINE_ARGS"

deps=()
B=""
if [ "$BUILD" = 1 ]; then
  build_wrap="cd $PWD && CMAKE_BUILD_PARALLEL_LEVEL=2 bash cluster/build.sh && bash -c '. cluster/env.sh && bash cluster/build_sp1.sh'"
  B=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=64G --gres=gpu:rtx_6000:1 -t 4:00:00 \
        -J "lb_$RUN" -o "lb_${RUN}_%j.log" --wrap "$build_wrap")
  deps+=("$B")
  echo "build: $B (lb_$RUN)"
elif [ -n "$BUILD_ID" ]; then
  if [ "$DRY_RUN" = 1 ]; then
    B="$BUILD_ID"; deps+=("$B")
  else
    st=$(sacct -n -X -j "$BUILD_ID" -o State 2>/dev/null | awk 'NF { print $1; exit }' || true)
    [ -n "$st" ] || st=$(squeue -h -j "$BUILD_ID" -o %T 2>/dev/null | head -1 || true)
    case "$st" in
      COMPLETED) echo "shared build $BUILD_ID: COMPLETED" ;;
      PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED) echo "shared build $BUILD_ID: $st"; B="$BUILD_ID"; deps+=("$B") ;;
      *) echo "BUILD_ID=$BUILD_ID state '${st:-unknown}': cannot wait on it" >&2; exit 1 ;;
    esac
  fi
fi

# Initialize step-0 v9 network from it13 when not warm-starting from an earlier phase
if [ -z "$START_FROM_RUN" ] && [ -z "$START_FROM_DIR" ] && { [ ! -f "$V9_ONNX" ] || [ ! -f "$V9_PT" ]; }; then
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: would initialize $V9_NAME (python -m hivemind.wave2 init-v9 --size $V9_SIZE --name $V9_NAME)" >&2
  else
    (cd "$W2" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       "$W2PY" -m hivemind.wave2 init-v9 --size "$V9_SIZE" --name "$V9_NAME" --positions 32) > /dev/null
  fi
fi

T=""
if [ "$USE_THINK" = 1 ] && [ -n "$THINK_CHECK_ID" ]; then
  if [ "$DRY_RUN" = 1 ]; then
    T="$THINK_CHECK_ID"; deps+=("$T")
  else
    tst=$(sacct -n -X -j "$THINK_CHECK_ID" -o State 2>/dev/null | awk 'NF { print $1; exit }' || true)
    [ -n "$tst" ] || tst=$(squeue -h -j "$THINK_CHECK_ID" -o %T 2>/dev/null | head -1 || true)
    case "$tst" in
      COMPLETED) echo "shared think check $THINK_CHECK_ID: COMPLETED" ;;
      PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED) echo "shared think check $THINK_CHECK_ID: $tst"; T="$THINK_CHECK_ID"; deps+=("$T") ;;
      *) echo "THINK_CHECK_ID=$THINK_CHECK_ID state '${tst:-unknown}': cannot wait on it" >&2; exit 1 ;;
    esac
  fi
elif [ "$USE_THINK" = 1 ] && [ -f "$THINK_CHECK" ]; then
  dep=(); [ -n "$B" ] && dep=("--dependency=afterok:$B")
  T=$(WAIT_PROBE=1 sb --parsable -J "tg_$RUN" -o "tg_${RUN}_%j.log" ${dep[@]+"${dep[@]}"} "$THINK_CHECK")
  deps+=("$T")
  echo "think check: $T (tg_$RUN)"
fi

shim=""
if [ "${#deps[@]}" -gt 0 ]; then
  after="afterok:$(IFS=:; echo "${deps[*]}")"
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: chain sbatch gets --dependency=$after,singleton" >&2
  else
    real=$(command -v sbatch)
    shim=$(mktemp -d "${TMPDIR:-/tmp}/v9_launch.XXXXXX")
    cat > "$shim/sbatch" <<EOF
#!/bin/bash
args=()
for a in "\$@"; do
  [ "\$a" = --dependency=singleton ] && a="--dependency=$after,singleton"
  args+=("\$a")
done
exec "$real" "\${args[@]}"
EOF
    chmod +x "$shim/sbatch"
  fi
fi

rc=0
reuse_env=()
[ -n "$GATE2_REUSE_SRC" ] && reuse_env=(GATE2_REUSE_ROOT="$PWD/$RUNS_DIR/$GATE2_REUSE_SRC")
env PATH="${shim:+$shim:}$PATH" ${reuse_env[@]+"${reuse_env[@]}"} RUN="$RUN" WAVE2_EXTRA="$flags" SELFPLAY_ENGINE_ARGS="$SELFPLAY_ENGINE_ARGS" \
  WIDE=1 V9=1 ITERS="$ITERS" PER_JOB="$PER_JOB" GAMES_PER_ITER="$GAMES_PER_ITER" WORKERS="$WORKERS" SEGMENT_GAMES="$SEGMENT_GAMES" \
  GPU_HOURS="$GPU_HOURS" CHAIN="$CHAIN" RESUME="$RESUME" NO_PULL=1 DRY_RUN="$DRY_RUN" \
  ANCHORS=upstream-it13 ANCHOR_EVERY=5 ANCHOR_GAMES=400 ANCHOR_PARTS=2 ANCHOR_RULES=real ANCHOR_STOP="$ANCHOR_STOP" \
  ANCHOR_WARM_MODEL=1 GATE2_WARM_MODEL=1 CAP_CANCEL_RUNNING=1 EQUAL_FLOOR=relative bash "$LAUNCH" || rc=$?
[ -n "$shim" ] && rm -r "$shim"
[ "$rc" = 0 ] || { echo "launch_full_run.sh failed ($rc)" >&2; exit "$rc"; }

ROOT="$RUNS_DIR/$RUN"
if [ "$DRY_RUN" != 1 ]; then
  { [ -n "${BUILD_ID:-$B}" ] && printf 'build\t%s\n' "${BUILD_ID:-$B}"; [ -n "${THINK_CHECK_ID:-$T}" ] && printf 'think_check\t%s\n' "${THINK_CHECK_ID:-$T}"; true; } >> "$ROOT/pilot_jobs.tsv"
  if [ -f "$V9_ONNX" ] && [ -f "$V9_PT" ]; then
    mkdir -p "$ROOT/models" "$ROOT/artifacts/twin-s-clock-w2w" "$ROOT/artifacts/${V9_NAME}" "$ROOT/artifacts/twin-s-clock-it13"
    [ -f "$ROOT/models/twin-s-clock-w2w.onnx" ] || cp "$V9_ONNX" "$ROOT/models/twin-s-clock-w2w.onnx"
    [ -f "$ROOT/models/${V9_NAME}.onnx" ] || cp "$V9_ONNX" "$ROOT/models/${V9_NAME}.onnx"
    [ -f "$ROOT/artifacts/twin-s-clock-w2w/best.pt" ] || cp "$V9_PT" "$ROOT/artifacts/twin-s-clock-w2w/best.pt"
    [ -f "$ROOT/artifacts/${V9_NAME}/${V9_NAME}.pt" ] || cp "$V9_PT" "$ROOT/artifacts/${V9_NAME}/${V9_NAME}.pt"
    [ -f "$IT13_ONNX" ] && [ ! -f "$ROOT/models/twin-s-clock-it13.onnx" ] && cp "$IT13_ONNX" "$ROOT/models/twin-s-clock-it13.onnx"
    [ -f "$IT13_PT" ] && [ ! -f "$ROOT/artifacts/twin-s-clock-it13/twin-s-clock-it13.pt" ] && cp "$IT13_PT" "$ROOT/artifacts/twin-s-clock-it13/twin-s-clock-it13.pt"
    if [ -n "${SRC_ROOT:-}" ] && [ -f "$SRC_ROOT/models/twin-s-clock-w2w-it0.onnx" ]; then
      [ -f "$ROOT/models/twin-s-clock-w2w-it0.onnx" ] || cp "$SRC_ROOT/models/twin-s-clock-w2w-it0.onnx" "$ROOT/models/twin-s-clock-w2w-it0.onnx"
    elif [ -f "$IT13_ONNX" ]; then
      [ -f "$ROOT/models/twin-s-clock-w2w-it0.onnx" ] || cp "$IT13_ONNX" "$ROOT/models/twin-s-clock-w2w-it0.onnx"
    fi
  fi
fi

# Pre-submit incumbent's gate2 arms right away (or reuse from Phase 1 if warm-started!)
g2root="$ROOT"
[ "$DRY_RUN" = 1 ] && { mkdir -p runs; g2root="$(mktemp -d "$PWD/runs/.v9_dry.XXXXXX")/$RUN"; }
mkdir -p "$g2root/gate2"
[ -f "$g2root/launch_settings.txt" ] || echo "config custom  engine $pin" > "$g2root/launch_settings.txt"
# shellcheck disable=SC2086
if (cd "$W2" && "$W2PY" -m hivemind.gate2 wave2-json --wave2 $flags) > "$g2root/gate2/wave2.json.tmp"; then
  mv "$g2root/gate2/wave2.json.tmp" "$g2root/gate2/wave2.json"
fi
if [ -f "$g2root/gate2/wave2.json" ] && [ -f "$V9_ONNX" ]; then
  g2env=(GATE2_GAMES="$GATE2_GAMES" GATE2_PARTS="$GATE2_PARTS" GATE2_BASE_MS="$GATE2_BASE_MS"
         GATE2_FREE_K="$GATE2_FREE_K" GATE2_EQUAL_K="$GATE2_EQUAL_K" GATE2_SEED_BASE="$GATE2_SEED_BASE"
         GATE2_OPP_SIT="$GATE2_OPP_SIT" GATE2_ARMS="equal free" GATE2_RULES=real
         GATE2_FREE_SMART_PRUNING="$GATE2_FREE_SMART_PRUNING" DRY_RUN="$DRY_RUN")
  [ -n "$GATE2_REUSE_SRC" ] && g2env+=(GATE2_REUSE_ROOT="$RUNS_DIR/$GATE2_REUSE_SRC")
  [ -n "$B" ] && g2env+=(SBATCH_DEPENDENCY="afterok:$B")
  env "${g2env[@]}" bash "$GATE2_SCRIPT" "$g2root" incumbent "$V9_ONNX" \
    || echo "warning: $GATE2_SCRIPT failed for incumbent; rl-loop submits it at gate2" >&2
fi
[ "$DRY_RUN" = 1 ] && rm -r "$(dirname "$g2root")"
echo "v9 run ready: python3 cluster/league_pilot_status.py $ROOT"
