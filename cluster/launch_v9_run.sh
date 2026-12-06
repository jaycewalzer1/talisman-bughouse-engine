#!/bin/bash
# Launches the Talisman v9 dual-regime training campaign on PACE:
#   DRY_RUN=1 BUILD=1 bash cluster/launch_v9_run.sh
#   BUILD=1 LONG=1 GPU_HOURS=4200 ITERS=40 bash cluster/launch_v9_run.sh
#   TREE_MODE=collapsed_durative BUILD_ID=<lb_job> LONG=1 GPU_HOURS=4200 bash cluster/launch_v9_run.sh
#
# Dual-regime training + gating design:
#   - Backbone: twin-m-v9 (2.3M params, 9 blocks, 192 trunk / 384 operating channels, dual cross-board
#     attention, [A+B, |A-B|] value_diff, 130 wide planes, arrivals + wait + think_gain(timing) +
#     KataGo optimistic_policy_head blended at 0.20 on ONNX export), initialized from it13 with
#     exact step-0 Net2Wider + Net2Deeper parity (`V9=1`, `hivemind.wave2 init --v9`).
#   - Dual-regime league (`--pace --pace-k-range 80:300 --pace-equal-share 0.40 --league
#     --league-shares 0.45,0.25,0.30 --league-fixed-stock-v3`):
#       * 40% of self/past segments + fixed:k110 segments run FORCED EQUAL PACE (k=110, no think scaling)
#         so the engine masters pure move-for-move dominance at equal pace.
#       * 60% of self/past segments + fixed:k80,160,250,400 segments run REAL BUGHOUSE pace randomization
#         with learned think-policy scaling + wait head + true stock-v3 opponents (`--opponent-stock-v3 true`).
#   - Search quality (`--think-forward-extras` unblocking `--selfplay-engine-args` & `--record-prior` alongside
#     `--think-labels`): KataGo playout cap (`0.15` @ `4x`), forced playouts + policy target pruning (`k=2`),
#     variance-scaled cPUCT (`0.85`), first-visit enhanced checks (`0.1`), surprise weighting (`0.5`),
#     search Q value blend (`0.20`), final material head (`0.1`), optimistic policy head (`0.15`, blend `0.20`).
#   - Dual gate (`--gate2 --gate2-rule dual --gate2-game-rules real --gate2-free-smart-pruning 1330`):
#     Candidate must pass anti-cheese floor on BOTH `equal` (forced equal pace k=110, no smart pruning) and
#     `free` (real bughouse k=160 + think_head + SmartPruningPermille=1330) AND achieve positive joint gain.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

RUN="${RUN:-v9_main1}"
DRY_RUN="${DRY_RUN:-0}"
BUILD="${BUILD:-0}"
LONG="${LONG:-0}"
TREE_MODE="${TREE_MODE:-real_joint}"   # real_joint | collapsed_durative
RESUME="${RESUME:-0}"
BUILD_ID="${BUILD_ID:-}"

for v in DRY_RUN BUILD LONG RESUME; do
  case "${!v}" in 0|1) ;; *) echo "launch_v9_run: $v must be 0 or 1" >&2; exit 1 ;; esac
done
case "$TREE_MODE" in
  real_joint) RULE_FLAGS="--real-joint-rules" ;;
  collapsed_durative) RULE_FLAGS="--real-rules --collapse-wait-nodes true --own-pace-below-root true" ;;
  *) echo "launch_v9_run: TREE_MODE must be real_joint or collapsed_durative, got '$TREE_MODE'" >&2; exit 1 ;;
esac

if [ "$LONG" = 1 ]; then ITERS="${ITERS:-40}"; GPU_HOURS="${GPU_HOURS:-4200}"; else ITERS="${ITERS:-3}"; GPU_HOURS="${GPU_HOURS:-150}"; fi
GAMES_PER_ITER="${GAMES_PER_ITER:-12000}"
WORKERS="${WORKERS:-6}"
SEGMENT_GAMES="${SEGMENT_GAMES:-500}"
CHAIN="${CHAIN:-$(( (ITERS + 1) / 2 + 1 ))}"

PACE_K_RANGE="${PACE_K_RANGE:-80:300}"
PACE_EQUAL_SHARE="${PACE_EQUAL_SHARE:-0.4}"
LEAGUE_SHARES="${LEAGUE_SHARES:-0.45,0.25,0.30}"
LEAGUE_FIXED_K="${LEAGUE_FIXED_K:-80,110,160,250,400}"
KL_ANCHOR="${KL_ANCHOR:-0.03}"
KL_ANCHOR_MODEL="${KL_ANCHOR_MODEL:-}"
OPTIMISTIC_BLEND="${OPTIMISTIC_BLEND:-0.20}"
SEARCH_Q_BLEND="${SEARCH_Q_BLEND:-0.20}"
SURPRISE_WEIGHT="${SURPRISE_WEIGHT:-0.5}"
GATE2_PROMOTE_Z="${GATE2_PROMOTE_Z:-1.0}"
GATE2_FREE_SMART_PRUNING="${GATE2_FREE_SMART_PRUNING:-1330}"
GATE2_GAMES="${GATE2_GAMES:-400}"
GATE2_PARTS="${GATE2_PARTS:-4}"
GATE2_BASE_MS="${GATE2_BASE_MS:-60000}"
GATE2_FREE_K="${GATE2_FREE_K:-160}"
GATE2_EQUAL_K="${GATE2_EQUAL_K:-110}"
GATE2_SEED_BASE="${GATE2_SEED_BASE:-7000}"
GATE2_OPP_SIT="${GATE2_OPP_SIT:-observed}"
EXTRA="${EXTRA:-}"

SELFPLAY_ENGINE_ARGS="${SELFPLAY_ENGINE_ARGS:---deep-fraction 0.15 --deep-multiplier 4 --forced-playouts-k 2 --policy-target-pruning true --variance-scaled-cpuct true --variance-cpuct-scale 0.85 --enhanced-checks 0.1 --enhanced-checks-first-visit true}"

REF="${PILOT_REF:-cluster/wave2_engine.ref}"
W2="${PILOT_W2:-third_party/wave2-hivemind}"
SP_ENGINE_BIN="${PILOT_SP_ENGINE:-$W2/engine/build-sp1/hivemind}"
MATCH_ENGINE_BIN="${PILOT_MATCH_ENGINE:-$W2/engine/build-ninja/hivemind}"
W2PY="${PILOT_PY:-$W2/.venv/bin/python}"
case "$W2PY" in /*) ;; *) W2PY="$PWD/$W2PY" ;; esac
LAUNCH="${PILOT_LAUNCH:-cluster/launch_full_run.sh}"
GATE2_SCRIPT="${PILOT_GATE2_SCRIPT:-cluster/gate2_match.sh}"
THINK_CHECK="${PILOT_THINK_CHECK:-cluster/think_gain_check.sbatch}"
RUNS_DIR="${FULL_RUNS:-runs/full}"

V9_ONNX="${V9_ONNX:-$W2/engine/models/twin-m-v9.onnx}"
V9_PT="${V9_PT:-$W2/artifacts/distill/twin-m-v9/twin-m-v9.pt}"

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
flags="$flags --think-labels --think-policy --think-weight 0.1 --think-timing --think-forward-extras"
flags="$flags --record-prior --surprise-weight $SURPRISE_WEIGHT --search-q-blend $SEARCH_Q_BLEND"
flags="$flags --final-material-head --final-material-weight 0.1"
flags="$flags --optimistic-policy-head --optimistic-policy-weight 0.15 --optimistic-blend $OPTIMISTIC_BLEND"
[ "$KL_ANCHOR" != 0 ] && flags="$flags --kl-anchor-weight $KL_ANCHOR --kl-anchor-model $KL_ANCHOR_MODEL"
flags="$flags --gate2 --gate2-rule dual --gate2-game-rules real --gate2-promote-z $GATE2_PROMOTE_Z"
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

echo "v9 dual-regime run $RUNS_DIR/$RUN: $ITERS iters x $GAMES_PER_ITER games ($WORKERS workers), TREE_MODE=$TREE_MODE," \
     "backbone=twin-m-v9 (2.3M), equal_share=$PACE_EQUAL_SHARE, league=$LEAGUE_SHARES (stock-v3 fixed), gate2=dual," \
     "free_smart_pruning=$GATE2_FREE_SMART_PRUNING, cap=$GPU_HOURS GPU-h"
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
  B="$BUILD_ID"
  deps+=("$B")
fi

# Initialize twin-m-v9 from it13 if missing
if [ ! -f "$V9_ONNX" ] || [ ! -f "$V9_PT" ]; then
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: would initialize twin-m-v9 (python -m hivemind.wave2 init-v9 --name twin-m-v9)" >&2
  else
    (cd "$W2" && "$W2PY" -m hivemind.wave2 init-v9 --name twin-m-v9) > /dev/null
  fi
fi

T=""
if [ -f "$THINK_CHECK" ]; then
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
env PATH="${shim:+$shim:}$PATH" RUN="$RUN" WAVE2_EXTRA="$flags" SELFPLAY_ENGINE_ARGS="$SELFPLAY_ENGINE_ARGS" \
  WIDE=1 V9=1 ITERS="$ITERS" GAMES_PER_ITER="$GAMES_PER_ITER" WORKERS="$WORKERS" SEGMENT_GAMES="$SEGMENT_GAMES" \
  GPU_HOURS="$GPU_HOURS" CHAIN="$CHAIN" RESUME="$RESUME" NO_PULL=1 DRY_RUN="$DRY_RUN" \
  ANCHORS=upstream-it13 ANCHOR_EVERY=5 ANCHOR_GAMES=400 ANCHOR_PARTS=2 ANCHOR_RULES=real ANCHOR_STOP=1 \
  CAP_CANCEL_RUNNING=1 EQUAL_FLOOR=relative bash "$LAUNCH" || rc=$?
[ -n "$shim" ] && rm -r "$shim"
[ "$rc" = 0 ] || { echo "launch_full_run.sh failed ($rc)" >&2; exit "$rc"; }

ROOT="$RUNS_DIR/$RUN"
if [ "$DRY_RUN" != 1 ]; then
  { [ -n "$B" ] && printf 'build\t%s\n' "$B"; [ -n "$T" ] && printf 'think_check\t%s\n' "$T"; true; } >> "$ROOT/pilot_jobs.tsv"
  if [ -f "$V9_ONNX" ] && [ -f "$V9_PT" ]; then
    mkdir -p "$ROOT/models" "$ROOT/artifacts/twin-s-clock-w2w"
    [ -f "$ROOT/models/twin-s-clock-w2w.onnx" ] || cp "$V9_ONNX" "$ROOT/models/twin-s-clock-w2w.onnx"
    [ -f "$ROOT/artifacts/twin-s-clock-w2w/best.pt" ] || cp "$V9_PT" "$ROOT/artifacts/twin-s-clock-w2w/best.pt"
  fi
fi

# Submit incumbent's gate2 arms right away (equal + free with SmartPruningPermille)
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
  [ -n "$B" ] && g2env+=(SBATCH_DEPENDENCY="afterok:$B")
  env "${g2env[@]}" bash "$GATE2_SCRIPT" "$g2root" incumbent "$V9_ONNX" \
    || echo "warning: $GATE2_SCRIPT failed for incumbent; rl-loop submits it at gate2" >&2
fi
[ "$DRY_RUN" = 1 ] && rm -r "$(dirname "$g2root")"
echo "v9 run ready: python3 cluster/league_pilot_status.py $ROOT"
