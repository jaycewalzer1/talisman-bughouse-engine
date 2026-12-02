#!/bin/bash
# Launches the real-rules training pilot (docs/real_rules.md) on PACE from the repo root:
#   RUN=real1 bash cluster/launch_real_pilot.sh             # DRY_RUN=1 prints everything instead of submitting
#   BUILD=1 RUN=real1 bash cluster/launch_real_pilot.sh     # first launch after a pin bump: build, then the run
# RUN defaults to real1. Two iterations of it13 widened (WIDE=1: hivemind.wide, the new planes zero-initialised, so
# it plays as it13 at the start) through cluster/launch_full_run.sh, self-play and the tree under real bughouse only,
# with pace randomization and the real-clock gate under its strict rule, the gate's games under real rules too:
#   WIDE=1 ITERS=2 GAMES_PER_ITER=10000 WORKERS=3 SEGMENT_GAMES=500 GPU_HOURS=100 CHAIN=2 (each overridable)
#   WAVE2_EXTRA = --real-rules (durative tree, no sit gate, sit plane always, no sit-off, flag loss, a blockable check
#                 is not mate, no fifty-move draw) --pace --gate2 --gate2-rule GATE2_RULE --gate2-game-rules real
#                 GATE2_RULE: equal_first (default: the equal arm decides, the free arm only blocks), sprt, or
#                 time_first (the free arm decides, the equal arm only blocks: docs/time_strength_runs.md).
#                 PACE=0 drops --pace; LEAGUE=1 adds --league, THINK=1 the think labels and policy (both off:
#                 league1 showed no gain at equal pace); GATE2=0 drops the gate; EXTRA appends further rl-loop flags
#                 (e.g. --gate2-sprt-elo1 20). EXTRA may not set a rule switch (--hybrid, --sit-gate, --durative-tree,
#                 --sit-plane, --sitoff-ms, --flag-loss, --blockable-check-not-mate, --fifty-move-draw) nor the
#                 gate's rules (--gate2-rule: GATE2_RULE; --gate2-game-rules): refused.
#   launch_settings.txt records it as "config custom" with that WAVE2_EXTRA.
# GATE2_RULES=real reaches every cluster/gate2_match.sh call: rl-loop's gate2 stage passes it itself
# (--gate2-game-rules real, which also records "rules": "real" in gate2/settings.json, as the script does), and the
# incumbent's arms below are submitted with it.
# Preflight, before anything is submitted:
#   pin      cluster/wave2_engine.ref must have d5802ee (raw-policy opening crash fix), ba6a48b (rl-loop
#            --gate2-game-rules) and 7e4c083 (the FiftyMoveDraw engine test under ctest: without it cluster/build.sh's
#            wave2 check fails, PACE build 16313766, and nothing after BUILD=1's build starts) as ancestors, else refused.
#   engines  the wave2-hivemind checkout at the pin, build-sp1 and build-ninja listing --sit-plane and
#            --fifty-move-draw (real rules), --pace-k-min (PACE), --opponent-model (LEAGUE), --think-policy (THINK) in
#            --help, rl-loop --help listing --real-rules, --wide (WIDE), --pace, --league, --think-labels, --gate2,
#            --gate2-rule and --gate2-game-rules for the switches on. Otherwise the build commands are printed and
#            nothing is submitted. BUILD=1 instead moves the checkout to the pin (clean checkout, no other jobs of
#            yours queued: ALLOW_BUSY=1 overrides) and submits the build (lb_<RUN>: cluster/build.sh, then
#            cluster/build_sp1.sh, as cluster/launch_league_pilot.sh); everything below waits on it.
#   BUILD_ID=<lb_ job id> (BUILD=0): a second run from the same checkout waits on a build another launch submitted
#            (cluster/launch_strength_run.sh / launch_time_run.sh, docs/time_strength_runs.md section 11). No pull and
#            no checkout move: $W2 must already be at the pin (refused otherwise); the engines may still be missing
#            (that build makes them), rl-loop must already list what the switches need. sacct first, as
#            launch_exploit_pilot.sh: COMPLETED -> no dependency, PENDING/RUNNING -> afterok, failed or unknown ->
#            refused. The chain and the incumbent's arms wait on it and RUN_ROOT/pilot_jobs.tsv gets its build row
#            (the watchdog cancels the run if it fails). Without BUILD_ID nothing changes.
# Then, in this order:
#   THINK=1  cluster/think_gain_check.sbatch (-J tg_<RUN>), as the league pilot.
#   chain    cluster/launch_full_run.sh (unchanged). Its chain jobs wait (afterok) on the build and the think check
#            through an sbatch shim first on its PATH, as cluster/launch_league_pilot.sh does.
#   WIDE=1   the incumbent: it13 widened, $W2/engine/models/twin-s-clock-wide.onnx with its checkpoint
#            $W2/artifacts/distill/twin-s-clock-wide/twin-s-clock-wide.pt (`python -m hivemind.wave2 widen` makes
#            both when missing). Once launch_full_run.sh has made the run folder, both are copied into its models/
#            and artifacts/, where the first job's `hivemind.wave2 init --wide` keeps them: the lineage's first
#            generator is that file, so the arms below are the ones rl-loop's gate looks up (sha256). WIDE=0: it13.
#   GATE2=1  runs/full/<RUN>/gate2/wave2.json (python -m hivemind.gate2 wave2-json --wave2 <WAVE2_EXTRA>) and the
#            incumbent's arms through cluster/gate2_match.sh with GATE2_RULES=real and the GATE2_* settings (spec v7
#            3.3 defaults; one off its default also goes to rl-loop as --gate2-*). A failure here is a warning:
#            rl-loop's gate2 stage submits them itself.
# Cost: about 40 GPU-hours for iteration 1 and 29 for iteration 2 at the league pilot's rates (spec v7 7.1, less
# league and think labels); the durative tree's self-play rate under pace mode is not measured on PACE yet. The
# watchdog stops the run at GPU_HOURS (100). Status: python3 cluster/league_pilot_status.py runs/full/<RUN>.
# Local checks (tests/cluster/test_real_pilot.py) only: PILOT_REF (pin file), PILOT_W2, PILOT_SP_ENGINE,
# PILOT_MATCH_ENGINE, PILOT_PY (wave2-hivemind python), PILOT_LAUNCH, PILOT_GATE2_SCRIPT, PILOT_THINK_CHECK, IT13_ONNX,
# WIDE_ONNX, WIDE_PT.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
RUN="${RUN:-real1}"
DRY_RUN="${DRY_RUN:-0}"
BUILD="${BUILD:-0}"
PACE="${PACE:-1}"; LEAGUE="${LEAGUE:-0}"; THINK="${THINK:-0}"; GATE2="${GATE2:-1}"
GATE2_RULE="${GATE2_RULE:-equal_first}"
EXTRA="${EXTRA:-}"
RESUME="${RESUME:-0}"
BUILD_ID="${BUILD_ID:-}"
if [ -n "$BUILD_ID" ]; then
  case "$BUILD_ID" in *[!0-9]*) [ "$DRY_RUN" = 1 ] || { echo "BUILD_ID is a Slurm job id" >&2; exit 1; } ;; esac
  [ "${BUILD:-0}" = 1 ] && { echo "BUILD_ID waits on another launch's build: not with BUILD=1" >&2; exit 1; }
  NO_PULL=1   # never move the checkout under the run that submitted the build
fi
for v in DRY_RUN BUILD PACE LEAGUE THINK GATE2 RESUME; do
  case "${!v}" in 0|1) ;; *) echo "$v is 0 or 1" >&2; exit 1 ;; esac
done
case "$GATE2_RULE" in equal_first|sprt|time_first) ;; *) echo "GATE2_RULE is equal_first or sprt (the strict rules), or time_first (the time-only run)" >&2; exit 1 ;; esac
# Real rules only: EXTRA may not switch a rule back, nor set the gate's rules past GATE2_RULE / real.
for a in $EXTRA; do
  case "$a" in
    --hybrid|--hybrid=*|--hybrid-*|--sit-gate|--sit-gate=*|--durative-tree|--durative-tree=*|--sit-plane|--sit-plane=*|\
    --sitoff-ms|--sitoff-ms=*|--flag-loss|--flag-loss=*|--blockable-check-not-mate|--blockable-check-not-mate=*|\
    --fifty-move-draw|--fifty-move-draw=*|--gate2-rule|--gate2-rule=*|--gate2-game-rules|--gate2-game-rules=*)
      echo "refused: EXTRA sets ${a%%=*}; the real pilot fixes the rules (--real-rules, GATE2_RULE, --gate2-game-rules real)" >&2
      exit 1 ;;
  esac
  # rl-loop's argparse also takes an unambiguous abbreviation (--sitoff 5000, --sit-gat true): a prefix of one of
  # those flags is refused as well (--gate2 itself is a flag of its own; rl-loop refuses what is left, wave2.from_args)
  w="${a%%=*}"
  case "$w" in --gate2|--) ;; --*)
    for f in --hybrid --sit-gate --durative-tree --sit-plane --sitoff-ms --flag-loss --blockable-check-not-mate \
             --fifty-move-draw --gate2-rule --gate2-game-rules; do
      if [[ "$f" == "$w"* ]]; then
        echo "refused: EXTRA sets $w (argparse reads it as $f); the real pilot fixes the rules (--real-rules, GATE2_RULE, --gate2-game-rules real)" >&2
        exit 1
      fi
    done ;;
  esac
done
RUNS_DIR="${FULL_RUNS:-runs/full}"   # FULL_RUNS only for dry runs (as launch_full_run.sh)
NEED=d5802ee8f962f33bd211be499b1b9b9e5010ec57   # raw-policy opening sample fix (hybrid1 it3 seg04 crash)
NEED_RULES=ba6a48b53051ac558c41327f92f83ed743ad6ca4   # rl-loop --gate2-game-rules (the gate's games under real rules)
NEED_CTEST=7e4c0831947ba3ac565c832ce0d1c19b43e69917   # FiftyMoveDraw test passes under ctest (cluster/build.sh's wave2 check)

# The pull first, then this script again from the pulled copy (bash reads a script as it runs).
if [ "$DRY_RUN" != 1 ] && [ "${NO_PULL:-0}" != 1 ] && [ -z "${PILOT_PULLED:-}" ]; then
  git fetch -q origin
  git checkout -q custom-engine
  git pull -q --ff-only
  PILOT_PULLED=1 exec bash cluster/launch_real_pilot.sh
fi
echo "code: $(git log --oneline -1)"

REF="${PILOT_REF:-cluster/wave2_engine.ref}"
W2="${PILOT_W2:-third_party/wave2-hivemind}"
SP_ENGINE_BIN="${PILOT_SP_ENGINE:-$W2/engine/build-sp1/hivemind}"
MATCH_ENGINE_BIN="${PILOT_MATCH_ENGINE:-$W2/engine/build-ninja/hivemind}"
W2PY="${PILOT_PY:-$W2/.venv/bin/python}"
case "$W2PY" in /*) ;; *) W2PY="$PWD/$W2PY" ;; esac   # run from inside $W2
LAUNCH="${PILOT_LAUNCH:-cluster/launch_full_run.sh}"
GATE2_SCRIPT="${PILOT_GATE2_SCRIPT:-cluster/gate2_match.sh}"
THINK_CHECK="${PILOT_THINK_CHECK:-cluster/think_gain_check.sbatch}"
IT13="${IT13_ONNX:-$W2/engine/models/twin-s-clock-it13.onnx}"
WIDE_ONNX="${WIDE_ONNX:-$W2/engine/models/twin-s-clock-wide.onnx}"
WIDE_PT="${WIDE_PT:-$W2/artifacts/distill/twin-s-clock-wide/twin-s-clock-wide.pt}"

sb() { if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN sbatch $*" >&2; echo "dry$RANDOM"; else sbatch "$@"; fi; }

# Pilot settings; the env overrides them, launch_full_run.sh checks them.
WIDE="${WIDE:-1}"; ITERS="${ITERS:-2}"; GAMES_PER_ITER="${GAMES_PER_ITER:-10000}"; WORKERS="${WORKERS:-3}"
SEGMENT_GAMES="${SEGMENT_GAMES:-500}"; GPU_HOURS="${GPU_HOURS:-100}"; CHAIN="${CHAIN:-2}"
case "$WIDE" in 0|1) ;; *) echo "WIDE is 0 or 1" >&2; exit 1 ;; esac
# Gate settings (spec v7 2 and 3.3). Off-default values also go to rl-loop as --gate2-* flags.
GATE2_GAMES="${GATE2_GAMES:-400}"; GATE2_PARTS="${GATE2_PARTS:-4}"; GATE2_BASE_MS="${GATE2_BASE_MS:-60000}"
GATE2_FREE_K="${GATE2_FREE_K:-160}"; GATE2_EQUAL_K="${GATE2_EQUAL_K:-110}"; GATE2_SEED_BASE="${GATE2_SEED_BASE:-7000}"
GATE2_OPP_SIT="${GATE2_OPP_SIT:-observed}"; GATE2_ARMS="${GATE2_ARMS:-equal free}"
if [ "$WIDE" = 1 ]; then INCUMBENT="$WIDE_ONNX"; else INCUMBENT="$IT13"; fi

echo "real-rules pilot $RUNS_DIR/$RUN: $ITERS iterations of $GAMES_PER_ITER games, wide $WIDE, $WORKERS workers," \
     "cap $GPU_HOURS GPU-hours"
echo "cost: about 40 GPU-hours for iteration 1 (self-play ~13, val 0.7, train 1.7, 100 ms gate 1.2, gate2 candidate"
echo "      10.7 + incumbent 10.7, main job idle while the gate runs ~1.5) and about 29 for iteration 2, at the league"
echo "      pilot's rates; the durative tree's self-play rate under pace is not measured on PACE: the watchdog stops"
echo "      the run at $GPU_HOURS"

# ------------------------------------------------------------------ pin
pin=$(tr -d '[:space:]' < "$REF")
[ -n "$pin" ] || { echo "$REF is empty" >&2; exit 1; }
if ! git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null && [ "$DRY_RUN" != 1 ]; then
  git -C "$W2" fetch -q fork talisman/wave2 2>/dev/null || git -C "$W2" fetch -q origin 2>/dev/null || true
fi
git -C "$W2" cat-file -e "$pin^{commit}" 2>/dev/null \
  || { echo "the pin $pin ($REF) is not in $W2: git -C $W2 fetch fork talisman/wave2" >&2; exit 1; }
for need in "$NEED:raw-policy opening crash fix" "$NEED_RULES:rl-loop --gate2-game-rules" \
            "$NEED_CTEST:FiftyMoveDraw test under ctest"; do
  if ! git -C "$W2" merge-base --is-ancestor "${need%%:*}" "$pin" 2>/dev/null; then
    echo "refused: the pin $pin ($REF) does not contain ${need:0:7} (${need#*:}); the pilot needs it" >&2
    exit 1
  fi
done
echo "pin: $pin (contains d5802ee, ba6a48b, 7e4c083)"
if [ -e "$RUNS_DIR/$RUN" ] && [ "$RESUME" != 1 ]; then
  echo "$RUNS_DIR/$RUN exists: pick a new RUN (RESUME=1 passes on to launch_full_run.sh)" >&2
  exit 1
fi

# ------------------------------------------------------------------ rl-loop flags
flags="--real-rules"
[ "$PACE" = 1 ] && flags="$flags --pace"
[ "$LEAGUE" = 1 ] && flags="$flags --league"
[ "$THINK" = 1 ] && flags="$flags --think-labels --think-policy --think-weight 0.1"
if [ "$GATE2" = 1 ]; then
  flags="$flags --gate2 --gate2-rule $GATE2_RULE --gate2-game-rules real"
  [ "$GATE2_ARMS" = "equal free" ] || { echo "GATE2_ARMS: rl-loop's gate needs both arms (equal free)" >&2; exit 1; }
  for kv in GAMES:400 PARTS:4 BASE_MS:60000 FREE_K:160 EQUAL_K:110 SEED_BASE:7000 OPP_SIT:observed; do
    v="GATE2_${kv%%:*}"
    if [ "${!v}" != "${kv#*:}" ]; then
      flag=$(tr 'A-Z_' 'a-z-' <<<"${kv%%:*}")
      flags="$flags --gate2-$flag ${!v}"
    fi
  done
  # rl-loop refuses a gate whose minimum (150 pairs, gate2.MIN_PAIRS) is more than it plays: a short gate (the build
  # checks' 40 games) asks for every pair it plays instead.
  [ $((GATE2_GAMES / 2)) -lt 150 ] && flags="$flags --gate2-min-pairs $((GATE2_GAMES / 2))"
fi
[ -n "$EXTRA" ] && flags="$flags $EXTRA"
echo "WAVE2_EXTRA: $flags"

# ------------------------------------------------------------------ engines
need_engine=(--sit-plane --fifty-move-draw); need_loop=(--real-rules)
[ "$WIDE" = 1 ] && need_loop+=(--wide)
[ "$PACE" = 1 ] && { need_engine+=(--pace-k-min); need_loop+=(--pace); }
[ "$LEAGUE" = 1 ] && { need_engine+=(--opponent-model); need_loop+=(--league); }
[ "$THINK" = 1 ] && { need_engine+=(--think-policy); need_loop+=(--think-labels); }
[ "$GATE2" = 1 ] && need_loop+=(--gate2 --gate2-rule --gate2-game-rules)
engine_help() {  # PACE's modules (TensorRT libraries) when there; not `| grep -q` (SIGPIPE under pipefail)
  ( [ -f cluster/modules.sh ] && source cluster/modules.sh >/dev/null 2>&1; "$1" --help 2>&1 ) || true
}
check() {  # prints one line per thing the switches on need and the checkout lacks
  local have help e o
  have=$(git -C "$W2" rev-parse HEAD)
  [ "$have" = "$pin" ] || echo "$W2 is at $have, not the pin $pin"
  for e in "$SP_ENGINE_BIN" "$MATCH_ENGINE_BIN"; do
    if [ ! -x "$e" ]; then echo "$e missing"; continue; fi
    help=$(engine_help "$e")
    for o in "${need_engine[@]}"; do grep -qF -- "$o" <<<"$help" || echo "$e lists no $o"; done
  done
  if [ ! -x "$W2PY" ]; then echo "$W2PY missing (wave2-hivemind env)"
  else
    help=$(cd "$W2" && "$W2PY" -m hivemind rl-loop --help 2>&1 || true)
    for o in "${need_loop[@]}"; do grep -qF -- "$o" <<<"$help" || echo "rl-loop lists no $o"; done
  fi
  return 0
}
missing=$(check)
if [ -n "$BUILD_ID" ] && [ -n "$missing" ]; then
  # The shared build makes the engines; the checkout and rl-loop must already be right (nothing moves them here).
  left=$(grep -v -e "^$SP_ENGINE_BIN " -e "^$MATCH_ENGINE_BIN " <<<"$missing" || true)
  if [ -n "$left" ]; then
    echo "refused with BUILD_ID=$BUILD_ID (no checkout move, no build here):" >&2
    sed 's/^/  /' <<<"$left" >&2
    exit 1
  fi
  sed "s/^/the build $BUILD_ID makes: /" <<<"$missing"
  missing=""
fi
build_wrap="cd $PWD && CMAKE_BUILD_PARALLEL_LEVEL=2 bash cluster/build.sh && bash -c '. cluster/env.sh && bash cluster/build_sp1.sh'"
if [ -n "$missing" ] && [ "$BUILD" != 1 ]; then
  echo "not ready for the switches on:" >&2
  sed 's/^/  /' <<<"$missing" >&2
  echo "build at the pin first (GPU node; as cluster/launch_wave2c.sh): cluster/build.sh builds build-ninja," \
       "cluster/build_sp1.sh build-sp1:" >&2
  echo "  BUILD=1 RUN=$RUN bash cluster/launch_real_pilot.sh   (moves $W2 to the pin, submits the build, the run waits on it)" >&2
  echo "  or by hand: git -C $W2 checkout --detach $pin; sbatch -A paceship-bughouse -q inferno -N1 -n6 --mem=64G" \
       "--gres=gpu:rtx_6000:1 -t 4:00:00 -J lb_$RUN --wrap \"$build_wrap\"" >&2
  exit 1
fi
[ -z "$missing" ] && echo "engines: build-sp1, build-ninja and rl-loop list the options the switches need"

deps=()
B=""
if [ "$BUILD" = 1 ]; then
  [ -n "$missing" ] && sed 's/^/build for: /' <<<"$missing"
  if [ "$DRY_RUN" != 1 ]; then
    names=$(squeue -h -u "$USER" -o "%j") || { echo "squeue failed" >&2; exit 1; }
    busy=$(grep -v -e watchdog -e "^$" <<<"$names" | sort -u | tr "\n" " " || true)
    if [ -n "$busy" ] && [ "${ALLOW_BUSY:-0}" != 1 ]; then
      echo "jobs of yours still queued: $busy" >&2
      echo "The build rebuilds the engines in $W2 that they may run: wait for them, or ALLOW_BUSY=1" >&2
      exit 1
    fi
  fi
  if [ "$(git -C "$W2" rev-parse HEAD)" != "$pin" ]; then
    if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: would move $W2 to the pin $pin" >&2
    else
      [ -z "$(git -C "$W2" status --porcelain --untracked-files=no)" ] \
        || { echo "$W2 has uncommitted changes and is not at the pin $pin: commit or move them first" >&2; exit 1; }
      git -C "$W2" -c advice.detachedHead=false checkout -q --detach "$pin"
      echo "moved $W2 to the pin $pin"
      left=$(check | grep '^rl-loop' || true)
      [ -z "$left" ] || { echo "the pin's rl-loop itself lacks what the switches need (a build does not help):" >&2
                          echo "$left" >&2; exit 1; }
    fi
  fi
  B=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=64G --gres=gpu:rtx_6000:1 -t 4:00:00 \
        -J "lb_$RUN" -o "lb_${RUN}_%j.log" --wrap "$build_wrap")
  deps+=("$B")
  echo "build: $B (lb_$RUN, log lb_${RUN}_$B.log)"
fi
BUILD_TSV=""
if [ -n "$BUILD_ID" ]; then
  BUILD_TSV="$BUILD_ID"
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: would check BUILD_ID $BUILD_ID with sacct (COMPLETED: no dependency)" >&2; B="$BUILD_ID"
  else
    st=$(sacct -n -X -j "$BUILD_ID" -o State 2>/dev/null | awk 'NF { print $1; exit }' || true)
    [ -n "$st" ] || st=$(squeue -h -j "$BUILD_ID" -o %T 2>/dev/null | head -1 || true)
    case "$st" in
      COMPLETED) echo "shared build $BUILD_ID: COMPLETED, nothing to wait for" ;;
      PENDING|RUNNING|CONFIGURING|COMPLETING|REQUEUED|RESIZING|SUSPENDED) echo "shared build $BUILD_ID: $st, waiting on it"; B="$BUILD_ID" ;;
      *) echo "BUILD_ID=$BUILD_ID: ${st:-unknown to sacct and squeue}: cannot be waited on" >&2; exit 1 ;;
    esac
  fi
  [ -n "$B" ] && deps+=("$B")
fi

# ------------------------------------------------------------------ the incumbent's file (WIDE=1: it13 widened)
if [ "$WIDE" = 1 ] && { [ ! -f "$WIDE_ONNX" ] || [ ! -f "$WIDE_PT" ]; }; then
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: would widen it13 (python -m hivemind.wave2 widen) for $WIDE_ONNX and $WIDE_PT" >&2
  else
    echo "widening it13: python -m hivemind.wave2 widen --models $(dirname "$WIDE_ONNX") --artifacts" \
         "$(dirname "$(dirname "$WIDE_PT")")"
    (cd "$W2" && "$W2PY" -m hivemind.wave2 widen --models "$(cd "$(dirname "$WIDE_ONNX")" && pwd)" \
       --artifacts "$(mkdir -p "$(dirname "$(dirname "$WIDE_PT")")" && cd "$(dirname "$(dirname "$WIDE_PT")")" && pwd)") \
      > /dev/null || echo "warning: widening failed: the first job widens it13 itself and rl-loop submits the" \
                          "incumbent's arms" >&2
  fi
fi

# ------------------------------------------------------------------ think check
T=""
if [ "$THINK" = 1 ]; then
  if [ ! -f "$THINK_CHECK" ]; then
    if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN warning: $THINK_CHECK missing (spec v7 6.3, WP4)" >&2
    else echo "$THINK_CHECK missing (spec v7 6.3): THINK=1 needs it, THINK=0 drops the think switches" >&2; exit 1; fi
  fi
  dep=(); [ -n "$B" ] && dep=("--dependency=afterok:$B")
  T=$(sb --parsable -J "tg_$RUN" -o "tg_${RUN}_%j.log" ${dep[@]+"${dep[@]}"} "$THINK_CHECK")
  deps+=("$T")
  echo "think check: $T (tg_$RUN, log tg_${RUN}_$T.log)"
fi

# ------------------------------------------------------------------ chain
shim=""
if [ "${#deps[@]}" -gt 0 ]; then
  after="afterok:$(IFS=:; echo "${deps[*]}")"
  if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: the chain's sbatch gets --dependency=$after,singleton (sbatch shim)" >&2
  else
    real=$(command -v sbatch) || { echo "no sbatch on PATH" >&2; exit 1; }
    shim=$(mktemp -d "${TMPDIR:-/tmp}/real_pilot.XXXXXX")
    cat > "$shim/sbatch" <<EOF
#!/bin/bash
# cluster/launch_real_pilot.sh: the chain (--dependency=singleton) also waits for the build and the think check.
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
env -u CONFIG -u BALANCE -u PACE -u LEAGUE -u THINK -u GATE2 -u GATE2_RULE -u BUILD -u BUILD_ID -u EXTRA \
  PATH="${shim:+$shim:}$PATH" RUN="$RUN" WAVE2_EXTRA="$flags" WIDE="$WIDE" ITERS="$ITERS" \
  GAMES_PER_ITER="$GAMES_PER_ITER" WORKERS="$WORKERS" SEGMENT_GAMES="$SEGMENT_GAMES" GPU_HOURS="$GPU_HOURS" \
  CHAIN="$CHAIN" RESUME="$RESUME" NO_PULL=1 DRY_RUN="$DRY_RUN" bash "$LAUNCH" || rc=$?
[ -n "$shim" ] && rm -r "$shim"
if [ "$rc" != 0 ]; then
  echo "launch_full_run.sh failed ($rc)${B:+; build $B}${T:+; think check $T}: cancel them if the run is not relaunched" >&2
  exit "$rc"
fi
ROOT="$RUNS_DIR/$RUN"
if [ "$DRY_RUN" != 1 ]; then
  { [ -n "${BUILD_TSV:-$B}" ] && printf 'build\t%s\n' "${BUILD_TSV:-$B}"; [ -n "$T" ] && printf 'think_check\t%s\n' "$T"; true; } >> "$ROOT/pilot_jobs.tsv"
fi

# ------------------------------------------------------------------ WIDE=1: the lineage starts from this file
# hivemind.wave2 init --wide keeps a widened it13 already in the run's models/ and artifacts/ (and widens one only when
# either is missing), so the first generator is exactly the incumbent whose arms are submitted below.
if [ "$WIDE" = 1 ]; then
  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY_RUN: would copy $WIDE_ONNX to $ROOT/models/ and $WIDE_PT to $ROOT/artifacts/twin-s-clock-wide/" >&2
  elif [ -f "$WIDE_ONNX" ] && [ -f "$WIDE_PT" ]; then
    mkdir -p "$ROOT/models" "$ROOT/artifacts/twin-s-clock-wide"
    for pair in "$WIDE_ONNX:$ROOT/models/twin-s-clock-wide.onnx" \
                "$WIDE_PT:$ROOT/artifacts/twin-s-clock-wide/twin-s-clock-wide.pt"; do
      dst="${pair#*:}"
      [ -f "$dst" ] || { cp "${pair%%:*}" "$dst.tmp" && mv "$dst.tmp" "$dst"; }
    done
    echo "wide start: $(shasum -a 256 "$ROOT/models/twin-s-clock-wide.onnx" | cut -c1-16) in $ROOT/models" \
         "(the first job's init keeps it)"
  else
    echo "warning: no widened it13 ($WIDE_ONNX, $WIDE_PT): the first job widens it13 itself" >&2
  fi
fi

# ------------------------------------------------------------------ gate2: wave2.json + the incumbent's arms
if [ "$GATE2" = 1 ]; then
  g2root="$ROOT"
  # A dry run writes wave2.json and lets gate2_match.sh (DRY_RUN=1) make its net dir in a scratch copy under runs/
  # (the script refuses a folder outside runs/), removed at the end.
  [ "$DRY_RUN" = 1 ] && { mkdir -p runs; g2root="$(mktemp -d "$PWD/runs/.real_pilot_dry.XXXXXX")/$RUN"; }
  mkdir -p "$g2root/gate2"
  # gate2_match.sh reads the run's engine from launch_settings.txt (launch_full_run.sh wrote it; not in a dry run)
  [ -f "$g2root/launch_settings.txt" ] || echo "config pilot-dry-run  engine $pin" > "$g2root/launch_settings.txt"
  # shellcheck disable=SC2086  # the flags are split on purpose
  wave2_args=(--wave2 $flags)   # wave2-json ignores the non-wave-2 flags (named on stderr)
  [ -n "${BASE_MIX:-}" ] && wave2_args+=(--base-mix "$BASE_MIX")
  if (cd "$W2" && "$W2PY" -m hivemind.gate2 wave2-json "${wave2_args[@]}") > "$g2root/gate2/wave2.json.tmp"; then
    mv "$g2root/gate2/wave2.json.tmp" "$g2root/gate2/wave2.json"
    echo "gate2: $ROOT/gate2/wave2.json from wave2-json ${wave2_args[*]}"
    [ "$DRY_RUN" = 1 ] && echo "DRY_RUN: wave2.json written to the scratch copy $g2root/gate2 only" >&2
  else
    rm -f "$g2root/gate2/wave2.json.tmp"
    echo "warning: python -m hivemind.gate2 wave2-json failed: no wave2.json; rl-loop writes it at its first gate2" \
         "stage and the incumbent's arms are submitted then" >&2
  fi
  if [ -f "$g2root/gate2/wave2.json" ]; then
    if [ "$WIDE" = 0 ] && [ ! -f "$IT13" ] && [ "$DRY_RUN" != 1 ]; then
      (cd "$W2" && "$W2PY" -c 'import sys; from hivemind.cli.fetch_network import fetch_network as f; f("clock-it13", sys.argv[1])' \
        "$(cd "$(dirname "$IT13")" && pwd)") || true
    fi
    if [ ! -f "$GATE2_SCRIPT" ]; then
      echo "warning: $GATE2_SCRIPT missing (spec v7 3.3): the incumbent's arms are submitted by rl-loop" >&2
    elif [ ! -f "$INCUMBENT" ] && [ "$DRY_RUN" != 1 ]; then
      echo "warning: $INCUMBENT missing: the incumbent's arms are submitted by rl-loop at iteration 1" >&2
    else
      g2env=(GATE2_GAMES="$GATE2_GAMES" GATE2_PARTS="$GATE2_PARTS" GATE2_BASE_MS="$GATE2_BASE_MS"
             GATE2_FREE_K="$GATE2_FREE_K" GATE2_EQUAL_K="$GATE2_EQUAL_K" GATE2_SEED_BASE="$GATE2_SEED_BASE"
             GATE2_OPP_SIT="$GATE2_OPP_SIT" GATE2_ARMS="$GATE2_ARMS" GATE2_RULES=real DRY_RUN="$DRY_RUN")
      [ -n "$B" ] && g2env+=(SBATCH_DEPENDENCY="afterok:$B")   # eval jobs wait for the engines too
      echo "gate2 incumbent: GATE2_RULES=real bash $GATE2_SCRIPT $g2root incumbent $INCUMBENT${B:+ (after the build $B)}"
      if [ ! -f "$INCUMBENT" ]; then
        echo "DRY_RUN: $INCUMBENT is made by the widening above; not called" >&2
      else
        env "${g2env[@]}" bash "$GATE2_SCRIPT" "$g2root" incumbent "$INCUMBENT" \
          || echo "warning: $GATE2_SCRIPT failed for the incumbent: rl-loop's gate2 stage submits it" >&2
      fi
    fi
  fi
  [ "$DRY_RUN" = 1 ] && rm -r "$(dirname "$g2root")"
fi
echo "status: python3 cluster/league_pilot_status.py $ROOT    cap: $GPU_HOURS GPU-hours (full_, sp_, g2_, tg_, lb_ jobs)"
