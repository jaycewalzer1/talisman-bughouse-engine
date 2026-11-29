#!/bin/bash
# Re-scores our engine under real bughouse rules (docs/real_rules.md) on PACE, from the repo root:
#   DRY_RUN=1 BUILD=1 bash cluster/launch_real_rescore.sh   # prints what it would do, submits nothing
#   BUILD=1 bash cluster/launch_real_rescore.sh             # build at the pin, then the matches after it
#   bash cluster/launch_real_rescore.sh                     # later: merges finished parts (re-run until done)
# One gate2 equal arm per row (cluster/gate2_match.sh, GATE2_RULES=real, GATE2_ARMS=equal): our engine with the
# it13 network at clock_k 110 against upstream-it13 at clock_k 110, GATE2_GAMES (400 = 200 colour-swapped pairs)
# at GATE2_BASE_MS (60000), the arena without sit-off adjudication. Rows (ROWS picks some):
#   gated      the hybrid as trained so far: v3 tree, sit gate on (--durative-tree false --sit-gate true --hybrid)
#   real       --real-rules: durative tree, no sit gate, sit plane always, no sit-off, drop-blockable never mate,
#              no fifty-move draw
#   real_cont  --real-rules with the wave 2c continuity fixes (--continuity, tolerance 1000 ms)
# Each row is its own run root runs/rescore_real/<row> (launch_settings.txt names the engine, gate2/wave2.json the
# options). Upstream it13 keeps its own sit gate and mate rule: that is the opponent's play, not a rule
# (docs/real_rules.md O1). Cost: about 7 GPU-hours per row (4 parts), plus the build.
# BUILD=1 needs third_party/wave2-hivemind at cluster/wave2_engine.ref (it moves a clean checkout there) and no job
# of yours queued (ALLOW_BUSY=1 overrides): the build rewrites the engines queued jobs may run.
set -euo pipefail
cd "$(dirname "$0")/.."
DRY_RUN="${DRY_RUN:-0}"; BUILD="${BUILD:-0}"
ROWS="${ROWS:-gated real real_cont}"
W2=third_party/wave2-hivemind
W2PY="$PWD/$W2/.venv/bin/python"
IT13="${IT13_ONNX:-$W2/engine/models/twin-s-clock-it13.onnx}"
pin=$(cat cluster/wave2_engine.ref)
ROOT_DIR=runs/rescore_real
sb() { if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: sbatch $*" >&2; echo 0; else sbatch "$@"; fi; }

flags_of() {
  case "$1" in
    gated) echo "--wave2 --durative-tree false --sit-gate true --hybrid" ;;
    real) echo "--wave2 --real-rules" ;;
    real_cont) echo "--wave2 --real-rules --continuity --team-tree-reuse-tolerance-ms 1000" ;;
    *) echo "unknown row '$1' (gated, real, real_cont)" >&2; return 1 ;;
  esac
}
for r in $ROWS; do flags_of "$r" > /dev/null; done
[ -f "$IT13" ] || [ "$DRY_RUN" = 1 ] || { echo "$IT13 missing" >&2; exit 1; }

B=""
if [ "$BUILD" = 1 ]; then
  if [ "$DRY_RUN" != 1 ]; then
    busy=$(squeue -h -u "$USER" -o "%j" | grep -v -e watchdog -e "^$" | sort -u | tr "\n" " " || true)
    if [ -n "$busy" ] && [ "${ALLOW_BUSY:-0}" != 1 ]; then
      echo "jobs of yours still queued: $busy (the build rewrites their engines; wait, or ALLOW_BUSY=1)" >&2; exit 1
    fi
  fi
  if [ "$(git -C "$W2" rev-parse HEAD)" != "$pin" ]; then
    if [ "$DRY_RUN" = 1 ]; then echo "DRY_RUN: would move $W2 to the pin $pin" >&2
    else
      [ -z "$(git -C "$W2" status --porcelain --untracked-files=no)" ] \
        || { echo "$W2 has uncommitted changes and is not at the pin $pin" >&2; exit 1; }
      git -C "$W2" -c advice.detachedHead=false checkout -q --detach "$pin"
      echo "moved $W2 to the pin $pin"
    fi
  fi
  wrap="cd $PWD && CMAKE_BUILD_PARALLEL_LEVEL=2 bash cluster/build.sh && bash -c '. cluster/env.sh && bash cluster/build_sp1.sh'"
  B=$(sb --parsable -A paceship-bughouse -q inferno -N1 -n6 --mem=64G --gres=gpu:rtx_6000:1 -t 4:00:00 \
        -J lb_rescore_real -o "lb_rescore_real_%j.log" --wrap "$wrap")
  echo "build: $B (lb_rescore_real)"
elif [ "$(git -C "$W2" rev-parse HEAD)" != "$pin" ]; then
  echo "$W2 is not at the pin $pin: BUILD=1 first" >&2; exit 1
fi

for r in $ROWS; do
  root="$ROOT_DIR/$r"
  [ "$DRY_RUN" = 1 ] && { mkdir -p runs; root="$(mktemp -d "$PWD/runs/.rescore_dry.XXXXXX")/$r"; }
  mkdir -p "$root/gate2"
  [ -f "$root/launch_settings.txt" ] || echo "config rescore-$r  engine $pin" > "$root/launch_settings.txt"
  if [ ! -f "$root/gate2/wave2.json" ]; then
    # shellcheck disable=SC2046  # the flags are split on purpose
    (cd "$W2" && "$W2PY" -m hivemind.gate2 wave2-json $(flags_of "$r")) > "$root/gate2/wave2.json.tmp"
    mv "$root/gate2/wave2.json.tmp" "$root/gate2/wave2.json"
  fi
  echo "row $r: $(flags_of "$r")  ->  $root"
  g2env=(GATE2_RULES=real GATE2_ARMS=equal DRY_RUN="$DRY_RUN")
  [ -n "$B" ] && [ "$B" != 0 ] && g2env+=(SBATCH_DEPENDENCY="afterok:$B")
  env "${g2env[@]}" bash cluster/gate2_match.sh "$root" "$r" "$IT13"
  [ "$DRY_RUN" = 1 ] && rm -r "$(dirname "$root")"
done
echo "re-run without BUILD to merge; scores: runs/rescore_real/<row>/gate2/nets/*/equal/summary.json"
