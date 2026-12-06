#!/bin/bash
# Builds Fairy-Stockfish (third_party/Fairy-Stockfish, the submodule's commit) for the exploiter arm vs Fairy
# (docs/custom_engine_spec_v8_exploiters.md 6.5). Run from anywhere; on PACE its own build job fb_<XFAIRY_RUN> runs
# it (cluster/launch_exploit_pilot.sh BUILD=1, on the game jobs' node class --gres=gpu:rtx_6000:1, so the arch picked
# here is the game nodes'; only the Fairy arm waits on it).
# The submodule: when its checkout is not at the commit the superproject records, `git submodule update --init` runs;
# FAIRY_NO_FETCH=1 (the build job: compute nodes may have no network) refuses instead; the launcher runs the update on
# the login node before submitting.
#   bash cluster/build_fairy.sh
# ARCH: x86-64-bmi2 on Intel CPUs with bmi2, x86-64-avx2 otherwise (AMD's bmi2 pext is slow), apple-silicon on Darwin;
# FAIRY_ARCH overrides. make -j4 COMP=gcc (FAIRY_COMP overrides; clang on Darwin). cluster/modules.sh is sourced for the
# compiler when it is there. Checks: the CECP handshake lists variant bughouse, and `stockfish bench` runs; its nps,
# the commit and the arch go to third_party/Fairy-Stockfish/src/build_check.json. Idempotent: a binary whose
# build_check.json names the submodule commit and this arch is not rebuilt. DRY_RUN=1 prints the steps only.
set -euo pipefail
cd "$(dirname "$0")/.." || exit 1
FSF=third_party/Fairy-Stockfish
SRC="$FSF/src"
CPUINFO="${FAIRY_CPUINFO:-/proc/cpuinfo}"  # tests point it at a fixture
FAIRY_FETCH_NNUE="${FAIRY_FETCH_NNUE:-0}"
FAIRY_NNUE_FILE="${FAIRY_NNUE_FILE:-bughouse-cd8cceab93fe.nnue}"
FAIRY_NNUE_URL="${FAIRY_NNUE_URL:-https://drive.usercontent.google.com/download?id=1qZVSzm5G_KRc33YCqmsPM6Ayxo3CI4ME&export=download&confirm=t}"

if [ -n "${FAIRY_ARCH:-}" ]; then
  ARCH="$FAIRY_ARCH"
elif [ "$(uname -s)" = Darwin ]; then
  ARCH=apple-silicon
elif [ -r "$CPUINFO" ] && grep -q GenuineIntel "$CPUINFO" && grep -qw bmi2 "$CPUINFO"; then
  ARCH=x86-64-bmi2
else
  ARCH=x86-64-avx2
fi
if [ -n "${FAIRY_COMP:-}" ]; then COMP="$FAIRY_COMP"; elif [ "$(uname -s)" = Darwin ]; then COMP=clang; else COMP=gcc; fi

run() {
  if [ "${DRY_RUN:-0}" = 1 ]; then printf 'DRY_RUN'; printf ' %q' "$@"; echo; else "$@"; fi
}

echo "build_fairy: ARCH=$ARCH COMP=$COMP"
want=$(git ls-tree HEAD "$FSF" 2>/dev/null | awk '$2 == "commit" { print $3 }' || true)
have=$(git -C "$FSF" rev-parse HEAD 2>/dev/null || true)
if [ -n "$want" ] && [ "$have" = "$want" ]; then
  echo "build_fairy: $FSF is at the recorded commit $want"
elif [ "${FAIRY_NO_FETCH:-0}" = 1 ]; then
  echo "build_fairy: FAIL: $FSF is at ${have:-nothing}, not the recorded ${want:-commit}, and FAIRY_NO_FETCH=1 (no" \
       "network on a compute node): run 'git submodule update --init $FSF' on the login node first" >&2
  exit 1
else
  run git submodule update --init "$FSF"
fi
if [ "$FAIRY_FETCH_NNUE" = 1 ] && [ ! -s "$SRC/$FAIRY_NNUE_FILE" ]; then
  if [ "${FAIRY_NO_FETCH:-0}" = 1 ]; then
    echo "build_fairy: FAIL: $SRC/$FAIRY_NNUE_FILE missing and FAIRY_NO_FETCH=1: run FAIRY_FETCH_NNUE=1 bash cluster/build_fairy.sh on the login node first" >&2
    exit 1
  fi
  echo "build_fairy: fetching Bughouse NNUE $FAIRY_NNUE_URL -> $SRC/$FAIRY_NNUE_FILE"
  run curl -fsSL "$FAIRY_NNUE_URL" -o "$SRC/$FAIRY_NNUE_FILE.tmp"
  [ "${DRY_RUN:-0}" = 1 ] || mv "$SRC/$FAIRY_NNUE_FILE.tmp" "$SRC/$FAIRY_NNUE_FILE"
fi
if [ "${DRY_RUN:-0}" = 1 ]; then
  commit=$(git -C "$FSF" rev-parse HEAD 2>/dev/null || echo unknown)
else
  commit=$(git -C "$FSF" rev-parse HEAD)
fi
check="$SRC/build_check.json"
if [ -x "$SRC/stockfish" ] && [ -f "$check" ] && .venv/bin/python -c '
import json, sys
c = json.load(open(sys.argv[1]))
sys.exit(0 if c.get("commit") == sys.argv[2] and c.get("arch") == sys.argv[3] and c.get("bughouse") else 1)' \
    "$check" "$commit" "$ARCH" 2>/dev/null; then
  echo "build_fairy: $SRC/stockfish is built for $commit $ARCH (build_check.json); nothing to do"
  exit 0
fi
[ -f cluster/modules.sh ] && [ "${DRY_RUN:-0}" != 1 ] && source cluster/modules.sh
run make -C "$SRC" -j4 build ARCH="$ARCH" COMP="$COMP"
if [ "${DRY_RUN:-0}" = 1 ]; then
  echo "DRY_RUN check: CECP handshake lists variant bughouse; stockfish bench nps -> $check"
  exit 0
fi

variants=$( (printf 'xboard\nprotover 2\n'; sleep 2; printf 'quit\n') | "$SRC/stockfish" 2>/dev/null | grep -o 'variants="[^"]*"' || true)
case ",${variants#variants=\"}" in
  *,bughouse,*|*,bughouse\"*) ;;
  *) echo "build_fairy: FAIL: the CECP handshake of $SRC/stockfish does not list variant bughouse ($variants)" >&2; exit 1 ;;
esac
bench=$("$SRC/stockfish" bench 2>&1 | tail -5)
nps=$(sed -n 's/^Nodes\/second *: *\([0-9]*\).*/\1/p' <<<"$bench")
[ -n "$nps" ] || { echo "build_fairy: FAIL: stockfish bench printed no nps: $bench" >&2; exit 1; }
nnue=$(ls "$SRC"/*.nnue 2>/dev/null | head -1 || true)
cpu_model=$(sed -n 's/^model name[[:space:]]*: *//p' "$CPUINFO" 2>/dev/null | head -1 || true)
[ -n "$cpu_model" ] || cpu_model=$(sysctl -n machdep.cpu.brand_string 2>/dev/null || true)
.venv/bin/python - "$check" "$commit" "$ARCH" "$COMP" "$nps" "${nnue:-}" "${cpu_model:-}" "${SLURM_JOB_ID:-}" <<'EOF'
import json, os, socket, sys, time
path, commit, arch, comp, nps, nnue, cpu_model, job = sys.argv[1:]
json.dump({"commit": commit, "arch": arch, "comp": comp, "bench_nps": int(nps), "bughouse": True,
           "nnue": os.path.basename(nnue) or None, "host": socket.gethostname(), "cpu_model": cpu_model or None,
           "slurm_job_id": job or None, "when": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(path + ".tmp", "w"), indent=1)
os.replace(path + ".tmp", path)
EOF
echo "build_fairy: PASS $SRC/stockfish $commit $ARCH, variant bughouse, bench $nps nps -> $check"
