#!/bin/bash
# Builds Fairy-Stockfish (third_party/Fairy-Stockfish, the submodule's commit) for the exploiter arm vs Fairy
# (docs/custom_engine_spec_v8_exploiters.md 6.5). Run from anywhere; on PACE the league pilot's build job runs it
# (launch_league_pilot.sh FAIRY_BUILD=1).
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
run git submodule update --init "$FSF"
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
.venv/bin/python - "$check" "$commit" "$ARCH" "$COMP" "$nps" "${nnue:-}" <<'EOF'
import json, os, socket, sys, time
path, commit, arch, comp, nps, nnue = sys.argv[1:]
json.dump({"commit": commit, "arch": arch, "comp": comp, "bench_nps": int(nps), "bughouse": True,
           "nnue": os.path.basename(nnue) or None, "host": socket.gethostname(),
           "when": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(path + ".tmp", "w"), indent=1)
os.replace(path + ".tmp", path)
EOF
echo "build_fairy: PASS $SRC/stockfish $commit $ARCH, variant bughouse, bench $nps nps -> $check"
