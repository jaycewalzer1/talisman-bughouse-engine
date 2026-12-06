#!/bin/bash
# The real-clock two-score gate's matches for one network (docs/custom_engine_spec_v7_league.md 3.3): rl-loop --gate2
# calls this every few minutes for the candidate and the incumbent and decides once both net dirs are done
# (hivemind.gate2 decide). Same arena setup as the anchors (launch_anchor_match.sh): pool arena/pools/wave2.json,
# bughouse openings, v3 rules, MEASURE=1 with the warm measurement, equal clocks, one eval.sbatch job per arm and part.
#   bash cluster/gate2_match.sh RUN_ROOT LABEL ONNX     # from anywhere; RUN_ROOT is runs/full/<RUN>
# Arms, both against upstream-it13 (pool clock_k 110), our side with opp_sit_pace GATE2_OPP_SIT:
#   equal  our wave 2 contender at clock_k GATE2_EQUAL_K (110), no think head: strength at equal pace
#   free   clock_k GATE2_FREE_K (160) and think_head true: our time policy
# Contender options: RUN_ROOT/gate2/wave2.json (Options.as_dict(), written by rl-loop or `python -m hivemind.gate2
# wave2-json`), mapped onto arena options as launch_anchor_match.sh maps the gate's wave2 dict, plus model.
# Out: RUN_ROOT/gate2/nets/<first 16 hex of the ONNX sha256>/ {model.onnx, config.json (written once), jobs.tsv,
# <arm>/part<k>/ (eval rows, resumable), <arm>/summary.json, <arm>/pairs.tsv, done (both arms merged)}.
# summary.json: {"arm","label","sha16","games","pairs","score","score_ci","elo","wins","losses","draws","errors",
#   "turns_ahead" (the contender's share of clock-lead turns, clock_teams), "ms_per_node" {part: {key: ms}},
#   "think_head_missing" (when the rows count it), "parts","gave_up","contender_kw","opponent","base_ms"}
# pairs.tsv: part, pair_index, opening_id, contender_team, score_pair, game_ids (hivemind.gate2.read_pairs).
# Every network plays seed GATE2_SEED_BASE + k in part k, so candidate and incumbent meet the same openings in the
# same colours pair by pair. A net dir whose config.json settings differ from the current ones is refused.
# Idempotent: a call submits what is missing and merges what is finished, one line per action, nothing when there is
# nothing to do. A part with its summary.json is done, a part whose job (-J g2_<RUN>_<sha8>_<arm>_p<k>) is queued is
# left alone, any other part is submitted again (eval resumes its games) at most MAX_TRIES (3) times, then GAVE_UP
# (an arm whose parts are all done or given up is merged from the games they have). A failed squeue, NO_SUBMIT=1 or
# RUN_ROOT/STOP_WORKERS (the watchdog's GPU-hour cap) means merge only.
# Settings: GATE2_GAMES (400 per arm, 200 pairs), GATE2_PARTS (4), GATE2_BASE_MS (60000), GATE2_FREE_K (160),
# GATE2_EQUAL_K (110), GATE2_SEED_BASE (7000), GATE2_OPP_SIT (observed|own_k), GATE2_ARMS ("equal free"),
# GATE2_RULES (v3, or real: arena.sim.RULES_REAL, docs/real_rules.md; recorded in the settings only when real, so
# older net dirs compare as before; real also records "rules_rev", arena.sim.REAL_RULES_REV), GATE2_TIME (05:00:00), MAX_TRIES (3), DRY_RUN (1: print the sbatch commands, submit nothing), NO_SUBMIT,
# SBATCH_DEPENDENCY (e.g. afterok:<build job>; sbatch does not read it, so it is passed as --dependency).
# Spec v8 (docs/custom_engine_spec_v8_exploiters.md 6.4), all off unless asked for:
#   fairy  arm vs Fairy-Stockfish at equal pace (docs/fairy_equal_pace.md): pool arena/pools/wave2_fairy.json,
#          opponent fairy-equal (charge pace, pace_k GATE2_FAIRY_K 110, GATE2_FAIRY_THREADS 2 per seat), our side
#          clock_k GATE2_FAIRY_K, no think head; GATE2_FAIRY_WORKERS (1) games at a time; our ms/node measured beside
#          the Fairy team, idle (charged) and searching (MEASURE_UNDER_FAIRY; both in summary.json "fairy_measure"),
#          our engine kept off its cores (FAIRY_RESERVED_THREADS), wall
#          and charged time per side logged (ARENA_PACE_TELEMETRY, <arm>/part<k>/pace_telemetry.jsonl).
#   Every merged arm also writes <arm>/done; a call returns at once only when every arm it asks for is done, and the
#   net-level done is written when every arm of the call is merged. A net dir may hold any subset of arms: settings
#   are compared without "arms", an arm the dir lacks is added to config.json, and the fairy arm's own settings
#   (config.json "arm_settings") are compared per arm.
#   GATE2_REUSE_ROOT=<RUN_ROOT>[,...]: before submitting an arm, copy it (summary.json with "reused_from",
#   pairs.tsv, done) from another run's net dir for the same network that has it done with the same settings,
#   contender options and engine code.
set -euo pipefail
RUN_ROOT="${1:-}"; LABEL="${2:-}"; ONNX="${3:-}"
[ -n "$RUN_ROOT" ] && [ -n "$LABEL" ] && [ -n "$ONNX" ] || { echo "usage: gate2_match.sh RUN_ROOT LABEL ONNX" >&2; exit 2; }
[ -f "$ONNX" ] || { echo "gate2 $LABEL: no network at $ONNX" >&2; exit 1; }
ONNX=$(cd "$(dirname "$ONNX")" && pwd -P)/$(basename "$ONNX")
RUN_ROOT=$(cd "$RUN_ROOT" && pwd -P)
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd -P)
GAMES="${GATE2_GAMES:-400}"
PARTS="${GATE2_PARTS:-4}"
BASE_MS="${GATE2_BASE_MS:-60000}"
FREE_K="${GATE2_FREE_K:-160}"
EQUAL_K="${GATE2_EQUAL_K:-110}"
SEED_BASE="${GATE2_SEED_BASE:-7000}"
OPP_SIT="${GATE2_OPP_SIT:-observed}"
ARMS="${GATE2_ARMS:-equal free}"
GATE2_RULES="${GATE2_RULES:-v3}"
FAIRY_K="${GATE2_FAIRY_K:-110}"
FAIRY_THREADS="${GATE2_FAIRY_THREADS:-2}"
FAIRY_WORKERS="${GATE2_FAIRY_WORKERS:-1}"
FREE_SMART_PRUNING="${GATE2_FREE_SMART_PRUNING:-0}"
MAX_TRIES="${MAX_TRIES:-3}"
PY=.venv/bin/python
RUN=$(basename "$RUN_ROOT")
for v in GAMES PARTS BASE_MS FREE_K EQUAL_K SEED_BASE MAX_TRIES FAIRY_K FAIRY_THREADS FAIRY_WORKERS FREE_SMART_PRUNING; do
  case "${!v}" in ''|*[!0-9]*) echo "gate2: $v must be a whole number, not '${!v}'" >&2; exit 2 ;; esac
done
[ "$FREE_SMART_PRUNING" -le 5000 ] || { echo "gate2: GATE2_FREE_SMART_PRUNING must be <= 5000" >&2; exit 2; }
case "$OPP_SIT" in observed|own_k) ;; *) echo "gate2: GATE2_OPP_SIT is observed or own_k" >&2; exit 2 ;; esac
case "$GATE2_RULES" in v3|real) ;; *) echo "gate2: GATE2_RULES is v3 or real" >&2; exit 2 ;; esac
for a in $ARMS; do case "$a" in equal|free|fairy) ;; *) echo "gate2: unknown arm '$a' (equal, free, fairy)" >&2; exit 2 ;; esac; done
[ "$PARTS" -ge 1 ] && [ $((GAMES % (2 * PARTS))) -eq 0 ] || { echo "GATE2_GAMES must split into colour-swapped pairs over $PARTS parts" >&2; exit 2; }
# eval.sbatch takes its folder relative to the repo's runs/ (it writes runs/<NAME>)
case "$RUN_ROOT/" in "$REPO/runs/"*) ;; *) echo "$RUN_ROOT is not under $REPO/runs: eval.sbatch cannot write there" >&2; exit 1 ;; esac
[ -f "$RUN_ROOT/gate2/wave2.json" ] || { echo "gate2 $LABEL: no $RUN_ROOT/gate2/wave2.json (rl-loop --gate2 or python -m hivemind.gate2 wave2-json writes it)" >&2; exit 1; }

SHA=$( (sha256sum "$ONNX" 2>/dev/null || shasum -a 256 "$ONNX") | cut -c1-64)
OUT="$RUN_ROOT/gate2/nets/${SHA:0:16}"
# Under real rules the net dirs also record the profile's revision (arena.sim.REAL_RULES_REV): arms played under an
# older "real" are refused, never paired or resumed with newer ones. rl-loop's settings.json carries no revision.
REAL_REV=""
[ "$GATE2_RULES" = real ] && REAL_REV=$($PY -c 'from arena.sim import REAL_RULES_REV; print(REAL_RULES_REV)')
SETTINGS=$($PY -c '
import json, sys
g, p, b, f, e, s, o, arms, rules, rev, fsp = sys.argv[1:]
d = {"games": int(g), "parts": int(p), "base_ms": int(b), "free_k": int(f), "equal_k": int(e),
     "seed_base": int(s), "opp_sit": o, "arms": arms.split()}
if rules != "v3":
    d["rules"] = rules
if rev:
    d["rules_rev"] = int(rev)
if int(fsp) > 0:
    d["free_smart_pruning"] = int(fsp)
print(json.dumps(d, sort_keys=True))' \
  "$GAMES" "$PARTS" "$BASE_MS" "$FREE_K" "$EQUAL_K" "$SEED_BASE" "$OPP_SIT" "$ARMS" "$GATE2_RULES" "$REAL_REV" "$FREE_SMART_PRUNING")
# The fairy arm's own settings (spec v8): recorded in config.json "arm_settings" and compared per arm.
FAIRY_SETTINGS=$($PY -c '
import json, sys
g, p, b, s, o, k, t, w, rules, rev = sys.argv[1:]
d = {"games": int(g), "parts": int(p), "base_ms": int(b), "seed_base": int(s), "opp_sit": o, "k": int(k),
     "threads": int(t), "workers": int(w)}
if rules != "v3":
    d["rules"] = rules
if rev:
    d["rules_rev"] = int(rev)
print(json.dumps(d, sort_keys=True))' \
  "$GAMES" "$PARTS" "$BASE_MS" "$SEED_BASE" "$OPP_SIT" "$FAIRY_K" "$FAIRY_THREADS" "$FAIRY_WORKERS" "$GATE2_RULES" "$REAL_REV")
same_settings() {  # $1: a JSON file holding the settings (or a config.json with "settings"); "arms" is not compared,
  # nor "rules_rev" with $2 = run (rl-loop's settings.json, which has none)
  $PY -c '
import json, sys
d = json.load(open(sys.argv[1]))
a, b = d.get("settings", d), json.loads(sys.argv[2])
skip = ("arms", "rules_rev") if sys.argv[3] == "run" else ("arms",)
sys.exit(0 if {k: v for k, v in a.items() if k not in skip} == {k: v for k, v in b.items() if k not in skip} else 1)' \
    "$1" "$SETTINGS" "${2:-net}"
}
arm_done() {  # $1 arm: merged (<arm>/done, or a v7 net dir that is done with the arm merged)
  [ -e "$OUT/$1/done" ] || { [ -e "$OUT/done" ] && [ -f "$OUT/$1/summary.json" ]; }
}
if [ -f "$RUN_ROOT/gate2/settings.json" ] && ! same_settings "$RUN_ROOT/gate2/settings.json" run; then
  echo "gate2 $LABEL: settings $SETTINGS differ from $RUN_ROOT/gate2/settings.json; refused" >&2; exit 1
fi
if [ -f "$OUT/config.json" ] && ! same_settings "$OUT/config.json"; then
  echo "gate2 $LABEL: $OUT was played with other settings than $SETTINGS; refused (never mixed)" >&2; exit 1
fi
if [ -f "$OUT/config.json" ] && [[ " $ARMS " == *" fairy "* ]] && ! $PY -c '
import json, sys
c = json.load(open(sys.argv[1]))
have = (c.get("arm_settings") or {}).get("fairy")
sys.exit(0 if have is None or have == json.loads(sys.argv[2]) else 1)' "$OUT/config.json" "$FAIRY_SETTINGS"; then
  echo "gate2 $LABEL: $OUT played its fairy arm with other settings than $FAIRY_SETTINGS; refused (never mixed)" >&2; exit 1
fi
every_arm_done=1
for a in $ARMS; do arm_done "$a" || every_arm_done=0; done
[ "$every_arm_done" = 1 ] && exit 0

# The engine the run plays: the commit in its launch_settings.txt ("engine <sha>"), else the pin. The checkout may be
# at another commit only when the engine code is the same (eval.sbatch then gets the checkout's HEAD as ENGINE_REF).
W2_DIR=third_party/wave2-hivemind
want=$(sed -n 's/.*  engine \([0-9a-f]\{7,40\}\).*/\1/p' "$RUN_ROOT/launch_settings.txt" 2>/dev/null | head -1 || true)
want="${want:-$(cat cluster/wave2_engine.ref)}"
have=$(git -C "$W2_DIR" rev-parse HEAD 2>/dev/null || echo none)
if [ "${have#"$want"}" = "$have" ] && ! git -C "$W2_DIR" diff --quiet "$have" "$want" -- engine 2>/dev/null; then
  echo "gate2 $LABEL: $W2_DIR is at $have with other engine code than the run's $want; not submitted" >&2; exit 1
fi

# config.json is written once per network (model copy, contender options per arm, opponent), so a later change of
# wave2.json or a default does not change what a resubmitted part plays.
mkdir -p "$OUT" && touch "$OUT/jobs.tsv"
if [ ! -f "$OUT/config.json" ]; then
  $PY - "$RUN_ROOT/gate2/wave2.json" "$ONNX" "$OUT" "$LABEL" "$SHA" "$have" "$SETTINGS" "$FAIRY_SETTINGS" > "$OUT/config.json.tmp" <<'EOF'
import json, os, shutil, sys
sys.path.insert(0, os.getcwd())
from arena.players.upstream import WAVE2_FLAGS, wave2_flag_options
wave2_json, onnx, out, label, sha, ref, settings, fairy = sys.argv[1:]
settings = json.loads(settings)
gate = json.load(open(wave2_json))
# The engine flags as arena player options, only those off the arena's wave 2 values (base_mix and seat_move_times
# are self-play settings: the arena plays its own equal clocks), exactly as launch_anchor_match.sh maps them.
kw = {k: v for k, v in gate.items() if k in WAVE2_FLAGS and v != WAVE2_FLAGS[k][1]}
full = {k: v for k, v in gate.items() if k in WAVE2_FLAGS}
if wave2_flag_options(**kw) != wave2_flag_options(**full):
    sys.exit(f"the reduced options {kw} send other engine options than {full}")
model = os.path.join(out, "model.onnx")
shutil.copyfile(onnx, model + ".tmp")
os.replace(model + ".tmp", model)
base = {**kw, "model": model, "opp_sit_pace": settings["opp_sit"]}
fairy = json.loads(fairy)
free_extra = ({"smart_pruning_permille": settings["free_smart_pruning"]}
              if settings.get("free_smart_pruning", 0) > 0 else {})
arms = {"equal": {**base, "clock_k": settings["equal_k"]},
        "free": {**base, "clock_k": settings["free_k"], "think_head": True, **free_extra},
        "fairy": {**base, "clock_k": fairy["k"]}}
config = {"label": label, "sha256": sha, "source": onnx, "engine_ref": ref, "settings": settings,
          "wave2": gate, "opponent": "upstream-it13", "opponent_kw": {},
          "contender_kw": {a: arms[a] for a in settings["arms"]}}
if "fairy" in settings["arms"]:  # spec v8: only then, so v7 net dirs' config.json is what it was
    config["arm_settings"] = {"fairy": fairy}
    config["arm_opponent"] = {"fairy": {"name": "fairy-equal", "pool": "arena/pools/wave2_fairy.json",
                                        "opponent_kw": {"pace_k": fairy["k"], "threads": fairy["threads"],
                                                        "base_ms": settings["base_ms"]}}}
json.dump(config, sys.stdout, indent=1)
EOF
  mv "$OUT/config.json.tmp" "$OUT/config.json"
  echo "gate2 $LABEL: net dir $OUT"
else
  # Spec v8: a net dir may get arms later (an incumbent's fairy arm, then its equal floor as a candidate): the
  # missing arms are added from the options stored in config.json; arms already there are never changed.
  added=$($PY - "$OUT/config.json" "$ARMS" "$FAIRY_SETTINGS" <<'EOF'
import json, os, sys
path, arms, fairy = sys.argv[1], sys.argv[2].split(), json.loads(sys.argv[3])
c = json.load(open(path))
missing = [a for a in arms if a not in c["contender_kw"]]
if missing:
    base = {k: v for k, v in c["contender_kw"][next(iter(c["contender_kw"]))].items()
            if k not in ("clock_k", "think_head", "smart_pruning_permille")}
    fsp = c["settings"].get("free_smart_pruning", 0)
    free_extra = {"think_head": True, **({"smart_pruning_permille": fsp} if fsp > 0 else {})}
    for a in missing:
        c["contender_kw"][a] = {**base, "clock_k": {"equal": c["settings"]["equal_k"], "free": c["settings"]["free_k"],
                                                     "fairy": fairy["k"]}[a], **(free_extra if a == "free" else {})}
        if a == "fairy":
            c.setdefault("arm_settings", {})["fairy"] = fairy
            c.setdefault("arm_opponent", {})["fairy"] = {
                "name": "fairy-equal", "pool": "arena/pools/wave2_fairy.json",
                "opponent_kw": {"pace_k": fairy["k"], "threads": fairy["threads"], "base_ms": c["settings"]["base_ms"]}}
    c["settings"]["arms"] = c["settings"]["arms"] + missing
    with open(path + ".tmp", "w") as f:
        json.dump(c, f, indent=1)
    os.replace(path + ".tmp", path)
print(" ".join(missing))
EOF
)
  [ -n "$added" ] && echo "gate2 $LABEL: arms $added added to $OUT"
fi

# One line per arm of this call: name, contender options, engine ref (all from config.json), and for the fairy arm
# the opponent's options.
lines=$($PY -c '
import json, sys
c = json.load(open(sys.argv[1]))
for a in sys.argv[2].split():
    extra = [json.dumps(c["arm_opponent"][a]["opponent_kw"])] if a in c.get("arm_opponent", {}) else []
    print("\t".join([a, json.dumps(c["contender_kw"][a]), c["engine_ref"], *extra]))' "$OUT/config.json" "$ARMS")
# A failed squeue is not an empty queue: resubmitting then would put a second job on a part still being played.
if ! queued=$(squeue -h -u "$USER" -o "%j" 2>/dev/null); then
  [ "${NO_SUBMIT:-0}" = 1 ] || echo "gate2 $LABEL: squeue failed; merging only, nothing submitted"
  NO_SUBMIT=1
fi
STOPPED=0
[ -e "$RUN_ROOT/STOP_WORKERS" ] && STOPPED=1

merge() {  # parts -> <arm>/summary.json and pairs.tsv
  $PY - "$1" "$OUT/config.json" <<'EOF'
import glob, json, math, os, sys
adir, cfg_path = sys.argv[1:]
cfg = json.load(open(cfg_path))
arm = os.path.basename(adir)
def elo(s, n):
    s = min(max(s, 0.5 / n), 1 - 0.5 / n)  # a clean sweep reads as half a game short of it, not infinite
    return -400 * math.log10(1 / s - 1)
def points(g):
    return 1.0 if g.get("result") == g["contender_team"] else 0.5 if g.get("result") == "draw" else 0.0
def pair_index(g):  # as cluster/tune_status.py pairs games
    if g.get("pair_index") is not None:
        return int(g["pair_index"])
    digits = "".join(ch for ch in str(g.get("game_id") or g.get("file") or "") if ch.isdigit())
    return (int(digits) - 1) // 2
def counter(g, name):  # a per-team counter the controller reports (e.g. think_head_missing), for our team
    found = None
    for v in g.values():
        if isinstance(v, dict) and isinstance(v.get(g["contender_team"]), dict) and name in v[g["contender_team"]]:
            found = (found or 0) + v[g["contender_team"]][name]
    return found
games, errors, by_pair, ms, gave_up = [], 0, {}, {}, []
fairy_ms = {}
ahead = behind = 0
missing = None
parts = sorted((d for d in glob.glob(os.path.join(adir, "part*"))  # part<k> folders only, not a stray part1.log
                if os.path.isdir(d) and d.rsplit("part", 1)[1].isdigit()), key=lambda d: int(d.rsplit("part", 1)[1]))
for part in parts:
    k = int(part.rsplit("part", 1)[1])
    if os.path.exists(os.path.join(part, "GAVE_UP")) and not os.path.exists(os.path.join(part, "summary.json")):
        gave_up.append(k)
    rows = []
    if os.path.exists(os.path.join(part, "results.jsonl")):
        for line in open(os.path.join(part, "results.jsonl")):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass  # a line still being written
    elif os.path.exists(os.path.join(part, "summary.json")):
        rows = list(json.load(open(os.path.join(part, "summary.json"))).get("games") or [])
    try:
        recs = (json.load(open(os.path.join(part, "summary.json"))).get("ms_per_node") or {}).items()
        ms[k] = {key: v.get("ms_per_node") for key, v in recs}
        fm = {key: v["fairy_measure"] for key, v in recs if isinstance(v, dict) and v.get("fairy_measure")}
        if fm:  # the fairy arm: both measurements beside the Fairy team, and which one was charged
            fairy_ms[f"part{k}"] = fm
    except (OSError, ValueError):
        pass
    for g in rows:
        if "error" in g:
            errors += 1
            continue
        games.append(g)
        by_pair.setdefault((k, pair_index(g)), []).append(g)
        ct = (g.get("clock_teams") or {}).get(g["contender_team"]) or {}
        ahead += ct.get("turns_ahead", 0)
        behind += ct.get("turns_behind", 0)
        m = counter(g, "think_head_missing")
        if m is not None:
            missing = (missing or 0) + m
pairs = sorted((key, gs) for key, gs in by_pair.items() if len(gs) == 2)
scores = [sum(points(g) for g in gs) / 2 for _, gs in pairs]
n = len(scores)
# Every part is done or given up here, so no pairs (all games errors, or every part GAVE_UP) is final: the arm is
# still merged (pairs 0, a header-only pairs.tsv) so the net dir reaches done and hivemind.gate2 decides "incomplete"
# at once, instead of rl-loop polling until --gate2-timeout-h.
score = sum(points(g) for g in games) / len(games) if games else None
pm = sum(scores) / n if n else None
half = 1.959963984540054 * math.sqrt(sum((s - pm) ** 2 for s in scores) / (n - 1) / n) if n > 1 else float("nan")
summary = {"arm": arm, "label": cfg["label"], "sha16": cfg["sha256"][:16], "games": len(games), "pairs": n,
           "score": score, "score_ci": [max(0.0, pm - half), min(1.0, pm + half)] if n > 1 else None,
           "elo": round(elo(score, len(games)), 1) if games else None, "wins": sum(points(g) == 1 for g in games),
           "losses": sum(points(g) == 0 for g in games), "draws": sum(points(g) == 0.5 for g in games),
           "errors": errors, "turns_ahead": ahead / (ahead + behind) if ahead + behind else None,
           "ms_per_node": {f"part{k}": v for k, v in sorted(ms.items())}, "parts": len(parts), "gave_up": gave_up,
           "contender_kw": cfg["contender_kw"][arm], "opponent": cfg["opponent"],
           "base_ms": cfg["settings"]["base_ms"], "engine_ref": cfg["engine_ref"]}
if missing is not None:
    summary["think_head_missing"] = missing
if arm in cfg.get("arm_opponent", {}):  # spec v8: the fairy arm's opponent, pace and hardware evidence
    opp = cfg["arm_opponent"][arm]
    summary["opponent"] = opp["name"]
    tel = {"learner": [0, 0], "fairy": [0, 0]}
    fairy_nodes = fairy_wall = 0
    for part in parts:
        try:
            lines = open(os.path.join(part, "pace_telemetry.jsonl")).read().splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                t = json.loads(line)
            except ValueError:
                continue
            side = "fairy" if t.get("kind") == "fairy" else "learner"
            tel[side][0] += t.get("wall_ms_total", 0)
            tel[side][1] += t.get("charged_ms_total", 0)
            if side == "fairy":
                fairy_nodes += t.get("nodes_total", 0)
                fairy_wall += t.get("wall_ms_total", 0)
    summary["wall_over_charged"] = {k: round(w / c, 4) if c else None for k, (w, c) in tel.items()}
    ratio = summary["wall_over_charged"]["learner"]
    summary["pace_unfair"] = ratio is not None and not 0.9 <= ratio <= 1.1
    summary["fairy_nps_mean"] = round(fairy_nodes * 1000 / fairy_wall) if fairy_wall else None
    threads = cfg["arm_settings"][arm]["threads"]
    summary["fairy_cpu_s"] = round(sum(float(g.get("wall_s") or 0) for g in games) * threads * 2, 1)
    summary["opponent_kw"] = opp["opponent_kw"]
    if fairy_ms:
        summary["fairy_measure"] = fairy_ms
with open(os.path.join(adir, "pairs.tsv.tmp"), "w") as f:
    f.write("part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids\n")
    for ((k, i), gs), s in zip(pairs, scores):
        f.write("\t".join(map(str, [k, i, gs[0].get("opening_id"), ",".join(str(g["contender_team"]) for g in gs), s,
                                    ",".join(str(g.get("game_id")) for g in gs)])) + "\n")
os.replace(os.path.join(adir, "pairs.tsv.tmp"), os.path.join(adir, "pairs.tsv"))
json.dump(summary, open(os.path.join(adir, "summary.json.tmp"), "w"), indent=1)
os.replace(os.path.join(adir, "summary.json.tmp"), os.path.join(adir, "summary.json"))
with open(os.path.join(adir, "done"), "w") as f:  # spec v8: per-arm done
    f.write(__import__("time").strftime("%Y-%m-%dT%H:%M:%S") + "\n")
if not n:
    print(f"gate2 {cfg['label']} {arm}: no finished pairs ({len(games)} games, {errors} errors, gave up {gave_up}); "
          "merged as 0 pairs, the gate cannot promote", file=sys.stderr)
    print(f"gate2 {cfg['label']} {arm}: 0 pairs ({len(games)} games, {errors} errors)")
else:
    print(f"gate2 {cfg['label']} {arm}: {summary['games']} games, {n} pairs, score {score:.3f}, Elo {summary['elo']:+.0f}")
EOF
}

# Warm measurement: a cold first-measured arm reads ~20% slow and gets ~20% fewer nodes per clock second
# (docs/speed_gap.md, 4ffe3f6, audit #4).
W2=(POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES="$GATE2_RULES" MEASURE=1 MEASURE_NODES=800
    "WARM_KINDS=upstream wave2" "MEASURE_WARM_MS=${MEASURE_WARM_MS:-3000}" "MEASURE_REPEATS=${MEASURE_REPEATS:-10}")
# Spec v8: the fairy arm's extra job settings (Fairy pool and opponent, its workers, load-true measurement, our engine
# off the Fairy cores, pace telemetry per part).
FAIRY_W2=(POOL=arena/pools/wave2_fairy.json SETUP=pool OPENINGS=bughouse RULES="$GATE2_RULES" MEASURE=1 MEASURE_NODES=800
          "WARM_KINDS=wave2" "MEASURE_WARM_MS=${MEASURE_WARM_MS:-3000}" "MEASURE_REPEATS=${MEASURE_REPEATS:-10}"
          "WORKERS=$FAIRY_WORKERS" "MEASURE_UNDER_FAIRY=$FAIRY_THREADS" "FAIRY_RESERVED_THREADS=$FAIRY_THREADS")
reuse_arm() {  # $1 arm: copy it from a GATE2_REUSE_ROOT run with the same settings, options and engine code
  # (0 copied, 1 nothing to reuse, 2 the other run is still playing it: wait, submit nothing)
  local root other
  [ -n "${GATE2_REUSE_ROOT:-}" ] || return 1
  for root in ${GATE2_REUSE_ROOT//,/ }; do
    case "$root" in /*) ;; *) root="$REPO/$root" ;; esac
    other="$root/gate2/nets/${SHA:0:16}"
    [ -f "$other/config.json" ] || continue
    [ "$(cd "$other" && pwd -P)" = "$(cd "$OUT" && pwd -P)" ] && continue
    local finished=1 k
    [ -e "$other/$1/done" ] && [ -f "$other/$1/summary.json" ] && [ -f "$other/$1/pairs.tsv" ] || finished=0
    # Not merged there yet (that run's gate merges when it gets there): every part played -> copy the parts and merge
    # them here; parts still queued or running there -> wait; neither -> this run plays the arm itself.
    if [ "$finished" = 0 ]; then
      finished=parts
      for k in $(seq "$PARTS"); do [ -f "$other/$1/part$k/summary.json" ] || finished=0; done
    fi
    if [ "$finished" = 0 ] && ! grep -q "^g2_$(basename "$root")_${SHA:0:8}_$1_p[0-9]*\$" <<<"$queued"; then continue; fi
    oref=$($PY -c 'import json, sys; print(json.load(open(sys.argv[1]))["engine_ref"])' "$other/config.json" 2>/dev/null) || continue
    if [ "$oref" != "$have" ] && ! git -C "$W2_DIR" diff --quiet "$oref" "$have" -- engine 2>/dev/null; then
      echo "gate2 $LABEL $1: not reused from $other (engine $oref differs)"; continue
    fi
    if ! $PY - "$other/config.json" "$OUT/config.json" "$1" <<'EOF'
import json, sys
o, m, arm = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), sys.argv[3]
keys = (("games", "parts", "base_ms", "seed_base", "opp_sit", "rules", "rules_rev")
        + {"equal": ("equal_k",), "free": ("free_k", "free_smart_pruning")}.get(arm, ()))
same = (o["sha256"] == m["sha256"] and all(o["settings"].get(k) == m["settings"].get(k) for k in keys)
        and (o.get("arm_settings") or {}).get(arm) == (m.get("arm_settings") or {}).get(arm)
        and {k: v for k, v in o["contender_kw"].get(arm, {}).items() if k != "model"}
        == {k: v for k, v in m["contender_kw"][arm].items() if k != "model"})
sys.exit(0 if same else 1)
EOF
    then
      echo "gate2 $LABEL $1: not reused from $other (other settings or options)"; continue
    fi
    if [ "$finished" = 0 ]; then
      echo "gate2 $LABEL $1: waiting for $other (its parts are queued; reused once they are played)"
      return 2
    fi
    if [ "$finished" = parts ]; then
      mkdir -p "$OUT/$1"
      for k in $(seq "$PARTS"); do
        rm -rf "$OUT/$1/part$k.tmp"; cp -R "$other/$1/part$k" "$OUT/$1/part$k.tmp"
        rm -rf "$OUT/$1/part$k"; mv "$OUT/$1/part$k.tmp" "$OUT/$1/part$k"
      done
      merge "$OUT/$1" || return 1
      $PY - "$OUT/$1/summary.json" "$other" <<'EOF'
import json, os, sys
s = json.load(open(sys.argv[1]))
s["reused_from"] = sys.argv[2]
json.dump(s, open(sys.argv[1] + ".tmp", "w"), indent=1)
os.replace(sys.argv[1] + ".tmp", sys.argv[1])
EOF
      echo "gate2 $LABEL $1: reused from $other (its $PARTS played parts copied and merged here)"
      return 0
    fi
    mkdir -p "$OUT/$1"
    $PY - "$other/$1/summary.json" "$OUT/$1/summary.json" "$other" <<'EOF'
import json, os, sys
s = json.load(open(sys.argv[1]))
s["reused_from"] = sys.argv[3]
json.dump(s, open(sys.argv[2] + ".tmp", "w"), indent=1)
os.replace(sys.argv[2] + ".tmp", sys.argv[2])
EOF
    cp "$other/$1/pairs.tsv" "$OUT/$1/pairs.tsv.tmp" && mv "$OUT/$1/pairs.tsv.tmp" "$OUT/$1/pairs.tsv"
    cp "$other/$1/done" "$OUT/$1/done"
    echo "gate2 $LABEL $1: reused from $other"
    return 0
  done
  return 1
}
all_done=1
while IFS=$'\t' read -r arm ckw ref okw; do
  adir="$OUT/$arm"
  # eval.sbatch plays only ENGINE_REF exactly, so a part gets the checkout's HEAD, not the commit frozen in
  # config.json: after the fork moves on (engine/ unchanged), a resubmitted part would be refused.
  if [ "$have" != "$ref" ] && ! git -C "$W2_DIR" diff --quiet "$ref" "$have" -- engine 2>/dev/null; then
    [ -f "$adir/summary.json" ] || echo "gate2 $LABEL $arm: $W2_DIR is at $have with other engine code than this network's first parts ($ref); not submitted" >&2
    NO_SUBMIT_ARM=1
  else
    NO_SUBMIT_ARM=0
  fi
  if [ -f "$adir/summary.json" ]; then
    [ -e "$adir/done" ] || date +%FT%T > "$adir/done"  # merged by a v7 call: mark the arm done too
    continue
  fi
  reused=0; reuse_arm "$arm" || reused=$?
  [ "$reused" = 0 ] && continue
  [ "$reused" = 2 ] && { all_done=0; continue; }
  parts_done=1
  for k in $(seq "$PARTS"); do
    dir="$adir/part$k"
    [ -f "$dir/summary.json" ] && continue
    [ -e "$dir/GAVE_UP" ] && continue
    parts_done=0
    name="g2_${RUN}_${SHA:0:8}_${arm}_p$k"
    grep -qxF "$name" <<<"$queued" && continue
    tries=$(awk -F'\t' -v a="$arm" -v p="part$k" '$1 == a && $2 == p' "$OUT/jobs.tsv" | wc -l | tr -d ' ')
    if [ "$tries" -ge "$MAX_TRIES" ]; then
      mkdir -p "$dir"; echo "gate2 $LABEL $arm part$k: $tries jobs and no result; not resubmitted (see $dir)"; touch "$dir/GAVE_UP"
      continue
    fi
    [ "${NO_SUBMIT:-0}" = 1 ] || [ "$NO_SUBMIT_ARM" = 1 ] && continue
    if [ "$STOPPED" = 1 ]; then
      echo "gate2 $LABEL $arm part$k: not submitted ($RUN_ROOT/STOP_WORKERS)"; continue
    fi
    mkdir -p "$dir"
    if [ "$arm" = fairy ]; then
      vars=(NAME="${dir#"$REPO"/runs/}" ENGINE_REF="$have" OPPONENT=fairy-equal CONTENDER_KW="$ckw" OPPONENT_KW="$okw"
            BASE_MS="$BASE_MS" PAIRS=$((GAMES / 2 / PARTS)) SEED=$((SEED_BASE + k)) "${FAIRY_W2[@]}"
            "ARENA_PACE_TELEMETRY=$dir/pace_telemetry.jsonl")
    else
      vars=(NAME="${dir#"$REPO"/runs/}" ENGINE_REF="$have" OPPONENT=upstream-it13 CONTENDER_KW="$ckw" BASE_MS="$BASE_MS"
            PAIRS=$((GAMES / 2 / PARTS)) SEED=$((SEED_BASE + k)) "${W2[@]}")
    fi
    if [ "${GATE2_WARM_MODEL:-0}" = 1 ] || [ "$FREE_SMART_PRUNING" -gt 0 ]; then
      vars+=("WARM_MODELS=$OUT/model.onnx")
    fi
    if [ "${DRY_RUN:-0}" = 1 ]; then
      printf 'DRY_RUN'; printf ' %q' "${vars[@]}" sbatch --parsable ${SBATCH_DEPENDENCY:+--dependency=$SBATCH_DEPENDENCY} -J "$name" -t "${GATE2_TIME:-05:00:00}" -o "$dir/eval_%j.log" cluster/eval.sbatch; echo
      id="dry$k"
    else
      id=$(env "${vars[@]}" sbatch --parsable ${SBATCH_DEPENDENCY:+--dependency=$SBATCH_DEPENDENCY} -J "$name" -t "${GATE2_TIME:-05:00:00}" -o "$dir/eval_%j.log" cluster/eval.sbatch)
    fi
    [ "${DRY_RUN:-0}" = 1 ] || printf '%s\tpart%s\t%s\t%s\t%s\n' "$arm" "$k" "$id" "$(date +%FT%T)" "$have" >> "$OUT/jobs.tsv"
    echo "gate2 $LABEL $arm part$k: submitted $id ($((GAMES / PARTS)) games at $BASE_MS ms, try $((tries + 1)))"
  done
  if [ "$parts_done" = 1 ]; then merge "$adir" || all_done=0; else all_done=0; fi
done <<<"$lines"
[ "$all_done" = 1 ] && date +%FT%T > "$OUT/done"
exit 0
