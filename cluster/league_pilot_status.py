#!/usr/bin/env python3
"""Status of a league pilot run (cluster/launch_league_pilot.sh, docs/custom_engine_spec_v7_league.md 7.2). Standard
library only; every file it reads may be missing (a run that has not got there yet), and then says so.

    python3 cluster/league_pilot_status.py runs/full/league1
    python3 cluster/league_pilot_status.py runs/full/league1 --json
    python3 cluster/league_pilot_status.py runs/full/time1 --trend      # the trend table (shown anyway off sum)

Per iteration (RUN_ROOT/runs/rl-itN/stages):
  stages     the stage markers present (generator, league_plan, seg*, val, think_labels, train, match_*, gate2, promote)
  league     stages/league_plan.done: segments by opponent kind (self, past:itM, fixed:kK), PFSP weights when recorded
  self-play  finished segments per kind: games, learner W-D-L, the learner's mean pace k and think scale (each segment marker's
             "league" summary, spec v7 5.3)
  labels     stages/think_labels.done: records, labelled, label rates per board, noise rate (or the failure)
  train      steps; the 100 ms gate (match_generator, the old curve) and the 100 ms score vs it13
  gate2      per network (candidate rl-itN/models/C.onnx, incumbent = the iteration's generator) and arm:
             RUN_ROOT/gate2/nets/<sha16>/<arm>/summary.json (score with its range, pairs, turns ahead); the decision
             from stages/gate2.done, else a provisional one from `python -m hivemind.gate2 decide` (the wave2-hivemind
             env) once both networks have pairs
  gate rule  rl-loop --gate2-rule (sum, the default; equal_first; sprt; time_first) and its numbers: sum's d_equal +
             d_free, equal_first's d - z SE vs the least gain, sprt's LLR vs its bounds and decision, and how the free
             arm counted, time_first's free d - z SE vs the least gain and the equal arm's d, SE and drop
             (gate2.done's "rule", else the provisional decision's, which gets the run's rule flags)
Trend (shown for a rule other than sum, or with --trend; docs/time_strength_runs.md): one row per iteration for the
  judged arm (time_first: free; any other rule: equal; an exploit run: its target arm), starting from it1's incumbent:
  the candidate's score vs upstream-it13 with its 95% range and pairs, the step from its iteration's generator (the
  start or the last promoted candidate, never a rejected one; paired over the pairs both networks played: d, SE;
  "rose" d > 0; DROP by the gate's own test, d < -0.02 and d + 1.645 SE < 0), the gate's d vs its incumbent and
  whether it promoted; then the promoted lineage start -> last generator (paired), the promotions that rose and the
  drops. "steady" = the last generator above the start, no significant drop along the lineage and, under time_first,
  no significant equal-arm drop from the start to the last generator; no promotion at all is "not steady". Rejected
  candidates that dropped are listed apart.
Exploit runs (docs/custom_engine_spec_v8_exploiters.md 7.2; rl-loop --exploit it13|fairy in launch_settings.txt):
  self-play  segments of kind "exploit": the learner's W-D-L vs the target, k, and for external (Fairy) segments the
             telemetry (wall_s, Fairy nps, wall over charged per side; the learner's outside [0.9, 1.1] is pace_unfair)
  floor      stages/match_floor.done (it13 arm: 100 ms match vs the fixed baseline it13; "same_as" at it1)
  gate2      the arms the net dirs have (it13 arm: equal; Fairy arm: fairy, and equal for the candidate's floor), the
             decision from stages/gate2.done's "exploit" block (target per network with range, d, SE, floor,
             beats_target), else a provisional one from `python -m hivemind.exploit decide` when it exists
Streaks (tools/move_streaks.py, on each net's gate2 games vs upstream-it13; --no-streaks skips): per row (start = it1's
  incumbent, then each candidate) and arm, the score, our engine's P(streak >= 2) and P(>= 3) (one teammate moving
  that many times before the partner), ownWait (the share of our 2+ streaks where our own partner was on turn on the
  other board, i.e. we chose to wait), the same two for the original engine in the same games (the baseline), and the
  mean of each game's largest board ply gap. Cached as <arm>/streaks.json once the arm is merged.
GPU-hours: sacct over full_<RUN>, sp_<RUN>, g2_<RUN>_*, tg_<RUN>, lb_<RUN>, mon_<RUN>_*, am_<RUN>_* since the run's
first watchdog line (the watchdog's cap, cluster/full_run_watchdog.sh), against launch_settings.txt's gpu_hours; "n/a
off-cluster" without sacct.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
W2 = os.path.join(REPO, "third_party", "wave2-hivemind")
ARMS = ("equal", "free")
EXPLOIT_ARMS = ("equal", "fairy", "free")
EXPLOIT_TARGET_ARM = {"it13": "equal", "fairy": "fairy"}
PACE_BAND = (0.9, 1.1)
# rl-loop's --gate2-rule flags and the decide flags they become (fork hivemind.gate2 / hivemind.exploit decide).
RULE_FLAGS = (("--gate2-rule", "--rule"), ("--gate2-min-gain", "--min-gain"), ("--gate2-promote-z", "--promote-z"),
              ("--gate2-sprt-elo0", "--elo0"), ("--gate2-sprt-elo1", "--elo1"), ("--gate2-sprt-alpha", "--alpha"),
              ("--gate2-sprt-beta", "--beta"))


def read_json(path: str):
    """The JSON in `path`, or None (missing or not JSON, e.g. a marker being written)."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def sha256(path: str) -> str | None:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def settings(root: str) -> dict:
    """launch_settings.txt as {key: value} (fields separated by two spaces, "key value")."""
    try:
        line = open(os.path.join(root, "launch_settings.txt")).read().strip()
    except OSError:
        return {}
    out = {}
    for field in line.split("  "):
        key, _, value = field.partition(" ")
        if key:
            out[key] = value
    return out


def exploit_target(st: dict, root: str | None = None) -> str | None:
    """it13 or fairy when launch_settings.txt's wave2_extra has rl-loop --exploit <target>; else (a run without
    launch_settings.txt, e.g. a hand-made local run) the "exploit" entry rl-loop froze into an iteration's
    stages/league_plan.done; else None."""
    m = re.search(r"(?:^|\s)--exploit[ =](\S+)", st.get("wave2_extra") or "")
    if m:
        return m.group(1)
    if root and not st.get("wave2_extra"):
        for plan in sorted(glob.glob(os.path.join(root, "runs", "rl-it*", "stages", "league_plan.done"))):
            target = ((read_json(plan) or {}).get("exploit") or {}).get("target")
            if target in ("it13", "fairy"):
                return target
    return None


def ours_ratio(woc):
    """Our side's wall over charged from a wall_over_charged value (a number, or a dict per side)."""
    if isinstance(woc, (int, float)):
        return float(woc)
    if isinstance(woc, dict):
        for k in ("learner", "contender", "ours", "wave2"):
            if isinstance(woc.get(k), (int, float)):
                return float(woc[k])
    return None


def pace_unfair(woc) -> bool:
    r = ours_ratio(woc)
    return r is not None and not (PACE_BAND[0] <= r <= PACE_BAND[1])


def kind(theta: str) -> str:
    """self, past or fixed from a league theta ("self", "past:it2", "fixed:k110"); other thetas as they are."""
    return str(theta).split(":", 1)[0] if theta else "plain"


def first(d: dict, *keys):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return None


# ----------------------------------------------------------------------------------------------- one iteration
def league_plan(stages: str) -> dict | None:
    plan = read_json(os.path.join(stages, "league_plan.done"))
    if plan is None:
        return None
    segs = plan.get("segments") or {}
    by = {}
    pfsp = {}
    for name, spec in sorted(segs.items()):
        theta = spec.get("theta", "self")
        by.setdefault(theta, []).append(name)
        weight = first(spec.get("league") or {}, "pfsp_weight", "pfsp", "weight")
        if weight is not None:
            pfsp[theta] = weight
    out = {"segments": len(segs), "by_theta": {t: len(v) for t, v in by.items()},
           "by_kind": {}, "pfsp": pfsp or plan.get("pfsp"), "summary": plan.get("summary")}
    for t, v in by.items():
        out["by_kind"][kind(t)] = out["by_kind"].get(kind(t), 0) + len(v)
    if plan.get("failsafe") or plan.get("failed"):
        out["failsafe"] = plan.get("failsafe") or plan.get("failed")
    return out


def selfplay(stages: str, plan_segments: dict) -> dict:
    """Finished segments per kind: games, learner W-D-L, mean k and think scale (game-weighted means)."""
    kinds: dict = {}
    for path in sorted(glob.glob(os.path.join(stages, "seg*.done"))):
        m = read_json(path)
        if not isinstance(m, dict):
            continue
        name = os.path.basename(path)[:-5]
        lg = m.get("league") or {}
        theta = first(lg, "theta") or (plan_segments.get(name) or {}).get("theta") or m.get("theta") or "plain"
        k = kinds.setdefault(kind(theta), {"segments": 0, "games": 0, "wins": 0, "draws": 0, "losses": 0,
                                           "_k": [0.0, 0], "_s": [0.0, 0]})
        games = int(m.get("games") or 0)
        if kind(theta) == "exploit":
            target = first(lg, "target") or (str(theta).split(":") + ["", ""])[1]
            if target:
                k["target"] = target
        ext = lg.get("external") or m.get("external")
        if isinstance(ext, dict):
            e = k.setdefault("external", {"segments": 0, "wall_s": 0.0, "_nps": [0.0, 0], "_woc": {},
                                          "pace_unfair_segments": 0})
            e["segments"] += 1
            e["wall_s"] += float(ext.get("wall_s") or 0)
            nps = first(ext, "fairy_nps", "fairy_nps_mean")
            if nps is not None:
                e["_nps"][0] += float(nps)
                e["_nps"][1] += 1
            woc = ext.get("wall_over_charged")
            if isinstance(woc, dict):
                for side, v in woc.items():
                    if isinstance(v, (int, float)):
                        acc = e["_woc"].setdefault(side, [0.0, 0])
                        acc[0] += float(v) * max(games, 1)
                        acc[1] += max(games, 1)
            if pace_unfair(woc):
                e["pace_unfair_segments"] += 1
        k["segments"] += 1
        k["games"] += games
        for key, alt in (("wins", "w"), ("draws", "d"), ("losses", "l")):
            k[key] += int(first(lg, key, alt, "learner_" + key) or 0)
        mean_k = first(lg, "mean_k_learner", "mean_k", "k_mean", "k")
        if mean_k is not None:
            k["_k"][0] += float(mean_k) * max(games, 1)
            k["_k"][1] += max(games, 1)
        scale = first(lg, "mean_s", "think_scale", "mean_think_scale", "scale")
        if scale is not None:
            k["_s"][0] += float(scale) * max(games, 1)
            k["_s"][1] += max(games, 1)
    for k in kinds.values():
        sk, ss = k.pop("_k"), k.pop("_s")
        k["mean_k"] = sk[0] / sk[1] if sk[1] else None
        k["think_scale"] = ss[0] / ss[1] if ss[1] else None
        n = k["wins"] + k["draws"] + k["losses"]
        k["learner_score"] = (k["wins"] + 0.5 * k["draws"]) / n if n else None
        e = k.get("external")
        if e:
            nps, woc = e.pop("_nps"), e.pop("_woc")
            e["fairy_nps"] = nps[0] / nps[1] if nps[1] else None
            e["wall_over_charged"] = {side: v[0] / v[1] for side, v in sorted(woc.items()) if v[1]} or None
            e["pace_unfair"] = bool(e["pace_unfair_segments"]) or pace_unfair(e["wall_over_charged"])
    return kinds


def net_status(root: str, sha16: str | None, exploit: bool = False) -> dict | None:
    if not sha16:
        return None
    d = os.path.join(root, "gate2", "nets", sha16)
    if not os.path.isdir(d):
        return {"sha16": sha16, "dir": None}
    cfg = read_json(os.path.join(d, "config.json")) or {}
    out = {"sha16": sha16, "dir": d, "label": cfg.get("label"), "done": os.path.exists(os.path.join(d, "done")),
           "arms": {}}
    # a league net dir lists both of its arms (as before); an exploit run's only the arms it has
    arms = [a for a in EXPLOIT_ARMS if os.path.isdir(os.path.join(d, a))] if exploit else ARMS
    for arm in arms:
        s = read_json(os.path.join(d, arm, "summary.json"))
        parts = sorted(glob.glob(os.path.join(d, arm, "part*")))
        if s is None:
            out["arms"][arm] = {"parts": len(parts), "merged": False}
        else:
            out["arms"][arm] = {"merged": True, **{k: s.get(k) for k in (
                "games", "pairs", "score", "score_ci", "elo", "turns_ahead", "think_head_missing", "gave_up")}}
            if exploit:
                out["arms"][arm].update({k: s.get(k) for k in ("wall_over_charged", "reused_from", "fairy_cpu_s")})
                out["arms"][arm]["fairy_nps"] = first(s, "fairy_nps_mean", "fairy_nps")
                out["arms"][arm]["done"] = os.path.exists(os.path.join(d, arm, "done"))
                # gate2_match.sh's own flag (spec v8 6.4), else from our side's wall over charged
                out["arms"][arm]["pace_unfair"] = bool(s.get("pace_unfair")) or pace_unfair(s.get("wall_over_charged"))
    return out


def rule_flags(st: dict, exploit: bool = False) -> list[str]:
    """The decide flags of the run's --gate2-rule (launch_settings.txt's wave2_extra); [] for the default sum, so a
    sum run's provisional decision is called as before. The exploiter gate takes only the sprt flags (its own
    --min-gain / --promote-z are the --exploit-* ones, gate_flags)."""
    value = rule_values(st)
    if value.get("--gate2-rule", "sum") == "sum":
        return []
    out = []
    for flag, opt in RULE_FLAGS:
        if flag in value and not (exploit and flag in ("--gate2-min-gain", "--gate2-promote-z")):
            out += [opt, value[flag]]
    return out


def rule_values(st: dict) -> dict:
    """{flag: value} of the RULE_FLAGS in wave2_extra, as rl-loop's argparse reads them: "--flag value" or
    "--flag=value", the last one counting."""
    extra = (st.get("wave2_extra") or "").split()
    names = {flag for flag, _ in RULE_FLAGS}
    out = {}
    for i, word in enumerate(extra):
        flag, eq, val = word.partition("=")
        if flag in names:
            if eq:
                out[flag] = val
            elif i + 1 < len(extra):
                out[flag] = extra[i + 1]
    return out


def rule_name(st: dict) -> str:
    return rule_values(st).get("--gate2-rule", "sum")


def gate_rule(decision: dict | None, name: str, exploit: dict | None = None) -> dict:
    """The rule a gate used and its numbers: gate2.done's (or a provisional decision's) "rule" for equal_first and
    sprt; for sum (no "rule" key), the d sum of the arms; for the exploiter gate, its sprt or its d - z SE."""
    if isinstance(exploit, dict) and exploit:
        t = exploit.get("target") or {}
        if exploit.get("rule") == "sprt" and isinstance(t.get("sprt"), dict):
            return {"name": "sprt", **t["sprt"], "missing": t.get("missing")}
        return {"name": "sum", "exploit": True, "d_low": t.get("d_low"), "promote_z": t.get("promote_z"),
                "min_gain": exploit.get("min_gain"), "significant": t.get("significant")}
    if isinstance(decision, dict) and isinstance(decision.get("rule"), dict):
        return decision["rule"]
    out = {"name": name}
    arms = (decision or {}).get("arms") or {}
    if name == "sum" and arms and all(isinstance(a, dict) and a.get("d") is not None for a in arms.values()):
        out["d_sum"] = round(sum(a["d"] for a in arms.values()), 6)
    return out


def fmt_rule(r: dict | None) -> str:
    """One line of a gate rule and its numbers."""
    if not r:
        return "rule -"
    name = r.get("name")
    if name == "time_first":
        return (f"rule time_first: free d - {r.get('promote_z', 0):g} SE {f3(r.get('free_d_low'))} vs least gain "
                f"{f3(r.get('min_gain'))} -> {'gain' if r.get('free_gain') else 'no gain'}; equal d "
                f"{f3(r.get('equal_d'))} SE {f3(r.get('equal_se'))} -> {r.get('equal', '-')}")
    if name == "equal_first":
        return (f"rule equal_first: equal d - {r.get('promote_z', 0):g} SE {f3(r.get('equal_d_low'))} vs least gain "
                f"{f3(r.get('min_gain'))} -> {'gain' if r.get('equal_gain') else 'no gain'}; free {r.get('free', '-')}")
    if name == "dual":
        return (f"rule dual: mean d - {r.get('promote_z', 0):g} SE {f3(r.get('joint_d_low'))} vs least gain "
                f"{f3(r.get('min_gain'))} -> {'gain' if r.get('joint_gain') else 'no gain'}; "
                f"equal {f3(r.get('equal_d'))} (floor {f3(r.get('arm_floor'))}), free {f3(r.get('free_d'))}")
    if name == "sprt":
        return (f"rule sprt [{f3(r.get('elo0'))}, {f3(r.get('elo1'))}] alpha {f3(r.get('alpha'))} beta "
                f"{f3(r.get('beta'))}: LLR {f3(r.get('llr'))} in ({f3(r.get('lower'))}, {f3(r.get('upper'))}) over "
                f"{r.get('pairs', '-')} pairs -> {r.get('decision', '-')}"
                + (f"; free {r['free']}" if r.get("free") else "")
                + (f"; no pairs: {', '.join(r['missing'])}" if r.get("missing") else ""))
    if r.get("exploit"):
        return (f"rule sum (exploiter gate): d - {f3(r.get('promote_z'))} SE {f3(r.get('d_low'))} vs least gain "
                f"{f3(r.get('min_gain'))} -> {'significant' if r.get('significant') else 'not significant'}")
    return f"rule {name}: d_equal + d_free {f3(r.get('d_sum'))} >= 0" if "d_sum" in r else f"rule {name}"


def provisional_decision(cand: str, inc: str, flags: list | None = None) -> dict | None:
    """hivemind.gate2 decide on the two net dirs (the wave2-hivemind env), or None when it cannot run; `flags` are
    the run's rule flags (rule_flags)."""
    py = os.path.join(W2, ".venv", "bin", "python")
    if not os.path.exists(py):
        return None
    try:
        extra_arms = ["--arms", "equal"] if not os.path.exists(os.path.join(cand, "free")) and os.path.exists(os.path.join(os.path.dirname(os.path.dirname(cand)), "arms.txt")) else []
        r = subprocess.run([py, "-m", "hivemind.gate2", "decide", cand, inc, *extra_arms, *(flags or [])], cwd=W2,
                           capture_output=True, text=True, timeout=60)
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def gate_flags(st: dict) -> list[str]:
    """--min-pairs / --floor / --min-gain / --promote-z for hivemind.exploit decide from the run's rl-loop flags
    (--gate2-min-pairs, --exploit-floor, --exploit-min-gain, --exploit-promote-z), so a provisional decision uses the run's own settings (Fairy arm: 75 pairs)."""
    extra = (st.get("wave2_extra") or "").split()
    out = []
    for flag, opt in (("--gate2-min-pairs", "--min-pairs"), ("--exploit-floor", "--floor"),
                      ("--exploit-min-gain", "--min-gain"), ("--exploit-promote-z", "--promote-z")):
        if flag in extra and extra.index(flag) + 1 < len(extra):
            out += [opt, extra[extra.index(flag) + 1]]
    return out


def provisional_exploit(cand: str, inc: str, target: str, floor_match: str | None,
                        flags: list | None = None) -> dict | None:
    """hivemind.exploit decide (spec v8 5.4) on the two net dirs, or None when it cannot run (not landed yet)."""
    py = os.path.join(W2, ".venv", "bin", "python")
    if not os.path.exists(py):
        return None
    cmd = [py, "-m", "hivemind.exploit", "decide", cand, inc, "--target-arm", EXPLOIT_TARGET_ARM[target]]
    if target == "it13":
        if not floor_match:
            return None
        cmd += ["--floor-match", floor_match]
    else:
        cmd += ["--floor-arm", "equal"]
    cmd += flags or []
    try:
        r = subprocess.run(cmd, cwd=W2, capture_output=True, text=True, timeout=60)
        return json.loads(r.stdout) if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def iteration(root: str, it_dir: str, decide: bool = True, exploit: str | None = None,
              flags: list | None = None, rules: tuple = ("sum", [])) -> dict:
    stages = os.path.join(it_dir, "stages")
    n = int(re.sub(r"\D", "", os.path.basename(it_dir)) or 0)
    present = sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(stages, "*.done")))
    plain = [s for s in present if not re.fullmatch(r"seg\d+", s)]
    out: dict = {"iteration": n, "stages": plain, "segments_done": len(present) - len(plain)}
    plan = league_plan(stages)
    out["league_plan"] = plan
    segs = (read_json(os.path.join(stages, "league_plan.done")) or {}).get("segments") or {}
    out["selfplay"] = selfplay(stages, segs)
    labels = read_json(os.path.join(stages, "think_labels.done"))
    out["think_labels"] = labels
    train = read_json(os.path.join(stages, "train.done")) or {}
    out["train_steps"] = train.get("steps")
    out["gate_100ms"] = (read_json(os.path.join(stages, "match_generator.done")) or {}).get("score")
    fixed = [p for p in glob.glob(os.path.join(stages, "match_*.done"))
             if not p.endswith(("match_generator.done", "match_floor.done"))]
    out["vs_it13_100ms"] = (read_json(fixed[0]) or {}).get("score") if fixed else None
    promote = read_json(os.path.join(stages, "promote.done"))
    out["promoted"] = promote.get("promoted") if isinstance(promote, dict) else None
    # gate2: candidate and incumbent nets, the decision
    try:
        gen = open(os.path.join(stages, "generator")).read().strip()
    except OSError:
        gen = ""
    inc16 = gen[:16] if re.fullmatch(r"[0-9a-f]{64}", gen) else None
    cand_sha = sha256(os.path.join(it_dir, "models", "C.onnx"))
    g2 = read_json(os.path.join(stages, "gate2.done"))
    cand16 = cand_sha[:16] if cand_sha else ((g2 or {}).get("candidate") or {}).get("sha16")
    out["gate2"] = {"candidate": net_status(root, cand16, bool(exploit)), "incumbent": net_status(root, inc16, bool(exploit))}
    if exploit:
        out["exploit_target"] = exploit
        floor_path = os.path.join(stages, "match_floor.done")
        fl = read_json(floor_path)
        out["match_floor"] = ({k: fl.get(k) for k in ("score", "same_as", "games", "threshold", "pass")}
                              if isinstance(fl, dict) else None)
        if isinstance(g2, dict) and isinstance(g2.get("exploit"), dict):
            out["gate2"]["exploit"] = g2["exploit"]
        elif not isinstance(g2, dict) and decide and cand16 and inc16:
            cd, idir = (os.path.join(root, "gate2", "nets", s) for s in (cand16, inc16))
            arm = EXPLOIT_TARGET_ARM.get(exploit, "equal")
            if os.path.exists(os.path.join(cd, arm, "pairs.tsv")) and os.path.exists(os.path.join(idir, arm, "pairs.tsv")):
                d = provisional_exploit(cd, idir, exploit, floor_path if fl is not None else None,
                                        (flags or []) + rules[1])
                if d:
                    out["gate2"]["decision"] = {"final": False, "promoted": d.get("promoted"),
                                                "reason": d.get("reason"), "arms": d.get("arms")}
                    if isinstance(d.get("exploit"), dict) or "target" in d:
                        out["gate2"]["exploit"] = d.get("exploit") or d
        if isinstance(g2, dict):
            out["gate2"]["decision"] = {"final": True, "promoted": g2.get("promoted"), "reason": g2.get("reason"),
                                        "arms": g2.get("arms")}
        out["gate2"]["rule"] = gate_rule(None, rules[0], out["gate2"].get("exploit"))
        return out
    numbers = g2
    if isinstance(g2, dict):
        out["gate2"]["decision"] = {"final": True, "promoted": g2.get("promoted"), "reason": g2.get("reason"),
                                    "arms": g2.get("arms")}
    elif decide and cand16 and inc16:
        cd, idir = (os.path.join(root, "gate2", "nets", s) for s in (cand16, inc16))
        if glob.glob(os.path.join(cd, "*", "pairs.tsv")) and glob.glob(os.path.join(idir, "*", "pairs.tsv")):
            d = provisional_decision(cd, idir, rules[1])
            if d:
                numbers = d
                out["gate2"]["decision"] = {"final": False, "promoted": d.get("promoted"), "reason": d.get("reason"),
                                            "arms": d.get("arms")}
    # gate2.done's settings name the rule it ran under; else the run's flags
    name = (((g2.get("settings") or {}).get("rule") if isinstance(g2, dict) else None) or rules[0])
    out["gate2"]["rule"] = gate_rule(numbers, name)
    return out


# ----------------------------------------------------------------------------------------------- trend
TREND_MARGIN = 0.02  # hivemind.gate2.DROP_MARGIN
TREND_Z = 1.645      # hivemind.gate2.Z_ONE_SIDED


def judged_arm(rule: str, exploit: str | None = None) -> str:
    """The arm a run is judged on: an exploit run's target arm, time_first's free arm, else the equal arm."""
    if exploit:
        return EXPLOIT_TARGET_ARM.get(exploit, "equal")
    return "free" if rule == "time_first" else "equal"


def read_pairs(net_dir: str | None, arm: str) -> dict:
    """{(part, pair_index): pair score} of a net dir's merged <arm>/pairs.tsv (as hivemind.gate2.read_pairs), {}
    without one."""
    out: dict = {}
    if not net_dir:
        return out
    try:
        lines = open(os.path.join(net_dir, arm, "pairs.tsv")).read().splitlines()
    except OSError:
        return out
    header = lines[0].split("\t") if lines else []
    for line in lines[1:]:
        if not line.strip():
            continue
        row = dict(zip(header, line.split("\t")))
        try:
            out[(int(row["part"]), int(row["pair_index"]))] = float(row["score_pair"])
        except (KeyError, ValueError):
            continue
    return out


def paired(a: dict, b: dict) -> dict | None:
    """d = mean(a - b) over the pairs both have, its SE and the gate's drop test; None with no shared pair."""
    shared = sorted(set(a) & set(b))
    n = len(shared)
    if not n:
        return None
    diffs = [a[k] - b[k] for k in shared]
    d = sum(diffs) / n
    se = (sum((x - d) ** 2 for x in diffs) / (n - 1) / n) ** 0.5 if n >= 2 else None
    drop = d < -TREND_MARGIN and (se is None or d + TREND_Z * se < 0)
    return {"pairs": n, "d": round(d, 6), "se": None if se is None else round(se, 6), "drop": drop}


def _arm_row(net: dict | None, arm: str) -> dict:
    a = ((net or {}).get("arms") or {}).get(arm) or {}
    return {"net": (net or {}).get("sha16"), "dir": (net or {}).get("dir"), "merged": bool(a.get("merged")),
            "score": a.get("score"), "ci": a.get("score_ci"), "pairs": a.get("pairs")}


def trend(iterations: list, arm: str, guard: str | None = None) -> dict:
    """The judged arm across iterations (module docstring, Trend): rows from it1's incumbent on, then a summary.

    Each candidate's step is measured against its iteration's generator (the start, or the last promoted
    candidate), never against a rejected candidate; the lineage is the start plus the promoted candidates, and
    "steady" describes it: the last generator above the start, no significant drop along it, and (with `guard`,
    time_first's equal arm) no significant drop of the guard arm from the start to the last generator. Drops of
    rejected candidates are listed apart (rejected_drops) and do not make the run unsteady."""
    rows = []
    if iterations:
        start = _arm_row((iterations[0].get("gate2") or {}).get("incumbent"), arm)
        if start["net"]:
            rows.append({"iteration": 0, "label": "start", **start})
    for it in iterations:
        g = it.get("gate2") or {}
        row = {"iteration": it["iteration"], "label": f"it{it['iteration']}", **_arm_row(g.get("candidate"), arm)}
        if guard:
            row["guard_dir"] = _arm_row(g.get("candidate"), guard)["dir"]
        dec = g.get("decision") or {}
        vs = (dec.get("arms") or {}).get(arm) or {}
        row["vs_incumbent"] = {"d": vs.get("d"), "se": vs.get("se"), "pairs": vs.get("pairs")} if vs else None
        row["promoted"] = dec.get("promoted") if dec else None
        row["final"] = dec.get("final") if dec else None
        rows.append(row)
    if guard and rows and rows[0]["label"] == "start":
        rows[0]["guard_dir"] = _arm_row((iterations[0].get("gate2") or {}).get("incumbent"), guard)["dir"]
    gen = rows[0] if rows and rows[0]["label"] == "start" and rows[0]["merged"] else None
    lineage = [gen] if gen else []
    rose = steps = 0
    drops, rejected_drops = [], []
    for row in rows:
        row["step"] = None
        if row["label"] == "start":
            continue
        if row["merged"] and gen is not None:
            step = paired(read_pairs(row["dir"], arm), read_pairs(gen["dir"], arm))
            if step is None and row["score"] is not None and gen["score"] is not None:
                step = {"pairs": 0, "d": round(row["score"] - gen["score"], 6), "se": None, "drop": False,
                        "unpaired": True}
            if step is not None:
                step["from"] = gen["label"]
                row["step"] = step
                if row["promoted"]:
                    steps += 1
                    rose += step["d"] > 0
                    if step["drop"]:
                        drops.append(row["label"])
                elif step["drop"]:
                    rejected_drops.append(row["label"])
        if row["merged"] and row["promoted"]:
            gen = row
            lineage.append(row)
    overall = None
    if len(lineage) >= 2:
        overall = paired(read_pairs(lineage[-1]["dir"], arm), read_pairs(lineage[0]["dir"], arm))
        if overall is not None:
            overall.update({"from": lineage[0]["label"], "to": lineage[-1]["label"]})
    guard_overall = None
    if guard and len(lineage) >= 2:
        guard_overall = paired(read_pairs(lineage[-1].get("guard_dir"), guard),
                               read_pairs(lineage[0].get("guard_dir"), guard))
        if guard_overall is not None:
            guard_overall.update({"arm": guard, "from": lineage[0]["label"], "to": lineage[-1]["label"]})
    for r in rows:
        r.pop("dir", None)
        r.pop("guard_dir", None)
    if gen is None or (overall is None and not any(r.get("promoted") is not None for r in rows)):
        steady = None
    elif overall is None:
        steady = False  # decided, but the generator never moved past the start
    else:
        steady = overall["d"] > 0 and not drops and not (guard_overall or {}).get("drop")
    return {"arm": arm, "rows": rows, "lineage": [r["label"] for r in lineage], "steps": steps, "rose": rose,
            "drops": drops, "rejected_drops": rejected_drops, "overall": overall, "guard": guard_overall,
            "steady": steady}


def fmt_trend(t: dict, rule: str, indent: str = "  ") -> list[str]:
    """The trend table as text lines."""
    out = [f"{indent}trend: {t['arm']} arm vs upstream-it13 per iteration (rule {rule})",
           f"{indent}  {'row':<6} {'net':<16} {'score':>6} {'95% range':<16} {'pairs':>5}  {'step d (SE)':<22} "
           f"{'rose':<5} {'vs incumbent d (SE)':<20} promoted"]
    for r in t["rows"]:
        ci = r.get("ci") or [None, None]
        if not r["merged"]:
            score, rng, pairs = "-", "running" if r.get("net") else "-", "-"
        else:
            score, rng, pairs = f3(r["score"]), f"[{f3(ci[0])}, {f3(ci[1])}]", str(r.get("pairs"))
        st = r.get("step")
        if st:
            step = (f"{st['d']:+.3f} ({f3(st['se'])})" + (" unpaired" if st.get("unpaired") else "")
                    + (" DROP" if st["drop"] else ""))
            up = "yes" if st["d"] > 0 else "no"
        else:
            step, up = "-", "-"
        vs = r.get("vs_incumbent") or {}
        vtxt = "-" if vs.get("d") is None else f"{vs['d']:+.3f} ({f3(vs.get('se'))})"
        prom = "-" if r.get("promoted") is None else (f"{r['promoted']}" + ("" if r.get("final") else " (prov.)"))
        out.append(f"{indent}  {r['label']:<6} {str(r.get('net') or '-'):<16} {score:>6} {rng:<16} {pairs:>5}  "
                   f"{step:<22} {up:<5} {vtxt:<20} {prom}")
    o = t.get("overall")
    lineage = " -> ".join(t.get("lineage") or []) or "-"
    rejected = t.get("rejected_drops") or []
    if o is None:
        if t.get("steady") is False:
            out.append(f"{indent}  overall: no candidate promoted, the generator is still {lineage} -> not steady")
        else:
            out.append(f"{indent}  overall: fewer than two merged rows")
    else:
        g = t.get("guard")
        gtxt = "" if not g else (f"; {g['arm']} arm {g['from']} -> {g['to']} d {g['d']:+.3f} SE {f3(g['se'])}"
                                 + (" DROP" if g["drop"] else " no drop"))
        out.append(f"{indent}  overall (promoted lineage {lineage}): d {o['d']:+.3f} SE {f3(o['se'])} over "
                   f"{o['pairs']} pairs; rose in {t['rose']} of {t['steps']} promotions; significant drops: "
                   f"{', '.join(t['drops']) or 'none'}{gtxt} -> {'steady' if t['steady'] else 'not steady'}")
    if rejected:
        out.append(f"{indent}  rejected candidates that dropped vs their generator (not in the lineage): "
                   f"{', '.join(rejected)}")
    return out


# ----------------------------------------------------------------------------------------------- streaks
OURS_PREFIX = "Wave2"  # our engine's player group in the gate's games; the other group is upstream-it13 (the original)


def arm_streaks(net_dir: str | None, arm: str) -> dict | None:
    """tools/move_streaks.py summary of one net's arm, split into ours and the original; cached once merged."""
    if not net_dir or not os.path.isdir(os.path.join(net_dir, arm)):
        return None
    cache = os.path.join(net_dir, arm, "streaks.json")
    merged = os.path.exists(os.path.join(net_dir, arm, "summary.json"))
    if merged and os.path.exists(cache):
        return read_json(cache)
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import move_streaks  # noqa: E402  (standard library only, like this script)

    paths = sorted(glob.glob(os.path.join(net_dir, arm, "**", "game_*.jsonl"), recursive=True))
    if not paths:
        return None
    r = move_streaks.summarize(paths, 6, False)
    groups = r["groups"]
    ours = next((g for n, g in groups.items() if n.startswith(OURS_PREFIX)), None)
    orig = next((g for n, g in groups.items() if not n.startswith(OURS_PREFIX)), None)
    pick = ("p_at_least", "multi_own_wait_share", "mean_streak", "moves")
    out = {"games": r["games"], "board_gap_mean_max": r["board_gap_mean_max"], "merged": merged,
           "ours": {k: (ours or {}).get(k) for k in pick}, "original": {k: (orig or {}).get(k) for k in pick}}
    if merged:
        try:
            with open(cache, "w") as f:
                json.dump(out, f, indent=1)
        except OSError:
            pass
    return out


def streak_rows(iterations: list) -> list:
    """Rows start (it1's incumbent), it1, it2, ... with each arm's score and streaks."""
    nets = []
    if iterations:
        nets.append(("start", (iterations[0].get("gate2") or {}).get("incumbent")))
    nets += [(f"it{it['iteration']}", (it.get("gate2") or {}).get("candidate")) for it in iterations]
    rows = []
    for label, net in nets:
        if not net:
            continue
        for arm in ARMS:
            a = (net.get("arms") or {}).get(arm) or {}
            rows.append({"label": label, "net": net.get("sha16"), "arm": arm, "score": a.get("score"),
                         "streaks": arm_streaks(net.get("dir"), arm)})
    return rows


def fmt_streaks(rows: list, indent: str = "  ") -> list[str]:
    out = [f"{indent}streaks: one teammate moving n times before the partner, gate2 games vs upstream-it13 "
           "(ours | the original in the same games)",
           f"{indent}  {'row':<6} {'arm':<6} {'games':>5} {'score':>6}  {'P>=2':>6} {'P>=3':>6} {'ownWait':>7}  |"
           f" {'P>=2':>6} {'ownWait':>7}  {'gap':>5}"]
    for r in rows:
        s = r.get("streaks")
        if not s:
            out.append(f"{indent}  {r['label']:<6} {r['arm']:<6} {'-':>5}")
            continue
        o, b = s["ours"], s["original"]
        out.append(f"{indent}  {r['label']:<6} {r['arm']:<6} {s['games']:>5} {f3(r.get('score')):>6}  "
                   f"{f3((o.get('p_at_least') or {}).get('2')):>6} {f3((o.get('p_at_least') or {}).get('3')):>6} "
                   f"{f3(o.get('multi_own_wait_share')):>7}  | {f3((b.get('p_at_least') or {}).get('2')):>6} "
                   f"{f3(b.get('multi_own_wait_share')):>7}  {f3(s.get('board_gap_mean_max')):>5}"
                   + ("" if s.get("merged") else "  (running)"))
    return out


# ----------------------------------------------------------------------------------------------- GPU-hours
def cap_since(root: str, cap: str | None = None) -> str:
    """Where the watchdog counts the cap from: the newest watchdog line naming this cap ("cap <cap> GPU-hours from
    <time>": a scale-up's new watchdog counts its own cap from its start, cluster/launch_exploit_scale.sh), else the
    run's first watchdog line, else launch_settings.txt's mtime."""
    try:
        lines = [l for l in open(os.path.join(root, "watchdog.log")) if " watching full_" in l]
    except OSError:
        lines = []
    if cap:
        for line in reversed(lines):
            m = re.search(r"cap ([0-9.]+) GPU-hours from (\S+?)[,)]", line)
            if m and m.group(1) == cap:
                return m.group(2)
    if lines:
        return lines[0][:19].replace(" ", "T")
    import time
    path = os.path.join(root, "launch_settings.txt")
    t = os.path.getmtime(path) if os.path.exists(path) else time.time() - 30 * 86400
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


def counted(name: str, run: str) -> str | None:
    """The cap group of a job name of this run, or None (spec v7 7.3, cluster/full_run_watchdog.sh)."""
    if name in (f"full_{run}", f"sp_{run}"):
        return name.split("_", 1)[0]
    if name in (f"tg_{run}", f"lb_{run}"):
        return name.split("_", 1)[0]
    for prefix in ("g2", "mon", "am"):
        tail = "_" if prefix == "g2" else "_it"
        if name.startswith(f"{prefix}_{run}{tail}"):
            return prefix
    return None


def gpu_hours(root: str, run: str, cap: str | None = None) -> dict:
    if shutil.which("sacct") is None:
        return {"used": None, "note": "n/a off-cluster"}
    since = cap_since(root, cap)
    try:
        r = subprocess.run(["sacct", "-n", "-X", "-P", "-u", os.environ.get("USER", ""), "-S", since,
                            "-o", "JobName,ElapsedRaw,AllocTRES"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as err:
        return {"used": None, "note": f"sacct failed: {err}"}
    if r.returncode != 0:
        return {"used": None, "note": f"sacct failed: {r.stderr.strip()[:200]}"}
    by: dict = {}
    for line in r.stdout.splitlines():
        cols = line.split("|")
        if len(cols) < 3:
            continue
        group = counted(cols[0], run)
        m = re.search(r"gres/gpu=(\d+)", cols[2])
        if group and m and cols[1].isdigit():
            by[group] = by.get(group, 0.0) + int(cols[1]) * int(m.group(1)) / 3600
    return {"used": round(sum(by.values()), 1), "by_kind": {k: round(v, 1) for k, v in sorted(by.items())},
            "since": since}


def status(root: str, decide: bool = True, show_trend: bool = False, streaks: bool = True) -> dict:
    root = root.rstrip("/")
    run = os.path.basename(root)
    st = settings(root)
    its = sorted(glob.glob(os.path.join(root, "runs", "rl-it*")),
                 key=lambda p: int(re.sub(r"\D", "", os.path.basename(p)) or 0))
    cap = st.get("gpu_hours")
    gh = gpu_hours(root, run, cap)
    gh["cap"] = float(cap) if cap else None
    jobs = {}
    try:
        for line in open(os.path.join(root, "pilot_jobs.tsv")):
            k, _, v = line.strip().partition("\t")
            jobs[k] = v
    except OSError:
        pass
    exploit = exploit_target(st, root)
    out = {"run": run, "root": root, "exists": os.path.isdir(root), "settings": st, "pilot_jobs": jobs,
           "stopped": os.path.exists(os.path.join(root, "STOP_WORKERS")),
           "iterations": [iteration(root, d, decide, exploit, gate_flags(st),
                                    (rule_name(st), rule_flags(st, bool(exploit))))
                          for d in its if os.path.isdir(d)], "gpu_hours": gh, "gate_rule": rule_name(st)}
    if exploit:
        out["exploit_target"] = exploit
    if show_trend or out["gate_rule"] != "sum":  # off sum (or asked): the judged arm's trend (default output as before)
        out["trend"] = trend(out["iterations"], judged_arm(out["gate_rule"], exploit),
                             guard="equal" if out["gate_rule"] == "time_first" and not exploit else None)
    if streaks and not exploit:
        out["streaks"] = streak_rows(out["iterations"])
    return out


# ----------------------------------------------------------------------------------------------- text
def f3(x) -> str:
    return "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def format_text(st: dict) -> str:
    out = [f"league pilot {st['root']}"]
    if not st["exists"]:
        return out[0] + ": no such run folder"
    s = st["settings"]
    if s:
        out.append(f"  settings: iters {s.get('iters', '-')}, games {s.get('games_per_iter', '-')}, workers "
                   f"{s.get('workers', '-')}, engine {s.get('engine', '-')[:12]}, extra {s.get('wave2_extra', '-')}")
    if st["pilot_jobs"]:
        out.append("  pilot jobs: " + ", ".join(f"{k} {v}" for k, v in st["pilot_jobs"].items()))
    gh = st["gpu_hours"]
    used = gh.get("used")
    cap = gh.get("cap")
    line = f"  GPU-hours: {gh['note']}" if used is None else f"  GPU-hours: {used} of {cap if cap else 'no cap'}"
    if gh.get("by_kind"):
        line += " (" + ", ".join(f"{k} {v}" for k, v in gh["by_kind"].items()) + f"; since {gh['since']})"
    out.append(line + ("   STOPPED at the cap (STOP_WORKERS)" if st["stopped"] else ""))
    if not st["iterations"]:
        out.append("  no iterations yet (runs/rl-it*)")
    for it in st["iterations"]:
        out.append(f"it{it['iteration']}: stages {' '.join(it['stages']) or '-'}; {it['segments_done']} segments done")
        p = it["league_plan"]
        if p:
            out.append(f"  league plan: {p['segments']} segments, by kind "
                       + ", ".join(f"{k} {v}" for k, v in p["by_kind"].items())
                       + "; by theta " + ", ".join(f"{k} {v}" for k, v in sorted(p["by_theta"].items()))
                       + (f"; PFSP {json.dumps(p['pfsp'])}" if p.get("pfsp") else "")
                       + (f"; FAILSAFE {p['failsafe']}" if p.get("failsafe") else ""))
        else:
            out.append("  league plan: none")
        for k, v in sorted(it["selfplay"].items()):
            out.append(f"  self-play {k}: {v['segments']} segments, {v['games']} games, learner "
                       f"{v['wins']}-{v['draws']}-{v['losses']} (score {f3(v['learner_score'])}), mean k "
                       f"{f3(v['mean_k'])}, think scale {f3(v['think_scale'])}")
        lab = it["think_labels"]
        if isinstance(lab, dict) and lab.get("failed"):
            out.append(f"  think labels: FAILED ({lab['failed']}); trained without labels")
        elif isinstance(lab, dict):
            out.append(f"  think labels: {lab.get('labelled', '-')} of {lab.get('records', '-')} records, rates "
                       f"{f3(lab.get('rate_a'))}/{f3(lab.get('rate_b'))}, noise {f3(lab.get('noise_rate'))}, "
                       f"{f3(lab.get('gpu_s'))} GPU-s")
        out.append(f"  train steps {f3(it['train_steps'])}; 100 ms gate {f3(it['gate_100ms'])}, vs it13 "
                   f"{f3(it['vs_it13_100ms'])}; promoted {f3(it['promoted'])}")
        for k, v in sorted(it["selfplay"].items()):
            e = v.get("external")
            if e:
                woc = e.get("wall_over_charged") or {}
                out.append(f"  external {k}: {e['segments']} segments, {f3(e['wall_s'])} s wall, Fairy nps "
                           f"{f3(e.get('fairy_nps'))}, wall/charged " + (", ".join(f"{s} {f3(x)}" for s, x in woc.items())
                                                                       or "-")
                           + ("   PACE UNFAIR" if e.get("pace_unfair") else ""))
        if "match_floor" in it:
            fl = it["match_floor"]
            out.append("  floor (100 ms vs it13): " + ("not yet" if not fl else
                       f"{f3(fl.get('score'))}" + (f" (same as {fl['same_as']})" if fl.get("same_as") else "")))
        g = it["gate2"]
        for role in ("candidate", "incumbent"):
            net = g.get(role)
            if not net:
                out.append(f"  gate2 {role}: not known yet")
                continue
            if not net.get("dir"):
                out.append(f"  gate2 {role} {net['sha16']}: no net dir yet")
                continue
            arms = []
            for arm, a in net["arms"].items():
                if a.get("merged"):
                    ci = a.get("score_ci") or [None, None]
                    arms.append(f"{arm} {f3(a.get('score'))} [{f3(ci[0])}, {f3(ci[1])}] {a.get('pairs')} pairs, "
                                f"ahead {f3(a.get('turns_ahead'))}")
                else:
                    arms.append(f"{arm} running ({a['parts']} parts)")
            out.append(f"  gate2 {role} {net['sha16']}{' done' if net['done'] else ''}: " + "; ".join(arms))
        ex = g.get("exploit")
        if isinstance(ex, dict):
            t = ex.get("target") or {}
            fl = ex.get("floor") or {}
            each = []
            for role in ("candidate", "incumbent"):
                r = t.get(role) or {}
                ci = r.get("score_ci") or [None, None]
                each.append(f"{role} {f3(r.get('score'))} [{f3(ci[0])}, {f3(ci[1])}] {r.get('pairs', '-')} pairs")
            out.append(f"  exploit target vs {ex.get('target_name', it.get('exploit_target'))} ({ex.get('target_arm')}): "
                       + "; ".join(each) + f"; d {f3(t.get('d'))} SE {f3(t.get('se'))} pairs {t.get('pairs')}"
                       + (" complete" if t.get("complete") else " incomplete") + (" DROP" if t.get("drop") else "")
                       + f"; beats target {ex.get('beats_target')}")
            out.append(f"  exploit floor {fl.get('kind', '-')}: {f3(fl.get('score'))} vs {f3(fl.get('threshold'))}"
                       f" -> {'pass' if fl.get('pass') else 'FAIL' if fl.get('pass') is False else '-'}")
        dec = g.get("decision")
        if dec:
            arms = dec.get("arms") or {}
            each = "; ".join(f"{arm} d {f3(a.get('d'))} SE {f3(a.get('se'))} pairs {a.get('pairs')}"
                             f"{' DROP' if a.get('drop') else ''}" for arm, a in arms.items())
            out.append(f"  gate2 decision ({'final' if dec['final'] else 'provisional'}): promoted "
                       f"{dec.get('promoted')}: {dec.get('reason')}" + (f" [{each}]" if each else ""))
        if g.get("rule") and (dec or g.get("rule", {}).get("name") != "sum"):
            out.append(f"  gate2 {fmt_rule(g['rule'])}")
    if st.get("trend"):
        out += fmt_trend(st["trend"], st.get("gate_rule", "sum"))
    if st.get("streaks"):
        out += fmt_streaks(st["streaks"])
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_root")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-decide", action="store_true", help="skip the provisional hivemind.gate2 decide")
    ap.add_argument("--trend", action="store_true",
                    help="the judged arm's per-iteration trend table also under the sum rule (always shown off sum)")
    ap.add_argument("--no-streaks", action="store_true", help="skip the streak table (tools/move_streaks.py)")
    args = ap.parse_args(argv)
    st = status(args.run_root, decide=not args.no_decide, show_trend=args.trend, streaks=not args.no_streaks)
    print(json.dumps(st, indent=1) if args.json else format_text(st))
    return 0


if __name__ == "__main__":
    sys.exit(main())
