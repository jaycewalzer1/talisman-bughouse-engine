#!/usr/bin/env python3
"""The exploiter pilot's two scores per arm and iteration (docs/custom_engine_spec_v8_exploiters.md 7.2). Standard
library only; built on cluster/league_pilot_status.py, which reads each run folder (every file may be missing).

    python3 cluster/pilot_status.py                       # league1 xit13a xfairya under runs/full
    python3 cluster/pilot_status.py --json xit13a runs/full/xfairya

Per arm (one RUN each) and iteration, the TWO scores with their 95% ranges:
  league  equal (vs upstream-it13, both clock_k 110) and free (our time policy), candidate network
  it13    target: the equal arm vs upstream-it13 (the headline); floor: the 100 ms match vs the fixed it13
          (stages/match_floor.done, pass at >= 0.40)
  fairy   target: the fairy arm vs Fairy-Stockfish at equal pace; floor: the candidate's equal arm vs upstream-it13
plus the incumbent's target score (at it1 the baseline it13: the Fairy stop rule reads its Wilson lower bound over
its games, >= 0.97 stops the Fairy arm), the gain's lower bound d - z SE the promotion needs, the decision and reason (final from stages/gate2.done, else provisional via `python -m hivemind.exploit
decide` / `hivemind.gate2 decide`; none when they are missing), beats_target (lower 95% bound of the candidate's
target score > 0.5, held back (False, "headline held") when the candidate's target arm is pace_unfair), pace_unfair (our side's wall over charged outside [0.9, 1.1] in a gate arm or an external
segment), the gate's rule (rl-loop --gate2-rule: sum, equal_first, sprt, time_first) with its numbers
(league_pilot_status fmt_rule), the judged arm's per-iteration trend (league_pilot_status trend: shown for a rule other
than sum, or with --trend), the self-play learner's score vs the target, and GPU-hours used vs cap per arm and in total (sacct, else
"n/a off-cluster"), with the GPU-hours per finished iteration (what `cluster/gpu_budget.py --costs-from` reads).
An exploiter's headline is "beats <target> at equal pace", not general strength.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import league_pilot_status as lps  # noqa: E402

REPO = lps.REPO
DEFAULT_RUNS = ("league1", "xit13a", "xfairya")
FLOOR = 0.40
FAIRY_STOP_LOWER = 0.97
FAIRY_STOP_MIN_PAIRS = 75  # spec v8: the Fairy arm's --gate2-min-pairs (100 pairs played)
TARGET_NAME = {"league": "upstream-it13", "it13": "upstream-it13", "fairy": "Fairy-Stockfish"}
# Review finding 11: what "Fairy-Stockfish" is in these games (the submodule has no bughouse NNUE network).
FAIRY_DESC = "Fairy-Stockfish {commit}, {eval}, 2 threads per seat, equal maximum think time per move (k 110)"
Z95 = 1.959964


def wilson_lower(p: float, n: int, z: float = Z95) -> float | None:
    """The Wilson score lower bound of a proportion p over n trials (review finding 4: the normal range over pairs
    reads [1, 1] for a few all-win pairs and is too optimistic near 1)."""
    if not n or p is None:
        return None
    p = min(max(float(p), 0.0), 1.0)
    z2 = z * z
    centre = p + z2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, (centre - half) / (1 + z2 / n))


def fairy_desc() -> str:
    """FAIRY_DESC filled from third_party/Fairy-Stockfish/src/build_check.json when there."""
    try:
        with open(os.path.join(REPO, "third_party", "Fairy-Stockfish", "src", "build_check.json")) as f:
            c = json.load(f)
    except (OSError, ValueError):
        c = {}
    return FAIRY_DESC.format(commit=str(c.get("commit") or "")[:7] or "(build_check.json missing)",
                             eval=f"NNUE {c['nnue']}" if c.get("nnue") else "classical eval")


def resolve(run: str, runs_dir: str) -> str:
    if os.sep in run or os.path.isdir(run):
        return os.path.abspath(run)
    return os.path.join(runs_dir, run)


def arm_of(st: dict) -> str:
    if st.get("exploit_target"):
        return st["exploit_target"]
    extra = (st.get("settings") or {}).get("wave2_extra") or ""
    if not extra and st.get("root"):  # no launch_settings.txt (a hand-made local run): a frozen league plan
        import glob
        if glob.glob(os.path.join(st["root"], "runs", "rl-it*", "stages", "league_plan.done")):
            return "league"
    return "league" if "--league" in extra.split() else "plain"


def stop_min_pairs(st: dict) -> int:
    """The Fairy arm's --gate2-min-pairs: from launch_settings.txt's wave2_extra, else iteration 1's gate2.done
    settings, else FAIRY_STOP_MIN_PAIRS."""
    extra = ((st.get("settings") or {}).get("wave2_extra") or "").split()
    if "--gate2-min-pairs" in extra[:-1]:
        try:
            return int(extra[extra.index("--gate2-min-pairs") + 1])
        except ValueError:
            pass
    try:
        with open(os.path.join(st.get("root") or "", "runs", "rl-it1", "stages", "gate2.done")) as f:
            return int(json.load(f)["settings"]["min_pairs"])
    except (OSError, ValueError, KeyError, TypeError):
        return FAIRY_STOP_MIN_PAIRS


def score(x: dict | None) -> dict | None:
    """{score, ci, pairs} from a net arm or an exploit target entry, or None."""
    if not isinstance(x, dict) or x.get("score") is None:
        return None
    ci = x.get("score_ci") or [None, None]
    return {"score": x.get("score"), "ci": list(ci), "pairs": x.get("pairs")}


def net_arm(it: dict, role: str, arm: str) -> dict | None:
    net = (it.get("gate2") or {}).get(role) or {}
    a = (net.get("arms") or {}).get(arm)
    return a if isinstance(a, dict) and a.get("merged") else None


def lower(s: dict | None):
    return s["ci"][0] if s and s.get("ci") and s["ci"][0] is not None else None


def row(arm: str, it: dict) -> dict:
    g = it.get("gate2") or {}
    ex = g.get("exploit") if isinstance(g.get("exploit"), dict) else {}
    dec = g.get("decision") or {}
    out = {"iteration": it["iteration"], "stages": it.get("stages")}
    if arm in ("league", "plain"):
        out["score1"] = {"name": "equal vs upstream-it13", **(score(net_arm(it, "candidate", "equal")) or {})}
        out["score2"] = {"name": "free vs upstream-it13", **(score(net_arm(it, "candidate", "free")) or {})}
        inc = score(net_arm(it, "incumbent", "equal"))
        learner = (it["selfplay"].get("fixed") or {}).get("learner_score")
    else:
        tarm = lps.EXPLOIT_TARGET_ARM[arm]
        t = ex.get("target") or {}
        cand = score(t.get("candidate")) or score(net_arm(it, "candidate", tarm))
        inc = score(t.get("incumbent")) or score(net_arm(it, "incumbent", tarm))
        out["score1"] = {"name": f"target vs {TARGET_NAME[arm]} ({tarm} arm)", **(cand or {})}
        fl = ex.get("floor") or {}
        if arm == "it13":
            mf = it.get("match_floor") or {}
            fscore = fl.get("score", mf.get("score"))
            out["score2"] = {"name": "floor 100 ms vs it13", "score": fscore, "same_as": mf.get("same_as")}
        else:
            eq = score(net_arm(it, "candidate", "equal")) or {}
            out["score2"] = {"name": "floor equal vs upstream-it13", **eq}
            if fl.get("score") is not None:
                out["score2"]["score"] = fl["score"]
        thr = fl.get("threshold", FLOOR)
        s2 = out["score2"].get("score")
        out["score2"]["threshold"] = thr
        out["score2"]["pass"] = fl.get("pass") if "pass" in fl else (None if s2 is None else s2 >= thr)
        out["d"], out["se"] = t.get("d"), t.get("se")
        out["d_low"], out["promote_z"] = t.get("d_low"), t.get("promote_z")
        out["complete"], out["drop"] = t.get("complete"), t.get("drop")
        learner = (it["selfplay"].get("exploit") or {}).get("learner_score")
    out["incumbent_target"] = inc
    bt = ex.get("beats_target") if "beats_target" in ex else None
    if bt is None and lower(out["score1"] if out["score1"].get("ci") else None) is not None:
        bt = lower(out["score1"]) > 0.5
    out["beats_target"] = bt
    unfair = any((net_arm(it, r, a) or {}).get("pace_unfair") for r in ("candidate", "incumbent")
                 for a in ("equal", "fairy", "free"))
    unfair = unfair or any((v.get("external") or {}).get("pace_unfair") for v in it["selfplay"].values())
    unfair = unfair or bool(ex.get("pace_unfair"))
    out["pace_unfair"] = bool(unfair)
    # The headline is the candidate's target arm: held back when THAT arm's pace was not equal (training segments or
    # the incumbent's arm being unfair are flagged above but do not change the candidate's result).
    tarm = None if arm in ("league", "plain") else lps.EXPLOIT_TARGET_ARM[arm]
    cand_unfair = bool(ex.get("pace_unfair")) or bool(tarm and (net_arm(it, "candidate", tarm) or {}).get("pace_unfair"))
    if bt and cand_unfair:  # review finding 3: not "beats <target> at equal pace" when the pace was not equal
        out["beats_target"] = False
        out["headline_held"] = ex.get("headline_held") or "pace_unfair"
    elif ex.get("headline_held"):
        out["headline_held"] = ex["headline_held"]
    out["selfplay_learner_score_vs_target"] = learner
    out["decision"] = ({"final": dec.get("final"), "promoted": dec.get("promoted"), "reason": dec.get("reason")}
                       if dec else None)
    out["gate_rule"] = g.get("rule")
    return out


def arm_status(root: str, decide: bool = True, show_trend: bool = False) -> dict:
    st = lps.status(root, decide=decide, show_trend=show_trend)
    arm = arm_of(st)
    out = {"arm": arm, "run": st["run"], "root": st["root"], "exists": st["exists"],
           "target": TARGET_NAME.get(arm), "stopped": st["stopped"], "rows": [], "gpu_hours": st["gpu_hours"]}
    if not st["exists"]:
        out["per_iteration_gpu_hours"] = None
        out["finished_gate"] = False
        return out
    out["rows"] = [row(arm, it) for it in st["iterations"]]
    finished = sum(1 for it in st["iterations"] if "iteration" in (it.get("stages") or []))
    used = st["gpu_hours"].get("used")
    out["iterations_finished"] = finished
    out["per_iteration_gpu_hours"] = round(used / finished, 1) if used and finished else None
    out["finished_gate"] = any((r.get("decision") or {}).get("final") for r in out["rows"])
    if st.get("trend"):
        out["trend"] = st["trend"]
        out["gate_rule_name"] = st.get("gate_rule")
    if arm == "fairy" and out["rows"]:
        base = out["rows"][0]["incumbent_target"]
        # Wilson over the games (2 per pair), not the normal range over pairs: 75 all-win pairs read 0.975.
        lo = None if not base or base.get("score") is None else wilson_lower(base["score"], 2 * (base.get("pairs") or 0))
        # The stop rule needs the gate's least pairs too: a few all-win pairs read as [1.000, 1.000] and would stop
        # the arm (and launch_exploit_scale.sh passes --fairy-stop on this flag) on no evidence.
        need = stop_min_pairs(st)
        enough = base is not None and (base.get("pairs") or 0) >= need
        out["fairy_stop"] = None if lo is None or not enough else lo >= FAIRY_STOP_LOWER
        out["fairy_stop_min_pairs"] = need
        out["fairy_stop_lower"] = None if lo is None else round(lo, 4)
        out["baseline_vs_fairy"] = base
    return out


def pilot(runs: list[str], runs_dir: str, decide: bool = True, show_trend: bool = False) -> dict:
    arms = [arm_status(resolve(r, runs_dir), decide, show_trend) for r in runs]
    used = [a["gpu_hours"].get("used") for a in arms if a["exists"]]
    caps = [a["gpu_hours"].get("cap") or 0 for a in arms if a["exists"]]
    total = {"used": round(sum(used), 1) if used and all(u is not None for u in used) else None,
             "cap": sum(caps)}
    if total["used"] is None:
        total["note"] = "n/a off-cluster" if any(a["gpu_hours"].get("note") == "n/a off-cluster" for a in arms) \
            else "n/a"
    out = {"arms": arms, "total": total,
           "headline": "an exploiter's result is 'beats <target> at equal pace', not general strength"}
    if any(a.get("arm") == "fairy" for a in arms):
        out["fairy_opponent"] = fairy_desc()
    return out


# ----------------------------------------------------------------------------------------------- text
def f3(x) -> str:
    return "-" if x is None else f"{x:.3f}" if isinstance(x, float) else str(x)


def fmt_score(s: dict) -> str:
    if not s or s.get("score") is None:
        return f"{s.get('name', '')}: -"
    ci = s.get("ci") or [None, None]
    rng = f" [{f3(ci[0])}, {f3(ci[1])}]" if ci[0] is not None else ""
    extra = f" {s['pairs']} pairs" if s.get("pairs") is not None else ""
    if s.get("same_as"):
        extra += f" (same as {s['same_as']})"
    if "pass" in s and s.get("pass") is not None:
        extra += f" {'pass' if s['pass'] else 'FAIL'} at {f3(s.get('threshold'))}"
    return f"{s['name']}: {f3(s['score'])}{rng}{extra}"


def format_text(p: dict) -> str:
    out = []
    for a in p["arms"]:
        gh = a["gpu_hours"]
        used = gh.get("used")
        cap = gh.get("cap")
        g = gh.get("note", "n/a") if used is None else f"{used} of {cap if cap else 'no cap'}"
        head = f"{a['arm']} arm {a['run']}"
        if a.get("target"):
            head += f" (target {a['target']})"
        if not a["exists"]:
            out.append(f"{head}: no such run folder ({a['root']})")
            continue
        out.append(f"{head}: GPU-hours {g}; per finished iteration {f3(a.get('per_iteration_gpu_hours'))}"
                   + ("   STOPPED at the cap" if a["stopped"] else ""))
        if not a["rows"]:
            out.append("  no iterations yet")
        for r in a["rows"]:
            dec = r["decision"]
            d = "-" if not dec else (f"{'final' if dec['final'] else 'provisional'}: promoted {dec.get('promoted')}"
                                     f" ({dec.get('reason')})")
            out.append(f"  it{r['iteration']}: {fmt_score(r['score1'])}; {fmt_score(r['score2'])}")
            inc = r["incumbent_target"]
            out.append(f"       incumbent {f3(inc['score']) if inc else '-'}"
                       + (f" [{f3(inc['ci'][0])}, {f3(inc['ci'][1])}]" if inc and inc['ci'][0] is not None else "")
                       + (f"; d {f3(r['d'])} SE {f3(r['se'])}" if r.get("d") is not None else "")
                       + (f" (d - {r['promote_z']:g} SE {f3(r['d_low'])})" if r.get("d_low") is not None else "")
                       + f"; beats target {r['beats_target']}; pace unfair {r['pace_unfair']}"
                       + f"; self-play learner vs target {f3(r['selfplay_learner_score_vs_target'])}")
            if r.get("headline_held"):
                out.append(f"       headline held: {r['headline_held']}")
            out.append(f"       decision {d}")
            if r.get("gate_rule") and (dec or r["gate_rule"].get("name") != "sum"):
                out.append(f"       gate {lps.fmt_rule(r['gate_rule'])}")
        if a.get("trend"):
            out += lps.fmt_trend(a["trend"], a.get("gate_rule_name") or "sum")
        if a["arm"] == "fairy" and a.get("fairy_stop") is not None:
            out.append(f"  Fairy stop rule (baseline Wilson lower bound {f3(a.get('fairy_stop_lower'))} >= {FAIRY_STOP_LOWER}): "
                       f"{'STOP the arm (gpu_budget.py --fairy-stop)' if a['fairy_stop'] else 'continue'}")
    t = p["total"]
    out.append(f"total GPU-hours: {t.get('note') if t['used'] is None else t['used']} of caps {t['cap']:g}")
    if p.get("fairy_opponent"):
        out.append(f"Fairy arm opponent: {p['fairy_opponent']}")
    out.append(p["headline"])
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", default=list(DEFAULT_RUNS), help="RUN names under --runs-dir, or run folders")
    ap.add_argument("--runs-dir", default=os.path.join(REPO, "runs", "full"))
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-decide", action="store_true", help="skip the provisional decide calls")
    ap.add_argument("--trend", action="store_true",
                    help="the judged arm's per-iteration trend also under the sum rule (always shown off sum)")
    args = ap.parse_args(argv)
    p = pilot(args.runs or list(DEFAULT_RUNS), args.runs_dir, decide=not args.no_decide, show_trend=args.trend)
    print(json.dumps(p, indent=1) if args.json else format_text(p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
