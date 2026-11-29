#!/usr/bin/env python3
"""The sequential head-to-head SPRT (docs/strength_plan_2026-11-28.md 2.1 and P1): candidate vs control, played by
cluster/sprt_match.sh in parts of PART_PAIRS colour-swapped pairs, looked at after every part, stopped at Wald's
bounds (+-2.944 at alpha = beta = 0.05) or at the game cap, which counts as a reject.

    .venv/bin/python cluster/sprt_match.py merge runs/h2h/<NAME>          # sprt_match.sh calls this every time
    .venv/bin/python cluster/sprt_match.py status runs/h2h/<NAME> [--json]
    .venv/bin/python cluster/sprt_match.py settings ...                   # sprt_match.sh: the settings as JSON

The test is the fork's (hivemind.gate2, imported from third_party/wave2-hivemind/src; fishtest's GSPRT with the exact
constrained-MLE LLR and its 1e-3 regularisation): one observation per colour-swapped pair, the candidate's pair score
x in {0, 1/4, 1/2, 3/4, 1} (the pentanomial), H0 E x = logistic(ELO0), H1 E x = logistic(ELO1) (logistic Elo of the
score: ELO1 20 is E x 0.5288, the plan's +20 Elo). tools/sprt.py and arena.pool --sprt use normalised Elo instead; the
two scales differ, so the bounds here are not theirs.

Looks: part 1, then parts 1-2, ... (the parts in order; a part played out of order waits until the parts before it are
in). A part that gave up (MAX_TRIES jobs, no result) adds no pairs and the look moves past it. The first look whose LLR
reaches a bound decides (later parts already played are not counted); the look that has played every part up to the
cap without reaching one is a reject ("cap"). Pairs with an errored or missing game are left out, as gate2_match.sh
does.

Files in the match dir: config.json (written once by sprt_match.sh), part<k>/ (eval rows), state.json (every merge:
the looks so far), and once decided decision.json and done. Standard library only (plus the fork's gate2.py).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
W2_SRC = os.path.join(REPO, "third_party", "wave2-hivemind", "src")
PENTANOMIAL = tuple(i / 4 for i in range(5))
DEFAULTS = {"k": 110, "base_ms": 60000, "part_pairs": 50, "max_games": 1700, "elo0": 0.0, "elo1": 20.0,
            "alpha": 0.05, "beta": 0.05, "seed_base": 9000, "rules": "real"}


_GATE2 = []


def gate2():
    """The fork's hivemind.gate2 (llr, sprt_bounds, logistic): the one LLR implementation of the project, loaded from
    its file (standard library only), so another `hivemind` package on the path (the main repo's .venv has
    third_party/hivemind's) can never stand in for it."""
    if not _GATE2:
        from importlib import util

        spec = util.spec_from_file_location("wave2_hivemind_gate2", os.path.join(W2_SRC, "hivemind", "gate2.py"))
        module = util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _GATE2.append(module)
    return _GATE2[0]


def max_parts(settings: dict) -> int:
    return settings["max_games"] // (2 * settings["part_pairs"])


def check_settings(s: dict) -> dict:
    """The settings, checked: whole numbers where needed, ELO0 < ELO1, alpha and beta in (0, 0.5), a cap that is a
    whole number of parts, rules v3 or real."""
    for key in ("k", "base_ms", "part_pairs", "max_games", "seed_base"):
        if not isinstance(s[key], int) or s[key] < (0 if key == "seed_base" else 1):
            raise ValueError(f"{key} must be a positive whole number, not {s[key]!r}")
    if s["max_games"] % (2 * s["part_pairs"]):
        raise ValueError(f"the cap {s['max_games']} games is not a whole number of parts of {s['part_pairs']} pairs")
    if not s["elo1"] > s["elo0"]:
        raise ValueError("elo1 must be above elo0")
    if not (0 < s["alpha"] < 0.5 and 0 < s["beta"] < 0.5):
        raise ValueError("alpha and beta must be in (0, 0.5)")
    if s["rules"] not in ("v3", "real"):
        raise ValueError("rules is v3 or real")
    return s


def points(g: dict) -> float:
    return 1.0 if g.get("result") == g["contender_team"] else 0.5 if g.get("result") == "draw" else 0.0


def pair_index(g: dict) -> int:  # as gate2_match.sh and cluster/tune_status.py pair games
    if g.get("pair_index") is not None:
        return int(g["pair_index"])
    digits = "".join(ch for ch in str(g.get("game_id") or g.get("file") or "") if ch.isdigit())
    return (int(digits) - 1) // 2


def part_rows(part: str) -> list[dict]:
    """The games of a finished part (results.jsonl, else its summary.json's games)."""
    rows = []
    if os.path.exists(os.path.join(part, "results.jsonl")):
        for line in open(os.path.join(part, "results.jsonl")):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    else:
        try:
            rows = list(json.load(open(os.path.join(part, "summary.json"))).get("games") or [])
        except (OSError, ValueError):
            rows = []
    return rows


def part_pairs(part: str) -> tuple[list[float], int, int]:
    """(pair scores of the pairs with both games finished, games, errors) of one part."""
    by_pair: dict = {}
    errors = games = 0
    for g in part_rows(part):
        if "error" in g:
            errors += 1
            continue
        games += 1
        by_pair.setdefault(pair_index(g), []).append(g)
    scores = [sum(points(g) for g in gs) / 2 for _, gs in sorted(by_pair.items()) if len(gs) == 2]
    return scores, games, errors


def part_state(out: str, k: int) -> str:
    """done (summary.json), gave_up (GAVE_UP and no summary), or open."""
    d = os.path.join(out, f"part{k}")
    if os.path.exists(os.path.join(d, "summary.json")):
        return "done"
    if os.path.exists(os.path.join(d, "GAVE_UP")):
        return "gave_up"
    return "open"


def counts_of(scores: list[float]) -> dict:
    out: dict = {}
    for x in scores:
        z = round(x * 4) / 4
        out[z] = out.get(z, 0) + 1
    return out


def look(scores: list[float], s: dict) -> dict:
    """LLR, bounds and decision for the pair scores so far (the fork's gate2.llr on the pentanomial)."""
    g = gate2()
    lower, upper = g.sprt_bounds(s["alpha"], s["beta"])
    bad = [x for x in scores if abs(x * 4 - round(x * 4)) > 1e-9]
    if bad:
        raise ValueError(f"pair scores {bad[:5]} are not multiples of 1/4")
    value = g.llr(counts_of(scores), s["elo0"], s["elo1"], support=PENTANOMIAL) if scores else 0.0
    decision = "accept" if value >= upper else "reject" if value <= lower else "continue"
    return {"llr": round(value, 6), "lower": round(lower, 6), "upper": round(upper, 6), "decision": decision}


def score_of(scores: list[float]) -> dict:
    n = len(scores)
    if not n:
        return {"score": None, "score_ci": None, "elo": None}
    m = sum(scores) / n
    half = 1.959963984540054 * math.sqrt(sum((x - m) ** 2 for x in scores) / (n - 1) / n) if n > 1 else None
    c = min(max(m, 0.25 / n), 1 - 0.25 / n)
    return {"score": round(m, 6), "score_ci": None if half is None else [round(max(0.0, m - half), 6),
                                                                          round(min(1.0, m + half), 6)],
            "elo": round(-400 * math.log10(1 / c - 1), 1)}


def merge(out: str) -> dict:
    """The looks over the parts played in order; writes state.json, and decision.json + done once decided."""
    cfg = json.load(open(os.path.join(out, "config.json")))
    s = cfg["settings"]
    total = max_parts(s)
    scores: list[float] = []
    looks, gave_up = [], []
    games = errors = 0
    result = None
    for k in range(1, total + 1):
        state = part_state(out, k)
        if state == "open":
            break
        if state == "gave_up":
            gave_up.append(k)
        else:
            sc, gm, er = part_pairs(os.path.join(out, f"part{k}"))
            scores += sc
            games += gm
            errors += er
        lk = look(scores, s)
        looks.append({"part": k, "pairs": len(scores), "llr": lk["llr"], "decision": lk["decision"]})
        if lk["decision"] != "continue":
            result = {**lk, "why": "upper bound" if lk["decision"] == "accept" else "lower bound"}
            break
        if k == total:
            result = {**lk, "decision": "reject", "why": f"cap: {total} parts ({s['max_games']} games) played "
                                                          "without reaching a bound"}
    counted = looks[-1]["part"] if looks else 0
    last = look(scores, s)
    state = {"settings": s, "parts": total, "parts_counted": counted, "gave_up": gave_up, "pairs": len(scores),
             "games": games, "errors": errors, "counts": {format(z, ".2f"): c for z, c in sorted(counts_of(scores).items())},
             **score_of(scores), "llr": last["llr"], "lower": last["lower"], "upper": last["upper"],
             "decision": result["decision"] if result else "continue", "why": result["why"] if result else None,
             "final": result is not None, "looks": looks,
             "candidate": cfg.get("candidate", {}).get("sha256", "")[:16],
             "control": cfg.get("control", {}).get("sha256", "")[:16],
             "when": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _write(os.path.join(out, "state.json"), state)
    if result is not None and not os.path.exists(os.path.join(out, "done")):
        _write(os.path.join(out, "decision.json"), state)
        with open(os.path.join(out, "done"), "w") as f:
            f.write(state["when"] + "\n")
    return state


def _write(path: str, data: dict) -> None:
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)


def line(st: dict) -> str:
    s = st["settings"]
    ci = st.get("score_ci") or [None, None]
    rng = "" if ci[0] is None else f" [{ci[0]:.3f}, {ci[1]:.3f}]"
    return (f"sprt [{s['elo0']:g}, {s['elo1']:g}] alpha {s['alpha']:g} beta {s['beta']:g}: {st['pairs']} pairs "
            f"({st['games']} games, {st['parts_counted']} of {st['parts']} parts), candidate score "
            f"{'-' if st['score'] is None else format(st['score'], '.3f')}{rng}, LLR {st['llr']:+.3f} in "
            f"({st['lower']:+.3f}, {st['upper']:+.3f}) -> {st['decision']}" + (f" ({st['why']})" if st["why"] else "")
            + (f"; gave up parts {st['gave_up']}" if st["gave_up"] else ""))


def settings_from_env(env: dict) -> dict:
    """SPRT_* environment values (sprt_match.sh) as checked settings."""
    names = {"k": "SPRT_K", "base_ms": "SPRT_BASE_MS", "part_pairs": "SPRT_PART_PAIRS", "max_games": "SPRT_MAX_GAMES",
             "elo0": "SPRT_ELO0", "elo1": "SPRT_ELO1", "alpha": "SPRT_ALPHA", "beta": "SPRT_BETA",
             "seed_base": "SPRT_SEED_BASE", "rules": "SPRT_RULES"}
    s = {}
    for key, var in names.items():
        raw = env.get(var, "")
        if raw == "":
            s[key] = DEFAULTS[key]
            continue
        try:
            s[key] = (raw if key == "rules" else float(raw) if isinstance(DEFAULTS[key], float) else int(raw))
        except ValueError:
            raise ValueError(f"{var} must be a number, not {raw!r}")
    return check_settings(s)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("merge", "status"):
        p = sub.add_parser(name)
        p.add_argument("out")
        p.add_argument("--json", action="store_true")
    sub.add_parser("settings", help="print the SPRT_* settings of the environment as JSON")
    args = ap.parse_args(argv)
    if args.command == "settings":
        try:
            print(json.dumps(settings_from_env(dict(os.environ)), sort_keys=True))
        except ValueError as err:
            print(f"sprt: {err}", file=sys.stderr)
            return 2
        return 0
    if not os.path.exists(os.path.join(args.out, "config.json")):
        print(f"{args.out}: no config.json (sprt_match.sh writes it)", file=sys.stderr)
        return 1
    if args.command == "merge":
        st = merge(args.out)
    else:
        try:
            st = json.load(open(os.path.join(args.out, "state.json")))
        except (OSError, ValueError):
            st = merge(args.out)
    print(json.dumps(st, indent=1) if args.json else line(st))
    return 0


if __name__ == "__main__":
    sys.exit(main())
