"""Does waiting more go with playing better? One PNG (and a CSV of every plotted number) from runs' gate2 games.

Every network a run's gate2 played (it1's incumbent = iteration 0, then each itN candidate) has 400 games against
upstream-it13, the original engine, per arm. On the free arm (each side keeps its own timing) this plots:

  A  score vs the original per iteration (95% range); 0.5 is the original's own level
  B  ownWait per iteration: the share of our 2+ move streaks where our own partner was on turn on the other board
     (we chose to wait), with the original engine's ownWait in the same games as the baseline
  C  per network: ownWait against score, so a run whose waits pay should climb up and to the right
  D  per game: our score by the number of our own-wait streaks in that game, the original's the same way
     (a correlation inside one network's games, not proof that waiting causes wins)

    .venv/bin/python tools/plot_waits.py combined1=runs/full/combined1 combinedvo=runs/full/combinedvo \\
        --out runs/plots/waits.png

At most three runs (the palette's all-pairs limit). Streaks are read through cluster/league_pilot_status.py's
cache (<arm>/streaks.json).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
from importlib import util

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import move_streaks  # noqa: E402

# dataviz reference palette, light mode: categorical slots 1-3 (validated all-pairs) and the neutral reference ink
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
ORIGINAL = "#8c8a84"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
BINS = ((0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 10**6, "5+"))
OURS_PREFIX = "Wave2"


def _status_module():
    spec = util.spec_from_file_location("lps", os.path.join(ROOT, "cluster", "league_pilot_status.py"))
    m = util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def iteration_of(label: str | None) -> int | None:
    if label == "incumbent":
        return 0
    m = re.match(r"it(\d+)-candidate$", label or "")
    return int(m.group(1)) if m else None


def run_points(root: str, arm: str, lps) -> list[dict]:
    """One point per network with a merged arm: iteration, score, range, ours/original streak numbers."""
    pts = []
    for d in sorted(glob.glob(os.path.join(root, "gate2", "nets", "*"))):
        cfg = move_streaks_json(os.path.join(d, "config.json"))
        it = iteration_of(cfg.get("label"))
        summ = move_streaks_json(os.path.join(d, arm, "summary.json"))
        if it is None or not summ:
            continue
        s = lps.arm_streaks(d, arm) or {}
        o, b = s.get("ours") or {}, s.get("original") or {}
        pts.append({"iteration": it, "net": os.path.basename(d), "score": summ.get("score"),
                    "ci": summ.get("score_ci") or [None, None], "games": s.get("games"),
                    "own_wait": o.get("multi_own_wait_share"), "p2": (o.get("p_at_least") or {}).get("2"),
                    "orig_own_wait": b.get("multi_own_wait_share"), "orig_p2": (b.get("p_at_least") or {}).get("2"),
                    "dir": d})
    return sorted(pts, key=lambda p: p["iteration"])


def move_streaks_json(path: str) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def game_bins(dirs: list[str], arm: str) -> dict:
    """{"ours"|"original": [(bin label, games, mean score)]} over every game of the given net dirs' arm."""
    rows = []
    for d in dirs:
        rows += move_streaks.per_game(sorted(glob.glob(os.path.join(d, arm, "**", "game_*.jsonl"), recursive=True)))
    out = {}
    for side in ("ours", "original"):
        acc = {label: [] for _, _, label in BINS}
        for g in rows:
            name = next((n for n in g if n.startswith(OURS_PREFIX) == (side == "ours")), None)
            if name is None or g[name]["score"] is None:
                continue
            k = g[name]["own"]
            label = next(lb for lo, hi, lb in BINS if lo <= k <= hi)
            acc[label].append(g[name]["score"])
        out[side] = [(lb, len(v), sum(v) / len(v) if v else None) for lb, v in acc.items()]
    return out


def style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xlabel(xlabel, fontsize=9, color=INK_2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot(runs: dict, arm: str, out: str) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), facecolor=SURFACE)
    (a, b), (c, d) = axes
    table = []
    orig_by_it: dict[int, list[float]] = {}
    orig_bins: dict[str, list] = {}  # bin label -> [games, score sum] of the original, pooled over the runs
    labels = [lb for _, _, lb in BINS]
    for (label, pts), color in zip(runs.items(), SERIES):
        xs = [p["iteration"] for p in pts]
        ys = [p["score"] for p in pts]
        lo = [p["score"] - p["ci"][0] if p["ci"][0] is not None else 0 for p in pts]
        hi = [p["ci"][1] - p["score"] if p["ci"][1] is not None else 0 for p in pts]
        a.errorbar(xs, ys, yerr=[lo, hi], color=color, linewidth=2, marker="o", markersize=6, capsize=3,
                   elinewidth=1, label=label)
        w = [(p["iteration"], p["own_wait"]) for p in pts if p["own_wait"] is not None]
        b.plot([x for x, _ in w], [y for _, y in w], color=color, linewidth=2, marker="o", markersize=6, label=label)
        for p in pts:
            if p["orig_own_wait"] is not None:
                orig_by_it.setdefault(p["iteration"], []).append(p["orig_own_wait"])
        cw = [p for p in pts if p["own_wait"] is not None]
        c.plot([p["own_wait"] for p in cw], [p["score"] for p in cw], color=color, linewidth=1, alpha=0.5)
        c.scatter([p["own_wait"] for p in cw], [p["score"] for p in cw], color=color, s=48, zorder=3,
                  edgecolors=SURFACE, linewidths=2, label=label)
        for p in cw:
            c.annotate(f"it{p['iteration']}", (p["own_wait"], p["score"]), textcoords="offset points",
                       xytext=(6, 4), fontsize=7, color=INK_2)
        bins = game_bins([p["dir"] for p in pts], arm)
        d.plot(labels, [m for _, _, m in bins["ours"]], color=color, linewidth=2, marker="o", markersize=6,
               label=label)
        if len(runs) == 1:  # game counts: on the plot for one run, in the CSV always
            for lb, n, m in bins["ours"]:
                if m is not None:
                    d.annotate(f"{n}", (lb, m), textcoords="offset points", xytext=(0, 7), fontsize=7, color=INK_2,
                               ha="center")
        ob = bins["original"]
        for lb, n, m in ob:
            acc = orig_bins.setdefault(lb, [0, 0.0])
            acc[0] += n
            acc[1] += (m or 0) * n
        for p in pts:
            table.append({"run": label, **{k: p[k] for k in ("iteration", "net", "score", "games", "own_wait", "p2",
                                                             "orig_own_wait", "orig_p2")},
                          "ci_low": p["ci"][0], "ci_high": p["ci"][1]})
        for (lb, n, m), (_, on, om) in zip(bins["ours"], ob):
            table.append({"run": label, "game_bin_own_waits": lb, "games": n, "score": m, "orig_games": on,
                          "orig_score": om})
    d.plot(labels, [orig_bins[lb][1] / orig_bins[lb][0] if orig_bins.get(lb, [0])[0] else None for lb in labels],
           color=ORIGINAL, linewidth=1.5, linestyle="--", marker="o", markersize=4, label="original engine")
    a.axhline(0.5, color=ORIGINAL, linewidth=1.5, linestyle="--", label="original engine (even)")
    if orig_by_it:
        its = sorted(orig_by_it)
        b.plot(its, [sum(orig_by_it[i]) / len(orig_by_it[i]) for i in its], color=ORIGINAL, linewidth=1.5,
               linestyle="--", marker="o", markersize=4, label="original engine (same games)")
        allw = [x for v in orig_by_it.values() for x in v]
        c.scatter([sum(allw) / len(allw)], [0.5], color=ORIGINAL, marker="D", s=48, zorder=3, edgecolors=SURFACE,
                  linewidths=2, label="original engine")
    style(a, f"A  Score vs the original engine ({arm} arm, 95% range)", "iteration (0 = it13 start)", "score")
    style(b, "B  How often our streaks are our own choice to wait", "iteration (0 = it13 start)",
          "ownWait share of 2+ streaks")
    style(c, "C  Per network: more waiting vs higher score", "ownWait share of 2+ streaks", "score vs original")
    style(d, "D  Per game: score by own-wait streaks in that game", "own-wait streaks of 2+ in the game",
          "mean game score" + (" (n games above)" if len(runs) == 1 else ""))
    for ax in (a, b):
        ax.xaxis.get_major_locator().set_params(integer=True)
    for ax in axes.flat:
        ax.legend(fontsize=8, frameon=False, labelcolor=INK_2)
    fig.text(0.01, 0.005, "gate2 games vs upstream-it13 (the original engine), 400 per network and arm. Panel D is a "
             "correlation inside games; the per-iteration trend in A-C is the test.", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="LABEL=RUN_ROOT (or RUN_ROOT), at most 3")
    ap.add_argument("--arm", default="free", choices=("free", "equal"))
    ap.add_argument("--out", default="runs/plots/waits.png")
    args = ap.parse_args()
    if len(args.runs) > len(SERIES):
        ap.error(f"at most {len(SERIES)} runs in one figure")
    lps = _status_module()
    runs = {}
    for r in args.runs:
        label, _, root = r.partition("=") if "=" in r else (os.path.basename(r.rstrip("/")), "", r)
        runs[label] = run_points(root, args.arm, lps)
        if not runs[label]:
            print(f"{label}: no merged {args.arm} arm under {root}/gate2/nets", file=sys.stderr)
    table = plot(runs, args.arm, args.out)
    path = os.path.splitext(args.out)[0] + ".csv"
    keys = sorted({k for row in table for k in row}, key=lambda k: (k != "run", k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    print(f"wrote {args.out} and {path}")


if __name__ == "__main__":
    main()
