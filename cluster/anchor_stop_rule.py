#!/usr/bin/env python3
"""The strength plan's P4 anchor stop rules (docs/strength_plan_2026-11-28.md 3, "Stop rules") over a run's anchor
reads (cluster/launch_anchor_match.sh: RUN_ROOT/anchors/itN/<anchor>/summary.json, merged once every part finished):

  flat   FLAT (3) reads in a row, each not above the best read before it -> stop and diagnose
  drop   the newest read more than DROP (0.06, about 2 SE at 200 pairs) below the best read -> stop; the plan says
         revert to the best network, which is not automatic here (rl-loop has no "generator = itK" switch): the
         message names the iteration to restart from

    python3 cluster/anchor_stop_rule.py RUN_ROOT [--anchor upstream-it13] [--flat 3] [--drop 0.06]

Prints the reason and exits 0 when a rule fires, exits 1 otherwise (prints the reads with --verbose). The watchdog
(cluster/full_run_watchdog.sh ANCHOR_STOP=1) calls it after each pass and stops the run as at the GPU-hour cap.
Standard library only.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys


def reads(root: str, anchor: str) -> list[tuple[int, float]]:
    out = []
    for path in glob.glob(os.path.join(root, "anchors", "it*", anchor, "summary.json")):
        m = re.search(r"/it(\d+)/", path.replace(os.sep, "/"))
        try:
            score = float(json.load(open(path))["score"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if m:
            out.append((int(m.group(1)), score))
    return sorted(out)


def verdict(rows: list[tuple[int, float]], flat: int, drop: float) -> str | None:
    """The first rule that fires on the reads in iteration order, or None."""
    if not rows:
        return None
    best_it, best = rows[0]
    run = 0  # reads in a row not above the best before them
    for it, score in rows[1:]:
        if score > best:
            best_it, best, run = it, score, 0
        else:
            run += 1
    it, score = rows[-1]
    if it != best_it and score < best - drop:
        return (f"anchor drop rule: it{it} reads {score:.3f}, more than {drop:g} below the best it{best_it} "
                f"{best:.3f}: revert to it{best_it}'s network (not automatic)")
    if run >= flat:
        last = ", ".join(f"it{i} {s:.3f}" for i, s in rows[-run:])
        return f"anchor flat rule: {run} reads in a row not above the best it{best_it} {best:.3f} ({last}): diagnose"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--anchor", default="upstream-it13")
    ap.add_argument("--flat", type=int, default=3)
    ap.add_argument("--drop", type=float, default=0.06)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    rows = reads(args.root, args.anchor)
    if args.verbose:
        print("reads: " + (", ".join(f"it{i} {s:.3f}" for i, s in rows) or "none"))
    why = verdict(rows, args.flat, args.drop)
    if why:
        print(why)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
