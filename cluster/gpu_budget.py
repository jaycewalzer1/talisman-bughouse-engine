#!/usr/bin/env python3
"""What the PACE account can still afford, in GPU-hours, and what to give the next run.

    .venv/bin/python cluster/gpu_budget.py                      # the budget and a plan for half of what is left
    .venv/bin/python cluster/gpu_budget.py --share 1.0 --run final1   # the final run: everything but the reserve

The account (paceship-bughouse) is charged in dollars: `pace-quota` shows its balance, `sshare` its GPU-minutes used.
The dollar rate of an RTX 6000 GPU-hour is measured, not assumed: every call appends a snapshot (balance, GPU-minutes)
to runs/budget/snapshots.tsv, and the rate is the balance drop over the GPU-hours used between the oldest and newest
snapshots once 20 or more GPU-hours lie between them. Until then it uses --rate (default 0.1491 $/GPU-h, PACE's
published 2022 internal RTX 6000 rate, https://pace.gatech.edu/rate-study) and says so.

The plan keeps --reserve GPU-hours back (the final 200-game round robin of three engines, cluster/launch_final_match.sh:
3 pairs x 200 games x ~1.6 min a game at 120 s, about 20 GPU-h, plus slack), gives --share of the rest to the next
run, and prints the launch line (cluster/launch_full_run.sh with WORKERS and GPU_HOURS), with the iterations that cap
buys at the measured self-play rate R (games per GPU-hour, cluster/wave2_selfplay_bench.py) plus about 3 GPU-hours per
iteration for validation, training and the gate.

Exploiter split (docs/custom_engine_spec_v8_exploiters.md 7.3; default off, the output above is unchanged without it):

    .venv/bin/python cluster/gpu_budget.py --split it13=1200,fairy=300,reserve=30 [--costs it13=17,fairy=19,league=30]
        [--fairy-stop] [--costs-from pilot.json] [--spendable N] [--json]

prints, from the spendable GPU-hours (the account's available dollars over the rate, as above, before any reserve;
--spendable N gives them instead, e.g. off-cluster), each exploiter arm's cap, the rest for self-play/league
(spendable - it13 - fairy - reserve), the iterations each cap buys at the per-iteration costs (GPU-h per iteration;
defaults = the spec's section 8 estimates; --costs-from takes the measured ones from `cluster/pilot_status.py --json`),
and the launch lines. --fairy-stop (the it13 baseline's lower 95% bound vs Fairy >= 0.97: the Fairy arm stops) moves
Fairy's hours to the rest. The reserve is never assigned to an arm.
"""

import argparse
import csv
import json
import datetime as dt
import math
import os
import re
import subprocess
import sys

ACCOUNT = "paceship-bughouse"
SNAPSHOTS = "runs/budget/snapshots.tsv"
FIELDS = ["time", "balance", "reserved", "available", "gpu_minutes"]


def balance():
    """(balance, reserved, available) in dollars from pace-quota's account table."""
    out = subprocess.run(["pace-quota"], capture_output=True, text=True, timeout=120).stdout
    out = re.sub(r"\x1b\[[0-9;]*m", "", out)
    for line in out.splitlines():
        parts = line.split()
        if parts and parts[0] == ACCOUNT and len(parts) >= 4:
            return tuple(float(p.replace(",", "")) for p in parts[1:4])
    sys.exit(f"pace-quota shows no {ACCOUNT} balance")


def gpu_minutes():
    out = subprocess.run(["sshare", "-A", ACCOUNT, "-l", "-P", "-n", "-o", "Account,User,GrpTRESRaw%400"],
                         capture_output=True, text=True, timeout=120).stdout
    for line in out.splitlines():
        m = re.search(r"gres/gpu=(\d+)", line)
        if m:
            return int(m.group(1))
    sys.exit(f"sshare shows no GPU usage for {ACCOUNT}")


def snapshots(path, new):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    rows = []
    if os.path.isfile(path):
        with open(path) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    rows.append(new)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return rows


def measured_rate(rows, min_gpu_hours=20.0):
    """$ per GPU-hour from the oldest and newest snapshots, or None while too little lies between them. The balance
    (not available) is compared: a running job's reservation is not a charge yet."""
    if len(rows) < 2:
        return None
    a, b = rows[0], rows[-1]
    hours = (int(b["gpu_minutes"]) - int(a["gpu_minutes"])) / 60
    spent = float(a["balance"]) - float(b["balance"])
    if hours < min_gpu_hours or spent <= 0:
        return None
    return spent / hours, hours


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--share", type=float, default=0.5, help="share of the budget after the reserve for the next run")
    ap.add_argument("--reserve", type=float, default=30.0, help="GPU-hours kept for the final match (default 30)")
    ap.add_argument("--rate", type=float, default=0.1491, help="$ per GPU-hour until a rate is measured")
    ap.add_argument("--rate-per-hour-r", type=float, default=726.0,
                    help="self-play games per GPU-hour (hybrid narrow bench, round r4)")
    ap.add_argument("--games", type=int, default=20000, help="self-play games per iteration in the plan")
    ap.add_argument("--workers", type=int, default=7, help="self-play workers in the plan")
    ap.add_argument("--run", default="par1", help="run name in the printed launch line")
    ap.add_argument("--config", default="hybrid")
    ap.add_argument("--split", help="exploiter split, e.g. it13=1200,fairy=300,reserve=30 (spec v8 7.3)")
    ap.add_argument("--costs", default=None, help="GPU-h per iteration per arm (--split; default "
                    "it13=17,fairy=19,league=30)")
    ap.add_argument("--costs-from", default=None, help="cluster/pilot_status.py --json output: measured costs")
    ap.add_argument("--fairy-stop", action="store_true", help="the Fairy arm stops: its hours go to the rest")
    ap.add_argument("--spendable", type=float, default=None, help="GPU-hours to split instead of the measured ones")
    ap.add_argument("--json", action="store_true", help="--split: print the split as JSON")
    args = ap.parse_args()
    if args.split is None:
        for opt in ("costs", "costs_from", "spendable"):
            if getattr(args, opt) is not None:
                ap.error(f"--{opt.replace('_', '-')} needs --split")
        if args.fairy_stop or args.json:
            ap.error("--fairy-stop and --json need --split")
    else:
        return split_main(args, ap)

    bal, reserved, available = balance()
    used = gpu_minutes()
    rows = snapshots(SNAPSHOTS, {"time": dt.datetime.now().isoformat(timespec="seconds"), "balance": bal,
                                 "reserved": reserved, "available": available, "gpu_minutes": used})
    m = measured_rate(rows)
    if m:
        rate, over = m
        how = f"measured over {over:.0f} GPU-h between {rows[0]['time']} and {rows[-1]['time']}"
    else:
        rate, how = args.rate, f"ASSUMED (--rate; PACE 2022 rate study) until {SNAPSHOTS} spans 20+ GPU-h"
    left = available / rate
    spendable = max(0.0, left - args.reserve)
    cap = math.floor(spendable * args.share)
    per_iter = args.games / args.rate_per_hour_r + 3.0
    iters = max(1, int(cap // per_iter))
    gpus = args.workers + 1
    wall = per_iter / gpus + 3.0  # self-play spread over the GPUs, then training and the gate on the main job
    print(f"account {ACCOUNT}: balance ${bal:.2f}, reserved ${reserved:.2f}, available ${available:.2f}")
    print(f"GPU-hours used so far: {used / 60:.0f}")
    print(f"rate: ${rate:.4f} per GPU-hour ({how})")
    print(f"left: {left:.0f} GPU-hours; reserve {args.reserve:.0f} for the final match; {spendable:.0f} to spend")
    print(f"next run: {args.share:.0%} of that = {cap} GPU-hours")
    print(f"  at R = {args.rate_per_hour_r:.0f} games/GPU-h and {args.games} games per iteration: about "
          f"{per_iter:.1f} GPU-h per iteration -> {iters} iterations, about {iters * wall / 24:.1f} days on "
          f"{gpus} GPUs (if the queue gives them)")
    print(f"launch on PACE:\n  RUN={args.run} CONFIG={args.config} WIDE=0 WORKERS={args.workers} "
          f"GAMES_PER_ITER={args.games} ITERS={iters} CHAIN={math.ceil(iters / 2) + 1} GPU_HOURS={cap} "
          f"bash cluster/launch_full_run.sh")


DEFAULT_COSTS = {"it13": 17.0, "fairy": 19.0, "league": 30.0}
SPLIT_ARMS = ("it13", "fairy")


def parse_pairs(text: str, what: str) -> dict:
    out = {}
    for item in filter(None, (t.strip() for t in text.split(","))):
        key, sep, value = item.partition("=")
        try:
            if not sep:
                raise ValueError
            out[key.strip()] = float(value)
        except ValueError:
            raise SystemExit(f"{what}: '{item}' is not name=number")
        if out[key.strip()] < 0:
            raise SystemExit(f"{what}: {key} is negative")
    return out


def measured_costs(path: str) -> dict:
    """GPU-h per finished iteration per arm from cluster/pilot_status.py --json (arms with a measured value only)."""
    with open(path) as f:
        data = json.load(f)
    out = {}
    for arm in data.get("arms", []):
        cost = arm.get("per_iteration_gpu_hours")
        if arm.get("arm") in DEFAULT_COSTS and cost:
            out[arm["arm"]] = float(cost)
    return out


def split(spendable: float, caps: dict, reserve: float, costs: dict, fairy_stop: bool) -> dict:
    """The split of spec v8 7.3: arm caps, the rest for self-play/league, iterations bought. Pure (tested)."""
    caps = {a: float(caps.get(a, 0.0)) for a in SPLIT_ARMS}
    moved = 0.0
    if fairy_stop:
        moved, caps["fairy"] = caps["fairy"], 0.0
    rest = spendable - sum(caps.values()) - reserve
    if rest < 0:
        raise SystemExit(f"the split needs {sum(caps.values()) + reserve:.0f} GPU-hours; only {spendable:.0f} spendable")
    arms = {}
    for arm, cap in (*caps.items(), ("league", rest)):
        cost = costs[arm]
        arms[arm] = {"cap": math.floor(cap), "cost_per_iteration": cost,
                     "iterations": int(cap // cost) if cost > 0 else 0}
    return {"spendable": round(spendable, 1), "reserve": reserve, "fairy_stop": fairy_stop,
            "fairy_moved_to_league": moved, "arms": arms,
            "assigned": sum(a["cap"] for a in arms.values())}


def split_main(args, ap) -> None:
    parts = parse_pairs(args.split, "--split")
    unknown = set(parts) - {"it13", "fairy", "reserve"}
    if unknown:
        ap.error(f"--split: unknown names {sorted(unknown)} (it13, fairy, reserve)")
    reserve = parts.pop("reserve", 30.0)
    costs = dict(DEFAULT_COSTS)
    source = "spec v8 section 8 estimates"
    if args.costs_from:
        measured = measured_costs(args.costs_from)
        costs.update(measured)
        if measured:
            source = f"measured in {args.costs_from} for {', '.join(sorted(measured))}, else estimates"
    if args.costs:
        given = parse_pairs(args.costs, "--costs")
        bad = set(given) - set(DEFAULT_COSTS)
        if bad:
            ap.error(f"--costs: unknown arms {sorted(bad)} (it13, fairy, league)")
        costs.update(given)
        source = "--costs" + (f" and {source}" if args.costs_from else "")
    if args.spendable is not None:
        spendable, how = args.spendable, "given (--spendable)"
    else:
        bal, reserved, available = balance()
        used = gpu_minutes()
        rows = snapshots(SNAPSHOTS, {"time": dt.datetime.now().isoformat(timespec="seconds"), "balance": bal,
                                     "reserved": reserved, "available": available, "gpu_minutes": used})
        m = measured_rate(rows)
        rate, how = (m[0], f"at the measured ${m[0]:.4f}/GPU-h") if m else (
            args.rate, f"at the ASSUMED ${args.rate:.4f}/GPU-h (--rate) until {SNAPSHOTS} spans 20+ GPU-h")
        spendable = available / rate
        how = f"${available:.2f} available {how}"
    out = split(spendable, parts, reserve, costs, args.fairy_stop)
    out["how"] = how
    out["costs_source"] = source
    a = out["arms"]
    lines = [
        f"CONFIRM=1 XIT13_SCALE_HOURS={a['it13']['cap']} XFAIRY_SCALE_HOURS={a['fairy']['cap']} "
        f"LEAGUE_SCALE_HOURS={a['league']['cap']}{' FAIRY_STOP=1' if args.fairy_stop else ''} "
        f"bash cluster/launch_exploit_scale.sh"]
    out["launch"] = lines
    if args.json:
        print(json.dumps(out, indent=1))
        return
    print(f"spendable: {spendable:.0f} GPU-hours ({how})")
    print(f"reserve: {reserve:.0f} (final match; never assigned)")
    print(f"costs per iteration ({source}): " + ", ".join(f"{k} {v:g}" for k, v in costs.items()))
    for arm, label in (("it13", "exploit-it13"), ("fairy", "exploit-Fairy"), ("league", "self-play/league (rest)")):
        x = a[arm]
        print(f"  {label:<24} cap {x['cap']:>6} GPU-h -> {x['iterations']} iterations at {x['cost_per_iteration']:g}")
    if args.fairy_stop:
        print(f"  Fairy stop rule: its {out['fairy_moved_to_league']:.0f} GPU-h moved to self-play/league")
    print(f"assigned: {out['assigned']} of {spendable:.0f} (reserve {reserve:.0f} kept)")
    print("launch on PACE (prints only without CONFIRM=1):\n  " + "\n  ".join(lines))


if __name__ == "__main__":
    main()
