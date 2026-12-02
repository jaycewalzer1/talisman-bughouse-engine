#!/usr/bin/env python3
"""The table of a build-check round (cluster/queue_build_checks.sh, docs/time_strength_runs.md section 12.1).

    python3 cluster/build_checks_status.py [runs/build_checks/<stamp>]   # default: the newest stamp
    python3 cluster/build_checks_status.py DIR --json                    # the same as JSON
    python3 cluster/build_checks_status.py DIR --build-id                # prints the build job id only

Reads DIR/checks.txt (the checks queued), DIR/jobs.tsv (check -> job id) and every DIR/*.result line
(STATUS<TAB>check<TAB>seconds<TAB>detail, cluster/build_check.sbatch). A check without a result line is shown with its
Slurm state (sacct, when there is one) as PENDING, RUNNING or "no result (<state>)". Extra lines (feature_<name>,
human_data) written at queue time are listed too.

--core leaves the feature_<name> lines (optional features absent from the pin) out of the verdict.
Exit: 0 every queued check passed (SKIP counts as a pass only for human_data and feature lines the user chose not
to run), 1 any FAIL (or a job that ended without a result), 2 still running or pending. cluster/queue_all_runs.sh
queues the runs only on 0. Standard library only.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.join("runs", "build_checks")
SKIP_OK = ("human_data",)


def newest(root: str = ROOT) -> str | None:
    dirs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
    return dirs[-1] if dirs else None


def read_tsv(path: str) -> dict:
    out = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 2:
                    out[parts[0]] = parts[1]
    except OSError:
        pass
    return out


def results(d: str) -> dict:
    out = {}
    for path in glob.glob(os.path.join(d, "*.result")):
        with open(path) as f:
            parts = f.readline().rstrip("\n").split("\t")
        name = os.path.basename(path)[:-len(".result")]
        if len(parts) >= 4:
            out[name] = {"status": parts[0], "seconds": parts[2], "detail": parts[3]}
        else:
            out[name] = {"status": "FAIL", "seconds": "", "detail": f"unreadable result line: {parts}"}
    return out


def slurm_state(job: str) -> str | None:
    if not job or not job.isdigit():
        return None
    try:
        out = subprocess.run(["sacct", "-n", "-X", "-j", job, "-o", "State"], capture_output=True, text=True,
                             timeout=60).stdout.split()
        if out:
            return out[0]
        out = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True, text=True,
                             timeout=60).stdout.split()
        return out[0] if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def table(d: str, core: bool = False) -> dict:
    try:
        queued = open(os.path.join(d, "checks.txt")).read().split()
    except OSError:
        queued = []
    jobs = read_tsv(os.path.join(d, "jobs.tsv"))
    res = results(d)
    rows = []
    names = queued + sorted(n for n in res if n not in queued)
    for name in names:
        job = jobs.get(name, "")
        r = res.get(name)
        if r:
            rows.append({"check": name, "job": job, **r})
            continue
        state = slurm_state(job)
        if state in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "REQUEUED", "SUSPENDED") or (state is None and job):
            status = state or "PENDING?"
            detail = "waiting" if state else "no result yet (sacct shows nothing)"
        else:
            status, detail = "FAIL", f"no result ({state or 'no job'})"
        rows.append({"check": name, "job": job, "status": status, "seconds": "", "detail": detail})
    judged = [r for r in rows if not (core and r["check"].startswith("feature_"))]
    failed = [r for r in judged if r["status"] == "FAIL" or (r["status"] == "SKIP" and r["check"] not in SKIP_OK)]
    waiting = [r for r in judged if r["status"] not in ("PASS", "SKIP", "FAIL")]
    overall = "FAIL" if failed else "RUNNING" if waiting or not rows else "PASS"
    rate = None
    sp = res.get("selfplay_bench")
    if sp and sp["status"] == "PASS":
        rate = sp["detail"].split()[0]
    return {"dir": d, "build": jobs.get("build"), "pin": _read(os.path.join(d, "pin.txt")), "rows": rows,
            "overall": overall, "selfplay_rate": rate,
            "runs": {k[:-4]: v for k, v in jobs.items() if k.endswith("_run")}}


def _read(path: str) -> str | None:
    try:
        return open(path).read().strip()
    except OSError:
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--build-id", action="store_true")
    ap.add_argument("--core", action="store_true", help="judge without the feature_<name> lines (optional features: "
                    "a run switches on only those that passed, launch_combined_run.sh EXTRA_ON)")
    args = ap.parse_args(argv)
    d = args.dir or newest()
    if not d or not os.path.isdir(d):
        print(f"no build-check folder ({args.dir or ROOT + '/*'})", file=sys.stderr)
        return 2
    t = table(d, args.core)
    code = {"PASS": 0, "FAIL": 1}.get(t["overall"], 2)
    if args.build_id:
        print(t["build"] or "")
        return 0 if t["build"] else 2
    if args.json:
        print(json.dumps(t, indent=1))
        return code
    print(f"build checks {d}: pin {t['pin']}, build job {t['build']}")
    for r in t["rows"]:
        secs = f"{int(r['seconds']) // 60}m" if str(r["seconds"]).isdigit() else ""
        print(f"  {r['check']:<24} {r['status']:<9} {secs:>5}  {r['job']:<10} {r['detail']}")
    for check, run in t["runs"].items():
        print(f"  {check} run: runs/full/{run} (python3 cluster/league_pilot_status.py runs/full/{run})")
    if t["selfplay_rate"]:
        print(f"budget: python3 cluster/gpu_budget.py --rate-per-hour-r {t['selfplay_rate']}   (real-rules rate)")
    print(f"overall: {t['overall']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
