"""The watchdog's check of jobs listed by id in RUN_ROOT/pilot_jobs.tsv (docs/custom_engine_spec_v8_exploiters.md 7.4):
an exploit run's chain waits (afterok) on the league run's build lb_<LEAGUE_RUN>; when that build fails, the exploit
run is cancelled instead of waiting forever. Against the fake Slurm, with a fake sacct that answers `-j <ids>` only.
    .venv/bin/python -m pytest tests/cluster/test_full_run_watchdog_shared_build.py -q
"""

import os
import subprocess

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FAKE = os.path.join(REPO, "tests", "cluster", "fake_slurm")
WATCHDOG = os.path.join(REPO, "cluster", "full_run_watchdog.sh")


def run(tmp, build_state, tsv=True, extra_rows="", reason=None):
    q = tmp / "q"
    q.mkdir()
    env = {**os.environ, "FAKE_SLURM_Q": str(q), "USER": os.environ.get("USER", "me")}
    env["PATH"] = f"{FAKE}:{os.environ['PATH']}"
    dummy = tmp / "job.sbatch"
    dummy.write_text("#!/bin/bash\n")
    ids = {}
    for job in ("lb_league1", "full_league1", "full_xit13a", "g2_xit13a_0123abcd_equal_p1", "full_other"):
        ids[job] = subprocess.run(["sbatch", "--parsable", "-J", job, str(dummy)], env=env, capture_output=True,
                                  text=True, check=True).stdout.strip()
    b = ids["lb_league1"]
    (q / f"{b}.state").write_text(build_state + "\n")
    if reason:
        (q / f"{ids['full_xit13a']}.reason").write_text(reason + "\n")
    sbin = tmp / "sacct_bin"
    sbin.mkdir()
    # sacct -j <ids>: one row per listed id with its state; every --name query: nothing (other names)
    (sbin / "sacct").write_text(f"""#!/bin/bash
echo "$*" >> {tmp}/sacct_calls
ids=""; while [ $# -gt 0 ]; do [ "$1" = -j ] && ids="$2"; shift; done
for i in ${{ids//,/ }}; do [ -f "{q}/$i.state" ] && echo "$i $(cat {q}/$i.name) $(cat {q}/$i.state)"; done
exit 0
""")
    (sbin / "sacct").chmod(0o755)
    env["PATH"] = f"{sbin}:{env['PATH']}"
    root = tmp / "full" / "xit13a"
    root.mkdir(parents=True)
    if tsv:
        (root / "pilot_jobs.tsv").write_text(f"build\t{b}\n{extra_rows}")
    wd = {**env, "RUN": "xit13a", "RUNS_DIR": str(tmp / "full"), "MONITOR": "0", "POLL_S": "0", "LIFE_S": "0"}
    r = subprocess.run(["bash", WATCHDOG], env=wd, capture_output=True, text=True, cwd=REPO, timeout=60)
    states = {job: (q / f"{n}.state").read_text().strip() for job, n in ids.items()}
    calls = (tmp / "sacct_calls").read_text() if (tmp / "sacct_calls").exists() else ""
    return r, (root / "watchdog.log").read_text(), states, calls, b


@pytest.mark.parametrize("state", ["FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "NODE_FAIL", "BOOT_FAIL",
                                   "CANCELLED by 12345"])
def test_a_failed_shared_build_cancels_the_exploit_run(tmp_path, state):
    r, log, states, calls, b = run(tmp_path, state)
    assert r.returncode == 0, r.stderr
    assert "a job this run waits on (pilot_jobs.tsv) failed" in log and f"{b} lb_league1 {state}" in log
    assert states["full_xit13a"] == "CANCELLED" and states["g2_xit13a_0123abcd_equal_p1"] == "CANCELLED"
    # the league run (and its build) belong to another run: left alone
    assert states["full_league1"] == "PENDING" and states["full_other"] == "PENDING"
    assert f"-j {b} " in calls


@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "COMPLETED"])
def test_a_healthy_shared_build_cancels_nothing(tmp_path, state):
    r, log, states, calls, b = run(tmp_path, state)
    assert r.returncode == 0, r.stderr
    assert "CANCEL" not in log and states["full_xit13a"] == "PENDING"
    assert f"-j {b} " in calls


def test_without_pilot_jobs_tsv_nothing_is_queried_by_id(tmp_path):
    r, log, states, calls, b = run(tmp_path, "FAILED", tsv=False)
    assert r.returncode == 0, r.stderr
    assert "CANCEL" not in log and states["full_xit13a"] == "PENDING"
    assert " -j " not in f" {calls}"


def test_think_check_rows_count_and_junk_rows_are_ignored(tmp_path):
    r, log, states, calls, b = run(tmp_path, "COMPLETED", extra_rows="think_check\t\nnote\tsomething\nbuild\tdry123\n")
    assert r.returncode == 0, r.stderr
    assert "CANCEL" not in log and f"-j {b} " in calls and "dry123" not in calls


def test_dependency_never_satisfied_cancels_whatever_the_dependency(tmp_path):
    # review finding 6: Slurm's own verdict on the chain, for a dependency the id check does not see
    r, log, states, calls, b = run(tmp_path, "COMPLETED", tsv=False, reason="DependencyNeverSatisfied")
    assert r.returncode == 0, r.stderr
    assert "the chain can never start (DependencyNeverSatisfied)" in log
    assert states["full_xit13a"] == "CANCELLED" and states["full_league1"] == "PENDING"
