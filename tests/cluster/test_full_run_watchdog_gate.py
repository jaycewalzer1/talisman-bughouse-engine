"""The watchdog's gate rule: the last finished iteration under 0.40 against it13 cancels the run. Without gate2, or
with gate2 under the default sum rule or an exploiter gate, it reads results.tsv vs_it13 (the 100 ms gate) as before;
an iteration whose gate2 decision (stages/gate2.done) was taken under equal_first or sprt and whose candidate has an
equal arm is read at that arm's score. Against the fake Slurm (tests/cluster/fake_slurm).
    .venv/bin/python -m pytest tests/cluster/test_full_run_watchdog_gate.py -q
"""

import json
import os
import subprocess

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FAKE = os.path.join(REPO, "tests", "cluster", "fake_slurm")
WATCHDOG = os.path.join(REPO, "cluster", "full_run_watchdog.sh")
HEADER = "iteration\tgames\tpositions\tflag_games\trepeat_records\tarrival_labels\tvs_generator\tvs_it13\telo_vs_it13\tpromoted"


def run(tmp, rows, gate2=None, rule="equal_first", **extra):
    """rows: (iteration, vs_it13) for results.tsv ("" = no value); gate2: {iteration: equal arm score (a gate2.done
    under `rule`), or a raw gate2.done dict}. Returns (watchdog.log, state of full_<RUN>)."""
    q = tmp / "q"
    q.mkdir(parents=True)
    env = {**os.environ, "FAKE_SLURM_Q": str(q), "USER": os.environ.get("USER", "me")}
    env["PATH"] = f"{FAKE}:{os.environ['PATH']}"
    dummy = tmp / "job.sbatch"
    dummy.write_text("#!/bin/bash\n")
    job = subprocess.run(["sbatch", "--parsable", "-J", "full_g1", str(dummy)], env=env, capture_output=True,
                         text=True, check=True).stdout.strip()
    root = tmp / "full" / "g1"
    root.mkdir(parents=True)
    lines = [HEADER] + [f"{it}\t200\t1000\t0\t0\t0\t0.5\t{s}\t0\tFalse" for it, s in rows]
    (root / "results.tsv").write_text("\n".join(lines) + "\n")
    for it, g in (gate2 or {}).items():
        st = root / "runs" / it / "stages"
        st.mkdir(parents=True)
        done = g if isinstance(g, dict) else {"candidate": {"sha16": "0123456789abcdef", "equal": {"score": g},
                                                            "free": {"score": 0.6}}, "promoted": False,
                                              "settings": {"rule": rule}}
        (st / "gate2.done").write_text(json.dumps(done))
    wd = {**env, "RUN": "g1", "RUNS_DIR": str(tmp / "full"), "MONITOR": "0", "POLL_S": "0", "LIFE_S": "0", **extra}
    r = subprocess.run(["bash", WATCHDOG], env=wd, capture_output=True, text=True, cwd=REPO, timeout=60)
    assert r.returncode == 0, r.stderr
    return (root / "watchdog.log").read_text(), (q / f"{job}.state").read_text().strip()


def test_without_gate2_the_100ms_score_decides_as_before(tmp_path):
    log, state = run(tmp_path, [("rl-it1", "0.47"), ("rl-it2", "0.38")])
    assert state == "CANCELLED"
    assert "last iteration under 0.40 vs it13: rl-it2\t200\t1000\t0\t0\t0\t0.5\t0.38\t0\tFalse" in log


@pytest.mark.parametrize("score", ["0.40", "0.52"])
def test_without_gate2_a_passing_100ms_score_cancels_nothing(tmp_path, score):
    log, state = run(tmp_path, [("rl-it1", "0.30"), ("rl-it2", score)])
    assert state == "PENDING" and "CANCEL" not in log


def test_the_gate2_equal_arm_overrides_a_passing_100ms_score(tmp_path):
    log, state = run(tmp_path, [("rl-it1", "0.50"), ("rl-it2", "0.55")], gate2={"rl-it2": 0.31})
    assert state == "CANCELLED"
    assert "rl-it2 gate2 equal arm under 0.40 vs the gate2 pool: 0.310 (100 ms vs_it13 0.55)" in log


def test_a_passing_gate2_equal_arm_overrides_a_failing_100ms_score(tmp_path):
    log, state = run(tmp_path, [("rl-it1", "0.50"), ("rl-it2", "0.35")], gate2={"rl-it2": 0.46})
    assert state == "PENDING" and "CANCEL" not in log


def test_gate2_counts_without_a_100ms_score(tmp_path):
    # e.g. an exploit run whose fixed match is match_floor: results.tsv has no vs_it13
    log, state = run(tmp_path, [("rl-it1", ""), ("rl-it2", "")], gate2={"rl-it2": 0.22})
    assert state == "CANCELLED" and "rl-it2 gate2 equal arm under 0.40 vs the gate2 pool: 0.220 (100 ms vs_it13 n/a)" in log
    log, state = run(tmp_path / "b", [("rl-it1", ""), ("rl-it2", "")])
    assert state == "PENDING" and "CANCEL" not in log


def test_the_last_scored_iteration_decides_and_gate2_without_equal_falls_back(tmp_path):
    # rl-it2's gate2 has only a fairy arm: the 100 ms score of rl-it2 decides
    fairy_only = {"candidate": {"sha16": "0123456789abcdef", "equal": None, "fairy": {"score": 0.1}},
                  "settings": {"rule": "sprt"}}
    log, state = run(tmp_path, [("rl-it1", "0.50"), ("rl-it2", "0.33")], gate2={"rl-it1": 0.20, "rl-it2": fairy_only})
    assert state == "CANCELLED" and "last iteration under 0.40 vs it13: rl-it2" in log
    # an older iteration's failing gate2 does not count once a later iteration passes
    log, state = run(tmp_path / "b", [("rl-it1", "0.50"), ("rl-it2", "0.50")], gate2={"rl-it1": 0.20})
    assert state == "PENDING" and "CANCEL" not in log
    # a broken gate2.done is ignored (the 100 ms score decides)
    log, state = run(tmp_path / "c", [("rl-it1", "0.50")], gate2={"rl-it1": {"candidate": "junk"}})
    assert state == "PENDING" and "CANCEL" not in log


@pytest.mark.parametrize("settings", [{}, {"rule": "sum"}, {"rule": "sprt", "exploit": "it13"},
                                      {"exploit": "fairy"}])
def test_sum_and_exploit_gate2_runs_read_vs_it13_as_before(tmp_path, settings):
    """Review 2026-11-28: the equal-arm reading changed the cancel rule of every --gate2 run (league1 under sum, the v3
    exploit arms xit13a / xfairya) without a flag. Only gate2.done settings with rule equal_first or sprt (a run
    launched with --gate2-rule) are read at the equal arm."""
    done = {"candidate": {"sha16": "0123456789abcdef", "equal": {"score": 0.31}, "free": {"score": 0.6}},
            "promoted": False, "settings": settings}
    log, state = run(tmp_path, [("rl-it1", "0.50"), ("rl-it2", "0.55")], gate2={"rl-it2": done})
    assert state == "PENDING" and "CANCEL" not in log
    # an exploit arm without vs_it13 (match_floor): no gate-cancel, as before a8881bc
    log, state = run(tmp_path / "b", [("rl-it1", ""), ("rl-it2", "")], gate2={"rl-it2": done})
    assert state == "PENDING" and "CANCEL" not in log
    log, state = run(tmp_path / "c", [("rl-it1", "0.50"), ("rl-it2", "0.35")], gate2={"rl-it2": done})
    assert state == "CANCELLED" and "last iteration under 0.40 vs it13: rl-it2" in log


def test_a_time_first_gate_is_read_at_its_equal_arm_too(tmp_path):
    # time_first (docs/time_strength_runs.md): the free arm decides, the equal arm must not drop, so the watchdog's
    # 0.40 floor reads the equal arm as under equal_first.
    log, state = run(tmp_path, [("rl-it1", "0.55")], gate2={"rl-it1": 0.35}, rule="time_first")
    assert state == "CANCELLED" and "rl-it1 gate2 equal arm under 0.40 vs the gate2 pool: 0.350" in log


def gate2_done(equal, incumbent=None, rule="equal_first"):
    done = {"candidate": {"sha16": "0123456789abcdef", "equal": {"score": equal}, "free": {"score": 0.6}},
            "promoted": False, "settings": {"rule": rule}}
    if incumbent is not None:
        done["incumbent"] = {"sha16": "fedcba9876543210", "equal": {"score": incumbent}}
    return done


def test_equal_floor_relative_is_measured_from_the_run_start(tmp_path):
    """audit 2026-11-29: under real rules our widened it13 may itself score near 0.30 against stock it13, so the
    absolute 0.40 floor would cancel a run at it1 even when it improves. EQUAL_FLOOR=relative: min(0.40, start -
    0.10), the start being rl-it1's incumbent equal score."""
    rows = [("rl-it1", ""), ("rl-it2", "")]
    # default: 0.33 under 0.40 cancels, as before
    log, state = run(tmp_path, rows, gate2={"rl-it1": gate2_done(0.33, 0.30), "rl-it2": gate2_done(0.33)})
    assert state == "CANCELLED" and "rl-it2 gate2 equal arm under 0.40 vs the gate2 pool: 0.330" in log
    # relative: start 0.30 -> floor 0.20; 0.33 passes, 0.18 cancels
    log, state = run(tmp_path / "b", rows, gate2={"rl-it1": gate2_done(0.33, 0.30), "rl-it2": gate2_done(0.33)},
                     EQUAL_FLOOR="relative")
    assert state == "PENDING" and "CANCEL" not in log
    log, state = run(tmp_path / "c", rows, gate2={"rl-it1": gate2_done(0.33, 0.30), "rl-it2": gate2_done(0.18)},
                     EQUAL_FLOOR="relative")
    assert state == "CANCELLED"
    assert "rl-it2 gate2 equal arm under 0.200 (start 0.300 - 0.10) vs the gate2 pool: 0.180" in log
    # relative:M; a start above 0.50 keeps the 0.40 floor; no incumbent score keeps 0.40
    log, state = run(tmp_path / "d", rows, gate2={"rl-it1": gate2_done(0.33, 0.30), "rl-it2": gate2_done(0.27)},
                     EQUAL_FLOOR="relative:0.02")
    assert state == "CANCELLED" and "under 0.280 (start 0.300 - 0.02)" in log
    log, state = run(tmp_path / "e", rows, gate2={"rl-it1": gate2_done(0.45, 0.55), "rl-it2": gate2_done(0.39)},
                     EQUAL_FLOOR="relative")
    assert state == "CANCELLED" and "under 0.40 vs the gate2 pool: 0.390" in log
    log, state = run(tmp_path / "f", rows, gate2={"rl-it1": gate2_done(0.39)}, EQUAL_FLOOR="relative")
    assert state == "CANCELLED" and "under 0.40 vs the gate2 pool: 0.390" in log
