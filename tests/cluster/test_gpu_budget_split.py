"""cluster/gpu_budget.py --split (docs/custom_engine_spec_v8_exploiters.md 7.3): exploiter caps, the rest for self-play,
iterations bought, --fairy-stop, measured costs; without --split the output is the old one (fake pace-quota/sshare).
    .venv/bin/python -m pytest tests/cluster/test_gpu_budget_split.py -q
"""

import json
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUDGET = os.path.join(REPO, "cluster", "gpu_budget.py")
sys.path.insert(0, os.path.join(REPO, "cluster"))
import gpu_budget  # noqa: E402


def fake_account(tmp):
    d = tmp / "bin"
    d.mkdir()
    (d / "pace-quota").write_text("#!/bin/bash\necho 'Account Balance Reserved Available'\n"
                                  "echo 'paceship-bughouse 1,000.00 111.57 888.43'\n")
    (d / "sshare").write_text("#!/bin/bash\necho 'paceship-bughouse|me|cpu=1,gres/gpu=60000'\n")
    for f in d.iterdir():
        f.chmod(0o755)
    return {**os.environ, "PATH": f"{d}:{os.environ['PATH']}"}


def run(args, cwd, env=None, script=BUDGET):
    return subprocess.run([sys.executable, script, *args], cwd=cwd, env=env or os.environ, capture_output=True,
                          text=True)


def test_split_numbers_of_the_spec():
    out = gpu_budget.split(6756, {"it13": 1200, "fairy": 300}, 30, dict(gpu_budget.DEFAULT_COSTS), False)
    a = out["arms"]
    assert (a["it13"]["cap"], a["fairy"]["cap"], a["league"]["cap"]) == (1200, 300, 5226)
    assert (a["it13"]["iterations"], a["fairy"]["iterations"], a["league"]["iterations"]) == (70, 15, 174)
    assert out["assigned"] == 6726 and out["assigned"] + 30 == 6756  # the reserve is never assigned


def test_fairy_stop_moves_fairy_to_the_rest():
    out = gpu_budget.split(6606, {"it13": 1200, "fairy": 300}, 30, dict(gpu_budget.DEFAULT_COSTS), True)
    a = out["arms"]
    assert a["fairy"] == {"cap": 0, "cost_per_iteration": 19.0, "iterations": 0}
    assert a["league"]["cap"] == 6606 - 1200 - 30 and out["fairy_moved_to_league"] == 300


def test_too_little_is_refused():
    with pytest.raises(SystemExit, match="needs 1530"):
        gpu_budget.split(1000, {"it13": 1200, "fairy": 300}, 30, dict(gpu_budget.DEFAULT_COSTS), False)


def test_cli_text_json_and_costs(tmp_path):
    r = run(["--split", "it13=1200,fairy=300,reserve=30", "--spendable", "6756"], tmp_path)
    assert r.returncode == 0, r.stderr
    assert "exploit-it13             cap   1200 GPU-h -> 70 iterations at 17" in r.stdout
    assert "self-play/league (rest)  cap   5226 GPU-h -> 174 iterations at 30" in r.stdout
    assert "assigned: 6726 of 6756 (reserve 30 kept)" in r.stdout
    assert ("CONFIRM=1 XIT13_SCALE_HOURS=1200 XFAIRY_SCALE_HOURS=300 LEAGUE_SCALE_HOURS=5226 "
            "bash cluster/launch_exploit_scale.sh") in r.stdout
    pilot = tmp_path / "pilot.json"
    pilot.write_text(json.dumps({"arms": [{"arm": "it13", "per_iteration_gpu_hours": 20.0},
                                          {"arm": "fairy", "per_iteration_gpu_hours": None},
                                          {"arm": "league", "per_iteration_gpu_hours": 35.5}]}))
    r = run(["--split", "it13=1200,fairy=300", "--spendable", "6600", "--costs-from", str(pilot),
             "--costs", "fairy=25", "--fairy-stop", "--json"], tmp_path)
    assert r.returncode == 0, r.stderr
    s = json.loads(r.stdout)
    assert s["arms"]["it13"] == {"cap": 1200, "cost_per_iteration": 20.0, "iterations": 60}
    assert s["arms"]["fairy"]["cost_per_iteration"] == 25.0 and s["arms"]["fairy"]["cap"] == 0
    assert s["arms"]["league"]["cap"] == 5370 and s["arms"]["league"]["cost_per_iteration"] == 35.5
    assert "FAIRY_STOP=1" in s["launch"][0]
    assert not (tmp_path / "runs").exists()  # --spendable: the account is not read, no snapshot


def test_cli_measured_spendable_from_the_account(tmp_path):
    env = fake_account(tmp_path)
    r = run(["--split", "it13=1200,fairy=300,reserve=30", "--rate", "0.1315"], tmp_path, env)
    assert r.returncode == 0, r.stderr
    assert "spendable: 6756 GPU-hours ($888.43 available at the ASSUMED $0.1315/GPU-h" in r.stdout
    assert "cap   5226 GPU-h" in r.stdout


@pytest.mark.parametrize("args, message", [
    (["--split", "it13=1200,chess=3"], "unknown names"),
    (["--split", "it13"], "is not name=number"),
    (["--split", "it13=1200", "--costs", "go=1"], "unknown arms"),
    (["--fairy-stop"], "need --split"),
    (["--spendable", "10"], "--spendable needs --split"),
])
def test_bad_options(tmp_path, args, message):
    r = run(args, tmp_path)
    assert r.returncode != 0 and message in r.stderr


def test_without_split_the_output_is_unchanged(tmp_path):
    """spec v8 0: the old call prints what gpu_budget.py printed at f10cbc7 (same fake account, fresh snapshot dir)."""
    old = tmp_path / "gpu_budget_f10cbc7.py"
    old.write_text(subprocess.run(["git", "-C", REPO, "show", "f10cbc7:cluster/gpu_budget.py"], capture_output=True,
                                  text=True, check=True).stdout)
    env = fake_account(tmp_path)
    for args in ([], ["--share", "1.0", "--run", "final1"]):
        a, b = tmp_path / "a", tmp_path / "b"
        for d in (a, b):
            d.mkdir(exist_ok=True)
        want = run(args, a, env, str(old))
        got = run(args, b, env)
        assert want.returncode == 0 and (got.stdout, got.returncode) == (want.stdout, want.returncode)
        assert "next run:" in got.stdout
