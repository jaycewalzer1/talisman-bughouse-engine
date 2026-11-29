"""The gate rule (fork rl-loop --gate2-rule: sum, equal_first, sprt) in cluster/league_pilot_status.py and
cluster/pilot_status.py, on hand-built run folders. Nothing runs on PACE.
    .venv/bin/python -m pytest tests/cluster/test_gate_rule_status.py -q
"""

import hashlib
import json
import os
import subprocess
import sys
from importlib import util

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEAGUE_STATUS = os.path.join(REPO, "cluster", "league_pilot_status.py")
PILOT_STATUS = os.path.join(REPO, "cluster", "pilot_status.py")
W2 = os.path.join(REPO, "third_party", "wave2-hivemind")
W2PY = os.path.join(W2, ".venv", "bin", "python")
IT13 = "f4ac25e32a993776" + "0" * 48
CAND = hashlib.sha256(b"candidate").hexdigest()[:16]
HEADER = "part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids\n"


def load():
    spec = util.spec_from_file_location("lps_rule", LEAGUE_STATUS)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def league_run(base, extra="--hybrid --pace --league --gate2", gate=None):
    root = base / "league1"
    write(root / "launch_settings.txt", f"config custom  wave2_extra {extra}  iters 2  engine abc  gpu_hours 75")
    it = root / "runs" / "rl-it1"
    st = it / "stages"
    write(st / "generator", IT13 + "\n")
    write(it / "models" / "C.onnx", "candidate")
    write(st / "iteration.done", {})
    if gate is not None:
        write(st / "gate2.done", gate)
    return root


def run(script, *argv):
    env = {**os.environ, "PATH": "/usr/bin:/bin"}  # no sacct
    return subprocess.run([sys.executable, script, *argv], env=env, capture_output=True, text=True, check=True)


def test_rule_flags_from_the_run():
    lps = load()
    assert lps.rule_flags({"wave2_extra": "--gate2 --gate2-min-pairs 75"}) == []
    assert lps.rule_flags({"wave2_extra": "--gate2 --gate2-rule sum --gate2-min-gain 0.1"}) == []
    assert lps.rule_flags({"wave2_extra": "--gate2 --gate2-rule equal_first --gate2-min-gain 0.01 "
                                          "--gate2-promote-z 1.645"}) == \
        ["--rule", "equal_first", "--min-gain", "0.01", "--promote-z", "1.645"]
    sprt = {"wave2_extra": "--exploit it13 --gate2 --gate2-rule sprt --gate2-sprt-elo1 20 --gate2-min-gain 0.3"}
    assert lps.rule_flags(sprt, exploit=True) == ["--rule", "sprt", "--elo1", "20"]
    assert lps.rule_name(sprt) == "sprt" and lps.rule_name({}) == "sum"



def test_rule_flags_read_the_equals_form():
    # Review 2026-11-28: '--gate2-rule=sprt' (argparse takes it) read as sum.
    lps = load()
    st = {"wave2_extra": "--gate2 --gate2-rule=equal_first --gate2-min-gain=0.01"}
    assert lps.rule_name(st) == "equal_first"
    assert lps.rule_flags(st) == ["--rule", "equal_first", "--min-gain", "0.01"]
    sprt = {"wave2_extra": "--gate2 --gate2-rule=sprt --gate2-sprt-elo1=20"}
    assert lps.rule_flags(sprt, exploit=True) == ["--rule", "sprt", "--elo1", "20"]
    assert lps.rule_name({"wave2_extra": "--gate2 --gate2-rule"}) == "sum"

def test_fmt_rule_of_each_rule():
    lps = load()
    assert lps.fmt_rule({"name": "sum", "d_sum": 0.004}) == "rule sum: d_equal + d_free 0.004 >= 0"
    assert lps.fmt_rule({"name": "sum"}) == "rule sum"
    first = lps.fmt_rule({"name": "equal_first", "min_gain": 0.0, "promote_z": 0.0, "equal_d_low": -0.015,
                          "equal_gain": False, "free": "compared"})
    assert first == "rule equal_first: equal d - 0 SE -0.015 vs least gain 0.000 -> no gain; free compared"
    test = lps.fmt_rule({"name": "sprt", "elo0": 0.0, "elo1": 10.0, "alpha": 0.05, "beta": 0.05, "llr": 1.2,
                         "lower": -2.944, "upper": 2.944, "pairs": 200, "decision": "continue",
                         "missing": ["incumbent"]})
    assert test == ("rule sprt [0.000, 10.000] alpha 0.050 beta 0.050: LLR 1.200 in (-2.944, 2.944) over 200 pairs "
                    "-> continue; no pairs: incumbent")
    assert lps.fmt_rule({"name": "sum", "exploit": True, "promote_z": 1.645, "d_low": 0.01, "min_gain": 0.0,
                         "significant": True}).startswith("rule sum (exploiter gate): d - 1.645 SE 0.010")


def test_a_final_sum_gate_shows_its_d_sum(tmp_path):
    root = league_run(tmp_path, gate={"promoted": True, "reason": "promoted: d sum +0.004",
                                      "arms": {"equal": {"pairs": 200, "d": -0.015, "se": 0.031, "drop": False},
                                               "free": {"pairs": 200, "d": 0.019, "se": 0.009, "drop": False}}})
    s = json.loads(run(LEAGUE_STATUS, str(root), "--json").stdout)
    assert s["gate_rule"] == "sum"
    assert s["iterations"][0]["gate2"]["rule"] == {"name": "sum", "d_sum": 0.004}
    text = run(LEAGUE_STATUS, str(root)).stdout
    assert "  gate2 rule sum: d_equal + d_free 0.004 >= 0" in text


def test_a_final_equal_first_gate_shows_its_numbers(tmp_path):
    rule = {"name": "equal_first", "min_gain": 0.0, "promote_z": 0.0, "equal_d_low": -0.015, "equal_gain": False,
            "free": "compared"}
    root = league_run(tmp_path, "--hybrid --gate2 --gate2-rule equal_first",
                      gate={"promoted": False, "reason": "no equal gain (d - 0 SE -0.015 below 0) [equal_first]: ...",
                            "settings": {"rule": "equal_first"}, "rule": rule,
                            "arms": {"equal": {"pairs": 200, "d": -0.015, "se": 0.031, "drop": False}}})
    s = json.loads(run(LEAGUE_STATUS, str(root), "--json").stdout)
    assert s["iterations"][0]["gate2"]["rule"] == rule
    text = run(LEAGUE_STATUS, str(root)).stdout
    assert "  gate2 rule equal_first: equal d - 0 SE -0.015 vs least gain 0.000 -> no gain; free compared" in text
    p = json.loads(run(PILOT_STATUS, "--json", str(root)).stdout)
    (r,) = p["arms"][0]["rows"]
    assert r["gate_rule"] == rule and r["decision"]["promoted"] is False
    assert "       gate rule equal_first: equal d - 0 SE -0.015" in run(PILOT_STATUS, str(root)).stdout


def test_no_gate_yet_still_names_a_non_default_rule(tmp_path):
    root = league_run(tmp_path, "--gate2 --gate2-rule sprt")
    s = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide").stdout)
    assert s["iterations"][0]["gate2"]["rule"] == {"name": "sprt"}
    assert "  gate2 rule sprt [-, -]" in run(LEAGUE_STATUS, str(root), "--no-decide").stdout
    plain = league_run(tmp_path / "p")
    assert "gate2 rule" not in run(LEAGUE_STATUS, str(plain), "--no-decide").stdout


@pytest.mark.skipif(not os.path.exists(W2PY), reason="no wave2-hivemind .venv for the provisional decide")
def test_the_provisional_decision_uses_the_run_rule(tmp_path):
    r = subprocess.run([W2PY, "-c", "from hivemind import gate2; assert 'sprt' in gate2.RULES"], cwd=W2,
                       capture_output=True)
    if r.returncode:
        pytest.skip("the wave2-hivemind checkout has no --gate2-rule")
    base = [1.0, 0.0] * 100
    cand = {"equal": [0.0 if i % 2 == 0 and i < 6 else s for i, s in enumerate(base)],
            "free": [1.0 if i % 2 and i < 8 else s for i, s in enumerate(base)]}
    for extra, promoted in (("--gate2", True), ("--gate2 --gate2-rule equal_first", False)):
        root = league_run(tmp_path / extra.replace(" ", "_"), extra)
        for sha, arms in ((CAND, cand), (IT13[:16], {"equal": base, "free": base})):
            for arm, scores in arms.items():
                write(root / "gate2" / "nets" / sha / arm / "pairs.tsv",
                      HEADER + "".join(f"1\t{i}\to{i}\t0\t{x}\tg{i}\n" for i, x in enumerate(scores)))
        s = json.loads(run(LEAGUE_STATUS, str(root), "--json").stdout)
        g = s["iterations"][0]["gate2"]
        assert g["decision"]["final"] is False and g["decision"]["promoted"] is promoted, g["decision"]
        if promoted:
            assert g["rule"] == {"name": "sum", "d_sum": 0.005}
        else:
            assert g["rule"]["name"] == "equal_first" and g["rule"]["equal_d_low"] == pytest.approx(-0.015)
