"""cluster/pilot_status.py and the exploit side of cluster/league_pilot_status.py (docs/custom_engine_spec_v8_exploiters.md
7.2) on hand-built run folders for the three arms. Nothing runs.
    .venv/bin/python -m pytest tests/cluster/test_pilot_status.py -q
"""

import hashlib
import json
import os
import subprocess
import sys

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STATUS = os.path.join(REPO, "cluster", "pilot_status.py")
LEAGUE_STATUS = os.path.join(REPO, "cluster", "league_pilot_status.py")
IT13 = "f4ac25e32a993776" + "0" * 48
CAND = hashlib.sha256(b"candidate").hexdigest()[:16]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def summary(score, pairs=200, lo=0.05, **extra):
    return {"games": 2 * pairs, "pairs": pairs, "score": score, "score_ci": [score - lo, score + lo], **extra}


def iteration(root, n=1, done=True):
    it = root / "runs" / f"rl-it{n}"
    st = it / "stages"
    write(st / "generator", IT13 + "\n")
    write(it / "models" / "C.onnx", "candidate")
    if done:
        write(st / "iteration.done", {})
    return it, st


def league_run(base):
    root = base / "league1"
    write(root / "launch_settings.txt", "config custom  wave2_extra --hybrid --pace --league --gate2  iters 2  "
                                        "engine abc  gpu_hours 75")
    it, st = iteration(root)
    write(st / "seg03.done", {"games": 500, "league": {"theta": "fixed:k110", "wins": 300, "draws": 0,
                                                       "losses": 200, "mean_k": 110.0}})
    for sha, (eq, fr) in ((CAND, (0.55, 0.9)), (IT13[:16], (0.5, 0.95))):
        for arm, s in (("equal", eq), ("free", fr)):
            write(root / "gate2" / "nets" / sha / arm / "summary.json", summary(s))
    write(st / "gate2.done", {"promoted": True, "reason": "promoted: d sum +0.100"})
    return root


def it13_run(base):
    root = base / "xit13a"
    write(root / "launch_settings.txt", "config custom  wave2_extra --hybrid --exploit it13 --gate2 --gate2-games 400  "
                                        "iters 2  engine abc  gpu_hours 38")
    it, st = iteration(root)
    write(st / "league_plan.done", {"segments": {f"seg0{i}": {"theta": "exploit:it13:k110"} for i in range(8)}})
    for i in range(2):
        write(st / f"seg0{i}.done", {"games": 500, "league": {"theta": "exploit:it13:k110", "target": "it13",
                                                              "wins": 260, "draws": 0, "losses": 240, "mean_k": 110.0}})
    write(st / "match_generator.done", {"score": 0.53})
    write(st / "match_floor.done", {"score": 0.53, "same_as": "generator"})
    write(root / "gate2" / "nets" / CAND / "equal" / "summary.json", summary(0.58))
    write(root / "gate2" / "nets" / IT13[:16] / "equal" / "summary.json",
          summary(0.5, reused_from="/x/runs/full/league1"))
    write(st / "gate2.done", {"promoted": True, "reason": "promoted: target d +0.080, floor 0.530",
                              "exploit": {"target_name": "upstream-it13", "target_arm": "equal",
                                          "target": {"candidate": {"score": 0.58, "score_ci": [0.54, 0.62],
                                                                   "pairs": 200},
                                                     "incumbent": {"score": 0.5, "score_ci": [0.46, 0.54],
                                                                   "pairs": 200},
                                                     "d": 0.08, "se": 0.03, "pairs": 200, "complete": True,
                                                     "drop": False},
                                          "floor": {"kind": "match_100ms", "score": 0.53, "threshold": 0.4,
                                                    "pass": True},
                                          "beats_target": True}})
    # iteration 2: still playing, candidate's arm running
    it2, st2 = iteration(root, 2, done=False)
    write(it2 / "models" / "C.onnx", "candidate2")
    return root


def fairy_run(base, baseline=(0.9, 0.06)):
    root = base / "xfairya"
    write(root / "launch_settings.txt", "config custom  wave2_extra --hybrid --exploit fairy --gate2 --gate2-parts 2  "
                                        "iters 2  engine abc  gpu_hours 42")
    it, st = iteration(root)
    write(st / "seg00.done", {"games": 40, "league": {
        "theta": "exploit:fairy:k110", "wins": 30, "draws": 2, "losses": 8, "mean_k_learner": 110.0,
        "external": {"wall_s": 3600, "fairy_nps": 900000, "wall_over_charged": {"learner": 1.02, "fairy": 0.97}}}})
    write(st / "seg01.done", {"games": 40, "league": {
        "theta": "exploit:fairy:k110", "wins": 20, "draws": 0, "losses": 20, "mean_k_learner": 110.0,
        "external": {"wall_s": 3000, "fairy_nps": 1100000, "wall_over_charged": {"learner": 1.25, "fairy": 0.98}}}})
    nets = root / "gate2" / "nets"
    write(nets / CAND / "fairy" / "summary.json", summary(0.93, 100, 0.04, wall_over_charged={"contender": 1.01}))
    write(nets / CAND / "equal" / "summary.json", summary(0.47, 100))
    s, lo = baseline
    write(nets / IT13[:16] / "fairy" / "summary.json", summary(s, 100, lo, fairy_nps_mean=1234567, pace_unfair=True,
                                                                 wall_over_charged={"learner": 1.0, "fairy": 0.9}))
    for p in (nets / CAND / "fairy" / "pairs.tsv", nets / IT13[:16] / "fairy" / "pairs.tsv"):
        write(p, "part\tpair_index\n")
    return root


def run(args, env=None):
    return subprocess.run([sys.executable, STATUS, *args], capture_output=True, text=True,
                          env=env or {**os.environ, "PATH": "/usr/bin:/bin"}, timeout=120)


def by_arm(p):
    return {a["arm"]: a for a in p["arms"]}


def test_two_scores_per_arm_and_iteration(tmp_path):
    for make in (league_run, it13_run, fairy_run):
        make(tmp_path)
    r = run(["--json", "--no-decide", "--runs-dir", str(tmp_path)])
    assert r.returncode == 0, r.stderr
    p = json.loads(r.stdout)
    a = by_arm(p)
    assert set(a) == {"league", "it13", "fairy"}
    (lg,) = a["league"]["rows"]
    assert lg["score1"]["score"] == 0.55 and lg["score2"]["score"] == 0.9 and lg["score1"]["ci"] == pytest.approx([0.5, 0.6])
    assert lg["decision"]["final"] and lg["selfplay_learner_score_vs_target"] == 0.6
    i1, i2 = a["it13"]["rows"]
    assert i1["score1"]["score"] == 0.58 and i1["score1"]["ci"] == [0.54, 0.62]
    assert i1["score2"] == {"name": "floor 100 ms vs it13", "score": 0.53, "same_as": "generator", "threshold": 0.4,
                            "pass": True}
    assert i1["incumbent_target"]["score"] == 0.5 and (i1["d"], i1["se"]) == (0.08, 0.03)
    assert i1["beats_target"] is True and i1["pace_unfair"] is False
    assert i1["selfplay_learner_score_vs_target"] == 0.52
    assert i1["decision"] == {"final": True, "promoted": True, "reason": "promoted: target d +0.080, floor 0.530"}
    assert i2["decision"] is None and i2["score1"].get("score") is None
    (f1,) = a["fairy"]["rows"]
    assert f1["score1"]["score"] == 0.93 and f1["score1"]["ci"] == pytest.approx([0.89, 0.97])
    assert f1["score2"]["score"] == 0.47 and f1["score2"]["pass"] is True  # floor: equal arm >= 0.40
    assert f1["beats_target"] is True  # lower bound 0.89 > 0.5, computed (no gate2.done yet)
    assert f1["pace_unfair"] is True  # segment seg01: learner wall/charged 1.25
    assert f1["selfplay_learner_score_vs_target"] == (50 + 1) / 80
    assert f1["decision"] is None and a["fairy"]["finished_gate"] is False
    assert a["fairy"]["fairy_stop"] is False and a["fairy"]["baseline_vs_fairy"]["score"] == 0.9
    assert a["it13"]["finished_gate"] is True
    assert p["total"] == {"used": None, "cap": 155.0, "note": "n/a off-cluster"}
    assert "not general strength" in p["headline"]


def test_text_and_gpu_hours_with_sacct(tmp_path):
    for make in (league_run, it13_run, fairy_run):
        make(tmp_path)
    d = tmp_path / "bin"
    d.mkdir()
    (d / "sacct").write_text("#!/bin/bash\necho 'full_league1|36000|gres/gpu=1'\necho 'sp_xit13a|7200|gres/gpu=1'\n"
                             "echo 'g2_xit13a_abc_equal_p1|3600|gres/gpu=1'\necho 'full_xfairya|18000|gres/gpu=1'\n"
                             "echo 'full_xit13a0|99999|gres/gpu=1'\n")
    (d / "sacct").chmod(0o755)
    env = {**os.environ, "PATH": f"{d}:/usr/bin:/bin"}
    p = json.loads(run(["--json", "--no-decide", "--runs-dir", str(tmp_path)], env).stdout)
    a = by_arm(p)
    assert (a["league"]["gpu_hours"]["used"], a["it13"]["gpu_hours"]["used"], a["fairy"]["gpu_hours"]["used"]) \
        == (10.0, 3.0, 5.0)
    assert a["it13"]["per_iteration_gpu_hours"] == 3.0 and a["league"]["per_iteration_gpu_hours"] == 10.0
    assert p["total"] == {"used": 18.0, "cap": 155.0}
    text = run(["--no-decide", "--runs-dir", str(tmp_path)], env).stdout
    assert "it13 arm xit13a (target upstream-it13): GPU-hours 3.0 of 38.0" in text
    assert "target vs upstream-it13 (equal arm): 0.580 [0.540, 0.620] 200 pairs" in text
    assert "floor 100 ms vs it13: 0.530 (same as generator) pass at 0.400" in text
    assert "target vs Fairy-Stockfish (fairy arm): 0.930 [0.890, 0.970] 100 pairs" in text
    assert "floor equal vs upstream-it13: 0.470" in text and "pace unfair True" in text
    assert "Fairy stop rule (baseline Wilson lower bound 0.851 >= 0.97): continue" in text
    assert "Fairy arm opponent: Fairy-Stockfish " in text and "2 threads per seat" in text
    assert "total GPU-hours: 18.0 of caps 155" in text


def test_fairy_stop_rule_flag(tmp_path):
    # Wilson over 200 games: 100 all-win pairs read 0.981 and stop the arm; 0.99 (two games lost) reads 0.964 and
    # does not, where the normal range over pairs said [0.98, 1.0] (review finding 4)
    fairy_run(tmp_path, baseline=(1.0, 0.0))
    p = json.loads(run(["--json", "--no-decide", str(tmp_path / "xfairya")]).stdout)
    (a,) = p["arms"]
    assert a["fairy_stop"] is True and a["fairy_stop_lower"] == pytest.approx(0.9811, abs=1e-4)
    near = tmp_path / "near"
    near.mkdir()
    fairy_run(near, baseline=(0.99, 0.01))
    (b,) = json.loads(run(["--json", "--no-decide", str(near / "xfairya")]).stdout)["arms"]
    assert b["fairy_stop"] is False and b["fairy_stop_lower"] == pytest.approx(0.9643, abs=1e-3)


def test_pace_unfair_candidate_arm_holds_the_headline(tmp_path):
    root = fairy_run(tmp_path)
    path = root / "gate2" / "nets" / CAND / "fairy" / "summary.json"
    s = json.loads(path.read_text())
    s.update({"pace_unfair": True, "wall_over_charged": {"learner": 1.28, "fairy": 0.97}})
    path.write_text(json.dumps(s))
    r = run(["--json", "--no-decide", str(root)])
    (a,) = json.loads(r.stdout)["arms"]
    (row,) = a["rows"]
    assert row["beats_target"] is False and row["headline_held"] == "pace_unfair" and row["pace_unfair"] is True
    assert "headline held: pace_unfair" in run(["--no-decide", str(root)]).stdout


def test_wilson_lower():
    from importlib import util
    spec = util.spec_from_file_location("ps", STATUS)
    ps = util.module_from_spec(spec)
    spec.loader.exec_module(ps)
    assert ps.wilson_lower(1.0, 150) == pytest.approx(150 / (150 + 1.959964 ** 2))
    assert ps.wilson_lower(0.5, 0) is None and ps.wilson_lower(0.0, 10) == 0.0


def test_missing_runs_and_missing_decide_are_graceful(tmp_path):
    """No run folders; and a provisional decide without hivemind.exploit (X1 not landed or no env): no decision."""
    r = run(["--runs-dir", str(tmp_path)])
    assert r.returncode == 0 and "no such run folder" in r.stdout and "total GPU-hours: n/a" in r.stdout
    fairy_run(tmp_path)
    r = run(["--json", "--runs-dir", str(tmp_path), "xfairya"])
    assert r.returncode == 0, r.stderr
    (a,) = json.loads(r.stdout)["arms"]
    assert a["rows"][0]["score1"]["score"] == 0.93  # the scores whatever decide does


def test_league_status_learns_exploit_runs(tmp_path):
    it13_run(tmp_path)
    fairy_run(tmp_path)
    env = {**os.environ, "PATH": "/usr/bin:/bin"}
    s = json.loads(subprocess.run([sys.executable, LEAGUE_STATUS, str(tmp_path / "xit13a"), "--json", "--no-decide"],
                                  capture_output=True, text=True, env=env, check=True).stdout)
    assert s["exploit_target"] == "it13"
    i = s["iterations"][0]
    assert i["league_plan"]["by_kind"] == {"exploit": 8}
    assert i["selfplay"]["exploit"]["target"] == "it13" and i["selfplay"]["exploit"]["games"] == 1000
    assert i["match_floor"]["same_as"] == "generator"
    assert i["vs_it13_100ms"] is None  # match_floor is not the fixed-baseline match
    assert set(i["gate2"]["candidate"]["arms"]) == {"equal"}  # only the arms the net dir has
    assert i["gate2"]["incumbent"]["arms"]["equal"]["reused_from"] == "/x/runs/full/league1"
    assert i["gate2"]["exploit"]["beats_target"] is True
    text = subprocess.run([sys.executable, LEAGUE_STATUS, str(tmp_path / "xfairya"), "--no-decide"],
                          capture_output=True, text=True, env=env, check=True).stdout
    assert "self-play exploit: 2 segments, 80 games, learner 50-2-28" in text
    assert "external exploit: 2 segments, 6600.000 s wall" in text and "PACE UNFAIR" in text
    assert "learner 1.135" in text  # game-weighted (1.02 + 1.25) / 2
    assert "fairy 0.930 [0.890, 0.970]" in text and "free running" not in text
    f = json.loads(subprocess.run([sys.executable, LEAGUE_STATUS, str(tmp_path / "xfairya"), "--json", "--no-decide"],
                                  capture_output=True, text=True, env=env, check=True).stdout)
    inc = f["iterations"][0]["gate2"]["incumbent"]["arms"]["fairy"]
    assert inc["fairy_nps"] == 1234567 and inc["pace_unfair"] is True  # gate2_match.sh's keys


def test_cap_since_follows_a_scale_up_watchdog(tmp_path):
    sys.path.insert(0, os.path.join(REPO, "cluster"))
    import league_pilot_status as lps
    root = tmp_path / "x"
    write(root / "watchdog.log",
          "2026-11-28 10:00:00 watching full_x (monitor 1, anchors off, cap 38 GPU-hours from 2026-11-28T10:00:00, job 1)\n"
          "2026-12-02 09:00:00 watching full_x (monitor 1, anchors off, cap 1200 GPU-hours from 2026-12-02T09:00:00, job 9)\n")
    assert lps.cap_since(str(root), "1200") == "2026-12-02T09:00:00"
    assert lps.cap_since(str(root), "38") == "2026-11-28T10:00:00"
    assert lps.cap_since(str(root)) == "2026-11-28T10:00:00"  # as before: the first line


W2 = os.path.join(REPO, "third_party", "wave2-hivemind")
W2PY = os.path.join(W2, ".venv", "bin", "python")


def has_exploit_cli():
    if not os.path.exists(W2PY):
        return False
    r = subprocess.run([W2PY, "-c", "import hivemind.exploit"], cwd=W2, capture_output=True)
    return r.returncode == 0


def pairs(path, scores):
    write(path, "part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids\n" +
          "".join(f"{1 + i % 2}\t{i}\to{i}\t0\t{s}\tg{i}\n" for i, s in enumerate(scores)))


@pytest.mark.skipif(not has_exploit_cli(), reason="hivemind.exploit (spec v8 X1) not in the wave2-hivemind checkout")
def test_provisional_fairy_decision_from_hivemind_exploit(tmp_path):
    """No gate2.done yet: the status asks `python -m hivemind.exploit decide` with the run's own --gate2-min-pairs (75),
    so 80 shared pairs are complete; the floor is the candidate's equal arm."""
    root = fairy_run(tmp_path)
    nets = root / "gate2" / "nets"
    write(root / "launch_settings.txt", "config custom  wave2_extra --hybrid --exploit fairy --gate2 --gate2-parts 2 "
                                        "--gate2-min-pairs 75  iters 2  engine abc  gpu_hours 42")
    pairs(nets / CAND / "fairy" / "pairs.tsv", [1.0] * 70 + [0.5] * 10)
    pairs(nets / IT13[:16] / "fairy" / "pairs.tsv", [1.0] * 60 + [0.5] * 20)
    pairs(nets / CAND / "equal" / "pairs.tsv", [0.5] * 80)
    p = json.loads(run(["--json", str(root)]).stdout)
    (r,) = p["arms"][0]["rows"]
    assert r["decision"]["final"] is False and r["decision"]["promoted"] is True, r["decision"]
    assert r["decision"]["reason"].startswith("promoted: target fairy d +0.062")
    assert r["score2"]["score"] == 0.5 and r["score2"]["pass"] is True and r["d"] == pytest.approx(0.0625)


def test_fairy_stop_rule_needs_the_gate_min_pairs(tmp_path):
    """Integration (v8 smoke): 2 all-win pairs read [1.000, 1.000]; the stop rule must not fire on them."""
    fairy_run(tmp_path, baseline=(1.0, 0.0))
    nets = tmp_path / "xfairya" / "gate2" / "nets" / IT13[:16] / "fairy"
    s = json.loads((nets / "summary.json").read_text())
    s["pairs"] = 2
    (nets / "summary.json").write_text(json.dumps(s))
    p = json.loads(run(["--json", "--no-decide", str(tmp_path / "xfairya")]).stdout)
    (a,) = p["arms"]
    assert a["fairy_stop"] is None and a["fairy_stop_min_pairs"] == 75


def test_arm_from_the_frozen_plan_without_launch_settings(tmp_path):
    """Integration (v8 smoke): a hand-made run has no launch_settings.txt wave2_extra; the arm comes from the plan."""
    for name, plan, arm in (("x1", {"exploit": {"target": "it13", "k": 110}}, "it13"),
                            ("x2", {"exploit": {"target": "fairy", "k": 110}}, "fairy"),
                            ("l1", {"segments": {}}, "league"), ("p1", None, "plain")):
        _, st = iteration(tmp_path / name)
        if plan is not None:
            write(st / "league_plan.done", plan)
    p = json.loads(run(["--json", "--no-decide", *(str(tmp_path / n) for n in ("x1", "x2", "l1", "p1"))]).stdout)
    assert [a["arm"] for a in p["arms"]] == ["it13", "fairy", "league", "plain"]


def test_provisional_decide_gets_the_run_gate_flags():
    from importlib import util
    spec = util.spec_from_file_location("lps_flags", LEAGUE_STATUS)
    lps = util.module_from_spec(spec)
    spec.loader.exec_module(lps)
    st = {"wave2_extra": "--hybrid --exploit fairy --gate2-min-pairs 75 --exploit-floor 0.45 --exploit-min-gain 0.01 "
                         "--exploit-promote-z 1.0"}
    assert lps.gate_flags(st) == ["--min-pairs", "75", "--floor", "0.45", "--min-gain", "0.01", "--promote-z", "1.0"]
