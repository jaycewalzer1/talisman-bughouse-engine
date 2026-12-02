"""The time_first gate rule and the judged arm's per-iteration trend in cluster/league_pilot_status.py and
cluster/pilot_status.py (docs/time_strength_runs.md), on hand-built run folders. Nothing runs on PACE.
    .venv/bin/python -m pytest tests/cluster/test_trend_status.py -q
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
HEADER = "part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids\n"
START = hashlib.sha256(b"start").hexdigest()


def load():
    spec = util.spec_from_file_location("lps_trend", LEAGUE_STATUS)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


def net(root, sha16, arms):
    """A merged net dir: {arm: [pair scores]} as pairs.tsv and summary.json (score, 95% range over pairs)."""
    for arm, scores in arms.items():
        d = root / "gate2" / "nets" / sha16 / arm
        write(d / "pairs.tsv", HEADER + "".join(f"1\t{i}\to{i}\tT1,T2\t{x}\tg{2 * i + 1},g{2 * i + 2}\n"
                                                for i, x in enumerate(scores)))
        n = len(scores)
        m = sum(scores) / n
        half = 1.96 * (sum((x - m) ** 2 for x in scores) / (n - 1) / n) ** 0.5
        write(d / "summary.json", {"score": m, "score_ci": [m - half, m + half], "pairs": n, "games": 2 * n})


def run_folder(base, extra, iterations, name="time1"):
    """iterations: [(candidate arms, promoted, gate rule numbers or None)]; it1's incumbent plays START's arms."""
    root = base / name
    write(root / "launch_settings.txt", f"config custom  wave2_extra {extra}  iters 3  engine abc  gpu_hours 75")
    gen = START
    for n, (arms, promoted, rule) in enumerate(iterations, 1):
        it = root / "runs" / f"rl-it{n}"
        st = it / "stages"
        write(st / "generator", gen + "\n")
        body = f"candidate {n}".encode()
        (it / "models").mkdir(parents=True, exist_ok=True)
        (it / "models" / "C.onnx").write_bytes(body)
        sha = hashlib.sha256(body).hexdigest()
        net(root, sha[:16], arms)
        write(st / "iteration.done", {})
        if rule is not None:
            write(st / "gate2.done", {"promoted": promoted, "reason": "test", "settings": {"rule": rule["name"]},
                                      "rule": rule, "arms": {"free": {"pairs": 200, "d": 0.01, "se": 0.01,
                                                                      "drop": False}}})
        if promoted:
            gen = sha
    return root


def run(script, *argv):
    env = {**os.environ, "PATH": "/usr/bin:/bin"}  # no sacct
    return subprocess.run([sys.executable, script, *argv], env=env, capture_output=True, text=True, check=True)


BASE = [1.0, 0.0] * 100  # 0.500


def up(k):
    """BASE with k more pair wins (score 0.5 + k / 200)."""
    return [1.0 if i % 2 and i < 2 * k else s for i, s in enumerate(BASE)]


TIME_RULE = {"name": "time_first", "min_gain": 0.0, "promote_z": 0.0, "free_d_low": 0.025, "free_gain": True,
             "equal_d": 0.0, "equal_se": 0.0, "equal_drop": False, "equal": "no drop"}


def test_fmt_rule_time_first():
    lps = load()
    assert lps.fmt_rule(TIME_RULE) == ("rule time_first: free d - 0 SE 0.025 vs least gain 0.000 -> gain; equal d "
                                       "0.000 SE 0.000 -> no drop")
    assert lps.judged_arm("time_first") == "free" and lps.judged_arm("equal_first") == "equal"
    assert lps.judged_arm("sum") == "equal" and lps.judged_arm("sprt", "fairy") == "fairy"


def test_the_trend_of_a_time_first_run_reads_the_free_arm(tmp_path):
    root = run_folder(tmp_path, "--real-rules --gate2 --gate2-rule time_first", [
        ({"equal": BASE, "free": up(5)}, True, TIME_RULE),
        ({"equal": BASE, "free": up(10)}, True, TIME_RULE),
        ({"equal": BASE, "free": up(2)}, False, {**TIME_RULE, "free_gain": False}),
    ])
    net(root, START[:16], {"equal": BASE, "free": BASE})
    s = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide").stdout)
    t = s["trend"]
    assert t["arm"] == "free" and [r["label"] for r in t["rows"]] == ["start", "it1", "it2", "it3"]
    assert [r["score"] for r in t["rows"]] == pytest.approx([0.5, 0.525, 0.55, 0.51])
    assert t["rows"][0]["step"] is None
    assert [r["step"]["d"] for r in t["rows"][1:]] == pytest.approx([0.025, 0.025, -0.04])
    assert [r["step"]["from"] for r in t["rows"][1:]] == ["start", "it1", "it2"]
    # it3 was rejected: its drop is listed apart and the promoted lineage start -> it1 -> it2 is steady
    assert t["rows"][3]["step"]["drop"] is True and t["drops"] == [] and t["rejected_drops"] == ["it3"]
    assert t["rose"] == 2 and t["steps"] == 2 and t["lineage"] == ["start", "it1", "it2"]
    assert t["overall"]["d"] == pytest.approx(0.05) and t["overall"]["from"] == "start" and t["steady"] is True
    assert t["guard"]["arm"] == "equal" and t["guard"]["d"] == 0 and t["guard"]["drop"] is False
    assert t["rows"][1]["vs_incumbent"]["d"] == 0.01 and t["rows"][3]["promoted"] is False
    text = run(LEAGUE_STATUS, str(root), "--no-decide", "--no-streaks").stdout
    assert "  trend: free arm vs upstream-it13 per iteration (rule time_first)" in text
    assert "  gate2 rule time_first: free d - 0 SE 0.025 vs least gain 0.000 -> gain" in text
    (line,) = [x for x in text.splitlines() if x.strip().startswith("it3 ")]
    assert "0.510" in line and "-0.040" in line and "DROP" in line and " no " in line
    assert "overall (promoted lineage start -> it1 -> it2): d +0.050" in text
    assert "significant drops: none; equal arm start -> it2 d +0.000 SE 0.000 no drop -> steady" in text
    assert "rejected candidates that dropped vs their generator (not in the lineage): it3" in text
    # pilot_status shows the same table
    p = json.loads(run(PILOT_STATUS, "--json", "--no-decide", str(root)).stdout)
    assert p["arms"][0]["trend"]["arm"] == "free" and p["arms"][0]["trend"]["rejected_drops"] == ["it3"]
    assert "  trend: free arm vs upstream-it13 per iteration (rule time_first)" in \
        run(PILOT_STATUS, "--no-decide", str(root)).stdout


def test_the_trend_follows_the_promoted_lineage_not_rejected_candidates(tmp_path):
    # audit 2026-11-29: it2's candidate scores higher on the free arm but drops on the equal arm and is rejected;
    # it3 (trained from it1's generator) is measured from it1, and the lineage is start -> it1
    root = run_folder(tmp_path, "--real-rules --gate2 --gate2-rule time_first", [
        ({"equal": BASE, "free": up(8)}, True, TIME_RULE),
        ({"equal": [0.0] * 20 + BASE[20:], "free": up(20)}, False, {**TIME_RULE, "equal_drop": True}),
        ({"equal": BASE, "free": up(4)}, False, {**TIME_RULE, "free_gain": False}),
    ])
    net(root, START[:16], {"equal": BASE, "free": BASE})
    t = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide").stdout)["trend"]
    assert [r["step"]["from"] for r in t["rows"][1:]] == ["start", "it1", "it1"]
    assert [r["step"]["d"] for r in t["rows"][1:]] == pytest.approx([0.04, 0.06, -0.02])
    assert t["lineage"] == ["start", "it1"] and t["steps"] == 1 and t["rose"] == 1
    assert t["overall"]["to"] == "it1" and t["overall"]["d"] == pytest.approx(0.04) and t["steady"] is True
    # no promotion at all: the generator never moved, whatever the candidates scored
    root = run_folder(tmp_path / "b", "--real-rules --gate2 --gate2-rule time_first", [
        ({"equal": BASE, "free": up(8)}, False, {**TIME_RULE, "free_gain": False}),
        ({"equal": BASE, "free": up(9)}, False, {**TIME_RULE, "free_gain": False}),
    ])
    net(root, START[:16], {"equal": BASE, "free": BASE})
    t = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide").stdout)["trend"]
    assert t["lineage"] == ["start"] and t["overall"] is None and t["steady"] is False
    assert "no candidate promoted, the generator is still start -> not steady" in \
        run(LEAGUE_STATUS, str(root), "--no-decide").stdout
    # a promoted lineage whose equal arm dropped significantly is not steady under time_first
    root = run_folder(tmp_path / "c", "--real-rules --gate2 --gate2-rule time_first", [
        ({"equal": [0.0] * 20 + BASE[20:], "free": up(8)}, True, TIME_RULE),
    ])
    net(root, START[:16], {"equal": BASE, "free": BASE})
    t = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide").stdout)["trend"]
    assert t["overall"]["d"] > 0 and t["guard"]["drop"] is True and t["steady"] is False


def test_a_steady_equal_first_run(tmp_path):
    rule = {"name": "equal_first", "min_gain": 0.0, "promote_z": 0.0, "equal_d_low": 0.01, "equal_gain": True,
            "free": "compared"}
    root = run_folder(tmp_path, "--real-rules --gate2 --gate2-rule equal_first", [
        ({"equal": up(4), "free": BASE}, True, rule),
        ({"equal": up(8), "free": BASE}, True, rule),
    ], name="strength1")
    net(root, START[:16], {"equal": BASE, "free": BASE})
    t = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide").stdout)["trend"]
    assert t["arm"] == "equal" and t["drops"] == [] and t["steady"] is True and t["rose"] == 2
    assert "-> steady" in run(LEAGUE_STATUS, str(root), "--no-decide").stdout


def test_a_running_iteration_and_unpaired_steps(tmp_path):
    lps = load()
    root = run_folder(tmp_path, "--gate2 --gate2-rule equal_first", [({"free": BASE}, False, None)])
    s = lps.status(str(root), decide=False)
    rows = s["trend"]["rows"]
    # no start net dir, the candidate's equal arm not merged: rows say so, nothing is compared
    assert [r["label"] for r in rows] == ["start", "it1"] and not any(r["merged"] for r in rows)
    assert s["trend"]["overall"] is None and s["trend"]["steady"] is None
    assert "overall: fewer than two merged rows" in lps.format_text(s)
    a = {(1, i): x for i, x in enumerate(BASE)}
    assert lps.paired(a, {(2, 0): 1.0}) is None
    assert lps.paired(a, a) == {"pairs": 200, "d": 0.0, "se": 0.0, "drop": False}


def test_sum_runs_show_no_trend_unless_asked(tmp_path):
    root = run_folder(tmp_path, "--hybrid --pace --league --gate2", [({"equal": up(4), "free": BASE}, True, None)],
                      name="league1")
    net(root, START[:16], {"equal": BASE, "free": BASE})
    s = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide").stdout)
    assert "trend" not in s
    assert "trend:" not in run(LEAGUE_STATUS, str(root), "--no-decide").stdout
    assert "trend" not in json.loads(run(PILOT_STATUS, "--json", "--no-decide", str(root)).stdout)["arms"][0]
    s = json.loads(run(LEAGUE_STATUS, str(root), "--json", "--no-decide", "--trend").stdout)
    # no gate2 decision yet: the candidate's step is shown, the lineage has not moved, steady is not known
    assert s["trend"]["arm"] == "equal" and s["trend"]["steady"] is None
    assert s["trend"]["rows"][1]["step"]["d"] == pytest.approx(0.02) and s["trend"]["lineage"] == ["start"]
    assert "trend: equal arm" in run(PILOT_STATUS, "--no-decide", "--trend", str(root)).stdout


@pytest.mark.skipif(not os.path.exists(W2PY), reason="no wave2-hivemind .venv for the provisional decide")
def test_the_provisional_decision_under_time_first(tmp_path):
    r = subprocess.run([W2PY, "-c", "from hivemind import gate2; assert 'time_first' in gate2.RULES"], cwd=W2,
                       capture_output=True)
    if r.returncode:
        pytest.skip("the wave2-hivemind checkout has no time_first rule")
    root = run_folder(tmp_path, "--gate2 --gate2-rule time_first --gate2-min-gain 0.01",
                      [({"equal": BASE, "free": up(5)}, False, None)])
    net(root, START[:16], {"equal": BASE, "free": BASE})
    s = json.loads(run(LEAGUE_STATUS, str(root), "--json").stdout)
    g = s["iterations"][0]["gate2"]
    assert g["decision"]["final"] is False and g["decision"]["promoted"] is True, g["decision"]
    assert g["rule"]["name"] == "time_first" and g["rule"]["min_gain"] == 0.01
    assert g["rule"]["free_d_low"] == pytest.approx(0.025)
    assert s["trend"]["rows"][1]["promoted"] is True and s["trend"]["rows"][1]["final"] is False


def _game(path, moves):
    """A gate2 event log: our engine (Wave2) is T1, the original (Upstream-v3) T2; T1 wins."""
    team = {"A_white": "T1", "B_black": "T1", "A_black": "T2", "B_white": "T2"}
    seats = {s: {"name": f"{'Wave2' if t == 'T1' else 'Upstream-v3'}-{s}-k110", "team": t} for s, t in team.items()}
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
    ev = [{"type": "game_start", "seq": 0, "ts": 0, "seats": seats, "fens": {"A": fen, "B": fen}}]
    ev += [{"type": "move", "seq": i, "ts": 100 * i, "board": s[0], "seat": s} for i, s in enumerate(moves, 1)]
    ev.append({"type": "game_end", "seq": len(ev), "ts": 99_999, "result": "T1", "reason": "checkmate"})
    write(path, "\n".join(json.dumps(e) for e in ev) + "\n")


def test_the_streak_table_reads_each_nets_gate_games(tmp_path):
    root = run_folder(tmp_path, "--gate2 --gate2-rule time_first", [({"equal": [0.5, 0.5], "free": [0.5, 0.7]}, True, None)])
    net(root, START[:16], {"equal": [0.5, 0.5], "free": [0.5, 0.5]})
    it1 = hashlib.sha256(b"candidate 1").hexdigest()[:16]
    # it1: board A runs 3 moves each while our B_black (on turn) waits -> one own-wait 3-streak for us
    _game(root / "gate2" / "nets" / it1 / "free" / "part1" / "game_0001.jsonl",
          ["B_white", "A_white", "A_black", "A_white", "A_black", "A_white", "A_black", "B_black"])
    _game(root / "gate2" / "nets" / START[:16] / "free" / "part1" / "game_0001.jsonl",
          ["A_white", "B_white", "A_black", "B_black"])
    st = load().status(str(root), decide=False)
    rows = {(r["label"], r["arm"]): r for r in st["streaks"]}
    assert rows[("start", "free")]["streaks"]["ours"]["p_at_least"]["2"] == 0
    s = rows[("it1", "free")]["streaks"]
    assert s["ours"]["p_at_least"]["3"] == 0.5 and s["ours"]["multi_own_wait_share"] == 1.0
    assert s["original"]["multi_own_wait_share"] == 0.0 and rows[("it1", "equal")]["streaks"] is None
    assert (root / "gate2" / "nets" / it1 / "free" / "streaks.json").exists()  # merged arm: cached
    text = run(LEAGUE_STATUS, str(root), "--no-decide").stdout
    assert "streaks: one teammate moving n times before the partner" in text
    (line,) = [x for x in text.splitlines() if x.strip().startswith("it1 ") and " free " in x and "|" in x]
    assert "0.600" in line and "1.000" in line
