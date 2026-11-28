"""cluster/gate2_match.sh: the real-clock two-score gate's matches for one network (docs/custom_engine_spec_v7_league.md
3.3), against a fake Slurm (tests/cluster/fake_slurm). Nothing runs: jobs are only queued, and finished parts are
written by hand. The script runs from a scratch copy of the repo (its cluster/ script, symlinks to .venv, arena and the
wave2-hivemind checkout) so its runs/ is the test's own.
    .venv/bin/python -m pytest tests/cluster/test_gate2_match.py -q
"""

import json
import os
import shutil
import subprocess

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FAKE = os.path.join(REPO, "tests", "cluster", "fake_slurm")
W2 = os.path.join(REPO, "third_party", "wave2-hivemind")
HYBRID = {"durative_tree": False, "sit_gate": True, "flag_loss": True, "instant_transfer": False,
          "mate_race_by_landing": False, "pass_cap_k": 8, "base_mix": "60000:0.25,120000:0.25,180000:0.35,300000:0.15",
          "seat_move_times": True, "team_tree_reuse": False, "team_tree_reuse_tolerance_ms": 250, "joint_plans": False,
          "joint_plan_free_permille": 500, "plan_carry": False, "plan_carry_permille": 300,
          "own_pace_below_root": False, "wait_node_acting_eval": False, "blockable_check_not_mate": False,
          "hybrid_mode": "gate", "hybrid_event_lands": "all", "hybrid_max_wait_ms": 1000, "hybrid_min_clock_ms": 3000,
          "hybrid_margin_permille": 20, "hybrid_pass_prior_permille": 150}

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(REPO, ".venv", "bin", "python")),
                                reason="needs the repo's .venv")


class Gate:
    def __init__(self, tmp):
        self.repo = tmp / "repo"
        (self.repo / "cluster").mkdir(parents=True)
        (self.repo / "third_party").mkdir()
        shutil.copy(os.path.join(REPO, "cluster", "gate2_match.sh"), self.repo / "cluster")
        shutil.copy(os.path.join(REPO, "cluster", "wave2_engine.ref"), self.repo / "cluster")
        for name in (".venv", "arena"):
            os.symlink(os.path.join(REPO, name), self.repo / name)
        os.symlink(W2, self.repo / "third_party" / "wave2-hivemind")
        self.root = self.repo / "runs" / "full" / "g1"
        (self.root / "gate2").mkdir(parents=True)
        (self.root / "gate2" / "wave2.json").write_text(json.dumps(HYBRID))
        head = subprocess.run(["git", "-C", W2, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        self.head = head
        (self.root / "launch_settings.txt").write_text(f"run g1  engine {head}  config hybrid\n")
        self.onnx = tmp / "C.onnx"
        self.onnx.write_bytes(b"candidate network")
        import hashlib
        self.sha = hashlib.sha256(b"candidate network").hexdigest()
        self.net = self.root / "gate2" / "nets" / self.sha[:16]
        self.q = tmp / "q"
        self.q.mkdir()
        self.env = {**os.environ, "FAKE_SLURM_Q": str(self.q), "PATH": f"{FAKE}:{os.environ['PATH']}",
                    "USER": os.environ.get("USER", "me")}
        for key in list(self.env):
            if key.startswith("GATE2_") or key in ("DRY_RUN", "NO_SUBMIT", "MAX_TRIES"):
                del self.env[key]

    def call(self, **settings):
        env = {**self.env, **{k: str(v) for k, v in settings.items()}}
        return subprocess.run(["bash", str(self.repo / "cluster" / "gate2_match.sh"), str(self.root), "it1-cand",
                               str(self.onnx)], env=env, capture_output=True, text=True, cwd="/")

    def jobs(self):
        return sorted((self.q / name).read_text().strip() for name in os.listdir(self.q) if name.endswith(".name"))

    def env_of(self, name):
        n = next(f[:-5] for f in os.listdir(self.q) if f.endswith(".name") and (self.q / f).read_text().strip() == name)
        env = {}
        for line in (self.q / f"{n}.env").read_text().splitlines():
            if line.startswith("declare -x ") and "=" in line:
                key, _, value = line[11:].partition("=")
                env[key] = value.strip('"').replace('\\"', '"')
        return env

    def finish(self, arm, part, pairs=50, contender_wins=lambda i, g: True, summary=True):
        """A finished eval row: `pairs` colour-swapped pairs, pair i's games p(2i+1), p(2i+2)."""
        d = self.net / arm / f"part{part}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(pairs):
            for g in range(2):
                ct = "T1" if g == 0 else "T2"
                win = contender_wins(i, g)
                rows.append({"game_id": f"p{2 * i + g + 1:05d}", "pair_index": i, "opening_id": 100 + i,
                             "contender_team": ct, "result": ct if win else ("T2" if ct == "T1" else "T1"),
                             "clock_teams": {ct: {"turns_ahead": 3, "turns_behind": 1},
                                             ("T2" if ct == "T1" else "T1"): {"turns_ahead": 1, "turns_behind": 3}},
                             "think": {ct: {"think_head_missing": 1}}})
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        if summary:
            (d / "summary.json").write_text(json.dumps({"games": rows, "ms_per_node": {
                "wave2|x": {"ms_per_node": 0.05}, "upstream|y": {"ms_per_node": 0.04}}}))


@pytest.fixture
def gate(tmp_path):
    return Gate(tmp_path)


def test_dry_run_prints_the_sbatch_lines(gate):
    r = gate.call(DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith("DRY_RUN")]
    assert len(lines) == 8
    sha8 = gate.sha[:8]
    for arm in ("equal", "free"):
        for k in range(1, 5):
            (line,) = [line for line in lines if f"-J g2_g1_{sha8}_{arm}_p{k} " in line]
            assert f"SEED={7000 + k} " in line and " PAIRS=50 " in line and " BASE_MS=60000 " in line
            assert "OPPONENT=upstream-it13" in line and f"ENGINE_REF={gate.head}" in line
            assert "POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES=v3 MEASURE=1 MEASURE_NODES=800" in line
            assert "WARM_KINDS=upstream\\ wave2 MEASURE_WARM_MS=3000 MEASURE_REPEATS=10" in line
            assert f"NAME=full/g1/gate2/nets/{gate.sha[:16]}/{arm}/part{k} " in line
            assert "-t 05:00:00" in line and line.endswith("cluster/eval.sbatch")
    config = json.loads((gate.net / "config.json").read_text())
    assert config["settings"] == {"games": 400, "parts": 4, "base_ms": 60000, "free_k": 160, "equal_k": 110,
                                  "seed_base": 7000, "opp_sit": "observed", "arms": ["equal", "free"]}
    model = str((gate.net / "model.onnx").resolve()).replace(str(gate.repo.resolve()), str(gate.repo))
    kw = config["contender_kw"]
    assert kw["equal"] == {"durative_tree": False, "sit_gate": True, "hybrid_mode": "gate", "model": kw["equal"]["model"],
                           "opp_sit_pace": "observed", "clock_k": 110}
    assert kw["free"] == {**kw["equal"], "clock_k": 160, "think_head": True}
    assert kw["equal"]["model"].endswith(f"nets/{gate.sha[:16]}/model.onnx") and model
    assert (gate.net / "model.onnx").read_bytes() == b"candidate network"
    assert config["label"] == "it1-cand" and config["sha256"] == gate.sha and config["opponent"] == "upstream-it13"
    assert gate.jobs() == [] and (gate.net / "jobs.tsv").read_text() == ""


def test_settings_from_the_environment(gate):
    r = gate.call(DRY_RUN=1, GATE2_GAMES=16, GATE2_PARTS=2, GATE2_BASE_MS=120000, GATE2_FREE_K=200,
                  GATE2_SEED_BASE=100, GATE2_ARMS="equal", GATE2_TIME="01:00:00", GATE2_OPP_SIT="own_k")
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith("DRY_RUN")]
    assert len(lines) == 2 and all("_equal_p" in line for line in lines)
    assert "SEED=101 " in lines[0] and "SEED=102 " in lines[1] and " PAIRS=4 " in lines[0]
    assert "BASE_MS=120000" in lines[0] and "-t 01:00:00" in lines[0] and "own_k" in lines[0]
    assert gate.call(GATE2_GAMES=15, DRY_RUN=1).returncode == 2
    assert gate.call(GATE2_OPP_SIT="fixed", DRY_RUN=1).returncode == 2


def test_submits_once_and_merges_finished_parts(gate):
    r = gate.call()
    assert r.returncode == 0, r.stderr
    names = gate.jobs()
    assert len(names) == 8 and f"g2_g1_{gate.sha[:8]}_free_p3" in names
    env = gate.env_of(f"g2_g1_{gate.sha[:8]}_free_p3")
    assert env["SEED"] == "7003" and env["PAIRS"] == "50" and env["WARM_KINDS"] == "upstream wave2"
    assert json.loads(env["CONTENDER_KW"])["think_head"] is True
    assert r.stdout.count("submitted") == 8
    assert len((gate.net / "jobs.tsv").read_text().splitlines()) == 8
    # Idempotent: every part is queued, so nothing to do and nothing printed.
    again = gate.call()
    assert again.returncode == 0 and again.stdout == "" and len(gate.jobs()) == 8
    # All parts finish: equal wins every game, free loses the second game of every 4th pair.
    for k in range(1, 5):
        gate.finish("equal", k)
        gate.finish("free", k, contender_wins=lambda i, g: not (i % 4 == 0 and g == 1))
    for name in os.listdir(gate.q):
        if name.endswith(".state"):
            (gate.q / name).write_text("COMPLETED\n")
    (gate.net / "free" / "part1.log").write_text("a stray log next to the part folders is not a part\n")
    r = gate.call()
    assert r.returncode == 0, r.stderr
    assert "gate2 it1-cand equal: 400 games, 200 pairs, score 1.000" in r.stdout
    assert (gate.net / "done").is_file()
    s = json.loads((gate.net / "free" / "summary.json").read_text())
    assert s["games"] == 400 and s["pairs"] == 200 and s["losses"] == 52 and s["score"] == pytest.approx(348 / 400)
    assert s["turns_ahead"] == pytest.approx(0.75) and s["think_head_missing"] == 400
    assert s["ms_per_node"]["part1"] == {"wave2|x": 0.05, "upstream|y": 0.04}
    assert s["contender_kw"]["clock_k"] == 160 and s["sha16"] == gate.sha[:16] and s["gave_up"] == []
    lo, hi = s["score_ci"]
    assert lo < 0.87 < hi
    rows = (gate.net / "free" / "pairs.tsv").read_text().splitlines()
    assert rows[0] == "part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids"
    assert rows[1] == "1\t0\t100\tT1,T2\t0.5\tp00001,p00002" and len(rows) == 201
    # The fork's reader takes the file (loaded by path: another `hivemind`, the old stack's, may be imported).
    import importlib.util
    spec = importlib.util.spec_from_file_location("w2_gate2", os.path.join(W2, "src", "hivemind", "gate2.py"))
    gate2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate2)
    assert len(gate2.read_pairs(gate.net, "free")) == 200
    assert gate.call().stdout == ""  # done: nothing more


def test_settings_mismatch_is_refused(gate):
    assert gate.call(DRY_RUN=1).returncode == 0
    r = gate.call(DRY_RUN=1, GATE2_GAMES=200)
    assert r.returncode == 1 and "other settings" in r.stderr
    (gate.root / "gate2" / "settings.json").write_text(json.dumps({"games": 400, "parts": 2}))
    r = gate.call(DRY_RUN=1)
    assert r.returncode == 1 and "differ from" in r.stderr


def test_stop_workers_submits_nothing(gate):
    (gate.root / "STOP_WORKERS").touch()
    r = gate.call()
    assert r.returncode == 0 and gate.jobs() == []
    assert r.stdout.count("not submitted") == 8 and "STOP_WORKERS" in r.stdout


def test_a_failed_squeue_merges_only(gate, tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "squeue").write_text("#!/bin/bash\nexit 1\n")
    (bad / "squeue").chmod(0o755)
    gate.env["PATH"] = f"{bad}:{gate.env['PATH']}"
    r = gate.call()
    assert r.returncode == 0 and gate.jobs() == [] and "squeue failed" in r.stdout


def test_gives_up_after_max_tries_and_merges_what_it_has(gate):
    assert gate.call(GATE2_ARMS="equal", GATE2_GAMES=8, GATE2_PARTS=2).returncode == 0
    for name in os.listdir(gate.q):
        if name.endswith(".state"):
            (gate.q / name).write_text("FAILED\n")
    gate.finish("equal", 1, pairs=2)
    gate.finish("equal", 2, pairs=1, summary=False)  # cut off: one pair played
    with open(gate.net / "jobs.tsv", "a") as f:
        f.write("equal\tpart2\t9\tx\ty\nequal\tpart2\t10\tx\ty\n")
    r = gate.call(GATE2_ARMS="equal", GATE2_GAMES=8, GATE2_PARTS=2)
    assert "equal part2: 3 jobs and no result; not resubmitted" in r.stdout
    assert (gate.net / "equal" / "part2" / "GAVE_UP").is_file() and len(gate.jobs()) == 2
    r = gate.call(GATE2_ARMS="equal", GATE2_GAMES=8, GATE2_PARTS=2)
    s = json.loads((gate.net / "equal" / "summary.json").read_text())
    assert s["pairs"] == 3 and s["gave_up"] == [2] and (gate.net / "done").is_file()


def test_without_launch_settings_the_pin_names_the_engine(gate):
    """A run root without launch_settings.txt (not a launcher layout) falls back to cluster/wave2_engine.ref instead of
    exiting silently under pipefail."""
    (gate.root / "launch_settings.txt").unlink()
    (gate.repo / "cluster" / "wave2_engine.ref").write_text(gate.head + "\n")
    r = gate.call(DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    assert sum(line.startswith("DRY_RUN") for line in r.stdout.splitlines()) == 8


def test_an_arm_without_pairs_is_merged_as_zero_pairs(gate):
    """Every part done (only error rows) or given up: the arm is merged with pairs 0 and the net dir is done, so
    rl-loop's gate decides "incomplete" at once instead of polling until --gate2-timeout-h."""
    assert gate.call(GATE2_ARMS="equal", GATE2_GAMES=8, GATE2_PARTS=2).returncode == 0
    for name in os.listdir(gate.q):
        if name.endswith(".state"):
            (gate.q / name).write_text("FAILED\n")
    d = gate.net / "equal" / "part1"
    (d / "summary.json").write_text(json.dumps({"games": [{"game_id": "p00001", "error": "engine crashed"}] * 4}))
    (gate.net / "equal" / "part2" / "GAVE_UP").touch()
    r = gate.call(GATE2_ARMS="equal", GATE2_GAMES=8, GATE2_PARTS=2)
    assert r.returncode == 0, r.stderr
    assert "no finished pairs" in r.stderr and "0 pairs (0 games, 4 errors)" in r.stdout
    s = json.loads((gate.net / "equal" / "summary.json").read_text())
    assert s["pairs"] == 0 and s["games"] == 0 and s["errors"] == 4 and s["score"] is None and s["gave_up"] == [2]
    assert (gate.net / "equal" / "pairs.tsv").read_text().splitlines() == [
        "part\tpair_index\topening_id\tcontender_team\tscore_pair\tgame_ids"]
    assert (gate.net / "done").is_file()
    import importlib.util
    spec = importlib.util.spec_from_file_location("w2_gate2", os.path.join(W2, "src", "hivemind", "gate2.py"))
    gate2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate2)
    result = gate2.decide(gate.net, gate.net, arms=("equal",))
    assert not result["promoted"] and result["reason"].startswith("incomplete")


def test_sbatch_dependency_reaches_sbatch(gate):
    """sbatch does not read SBATCH_DEPENDENCY from the environment, so the script passes it as --dependency (the
    league launcher's incumbent arms wait for the build job this way)."""
    r = gate.call(DRY_RUN=1, SBATCH_DEPENDENCY="afterok:4242")
    assert r.returncode == 0, r.stderr
    dry = [line for line in r.stdout.splitlines() if line.startswith("DRY_RUN")]
    assert len(dry) == 8 and all("--dependency=afterok:4242" in line for line in dry)
    r = gate.call(SBATCH_DEPENDENCY="afterok:4242")
    assert r.returncode == 0, r.stderr
    deps = [(gate.q / f).read_text().strip() for f in os.listdir(gate.q) if f.endswith(".dep")]
    assert len(deps) == 8 and set(deps) == {"afterok:4242"}


def test_without_sbatch_dependency_no_dependency_is_passed(gate):
    r = gate.call()
    assert r.returncode == 0, r.stderr
    deps = [(gate.q / f).read_text().strip() for f in os.listdir(gate.q) if f.endswith(".dep")]
    assert len(deps) == 8 and set(deps) == {""}


# ---------------------------------------------------------------------------------------------- spec v8 (6.4)

FAIRY = {"GATE2_GAMES": 8, "GATE2_PARTS": 2}


def _dry(r):
    return [line for line in r.stdout.splitlines() if line.startswith("DRY_RUN")]


def test_fairy_arm_sbatch_lines(gate):
    r = gate.call(DRY_RUN=1, GATE2_ARMS="fairy", **FAIRY)
    assert r.returncode == 0, r.stderr
    lines = _dry(r)
    assert len(lines) == 2
    sha8 = gate.sha[:8]
    for k, line in enumerate(lines, 1):
        assert f"-J g2_g1_{sha8}_fairy_p{k} " in line and f"SEED={7000 + k} " in line and " PAIRS=2 " in line
        assert "OPPONENT=fairy-equal" in line and "POOL=arena/pools/wave2_fairy.json SETUP=pool OPENINGS=bughouse" in line
        assert "RULES=v3 MEASURE=1 MEASURE_NODES=800 WARM_KINDS=wave2 MEASURE_WARM_MS=3000 MEASURE_REPEATS=10" in line
        assert "WORKERS=1 MEASURE_UNDER_FAIRY=2 FAIRY_RESERVED_THREADS=2" in line
        assert f"ARENA_PACE_TELEMETRY={gate.net}/fairy/part{k}/pace_telemetry.jsonl" in line
        assert "upstream-it13" not in line
    config = json.loads((gate.net / "config.json").read_text())
    assert config["settings"]["arms"] == ["fairy"]
    assert config["contender_kw"]["fairy"]["clock_k"] == 110 and "think_head" not in config["contender_kw"]["fairy"]
    assert config["arm_settings"]["fairy"] == {"games": 8, "parts": 2, "base_ms": 60000, "seed_base": 7000,
                                               "opp_sit": "observed", "k": 110, "threads": 2, "workers": 1}
    assert config["arm_opponent"]["fairy"]["opponent_kw"] == {"pace_k": 110, "threads": 2, "base_ms": 60000}
    assert "OPPONENT_KW=\\{\\\"pace_k\\\":\\ 110" in lines[0]
    r = gate.call(DRY_RUN=1, GATE2_ARMS="fairy", GATE2_FAIRY_K=80, GATE2_FAIRY_THREADS=3, GATE2_FAIRY_WORKERS=2,
                  **FAIRY)
    assert r.returncode == 1 and "fairy arm with other settings" in r.stderr  # never mixed per arm
    assert gate.call(DRY_RUN=1, GATE2_ARMS="fairy bogus", **FAIRY).returncode == 2
    assert gate.call(DRY_RUN=1, GATE2_FAIRY_K="x", **FAIRY).returncode == 2


def _finish_all(gate, arm, parts=2, pairs=2, telemetry=None):
    for k in range(1, parts + 1):
        gate.finish(arm, k, pairs=pairs)
        if telemetry:
            (gate.net / arm / f"part{k}" / "pace_telemetry.jsonl").write_text(
                "".join(json.dumps(t) + "\n" for t in telemetry))
    for name in os.listdir(gate.q):
        if name.endswith(".state"):
            (gate.q / name).write_text("COMPLETED\n")


def test_per_arm_done_and_arms_added_later(gate):
    r = gate.call(GATE2_ARMS="fairy", **FAIRY)
    assert r.returncode == 0 and r.stdout.count("submitted") == 2
    tel = [{"kind": "wave2", "wall_ms_total": 1050, "charged_ms_total": 1000},
           {"kind": "fairy", "wall_ms_total": 2000, "charged_ms_total": 1900, "nodes_total": 4_000_000}]
    _finish_all(gate, "fairy", telemetry=tel)
    r = gate.call(GATE2_ARMS="fairy", **FAIRY)
    assert "gate2 it1-cand fairy: 8 games, 4 pairs" in r.stdout
    assert (gate.net / "fairy" / "done").is_file() and (gate.net / "done").is_file()
    s = json.loads((gate.net / "fairy" / "summary.json").read_text())
    assert s["opponent"] == "fairy-equal" and s["wall_over_charged"] == {"learner": 1.05, "fairy": round(2 / 1.9, 4)}
    assert s["pace_unfair"] is False and s["fairy_nps_mean"] == 2_000_000 and "fairy_cpu_s" in s
    # The same network as a candidate: fairy is done, the equal floor is added and only it is submitted.
    r = gate.call(GATE2_ARMS="fairy equal", **FAIRY)
    assert r.returncode == 0, r.stderr
    assert "arms equal added" in r.stdout and r.stdout.count("submitted") == 2
    assert all("_equal_p" in j for j in gate.jobs() if j not in {f"g2_g1_{gate.sha[:8]}_fairy_p1",
                                                                  f"g2_g1_{gate.sha[:8]}_fairy_p2"})
    config = json.loads((gate.net / "config.json").read_text())
    assert config["settings"]["arms"] == ["fairy", "equal"] and config["contender_kw"]["equal"]["clock_k"] == 110
    # A call asking only for done arms returns at once; one asking for the missing arm does not.
    assert gate.call(GATE2_ARMS="fairy", **FAIRY).stdout == ""
    _finish_all(gate, "equal")
    r = gate.call(GATE2_ARMS="fairy equal", **FAIRY)
    assert "gate2 it1-cand equal: 8 games" in r.stdout and (gate.net / "equal" / "done").is_file()
    assert gate.call(GATE2_ARMS="fairy equal", **FAIRY).stdout == ""


def test_pace_unfair_is_flagged(gate):
    gate.call(GATE2_ARMS="fairy", **FAIRY)
    _finish_all(gate, "fairy", telemetry=[{"kind": "wave2", "wall_ms_total": 1300, "charged_ms_total": 1000}])
    gate.call(GATE2_ARMS="fairy", **FAIRY)
    s = json.loads((gate.net / "fairy" / "summary.json").read_text())
    assert s["pace_unfair"] is True and s["wall_over_charged"]["learner"] == 1.3


def test_an_arm_is_reused_from_another_run(gate, tmp_path):
    other = Gate(tmp_path / "other")
    other.repo, other.root = gate.repo, gate.repo / "runs" / "full" / "league1"
    (other.root / "gate2").mkdir(parents=True)
    (other.root / "gate2" / "wave2.json").write_text(json.dumps(HYBRID))
    (other.root / "launch_settings.txt").write_text(f"run league1  engine {gate.head}  config hybrid\n")
    other.onnx, other.net, other.q, other.env = gate.onnx, other.root / "gate2" / "nets" / gate.sha[:16], gate.q, gate.env
    assert other.call(GATE2_ARMS="equal free").returncode == 0
    _finish_all(other, "equal", parts=4, pairs=50)
    _finish_all(other, "free", parts=4, pairs=50)
    assert "free: 400 games" in other.call().stdout and (other.net / "equal" / "done").is_file()
    before = len(gate.jobs())
    r = gate.call(GATE2_ARMS="equal", GATE2_REUSE_ROOT="runs/full/league1")
    assert r.returncode == 0, r.stderr
    assert "equal: reused from" in r.stdout and len(gate.jobs()) == before
    s = json.loads((gate.net / "equal" / "summary.json").read_text())
    assert s["reused_from"] == str(other.net.resolve()) or s["reused_from"].endswith("league1/gate2/nets/" + gate.sha[:16])
    assert (gate.net / "equal" / "pairs.tsv").read_text() == (other.net / "equal" / "pairs.tsv").read_text()
    assert not (gate.net / "equal" / "pairs.tsv").is_symlink() and (gate.net / "done").is_file()


def test_reuse_refuses_other_settings(gate, tmp_path):
    other_root = gate.repo / "runs" / "full" / "league1"
    net = other_root / "gate2" / "nets" / gate.sha[:16]
    (net / "equal").mkdir(parents=True)
    cfg = {"sha256": gate.sha, "engine_ref": gate.head, "contender_kw": {"equal": {"clock_k": 110}},
           "settings": {"games": 400, "parts": 4, "base_ms": 120000, "seed_base": 7000, "opp_sit": "observed",
                        "equal_k": 110}}
    (net / "config.json").write_text(json.dumps(cfg))
    for f in ("summary.json", "pairs.tsv", "done"):
        (net / "equal" / f).write_text("{}")
    r = gate.call(DRY_RUN=1, GATE2_ARMS="equal", GATE2_REUSE_ROOT=str(other_root))
    assert "not reused" in r.stdout and len(_dry(r)) == 4


def _league_run(gate, tmp_path):
    """A second run (league1) in the same scratch repo and fake queue, gating the same network."""
    other = Gate(tmp_path / "other")
    other.repo, other.root = gate.repo, gate.repo / "runs" / "full" / "league1"
    (other.root / "gate2").mkdir(parents=True)
    (other.root / "gate2" / "wave2.json").write_text(json.dumps(HYBRID))
    (other.root / "launch_settings.txt").write_text(f"run league1  engine {gate.head}  config hybrid\n")
    other.onnx, other.net, other.q, other.env = gate.onnx, other.root / "gate2" / "nets" / gate.sha[:16], gate.q, gate.env
    assert other.call(GATE2_ARMS="equal free").returncode == 0
    return other


def test_reuse_waits_while_the_other_run_plays_the_arm(gate, tmp_path):
    # Integration (v8 pilot): the it13 exploiter's gate reaches the incumbent's equal arm while league1 still plays
    # it; it waits for those parts instead of playing the arm a second time.
    other = _league_run(gate, tmp_path)
    before = len(gate.jobs())
    r = gate.call(GATE2_ARMS="equal", GATE2_REUSE_ROOT="runs/full/league1")
    assert r.returncode == 0, r.stderr
    assert "equal: waiting for" in r.stdout and len(gate.jobs()) == before
    assert not (gate.net / "equal" / "done").exists() and not (gate.net / "done").exists()
    # The other run's parts are played but not merged there yet (its own gate has not come round): copied, merged here.
    _finish_all(other, "equal", parts=4, pairs=50)
    r = gate.call(GATE2_ARMS="equal", GATE2_REUSE_ROOT="runs/full/league1")
    assert r.returncode == 0, r.stderr
    assert "equal: reused from" in r.stdout and "parts copied" in r.stdout and len(gate.jobs()) == before
    s = json.loads((gate.net / "equal" / "summary.json").read_text())
    assert s["pairs"] == 200 and s["score"] == 1.0 and s["reused_from"].endswith("league1/gate2/nets/" + gate.sha[:16])
    assert (gate.net / "equal" / "done").is_file() and (gate.net / "done").is_file()
    assert not (other.net / "equal" / "summary.json").exists()  # the other run's dir is not touched


def test_reuse_plays_the_arm_when_the_other_run_has_nothing_queued(gate, tmp_path):
    other = _league_run(gate, tmp_path)
    for name in os.listdir(gate.q):  # the other run's parts left the queue without results (failed, cancelled)
        if name.endswith(".state"):
            (gate.q / name).write_text("FAILED\n")
    before = len(gate.jobs())
    r = gate.call(GATE2_ARMS="equal", GATE2_REUSE_ROOT="runs/full/league1")
    assert r.returncode == 0, r.stderr
    assert "waiting" not in r.stdout and len(gate.jobs()) == before + 4
    assert not (other.net / "equal" / "summary.json").exists()


def test_no_reuse_root_never_waits(gate, tmp_path):
    _league_run(gate, tmp_path)
    before = len(gate.jobs())
    r = gate.call(GATE2_ARMS="equal")
    assert "waiting" not in r.stdout and len(gate.jobs()) == before + 4


def _old_gate(tmp_path):
    """The same scratch layout with gate2_match.sh as it was at f10cbc7 (before spec v8)."""
    old = Gate(tmp_path)
    text = subprocess.run(["git", "-C", REPO, "show", "f10cbc7:cluster/gate2_match.sh"], capture_output=True,
                          text=True, check=True).stdout
    (old.repo / "cluster" / "gate2_match.sh").write_text(text)
    return old


@pytest.mark.parametrize("env", [{"DRY_RUN": 1}, {"DRY_RUN": 1, "SBATCH_DEPENDENCY": "afterok:7"},
                                 {"DRY_RUN": 1, "GATE2_ARMS": "equal", "GATE2_GAMES": 16, "GATE2_PARTS": 2}, {}])
def test_league_calls_are_unchanged(tmp_path, env):
    """Without the fairy arm the script prints, submits and writes what it did at f10cbc7."""
    new, old = Gate(tmp_path / "new"), _old_gate(tmp_path / "old")
    rn, ro = new.call(**env), old.call(**env)
    assert (rn.returncode, ro.returncode) == (0, 0), rn.stderr + ro.stderr
    norm = lambda text, g: text.replace(str(g.repo.parent), "TMP")  # noqa: E731
    assert norm(rn.stdout, new) == norm(ro.stdout, old) and norm(rn.stderr, new) == norm(ro.stderr, old)
    assert norm((new.net / "config.json").read_text(), new) == norm((old.net / "config.json").read_text(), old)
    assert sorted(new.jobs()) == sorted(old.jobs())
    if not env:  # the submitted jobs' environments too
        for name in new.jobs():
            en, eo = new.env_of(name), old.env_of(name)
            keys = ("NAME", "ENGINE_REF", "OPPONENT", "CONTENDER_KW", "BASE_MS", "PAIRS", "SEED", "POOL", "WARM_KINDS",
                    "MEASURE_WARM_MS", "MEASURE_REPEATS", "OPPONENT_KW", "WORKERS", "MEASURE_UNDER_FAIRY")
            assert {k: norm(en.get(k, ""), new) for k in keys} == {k: norm(eo.get(k, ""), old) for k in keys}
        # Merged league arms: the same files and stdout, plus the new per-arm done.
        for g in (new, old):
            for arm in ("equal", "free"):
                _finish_all(g, arm, parts=4, pairs=50)
        rn, ro = new.call(), old.call()
        assert norm(rn.stdout, new) == norm(ro.stdout, old)
        for arm in ("equal", "free"):
            assert (new.net / arm / "pairs.tsv").read_text() == (old.net / arm / "pairs.tsv").read_text()
            sn = json.loads(norm((new.net / arm / "summary.json").read_text(), new))
            so = json.loads(norm((old.net / arm / "summary.json").read_text(), old))
            assert sn == so
            assert (new.net / arm / "done").is_file() and not (old.net / arm / "done").exists()
        assert (new.net / "done").is_file() and (old.net / "done").is_file()
        assert new.call().stdout == old.call().stdout == ""


def test_a_v7_net_dir_done_is_still_done(gate):
    """A net dir merged by the v7 script (net-level done, no per-arm done) returns at once."""
    old = _old_gate(gate.repo.parent / "v7")
    assert old.call().returncode == 0
    for arm in ("equal", "free"):
        _finish_all(old, arm, parts=4, pairs=50)
    old.call()
    assert (old.net / "done").is_file()
    shutil.copy(os.path.join(REPO, "cluster", "gate2_match.sh"), old.repo / "cluster" / "gate2_match.sh")
    r = old.call()
    assert r.returncode == 0 and r.stdout == "" and not (old.net / "equal" / "done").exists()
