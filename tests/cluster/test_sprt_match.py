"""cluster/sprt_match.sh + cluster/sprt_match.py: the sequential head-to-head SPRT (docs/strength_plan_2026-11-28.md
2.1), against the fake Slurm (tests/cluster/fake_slurm). Nothing runs: jobs are only queued, finished parts are
written by hand. The script runs from a scratch copy of the repo (its cluster/ scripts, symlinks to .venv, arena and
the wave2-hivemind checkout) so its runs/ is the test's own.
    .venv/bin/python -m pytest tests/cluster/test_sprt_match.py -q
"""

import json
import os
import shutil
import subprocess
import sys
from importlib import util

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FAKE = os.path.join(REPO, "tests", "cluster", "fake_slurm")
W2 = os.path.join(REPO, "third_party", "wave2-hivemind")

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(REPO, ".venv", "bin", "python")),
                                reason="needs the repo's .venv")


def load():
    spec = util.spec_from_file_location("sprt_match", os.path.join(REPO, "cluster", "sprt_match.py"))
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Match:
    def __init__(self, tmp):
        self.repo = tmp / "repo"
        (self.repo / "cluster").mkdir(parents=True)
        (self.repo / "third_party").mkdir()
        for name in ("sprt_match.sh", "sprt_match.py", "wave2_engine.ref"):
            shutil.copy(os.path.join(REPO, "cluster", name), self.repo / "cluster")
        for name in (".venv", "arena"):
            os.symlink(os.path.join(REPO, name), self.repo / name)
        os.symlink(W2, self.repo / "third_party" / "wave2-hivemind")
        self.head = subprocess.run(["git", "-C", W2, "rev-parse", "HEAD"], capture_output=True,
                                   text=True).stdout.strip()
        # the pin is the checkout itself, so the engine check passes whatever the fork's state
        (self.repo / "cluster" / "wave2_engine.ref").write_text(self.head + "\n")
        self.out = self.repo / "runs" / "h2h" / "m1"
        self.cand, self.ctrl = tmp / "cand.onnx", tmp / "ctrl.onnx"
        self.cand.write_bytes(b"candidate network")
        self.ctrl.write_bytes(b"control network")
        self.q = tmp / "q"
        self.q.mkdir()
        self.env = {**os.environ, "FAKE_SLURM_Q": str(self.q), "PATH": f"{FAKE}:{os.environ['PATH']}",
                    "USER": os.environ.get("USER", "me")}
        for key in list(self.env):
            if key.startswith("SPRT_") or key in ("DRY_RUN", "NO_SUBMIT", "MAX_TRIES"):
                del self.env[key]

    def call(self, cand=None, **settings):
        env = {**self.env, **{k: str(v) for k, v in settings.items()}}
        return subprocess.run(["bash", str(self.repo / "cluster" / "sprt_match.sh"), str(self.out),
                               str(cand or self.cand), str(self.ctrl)], env=env, capture_output=True, text=True,
                              cwd="/")

    def jobs(self, state=None):
        out = []
        for name in sorted(os.listdir(self.q)):
            if name.endswith(".name"):
                n = name[:-5]
                if state is None or (self.q / f"{n}.state").read_text().strip() == state:
                    out.append((self.q / name).read_text().strip())
        return sorted(out)

    def env_of(self, name):
        n = next(f[:-5] for f in os.listdir(self.q) if f.endswith(".name") and (self.q / f).read_text().strip() == name)
        env = {}
        for line in (self.q / f"{n}.env").read_text().splitlines():
            if line.startswith("declare -x ") and "=" in line:
                key, _, value = line[11:].partition("=")
                env[key] = value.strip('"').replace('\\"', '"')
        return env

    def finish(self, part, pair_score, pairs=50, errors=()):
        """A finished part: pair i scores pair_score(i) (1, 0.5 = one win one loss, 0), pairs in `errors` have an
        errored second game."""
        d = self.out / f"part{part}"
        d.mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(pairs):
            x = pair_score(i)
            wins = {1.0: (True, True), 0.75: (True, None), 0.5: (True, False), 0.25: (False, None),
                    0.0: (False, False)}[x]
            for g, win in enumerate(wins):
                ct = "T1" if g == 0 else "T2"
                other = "T2" if ct == "T1" else "T1"
                row = {"game_id": f"p{2 * i + g + 1:05d}", "pair_index": i, "opening_id": 100 + i,
                       "contender_team": ct, "result": "draw" if win is None else ct if win else other}
                if g == 1 and i in errors:
                    row = {"game_id": row["game_id"], "pair_index": i, "contender_team": ct, "error": "boom"}
                rows.append(row)
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (d / "summary.json").write_text(json.dumps({"games": rows}))

    def state(self):
        return json.loads((self.out / "state.json").read_text())


@pytest.fixture
def match(tmp_path):
    return Match(tmp_path)


# docs/real_rules.md: the engine's real-rules options (rl-loop --real-rules), filled into both sides under SPRT_RULES=real
REAL_KW = {"durative_tree": True, "sit_gate": False, "flag_loss": True, "sit_plane": "always",
           "blockable_check_not_mate": True, "fifty_move_draw": False}


def test_dry_run_prints_the_first_parts(match):
    r = match.call(DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith("DRY_RUN")]
    assert len(lines) == 4  # SPRT_INFLIGHT
    for k, line in enumerate(lines, 1):
        assert f"-J h2h_m1_p{k} " in line and f"SEED={9000 + k} " in line and " PAIRS=50 " in line
        assert "OPPONENT=wave2-self" in line and f"ENGINE_REF={match.head}" in line and "BASE_MS=60000" in line
        assert "POOL=arena/pools/wave2.json SETUP=pool OPENINGS=bughouse RULES=real MEASURE=1 MEASURE_NODES=800" in line
        assert "WARM_KINDS=wave2 MEASURE_WARM_MS=3000 MEASURE_REPEATS=10" in line
        assert f"NAME=h2h/m1/part{k} " in line and line.endswith("cluster/eval.sbatch")
    config = json.loads((match.out / "config.json").read_text())
    s = config["settings"]
    assert {k: s[k] for k in ("k", "base_ms", "part_pairs", "max_games", "elo0", "elo1", "alpha", "beta",
                              "seed_base", "rules")} == {
        "k": 110, "base_ms": 60000, "part_pairs": 50, "max_games": 1700, "elo0": 0.0, "elo1": 20.0, "alpha": 0.05,
        "beta": 0.05, "seed_base": 9000, "rules": "real"}
    assert isinstance(s["rules_rev"], int)
    # audit 2026-11-29: under real rules both engines search the real rules too, not the engine defaults
    assert config["candidate"]["kw"] == {**REAL_KW, "model": str(match.out / "candidate.onnx"), "clock_k": 110}
    assert config["control"]["kw"] == {**REAL_KW, "model": str(match.out / "control.onnx"), "clock_k": 110}
    assert s["candidate_kw"] == s["control_kw"] == REAL_KW
    assert (match.out / "candidate.onnx").read_bytes() == b"candidate network"
    assert (match.out / "control.onnx").read_bytes() == b"control network"
    assert match.jobs() == [] and (match.out / "jobs.tsv").read_text() == ""
    assert match.state()["decision"] == "continue" and match.state()["parts"] == 17


def test_settings_and_options(match):
    r = match.call(DRY_RUN=1, SPRT_PART_PAIRS=10, SPRT_MAX_GAMES=100, SPRT_K=160, SPRT_BASE_MS=120000,
                   SPRT_RULES="v3", SPRT_INFLIGHT=2, SPRT_TIME="01:00:00", SPRT_LABEL="cpuct",
                   SPRT_CANDIDATE_KW='{"cpuct_init": 2.5}')
    assert r.returncode == 0, r.stderr
    lines = [line for line in r.stdout.splitlines() if line.startswith("DRY_RUN")]
    assert len(lines) == 2 and "-J h2h_cpuct_p1 " in lines[0] and " PAIRS=10 " in lines[0]
    assert "RULES=v3" in lines[0] and "BASE_MS=120000" in lines[0] and "-t 01:00:00" in lines[0]
    config = json.loads((match.out / "config.json").read_text())
    assert config["candidate"]["kw"]["cpuct_init"] == 2.5 and config["candidate"]["kw"]["clock_k"] == 160
    assert "rules_rev" not in config["settings"] and config["settings"]["candidate_kw"] == {"cpuct_init": 2.5}
    assert "fifty_move_draw" not in config["candidate"]["kw"] and "sit_plane" not in config["control"]["kw"]
    # other settings later: refused, never mixed
    r = match.call(DRY_RUN=1, SPRT_PART_PAIRS=10, SPRT_MAX_GAMES=100, SPRT_K=110, SPRT_BASE_MS=120000,
                   SPRT_RULES="v3", SPRT_CANDIDATE_KW='{"cpuct_init": 2.5}')
    assert r.returncode == 1 and "other settings or networks; refused" in r.stderr
    other = match.out.parent / "other.onnx"
    other.write_bytes(b"x")
    r = match.call(cand=other, DRY_RUN=1, SPRT_PART_PAIRS=10, SPRT_MAX_GAMES=100, SPRT_K=160, SPRT_BASE_MS=120000,
                   SPRT_RULES="v3", SPRT_CANDIDATE_KW='{"cpuct_init": 2.5}')
    assert r.returncode == 1 and "refused" in r.stderr


@pytest.mark.parametrize("settings, message", [
    ({"SPRT_MAX_GAMES": 150}, "not a whole number of parts"),
    ({"SPRT_ELO1": -1}, "elo1 must be above elo0"),
    ({"SPRT_ALPHA": 0.5}, "alpha and beta"),
    ({"SPRT_RULES": "v2"}, "rules is v3 or real"),
    ({"SPRT_K": "x"}, "SPRT_K must be a number"),
    ({"SPRT_CANDIDATE_KW": '{"think_head": true}'}, "may not set think_head"),
    ({"SPRT_CONTROL_KW": '{"model": "a.onnx"}'}, "may not set model"),
    ({"SPRT_CANDIDATE_KW": "[1]"}, "must be a JSON object"),
    ({"SPRT_CANDIDATE_KW": '{"fifty_move_draw": true}'}, "is not real rules"),
    ({"SPRT_CONTROL_KW": '{"sit_plane": "lead"}'}, "is not real rules"),
    ({"SPRT_CONTROL_KW": '{"hybrid_mode": "gate"}'}, "is not real rules"),
    ({"SPRT_LABEL": "a b"}, "SPRT_LABEL"),
    ({"SPRT_INFLIGHT": 0}, "SPRT_INFLIGHT"),
])
def test_bad_settings_are_refused(match, settings, message):
    r = match.call(DRY_RUN=1, **settings)
    assert r.returncode == 2 and message.replace("SPRT_INFLIGHT", "INFLIGHT") in r.stderr, r.stderr
    assert not (match.out / "config.json").exists()


def test_a_clear_winner_is_accepted_and_the_rest_cancelled(match):
    r = match.call()
    assert r.returncode == 0, r.stderr
    assert match.jobs() == [f"h2h_m1_p{k}" for k in range(1, 5)] and r.stdout.count("submitted") == 4
    env = match.env_of("h2h_m1_p2")
    assert env["SEED"] == "9002" and env["OPPONENT"] == "wave2-self" and env["RULES"] == "real"
    assert json.loads(env["OPPONENT_KW"])["model"].endswith("h2h/m1/control.onnx")
    assert json.loads(env["CONTENDER_KW"]) == {**REAL_KW, "model": str(match.out / "candidate.onnx"), "clock_k": 110}
    assert json.loads(env["OPPONENT_KW"]) == {**REAL_KW, "model": str(match.out / "control.onnx"), "clock_k": 110}
    # nothing to submit while four parts are in flight
    again = match.call()
    assert again.returncode == 0 and "submitted" not in again.stdout and len(match.jobs()) == 4
    # 45 of 50 pairs won: LLR 2.80, not yet decided (the exact GSPRT LLR grows at most ~0.056 a pair at [0, 20])
    match.finish(1, lambda i: 1.0 if i % 10 else 0.5)
    r = match.call()
    assert r.returncode == 0, r.stderr
    st = match.state()
    assert st["decision"] == "continue" and st["llr"] == pytest.approx(2.795, abs=1e-3) and st["parts_counted"] == 1
    assert not (match.out / "done").exists() and "h2h_m1_p5" in match.jobs()  # p1 is still "queued" in the fake
    match.finish(2, lambda i: 1.0 if i % 10 else 0.5)
    r = match.call()
    assert r.returncode == 0, r.stderr
    st = match.state()
    assert st["decision"] == "accept" and st["final"] and st["why"] == "upper bound" and st["parts_counted"] == 2
    assert st["llr"] >= 2.944 and st["pairs"] == 100 and (match.out / "done").is_file()
    assert json.loads((match.out / "decision.json").read_text())["decision"] == "accept"
    assert "-> accept (upper bound)" in r.stdout
    assert sorted(match.jobs("CANCELLED")) == [f"h2h_m1_p{k}" for k in range(1, 6)]  # every queued one
    # decided: later calls submit nothing
    r = match.call()
    assert r.returncode == 0 and "submitted" not in r.stdout and len(match.jobs()) == 5


def test_a_null_candidate_is_rejected_at_the_lower_bound(match):
    m = load()
    s = {**m.DEFAULTS}
    # an even match (every pair one win, one loss): the LLR falls each part until the lower bound
    match.call()
    k = 0
    while not (match.out / "done").exists():
        k += 1
        assert k <= 17
        match.finish(k, lambda i: 0.5 if i % 2 == 0 else (0.0 if i % 4 == 1 else 1.0))
        for name in os.listdir(match.q):
            if name.endswith(".state") and (match.q / name).read_text().strip() == "PENDING":
                n = name[:-6]
                if (match.q / f"{n}.name").read_text().strip() == f"h2h_m1_p{k}":
                    (match.q / name).write_text("COMPLETED\n")
        r = match.call()
        assert r.returncode == 0, r.stderr
    st = match.state()
    assert st["decision"] == "reject" and st["why"] == "lower bound" and st["parts_counted"] == k == 11
    assert st["llr"] <= -2.944
    assert [lk["part"] for lk in st["looks"]] == list(range(1, k + 1))
    # the looks agree with the fork's gate2.llr on the pentanomial counts
    scores = []
    for p in range(1, k + 1):
        scores += m.part_pairs(str(match.out / f"part{p}"))[0]
    g = m.gate2()
    assert st["llr"] == pytest.approx(g.llr(m.counts_of(scores), s["elo0"], s["elo1"], support=m.PENTANOMIAL),
                                      abs=1e-6)


def test_the_cap_is_a_reject_and_looks_wait_for_earlier_parts(match):
    small = {"SPRT_PART_PAIRS": 10, "SPRT_MAX_GAMES": 40}
    assert match.call(**small).returncode == 0
    assert match.jobs() == ["h2h_m1_p1", "h2h_m1_p2"]
    # part 2 first: no look yet (part 1 is not in)
    match.finish(2, lambda i: 1.0 if i < 6 else 0.5, pairs=10)
    match.call(**small)
    st = match.state()
    assert st["parts_counted"] == 0 and st["pairs"] == 0 and st["decision"] == "continue"
    match.finish(1, lambda i: 1.0 if i < 5 else 0.5, pairs=10)
    match.call(**small)
    st = match.state()
    assert st["parts_counted"] == 2 and st["pairs"] == 20 and st["decision"] == "reject"
    assert st["why"].startswith("cap: 2 parts (40 games)") and st["final"]


def test_given_up_parts_and_errored_pairs(match):
    small = {"SPRT_PART_PAIRS": 10, "SPRT_MAX_GAMES": 60, "MAX_TRIES": 1, "SPRT_INFLIGHT": 1}
    assert match.call(**small).returncode == 0 and match.jobs() == ["h2h_m1_p1"]
    for name in os.listdir(match.q):
        if name.endswith(".state"):
            (match.q / name).write_text("FAILED\n")
    r = match.call(**small)
    assert "part1: 1 jobs and no result; not resubmitted" in r.stdout and (match.out / "part1" / "GAVE_UP").exists()
    assert "h2h_m1_p2" in match.jobs()
    match.finish(2, lambda i: 0.5, pairs=10, errors={0, 1})
    for name in os.listdir(match.q):
        if name.endswith(".state"):
            (match.q / name).write_text("COMPLETED\n")
    match.call(**small)
    st = match.state()
    assert st["gave_up"] == [1] and st["parts_counted"] == 2 and st["pairs"] == 8 and st["errors"] == 2
    assert st["games"] == 18 and st["decision"] == "continue"
    assert "h2h_m1_p3" in match.jobs()


def test_stop_and_no_submit(match):
    (match.out).mkdir(parents=True)
    (match.out / "STOP").write_text("")
    r = match.call()
    assert r.returncode == 0 and "not submitted" in r.stdout and match.jobs() == []
    (match.out / "STOP").unlink()
    assert match.call(NO_SUBMIT=1).returncode == 0 and match.jobs() == []


def test_the_module_uses_the_fork_llr():
    m = load()
    g = m.gate2()
    assert g.__file__.startswith(os.path.join(W2, "src"))
    s = m.check_settings({**m.DEFAULTS})
    assert m.look([], s) == {"llr": 0.0, "lower": -2.944439, "upper": 2.944439, "decision": "continue"}
    # +20 logistic Elo is a pair-score expectation of 0.5288 (the plan's 2.1)
    assert g.logistic(20) == pytest.approx(0.5288, abs=1e-4)
    with pytest.raises(ValueError):
        m.look([0.3], s)
    assert m.score_of([1.0, 0.5, 0.5, 0.0])["score"] == 0.5
    assert m.settings_from_env({"SPRT_ELO1": "10", "SPRT_RULES": "v3"})["elo1"] == 10.0
