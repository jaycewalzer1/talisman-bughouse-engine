"""cluster/launch_final_match.sh's REAL_RULES switch (docs/strength_plan_2026-11-28.md, "Final match"), against the fake
Slurm (tests/cluster/fake_slurm). Nothing runs: the jobs are only queued. The launcher runs from a scratch git repo
(its own cluster/ script, symlinks to .venv, arena and the wave2-hivemind checkout).
    .venv/bin/python -m pytest tests/cluster/test_final_match_rules.py -q
"""

import json
import os
import shutil
import subprocess

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FAKE = os.path.join(REPO, "tests", "cluster", "fake_slurm")
W2 = os.path.join(REPO, "third_party", "wave2-hivemind")

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(REPO, ".venv", "bin", "python")),
                                reason="needs the repo's .venv")

ENGINES = [{"name": "trained", "kind": "wave2", "options": {}, "model": None},
           {"name": "it13-ours", "kind": "wave2", "options": {"pass_cap_k": 8}, "model": None},
           {"name": "upstream-it13", "kind": "upstream", "options": {}, "model": None}]


class Final:
    def __init__(self, tmp):
        self.repo = tmp / "repo"
        (self.repo / "cluster").mkdir(parents=True)
        (self.repo / "third_party").mkdir()
        shutil.copy(os.path.join(REPO, "cluster", "launch_final_match.sh"), self.repo / "cluster")
        (self.repo / "cluster" / "eval.sbatch").write_text("#!/bin/bash\n")
        head = subprocess.run(["git", "-C", W2, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (self.repo / "cluster" / "wave2_engine.ref").write_text(head + "\n")
        for name in (".venv", "arena"):
            os.symlink(os.path.join(REPO, name), self.repo / name)
        os.symlink(W2, self.repo / "third_party" / "wave2-hivemind")
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.model = tmp / "trained.onnx"
        self.model.write_bytes(b"trained")
        self.q = tmp / "q"
        self.q.mkdir()
        self.env = {**os.environ, "FAKE_SLURM_Q": str(self.q), "PATH": f"{FAKE}:{os.environ['PATH']}",
                    "USER": os.environ.get("USER", "me")}
        for key in ("REAL_RULES", "GAMES", "PARTS", "BASE_MS", "SEED_BASE"):
            self.env.pop(key, None)

    def launch(self, engines=None, name="f1", **settings):
        engines = [dict(e) for e in (engines or ENGINES)]
        engines[0]["model"] = str(self.model)
        path = self.repo / f"{name}.json"
        path.write_text(json.dumps(engines))
        env = {**self.env, "ENGINES": str(path), "NAME": name, **{k: str(v) for k, v in settings.items()}}
        return subprocess.run(["bash", "cluster/launch_final_match.sh"], env=env, capture_output=True, text=True,
                              cwd=self.repo)

    def envs(self):
        out = {}
        for f in os.listdir(self.q):
            if f.endswith(".name"):
                n = f[:-5]
                env = {}
                for line in (self.q / f"{n}.env").read_text().splitlines():
                    if line.startswith("declare -x ") and "=" in line:
                        key, _, value = line[11:].partition("=")
                        env[key] = value.strip('"').replace('\\"', '"')
                out[(self.q / f).read_text().strip()] = env
        return out


@pytest.fixture
def final(tmp_path):
    return Final(tmp_path)


def test_the_default_plays_v3_as_before(final):
    r = final.launch()
    assert r.returncode == 0, r.stderr
    envs = final.envs()
    assert len(envs) == 6 and all(e["RULES"] == "v3" for e in envs.values())
    out = final.repo / "runs" / "final_match" / "f1"
    assert not (out / "rules.json").exists() and "real rules" not in r.stdout
    pairings = [line.split("\t") for line in (out / "pairings.tsv").read_text().splitlines()]
    kws = {p[0]: (json.loads(p[2]), json.loads(p[3])) for p in pairings}
    assert kws["trained_vs_it13-ours"][1] == {"pass_cap_k": 8}  # options untouched
    assert set(kws["trained_vs_it13-ours"][0]) == {"model"}


def test_real_rules_switch(final):
    r = final.launch(REAL_RULES=1)
    assert r.returncode == 0, r.stderr
    envs = final.envs()
    assert len(envs) == 6 and all(e["RULES"] == "real" for e in envs.values())
    out = final.repo / "runs" / "final_match" / "f1"
    rules = json.loads((out / "rules.json").read_text())
    assert rules["rules"] == "real" and isinstance(rules["rules_rev"], int)
    assert ", real rules" in r.stdout
    real = {"durative_tree": True, "sit_gate": False, "flag_loss": True, "sit_plane": "always",
            "blockable_check_not_mate": True, "fifty_move_draw": False}
    env = envs["fm_f1_trained_vs_it13-ours_p1"]
    ckw = json.loads(env["CONTENDER_KW"])
    assert set(ckw) == {*real, "model"} and {k: ckw[k] for k in real} == real
    assert ckw["model"].endswith("runs/final_match/f1/models/trained.onnx")
    assert json.loads(env["OPPONENT_KW"]) == {"pass_cap_k": 8, **real}
    up = envs["fm_f1_trained_vs_upstream-it13_p1"]
    assert up["OPPONENT"] == "upstream-it13" and "OPPONENT_KW" not in up  # stock upstream keeps its own beliefs (O1)


@pytest.mark.parametrize("options", [{"sit_gate": True}, {"durative_tree": False, "sit_gate": True, "hybrid": True},
                                     {"fifty_move_draw": True}, {"sit_plane": "lead"}])
def test_real_rules_refuse_an_invented_rule(final, options):
    engines = [dict(e) for e in ENGINES]
    engines[1] = {**engines[1], "options": options}
    r = final.launch(engines, REAL_RULES=1)
    assert r.returncode != 0 and "are not real rules" in r.stderr
    assert final.envs() == {}
    # the same engines under the default v3 rules launch as before
    assert final.launch(engines, name="f2").returncode == 0


def test_bad_switch(final):
    r = final.launch(REAL_RULES=2)
    assert r.returncode == 1 and "REAL_RULES is 0 or 1" in r.stderr


def test_the_default_is_the_launcher_before_the_switch(tmp_path):
    """Parity: with REAL_RULES unset the jobs, their environments and the files are those of 08dd5ad's launcher."""
    old_src = subprocess.run(["git", "-C", REPO, "show", "08dd5ad:cluster/launch_final_match.sh"], capture_output=True,
                             text=True)
    if old_src.returncode:
        pytest.skip("08dd5ad not in this checkout")
    new, old = Final(tmp_path / "new"), Final(tmp_path / "old")
    (old.repo / "cluster" / "launch_final_match.sh").write_text(old_src.stdout)
    for f in (new, old):
        assert f.launch().returncode == 0
    strip = lambda f, e: {k: v.replace(str(f.repo), "R").replace(str(f.model), "M") for k, v in e.items()
                          if k in ("NAME", "ENGINE_REF", "OPPONENT", "CONTENDER_KW", "OPPONENT_KW", "BASE_MS",
                                   "PAIRS", "SEED", "POOL", "SETUP", "OPENINGS", "RULES", "MEASURE", "MEASURE_NODES",
                                   "WARM_KINDS", "MEASURE_WARM_MS", "MEASURE_REPEATS")}
    assert {k: strip(new, e) for k, e in new.envs().items()} == {k: strip(old, e) for k, e in old.envs().items()}
    files = lambda f: sorted(os.listdir(f.repo / "runs" / "final_match" / "f1"))
    assert files(new) == files(old)
    read = lambda f: (f.repo / "runs" / "final_match" / "f1" / "pairings.tsv").read_text().replace(str(f.repo), "R")
    assert read(new) == read(old)
