"""The real-rules pilot's launcher (docs/real_rules.md): cluster/launch_real_pilot.sh against the fake Slurm
(tests/cluster/fake_slurm) with fake engines, a fake wave2-hivemind python and a fake gate2 script, as
test_league_pilot.py does for the league pilot; and the real cluster/gate2_match.sh on the settings.json rl-loop
--gate2-game-rules real writes. Nothing runs.
    .venv/bin/python -m pytest tests/cluster/test_real_pilot.py -q
"""

import json
import os
import subprocess

import pytest

from test_gate2_match import Gate
from test_league_pilot import FAKE, REPO, W2, script

PILOT = os.path.join(REPO, "cluster", "launch_real_pilot.sh")
ENGINE_OPTIONS = "--durative-tree --sit-plane --fifty-move-draw --pace-k-min"
LOOP_OPTIONS = "--real-rules --wide --pace --gate2 --gate2-rule --gate2-game-rules"
FLAGS = "--real-rules --pace --gate2 --gate2-rule equal_first --gate2-game-rules real"
BEFORE_GAME_RULES = "3127ea8"  # the fork before rl-loop --gate2-game-rules
BEFORE_CTEST_FIX = "ba6a48b"  # the fork before the FiftyMoveDraw test passed under ctest

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(W2, ".git")), reason="no wave2-hivemind checkout")


class Pilot:
    def __init__(self, tmp):
        self.tmp = tmp
        self.q = tmp / "q"
        self.q.mkdir()
        self.runs = tmp / "full"
        self.calls = tmp / "calls"
        self.calls.mkdir()
        head = subprocess.run(["git", "-C", W2, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        (tmp / "ref").write_text(head + "\n")
        self.engine(ENGINE_OPTIONS)
        self.loop(LOOP_OPTIONS)
        script(tmp / "gate2.sh", f'echo "$* DRY_RUN=$DRY_RUN GATE2_RULES=${{GATE2_RULES:-}} GATE2_FREE_K=$GATE2_FREE_K '
                                 f'dep=${{SBATCH_DEPENDENCY:-}}" >> {self.calls}/gate2\necho "fake gate2 $*"\n')
        (tmp / "think.sbatch").write_text("#!/bin/bash\n")
        (tmp / "it13.onnx").write_bytes(b"it13")
        (tmp / "wide.onnx").write_bytes(b"it13 widened")
        (tmp / "wide.pt").write_bytes(b"widened checkpoint")
        self.env = {**os.environ, "FAKE_SLURM_Q": str(self.q), "PATH": f"{FAKE}:{os.environ['PATH']}",
                    "FULL_RUNS": str(self.runs), "NO_PULL": "1", "USER": os.environ.get("USER", "me"),
                    "PILOT_REF": str(tmp / "ref"), "PILOT_SP_ENGINE": str(tmp / "engine"),
                    "PILOT_MATCH_ENGINE": str(tmp / "engine"), "PILOT_PY": str(tmp / "py"),
                    "PILOT_GATE2_SCRIPT": str(tmp / "gate2.sh"), "PILOT_THINK_CHECK": str(tmp / "think.sbatch"),
                    "IT13_ONNX": str(tmp / "it13.onnx"), "WIDE_ONNX": str(tmp / "wide.onnx"),
                    "WIDE_PT": str(tmp / "wide.pt")}
        for key in ("WORKERS", "SEGMENT_GAMES", "PER_JOB", "ITERS", "GPU_HOURS", "BALANCE", "CHAIN", "CONFIG", "RUN",
                    "WAVE2_EXTRA", "DRY_RUN", "BUILD", "PACE", "LEAGUE", "THINK", "GATE2", "EXTRA", "RESUME",
                    "GAMES_PER_ITER", "WIDE", "ALLOW_BUSY", "PILOT_LAUNCH", "PILOT_W2", "BASE_MIX"):
            self.env.pop(key, None)
        for key in list(self.env):
            if key.startswith("GATE2_"):
                self.env.pop(key)

    def engine(self, options):
        script(self.tmp / "engine", f'echo "usage: hivemind {options}"\n')

    def loop(self, options):
        script(self.tmp / "py", 'if [ "$2" = hivemind.gate2 ]; then shift 3; '
                                'printf \'{"durative_tree": true, "argv": "%s"}\\n\' "$*"; exit 0; fi\n'
                                f'echo "usage: rl-loop {options}"\n')

    def launch(self, **settings):
        env = {**self.env, **{k: str(v) for k, v in settings.items()}}
        return subprocess.run(["bash", PILOT], env=env, capture_output=True, text=True, cwd=REPO)

    def jobs(self):
        out = {}
        for name in os.listdir(self.q):
            if name.endswith(".state"):
                n = name[:-6]
                out[n] = {k: (self.q / f"{n}.{k}").read_text().strip() for k in ("name", "state", "dep")}
        return out

    def gate2_calls(self):
        path = self.calls / "gate2"
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def pilot(tmp_path):
    return Pilot(tmp_path)


def chain_lines(err, run="real1"):
    return [line for line in err.splitlines() if line.startswith("DRY_RUN env ") and f"-J full_{run}" in line]


def test_dry_run_prints_the_whole_launch(pilot):
    r = pilot.launch(DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    chain = chain_lines(r.stderr)
    assert len(chain) == 2  # CHAIN=2, RUN real1 by default
    assert chain[0].startswith(f"DRY_RUN env MAX_ITER=2 RUN=real1 RUNS_DIR={pilot.runs} WIDE=1 ITERS=2 "
                               f"GAMES_PER_ITER=10000 WAVE2_EXTRA={FLAGS} WORKERS=3 SEGMENT_GAMES=500 sbatch")
    assert "--dependency=singleton cluster/wave2_iterate.sbatch" in chain[0]
    assert "gpu_hours 100" in r.stdout and "wide 1" in r.stdout
    # league and think policy off: no think check, no league flags
    assert "tg_real1" not in r.stderr and "--league" not in r.stdout and "--think" not in r.stdout
    assert "--hybrid" not in r.stdout and "--sit-gate" not in r.stdout
    assert "DRY_RUN sbatch --parsable cluster/full_run_watchdog.sh" in r.stderr
    assert f"wave2-json --wave2 {FLAGS}" in r.stdout
    # the incumbent is it13 widened, its arms played under real rules
    (call,) = pilot.gate2_calls()
    root, label, onnx = call.split()[:3]
    assert (label, onnx) == ("incumbent", str(pilot.tmp / "wide.onnx"))
    assert root.endswith("/real1") and "/runs/.real_pilot_dry." in root
    assert "DRY_RUN=1 GATE2_RULES=real GATE2_FREE_K=160 dep=" in call
    assert f"would copy {pilot.tmp / 'wide.onnx'} to {pilot.runs}/real1/models/" in r.stderr
    assert pilot.jobs() == {} and not pilot.runs.exists()
    assert not [d for d in os.listdir(os.path.join(REPO, "runs")) if d.startswith(".real_pilot_dry")]


def test_build_chain_and_the_wide_start(pilot, tmp_path):
    """Not dry, with a stand-in for launch_full_run.sh: the chain waits for the build, the widened it13 is copied into
    the run (the first job's init keeps it), the incumbent's arms wait for the build and play real rules."""
    fake_launch = script(tmp_path / "launch_full_run.sh", f"""
env | grep -E '^(RUN|WAVE2_EXTRA|ITERS|GAMES_PER_ITER|WORKERS|SEGMENT_GAMES|GPU_HOURS|CHAIN|WIDE|NO_PULL|CONFIG|PACE|BUILD|GATE2_RULE)=' \\
  | sort > {pilot.calls}/launch_env
mkdir -p "$FULL_RUNS/$RUN" && echo "config custom  engine x" > "$FULL_RUNS/$RUN/launch_settings.txt"
for _ in $(seq "$CHAIN"); do sbatch --parsable -J "full_$RUN" --dependency=singleton {tmp_path}/iterate.sbatch; done
""")
    pilot.engine("--durative-tree")  # old engines: BUILD=1 builds them
    r = pilot.launch(BUILD=1, PILOT_LAUNCH=fake_launch)
    assert r.returncode == 0, r.stderr
    assert "lists no --sit-plane" in r.stdout and "lists no --fifty-move-draw" in r.stdout
    by_name = {}
    for n, j in sorted(pilot.jobs().items(), key=lambda kv: int(kv[0])):
        by_name.setdefault(j["name"], []).append((n, j))
    ((b, build),) = by_name["lb_real1"]
    assert build["dep"] == "" and "tg_real1" not in by_name
    chain = by_name["full_real1"]
    assert len(chain) == 2 and all(j["dep"] == f"afterok:{b},singleton" for _, j in chain)
    env = dict(line.split("=", 1) for line in (pilot.calls / "launch_env").read_text().splitlines())
    assert env == {"RUN": "real1", "WAVE2_EXTRA": FLAGS, "ITERS": "2", "GAMES_PER_ITER": "10000", "WORKERS": "3",
                   "SEGMENT_GAMES": "500", "GPU_HOURS": "100", "CHAIN": "2", "WIDE": "1", "NO_PULL": "1"}
    root = pilot.runs / "real1"
    assert (root / "models" / "twin-s-clock-wide.onnx").read_bytes() == b"it13 widened"
    assert (root / "artifacts" / "twin-s-clock-wide" / "twin-s-clock-wide.pt").read_bytes() == b"widened checkpoint"
    assert json.loads((root / "gate2" / "wave2.json").read_text())["argv"] == "--wave2 " + FLAGS
    (call,) = pilot.gate2_calls()
    assert call.startswith(f"{root} incumbent {pilot.tmp / 'wide.onnx'} DRY_RUN=0 GATE2_RULES=real")
    assert call.endswith(f"dep=afterok:{b}")
    assert (root / "pilot_jobs.tsv").read_text() == f"build\t{b}\n"


def test_engines_without_the_real_rules_options_need_the_build(pilot):
    pilot.engine("--durative-tree --pace-k-min")
    pilot.loop("--real-rules --wide --pace --gate2 --gate2-rule")  # a fork before --gate2-game-rules
    r = pilot.launch(DRY_RUN=1)
    assert r.returncode == 1
    assert "lists no --sit-plane" in r.stderr and "rl-loop lists no --gate2-game-rules" in r.stderr
    assert "BUILD=1 RUN=real1 bash cluster/launch_real_pilot.sh" in r.stderr
    assert chain_lines(r.stderr) == [] and pilot.gate2_calls() == []


def test_sprt_and_extra(pilot):
    r = pilot.launch(DRY_RUN=1, GATE2_RULE="sprt", EXTRA="--gate2-sprt-elo1 20", RUN="real2")
    assert r.returncode == 0, r.stderr
    flags = "--real-rules --pace --gate2 --gate2-rule sprt --gate2-game-rules real --gate2-sprt-elo1 20"
    assert f"WAVE2_EXTRA={flags} WORKERS=3" in chain_lines(r.stderr, "real2")[0]


@pytest.mark.parametrize("settings, message", [
    ({"GATE2_RULE": "sum"}, "GATE2_RULE is equal_first or sprt"),
    ({"EXTRA": "--hybrid"}, "EXTRA sets --hybrid"),
    ({"EXTRA": "--sit-gate true"}, "EXTRA sets --sit-gate"),
    ({"EXTRA": "--sitoff-ms 5000"}, "EXTRA sets --sitoff-ms"),
    ({"EXTRA": "--fifty-move-draw=true"}, "EXTRA sets --fifty-move-draw"),
    ({"EXTRA": "--gate2-game-rules v3"}, "EXTRA sets --gate2-game-rules"),
    ({"EXTRA": "--gate2-rule sum"}, "EXTRA sets --gate2-rule"),
    # review 2026-11-28: abbreviations argparse resolves
    ({"EXTRA": "--sitoff 5000"}, "EXTRA sets --sitoff (argparse reads it as --sitoff-ms)"),
    ({"EXTRA": "--sit-gat true"}, "EXTRA sets --sit-gat (argparse reads it as --sit-gate)"),
    ({"EXTRA": "--gate2-game=v3"}, "EXTRA sets --gate2-game (argparse reads it as --gate2-game-rules)"),
])
def test_rules_the_pilot_fixes_are_refused(pilot, settings, message):
    r = pilot.launch(DRY_RUN=1, **settings)
    assert r.returncode == 1 and message in r.stderr
    assert chain_lines(r.stderr) == [] and pilot.gate2_calls() == []


def test_a_pin_without_the_game_rules_flag_is_refused(pilot):
    full = subprocess.run(["git", "-C", W2, "rev-parse", BEFORE_GAME_RULES], capture_output=True, text=True)
    if full.returncode:
        pytest.skip(f"no {BEFORE_GAME_RULES} in the fork")
    (pilot.tmp / "ref").write_text(full.stdout)
    r = pilot.launch(DRY_RUN=1)
    assert r.returncode == 1 and "does not contain ba6a48b (rl-loop --gate2-game-rules)" in r.stderr
    assert chain_lines(r.stderr) == []


def test_a_pin_whose_build_check_fails_is_refused(pilot):
    full = subprocess.run(["git", "-C", W2, "rev-parse", BEFORE_CTEST_FIX], capture_output=True, text=True)
    if full.returncode:
        pytest.skip(f"no {BEFORE_CTEST_FIX} in the fork")
    (pilot.tmp / "ref").write_text(full.stdout)
    r = pilot.launch(DRY_RUN=1, BUILD=1)
    assert r.returncode == 1 and "does not contain 7e4c083 (FiftyMoveDraw test under ctest)" in r.stderr
    assert chain_lines(r.stderr) == [] and pilot.gate2_calls() == []


def test_narrow_plays_it13_as_the_incumbent(pilot):
    r = pilot.launch(DRY_RUN=1, WIDE=0)
    assert r.returncode == 0, r.stderr
    assert "WIDE=0" in chain_lines(r.stderr)[0] and "would copy" not in r.stderr
    (call,) = pilot.gate2_calls()
    assert call.split()[1:3] == ["incumbent", str(pilot.tmp / "it13.onnx")]


# ---------------------------------------------------------------- the real gate script and rl-loop's settings.json

SETTINGS = {"arms": ["equal", "free"], "base_ms": 60000, "equal_k": 110, "free_k": 160, "games": 400,
            "opp_sit": "observed", "parts": 4, "seed_base": 7000}


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, ".venv", "bin", "python")), reason="needs the repo's .venv")
@pytest.mark.parametrize("rules, accepted", [("real", True), (None, False)])
def test_gate2_match_takes_the_settings_rl_loop_writes_under_real_rules(tmp_path, rules, accepted):
    """rl-loop --gate2-game-rules real writes "rules": "real" in gate2/settings.json; before it, rl-loop wrote none and
    gate2_match.sh with GATE2_RULES=real refused every call."""
    gate = Gate(tmp_path)
    settings = {**SETTINGS, **({"rules": rules} if rules else {})}
    (gate.root / "gate2" / "settings.json").write_text(json.dumps(settings, indent=1, sort_keys=True) + "\n")
    r = gate.call(GATE2_RULES="real", DRY_RUN=1)
    if accepted:
        assert r.returncode == 0, r.stderr
        assert json.loads((gate.net / "config.json").read_text())["settings"]["rules"] == "real"
        assert "RULES=real" in r.stdout
    else:
        assert r.returncode == 1 and "differ from" in r.stderr and "refused" in r.stderr


@pytest.mark.skipif(not os.path.exists(os.path.join(REPO, ".venv", "bin", "python")), reason="needs the repo's .venv")
def test_real_net_dirs_record_the_profile_revision_and_refuse_an_older_one(tmp_path):
    """Review 2026-11-28: "rules": "real" named a profile whose meaning changed (46d089c, no drop reset), so arms
    played before and after compared as the same. Net dirs now record arena.sim.REAL_RULES_REV; one without it (or
    with another) is refused, and a v3 net dir records nothing new."""
    from arena.sim import REAL_RULES_REV
    gate = Gate(tmp_path)
    (gate.root / "gate2" / "settings.json").write_text(json.dumps({**SETTINGS, "rules": "real"}) + "\n")
    r = gate.call(GATE2_RULES="real", DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    config = json.loads((gate.net / "config.json").read_text())
    assert config["settings"]["rules"] == "real" and config["settings"]["rules_rev"] == REAL_RULES_REV == 2
    old = {**config, "settings": {k: v for k, v in config["settings"].items() if k != "rules_rev"}}
    (gate.net / "config.json").write_text(json.dumps(old))
    r = gate.call(GATE2_RULES="real", DRY_RUN=1)
    assert r.returncode == 1 and "played with other settings" in r.stderr and "refused (never mixed)" in r.stderr
    v3 = Gate(tmp_path / "v3")
    (v3.root / "gate2" / "settings.json").write_text(json.dumps(SETTINGS) + "\n")
    assert v3.call(DRY_RUN=1).returncode == 0
    assert json.loads((v3.net / "config.json").read_text())["settings"] == SETTINGS


def test_time_first_is_a_gate_rule_of_the_real_pilot(pilot):
    r = pilot.launch(DRY_RUN=1, GATE2_RULE="time_first", RUN="time1")
    assert r.returncode == 0, r.stderr
    flags = "--real-rules --pace --gate2 --gate2-rule time_first --gate2-game-rules real"
    assert f"WAVE2_EXTRA={flags} WORKERS=3" in chain_lines(r.stderr, "time1")[0]
