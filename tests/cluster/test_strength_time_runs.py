"""The strength-only and time-only run launchers (docs/time_strength_runs.md section 11): cluster/launch_strength_run.sh
(strength1) and cluster/launch_time_run.sh (time1), both wrapping cluster/launch_real_pilot.sh, against the fake Slurm
with the fake engines, fake wave2-hivemind python and fake gate2 script of test_real_pilot.py. Nothing runs.
    .venv/bin/python -m pytest tests/cluster/test_strength_time_runs.py -q
"""

import os
import subprocess

import pytest

from test_league_pilot import REPO, W2, script
from test_real_pilot import Pilot, chain_lines

STRENGTH = os.path.join(REPO, "cluster", "launch_strength_run.sh")
TIME = os.path.join(REPO, "cluster", "launch_time_run.sh")
ENGINE_OPTIONS = "--durative-tree --sit-plane --fifty-move-draw --pace-k-min --opponent-model --think-policy --wait-head"
LOOP_OPTIONS = ("--real-rules --wide --pace --league --think-labels --gate2 --gate2-rule --gate2-game-rules "
                "--train-heads --wait-head --engine-wait-head")
STRENGTH_FLAGS = ("--real-rules --pace --league --gate2 --gate2-rule equal_first --gate2-game-rules real "
                  "--league-shares 0.5,0,0.5 --league-fixed-model {FIXED} --train-heads strength "
                  "--pass-anchor-weight 1 --non-pass-mass-weight")
TIME_FLAGS = ("--real-rules --pace --league --think-labels --think-policy --think-weight 0.1 --gate2 --gate2-rule "
              "time_first --gate2-game-rules real --league-shares 0.5,0,0.5 --league-fixed-model {FIXED} --train-heads time --wait-head "
              "--engine-wait-head true --think-timing")
BEFORE_ENGINE_WAIT_HEAD = "6d3f93d"  # the fork before rl-loop --engine-wait-head

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(W2, ".git")), reason="no wave2-hivemind checkout")


class Runs(Pilot):
    def __init__(self, tmp):
        super().__init__(tmp)
        self.engine(ENGINE_OPTIONS)
        self.loop(LOOP_OPTIONS)
        self.S = STRENGTH_FLAGS.format(FIXED=tmp / "wide.onnx")
        self.T = TIME_FLAGS.format(FIXED=tmp / "wide.onnx")
        for key in ("KL_ANCHOR", "KL_ANCHOR_MODEL", "PASS_ANCHOR", "MASS_WEIGHT", "EQUAL_FLOOR", "CAP_CANCEL_RUNNING", "GATE2_PROMOTE_Z", "LEAGUE_SHARES", "THINK_TIMING", "BUILD_ID", "BUILD_FROM",
                    "DRY_BUILD_LINE", "STRENGTH_PILOT", "TIME_PILOT"):
            self.env.pop(key, None)

    def run(self, which, **settings):
        env = {**self.env, **{k: str(v) for k, v in settings.items()}}
        return subprocess.run(["bash", which], env=env, capture_output=True, text=True, cwd=REPO)

    def fake_launch(self):
        return script(self.tmp / "launch_full_run.sh", f"""
env | grep -E '^(RUN|WAVE2_EXTRA|ITERS|GAMES_PER_ITER|GPU_HOURS|CHAIN|WIDE|EQUAL_FLOOR|CAP_CANCEL_RUNNING)=' | sort > {self.calls}/launch_env_$RUN
mkdir -p "$FULL_RUNS/$RUN" && echo "config custom  engine x" > "$FULL_RUNS/$RUN/launch_settings.txt"
for _ in $(seq "$CHAIN"); do sbatch --parsable -J "full_$RUN" --dependency=singleton {self.tmp}/iterate.sbatch; done
""")


@pytest.fixture
def runs(tmp_path):
    return Runs(tmp_path)


def head():
    return subprocess.run(["git", "-C", W2, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def test_strength_dry_run(runs):
    r = runs.run(STRENGTH, DRY_RUN=1, BUILD=1)
    assert r.returncode == 0, r.stderr
    chain = chain_lines(r.stderr, "strength1")
    assert len(chain) == 2
    assert chain[0].startswith(f"DRY_RUN env MAX_ITER=3 RUN=strength1 RUNS_DIR={runs.runs} WIDE=1 ITERS=2 "
                               f"GAMES_PER_ITER=10000 WAVE2_EXTRA={runs.S} WORKERS=3 SEGMENT_GAMES=500 sbatch")
    assert "-J lb_strength1 " in r.stderr and "tg_strength1" not in r.stderr
    assert "gpu_hours 130" in r.stdout and "--kl-anchor" not in r.stdout and "--think" not in r.stdout
    assert "--engine-wait-head" not in r.stdout and "--wait-head" not in r.stdout
    (call,) = runs.gate2_calls()
    assert call.split()[1:3] == ["incumbent", str(runs.tmp / "wide.onnx")] and "GATE2_RULES=real" in call
    assert "status (trend of the judged equal arm per iteration): python3 cluster/league_pilot_status.py " \
           f"{runs.runs}/strength1" in r.stdout
    assert runs.jobs() == {} and not runs.runs.exists()


def test_strength_kl_anchor_and_extra(runs, tmp_path):
    anchor = tmp_path / "it13.pt"
    anchor.write_bytes(b"x")
    r = runs.run(STRENGTH, DRY_RUN=1, BUILD=1, KL_ANCHOR="0.05", KL_ANCHOR_MODEL=anchor, RUN="strength1kl",
                 EXTRA="--surprise-weight 0.5")
    assert r.returncode == 0, r.stderr
    flags = f"{runs.S} --kl-anchor-weight 0.05 --kl-anchor-model {anchor} --surprise-weight 0.5"
    assert f"WAVE2_EXTRA={flags} WORKERS=3" in chain_lines(r.stderr, "strength1kl")[0]
    assert "KL anchor 0.05, EXTRA --surprise-weight 0.5" in r.stdout


def test_time_dry_run(runs):
    r = runs.run(TIME, DRY_RUN=1, BUILD=1)
    assert r.returncode == 0, r.stderr
    chain = chain_lines(r.stderr, "time1")
    assert len(chain) == 2 and f"WAVE2_EXTRA={runs.T} WORKERS=3" in chain[0]
    assert "-J lb_time1 " in r.stderr and "-J tg_time1 " in r.stderr
    assert "trend of the judged free arm" in r.stdout
    r = runs.run(TIME, DRY_RUN=1, BUILD=1, THINK_TIMING=0, RUN="time1b")
    assert r.returncode == 0, r.stderr
    assert f"WAVE2_EXTRA={runs.T.replace(' --think-timing', '')} WORKERS=3" in chain_lines(r.stderr, "time1b")[0]


def test_second_launch_waits_on_the_first_build_dry(runs):
    first = runs.run(STRENGTH, DRY_RUN=1, BUILD=1)
    assert first.returncode == 0, first.stderr
    line = next(l for l in first.stdout.splitlines() if l.startswith("build: "))
    b = line.split()[1]
    r = runs.run(TIME, DRY_RUN=1, BUILD_FROM="strength1", DRY_BUILD_LINE=line)
    assert r.returncode == 0, r.stderr
    assert f"shared build: {b} (from strength1)" in r.stdout and "lb_time1" not in r.stderr
    assert f"--dependency=afterok:{b}:" in r.stderr  # chain after the build and the think check
    assert f"-J tg_time1 -o tg_time1_%j.log --dependency=afterok:{b} " in r.stderr
    assert runs.gate2_calls()[-1].endswith(f"dep=afterok:{b}")


def test_two_runs_one_checkout_one_build(runs):
    """Not dry: strength1 builds, time1 waits on that build (BUILD_FROM), never moves the checkout, lists the build in
    its pilot_jobs.tsv (the watchdog cancels it if the build fails); both chains wait on the one build."""
    launch = runs.fake_launch()
    before = head()
    r = runs.run(STRENGTH, BUILD=1, PILOT_LAUNCH=launch)
    assert r.returncode == 0, r.stderr
    r2 = runs.run(TIME, BUILD_FROM="strength1", PILOT_LAUNCH=launch)
    assert r2.returncode == 0, r2.stderr
    jobs = runs.jobs()
    builds = [n for n, j in jobs.items() if j["name"].startswith("lb_")]
    assert len(builds) == 1 and jobs[builds[0]]["name"] == "lb_strength1"
    b = builds[0]
    (t,) = [n for n, j in jobs.items() if j["name"] == "tg_time1"]
    assert jobs[t]["dep"] == f"afterok:{b}"
    assert all(j["dep"] == f"afterok:{b},singleton" for j in jobs.values() if j["name"] == "full_strength1")
    assert all(j["dep"] == f"afterok:{b}:{t},singleton" for j in jobs.values() if j["name"] == "full_time1")
    assert (runs.runs / "strength1" / "pilot_jobs.tsv").read_text() == f"build\t{b}\n"
    assert (runs.runs / "time1" / "pilot_jobs.tsv").read_text() == f"build\t{b}\nthink_check\t{t}\n"
    # audit 2026-11-29: time1's think check also probes the wait head on TensorRT (WAIT_PROBE=1), strength1 has none
    assert "WAIT_PROBE=\"1\"" in (runs.q / f"{t}.env").read_text()
    assert all("WAIT_PROBE" not in (runs.q / f"{n}.env").read_text() for n, j in jobs.items()
               if j["name"].endswith("strength1"))
    assert f"shared build {b}: PENDING, waiting on it" in r2.stdout
    env = dict(l.split("=", 1) for l in (runs.calls / "launch_env_time1").read_text().splitlines())
    assert env["WAVE2_EXTRA"] == runs.T and env["GPU_HOURS"] == "130" and env["ITERS"] == "3"
    # the watchdog's settings for these runs reach launch_full_run.sh (and so the watchdog's environment)
    assert env["EQUAL_FLOOR"] == "relative" and env["CAP_CANCEL_RUNNING"] == "1"
    assert head() == before


@pytest.mark.parametrize("which, settings, message", [
    (STRENGTH, {"GPU_HOURS": 151}, "GPU_HOURS 151 > 150"),
    (TIME, {"GPU_HOURS": 200}, "GPU_HOURS 200 > 150"),
    (STRENGTH, {"EXTRA": "--train-heads all"}, "EXTRA sets --train-heads"),
    (STRENGTH, {"EXTRA": "--wait"}, "EXTRA sets --wait"),
    (STRENGTH, {"EXTRA": "--engine-wait-head true"}, "EXTRA sets --engine-wait-head"),
    (STRENGTH, {"EXTRA": "--think-policy"}, "EXTRA sets --think-policy"),
    (STRENGTH, {"EXTRA": "--search-balance"}, "EXTRA sets --search-balance"),
    (TIME, {"EXTRA": "--kl-anchor-weight 0.1"}, "EXTRA sets --kl-anchor-weight"),
    (TIME, {"EXTRA": "--league-shares 1,0,0"}, "EXTRA sets --league-shares"),
    (TIME, {"EXTRA": "--surprise-weight 0.5"}, "EXTRA sets --surprise-weight"),
    (TIME, {"EXTRA": "--hybrid"}, "EXTRA sets --hybrid"),  # the pilot's own refusal
    (STRENGTH, {"KL_ANCHOR_MODEL": "x.pt"}, "KL_ANCHOR_MODEL needs KL_ANCHOR"),
    (STRENGTH, {"KL_ANCHOR": "abc"}, "KL_ANCHOR is a weight"),
    (STRENGTH, {"PASS_ANCHOR": "x"}, "PASS_ANCHOR is a weight"),
    (STRENGTH, {"MASS_WEIGHT": 2}, "MASS_WEIGHT is 0 or 1"),
    (STRENGTH, {"EXTRA": "--pass-anchor-weight 0"}, "EXTRA sets --pass-anchor-weight"),
    (TIME, {"EXTRA": "--selfplay-engine-args x"}, "EXTRA sets --selfplay-engine-args"),
    (TIME, {"THINK_TIMING": 2}, "THINK_TIMING is 0 or 1"),
    (TIME, {"GATE2_PROMOTE_Z": "x"}, "GATE2_PROMOTE_Z is a number"),
    (STRENGTH, {"EQUAL_FLOOR": "0.3"}, "EQUAL_FLOOR is relative"),
    (STRENGTH, {"CAP_CANCEL_RUNNING": 2}, "CAP_CANCEL_RUNNING is 0 or 1"),
    (STRENGTH, {"EXTRA": "--gate2-promote-z 1"}, "EXTRA sets --gate2-promote-z"),
    (TIME, {"BUILD": 1, "BUILD_ID": "4242"}, "leave BUILD=0"),
    (TIME, {"BUILD_ID": "4242", "BUILD_FROM": "strength1"}, "not both"),
    (TIME, {"BUILD_FROM": "strength1"}, "no build id from strength1"),
])
def test_refusals(runs, which, settings, message):
    r = runs.run(which, DRY_RUN=1, **settings)
    assert r.returncode != 0 and message in r.stderr, r.stderr
    assert chain_lines(r.stderr, "strength1") == chain_lines(r.stderr, "time1") == [] and runs.gate2_calls() == []


def test_a_pin_without_the_engine_wait_head_is_refused(runs):
    (runs.tmp / "ref").write_text(BEFORE_ENGINE_WAIT_HEAD + "\n")
    r = runs.run(TIME, DRY_RUN=1, BUILD=1)
    assert r.returncode == 1 and "does not contain 5edc683 (--engine-wait-head)" in r.stderr
    # strength1 does not need it (it needs the pass anchor, 366ad78, which came later)
    r = runs.run(STRENGTH, DRY_RUN=1, BUILD=1)
    assert "5edc683" not in r.stderr and "does not contain 366ad78 (--pass-anchor-weight)" in r.stderr


def test_build_id_refuses_a_checkout_off_the_pin(runs):
    """BUILD_ID never moves the checkout: off the pin it is refused (BUILD=1 would have moved it)."""
    (runs.tmp / "ref").write_text(subprocess.run(["git", "-C", W2, "rev-parse", "HEAD~1"], capture_output=True,
                                                 text=True).stdout.strip() + "\n")
    # (time1: HEAD~1 holds every commit it needs; strength1 now needs the fork HEAD's pass anchor)
    r = runs.run(TIME, DRY_RUN=1, BUILD_ID="4242")
    assert r.returncode == 1 and "refused with BUILD_ID=4242" in r.stderr and "not the pin" in r.stderr


def test_build_id_refuses_rl_loop_without_the_flags(runs):
    runs.loop("--real-rules --wide --pace --league --gate2 --gate2-rule")
    r = runs.run(STRENGTH, DRY_RUN=1, BUILD_ID="4242")
    assert r.returncode == 1 and "rl-loop lists no --gate2-game-rules" in r.stderr


def test_the_first_launch_does_not_pull_under_queued_jobs(runs):
    env = {k: v for k, v in runs.env.items() if k != "NO_PULL"}
    subprocess.run(["sbatch", "--parsable", "-J", "full_other", str(runs.tmp / "think.sbatch")], env=env, check=True,
                   capture_output=True)
    for which in (STRENGTH, TIME):
        r = subprocess.run(["bash", which], env={**env, "BUILD": "1"}, capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 1 and "jobs of yours are queued (full_other )" in r.stderr, r.stderr
        assert "code:" not in r.stdout  # stopped before the pull and the pilot


@pytest.mark.parametrize("which, pilot_var", [(STRENGTH, "STRENGTH_PILOT"), (TIME, "TIME_PILOT")])
def test_the_pin_is_fetched_into_the_fork_clone_before_its_ancestry_check(runs, tmp_path, which, pilot_var):
    """audit 2026-11-29: on PACE the fork clone has not fetched a new pin when the wrapper checks its ancestry; the
    wrapper fetches it first (as the pilot does), instead of refusing with 'does not contain'."""
    pin = head()
    clone = tmp_path / "w2clone"
    git = lambda *a: subprocess.run(["git", "-C", str(clone), *a], capture_output=True, text=True, check=True)
    subprocess.run(["git", "init", "-q", str(clone)], check=True)
    old = subprocess.run(["git", "-C", W2, "rev-parse", "HEAD~1"], capture_output=True, text=True).stdout.strip()
    git("fetch", "-q", W2, f"{old}:refs/heads/old")
    git("remote", "add", "fork", W2)
    assert subprocess.run(["git", "-C", str(clone), "cat-file", "-e", f"{pin}^{{commit}}"]).returncode != 0
    (runs.tmp / "ref").write_text(pin + "\n")
    stub = script(tmp_path / "pilot.sh", "echo pilot-called")
    r = runs.run(which, BUILD=1, PILOT_W2=clone, PILOT_PULLED=1, **{pilot_var: stub})
    assert r.returncode == 0 and "pilot-called" in r.stdout and "does not contain" not in r.stderr, r.stderr
    git("cat-file", "-e", f"{pin}^{{commit}}")
    # a pin no remote has: a plain "not in" message, not a wrong ancestry refusal
    (runs.tmp / "ref").write_text("0" * 40 + "\n")
    r = runs.run(which, BUILD=1, PILOT_W2=clone, PILOT_PULLED=1, **{pilot_var: stub})
    assert r.returncode == 1 and "is not in" in r.stderr and "does not contain" not in r.stderr, r.stderr


@pytest.mark.parametrize("which, run", [(STRENGTH, "strength1"), (TIME, "time1")])
def test_gate2_promote_z_and_watchdog_settings(runs, which, run):
    """audit 2026-11-29: GATE2_PROMOTE_Z passes --gate2-promote-z (default 0: promote on d >= 0, said so)."""
    r = runs.run(which, DRY_RUN=1, BUILD=1)
    assert r.returncode == 0, r.stderr
    assert "--gate2-promote-z" not in chain_lines(r.stderr, run)[0]
    assert "watchdog: cap cancels running jobs on, equal floor relative; gate2 promote z 0 (d >= 0 promotes" in r.stdout
    r = runs.run(which, DRY_RUN=1, BUILD=1, GATE2_PROMOTE_Z="1.645", CAP_CANCEL_RUNNING=0, EQUAL_FLOOR="abs",
                 RUN=run + "z")
    assert r.returncode == 0, r.stderr
    assert " --gate2-promote-z 1.645 WORKERS=3" in chain_lines(r.stderr, run + "z")[0] or \
        "--gate2-promote-z 1.645" in chain_lines(r.stderr, run + "z")[0]
    assert "cap cancels running jobs off (pending only), equal floor 0.40 absolute; gate2 promote z 1.645" in r.stdout


def test_strength_pass_anchor_and_mass_weight_can_be_switched_off(runs):
    r = runs.run(STRENGTH, DRY_RUN=1, BUILD=1, PASS_ANCHOR=0, MASS_WEIGHT=0, RUN="strength1np")
    assert r.returncode == 0, r.stderr
    flags = runs.S.replace(" --pass-anchor-weight 1 --non-pass-mass-weight", "")
    assert f"WAVE2_EXTRA={flags} WORKERS=3" in chain_lines(r.stderr, "strength1np")[0]
    r = runs.run(STRENGTH, DRY_RUN=1, BUILD=1, PASS_ANCHOR="0.5", RUN="strength1h")
    assert "--pass-anchor-weight 0.5 --non-pass-mass-weight" in chain_lines(r.stderr, "strength1h")[0]
