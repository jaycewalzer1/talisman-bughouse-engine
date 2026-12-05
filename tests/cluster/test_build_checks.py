"""The PACE build checks, the combined run and the SPRT wrapper (docs/time_strength_runs.md section 12):
cluster/queue_build_checks.sh, cluster/build_check.sbatch, cluster/build_checks_status.py,
cluster/launch_combined_run.sh, cluster/queue_all_runs.sh, cluster/sprt_repeat.sh, cluster/anchor_stop_rule.py and
the watchdog's ANCHOR_STOP, against the fake Slurm and the fake engines / wave2-hivemind python of
test_real_pilot.py. Nothing runs on a GPU.
    .venv/bin/python -m pytest tests/cluster/test_build_checks.py -q
"""

import json
import os
import subprocess
import sys

import pytest

from test_league_pilot import FAKE, REPO, W2, run_watchdog, script
from test_real_pilot import chain_lines
from test_strength_time_runs import Runs

CLUSTER = os.path.join(REPO, "cluster")
QUEUE = os.path.join(CLUSTER, "queue_build_checks.sh")
CHECK = os.path.join(CLUSTER, "build_check.sbatch")
STATUS = os.path.join(CLUSTER, "build_checks_status.py")
COMBINED = os.path.join(CLUSTER, "launch_combined_run.sh")
QUEUE_ALL = os.path.join(CLUSTER, "queue_all_runs.sh")
SPRT_REPEAT = os.path.join(CLUSTER, "sprt_repeat.sh")
ANCHOR_RULE = os.path.join(CLUSTER, "anchor_stop_rule.py")
# every flag the launchers and the provisional features need (the fake rl-loop prints them for any command, so the
# allowlist read of queue_build_checks.sh finds the engine flags in it too)
LOOP = ("--real-rules --wide --pace --league --think-labels --gate2 --gate2-rule --gate2-game-rules --train-heads "
        "--wait-head --engine-wait-head --kl-anchor-weight --league-fixed-model --selfplay-engine-args "
        "--surprise-weight --record-prior --final-material-head --final-material-weight --human-data --human-weight "
        "--variance-scaled-cpuct --variance-cpuct-scale --enhanced-checks --enhanced-checks-first-visit --deep-fraction --deep-multiplier --forced-playouts-k "
        "--policy-target-pruning")
COMBINED_FLAGS = ("--real-rules --pace --league --think-labels --think-policy --think-weight 0.1 --gate2 --gate2-rule "
                  "equal_first --gate2-game-rules real --league-shares 0.5,0,0.5 --league-fixed-model {FIXED} "
                  "--train-heads all --wait-head --engine-wait-head true --think-timing --kl-anchor-weight 0.05 "
                  "--kl-anchor-model {ANCHOR} --gate2-promote-z 1")
# the launchers' default anchor: the distill's it13 checkpoint (rl-loop's own default, best.pt, is not on PACE)
IT13_PT = os.path.join(REPO, "third_party", "wave2-hivemind", "artifacts", "distill", "twin-s-clock-it13",
                       "twin-s-clock-it13.pt")

pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(W2, ".git")), reason="no wave2-hivemind checkout")


class Checks(Runs):
    def __init__(self, tmp):
        super().__init__(tmp)
        self.loop(LOOP)
        self.C = COMBINED_FLAGS.format(FIXED=tmp / "wide.onnx", ANCHOR=IT13_PT)
        self.env.update({"CHECKS_REF": str(tmp / "ref"), "CHECKS_PY": str(tmp / "py"),
                         "CHECKS_ROOT": str(tmp / "checks"), "FICS_DATA": str(tmp / "no_fics"),
                         "BUDGET_SPENDABLE": ""})
        for key in ("EXTRA_ON", "LONG", "HUMAN_DATA", "ANCHOR_READS", "SELFPLAY_WITH_THINK", "CHECKS", "STAMP",
                    "COMBINED_PILOT", "SPRT_REPEAT_SBATCH", "NO_CHECKS", "CHECKS_DIR"):
            self.env.pop(key, None)


@pytest.fixture
def checks(tmp_path):
    return Checks(tmp_path)


# ------------------------------------------------------------------ launch_combined_run.sh

def test_combined_dry_run(checks):
    r = checks.run(COMBINED, DRY_RUN=1, BUILD=1)
    assert r.returncode == 0, r.stderr
    chain = chain_lines(r.stderr, "combined1")
    assert len(chain) == 3  # ITERS 3: (3 + 1) / 2 + 1 jobs
    assert chain[0].startswith(f"DRY_RUN env MAX_ITER=3 RUN=combined1 RUNS_DIR={checks.runs} WIDE=1 ITERS=2 "
                               f"GAMES_PER_ITER=10000 WAVE2_EXTRA={checks.C} WORKERS=3 SEGMENT_GAMES=500 sbatch")
    assert "-J lb_combined1 " in r.stderr and "-J tg_combined1 " in r.stderr
    assert "gpu_hours 130" in r.stdout and "gate2 equal_first z 1" in r.stdout
    assert "anchors: it5, it10, ... 400 games at 120 s vs stock upstream-it13, real rules" in r.stdout
    assert "off: cpuct_factor, first_visit_checks, playout_cap, forced_playouts, record_prior, surprise, aux_heads, " \
           "human_data" in r.stdout
    (call,) = checks.gate2_calls()
    assert call.split()[1:3] == ["incumbent", str(checks.tmp / "wide.onnx")] and "GATE2_RULES=real" in call
    assert checks.jobs() == {} and not checks.runs.exists()


def test_combined_long_and_features(checks, tmp_path):
    fics = tmp_path / "fics"
    fics.mkdir()
    r = checks.run(COMBINED, DRY_RUN=1, BUILD=1, LONG=1, GPU_HOURS=1000, EXTRA_ON="surprise aux_heads human_data",
                   HUMAN_DATA=fics, RUN="combined1l")
    assert r.returncode == 0, r.stderr
    chain = chain_lines(r.stderr, "combined1l")
    assert len(chain) == 14 and "MAX_ITER=25 " in chain[0]  # LONG: 25 iterations, 13 + 1 jobs
    assert (f"{checks.C} --surprise-weight 0.5 --final-material-head --final-material-weight 0.1 --human-data {fics} "
            f"--human-weight 0.1 WORKERS=3") in chain[0]
    assert "gpu_hours 1000" in r.stdout and "(LONG 1)" in r.stdout


def test_combined_fake_launch_carries_anchors_and_engine_args(checks):
    """Not dry: the watchdog's anchor settings and SELFPLAY_ENGINE_ARGS reach launch_full_run.sh's environment (and
    so the watchdog's and the chain's)."""
    launch = script(checks.tmp / "launch_full_run.sh", f"""
env | grep -E '^(RUN|WAVE2_EXTRA|ITERS|GPU_HOURS|CHAIN|ANCHOR[A-Z_]*|SELFPLAY_ENGINE_ARGS|EQUAL_FLOOR|CAP_CANCEL_RUNNING|WAIT_PROBE)=' | sort > {checks.calls}/env_$RUN
mkdir -p "$FULL_RUNS/$RUN" && echo "config custom  engine x" > "$FULL_RUNS/$RUN/launch_settings.txt"
""")
    b = subprocess.run(["sbatch", "--parsable", "-J", "lb_other", str(checks.tmp / "think.sbatch")], env=checks.env,
                       capture_output=True, text=True, check=True).stdout.strip()
    r = checks.run(COMBINED, BUILD_ID=b, PILOT_LAUNCH=launch, EXTRA_ON="playout_cap forced_playouts",
                   SELFPLAY_WITH_THINK=1)
    assert r.returncode == 0, r.stderr
    env = dict(l.split("=", 1) for l in (checks.calls / "env_combined1").read_text().splitlines())
    assert env["ANCHORS"] == "upstream-it13" and env["ANCHOR_EVERY"] == "5" and env["ANCHOR_RULES"] == "real"
    assert env["ANCHOR_STOP"] == "1" and env["ANCHOR_GAMES"] == "400" and env["ANCHOR_PARTS"] == "2"
    assert env["SELFPLAY_ENGINE_ARGS"] == ("--deep-fraction 0.125 --deep-multiplier 4 --forced-playouts-k 2 "
                                           "--policy-target-pruning true")
    assert env["WAVE2_EXTRA"] == checks.C and env["CAP_CANCEL_RUNNING"] == "1" and env["EQUAL_FLOOR"] == "relative"
    (tg,) = [n for n, j in checks.jobs().items() if j["name"] == "tg_combined1"]
    assert 'WAIT_PROBE="1"' in (checks.q / f"{tg}.env").read_text()
    r = checks.run(COMBINED, BUILD_ID=b, PILOT_LAUNCH=launch, ANCHOR_READS=0, RUN="combined1n")
    env = dict(l.split("=", 1) for l in (checks.calls / "env_combined1n").read_text().splitlines())
    assert env["ANCHOR_STOP"] == "0" and env["ANCHORS"] == "" and env["SELFPLAY_ENGINE_ARGS"] == ""


@pytest.mark.parametrize("settings, message", [
    ({"GPU_HOURS": 151}, "GPU_HOURS 151 > 150 without LONG=1"),
    ({"GPU_HOURS": 3601, "LONG": 1}, "GPU_HOURS 3601 > 3600 even with LONG=1"),
    ({"EXTRA_ON": "nonsense"}, "unknown feature 'nonsense'"),
    ({"EXTRA_ON": "forced_playouts"}, "EXTRA_ON forced_playouts: rl-loop refuses --selfplay-engine-args and --record-prior with --think-labels"),
    ({"EXTRA_ON": "surprise record_prior"}, "EXTRA_ON record_prior: rl-loop refuses"),
    ({"EXTRA_ON": "human_data"}, "needs HUMAN_DATA"),
    ({"EXTRA_ON": "human_data", "HUMAN_DATA": "/nowhere/fics"}, "does not exist"),
    ({"EXTRA": "--train-heads strength"}, "EXTRA sets --train-heads"),
    ({"EXTRA": "--surprise-weight 0.2"}, "EXTRA sets --surprise-weight"),
    ({"EXTRA": "--selfplay-engine-args x"}, "EXTRA sets --selfplay-engine-args"),
    ({"EXTRA": "--hybrid"}, "EXTRA sets --hybrid"),  # the pilot's own refusal
    ({"KL_ANCHOR": "x"}, "KL_ANCHOR is a number"),
    ({"LONG": 2}, "LONG is 0 or 1"),
    ({"BUILD": 1, "BUILD_ID": "4242"}, "leave BUILD=0"),
])
def test_combined_refusals(checks, settings, message):
    r = checks.run(COMBINED, DRY_RUN=1, **settings)
    assert r.returncode != 0 and message in r.stderr, r.stderr
    assert chain_lines(r.stderr, "combined1") == [] and checks.gate2_calls() == []


def test_combined_refuses_features_the_pin_lacks(checks):
    checks.loop(LOOP.replace(" --final-material-head --final-material-weight", ""))
    r = checks.run(COMBINED, DRY_RUN=1, BUILD=1, EXTRA_ON="aux_heads")
    assert r.returncode == 1 and "lists no --final-material-head --final-material-weight" in r.stderr


# ------------------------------------------------------------------ queue_build_checks.sh

def test_queue_build_checks_dry_run(checks):
    checks.loop(LOOP.replace(" --record-prior", "").replace(" --variance-scaled-cpuct", ""))
    r = checks.run(QUEUE, DRY_RUN=1, STAMP="20261201-1200")
    assert r.returncode == 0, r.stderr
    out, err = r.stdout, r.stderr
    assert "-J bc_build " in err and "--dependency=afterok" not in err.split("-J bc_build ")[0].splitlines()[-1]
    build = next(l for l in out.splitlines() if l.startswith("build: ")).split()[1]
    for c in ("wait_head", "parity", "selfplay_bench", "twin_m", "hoarding", "sprt"):
        line = next(l for l in err.splitlines() if f"-J bc_{c} " in l)
        assert f"--dependency=afterok:{build} --kill-on-invalid-dep=yes" in line, line
    assert "--gres" not in next(l for l in err.splitlines() if "-J bc_sprt " in l)  # CPU only
    # the three mini runs: their chains wait on the check build, their result jobs (CPU) on the chains
    for run in ("bc202612011200_s", "bc202612011200_t", "bc202612011200_c"):
        assert len(chain_lines(err, run)) == 1, run
    assert "--dependency=afterany:" in next(l for l in err.splitlines() if "-J bc_mini_combined " in l)
    # features the fake pin lacks: FAIL lines, left out of their mini run; no FICS file here: SKIP
    assert "feature_cpuct_factor: FAIL (not in the pin: rl-loop's --selfplay-engine-args allowlist has no --variance-scaled-cpuct)" in out
    assert "feature_record_prior: FAIL (not in the pin: rl-loop lists no --record-prior)" in out
    assert "human_data: SKIP (no FICS file at" in out
    (s_chain,) = chain_lines(err, "bc202612011200_s")
    assert "GAMES_PER_ITER=200 " in s_chain and "MAX_ITER=1 " in s_chain and "--train-heads strength" in s_chain
    (c_chain,) = chain_lines(err, "bc202612011200_c")
    assert "--surprise-weight 0.5 --final-material-head --final-material-weight 0.1 WORKERS=1" in c_chain
    assert "--gate2-promote-z 1 --surprise-weight 0.5 WORKERS=1" in s_chain  # record-prior missing in this pin
    assert "--record-prior" not in c_chain and "--human-data" not in c_chain
    est = next(l for l in out.splitlines() if l.startswith("estimate (GPU-hours):"))
    assert est.endswith("total about 36.5 (the minis are capped at 10 each by their watchdogs)")
    assert "warning: the estimate is over 40" not in err
    assert not (checks.tmp / "checks").exists() and checks.jobs() == {}


def test_queue_build_checks_on_the_fake_slurm(checks):
    """Not dry, with stand-in launchers: one build, every check after it, a result job per mini run after its chain,
    the round's files; then the status tool reads it."""
    stub = script(checks.tmp / "launch.sh", """
echo "launch $RUN BUILD_ID=$BUILD_ID ITERS=$ITERS SELFPLAY=${SELFPLAY_ENGINE_ARGS:-} EXTRA_ON=${EXTRA_ON:-} EXTRA=${EXTRA:-}" >> "$CALLS/launches"
sbatch --parsable -J "full_$RUN" --dependency="afterok:$BUILD_ID,singleton" "$CALLS/../think.sbatch" >/dev/null
""")
    r = checks.run(QUEUE, STAMP="s1", NO_PULL="1", BC_STRENGTH=stub, BC_TIME=stub, BC_COMBINED=stub,
                   CALLS=checks.calls)
    assert r.returncode == 0, r.stdout + r.stderr
    jobs = checks.jobs()
    by = {j["name"]: (n, j) for n, j in jobs.items()}
    b, build = by["bc_build"]
    assert build["dep"] == ""
    for c in ("wait_head", "parity", "selfplay_bench", "twin_m", "hoarding", "sprt"):
        assert by[f"bc_{c}"][1]["dep"] == f"afterok:{b}", c
    for c, run in (("mini_strength", "s1_s"), ("mini_time", "s1_t"), ("mini_combined", "s1_c")):
        chain_id = by[f"full_bcs1_{run[-1]}"][0]
        assert by[f"bc_{c}"][1]["dep"] == f"afterany:{chain_id}"
    mt = (checks.q / f"{by['bc_mini_time'][0]}.env").read_text()
    assert f'RUN_ROOT="{checks.runs}/bcs1_t"' in mt and 'EXPECT="--train-heads time|--wait-head|--think-timing"' in mt
    assert f'DIR="{checks.tmp}/checks/s1"' in (checks.q / f"{b}.env").read_text()
    launches = (checks.calls / "launches").read_text()
    assert f"launch bcs1_s BUILD_ID={b} ITERS=1 SELFPLAY=--variance-scaled-cpuct true --variance-cpuct-scale 0.85 --enhanced-checks 0.1 " \
           "--enhanced-checks-first-visit true " \
           "--deep-fraction 0.125 --deep-multiplier 4 --forced-playouts-k 2 --policy-target-pruning true EXTRA_ON= " \
           "EXTRA=--record-prior --surprise-weight 0.5" in launches
    assert "launch bcs1_c BUILD_ID=" in launches and "EXTRA_ON=surprise aux_heads EXTRA=" in launches
    d = checks.tmp / "checks" / "s1"
    assert (d / "pin.txt").read_text().strip() == (checks.tmp / "ref").read_text().strip()
    assert (d / "human_data.result").read_text().startswith("SKIP\thuman_data\t0\tno FICS file")
    tsv = dict(l.split("\t") for l in (d / "jobs.tsv").read_text().splitlines())
    assert tsv["build"] == b and tsv["mini_time_run"] == "bcs1_t"
    # the status: nothing finished yet -> RUNNING (exit 2); then results
    env = {**checks.env}
    s = subprocess.run([sys.executable, STATUS, str(d)], env=env, capture_output=True, text=True, cwd=REPO)
    assert s.returncode == 2 and "overall: RUNNING" in s.stdout, s.stdout + s.stderr
    for c in ("build", "wait_head", "parity", "twin_m", "hoarding", "sprt", "mini_strength", "mini_time",
              "mini_combined"):
        (d / f"{c}.result").write_text(f"PASS\t{c}\t60\tok\n")
    (d / "selfplay_bench.result").write_text("PASS\tselfplay_bench\t1800\t512.5 games/GPU-h end to end, 540 steady\n")
    s = subprocess.run([sys.executable, STATUS, str(d)], env=env, capture_output=True, text=True, cwd=REPO)
    assert s.returncode == 0 and "overall: PASS" in s.stdout and "--rate-per-hour-r 512.5" in s.stdout, s.stdout
    (d / "feature_aux_heads.result").write_text("FAIL\tfeature_aux_heads\t0\tnot in the pin\n")
    s = subprocess.run([sys.executable, STATUS, str(d)], env=env, capture_output=True, text=True, cwd=REPO)
    assert s.returncode == 1 and "overall: FAIL" in s.stdout
    s = subprocess.run([sys.executable, STATUS, str(d), "--core"], env=env, capture_output=True, text=True, cwd=REPO)
    assert s.returncode == 0
    s = subprocess.run([sys.executable, STATUS, str(d), "--build-id"], env=env, capture_output=True, text=True, cwd=REPO)
    assert s.stdout.strip() == b


def test_queue_build_checks_refusals(checks):
    env = {k: v for k, v in checks.env.items() if k != "NO_PULL"}
    subprocess.run(["sbatch", "--parsable", "-J", "full_other", str(checks.tmp / "think.sbatch")], env=env,
                   check=True, capture_output=True)
    r = subprocess.run(["bash", QUEUE], env=env, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and "jobs of yours are queued (full_other )" in r.stderr
    r = checks.run(QUEUE, DRY_RUN=1, CHECKS="build nonsense")
    assert r.returncode == 1 and "unknown check 'nonsense'" in r.stderr
    (checks.tmp / "checks" / "x").mkdir(parents=True)
    r = checks.run(QUEUE, DRY_RUN=1, STAMP="x")
    assert r.returncode == 1 and "exists: pick another STAMP" in r.stderr


# ------------------------------------------------------------------ build_check.sbatch

def test_build_check_mini_reads_the_markers(tmp_path):
    root = tmp_path / "run"
    st = root / "runs" / "rl-it1" / "stages"
    st.mkdir(parents=True)
    d = tmp_path / "checks"
    d.mkdir()
    env = {**os.environ, "DIR": str(d), "RUN_ROOT": str(root), "CHECK": "mini_strength",
           "EXPECT": "--train-heads strength|--forced-playouts-k"}
    env.pop("SLURM_JOB_ID", None)
    r = subprocess.run(["bash", CHECK], env=env, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and (d / "mini_strength.result").read_text().startswith("FAIL\tmini_strength\t")
    (st / "iteration.done").write_text("{}")
    (st / "train.done").write_text(json.dumps({"heads_trainer_args": ["--train-heads", "strength", "--pass-anchor-weight", "1.0"]}))
    (st / "gate2.done").write_text(json.dumps({"reason": "no equal gain [equal_first]: ..."}))
    r = subprocess.run(["bash", CHECK], env=env, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and "no marker carries: --forced-playouts-k" in (d / "mini_strength.result").read_text()
    seg = root / "runs" / "rl-it1" / "selfplay" / "seg00"
    seg.mkdir(parents=True)
    (seg / "segment.done").write_text(json.dumps({"selfplay_engine_args": "--forced-playouts-k 2"}))
    r = subprocess.run(["bash", CHECK], env=env, capture_output=True, text=True, cwd=REPO)
    line = (d / "mini_strength.result").read_text()
    assert r.returncode == 0 and line.startswith("PASS\tmini_strength\t") and "gate: no equal gain" in line, line


@pytest.mark.parametrize("check, needle", [
    ("build", "cluster/build.sh && . cluster/env.sh && bash cluster/build_sp1.sh"),
    ("wait_head", "WAIT_PROBE=1 WAIT_FP16=1 bash cluster/think_gain_check.sbatch"),
    ("parity", "cluster/engine_parity.py compare --model"),
    ("selfplay_bench", "bash cluster/real_selfplay_bench.sbatch"),
    ("twin_m", "bash cluster/twin_m_probe.sbatch"),
    ("hoarding", "RULES=real"),
    ("sprt", "bash cluster/sprt_repeat.sh"),
])
def test_build_check_dry_run_prints_the_command(tmp_path, check, needle):
    env = {**os.environ, "DIR": str(tmp_path), "CHECK": check, "DRY_RUN": "1"}
    env.pop("SLURM_JOB_ID", None)
    r = subprocess.run(["bash", CHECK], env=env, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and r.stdout.startswith(f"DRY_RUN {check}:"), r.stdout + r.stderr
    assert needle in r.stdout.replace("\\ ", " ").replace("\\", ""), r.stdout
    assert not (tmp_path / f"{check}.result").exists()


def test_think_gain_check_wait_fp16_is_opt_in_and_needs_the_wait_probe():
    env = {**os.environ, "DRY_RUN": "1"}
    r = subprocess.run(["bash", os.path.join(CLUSTER, "think_gain_check.sbatch")], env={**env, "WAIT_PROBE": "1"},
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and "wait_compare" in r.stdout and "fp16" not in r.stdout
    r = subprocess.run(["bash", os.path.join(CLUSTER, "think_gain_check.sbatch")],
                       env={**env, "WAIT_PROBE": "1", "WAIT_FP16": "1"}, capture_output=True, text=True, cwd=REPO)
    assert "wait_fp16: " in r.stdout and "convert_onnx_fp16.py" in r.stdout
    assert "--wait-probe" in r.stdout and "wait-probe-fp16.onnx --wait-reference" in r.stdout
    r = subprocess.run(["bash", os.path.join(CLUSTER, "think_gain_check.sbatch")], env={**env, "WAIT_FP16": "1"},
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2 and "WAIT_FP16=1 needs WAIT_PROBE=1" in r.stderr


def test_engine_parity_compare_with_fake_engines(tmp_path):
    """Two fake engines print the same policy (bit-exact) and a third another value (differs)."""
    def engine(name, value):
        return script(tmp_path / name, f"""
while read -r line; do
  case "$line" in
    uci) echo uciok ;;
    policy) echo "Value: {value}"; echo "WDL: 0.5 0.2 0.3"; echo "Board A"; echo "e2e4: 0.6"; echo "d2d4: 0.4" ;;
    isready) echo readyok ;;
    quit) exit 0 ;;
  esac
done
""")
    model = tmp_path / "net.onnx"
    model.write_bytes(b"x")
    a, b, c = engine("a", "0.25"), engine("b", "0.25"), engine("c", "0.2501")
    run = lambda *bins: subprocess.run([os.path.join(REPO, ".venv", "bin", "python"), os.path.join(CLUSTER, "engine_parity.py"),
                                        "compare", "--model", str(model), "--positions", "5", "--out", str(tmp_path / "out"),
                                        *sum((["--binary", str(x)] for x in bins), [])],
                                       capture_output=True, text=True, cwd=REPO)
    r = run(a, b)
    assert r.returncode == 0 and "5/5 bit-exact" in r.stdout, r.stdout + r.stderr
    r = run(a, b, c)
    assert r.returncode == 1 and "parity compare: FAIL" in r.stdout
    pairs = json.loads((tmp_path / "out" / "parity.json").read_text())["pairs"]
    assert [p["exact"] for p in pairs] == [5, 0] and abs(pairs[1]["max_diff"] - 1e-4) < 1e-9


# ------------------------------------------------------------------ queue_all_runs.sh

def round_dir(checks, status="PASS"):
    d = checks.tmp / "checks" / "r1"
    d.mkdir(parents=True)
    (d / "pin.txt").write_text((checks.tmp / "ref").read_text())
    (d / "checks.txt").write_text("build parity\n")
    (d / "jobs.tsv").write_text("build\t5555\nparity\t5556\n")
    (d / "build.result").write_text("PASS\tbuild\t60\tok\n")
    (d / "parity.result").write_text(f"{status}\tparity\t60\tx\n")
    (d / "feature_aux_heads.result").write_text("FAIL\tfeature_aux_heads\t0\tnot in the pin\n")
    return d


def test_queue_all_runs_dry_from_the_checked_build(checks):
    d = round_dir(checks)
    r = checks.run(QUEUE_ALL, DRY_RUN=1, CHECKS_DIR=d, BUDGET_SPENDABLE=6700, QA_RESCORE=script(checks.tmp / "rs.sh",
                   'echo "rescore DRY_RUN=$DRY_RUN dep=${SBATCH_DEPENDENCY:-}"'))
    assert r.returncode == 0, r.stdout + r.stderr
    assert f"checks: {d} passed" in r.stdout and "shared build 5555" in r.stdout
    assert ("budget: caps strength1 130 + time1 130 + combined1 1000 + combinedvo 1000 + rescore 21 + reserve 30 = "
            "2311 of 6700 spendable") in r.stdout
    for run, n in (("strength1", 2), ("time1", 2), ("combined1", 14), ("combinedvo", 14)):
        chain = chain_lines(r.stderr, run)
        assert len(chain) == n, (run, len(chain))
    assert "lb_" not in r.stderr  # no build: all three wait on the checked one
    assert "MAX_ITER=25 " in chain_lines(r.stderr, "combined1")[0]
    # trained against the original: 19 of 20 segments vs fixed it13 (rl-loop keeps one self-play segment)
    assert "--league-shares 0.05,0,0.95 " in chain_lines(r.stderr, "combinedvo")[0]
    assert "--league-shares 0.5,0,0.5 " in chain_lines(r.stderr, "combined1")[0]
    assert "gpu_hours 1000" in r.stdout and "rescore DRY_RUN=1 dep=afterok:5555" in r.stdout


def test_queue_all_runs_time_long_alone(checks):
    d = round_dir(checks)
    r = checks.run(QUEUE_ALL, DRY_RUN=1, CHECKS_DIR=d, BUDGET_SPENDABLE=6700, RUNS="timelong1 rescore",
                   QA_RESCORE=script(checks.tmp / "rs.sh", 'echo "rescore DRY_RUN=$DRY_RUN"'))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "budget: caps timelong1 1000 + rescore 21 + reserve 30 = 1051 of 6700 spendable" in r.stdout
    chain = chain_lines(r.stderr, "timelong1")
    assert len(chain) == 14 and "MAX_ITER=25 " in chain[0] and "--train-heads time" in chain[0]
    for run in ("strength1", "time1", "combined1", "combinedvo"):
        assert chain_lines(r.stderr, run) == [], run
    assert "queued from build 5555: timelong1 (LONG, 1000, 25 iterations), rescore (~21)" in r.stdout
    r = checks.run(QUEUE_ALL, DRY_RUN=1, NO_CHECKS=1, BUDGET_SPENDABLE=6700, RUNS="timelong1")
    assert r.returncode == 1 and "builds through strength1" in r.stderr


def test_queue_all_runs_refusals(checks):
    d = round_dir(checks, status="FAIL")
    r = checks.run(QUEUE_ALL, DRY_RUN=1, CHECKS_DIR=d, BUDGET_SPENDABLE=6700)
    assert r.returncode == 1 and "have not all passed" in r.stderr
    (d / "parity.result").write_text("PASS\tparity\t60\tx\n")
    r = checks.run(QUEUE_ALL, DRY_RUN=1, CHECKS_DIR=d, BUDGET_SPENDABLE=1000)
    assert r.returncode == 1 and "2311 GPU-hours needed, 1000 spendable" in r.stderr
    r = checks.run(QUEUE_ALL, DRY_RUN=1, CHECKS_DIR=d, BUDGET_SPENDABLE=1000, V_HOURS=0)
    assert r.returncode == 1 and "1311 GPU-hours needed, 1000 spendable" in r.stderr  # V_HOURS=0: no combinedvo
    (d / "pin.txt").write_text("0" * 40 + "\n")
    r = checks.run(QUEUE_ALL, DRY_RUN=1, CHECKS_DIR=d, BUDGET_SPENDABLE=6700)
    assert r.returncode == 1 and "check again" in r.stderr
    assert chain_lines(r.stderr, "combined1") == []


# ------------------------------------------------------------------ sprt_repeat.sh

def test_sprt_repeat_calls_until_decided(tmp_path):
    out = tmp_path / "match"
    out.mkdir()
    harness = script(tmp_path / "h.sh", f'n=$(( $(cat {tmp_path}/n 2>/dev/null || echo 0) + 1 )); echo $n > {tmp_path}/n\n'
                                        f'[ "$n" -ge 3 ] && touch "$1/done"\necho "call $n $*"\n')
    st = script(tmp_path / "st", 'echo "status of $2: accept"')
    env = {**os.environ, "SPRT_MATCH_SCRIPT": str(harness), "SPRT_STATUS_PY": str(st), "SPRT_REPEAT_INTERVAL": "0"}
    r = subprocess.run(["bash", SPRT_REPEAT, str(out), "c.onnx", "k.onnx"], env=env, capture_output=True, text=True,
                       cwd=REPO)
    assert r.returncode == 0 and "decided after 3 calls" in r.stdout and "status of" in r.stdout, r.stdout + r.stderr
    assert "call 3 " + str(out) + " c.onnx k.onnx" in r.stdout


def test_sprt_repeat_failures_cap_dry_and_sbatch(tmp_path):
    out = tmp_path / "match"
    out.mkdir()
    fail = script(tmp_path / "f.sh", "exit 1\n")
    env = {**os.environ, "SPRT_MATCH_SCRIPT": str(fail), "SPRT_STATUS_PY": "/usr/bin/true", "SPRT_REPEAT_INTERVAL": "0"}
    r = subprocess.run(["bash", SPRT_REPEAT, str(out), "c", "k"], env=env, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 1 and "3 failures in a row" in r.stderr
    ok = script(tmp_path / "ok.sh", "echo called DRY_RUN=${DRY_RUN:-0}\n")
    r = subprocess.run(["bash", SPRT_REPEAT, str(out), "c", "k"], env={**env, "SPRT_MATCH_SCRIPT": str(ok),
                       "SPRT_REPEAT_MAX_HOURS": "0"}, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 3 and "0 h and not decided" in r.stderr
    r = subprocess.run(["bash", SPRT_REPEAT, str(out), "c", "k"], env={**env, "SPRT_MATCH_SCRIPT": str(ok),
                       "DRY_RUN": "1"}, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and r.stdout.count("called DRY_RUN=1") == 1 and "would call" in r.stdout
    r = subprocess.run(["bash", SPRT_REPEAT, str(out), "c", "k"], env={**env, "SPRT_REPEAT_SBATCH": "1", "DRY_RUN": "1"},
                       capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0 and "sbatch --parsable -J sprtw_match" in r.stdout and "cluster/sprt_repeat.sh" in r.stdout
    r = subprocess.run(["bash", SPRT_REPEAT, str(out)], env=env, capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 2 and "usage" in r.stderr


# ------------------------------------------------------------------ anchor stop rules

sys.path.insert(0, CLUSTER)
import anchor_stop_rule  # noqa: E402


@pytest.mark.parametrize("rows, fires", [
    ([], None),
    ([(5, 0.45), (10, 0.47), (15, 0.49)], None),                          # rising
    ([(5, 0.45), (10, 0.50), (15, 0.49), (20, 0.48)], None),              # two not above the best
    ([(5, 0.45), (10, 0.50), (15, 0.49), (20, 0.48), (25, 0.50)], "flat"),  # three (equal is not above)
    ([(5, 0.45), (10, 0.50), (15, 0.43)], "drop"),                        # 0.07 below the best
    ([(5, 0.45), (10, 0.50), (15, 0.45)], None),                          # 0.05 below: not yet
])
def test_anchor_stop_rule(rows, fires):
    why = anchor_stop_rule.verdict(rows, 3, 0.06)
    assert (why is None) if fires is None else why.startswith(f"anchor {fires} rule"), why


def anchors(root, scores, anchor="upstream-it13"):
    for it, s in scores.items():
        d = root / "anchors" / f"it{it}" / anchor
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"score": s}))


def test_anchor_stop_rule_cli(tmp_path):
    anchors(tmp_path, {5: 0.45, 10: 0.52, 15: 0.44})
    py = os.path.join(REPO, ".venv", "bin", "python")
    r = subprocess.run([py, ANCHOR_RULE, str(tmp_path), "--verbose"], capture_output=True, text=True)
    assert r.returncode == 0 and "revert to it10's network" in r.stdout and "it15 0.440" in r.stdout
    r = subprocess.run([py, ANCHOR_RULE, str(tmp_path), "--anchor", "hybrid-it13"], capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout == ""


def test_watchdog_anchor_stop_is_opt_in(tmp_path):
    rows = ["full_league1|3600|billing=6,cpu=6,gres/gpu=1"]
    anchors(tmp_path / "a" / "full" / "league1", {5: 0.45, 10: 0.50, 15: 0.49, 20: 0.48, 25: 0.47})
    (tmp_path / "a").mkdir(exist_ok=True)
    r, log, states = run_watchdog(tmp_path / "a", rows, 1000)
    assert r.returncode == 0 and "STOP" not in log  # without ANCHOR_STOP: as before
    (tmp_path / "b").mkdir()
    anchors(tmp_path / "b" / "full" / "league1", {5: 0.45, 10: 0.50, 15: 0.49, 20: 0.48, 25: 0.47})
    r, log, states = run_watchdog(tmp_path / "b", rows, 1000, ANCHOR_STOP="1")
    assert r.returncode == 0, r.stderr
    assert "STOP at the cap: anchor flat rule: 3 reads in a row not above the best it10 0.500" in log
    root = tmp_path / "b" / "full" / "league1"
    assert (root / "STOP_WORKERS").exists() and (root / "anchors" / "STOP_RULE").read_text().startswith("anchor flat")
    assert states["g2_league1_0123abcd_equal_p1"] == "CANCELLED" and states["full_other"] == "PENDING"


def test_anchor_match_real_rules(tmp_path):
    """launch_anchor_match.sh ANCHOR_RULES=real: the parts play RULES=real and config.json records it; a v3 call on
    that iteration is refused."""
    REPO_RUNS = os.path.join(REPO, "runs")
    os.makedirs(REPO_RUNS, exist_ok=True)
    import tempfile
    run = tempfile.mkdtemp(prefix=".anchor_test.", dir=REPO_RUNS)
    try:
        it = os.path.join(run, "runs", "rl-it5")
        os.makedirs(os.path.join(it, "stages"))
        os.makedirs(os.path.join(it, "models"))
        open(os.path.join(it, "stages", "iteration.done"), "w").write("{}")
        pin = subprocess.run(["git", "-C", W2, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        open(os.path.join(run, "launch_settings.txt"), "w").write(f"config custom  engine {pin}\n")
        open(os.path.join(it, "models", "C.onnx"), "wb").write(b"net")
        json.dump({"wave2": {"durative_tree": True}}, open(os.path.join(it, "stages", "match_generator.done"), "w"))
        env = {**os.environ, "FAKE_SLURM_Q": str(tmp_path), "PATH": f"{FAKE}:{os.environ['PATH']}",
               "ANCHORS": "upstream-it13", "ANCHOR_EVERY": "5", "DRY_RUN": "1", "ANCHOR_RULES": "real"}
        r = subprocess.run(["bash", os.path.join(CLUSTER, "launch_anchor_match.sh"), run, "5"], env=env,
                           capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "RULES=real" in r.stdout and "RULES=v3" not in r.stdout
        assert json.load(open(os.path.join(run, "anchors", "it5", "config.json")))["rules"] == "real"
        r = subprocess.run(["bash", os.path.join(CLUSTER, "launch_anchor_match.sh"), run, "5"],
                           env={**env, "ANCHOR_RULES": "v3"}, capture_output=True, text=True, cwd=REPO)
        assert r.returncode == 1 and "started under real rules, not v3" in r.stderr
    finally:
        subprocess.run(["rm", "-r", run])
