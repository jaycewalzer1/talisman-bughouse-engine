"""Strength plan P0 jobs (docs/strength_plan_2026-11-28.md 3): cluster/real_selfplay_bench.sbatch (real-rules self-play
games per GPU-hour on the wide net) and cluster/twin_m_probe.sbatch (ms/node of an untrained twin-m), dry runs and
the Python steps they call. Nothing runs on PACE or a GPU.
    .venv/bin/python -m pytest tests/cluster/test_p0_jobs.py -q
"""

import json
import os
import shlex
import subprocess
import sys
from importlib import util

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
W2 = os.path.join(REPO, "third_party", "wave2-hivemind")
W2PY = os.path.join(W2, ".venv", "bin", "python")
BENCH = os.path.join(REPO, "cluster", "real_selfplay_bench.sbatch")
PROBE = os.path.join(REPO, "cluster", "twin_m_probe.sbatch")


def sbatch(script, **env):
    e = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    for k in ("OUT", "PACE", "WIDTHS", "BENCH_GAMES", "REAL_EXTRA", "ENGINE", "SIZE", "BASE", "LIKE", "NODES",
              "REPEATS", "WARM_MS", "BAR"):
        e.pop(k, None)
    e.update({k: str(v) for k, v in env.items()})
    return subprocess.run(["bash", script], env=e, capture_output=True, text=True, cwd=REPO)


def commands(r):
    return [shlex.split(line)[1:] for line in r.stdout.splitlines() if line.startswith("DRY_RUN")]


def load(name):
    spec = util.spec_from_file_location(name.replace(".py", ""), os.path.join(REPO, "cluster", name))
    module = util.module_from_spec(spec)
    sys.path.insert(0, os.path.join(REPO, "cluster"))
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- real_selfplay_bench.sbatch

def test_real_bench_dry_run(tmp_path):
    r = sbatch(BENCH, DRY_RUN=1, OUT=tmp_path / "b")
    assert r.returncode == 0, r.stderr
    (cmd,) = commands(r)
    assert cmd[0] == os.path.join(REPO, "third_party", "wave2-hivemind", ".venv", "bin", "python")
    assert cmd[1:] == ["cluster/wave2_selfplay_bench.py", "--wave2-extra=--real-rules", "--width", "wide",
                       "--games", "120", "--parallel-games", "6", "--seed", "7101", "--out", str(tmp_path / "b" / "wide"),
                       "--pace"]
    assert not (tmp_path / "b").exists()


def test_real_bench_settings(tmp_path):
    r = sbatch(BENCH, DRY_RUN=1, OUT=tmp_path / "b", PACE=0, WIDTHS="narrow wide", BENCH_GAMES=30,
               REAL_EXTRA="--real-rules --continuity", ENGINE="/x/hivemind")
    assert r.returncode == 0, r.stderr
    narrow, wide = commands(r)
    assert "--pace" not in narrow and narrow[narrow.index("--width") + 1] == "narrow"
    assert "--wave2-extra=--real-rules --continuity" in narrow
    assert wide[wide.index("--games") + 1] == "30" and wide[-2:] == ["--engine", "/x/hivemind"]
    for bad, message in (({"REAL_EXTRA": "--hybrid"}, "must keep --real-rules"), ({"PACE": 2}, "PACE is 0 or 1"),
                         ({"WIDTHS": "huge"}, "unknown width"), ({"BENCH_GAMES": 0}, "BENCH_GAMES")):
        r = sbatch(BENCH, DRY_RUN=1, OUT=tmp_path / "b", **bad)
        assert r.returncode == 2 and message in r.stderr, (bad, r.stderr)


def test_the_bench_script_needs_one_of_config_and_wave2_extra(tmp_path):
    py = os.path.join(REPO, ".venv", "bin", "python")
    for argv in ([], ["--config", "nodur", "--wave2-extra=--real-rules"]):
        r = subprocess.run([py, "cluster/wave2_selfplay_bench.py", "--out", str(tmp_path / "x"), *argv], cwd=REPO,
                           capture_output=True, text=True)
        assert r.returncode == 2 and "give one of --config and --wave2-extra" in r.stderr


@pytest.mark.skipif(not os.path.exists(W2PY), reason="needs the wave2-hivemind .venv")
def test_the_real_bench_engine_args_are_rl_loops():
    code = """
import json, sys
sys.path.insert(0, "../../cluster")
import wave2_selfplay_bench as b
from hivemind import wave2, league
print(json.dumps({"real": b.engine_args("--real-rules"), "pace": b.pace_args(), "nodur": b.engine_args("--durative-tree false --sit-gate true")}))
"""
    r = subprocess.run([W2PY, "-c", code], cwd=W2, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    real = out["real"]
    pairs = dict(zip(real[::2], real[1::2]))
    assert pairs["--durative-tree"] == "true" and pairs["--sit-gate"] == "false" and pairs["--sit-plane"] == "always"
    assert pairs["--sitoff-ms"] == "0" and pairs["--flag-loss"] == "true"
    assert pairs["--blockable-check-not-mate"] == "true" and pairs["--fifty-move-draw"] == "false"
    assert out["pace"] == ["--pace-k-min", "80", "--pace-k-max", "400", "--pace-ref-k", "110", "--pace-min-nodes",
                           "200", "--pace-max-nodes", "3200"]
    assert "--sit-plane" not in out["nodur"]  # a --config bench is as before


# ---------------------------------------------------------------- twin_m_probe

def test_twin_m_probe_dry_run(tmp_path):
    r = sbatch(PROBE, DRY_RUN=1, OUT=tmp_path / "p")
    assert r.returncode == 0, r.stderr
    make, measure = commands(r)
    assert make[0] == W2PY and make[1:4] == ["cluster/twin_m_probe.py", "make", "--out"]
    assert make[make.index("--size") + 1] == "twin-m"
    assert make[make.index("--like") + 1].endswith("artifacts/distill/twin-s-clock-wide/twin-s-clock-wide.pt")
    assert measure[0] == ".venv/bin/python" and measure[2] == "measure"
    i = measure.index("--models")
    assert measure[i + 1] == str(tmp_path / "p" / "twin-m.onnx")
    assert measure[i + 2].endswith("engine/models/twin-s-clock-wide.onnx")
    assert measure[measure.index("--warm-ms") + 1] == "3000" and measure[measure.index("--repeats") + 1] == "10"
    assert measure[measure.index("--bar") + 1] == "1.2"
    r = sbatch(PROBE, DRY_RUN=1, OUT=tmp_path / "p", NODES="x")
    assert r.returncode == 2 and "NODES must be a whole number" in r.stderr


def test_twin_m_probe_measure_with_a_stub(tmp_path):
    probe = load("twin_m_probe.py")
    calls = []

    def fake(binary, model, nodes, repeats, wave2, warm_ms):
        calls.append((binary, os.path.basename(model), nodes, repeats, wave2, warm_ms))
        return {"ms_per_node": 0.06 if "twin-m" in model else 0.05}

    a, b = tmp_path / "twin-m.onnx", tmp_path / "base.onnx"
    report = probe.measure([str(a), str(b)], str(tmp_path / "out" / "probe.json"), binary="/bin/w2",
                           measure_arm=fake)
    assert calls == [("/bin/w2", "twin-m.onnx", 800, 10, {}, 3000), ("/bin/w2", "base.onnx", 800, 10, {}, 3000)]
    assert report["ratio_to_base"] == [1.2, 1.0] and report["within_bar"] is True
    assert json.loads((tmp_path / "out" / "probe.json").read_text())["ms_per_node"] == [0.06, 0.05]
    assert probe.ratios([0.07, 0.05])["within_bar"] is False


@pytest.mark.skipif(not os.path.exists(W2PY), reason="needs the wave2-hivemind .venv")
@pytest.mark.skipif(not os.path.exists(os.path.join(W2, "artifacts", "distill", "twin-s-clock-wide",
                                                    "twin-s-clock-wide.pt")), reason="needs the wide it13 checkpoint")
def test_twin_m_probe_make(tmp_path):
    r = subprocess.run([W2PY, os.path.join(REPO, "cluster", "twin_m_probe.py"), "make", "--out", str(tmp_path)],
                       cwd=W2, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads((tmp_path / "twin-m.json").read_text())
    assert rec["size"] == "twin-m" and rec["like_size"] == "twin-s" and rec["variant"]["planes_per_board"] == 65
    assert rec["parameters"] > 2 * rec["like_parameters"] * 0.9
    assert (tmp_path / "twin-m.onnx").stat().st_size > 1_000_000


@pytest.mark.skipif(not os.path.exists(W2PY), reason="needs the wave2-hivemind .venv")
def test_the_bench_parses_the_sbatch_flags(tmp_path, monkeypatch):
    """The sbatch's own argv reaches the bench's parser and the engine command (the engine itself is stubbed)."""
    code = """
import json, sys
sys.path.insert(0, "../../cluster")
import wave2_selfplay_bench as b
from hivemind.cli import selfplay
seen = {}
def fake(engine, model, games, seed, data, out, parallel, extra):
    seen["extra"] = extra
    raise SystemExit(0)
selfplay.engine_command = fake
selfplay.one_worker_copy = lambda m: m
selfplay.refresh_copy = lambda a, b: None
try:
    b.main(sys.argv[1:])
except SystemExit:
    pass
print(json.dumps(seen))
"""
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    r = subprocess.run([W2PY, "-c", code, "--wave2-extra=--real-rules", "--width", "wide", "--games", "3", "--pace",
                        "--model", str(model), "--out", str(tmp_path / "o")], cwd=W2, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    extra = json.loads(r.stdout.strip().splitlines()[-1])["extra"]
    assert "--sit-plane" in extra and extra[-10:] == ["--pace-k-min", "80", "--pace-k-max", "400", "--pace-ref-k",
                                                      "110", "--pace-min-nodes", "200", "--pace-max-nodes", "3200"]
