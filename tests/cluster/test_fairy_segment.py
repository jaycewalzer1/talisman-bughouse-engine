"""cluster/fairy_segment.sh (docs/custom_engine_spec_v8_exploiters.md 6.3, the X1 contract): arguments
SEGMENT_DIR DATA_DIR GENERATOR SEED GAMES WAVE2_JSON, env FAIRY_K FAIRY_THREADS FAIRY_WORKERS FAIRY_BASE_MS
(FAIRY_BINARY, WAVE2_BINARY), the command it runs, the core check (6.6), a finished segment, exit codes. The script
runs from a scratch repo whose .venv/bin/python is a fake that records its arguments (or the real one for the
complete-segment check), so nothing plays.
    .venv/bin/python -m pytest tests/cluster/test_fairy_segment.py -q
"""

import json
import os
import shutil
import subprocess

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL_PY = os.path.join(REPO, ".venv", "bin", "python")

FAKE_PY = """#!/bin/bash
# fake python: the segment check runs the real one; the generator call is recorded and writes segment.json
if [ "$1" = "-c" ]; then exec "{real}" "$@"; fi
printf '%s\\n' "$PWD" "$@" > "{log}"
seg=""; games=""
while [ $# -gt 0 ]; do case "$1" in --segment-dir) seg="$2" ;; --games) games="$2" ;; esac; shift; done
[ -n "$FAKE_FAIL" ] && exit 3
mkdir -p "$seg" && echo "{{\\"games\\": $games}}" > "$seg/segment.json"
"""


class Seg:
    def __init__(self, tmp):
        self.repo = tmp / "repo"
        (self.repo / "cluster").mkdir(parents=True)
        shutil.copy(os.path.join(REPO, "cluster", "fairy_segment.sh"), self.repo / "cluster")
        (self.repo / ".venv" / "bin").mkdir(parents=True)
        self.log = tmp / "py.log"
        py = self.repo / ".venv" / "bin" / "python"
        py.write_text(FAKE_PY.format(real=REAL_PY, log=self.log))
        py.chmod(0o755)
        fairy = self.repo / "third_party" / "Fairy-Stockfish" / "src"
        fairy.mkdir(parents=True)
        (fairy / "stockfish").write_text("#!/bin/sh\n")
        (fairy / "stockfish").chmod(0o755)
        self.work = tmp / "work"
        self.work.mkdir()
        (self.work / "gen.onnx").write_bytes(b"net")
        (self.work / "wave2.json").write_text("{}")
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("FAIRY_", "WAVE2_")) and k != "DRY_RUN"}

    def cores(self, n):
        for name in ("nproc",):
            (self.bin / name).write_text(f"#!/bin/sh\necho {n}\n")
            (self.bin / name).chmod(0o755)
        self.env["PATH"] = f"{self.bin}:{self.env['PATH']}"

    def call(self, *args, **env):
        args = args or ("seg", "data", "gen.onnx", "1001", "40", "wave2.json")
        return subprocess.run(["bash", str(self.repo / "cluster" / "fairy_segment.sh"), *args],
                              env={**self.env, **{k: str(v) for k, v in env.items()}}, cwd=self.work,
                              capture_output=True, text=True)

    def argv(self):
        lines = self.log.read_text().splitlines()
        return lines[0], lines[1:]


@pytest.fixture
def seg(tmp_path):
    s = Seg(tmp_path)
    s.cores(6)
    return s


pytestmark = pytest.mark.skipif(not os.path.exists(REAL_PY), reason="needs the repo's .venv")


def test_runs_the_generator_with_the_contract_defaults(seg):
    r = seg.call()
    assert r.returncode == 0, r.stderr
    cwd, argv = seg.argv()
    assert os.path.realpath(cwd) == os.path.realpath(seg.repo)  # from the repo root
    w = os.path.realpath(seg.work)
    assert argv[:2] == ["-m", "arena.fairy_selfplay"]
    opts = dict(zip(argv[2::2], argv[3::2]))
    assert os.path.realpath(opts["--segment-dir"]) == f"{w}/seg" and os.path.realpath(opts["--data-dir"]) == f"{w}/data"
    assert os.path.realpath(opts["--generator"]) == f"{w}/gen.onnx"
    assert os.path.realpath(opts["--wave2-json"]) == f"{w}/wave2.json"
    assert (opts["--seed"], opts["--games"], opts["--k"], opts["--threads"], opts["--workers"], opts["--base-ms"]) == \
        ("1001", "40", "110", "2", "1", "60000")
    assert opts["--fairy-binary"].endswith("third_party/Fairy-Stockfish/src/stockfish")
    assert "--wave2-binary" not in opts
    assert json.loads((seg.work / "seg" / "segment.json").read_text()) == {"games": 40}


def test_env_reaches_the_generator(seg, tmp_path):
    fb = tmp_path / "fsf"
    fb.write_text("#!/bin/sh\n")
    fb.chmod(0o755)
    seg.cores(16)
    r = seg.call(FAIRY_K=80, FAIRY_THREADS=3, FAIRY_WORKERS=2, FAIRY_BASE_MS=30000, FAIRY_BINARY=fb,
                 WAVE2_BINARY="/x/hivemind")
    assert r.returncode == 0, r.stderr
    opts = dict(zip(seg.argv()[1][2::2], seg.argv()[1][3::2]))
    assert (opts["--k"], opts["--threads"], opts["--workers"], opts["--base-ms"]) == ("80", "3", "2", "30000")
    assert opts["--fairy-binary"] == str(fb) and opts["--wave2-binary"] == "/x/hivemind"


def test_dry_run_prints_and_runs_nothing(seg):
    r = seg.call(DRY_RUN=1)
    assert r.returncode == 0 and r.stdout.startswith("DRY_RUN .venv/bin/python -m arena.fairy_selfplay ")
    assert not seg.log.exists() and not (seg.work / "seg").exists()


def test_refuses_with_too_few_cores(seg):
    seg.cores(5)
    r = seg.call()
    assert r.returncode == 2 and "need 6 cores, this job has 5" in r.stderr and not seg.log.exists()
    seg.cores(9)
    r = seg.call(FAIRY_WORKERS=2)
    assert r.returncode == 2 and "need 10 cores" in r.stderr


def test_a_complete_segment_exits_zero_at_once(seg):
    (seg.work / "seg").mkdir()
    (seg.work / "seg" / "segment.json").write_text(json.dumps({"games": 40}))
    r = seg.call()
    assert r.returncode == 0 and "is complete" in r.stdout and not seg.log.exists()
    (seg.work / "seg" / "segment.json").write_text(json.dumps({"games": 39}))
    assert seg.call().returncode == 0 and seg.log.exists()  # short: played (resumed) again


def test_failures_and_bad_arguments(seg):
    assert seg.call(FAKE_FAIL=1).returncode == 3  # the generator's exit code reaches rl-loop
    assert seg.call("a", "b").returncode == 2
    assert seg.call("seg", "data", "gen.onnx", "x", "40", "wave2.json").returncode == 2
    assert seg.call(FAIRY_K="fast").returncode == 2
    assert seg.call("seg", "data", "missing.onnx", "1", "40", "wave2.json").returncode == 1
    r = seg.call(FAIRY_BINARY="/nonexistent/stockfish")
    assert r.returncode == 1 and "build_fairy.sh" in r.stderr
