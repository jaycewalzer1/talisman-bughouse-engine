"""cluster/build_workers.sh (docs/strength_plan_2026-11-28.md rank 4): one engine per search-worker count in its own
build dir, DRY_RUN, the stamp, idempotency and bad counts. Runs from a scratch repo with fake git and cmake on PATH;
nothing is built.
    .venv/bin/python -m pytest tests/cluster/test_build_workers.py -q
"""

import os
import shutil
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
COMMIT = "57f90d7aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"


class Build:
    def __init__(self, tmp, diff_quiet=False):
        self.repo = tmp / "repo"
        (self.repo / "cluster").mkdir(parents=True)
        shutil.copy(os.path.join(REPO, "cluster", "build_workers.sh"), self.repo / "cluster")
        self.engine = self.repo / "third_party" / "wave2-hivemind" / "engine"
        self.engine.mkdir(parents=True)
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.log = tmp / "calls.log"
        self.commit = COMMIT
        (tmp / "commit").write_text(COMMIT)
        self.commit_file = tmp / "commit"
        quiet = "exit 0" if diff_quiet else "exit 1"
        self.tool("git", f'echo "git $*" >> {self.log}; '
                         f'case "$3" in rev-parse) cat {self.commit_file} ;; diff) {quiet} ;; esac; exit 0')
        # cmake --build <dir> ...: make the binary in that dir (cwd is engine/).
        self.tool("cmake", f'echo "cmake $*" >> {self.log}; '
                           'if [ "$1" = --build ]; then printf "#!/bin/sh\\n" > "$2/hivemind"; chmod +x "$2/hivemind";'
                           ' else mkdir -p "$4"; fi; exit 0')
        self.env = {**{k: v for k, v in os.environ.items() if k not in ("DRY_RUN", "WORKERS", "SLURM_JOB_ID")},
                    "PATH": f"{self.bin}:{os.environ['PATH']}"}

    def tool(self, name, body):
        (self.bin / name).write_text(f"#!/bin/bash\n{body}\n")
        (self.bin / name).chmod(0o755)

    def call(self, **env):
        return subprocess.run(["bash", "cluster/build_workers.sh"], cwd=self.repo,
                              env={**self.env, **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True)

    def cmake_calls(self):
        return [c for c in (self.log.read_text().splitlines() if self.log.exists() else []) if c.startswith("cmake")]


def test_dry_run_prints_one_build_per_count_and_builds_nothing(tmp_path):
    b = Build(tmp_path)
    r = b.call(DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    lines = [l for l in r.stdout.splitlines() if l.startswith("dry run:")]
    assert len(lines) == 3
    for n, line in zip((1, 2, 8), lines):
        assert f"-B build-w{n} -DHIVEMIND_SEARCH_WORKERS={n} -DHIVEMIND_USE_CCACHE=OFF" in line
        assert f"cmake --build build-w{n} --target hivemind" in line
        assert "-DHIVEMIND_BACKEND=onnxruntime" in line
    assert b.cmake_calls() == []
    assert not any((b.engine / f"build-w{n}").exists() for n in (1, 2, 8))


def test_tensorrt_under_slurm(tmp_path):
    b = Build(tmp_path)
    r = b.call(DRY_RUN=1, WORKERS="2", SLURM_JOB_ID=1, TensorRT_DIR="/trt", CUDA_TOOLKIT_ROOT_DIR="/cuda")
    assert r.returncode == 0, r.stderr
    assert "-DHIVEMIND_BACKEND=tensorrt -DTensorRT_DIR=/trt -DCUDA_TOOLKIT_ROOT_DIR=/cuda -DHIVEMIND_NATIVE_ARCH=OFF" \
        in r.stdout


def test_builds_stamps_and_is_idempotent(tmp_path):
    b = Build(tmp_path)
    r = b.call(WORKERS="1 8", CMAKE_BUILD_PARALLEL_LEVEL=3)
    assert r.returncode == 0, r.stderr
    for n in (1, 8):
        assert (b.engine / f"build-w{n}" / "hivemind").exists()
        assert (b.engine / f"build-w{n}" / ".talisman_commit").read_text().strip() == COMMIT
    calls = b.cmake_calls()
    assert len(calls) == 4 and "-j 3" in calls[1]
    assert not (b.engine / "build-w2").exists()
    again = b.call(WORKERS="1 8")
    assert again.returncode == 0 and again.stdout.count("up to date") == 2
    assert len(b.cmake_calls()) == 4


def test_a_new_commit_with_the_same_engine_tree_restamps(tmp_path):
    b = Build(tmp_path, diff_quiet=True)
    assert b.call(WORKERS="2").returncode == 0
    b.commit_file.write_text("b" * 40)
    r = b.call(WORKERS="2")
    assert r.returncode == 0 and "restamped" in r.stdout
    assert (b.engine / "build-w2" / ".talisman_commit").read_text().strip() == "b" * 40
    assert len(b.cmake_calls()) == 2


def test_a_new_engine_tree_rebuilds(tmp_path):
    b = Build(tmp_path, diff_quiet=False)
    assert b.call(WORKERS="2").returncode == 0
    b.commit_file.write_text("c" * 40)
    r = b.call(WORKERS="2")
    assert r.returncode == 0 and "== building build-w2" in r.stdout
    assert len(b.cmake_calls()) == 4


def test_bad_counts_are_refused(tmp_path):
    b = Build(tmp_path)
    for bad in ("0", "65", "two", "1 x"):
        r = b.call(WORKERS=bad, DRY_RUN=1)
        assert r.returncode == 2, bad
    assert b.cmake_calls() == []
