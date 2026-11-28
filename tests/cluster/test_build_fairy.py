"""cluster/build_fairy.sh (docs/custom_engine_spec_v8_exploiters.md 6.5): ARCH from /proc/cpuinfo (a fixture here),
the overrides, DRY_RUN, the checks and build_check.json, idempotency. Runs from a scratch repo with fake git, make and
uname on PATH; the check step also runs once against the real Mac build when it is there (nothing is rebuilt).
    .venv/bin/python -m pytest tests/cluster/test_build_fairy.py -q
"""

import json
import os
import shutil
import subprocess

import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REAL_FAIRY = os.path.join(REPO, "third_party", "Fairy-Stockfish", "src", "stockfish")
COMMIT = "9f778da667f6e07dae1e85d3e2ea204fc6dee94d"

FAKE_STOCKFISH = """#!/bin/bash
if [ "$1" = bench ]; then echo "Total time (ms) : 1000"; echo "Nodes searched  : 1234567"; echo "Nodes/second    : 1234567"; exit 0; fi
while read -r line; do
  case "$line" in protover*) echo 'feature variants="normal,crazyhouse,{variants}" done=1' ;; quit) exit 0 ;; esac
done
"""

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(REPO, ".venv", "bin", "python")),
                                reason="needs the repo's .venv")


class Build:
    def __init__(self, tmp, system="Linux", variants="bughouse,suicide"):
        self.repo = tmp / "repo"
        (self.repo / "cluster").mkdir(parents=True)
        shutil.copy(os.path.join(REPO, "cluster", "build_fairy.sh"), self.repo / "cluster")
        os.symlink(os.path.join(REPO, ".venv"), self.repo / ".venv")
        self.src = self.repo / "third_party" / "Fairy-Stockfish" / "src"
        self.src.mkdir(parents=True)
        self.bin = tmp / "bin"
        self.bin.mkdir()
        self.log = tmp / "calls.log"
        stock = tmp / "stockfish.fake"
        stock.write_text(FAKE_STOCKFISH.format(variants=variants))
        stock.chmod(0o755)
        self.tool("git", f'echo "git $*" >> {self.log}; [ "$1" = -C ] && [ "$3" = rev-parse ] && echo {COMMIT}; exit 0')
        self.tool("make", f'echo "make $*" >> {self.log}; cp {stock} {self.src}/stockfish')
        self.tool("uname", f'echo {system}')
        self.cpuinfo = tmp / "cpuinfo"
        self.env = {**{k: v for k, v in os.environ.items() if not k.startswith("FAIRY_") and k != "DRY_RUN"},
                    "PATH": f"{self.bin}:{os.environ['PATH']}", "FAIRY_CPUINFO": str(self.cpuinfo)}

    def tool(self, name, body):
        (self.bin / name).write_text(f"#!/bin/bash\n{body}\n")
        (self.bin / name).chmod(0o755)

    def call(self, **env):
        return subprocess.run(["bash", str(self.repo / "cluster" / "build_fairy.sh")], cwd="/",
                              env={**self.env, **{k: str(v) for k, v in env.items()}}, capture_output=True, text=True)

    def calls(self):
        return self.log.read_text().splitlines() if self.log.exists() else []


INTEL = "vendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx2 bmi1 bmi2\n"
AMD = "vendor_id\t: AuthenticAMD\nflags\t\t: fpu sse2 avx2 bmi1 bmi2\n"
OLD_INTEL = "vendor_id\t: GenuineIntel\nflags\t\t: fpu sse2 avx2\n"


@pytest.mark.parametrize("cpuinfo,arch", [(INTEL, "x86-64-bmi2"), (AMD, "x86-64-avx2"), (OLD_INTEL, "x86-64-avx2")])
def test_dry_run_arch_from_cpuinfo(tmp_path, cpuinfo, arch):
    b = Build(tmp_path)
    b.cpuinfo.write_text(cpuinfo)
    r = b.call(DRY_RUN=1)
    assert r.returncode == 0, r.stderr
    assert f"ARCH={arch} COMP=gcc" in r.stdout
    assert "DRY_RUN git submodule update --init third_party/Fairy-Stockfish" in r.stdout
    assert f"DRY_RUN make -C third_party/Fairy-Stockfish/src -j4 build ARCH={arch} COMP=gcc" in r.stdout
    assert not [c for c in b.calls() if c.startswith(("make", "git submodule"))]  # printed, not run


def test_darwin_and_overrides(tmp_path):
    b = Build(tmp_path, system="Darwin")
    r = b.call(DRY_RUN=1)
    assert "ARCH=apple-silicon COMP=clang" in r.stdout
    r = b.call(DRY_RUN=1, FAIRY_ARCH="x86-64-avx512", FAIRY_COMP="icx")
    assert "build ARCH=x86-64-avx512 COMP=icx" in r.stdout


def test_build_checks_and_is_idempotent(tmp_path):
    b = Build(tmp_path)
    b.cpuinfo.write_text(INTEL)
    r = b.call()
    assert r.returncode == 0, r.stderr
    assert "PASS" in r.stdout and "bench 1234567 nps" in r.stdout
    assert "git submodule update --init third_party/Fairy-Stockfish" in b.calls()
    assert "make -C third_party/Fairy-Stockfish/src -j4 build ARCH=x86-64-bmi2 COMP=gcc" in b.calls()
    check = json.loads((b.src / "build_check.json").read_text())
    assert check["commit"] == COMMIT and check["arch"] == "x86-64-bmi2" and check["bench_nps"] == 1234567
    assert check["bughouse"] is True and check["nnue"] is None
    b.log.unlink()
    r = b.call()
    assert r.returncode == 0 and "nothing to do" in r.stdout
    assert not [c for c in b.calls() if c.startswith("make")]
    r = b.call(FAIRY_ARCH="x86-64-avx2")  # another arch: rebuilt
    assert any(c.startswith("make") for c in b.calls()) and json.loads(
        (b.src / "build_check.json").read_text())["arch"] == "x86-64-avx2"


def test_a_binary_without_bughouse_fails(tmp_path):
    b = Build(tmp_path, variants="suicide,atomic")
    b.cpuinfo.write_text(AMD)
    r = b.call()
    assert r.returncode == 1 and "does not list variant bughouse" in r.stderr
    assert not (b.src / "build_check.json").exists()


@pytest.mark.skipif(not os.access(REAL_FAIRY, os.X_OK), reason="no Mac Fairy-Stockfish build")
def test_checks_pass_on_the_real_binary(tmp_path):
    b = Build(tmp_path, system="Darwin")
    b.tool("make", f'echo "make $*" >> {b.log}; ln -sf {REAL_FAIRY} {b.src}/stockfish')
    r = b.call()
    assert r.returncode == 0, r.stderr
    check = json.loads((b.src / "build_check.json").read_text())
    assert check["arch"] == "apple-silicon" and check["bench_nps"] > 0 and check["bughouse"]


def _git_records(b, recorded):
    b.tool("git", f'echo "git $*" >> {b.log}; '
                  f'[ "$1" = ls-tree ] && echo "160000 commit {recorded}\tthird_party/Fairy-Stockfish"; '
                  f'[ "$1" = -C ] && [ "$3" = rev-parse ] && echo {COMMIT}; exit 0')


def test_no_fetch_on_the_build_node(tmp_path):
    # review finding 11: the build job runs on a compute node (maybe no network): the submodule at the recorded
    # commit is not fetched again; elsewhere FAIRY_NO_FETCH=1 refuses with what to run on the login node
    b = Build(tmp_path)
    b.cpuinfo.write_text(INTEL + "model name\t: Intel(R) Xeon(R) Gold 6226 CPU @ 2.70GHz\n")
    _git_records(b, COMMIT)
    r = b.call(FAIRY_NO_FETCH=1)
    assert r.returncode == 0, r.stderr
    assert "at the recorded commit" in r.stdout and not [c for c in b.calls() if "submodule" in c]
    check = json.loads((b.src / "build_check.json").read_text())
    assert check["cpu_model"] == "Intel(R) Xeon(R) Gold 6226 CPU @ 2.70GHz"
    _git_records(b, "1" * 40)
    r = b.call(FAIRY_NO_FETCH=1)
    assert r.returncode == 1 and "run 'git submodule update --init third_party/Fairy-Stockfish' on the login node" in r.stderr
    r = b.call()  # the login node: fetched
    assert "git submodule update --init third_party/Fairy-Stockfish" in b.calls()
