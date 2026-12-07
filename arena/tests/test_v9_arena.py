"""Tests for v9 arena flags (RealJointTree, CollapseWaitNodes, SmartPruningPermille),
Fairy-Stockfish Bughouse NNUE EvalFile resolution, and DRY_RUN validation of v9 PACE scripts."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from arena.players.fairy import FAIRY_EVAL_FILE_ENV, FairyProcess, resolve_fairy_eval_file
from arena.players.upstream import wave2_flag_options

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_wave2_v9_flag_options_and_validations():
    # Defaults omit v9 UCI keys completely so pre-v9 binaries and existing rows stay identical.
    default_opts = wave2_flag_options()
    assert "RealJointTree" not in default_opts
    assert "CollapseWaitNodes" not in default_opts
    assert "SmartPruningPermille" not in default_opts

    # RealJointTree requires durative_tree=False and hybrid_mode='off'
    with pytest.raises(ValueError, match="real_joint_tree needs durative_tree false"):
        wave2_flag_options(real_joint_tree=True, durative_tree=True)
    with pytest.raises(ValueError, match="real_joint_tree cannot be combined with hybrid_mode"):
        wave2_flag_options(real_joint_tree=True, durative_tree=False, hybrid_mode="gate")

    rj = wave2_flag_options(real_joint_tree=True, durative_tree=False, smart_pruning_permille=1330)
    assert rj["DurativeTree"] is False
    assert rj["RealJointTree"] is True
    assert rj["SmartPruningPermille"] == 1330

    # CollapseWaitNodes requires durative_tree=True
    with pytest.raises(ValueError, match="collapse_wait_nodes needs durative_tree true"):
        wave2_flag_options(collapse_wait_nodes=True, durative_tree=False)

    cd = wave2_flag_options(collapse_wait_nodes=True, durative_tree=True)
    assert cd["DurativeTree"] is True
    assert cd["CollapseWaitNodes"] is True


def test_fairy_nnue_eval_file_resolution(tmp_path, monkeypatch):
    monkeypatch.delenv(FAIRY_EVAL_FILE_ENV, raising=False)
    fake_bin = tmp_path / "stockfish"
    fake_bin.write_text("#!/bin/sh\n")
    # Default: None (zero change to CECP handshake)
    p0 = FairyProcess(str(fake_bin))
    assert p0.eval_file is None

    # Auto with no .nnue raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        resolve_fairy_eval_file(str(fake_bin), "auto")

    nnue = tmp_path / "bughouse-cd8cceab93fe.nnue"
    nnue.write_bytes(b"nnue-weights")
    assert resolve_fairy_eval_file(str(fake_bin), "auto") == str(nnue)
    monkeypatch.setenv(FAIRY_EVAL_FILE_ENV, "auto")
    p1 = FairyProcess(str(fake_bin))
    assert p1.eval_file == str(nnue)


def test_gate2_match_free_smart_pruning_and_v9_scripts_dry_run(tmp_path):
    # 1. Test gate2_match.sh DRY_RUN=1 with GATE2_FREE_SMART_PRUNING=1330 under runs/.v9_pytest_*
    scratch = REPO_ROOT / "runs" / f".v9_pytest_{os.getpid()}"
    run_root = scratch / "v9_test"
    try:
        (run_root / "gate2").mkdir(parents=True)
        w2_head = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT / "third_party" / "wave2-hivemind"), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        (run_root / "launch_settings.txt").write_text(f"config custom  engine {w2_head}\n")
        (run_root / "gate2" / "wave2.json").write_text(
            json.dumps({
                "durative_tree": False,
                "real_joint_tree": True,
                "sit_gate": False,
                "sit_plane": "always",
                "flag_loss": True,
                "blockable_check_not_mate": True,
                "fifty_move_draw": False,
            }) + "\n"
        )
        fake_onnx = tmp_path / "net.onnx"
        fake_onnx.write_bytes(b"fake-onnx-v9")

        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        (fake_bin / "squeue").write_text("#!/bin/sh\nexit 0\n")
        (fake_bin / "squeue").chmod(0o755)
        (fake_bin / "sbatch").write_text("#!/bin/sh\necho 99999\n")
        (fake_bin / "sbatch").chmod(0o755)

        env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "DRY_RUN": "1",
            "GATE2_RULES": "real",
            "GATE2_FREE_SMART_PRUNING": "1330",
        }
        res = subprocess.run(
            ["bash", "cluster/gate2_match.sh", str(run_root), "cand", str(fake_onnx)],
            cwd=REPO_ROOT, env=env, capture_output=True, text=True, check=True,
        )
        assert "DRY_RUN" in res.stdout
        net_dirs = list((run_root / "gate2" / "nets").iterdir())
        assert len(net_dirs) == 1
        cfg = json.loads((net_dirs[0] / "config.json").read_text())
        assert cfg["settings"]["free_smart_pruning"] == 1330
        assert "smart_pruning_permille" not in cfg["contender_kw"]["equal"]
        assert cfg["contender_kw"]["free"]["smart_pruning_permille"] == 1330
        assert cfg["contender_kw"]["equal"]["real_joint_tree"] is True

        # 2. Test phase0_v9_bakeoff.sh DRY_RUN=1
        p0_out = scratch / "p0"
        res_p0 = subprocess.run(
            ["bash", "cluster/phase0_v9_bakeoff.sh"],
            cwd=REPO_ROOT,
            env={**env, "PHASE0_ROOT": str(p0_out.relative_to(REPO_ROOT)), "BUILD": "1"},
            capture_output=True, text=True, check=True,
        )
        assert "bakeoff submitted" in res_p0.stdout
        assert "real_joint" in res_p0.stdout

        # 3. Test launch_v9_run.sh DRY_RUN=1 (Phase 1 and Phase 2)
        res_v9 = subprocess.run(
            ["bash", "cluster/launch_v9_run.sh"],
            cwd=REPO_ROOT,
            env={**env, "RUN": f"v9_dry_{os.getpid()}", "BUILD": "1", "LONG": "1"},
            capture_output=True, text=True, check=True,
        )
        assert "v9 run ready" in res_v9.stdout
        assert "backbone=twin-s-v9" in res_v9.stdout
        assert "--gate2-rule dual" in res_v9.stdout
        assert "--pace-equal-share 0.4" in res_v9.stdout

        res_v9_p2 = subprocess.run(
            ["bash", "cluster/launch_v9_run.sh"],
            cwd=REPO_ROOT,
            env={**env, "PHASE": "2", "RUN": f"v9_p2_dry_{os.getpid()}", "START_FROM_RUN": "v9_p1_fake", "LONG": "1"},
            capture_output=True, text=True, check=True,
        )
        assert "v9 phase-2 run" in res_v9_p2.stdout
        assert "--gate2-rule equal_first" in res_v9_p2.stdout
        assert "--pace-equal-share 1.0" in res_v9_p2.stdout
        assert "warm-start=v9_p1_fake" in res_v9_p2.stdout

        # 4. Test bench_v9_suite.sh DRY_RUN=1 (before + after) and ship_v9_campaign.sh DRY_RUN=1
        res_bench_before = subprocess.run(
            ["bash", "cluster/bench_v9_suite.sh"],
            cwd=REPO_ROOT,
            env={**env, "STAGE": "before", "MODEL": str(fake_onnx)},
            capture_output=True, text=True, check=True,
        )
        assert "fairy_nnue_equal_120s" in res_bench_before.stdout
        assert "WARM_MODELS=" in res_bench_before.stdout

        res_ship = subprocess.run(
            ["bash", "cluster/ship_v9_campaign.sh"],
            cwd=REPO_ROOT,
            env={**env, "P1_RUN": f"v9_ship_p1_{os.getpid()}", "P2_RUN": f"v9_ship_p2_{os.getpid()}"},
            capture_output=True, text=True, check=True,
        )
        assert "Campaign shipped!" in res_ship.stdout
    finally:
        subprocess.run(["rm", "-rf", str(scratch)], check=False)


def test_bughouse_theory_lab_bpgn_replay_and_playbook(tmp_path):
    sample_bpgn = tmp_path / "mini.bpgn"
    sample_bpgn.write_text(
        '[Event "FICS rated bughouse game"]\n'
        '[WhiteA "gm1"][WhiteAElo "2250"]\n'
        '[BlackA "gm2"][BlackAElo "2210"]\n'
        '[WhiteB "gm3"][WhiteBElo "2190"]\n'
        '[BlackB "gm4"][BlackBElo "2230"]\n'
        '[TimeControl "120+0"]\n'
        '[Result "1-0"]\n'
        '1A. e4{119.5} 1a. e5{119.2} 1B. d4{119.4} 1b. Nf6{119.1} '
        '2A. Bc4{118.8} 2a. Nc6{118.5} 2B. c4{118.6} 2b. e6{118.2} '
        '3A. Qh5{117.9} 3a. Nf6{117.0} 4A. Qxf7#{117.5} {gm2 checkmated} 1-0\n'
    )
    out_md = tmp_path / "playbook.md"
    out_json = tmp_path / "playbook.json"
    w2_py = REPO_ROOT / "third_party" / "wave2-hivemind" / ".venv" / "bin" / "python"
    res = subprocess.run(
        [str(w2_py), "tools/bughouse_theory_lab.py",
         "--bpgn", str(sample_bpgn), "--out", str(out_md), "--json", str(out_json)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    )
    assert res.returncode == 0
    data = json.loads(out_json.read_text())
    assert data["online_human_corpus"]["games_accepted_real_rules"] == 1
    assert "2100+ Masters" in data["online_human_corpus"]["tiers"]
    assert "Talisman Bughouse Theory Playbook" in out_md.read_text()


def test_generate_paper_readme_deterministic_and_complete(tmp_path):
    bench = tmp_path / "bench"
    (bench / "before" / "stock_equal_120s" / "part1").mkdir(parents=True)
    (bench / "after_p2" / "stock_equal_120s" / "part1").mkdir(parents=True)
    for idx, res_team in enumerate(["A", "B", "A", "A"]):
        row = json.dumps({"pair_index": idx // 2, "contender_team": "A", "result": res_team})
        with open(bench / "before" / "stock_equal_120s" / "part1" / "results.jsonl", "a") as f:
            f.write(row + "\n")
        row_after = json.dumps({"pair_index": idx // 2, "contender_team": "A", "result": "A"})
        with open(bench / "after_p2" / "stock_equal_120s" / "part1" / "results.jsonl", "a") as f:
            f.write(row_after + "\n")

    p1 = tmp_path / "p1"
    st = p1 / "runs" / "rl-it1" / "stages"
    st.mkdir(parents=True)
    (st / "iteration.done").write_text("{}\n")
    (st / "seg0.done").write_text(json.dumps({"games": 50000}) + "\n")
    (st / "gate2.done").write_text(json.dumps({
        "incumbent": {"equal": {"score": 0.48}, "free": {"score": 0.95}},
        "candidate": {"equal": {"score": 0.56}, "free": {"score": 0.97}},
        "promoted": True,
    }) + "\n")

    rdir = tmp_path / "results"
    out_md = tmp_path / "README.md"
    py = REPO_ROOT / ".venv" / "bin" / "python"
    cmd = [
        str(py), "tools/generate_paper_readme.py",
        "--bench-root", str(bench),
        "--p1-root", str(p1),
        "--p2-root", str(tmp_path / "p2_missing"),
        "--results-dir", str(rdir),
        "--out", str(out_md),
    ]
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    first_render = out_md.read_text()
    assert "Think, Sit, or Strike" in first_render
    assert "Phase 2 vs. Before (Stock Equal 120s)" in first_render
    assert "`it1`" in first_render

    # Second run with unchanged inputs must be byte-for-byte identical (no timestamp churn)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    assert out_md.read_text() == first_render

    dry = subprocess.run(
        ["bash", "cluster/sync_paper_and_push.sh", "unit test"],
        cwd=REPO_ROOT, env={**os.environ, "DRY_RUN": "1"},
        capture_output=True, text=True, check=True,
    )
    assert "DRY_RUN sync_paper_and_push" in dry.stdout

