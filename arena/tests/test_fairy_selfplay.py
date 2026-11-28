"""Spec v8 6.3: arena/fairy_selfplay.py with fake players (scripted movers in place of the wave 2 engine and
Fairy-Stockfish): the schedule (train openings, colour-swapped pairs), chunks and games.jsonl, resume, discard,
crash replays and their cap, segment.json, and the learner's options mapped as gate2_match.sh maps them."""

from __future__ import annotations

import json
import os

import pytest

from arena import fairy_selfplay as fs
from arena.interfaces import Decision
from arena.openings import OPENING_SETS
from arena.players.heuristic import team_seats

HYBRID = {"durative_tree": False, "sit_gate": True, "flag_loss": True, "instant_transfer": False,
          "mate_race_by_landing": False, "pass_cap_k": 8, "base_mix": "60000:1", "seat_move_times": True,
          "team_tree_reuse": False, "team_tree_reuse_tolerance_ms": 250, "joint_plans": False,
          "joint_plan_free_permille": 500, "plan_carry": False, "plan_carry_permille": 300,
          "own_pace_below_root": False, "wait_node_acting_eval": False, "blockable_check_not_mate": False,
          "hybrid_mode": "gate", "hybrid_event_lands": "all", "hybrid_max_wait_ms": 1000, "hybrid_min_clock_ms": 3000,
          "hybrid_margin_permille": 20, "hybrid_pass_prior_permille": 150}


class Mover:
    """Plays a legal move at clock / k; ``stall`` seats never move (sit-offs)."""

    kind = "scripted"

    def __init__(self, seat, k=110, owner=None):
        self.seat, self.name, self.k, self.owner = seat, f"mover-{seat}", k, owner

    def decide(self, obs):
        if not obs.legal_moves:
            return Decision(kind="wait", wait_ms=300)
        if self.owner is not None:
            self.owner.searches += 1
            self.owner.wall_ms_total += 3
            self.owner.charged_ms_total += int(obs.clocks_ms[self.seat] / self.k)
        ms = sorted(obs.legal_moves)
        return Decision(kind="move", uci=ms[(obs.ply * 7) % len(ms)], think_ms=int(obs.clocks_ms[self.seat] / self.k))

    def close(self):
        if self.owner is not None:
            self.owner.process.release()  # as UpstreamSeat.close: the last seat's close ends the engine


class FakeProcess:
    def __init__(self):
        self.refs = 2  # one per seat, as the wave 2 team's two seats hold

    def acquire(self):
        self.refs += 1
        return self

    def release(self):
        self.refs -= 1


class FakeController:
    def __init__(self, team, log):
        self.team, self.log = team, log
        self.searches = self.wall_ms_total = self.charged_ms_total = 0
        self.process = FakeProcess()

    def finish_record(self, outcome, end, path, decisions=None):
        assert self.process.refs > 0, "the engine was closed before its records were saved"
        self.log.append((self.team, outcome, end, decisions))
        if end == "discard" or not self.searches:
            return {"records": 0, "path": None}
        with open(path + ".tmp", "wb") as f:
            f.write(b"HDST fake " + str(self.searches).encode())
        os.replace(path + ".tmp", path)
        return {"records": self.searches, "path": path}

    def telemetry(self):
        return {"searches": self.searches, "records_kept": self.searches, "records_dropped": 0,
                "wall_ms_total": self.wall_ms_total, "charged_ms_total": self.charged_ms_total}


class FakeFairy(Mover):
    def __init__(self, seat):
        super().__init__(seat, k=110)
        self.n = self.wall = self.charged = 0

    def decide(self, obs):
        dec = super().decide(obs)
        if dec.kind == "move":
            self.n += 1
            self.wall += dec.think_ms + 2
            self.charged += dec.think_ms
        return dec

    def telemetry(self):
        return {"searches": self.n, "wall_ms_total": self.wall, "charged_ms_total": self.charged,
                "nodes_total": 1000 * self.n, "stops": 0}


def factories(log, crash_when=lambda team, seed: False, plays=None):
    def learner(team, seed):
        if plays is not None:
            plays.append(seed)
        if crash_when(team, seed):
            raise RuntimeError("engine died")
        ctl = FakeController(team, log)
        return {s: Mover(s, owner=ctl) for s in team_seats(team)}, ctl

    def fairy(team, seed):
        return {s: FakeFairy(s) for s in team_seats(team)}

    return {"learner": learner, "fairy": fairy}


def _args(tmp_path, games=4, seed=1001):
    w2 = tmp_path / "wave2.json"
    w2.write_text(json.dumps(HYBRID))
    gen = tmp_path / "gen.onnx"
    gen.write_bytes(b"generator")
    return fs.parse_args(["--segment-dir", str(tmp_path / "seg"), "--data-dir", str(tmp_path / "data"),
                          "--generator", str(gen), "--seed", str(seed), "--games", str(games),
                          "--wave2-json", str(w2)])


def _measure():
    return {"ms_per_node": 0.05, "source": "fake"}


def test_a_segment_writes_chunks_games_and_segment_json(tmp_path):
    log = []
    args = _args(tmp_path)
    assert fs.run(args, factories(log), _measure) == 0
    seg = json.loads((tmp_path / "seg" / "segment.json").read_text())
    for key in ("theta", "games", "learner_games", "wins", "draws", "losses", "score", "mean_k", "mean_k_learner",
                "mean_k_opponent", "mean_s", "records", "errors", "wall_s", "fairy_cpu_s", "fairy_nps_mean",
                "learner_ms_per_node", "wall_over_charged", "learner_gpu_busy_share"):
        assert key in seg, key
    assert seg["theta"] == "exploit:fairy:k110" and seg["games"] == seg["learner_games"] == 4
    assert seg["wins"] + seg["draws"] + seg["losses"] == 4 and seg["errors"] == 0 and seg["mean_s"] == 1.0
    assert seg["learner_ms_per_node"] == 0.05 and set(seg["wall_over_charged"]) == {"learner", "fairy"}
    assert seg["wall_over_charged"]["fairy"] > 1.0 and seg["fairy_cpu_s"] == pytest.approx(seg["wall_s"] * 4, abs=0.5)
    rows = [json.loads(l) for l in (tmp_path / "seg" / "games.jsonl").read_text().splitlines()]
    assert [r["game"] for r in rows] == [0, 1, 2, 3]
    assert [r["learner_team"] for r in rows] == ["T1", "T2", "T1", "T2"]  # colour-swapped pairs
    assert rows[0]["opening_id"] == rows[1]["opening_id"] != rows[2]["opening_id"] == rows[3]["opening_id"]
    assert {r["opening_id"] for r in rows} <= {p.id for p in OPENING_SETS["train"]}
    assert sum(r["records"] for r in rows) == seg["records"] > 0
    kept = [r for r in rows if r["end"] == "normal"]
    assert kept and all(r["reason"] in ("aborted", "max_plies") and r["chunk"] is None
                        for r in rows if r["end"] == "discard")
    for r in kept:
        assert (tmp_path / "data" / r["chunk"]).is_file() and r["chunk"] == f"fairy_1001_{r['game']:04d}.dst"
        assert r["learner"]["kept"] == r["records"]
    assert all(d is not None and d > 0 for _, _, _, d in log)  # moves-left numbered by the game's plies
    assert json.loads((tmp_path / "seg" / "ms_per_node.json").read_text())["ms_per_node"] == 0.05


def test_resume_plays_only_what_is_missing(tmp_path):
    log, plays = [], []
    args = _args(tmp_path)
    assert fs.run(args, factories(log, plays=plays), _measure) == 0
    rows = [json.loads(l) for l in (tmp_path / "seg" / "games.jsonl").read_text().splitlines()]
    lost = next(r for r in rows if r["chunk"])
    (tmp_path / "data" / lost["chunk"]).unlink()  # a lost chunk: that game is played again
    (tmp_path / "seg" / "segment.json").unlink()
    plays.clear()
    measured = []
    assert fs.run(args, factories(log, plays=plays), lambda: measured.append(1) or _measure()) == 0
    assert len(plays) == 1 and measured == []  # ms/node reused from ms_per_node.json
    again = [json.loads(l) for l in (tmp_path / "seg" / "games.jsonl").read_text().splitlines()][-1]
    assert again["game"] == lost["game"] and again["entry"] == 4  # replayed on the next schedule entry
    assert again["chunk"] is None or (tmp_path / "data" / again["chunk"]).is_file()
    assert json.loads((tmp_path / "seg" / "segment.json").read_text())["games"] == 4


def test_crashes_are_replayed_with_the_next_entries(tmp_path):
    log, plays = [], []
    crashed = []

    def crash_once(team, seed):
        if not crashed:
            crashed.append(seed)
            return True
        return False

    args = _args(tmp_path)
    assert fs.run(args, factories(log, crash_once, plays), _measure) == 0
    rows = [json.loads(l) for l in (tmp_path / "seg" / "games.jsonl").read_text().splitlines()]
    assert "error" in rows[0] and rows[0]["entry"] == 0
    played = [r for r in rows if "error" not in r]
    assert [r["entry"] for r in played] == [1, 2, 3, 4]
    assert json.loads((tmp_path / "seg" / "segment.json").read_text())["errors"] == 1


def test_too_many_crashes_exit_nonzero_without_segment_json(tmp_path):
    args = _args(tmp_path, games=4)
    assert fs.run(args, factories([], lambda team, seed: True), _measure) == 1
    rows = (tmp_path / "seg" / "games.jsonl").read_text().splitlines()
    assert len(rows) == 4 // 10 + 2 + 1 and not (tmp_path / "seg" / "segment.json").exists()


@pytest.mark.parametrize("reason", ["aborted", "max_plies"])
def test_aborted_and_ply_cap_games_are_discarded(tmp_path, monkeypatch, reason):
    from arena.interfaces import GameResult
    from arena.sim import Simulator

    monkeypatch.setattr(Simulator, "run", lambda self: GameResult("draw", reason))
    log = []
    args = _args(tmp_path, games=2)
    assert fs.run(args, factories(log), _measure) == 0
    rows = [json.loads(l) for l in (tmp_path / "seg" / "games.jsonl").read_text().splitlines()]
    assert all(r["end"] == "discard" and r["chunk"] is None and r["records"] == 0 for r in rows)
    assert [e for _, _, e, _ in log] == ["discard", "discard"]
    assert not list((tmp_path / "data").iterdir())


def test_learner_options_are_mapped_as_the_gate_maps_them(tmp_path):
    (tmp_path / "w.json").write_text(json.dumps(HYBRID))
    kw = fs.learner_kw(str(tmp_path / "w.json"), str(tmp_path / "g.onnx"), 110)
    assert kw == {"max_nodes": 100000, "serial": True, "charge": "searched", "root_min_ms": 100, "root_lag_ms": 75,
                  "durative_tree": False, "sit_gate": True, "hybrid_mode": "gate",
                  "model": str(tmp_path / "g.onnx"), "clock_k": 110.0, "opp_sit_pace": "observed", "record": True}
    assert "think_head" not in kw


def test_argument_checks():
    with pytest.raises(SystemExit):
        fs.parse_args(["--segment-dir", "a", "--data-dir", "b", "--generator", "g", "--seed", "1", "--games", "0",
                       "--wave2-json", "w"])


def test_resume_in_another_job_or_on_another_host_measures_again(tmp_path, monkeypatch):
    # review finding 8: a job resumed after the time limit may land on another node; its ms/node is not reused there
    monkeypatch.setenv("SLURM_JOB_ID", "111")
    log, plays = [], []
    args = _args(tmp_path)
    assert fs.run(args, factories(log, plays=plays), _measure) == 0
    first = json.loads((tmp_path / "seg" / "ms_per_node.json").read_text())
    assert first["slurm_job_id"] == "111" and first["host"] == os.uname().nodename
    rows = [json.loads(l) for l in (tmp_path / "seg" / "games.jsonl").read_text().splitlines()]
    (tmp_path / "data" / next(r for r in rows if r["chunk"])["chunk"]).unlink()
    (tmp_path / "seg" / "segment.json").unlink()
    measured = []
    assert fs.run(args, factories(log), lambda: measured.append(1) or _measure()) == 0
    assert measured == []  # same job, same host: reused
    (tmp_path / "data" / next(r for r in rows if r["chunk"])["chunk"]).unlink(missing_ok=True)
    rows2 = [json.loads(l) for l in (tmp_path / "seg" / "games.jsonl").read_text().splitlines()]
    (tmp_path / "data" / next(r for r in rows2 if r.get("chunk"))["chunk"]).unlink(missing_ok=True)
    (tmp_path / "seg" / "segment.json").unlink()
    monkeypatch.setenv("SLURM_JOB_ID", "222")
    assert fs.run(args, factories(log), lambda: measured.append(1) or {"ms_per_node": 0.07, "source": "fake"}) == 0
    assert measured == [1]
    rec = json.loads((tmp_path / "seg" / "ms_per_node.json").read_text())
    assert rec["ms_per_node"] == 0.07 and rec["slurm_job_id"] == "222"
    assert [p["slurm_job_id"] for p in rec["previous"]] == ["111"]
    seg = json.loads((tmp_path / "seg" / "segment.json").read_text())
    assert seg["learner_ms_per_node"] == 0.07 and seg["remeasured"] == 1
    assert seg["measured_on"] == {"host": os.uname().nodename, "slurm_job_id": "222"}


def test_the_measurement_charges_fairy_idle_and_records_both(monkeypatch):
    # review finding 2: the simulator never runs both sides at once, so the charged ms/node is measured with the
    # Fairy team started, pinned and idle; the measurement while it searches is recorded beside it.
    import arena.players.fairy as fairy_mod
    import arena.pool as pool_mod

    seen = []

    class Load:
        def __init__(self, threads, *, hash_mb, cpus, binary, search):
            self.search, self.nodes = search, 1000 if search else 0
            seen.append(("load", search, cpus, threads))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    def measure(binary, model, **kw):
        searching = seen[-1][1]
        return {"ms_per_node": 0.30 if searching else 0.20, "binary": binary}

    monkeypatch.setattr(fairy_mod, "FairyLoad", Load)
    monkeypatch.setattr(pool_mod, "measure_upstream_arm", measure)
    kw = {"model": "/m.onnx", "sit_gate": True}
    rec = fs.real_measure(kw, "/bin/w2", 2, [[0, 1], [2, 3]], 800, 10, 3000)
    assert [s[1] for s in seen] == [False, True] and all(s[2] == [[0, 1], [2, 3]] for s in seen)
    assert rec["mode"] == "idle" and rec["ms_per_node"] == 0.20
    assert rec["ms_per_node_idle"] == 0.20 and rec["ms_per_node_load"] == 0.30
    assert rec["measurements"]["load"]["load"]["fairy_searching"] is True
    load = fs.real_measure(kw, "/bin/w2", 2, None, 800, 10, 3000, mode="load")
    assert load["ms_per_node"] == 0.30 and load["mode"] == "load"
    with pytest.raises(ValueError):
        fs.real_measure(kw, "/bin/w2", 2, None, 800, 10, 3000, mode="busy")
    assert fs.parse_args(["--segment-dir", "s", "--data-dir", "d", "--generator", "g", "--seed", "1", "--games", "2",
                          "--wave2-json", "w"]).measure_mode == "idle"
