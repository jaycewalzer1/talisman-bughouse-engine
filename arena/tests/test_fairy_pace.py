"""Spec v8 3.2 / 6.2: Fairy-Stockfish at equal pace (``charge="pace"``): real clocks sent, ``?`` at T = own clock /
pace_k wall-ms after ``go``, charged min(wall, T); sitting unchanged; other modes unchanged; pinning, the core check
and the pace telemetry; and the real binary when it is built."""

from __future__ import annotations

import json
import sys
import threading
import time

import pytest

from arena.interfaces import Observation
from arena.players import fairy as fairy_mod
from arena.players.fairy import (FairyLoad, FairyPlayer, FairyProcess, cpu_plan, fairy_available, fairy_team,
                                 pinned_command)

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
MATED = "6k1/5ppp/8/8/8/8/5PPP/6K1[qq] w - - 0 30"
CLOCKS = {"A_white": 11_000, "A_black": 20_000, "B_white": 50_000, "B_black": 30_000}


class SlowFairy(FairyProcess):
    """A scripted Fairy: after ``go`` it prints ``script`` at once and then its move after ``move_after_s`` (None:
    only when told ``?``)."""

    def __init__(self, script=(), move="e2e4", move_after_s=None):
        super().__init__("/nonexistent")
        self.sent: list[str] = []
        self.script, self.move, self.move_after_s = list(script), move, move_after_s
        self.q_at: float | None = None
        self.go_at: float | None = None

    def start(self):
        pass

    def _send(self, cmd):
        self.sent.append(cmd)
        if cmd.startswith("ping"):
            self._q.put(f"pong {cmd.split()[1]}")
        elif cmd == "go":
            self.go_at = time.perf_counter()
            for line in self.script:
                self._q.put(line)
            if self.move_after_s is not None:
                threading.Timer(self.move_after_s, lambda: self._q.put(f"move {self.move}")).start()
        elif cmd == "?":
            self.q_at = time.perf_counter()
            self._q.put(f"move {self.move}")


def _obs(seat="A_white", fen=START, clocks=CLOCKS, legal=("e2e4", "d2d4")):
    return Observation(now_ms=0, seat=seat, fens={"A": fen, "B": fen}, clocks_ms=dict(clocks),
                       to_move={"A": "A_white", "B": "B_white"}, legal_moves=list(legal))


def test_question_mark_at_own_clock_over_k_and_charged_t():
    proc = SlowFairy([" 12 30 10 200000 14 2000000 0\te2e4"])
    p = FairyPlayer("A_white", proc, base_ms=60_000, charge="pace", pace_k=110)
    dec = p.decide(_obs())
    t = 11_000 // 110  # 100 ms
    assert "?" in proc.sent and proc.sent.index("?") > proc.sent.index("go")
    assert (proc.q_at - proc.go_at) * 1000 >= t - 5
    assert dec.kind == "move" and dec.uci == "e2e4" and dec.think_ms == t  # wall >= T: charged T
    # Real clocks, as with charge="wall": level, own/opponent clocks and the partner's in centiseconds, no st.
    assert "level 0 1 0" in proc.sent and "time 1100" in proc.sent and "otim 2000" in proc.sent
    assert "ptell time 3000" in proc.sent and "ptell otim 5000" in proc.sent
    assert not any(c.startswith("st ") for c in proc.sent)
    tel = p.telemetry()
    assert tel["stops"] == 1 and tel["charged_ms_total"] == t and tel["wall_ms_total"] >= t
    assert tel["nodes_total"] == 200_000 and tel["nps"] == pytest.approx(200_000 * 1000 / tel["wall_ms_total"])


def test_an_early_move_is_charged_its_wall_time_and_never_stopped():
    proc = SlowFairy(move_after_s=0.02)
    p = FairyPlayer("A_white", proc, charge="pace", pace_k=110)
    dec = p.decide(_obs())
    assert "?" not in proc.sent and p.stops == 0
    assert 10 <= dec.think_ms < 100 and dec.think_ms == p.wall_ms_total == p.charged_ms_total


def test_the_budget_follows_the_seat_clock():
    proc = SlowFairy()
    p = FairyPlayer("B_white", proc, charge="pace", pace_k=50)
    dec = p.decide(_obs(seat="B_white"))
    assert dec.think_ms == 50_000 // 50


def test_sitting_is_unchanged_in_pace_mode():
    proc = SlowFairy([" 9 -100005 1 6000 9 600000 0\t", "tellics ptell dead"], move="g2g3", move_after_s=0.01)
    p = FairyPlayer("A_white", proc, base_ms=60_000, sit_ms=700, charge="pace", pace_k=110)
    dec = p.decide(_obs(fen=MATED, legal=("g2g3", "h2h3")))
    assert dec.kind == "wait" and dec.stall_reason == "fairy_dead" and dec.wait_ms == dec.think_ms + 700
    assert "ptell dead" in proc.sent  # the busy-wait release, as in every mode
    assert [m.token for m in dec.messages] == ["fairy_dead"]


class VirtualDropFairy(SlowFairy):
    """Fairy whose best move at the stop is a virtual drop (search.cpp): "?" blocks its input thread until the search
    returns, and the search then busy-waits for the piece until it has read "ptell fast" (or its clock runs down,
    modelled as ``stuck_s``). A "ptell fast" sent after "?" is not read in time."""

    def __init__(self, stuck_s=2.0):
        super().__init__()
        self.stuck_s = stuck_s

    def _send(self, cmd):
        self.sent.append(cmd)
        if cmd.startswith("ping"):
            self._q.put(f"pong {cmd.split()[1]}")
        elif cmd == "go":
            self.go_at = time.perf_counter()
        elif cmd == "?":
            self.q_at = time.perf_counter()
            fast_first = "ptell fast" in self.sent[self.sent.index("go"):-1]
            self._q.put("tellics ptell fast")

            def finish():
                self._q.put("tellics ptell x")
                self._q.put(f"move {self.move}")
            if fast_first:
                finish()
            else:
                threading.Timer(self.stuck_s, finish).start()


def test_the_pace_stop_sends_fast_before_question_mark_so_a_virtual_drop_wait_ends():
    proc = VirtualDropFairy(stuck_s=2.0)
    p = FairyPlayer("A_white", proc, base_ms=60_000, charge="pace", pace_k=110)
    dec = p.decide(_obs())
    go = proc.sent.index("go")
    assert proc.sent[go + 1:go + 3] == ["ptell fast", "?"]
    assert dec.kind == "move" and dec.uci == "e2e4"
    assert p.wall_ms_total < 1000  # not the 2 s busy-wait
    assert dec.think_ms == 11_000 // 110 and p.stops == 1


@pytest.mark.parametrize("kw", [{"charge": "wall"}, {"charge": "nodes", "ms_per_node": 0.001},
                                {"charge": "move", "move_s": 1}])
def test_other_modes_never_send_question_mark(kw):
    proc = SlowFairy([" 5 10 1 1000 5 100000 0\te2e4"], move_after_s=0.15)
    p = FairyPlayer("A_white", proc, **kw)
    dec = p.decide(_obs())
    assert "?" not in proc.sent and dec.kind == "move"
    if kw["charge"] == "wall":
        assert dec.think_ms >= 140
    assert p.charged_ms_total == dec.think_ms


def test_validation():
    proc = SlowFairy()
    for bad in ({"charge": "pace"}, {"charge": "pace", "pace_k": 0}, {"charge": "pace", "pace_k": True},
                {"charge": "wall", "pace_k": 110}, {"charge": "pacy"}):
        with pytest.raises(ValueError):
            FairyPlayer("A_white", proc, **bad)


def test_team_options_reach_players_and_processes():
    team = fairy_team("T1", charge="pace", pace_k=110, threads=2, hash_mb=256, cpus=[[0, 1], [2, 3]])
    a, b = team["A_white"], team["B_black"]
    assert (a.charge, a.pace_k, a.process.threads, a.process.hash_mb) == ("pace", 110.0, 2, 256)
    assert a.process.cpus == [0, 1] and b.process.cpus == [2, 3]
    plain = fairy_team("T2")
    assert plain["A_black"].charge == "wall" and plain["A_black"].process.cpus is None
    assert plain["A_black"].process.hash_mb == 64 and plain["A_black"].pace_k is None
    with pytest.raises(ValueError):
        fairy_team("T1", cpus=[[0, 1]])


def test_cpu_plan_and_the_core_check():
    plan = cpu_plan(2, cpus=[8, 9, 10, 11, 12, 13], sysfs="/nonexistent")
    assert plan == {"fairy": [[8, 9], [10, 11]], "rest": [12, 13], "topology": "cores"}
    with pytest.raises(RuntimeError, match="needs 6 cores"):
        cpu_plan(2, cpus=[0, 1, 2, 3, 4])
    if not hasattr(fairy_mod.os, "sched_getaffinity"):
        assert cpu_plan(2) is None and fairy_mod.reserved_rest_cpus() is None


def test_pinning_uses_taskset_on_linux_only(monkeypatch, capsys):
    monkeypatch.setattr(fairy_mod.sys, "platform", "darwin")
    assert pinned_command(["fairy"], [0, 1]) == ["fairy"]
    assert "ignored" in capsys.readouterr().err
    assert pinned_command(["fairy"], None) == ["fairy"]
    monkeypatch.setattr(fairy_mod.sys, "platform", "linux")
    monkeypatch.setattr(fairy_mod.shutil, "which", lambda name: "/usr/bin/taskset")
    assert pinned_command(["fairy", "-x"], [4, 5]) == ["taskset", "-c", "4,5", "fairy", "-x"]


def test_close_appends_the_pace_telemetry(tmp_path, monkeypatch):
    path = tmp_path / "pace.jsonl"
    monkeypatch.setenv("ARENA_PACE_TELEMETRY", str(path))
    p = FairyPlayer("A_white", SlowFairy(), charge="pace", pace_k=110)
    p.decide(_obs())
    p.close()
    (line,) = path.read_text().splitlines()
    rec = json.loads(line)
    assert rec["kind"] == "fairy" and rec["seat"] == "A_white" and rec["searches"] == 1 and rec["charged_ms_total"] == 100
    q = FairyPlayer("A_white", SlowFairy(move_after_s=0.0))  # other modes write nothing
    q.decide(_obs())
    q.close()
    assert len(path.read_text().splitlines()) == 1


needs_fairy = pytest.mark.skipif(not fairy_available(), reason="Fairy-Stockfish not built")


@needs_fairy
def test_real_engine_is_stopped_at_t_and_reports_nps():
    p = FairyPlayer("A_white", FairyProcess(threads=1), base_ms=60_000, charge="pace", pace_k=110)
    try:
        clocks = {**CLOCKS, "A_white": 22_000}  # T = 200 ms; Fairy's own manager would think longer at 22 s
        dec = p.decide(_obs(clocks=clocks, legal=("e2e4", "d2d4", "g1f3", "b1c3", "c2c4", "e2e3", "d2d3")))
    finally:
        p.close()
    assert dec.kind == "move" and dec.think_ms <= 200
    assert p.wall_ms_total < 200 + 500 and p.nodes_total > 0 and p.nps > 0


@needs_fairy
def test_real_load_searches_while_open():
    with FairyLoad(threads=1, hash_mb=16) as load:
        time.sleep(0.3)
    assert load.nodes > 0


def _sysfs(tmp_path, siblings: dict[int, str]):
    for cpu, text in siblings.items():
        d = tmp_path / f"cpu{cpu}" / "topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(text + "\n")
    return str(tmp_path)


def test_core_groups_keep_smt_siblings_together(tmp_path):
    # review finding 9: Slurm hands out both threads of a core; the sorted list [0, 1, 2, 40, 41, 42] split by
    # position would give Fairy seat 1 CPU 40, the sibling of seat 0's CPU 0.
    sysfs = _sysfs(tmp_path, {c: f"{c % 40},{c % 40 + 40}" for c in (0, 1, 2, 3, 4, 5, 40, 41, 42, 43, 44, 45)})
    cpus = [0, 1, 2, 3, 4, 5, 40, 41, 42, 43, 44, 45]
    assert fairy_mod.core_groups(cpus, sysfs) == [[0, 40], [1, 41], [2, 42], [3, 43], [4, 44], [5, 45]]
    plan = cpu_plan(2, cpus=cpus, sysfs=sysfs)
    assert plan["topology"] == "cores"
    assert plan["fairy"] == [[0, 40, 1, 41], [2, 42, 3, 43]] and plan["rest"] == [4, 44, 5, 45]
    # Six CPUs on three cores: not enough whole cores, the old split (reported as "cpus", with a warning)
    small = cpu_plan(2, cpus=[0, 1, 2, 40, 41, 42], sysfs=sysfs)
    assert small["topology"] == "cpus" and small["fairy"] == [[0, 1], [2, 40]] and small["rest"] == [41, 42]


def test_without_topology_every_cpu_is_a_core_and_the_plan_is_unchanged(tmp_path):
    plan = cpu_plan(2, cpus=[8, 9, 10, 11, 12, 13], sysfs=str(tmp_path / "none"))
    assert plan == {"fairy": [[8, 9], [10, 11]], "rest": [12, 13], "topology": "cores"}
    plans = fairy_mod.worker_plans(2, 1, cpus=list(range(6)), sysfs=str(tmp_path / "none"))
    assert [p["fairy"] for p in plans] == [[[0], [1]], [[2], [3]]] and plans[0]["rest"] == [4, 5]
    with pytest.raises(RuntimeError, match="2 workers x 2 seats x 1 threads need 6 cores"):
        fairy_mod.worker_plans(2, 1, cpus=list(range(5)))


def test_the_gate_measurement_beside_fairy_charges_idle_and_records_both(monkeypatch):
    from arena.players import upstream as up

    seen = []

    class Load:
        def __init__(self, threads, search):
            self.search, self.nodes = search, 5 if search else 0
            seen.append(search)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    monkeypatch.setattr(fairy_mod, "FairyLoad", Load)
    monkeypatch.setattr(up, "measure_upstream_ms_per_node", lambda **kw: 0.3 if seen[-1] else 0.2)
    monkeypatch.setenv("MEASURE_UNDER_FAIRY", "2")
    assert up.measure_wave2_ms_per_node() == 0.2 and seen == [False, True]
    assert up.LAST_FAIRY_MEASURE == {"mode": "idle", "ms_per_node_idle": 0.2, "ms_per_node_load": 0.3,
                                     "fairy_threads": 2}
    monkeypatch.setenv("MEASURE_FAIRY_MODE", "load")
    assert up.measure_wave2_ms_per_node() == 0.3
    monkeypatch.setenv("MEASURE_FAIRY_MODE", "busy")
    with pytest.raises(ValueError):
        up.measure_wave2_ms_per_node()
