"""Spec v8 6.2: the wave 2 controller's ``record`` keyword. Each main search the decision is made from is kept
(``record keep <ply>``), a re-look at the position of the last kept one and a search without a root are dropped,
cached repeats send nothing; ``finish_record`` finishes and saves the game; refused with ``think_head``; off by
default. Against a fake engine, and the real one when ``build-x2`` (or ``WAVE2_RECORD_BINARY``) is there."""

from __future__ import annotations

import os

import chess.variant
import pytest

from arena.interfaces import Observation
from arena.players.hivemind import SearchResult
from arena.players.upstream import Wave2TeamController, wave2_team
from arena.sim import RULES_V3, Simulator
from arena.state import BughouseState
from arena.tests.test_opp_pace import PacedOpponent

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
CLOCKS = {"A_white": 60_000, "A_black": 60_000, "B_white": 60_000, "B_black": 60_000}


class RecordingProcess:
    """A fake wave 2 engine with RecordSearches: the middle legal move on each board the team is on turn on, or a
    pass on board A for the positions in ``pass_on``; ``no_root`` positions return bestmove (none)."""

    def __init__(self, pass_on=(), no_root=()):
        self.calls, self.records, self.refs = [], [], 1
        self.pass_on, self.no_root = set(pass_on), set(no_root)
        self.kept = 0

    def search_clock(self, fen_a, fen_b, *, team, nodes, **kw):
        self.calls.append(dict(kw, nodes=nodes))
        self.records.append(("search", fen_a))
        if fen_a in self.no_root:
            res = SearchResult(None, None, 0.0, 1, None, nodes, 1)
            res.no_root = True
            return res
        moves = []
        for fen, white_team in ((fen_a, "T1"), (fen_b, "T2")):
            b = chess.variant.CrazyhouseBoard(fen)
            on = (b.turn == chess.WHITE) == (team == white_team)
            ms = sorted(m.uci() for m in b.legal_moves) if on else []
            moves.append(ms[len(ms) // 2] if ms else None)
        if fen_a in self.pass_on:
            moves[0] = None
        return SearchResult(moves[0], moves[1], 0.0, 1, None, nodes, 1)

    def record(self, command):
        self.records.append(("record", command))
        word = command.split()[0]
        if word == "keep":
            self.kept += 1
        if word == "game":
            self.finished = self.kept if command.split()[2] != "discard" else 0
            self.kept = 0
        if word == "save":
            n = self.finished
            self.finished = 0
            return [f"info string record saved {n} {command.split(None, 1)[1]}"] if n else \
                ["info string record error nothing to save"]
        return []

    def acquire(self):
        self.refs += 1
        return self

    def release(self):
        self.refs -= 1


def _obs(seat="A_white", fen_a=START, ply=0, legal=("e2e4", "d2d4")):
    return Observation(now_ms=0, seat=seat, fens={"A": fen_a, "B": START}, clocks_ms=dict(CLOCKS),
                       to_move={"A": "A_white", "B": "B_white"}, legal_moves=list(legal), ply=ply,
                       last_move_ms={"A": 0, "B": 0})


def _ctl(proc, **kw):
    return Wave2TeamController("T1", proc, nodes=100, ms_per_node=1.0, clock_k=110.0, record=True, **kw)


def test_keep_drop_protocol():
    proc = RecordingProcess(pass_on={START})
    ctl = _ctl(proc)
    a = ctl.player("A_white")
    d1 = a.decide(_obs(ply=0))
    assert d1.kind == "wait"  # the pass: a decision, so its search is kept
    d2 = a.decide(_obs(ply=0))  # still sitting, same position: a re-look, dropped
    assert d2.kind == "wait"
    later = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR[] w KQkq - 0 2"
    d3 = a.decide(_obs(fen_a=later, ply=7, legal=("g1f3", "d2d4")))
    assert d3.kind == "move"
    recs = [r for r in proc.records if r[0] == "record"]
    assert recs == [("record", "keep 0"), ("record", "drop"), ("record", "keep 7")]
    assert [r[0] for r in proc.records] == ["search", "record"] * 3  # each search answered right after it
    t = ctl.telemetry()
    assert (t["records_kept"], t["records_dropped"], t["record_errors"]) == (2, 1, 0)


def test_cached_repeats_send_nothing_and_no_root_is_dropped():
    bad = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[Q] w KQkq - 0 1"
    proc = RecordingProcess(no_root={bad})
    ctl = _ctl(proc)
    ctl.player("A_white").decide(_obs(fen_a=bad))
    assert [r for r in proc.records if r[0] == "record"] == [("record", "drop")]
    ctl.player("A_white").decide(_obs())
    n = len(proc.records)
    ctl.player("B_black").decide(_obs(seat="B_black", legal=()))  # no legal moves: no search
    assert len(proc.records) == n


def test_finish_record_finishes_and_saves(tmp_path):
    proc = RecordingProcess()
    ctl = _ctl(proc)
    ctl.player("A_white").decide(_obs(ply=3))
    out = ctl.finish_record(1, "normal", str(tmp_path / "g.dst"), decisions=40)
    assert out == {"records": 1, "path": str(tmp_path / "g.dst")}
    assert ("record", "game 1 normal 40") in proc.records and ("record", f"save {tmp_path / 'g.dst'}") in proc.records
    ctl.player("A_white").decide(_obs(fen_a="8/8/8/8/8/8/8/K6k[] w - - 0 1", ply=4, legal=("a1a2",)))
    assert ctl.finish_record(-1, "discard", str(tmp_path / "h.dst")) == {"records": 0, "path": None}
    assert not any(r == ("record", f"save {tmp_path / 'h.dst'}") for r in proc.records)
    with pytest.raises(ValueError):
        ctl.finish_record(2, "normal", "x")
    with pytest.raises(RuntimeError):
        Wave2TeamController("T1", RecordingProcess()).finish_record(0, "normal", "x")


def test_validation_and_think_head_refused():
    for bad in ({"record": "yes"}, {"record": 1}, {"record": True, "think_head": True}):
        with pytest.raises(ValueError):
            Wave2TeamController("T1", RecordingProcess(), **bad)


def test_off_by_default_sends_no_record_commands_and_no_option():
    proc = RecordingProcess()
    ctl = Wave2TeamController("T1", proc, nodes=100, ms_per_node=1.0, clock_k=110.0)
    ctl.player("A_white").decide(_obs())
    assert ctl.record is False and not [r for r in proc.records if r[0] == "record"]
    plain = wave2_team("T1", nodes=8)["A_white"].controller
    assert "RecordSearches" not in plain.process.extra_options and plain.record is False
    rec = wave2_team("T1", nodes=8, record=True)["A_white"].controller
    assert rec.process.extra_options["RecordSearches"] == "true" and rec.record is True


def test_a_whole_game_keeps_every_new_main_search():
    proc = RecordingProcess()
    ctl = _ctl(proc, root_min_ms=100, root_lag_ms=75)
    players = {s: ctl.player(s) for s in ("A_white", "B_black")}
    players["A_black"] = PacedOpponent("A_black", 110)
    players["B_white"] = PacedOpponent("B_white", 110, sit_every=3)
    Simulator(BughouseState(60_000), players, game_id="g", setup="test", seed=5,
              **{**RULES_V3, "max_plies": 60}).run()
    t = ctl.telemetry()
    assert t["searches"] > 10 and t["records_kept"] + t["records_dropped"] == t["searches"]
    assert t["records_kept"] >= t["searches"] - 2
    assert t["wall_ms_total"] >= 0 and t["charged_ms_total"] > 0


def _record_binary():
    here = os.path.dirname(os.path.abspath(__file__))
    default = os.path.join(here, "..", "..", "third_party", "wave2-hivemind", "engine", "build-x2", "hivemind")
    return os.environ.get("WAVE2_RECORD_BINARY") or os.path.abspath(default)


@pytest.mark.skipif(not os.path.exists(_record_binary()), reason="needs a spec v8 wave 2 build (build-x2)")
def test_real_engine_records_a_chunk_the_trainer_reads(tmp_path):
    from arena.players.upstream import WAVE2_MODEL

    players = wave2_team("T1", nodes=32, binary=_record_binary(), model=WAVE2_MODEL, record=True, clock_k=110,
                         ms_per_node=0.5, max_nodes=48)
    ctl = players["A_white"].controller
    try:
        players["A_white"].decide(_obs(ply=0))
        players["A_white"].decide(_obs(fen_a="rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR[] w KQkq - 0 2",
                                       ply=2, legal=("g1f3", "d2d4")))
        out = ctl.finish_record(0, "normal", str(tmp_path / "real.dst"), decisions=10)
    finally:
        for p in players.values():
            p.close()
    assert out["records"] == 2 and os.path.getsize(tmp_path / "real.dst") > 0
    assert ctl.records_kept == 2 and ctl.record_errors == 0


class SitThenMoveProcess(RecordingProcess):
    """Passes on board A for the first ``sits`` searches of a position, then moves (a sitter that stops sitting)."""

    def __init__(self, sits=1):
        super().__init__()
        self.sits, self.seen = sits, {}

    def search_clock(self, fen_a, fen_b, *, team, nodes, **kw):
        n = self.seen[fen_a] = self.seen.get(fen_a, 0) + 1
        self.pass_on = {fen_a} if n <= self.sits else set()
        return super().search_clock(fen_a, fen_b, team=team, nodes=nodes, **kw)


def test_the_sitters_move_at_an_unchanged_position_is_kept():
    """Audit 2026-11-17 #12 again: after a kept pass, the search at the same position where the seat stops sitting
    and moves is the decisive sample; it is kept (the pass->move transition), the re-looks that still pass dropped."""
    proc = SitThenMoveProcess(sits=3)
    ctl = _ctl(proc)
    a = ctl.player("A_white")
    kinds = []
    for _ in range(4):
        kinds.append(a.decide(_obs(ply=5)).kind)  # a cached pass is not served again: each wake searches
    assert kinds == ["wait", "wait", "wait", "move"]
    recs = [r[1] for r in proc.records if r[0] == "record"]
    assert recs == ["keep 5", "drop", "drop", "keep 5"]
    t = ctl.telemetry()
    assert (t["records_kept"], t["records_dropped"]) == (2, 2)
    ctl._cache = None
    a.decide(_obs(ply=5))  # once it moved, another search of the same position is a re-look again
    assert [r[1] for r in proc.records if r[0] == "record"][4:] == ["drop"]
