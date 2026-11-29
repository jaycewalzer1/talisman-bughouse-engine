import pytest

from arena.interfaces import GameResult
from arena.state import BughouseState


def pocket(fen: str) -> str:
    return fen[fen.index("[") + 1:fen.index("]")]


# --- transfer ---------------------------------------------------------------------------------------

def test_capture_goes_to_partner_with_color_kept():
    s = BughouseState(60000)
    s.apply_move("A_white", "e2e4", 0)
    s.apply_move("A_black", "d7d5", 0)
    r = s.apply_move("A_white", "e4d5", 0)
    assert r.san == "exd5" and r.capture == "p"
    assert pocket(s.fen("A")) == ""  # capturer's own pocket not credited
    assert pocket(s.fen("B")) == "p"  # B_black (A_white's partner) gets a black pawn
    assert "P@e5" not in s.legal_moves("A_black")


def test_black_capture_goes_to_b_white_uppercase():
    s = BughouseState(60000, fens={"A": "4r2k/8/8/8/8/8/8/K3N3[] b - - 0 1"})
    r = s.apply_move("A_black", "e8e1", 0)
    assert r.capture == "N"
    assert pocket(s.fen("A")) == "" and pocket(s.fen("B")) == "N"


def test_promoted_piece_capture_transfers_as_pawn():
    s = BughouseState(60000, fens={"A": "4r2k/8/8/8/8/8/8/K3Q~3[] b - - 0 1"})
    r = s.apply_move("A_black", "e8e1", 0)
    assert r.capture == "P"
    assert pocket(s.fen("B")) == "P" and pocket(s.fen("A")) == ""


def test_promotion_then_capture_round_trip():
    s = BughouseState(60000, fens={"A": "k6r/4P3/8/8/8/8/8/K7[] w - - 0 1"})
    s.apply_move("A_white", "e7e8q", 0)
    assert "Q~" in s.fen("A")
    r = s.apply_move("A_black", "h8e8", 0)
    assert r.capture == "P"  # promoted queen goes to A_black's partner (B_white) as a white pawn
    assert pocket(s.fen("B")) == "P" and pocket(s.fen("A")) == ""


def test_drop_consumes_pocket():
    s = BughouseState(60000, fens={"B": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[N] w KQkq - 0 1"})
    assert "N@e4" in s.legal_moves("B_white")
    r = s.apply_move("B_white", "N@e4", 0)
    assert r.san == "N@e4" and r.capture is None
    assert pocket(s.fen("B")) == ""
    with pytest.raises(ValueError):
        s.apply_move("B_black", "N@e5", 0)  # black has no knight in pocket


def test_partner_capture_unlocks_drop():
    s = BughouseState(60000)
    for seat, uci in [("B_white", "e2e4"), ("B_black", "d7d5"), ("B_white", "e4d5")]:
        s.apply_move(seat, uci, 0)
    assert pocket(s.fen("A")) == "p"  # B_white's partner is A_black
    s.apply_move("A_white", "e2e4", 0)
    assert "P@e5" in s.legal_moves("A_black")
    s.apply_move("A_black", "P@e5", 0)
    assert pocket(s.fen("A")) == ""


# --- turns / legality -------------------------------------------------------------------------------

def test_turn_validation():
    s = BughouseState(60000)
    assert s.legal_moves("A_black") == []
    assert len(s.legal_moves("A_white")) == 20
    with pytest.raises(ValueError):
        s.apply_move("A_black", "e7e5", 0)
    with pytest.raises(ValueError):
        s.apply_move("A_white", "e2e5", 0)
    with pytest.raises(ValueError):
        s.apply_move("A_white", "garbage", 0)
    assert s.to_move("A") == "A_white" and s.to_move("B") == "B_white"
    s.apply_move("A_white", "e2e4", 0)
    assert s.to_move("A") == "A_black"


def test_castling_uci():
    s = BughouseState(60000, fens={"A": "4k3/8/8/8/8/8/8/4K2R[] w K - 0 1"})
    assert s.apply_move("A_white", "e1g1", 0).san == "O-O"


# --- clocks -----------------------------------------------------------------------------------------

def test_clocks_run_for_side_to_move_only():
    s = BughouseState(1000)
    assert s.advance_clocks(300) is None
    assert s.clocks_ms == {"A_white": 700, "A_black": 1000, "B_white": 700, "B_black": 1000}
    s.apply_move("A_white", "e2e4", 400)  # mover charged up to now first
    assert s.clocks_ms["A_white"] == 600 and s.clocks_ms["B_white"] == 600
    s.advance_clocks(500)
    assert s.clocks_ms["A_black"] == 900 and s.clocks_ms["A_white"] == 600


def test_increment():
    s = BughouseState(1000, increment_ms=200)
    s.apply_move("A_white", "e2e4", 100)
    assert s.clocks_ms["A_white"] == 1100


def test_flag_is_sticky_and_clamped():
    s = BughouseState(1000)
    s.apply_move("A_white", "e2e4", 400)
    r = s.advance_clocks(1500)
    assert r == GameResult(result="T1", reason="flag", board="B", loser_seat="B_white")
    assert s.clocks_ms["B_white"] == 0 and s.clocks_ms["A_black"] == 0
    assert s.result() == r
    assert s.advance_clocks(2000) is None and s.result() == r
    assert s.legal_moves("A_black") == []
    with pytest.raises(ValueError):
        s.apply_move("A_black", "e7e5", 2000)


def test_move_after_flag_time_rejected():
    # B_white starts with more time so only A_white flags at 1000 (equal clocks would be a double flag draw).
    s = BughouseState(1000, start_clocks_ms={"B_white": 2000})
    with pytest.raises(ValueError):
        s.apply_move("A_white", "e2e4", 1000)
    assert s.result().reason == "flag" and s.result().loser_seat == "A_white"


# --- terminal rules ---------------------------------------------------------------------------------

def test_smothered_knight_mate():
    s = BughouseState(60000, fens={"A": "6rk/6pp/7N/8/8/8/8/K7[] w - - 0 1"})
    s.apply_move("A_white", "h6f7", 0)
    assert s.result() == GameResult(result="T1", reason="checkmate", board="A", loser_seat="A_black")
    assert s.legal_moves("B_white") == []  # game over on both boards


def test_contact_queen_mate():
    s = BughouseState(60000, fens={"B": "7k/8/5K2/6Q1/8/8/8/8[] w - - 0 1"})
    s.apply_move("B_white", "g5g7", 0)
    assert s.result() == GameResult(result="T2", reason="checkmate", board="B", loser_seat="B_black")


def test_rook_check_on_open_file_is_not_mate():
    s = BughouseState(60000, fens={"A": "6rk/6p1/8/8/8/8/R7/K7[] w - - 0 1"})
    s.apply_move("A_white", "a2h2", 0)
    assert s.result() is None
    assert s.legal_moves("A_black") == []  # must wait for a piece; clock keeps running
    s.advance_clocks(1000)
    assert s.clocks_ms["A_black"] == 59000
    # partner B_white captures a black piece -> A_black can now block with a drop
    for seat, uci in [("B_white", "e2e4"), ("B_black", "d7d5"), ("B_white", "e4d5")]:
        s.apply_move(seat, uci, 1000)
    assert "P@h5" in s.legal_moves("A_black")
    s.apply_move("A_black", "P@h5", 1000)
    assert s.result() is None


def test_back_rank_check_with_empty_square_is_not_mate():
    s = BughouseState(60000, fens={"A": "6k1/5ppp/8/8/8/8/8/K3R3[] w - - 0 1"})
    s.apply_move("A_white", "e1e8", 0)
    assert s.result() is None


def test_protected_contact_rook_check_is_mate():
    s = BughouseState(60000, fens={"A": "R6k/6pp/5N2/8/8/8/8/K7[] w - - 0 1"})
    s.apply_move("A_white", "a8g8", 0)
    assert s.result() == GameResult(result="T1", reason="checkmate", board="A", loser_seat="A_black")


def test_double_check_without_king_move_is_mate():
    # Nh4-g6 discovers Rh1 along the open h-file: a drop can block only one of the two checks
    s = BughouseState(60000, fens={"A": "6rk/6p1/8/8/7N/8/8/K6R[qrbnp] w - - 0 1"})
    s.apply_move("A_white", "h4g6", 0)
    assert s.result() == GameResult(result="T1", reason="checkmate", board="A", loser_seat="A_black")


def test_stalemate_is_not_terminal():
    s = BughouseState(60000, fens={"A": "k7/8/1K6/8/8/8/8/2Q5[] w - - 0 1"})
    s.apply_move("A_white", "c1c7", 0)
    assert s.result() is None and s.legal_moves("A_black") == []
    assert s.to_move("A") == "A_black"


# --- fen / copy -------------------------------------------------------------------------------------

def test_fen_round_trip():
    s = BughouseState(60000)
    for seat, uci in [("A_white", "e2e4"), ("A_black", "d7d5"), ("A_white", "e4d5"), ("B_black", "e7e5")]:
        if seat == "B_black":
            s.apply_move("B_white", "g1f3", 0)
        s.apply_move(seat, uci, 0)
    s.apply_move("B_white", "f3e5", 0)
    fens = {"A": s.fen("A"), "B": s.fen("B")}
    assert pocket(fens["A"]) == "p" and pocket(fens["B"]) == "p"
    t = BughouseState(60000, fens=fens)
    assert t.fen("A") == fens["A"] and t.fen("B") == fens["B"]
    assert t.legal_moves("A_black") == s.legal_moves("A_black")
    assert s.fen("A").startswith("rnbqkbnr/ppp1pppp/8/3P4/8/8/PPPP1PPP/RNBQKBNR[p] b KQkq")


def test_copy_is_independent():
    s = BughouseState(60000)
    t = s.copy()
    t.apply_move("A_white", "e2e4", 500)
    assert s.to_move("A") == "A_white" and s.clocks_ms["A_white"] == 60000
    assert t.to_move("A") == "A_black"


# --- spec v3 rules: double flag, start clocks, repetition ------------------------------------------

@pytest.mark.parametrize("seat_low", ["A_white", "B_white"])
def test_double_flag_lower_clock_loses_regardless_of_seat(seat_low):
    other = "B_white" if seat_low == "A_white" else "A_white"
    s = BughouseState(1000, start_clocks_ms={seat_low: 400, other: 600})
    r = s.advance_clocks(5000)  # both run out inside one interval
    assert r.reason == "flag" and r.loser_seat == seat_low
    assert r.result == ("T1" if seat_low == "B_white" else "T2")


def test_double_flag_on_exact_tie_is_a_draw():
    s = BughouseState(1000)
    r = s.advance_clocks(1000)  # A_white and B_white both hit 0 at the same ms
    assert r == GameResult(result="draw", reason="double_flag")
    assert s.result() == r


def test_asymmetric_start_clocks_flag_the_right_seat():
    s = BughouseState(60000, start_clocks_ms={"A_white": 30000, "B_white": 45000})
    assert s.clocks_ms == {"A_white": 30000, "A_black": 60000, "B_white": 45000, "B_black": 60000}
    assert s.start_clocks_ms == s.clocks_ms
    s.apply_move("A_white", "e2e4", 10000)
    assert s.clocks_ms["A_white"] == 20000 and s.clocks_ms["B_white"] == 35000
    r = s.advance_clocks(100000)
    assert r.loser_seat == "B_white" and r.reason == "flag" and r.result == "T1"
    with pytest.raises(ValueError):
        BughouseState(1000, start_clocks_ms={"C_white": 1})


ROOKS = "1r4k1/8/8/8/8/8/8/K6R[N] w - - 0 1"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"


def _play(s, seats_moves):
    for seat, uci in seats_moves:
        assert s.result() is None, (seat, uci)
        s.apply_move(seat, uci, 0)
    return s.result()


def test_threefold_board_repetition_is_a_draw():
    s = BughouseState(60000, fens={"A": ROOKS, "B": START})
    shuffle = [("A_white", "h1h2"), ("A_black", "b8b7"), ("A_white", "h2h1"), ("A_black", "b7b8")]
    assert _play(s, shuffle) is None  # start position seen twice
    assert _play(s, shuffle[:3]) is None
    r = _play(s, shuffle[3:])  # and a third time
    assert r == GameResult(result="draw", reason="repetition", board="A")


def test_repetition_ignores_the_pocket_and_the_other_board():
    s = BughouseState(60000, fens={"A": ROOKS, "B": START})
    shuffle = [("A_white", "h1h2"), ("A_black", "b8b7"), ("A_white", "h2h1"), ("A_black", "b7b8")]
    _play(s, shuffle)
    _play(s, [("B_white", "e2e4"), ("B_black", "d7d5"), ("B_white", "e4d5")])  # A_black receives a pawn
    assert "p" in pocket(s.fen("A"))
    assert _play(s, shuffle) == GameResult(result="draw", reason="repetition", board="A")


def test_a_drop_resets_the_repetition_count():
    s = BughouseState(60000, fens={"A": ROOKS, "B": START})
    shuffle = [("A_white", "h1h2"), ("A_black", "b8b7"), ("A_white", "h2h1"), ("A_black", "b7b8")]
    _play(s, shuffle)  # the start position has now occurred twice
    # drop, recapture, and triangulate back to the start position: its third occurrence overall, but the first
    # since the drop
    r = _play(s, [("A_white", "N@b7"), ("A_black", "b8b7"), ("A_white", "h1h2"), ("A_black", "b7b6"),
                  ("A_white", "h2h1"), ("A_black", "b6b8")])
    assert r is None and s.fen("A").startswith("1r4k1/8/8/8/8/8/8/K6R")
    _play(s, shuffle)
    assert _play(s, shuffle) == GameResult(result="draw", reason="repetition", board="A")


def test_repetition_can_be_switched_off():
    s = BughouseState(60000, fens={"A": ROOKS, "B": START}, repetition=False)
    shuffle = [("A_white", "h1h2"), ("A_black", "b8b7"), ("A_white", "h2h1"), ("A_black", "b7b8")]
    assert _play(s, shuffle * 3) is None


A_WHITE_TO_MOVE = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1"
B_BLACK_TO_MOVE = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR[] b KQkq - 0 1"


def test_double_flag_of_two_partners_is_a_loss_for_their_team():
    """Audit 2026-11-17: A_white and B_black (both T1) hit 0 at the same ms. Only one team flagged, so T1 loses
    (the engine's flag_losers agrees); a draw needs one flagged seat from each team."""
    s = BughouseState(1000, fens={"A": A_WHITE_TO_MOVE, "B": B_BLACK_TO_MOVE})
    assert s.to_move("A") == "A_white" and s.to_move("B") == "B_black"
    r = s.advance_clocks(1500)
    assert r.result == "T2" and r.reason == "flag" and r.loser_seat in ("A_white", "B_black")


def test_rules_v2_profile_restores_the_old_arena():
    from arena.state import state_rules
    assert state_rules("v3") == {}
    s = BughouseState(1000, **state_rules("v2"))
    r = s.advance_clocks(1000)  # exact tie of A_white and B_white: the old seat-name tie-break, not a draw
    assert r.reason == "flag" and r.loser_seat == "A_white"
    s = BughouseState(1000, **state_rules(None))
    with pytest.raises(ValueError):
        s.apply_move("A_white", "e2e4", 1000)
    assert s.result().reason == "flag" and s.result().loser_seat == "A_white"
    s = BughouseState(60000, fens={"A": ROOKS, "B": START}, **state_rules("v2"))
    shuffle = [("A_white", "h1h2"), ("A_black", "b8b7"), ("A_white", "h2h1"), ("A_black", "b7b8")]
    assert _play(s, shuffle * 3) is None  # no repetition draw under v2
    with pytest.raises(ValueError):
        state_rules("v9")


def test_real_rules_count_repetitions_across_drops():
    # docs/real_rules.md A10 (the user, 2026-11-29): under "real" a drop does not reset the count; v3 keeps the reset.
    from arena.state import state_rules

    assert state_rules("real") == {"repetition_drop_reset": False}
    assert state_rules("v3") == {}
    for rules, reset in (("v3", True), ("real", False)):
        state = BughouseState(60000, **state_rules(rules))
        assert state.repetition_drop_reset is reset


def test_without_the_drop_reset_the_third_occurrence_across_a_drop_is_a_draw():
    s = BughouseState(60000, fens={"A": ROOKS, "B": START}, repetition_drop_reset=False)
    shuffle = [("A_white", "h1h2"), ("A_black", "b8b7"), ("A_white", "h2h1"), ("A_black", "b7b8")]
    _play(s, shuffle)  # the start position has now occurred twice
    # the same drop and triangulation as test_a_drop_resets_the_repetition_count: here it is the third occurrence
    r = _play(s, [("A_white", "N@b7"), ("A_black", "b8b7"), ("A_white", "h1h2"), ("A_black", "b7b6"),
                  ("A_white", "h2h1"), ("A_black", "b6b8")])
    assert r == GameResult(result="draw", reason="repetition", board="A")
