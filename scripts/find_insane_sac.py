#!/usr/bin/env python3
"""Scan all 392 wins from the Talisman v9 392-4-4 benchmark run and rank the most
insane cross-board sacrifices ending in checkmate.

Benchmark scanned by default:
  runs/bench_v9/after_p1/stock_equal_120s  (Talisman v9 Phase 1 vs. upstream-it13, 392W-4D-4L)

Criteria implemented:
  1. 4-to-12 ply sequence ending in bughouse checkmate.
  2. Mandatory cross-board causal link: a piece captured by our Feeder board is passed to
     our Killer board (where the pocket causally needed that piece) and dropped within
     1-4 plies to deliver immediate checkmate or forced mate-in-2.
  3. True Sacrifice Magnitude (excluding equal QxQ / Q-drop trades!): heavy weight when
     Feeder genuinely sacrifices a Queen (for nothing / pawn / minor / rook, net >=4-9 pts lost),
     sacrifices >=8 material points, or deliberately leaves its own Queen or King (mate-in-1)
     hanging on Feeder purely to feed Killer's pocket.
  4. Hanging-piece chaos: peak hanging / en-prise pieces across both boards during the sequence.
  5. Joint-eval spike: runs `runs/release_v9/talisman-v9-phase1.onnx` (130-channel wide
     value/WDL head) across every ply + counterfactual pre-transfer vs. post-transfer, alongside
     Talisman v9's own logged `RealJointTree` MCTS evals (kept strictly separate from opponent evals).
  6. Clock-stall bonus: explicit `stall` (sit) events and cross-board timestamp waiting.
  7. Pacing penalty: penalizes sequences > 10 plies so the 12-15s clip stays razor-punchy.

Usage:
  third_party/wave2-hivemind/.venv/bin/python scripts/find_insane_sac.py \
      [--bench-dir runs/bench_v9/after_p1/stock_equal_120s] \
      [--model runs/release_v9/talisman-v9-phase1.onnx] \
      [--top 10] [--out-json runs/insane_sac_candidates.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
W2_SRC = REPO_ROOT / "third_party" / "wave2-hivemind" / "src"
TOOLS_DIR = REPO_ROOT / "tools"
for p in (str(REPO_ROOT), str(W2_SRC), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import chess  # noqa: E402
from chess.variant import CrazyhouseBoard  # noqa: E402
from arena.state import is_bughouse_mate  # noqa: E402
from bughouse_theory_lab import OnnxTheoryModel, _clone_bb, _encode_item  # noqa: E402
from hivemind.domain.board import BughouseBoard  # noqa: E402

PIECE_VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}
SYM_VAL = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9, "K": 0}
PIECE_NAME = {"P": "Pawn", "N": "Knight", "B": "Bishop", "R": "Rook", "Q": "Queen", "K": "King"}
SEAT_TO_W2 = {"A_white": "Aw", "A_black": "Ab", "B_white": "Bw", "B_black": "Bb"}
BOARD_IDX = {"A": 0, "B": 1}
SEAT_COLOR = {
    "A_white": chess.WHITE,
    "A_black": chess.BLACK,
    "B_white": chess.WHITE,
    "B_black": chess.BLACK,
}
PARTNER_SEAT = {
    "A_white": "B_black",
    "B_black": "A_white",
    "A_black": "B_white",
    "B_white": "A_black",
}


def on_board_material(board: CrazyhouseBoard, color: chess.Color) -> int:
    total = 0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += len(board.pieces(pt, color)) * PIECE_VAL[pt]
    return total


def total_local_material_with_pocket(board: CrazyhouseBoard, color: chess.Color) -> int:
    """On-board + own-pocket material on a single board (so dropping from pocket doesn't look like
    gaining free material, and losing a dropped Queen counts as losing 9 pts invested on this board)."""
    total = on_board_material(board, color)
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        total += board.pockets[color].count(pt) * PIECE_VAL[pt]
    return total


def static_see_approx(board: CrazyhouseBoard, sq: chess.Square, victim_color: chess.Color) -> int:
    """Static exchange estimate if `!victim_color` initiates captures on `sq`."""
    piece = board.piece_at(sq)
    if piece is None or piece.color != victim_color or piece.piece_type == chess.KING:
        return 0
    attacker_color = not victim_color
    atk_sqs = list(board.attackers(attacker_color, sq))
    if not atk_sqs:
        return 0
    atk_vals = sorted(
        PIECE_VAL[board.piece_type_at(a)] for a in atk_sqs if board.piece_type_at(a) is not None
    )
    if not atk_vals:
        return 0
    def_sqs = list(board.attackers(victim_color, sq))
    def_vals = sorted(
        PIECE_VAL[board.piece_type_at(d)] for d in def_sqs if board.piece_type_at(d) is not None
    )

    vals = [PIECE_VAL[piece.piece_type]]
    cur_piece_val = atk_vals[0]
    ai, di = 1, 0
    turn_def = True
    while True:
        if turn_def:
            if di >= len(def_vals):
                break
            vals.append(cur_piece_val)
            cur_piece_val = def_vals[di]
            di += 1
        else:
            if ai >= len(atk_vals):
                break
            vals.append(cur_piece_val)
            cur_piece_val = atk_vals[ai]
            ai += 1
        turn_def = not turn_def

    gain = [0] * len(vals)
    gain[-1] = vals[-1]
    for i in range(len(vals) - 2, -1, -1):
        gain[i] = max(0, vals[i] - gain[i + 1])
    return gain[0]


def find_hanging_pieces(board: CrazyhouseBoard, board_label: str) -> list[dict]:
    """Return all en-prise / hanging non-king pieces on `board`."""
    hanging = []
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p is None or p.piece_type == chess.KING:
            continue
        see_gain = static_see_approx(board, sq, p.color)
        if see_gain > 0:
            hanging.append(
                {
                    "board": board_label,
                    "square": chess.square_name(sq),
                    "piece": p.symbol().upper(),
                    "color": "white" if p.color == chess.WHITE else "black",
                    "value": PIECE_VAL[p.piece_type],
                    "see_loss": see_gain,
                }
            )
    return hanging


def best_legal_opponent_threat(board: CrazyhouseBoard) -> tuple[bool, int, str | None, str | None, int | None]:
    """Assuming it is `board.turn` (opponent on Feeder board) to move right now:
    returns (has_mate_in_1, max_see_gain, best_capture_san, victim_sym, victim_sq)."""
    best_gain = 0
    best_san = None
    best_victim = None
    best_sq = None
    mover = board.turn
    for mv in board.legal_moves:
        board.push(mv)
        is_m = is_bughouse_mate(board)
        board.pop()
        if is_m:
            return True, 100, board.san(mv), "K", mv.to_square
        if mv.drop is None and board.is_capture(mv):
            victim = board.piece_at(mv.to_square)
            v_val = PIECE_VAL[victim.piece_type] if victim else 1
            san = board.san(mv)
            board.push(mv)
            mover_piece = board.piece_at(mv.to_square)
            recap_loss = static_see_approx(board, mv.to_square, mover) if mover_piece else 0
            board.pop()
            net_gain = v_val - recap_loss
            if net_gain > best_gain:
                best_gain = net_gain
                best_san = san
                best_victim = victim.symbol().upper() if victim else "P"
                best_sq = mv.to_square
    return False, best_gain, best_san, best_victim, best_sq


def is_forced_mate_in_2_after_drop(board_after_drop: CrazyhouseBoard) -> bool:
    """Verify that after Killer's drop move, EVERY legal opponent response on Killer's board
    allows an immediate legal bughouse checkmate on Killer's next move."""
    opp_moves = list(board_after_drop.legal_moves)
    if not opp_moves:
        return is_bughouse_mate(board_after_drop)
    if len(opp_moves) > 28:
        return False
    for opp_mv in opp_moves:
        b1 = board_after_drop.copy(stack=False)
        mover = b1.turn
        poc = b1.pockets[mover]
        before_cnt = {pt: poc.count(pt) for pt in chess.PIECE_TYPES}
        b1.push(opp_mv)
        for pt in chess.PIECE_TYPES:
            if poc.count(pt) > before_cnt[pt]:
                poc.remove(pt)
        can_mate = False
        for our_mv in b1.legal_moves:
            b1.push(our_mv)
            if is_bughouse_mate(b1):
                can_mate = True
                b1.pop()
                break
            b1.pop()
        if not can_mate:
            return False
    return True


def parse_and_replay_game(game_path: Path, row: dict, part_name: str, global_idx: int) -> dict | None:
    evs = [json.loads(line) for line in open(game_path) if line.strip()]
    start_ev = next((e for e in evs if e["type"] == "game_start"), None)
    end_ev = next((e for e in reversed(evs) if e["type"] == "game_end"), None)
    if not start_ev or not end_ev or end_ev.get("reason") != "checkmate":
        return None

    us_team = row["contender_team"]  # "T1" or "T2"
    team_color = chess.WHITE if us_team == "T1" else chess.BLACK
    seats_meta = start_ev["seats"]

    bb = BughouseBoard()
    bb.boards[0].set_fen(start_ev["fens"]["A"])
    bb.boards[1].set_fen(start_ev["fens"]["B"])

    base_ms = int(start_ev.get("base_ms", 120000))
    clocks = [int(start_ev["clocks"][s]) for s in ("A_white", "A_black", "B_white", "B_black")]
    board_last_ms = [0, 0]
    turn_start_ms = {"A": 0, "B": 0}
    recent_lands: list[tuple[str, str, int]] = []

    last_finished_think: dict[str, dict] = {}
    active_stalls: dict[str, tuple[int, str | None]] = {}
    stall_intervals: list[dict] = []

    states = [
        {
            "ply": 0,
            "ts": 0,
            "bb": _clone_bb(bb),
            "fens": {"A": bb.boards[0].fen(), "B": bb.boards[1].fen()},
            "clocks": list(clocks),
            "board_last_ms": list(board_last_ms),
            "recent_lands": list(recent_lands),
        }
    ]
    moves = []

    evs_len = len(evs)
    for idx, ev in enumerate(evs):
        etype = ev["type"]
        if etype == "stall":
            seat = ev["seat"]
            ts = int(ev["ts"])
            if ev.get("active"):
                active_stalls[seat] = (ts, ev.get("reason"))
            else:
                if seat in active_stalls:
                    st_ts, reason = active_stalls.pop(seat)
                    stall_intervals.append(
                        {
                            "seat": seat,
                            "team": seats_meta[seat]["team"],
                            "start_ts": st_ts,
                            "end_ts": ts,
                            "dur_ms": max(0, ts - st_ts),
                            "reason": reason,
                        }
                    )
        elif etype == "thinking":
            if ev.get("phase") == "end":
                last_finished_think[ev["seat"]] = ev
        elif etype == "move":
            ply = len(moves) + 1
            b_str = ev["board"]
            b_idx = BOARD_IDX[b_str]
            seat = ev["seat"]
            team = seats_meta[seat]["team"]
            is_us = team == us_team
            ts = int(ev["ts"])
            uci = ev["uci"]
            san = ev["san"]
            is_drop = bool(ev.get("isDrop"))

            single_before = bb.boards[b_idx]
            mv_obj = chess.Move.from_uci(uci)
            if is_drop:
                moved_sym = chess.piece_symbol(mv_obj.drop).upper()
            else:
                mp = single_before.piece_at(mv_obj.from_square)
                moved_sym = mp.symbol().upper() if mp else "P"

            # True chess piece captured on board (before promoted-to-pawn pocket conversion!)
            board_captured_sym = None
            if not is_drop and single_before.is_capture(mv_obj):
                vp = single_before.piece_at(mv_obj.to_square)
                board_captured_sym = vp.symbol().upper() if vp else "P"

            passed_piece = None
            passed_to = None
            if idx + 1 < evs_len and evs[idx + 1]["type"] == "pass":
                pev = evs[idx + 1]
                passed_piece = pev["piece"].upper()
                passed_to = pev["toSeat"]
                recent_lands.append((SEAT_TO_W2[passed_to], passed_piece, ts))

            bb.push(b_idx, mv_obj)
            clocks = [int(ev["clocks"][s]) for s in ("A_white", "A_black", "B_white", "B_black")]

            th = last_finished_think.get(seat)
            our_mcts_eval = None
            opp_mcts_our_eval = None
            think_ms = 0
            nodes = 0
            if th is not None and th.get("ts") == ts:
                think_ms = int(th.get("think_ms") or 0)
                nodes = int(th.get("nodes") or 0)
                if th.get("eval") is not None:
                    raw_ev = float(th["eval"])
                    if is_us:
                        our_mcts_eval = raw_ev
                    else:
                        opp_mcts_our_eval = -raw_ev

            t_turn_started = turn_start_ms[b_str]
            turn_wait_ms = max(0, ts - t_turn_started)
            turn_start_ms[b_str] = ts
            board_last_ms[b_idx] = ts

            moves.append(
                {
                    "ply": ply,
                    "seq": ev["seq"],
                    "ts": ts,
                    "board": b_str,
                    "board_idx": b_idx,
                    "seat": seat,
                    "team": team,
                    "is_us": is_us,
                    "uci": uci,
                    "san": san,
                    "is_drop": is_drop,
                    "to_sq": mv_obj.to_square,
                    "from_sq": mv_obj.from_square,
                    "moved_piece": moved_sym,
                    "moved_val": SYM_VAL.get(moved_sym, 1),
                    "board_captured_piece": board_captured_sym,
                    "board_captured_val": SYM_VAL.get(board_captured_sym, 0) if board_captured_sym else 0,
                    "passed_piece": passed_piece,
                    "passed_to": passed_to,
                    "think_ms": think_ms,
                    "turn_started_ts": t_turn_started,
                    "turn_wait_ms": turn_wait_ms,
                    "nodes": nodes,
                    "our_mcts_eval": our_mcts_eval,
                    "opp_mcts_our_eval": opp_mcts_our_eval,
                }
            )
            states.append(
                {
                    "ply": ply,
                    "ts": ts,
                    "bb": _clone_bb(bb),
                    "fens": {"A": bb.boards[0].fen(), "B": bb.boards[1].fen()},
                    "clocks": list(clocks),
                    "board_last_ms": list(board_last_ms),
                    "recent_lands": list(recent_lands),
                }
            )

    end_ts = int(end_ev["ts"])
    for seat, (st_ts, reason) in active_stalls.items():
        stall_intervals.append(
            {
                "seat": seat,
                "team": seats_meta[seat]["team"],
                "start_ts": st_ts,
                "end_ts": end_ts,
                "dur_ms": max(0, end_ts - st_ts),
                "reason": reason,
            }
        )

    return {
        "uid": f"{part_name}/{row['game_id']}",
        "global_game_num": global_idx,
        "game_id": row["game_id"],
        "part": part_name,
        "file": str(game_path.relative_to(REPO_ROOT)),
        "opponent": row.get("opponent", "upstream-it13"),
        "opening": row.get("opening", ""),
        "us_team": us_team,
        "team_color": team_color,
        "base_ms": base_ms,
        "mate_board": end_ev["board"],
        "loser_seat": end_ev["loserSeat"],
        "total_plies": len(moves),
        "duration_ms": end_ts,
        "seats_meta": seats_meta,
        "states": states,
        "moves": moves,
        "stalls": stall_intervals,
    }


def encode_snapshot_for_net(snap: dict, team_color: chess.Color) -> np.ndarray:
    ts = snap["ts"]
    el_a = float(max(0, ts - snap["board_last_ms"][0]))
    el_b = float(max(0, ts - snap["board_last_ms"][1]))
    lands = [
        (s_nm, pl, ts - t_l)
        for s_nm, pl, t_l in snap["recent_lands"]
        if 0 <= ts - t_l < 5000
    ]
    mt_map = {chess.WHITE: 1100, chess.BLACK: 1100}
    return _encode_item(snap["bb"], team_color, snap["clocks"], (el_a, el_b), lands, mt_map)


def wdl_to_win_prob(wdl_logits: np.ndarray) -> float:
    m = float(np.max(wdl_logits))
    e = np.exp(wdl_logits - m)
    p = e / float(np.sum(e))
    return float((p[2] + 0.5 * p[1]) * 100.0)


def analyze_feeder_sacrifice(
    moves: list[dict],
    states: list[dict],
    start_ply: int,
    cap_ply: int,
    end_ply: int,
    feeder_board: str,
    feeder_b_idx: int,
    feeder_seat: str,
    feeder_color: chess.Color,
) -> dict:
    """Rigorously measure TRUE material sacrificed on Feeder board (filtering out equal QxQ trades!)."""
    feeder_our_moves = [
        moves[p - 1]
        for p in range(start_ply, cap_ply + 1)
        if moves[p - 1]["seat"] == feeder_seat
    ]
    if not feeder_our_moves:
        return {"valid": False}

    # 1. Compute realized on-board exchange on Feeder across [start_ply .. end_ply]:
    #    - Value of our pieces (or our drops!) captured by opponent on Feeder
    #    - Minus value of opponent pieces captured by us on Feeder
    our_value_lost_realized = 0
    opp_value_taken_realized = 0
    our_queens_eaten = 0
    opp_queens_eaten = 0

    for p in range(start_ply, end_ply + 1):
        mv = moves[p - 1]
        if mv["board"] != feeder_board:
            continue
        if mv["is_us"]:
            v_c = mv["board_captured_val"]
            opp_value_taken_realized += v_c
            if mv["board_captured_piece"] == "Q":
                opp_queens_eaten += 1
        else:
            v_c = mv["board_captured_val"]
            our_value_lost_realized += v_c
            if mv["board_captured_piece"] == "Q":
                our_queens_eaten += 1

    realized_net_sac = our_value_lost_realized - opp_value_taken_realized

    # 2. Check UNREALIZED hanging pieces / mate-in-1 left on Feeder board at the end of Feeder's play!
    #    (Crucial when Feeder sacs/hangs its Queen or King at `cap_ply` and Killer mates 1 ply later
    #     before opponent on Feeder even gets to execute the capture!)
    last_feeder_ply = max(
        p for p in range(start_ply, end_ply + 1) if moves[p - 1]["board"] == feeder_board
    )
    last_feeder_mv = moves[last_feeder_ply - 1]
    fb_last = states[last_feeder_ply]["bb"].boards[feeder_b_idx]

    unplayed_opp_mate1 = False
    unplayed_opp_gain = 0
    unplayed_opp_san = None
    unplayed_opp_victim = None
    if last_feeder_mv["is_us"]:
        # Opponent on Feeder never moved again before Killer finished checkmate!
        unplayed_opp_mate1, unplayed_opp_gain, unplayed_opp_san, unplayed_opp_victim, _ = (
            best_legal_opponent_threat(fb_last)
        )

    # Also check if at ANY move `fm` by Feeder in `[start_ply .. cap_ply]`, Feeder allowed immediate mate-in-1
    king_left_in_mate1 = unplayed_opp_mate1
    move_sac_details = []
    active_queen_sac_move = None
    hung_queen_move = None

    for fm in feeder_our_moves:
        fp = fm["ply"]
        fb_after = states[fp]["bb"].boards[feeder_b_idx]
        m1_here, best_g, best_san, best_vic, best_sq = best_legal_opponent_threat(fb_after)
        if m1_here:
            king_left_in_mate1 = True

        v_captured_now = fm["board_captured_val"]
        # True net SEE loss on the destination square of `fm`, AFTER subtracting what `fm` just captured!
        see_on_dest = static_see_approx(fb_after, fm["to_sq"], feeder_color)
        net_dest_sac = see_on_dest - v_captured_now  # e.g., Qxf2+ (1) into Rxe2/Kxf2 (9) => 9 - 1 = +8 net sac!
        # Whereas Qxd5 (capturing Q=9) into cxd5 (9) => 9 - 9 = 0 (equal trade, NOT a sac!)

        # Check if Feeder ignored an ALREADY-ATTACKED Queen elsewhere on `feeder_board`
        ignored_elsewhere_gain = 0
        if best_sq is not None and best_sq != fm["to_sq"]:
            ignored_elsewhere_gain = best_g - v_captured_now

        if fm["moved_piece"] == "Q" and net_dest_sac >= 4:
            # Active Queen sacrifice for nothing / pawn / minor / rook!
            if active_queen_sac_move is None or net_dest_sac > active_queen_sac_move["net_sac"]:
                active_queen_sac_move = {
                    "ply": fp,
                    "san": fm["san"],
                    "uci": fm["uci"],
                    "from_sq": chess.square_name(fm["from_sq"]) if fm["from_sq"] is not None else None,
                    "to_sq": chess.square_name(fm["to_sq"]),
                    "is_drop": fm["is_drop"],
                    "captured": fm["board_captured_piece"],
                    "net_sac": net_dest_sac,
                    "opp_refutation": best_san,
                }
        elif best_vic == "Q" and best_sq != fm["to_sq"] and ignored_elsewhere_gain >= 5:
            # Feeder deliberately left its existing on-board Queen hanging en prise elsewhere!
            if hung_queen_move is None or ignored_elsewhere_gain > hung_queen_move["net_sac"]:
                hung_queen_move = {
                    "ply": fp,
                    "san": fm["san"],
                    "uci": fm["uci"],
                    "hung_queen_sq": chess.square_name(best_sq),
                    "captured": fm["board_captured_piece"],
                    "net_sac": ignored_elsewhere_gain,
                    "opp_refutation": best_san,
                }

        move_sac_details.append(
            {
                "ply": fp,
                "san": fm["san"],
                "moved_piece": fm["moved_piece"],
                "captured": fm["board_captured_piece"],
                "net_dest_sac": max(0, net_dest_sac),
                "ignored_elsewhere_gain": max(0, ignored_elsewhere_gain),
                "allows_mate_in_1": m1_here,
                "opp_best_reply": best_san,
            }
        )

    total_projected_net_sac = realized_net_sac + unplayed_opp_gain
    best_single_move_sac = max(
        (max(d["net_dest_sac"], d["ignored_elsewhere_gain"]) for d in move_sac_details),
        default=0,
    )
    true_sac_pts = max(total_projected_net_sac, best_single_move_sac)

    # Verify Queen sac wasn't compensated by eating opponent's Queen back on Feeder (unless 2 Queens sacced!)
    net_queens_lost = our_queens_eaten + (1 if unplayed_opp_victim == "Q" and unplayed_opp_gain >= 5 else 0) - opp_queens_eaten
    is_true_active_queen_sac = active_queen_sac_move is not None and (net_queens_lost >= 1 or true_sac_pts >= 5)
    is_true_hung_queen = (not is_true_active_queen_sac) and hung_queen_move is not None and (net_queens_lost >= 1 or true_sac_pts >= 5)

    # Worst projected local board material balance on Feeder (from Feeder's perspective)
    fb_end = states[end_ply]["bb"].boards[feeder_b_idx]
    end_board_diff = on_board_material(fb_end, feeder_color) - on_board_material(fb_end, not feeder_color)
    projected_local_diff = -20 if king_left_in_mate1 else (end_board_diff - unplayed_opp_gain)

    if not king_left_in_mate1 and true_sac_pts < 2 and not is_true_active_queen_sac and not is_true_hung_queen:
        return {"valid": False}

    # Build exact human-readable label for the sacrifice
    if is_true_active_queen_sac:
        if our_queens_eaten >= 2 and opp_queens_eaten == 0:
            label = f"TWO Queens ({active_queen_sac_move['san']}, {true_sac_pts} pts!)"
        else:
            cap_str = f" for {PIECE_NAME[active_queen_sac_move['captured']]}" if active_queen_sac_move["captured"] else " for nothing"
            label = f"Queen ({active_queen_sac_move['san']}{cap_str}, -{active_queen_sac_move['net_sac']} pts)"
    elif is_true_hung_queen:
        label = f"Queen left hanging on {hung_queen_move['hung_queen_sq']} ({hung_queen_move['san']}, -{hung_queen_move['net_sac']} pts)"
    elif king_left_in_mate1 and true_sac_pts >= 4:
        label = f"King (allows mate-in-1) + {true_sac_pts} pts"
    elif king_left_in_mate1:
        label = "King (deliberately allows mate-in-1)"
    else:
        top_mv = max(move_sac_details, key=lambda d: max(d["net_dest_sac"], d["ignored_elsewhere_gain"]))
        p_nm = PIECE_NAME.get(top_mv["moved_piece"], top_mv["moved_piece"])
        label = f"{p_nm} ({top_mv['san']}, -{true_sac_pts} pts)"

    return {
        "valid": True,
        "true_sac_pts": int(true_sac_pts),
        "realized_net_sac": int(realized_net_sac),
        "unplayed_opp_gain": int(unplayed_opp_gain),
        "unplayed_opp_san": unplayed_opp_san,
        "unplayed_opp_victim": unplayed_opp_victim,
        "our_queens_eaten": our_queens_eaten,
        "opp_queens_eaten": opp_queens_eaten,
        "is_true_active_queen_sac": is_true_active_queen_sac,
        "is_true_hung_queen": is_true_hung_queen,
        "king_left_in_mate1": king_left_in_mate1,
        "active_queen_sac_move": active_queen_sac_move,
        "hung_queen_move": hung_queen_move,
        "projected_local_diff": int(projected_local_diff),
        "end_board_diff": int(end_board_diff),
        "sac_label": label,
        "move_sac_details": move_sac_details,
    }


def detect_candidates_in_game(g: dict, model: OnnxTheoryModel) -> list[dict]:
    N = g["total_plies"]
    if N < 4:
        return []

    moves = g["moves"]
    states = g["states"]
    m_end = moves[-1]
    killer_board = m_end["board"]
    killer_b_idx = BOARD_IDX[killer_board]
    killer_seat = m_end["seat"]
    killer_color = SEAT_COLOR[killer_seat]

    feeder_board = "B" if killer_board == "A" else "A"
    feeder_b_idx = BOARD_IDX[feeder_board]
    feeder_seat = PARTNER_SEAT[killer_seat]
    feeder_color = SEAT_COLOR[feeder_seat]

    drop_targets: list[tuple[int, str]] = []
    if m_end["is_drop"]:
        drop_targets.append((N, "mate-in-1"))

    killer_board_plies = [m["ply"] for m in moves if m["board"] == killer_board]
    if len(killer_board_plies) >= 3:
        prev_our_ply = killer_board_plies[-3]
        m_prev = moves[prev_our_ply - 1]
        if m_prev["seat"] == killer_seat and m_prev["is_drop"] and (N - prev_our_ply) <= 5:
            b_after_drop = states[prev_our_ply]["bb"].boards[killer_b_idx]
            if is_forced_mate_in_2_after_drop(b_after_drop):
                drop_targets.append((prev_our_ply, "mate-in-2"))

    if not drop_targets:
        return []

    causal_links = []
    for drop_ply, mate_kind in drop_targets:
        m_drop = moves[drop_ply - 1]
        p_drop = m_drop["moved_piece"]
        pt_drop = chess.PIECE_SYMBOLS.index(p_drop.lower())

        for cap_ply in range(max(1, drop_ply - 4), drop_ply):
            m_cap = moves[cap_ply - 1]
            if m_cap["seat"] != feeder_seat or m_cap["passed_piece"] != p_drop:
                continue
            pre_cap_board = states[cap_ply - 1]["bb"].boards[killer_b_idx]
            pre_count = pre_cap_board.pockets[killer_color].count(pt_drop)
            inter_drops = sum(
                1
                for p in range(cap_ply + 1, drop_ply)
                if moves[p - 1]["seat"] == killer_seat
                and moves[p - 1]["is_drop"]
                and moves[p - 1]["moved_piece"] == p_drop
            )
            if pre_count - inter_drops <= 0:
                causal_links.append((cap_ply, drop_ply, mate_kind, p_drop))

    if not causal_links:
        return []

    # Batch-run ONNX value head across the tail plies + counterfactuals without transfer
    eval_start_ply = max(0, N - 13)
    plane_list = []
    ply_to_idx = {}
    for p in range(eval_start_ply, N + 1):
        ply_to_idx[p] = len(plane_list)
        plane_list.append(encode_snapshot_for_net(states[p], g["team_color"]))

    cf_idx_map = {}
    for cap_ply, drop_ply, mate_kind, p_drop in causal_links:
        if (cap_ply, p_drop) not in cf_idx_map:
            snap_cf = dict(states[cap_ply])
            bb_cf = _clone_bb(states[cap_ply]["bb"])
            pt_drop = chess.PIECE_SYMBOLS.index(p_drop.lower())
            if bb_cf.boards[killer_b_idx].pockets[killer_color].count(pt_drop) > 0:
                bb_cf.boards[killer_b_idx].pockets[killer_color].remove(pt_drop)
            snap_cf["bb"] = bb_cf
            snap_cf["recent_lands"] = [
                x for x in states[cap_ply]["recent_lands"] if x[2] != states[cap_ply]["ts"]
            ]
            cf_idx_map[(cap_ply, p_drop)] = len(plane_list)
            plane_list.append(encode_snapshot_for_net(snap_cf, g["team_color"]))

    net_out = model.infer(np.stack(plane_list))
    win_probs = {
        p: (100.0 if p == N else wdl_to_win_prob(net_out["wdl_out"][idx]))
        for p, idx in ply_to_idx.items()
    }
    raw_vh_probs = {
        p: wdl_to_win_prob(net_out["wdl_out"][idx]) for p, idx in ply_to_idx.items()
    }
    raw_values = {
        p: (1.0 if p == N else float(net_out["value"][idx, 0])) for p, idx in ply_to_idx.items()
    }
    cf_win_probs = {
        k: wdl_to_win_prob(net_out["wdl_out"][idx]) for k, idx in cf_idx_map.items()
    }

    best_for_game: dict | None = None

    for cap_ply, drop_ply, mate_kind, p_drop in causal_links:
        m_cap = moves[cap_ply - 1]
        m_drop = moves[drop_ply - 1]

        min_start = max(1, N - 11)
        max_start = min(cap_ply, N - 3)
        if min_start > max_start:
            continue

        for start_ply in range(min_start, max_start + 1):
            seq_plies = N - start_ply + 1  # 4..12

            sac = analyze_feeder_sacrifice(
                moves,
                states,
                start_ply,
                cap_ply,
                N,
                feeder_board,
                feeder_b_idx,
                feeder_seat,
                feeder_color,
            )
            if not sac["valid"]:
                continue

            # Peak hanging pieces across both boards during the sequence
            peak_hanging = 0
            peak_hanging_ply = start_ply
            peak_hanging_list = []
            for p in range(start_ply - 1, N + 1):
                ha = find_hanging_pieces(states[p]["bb"].boards[0], "A")
                hb = find_hanging_pieces(states[p]["bb"].boards[1], "B")
                tot_h = len(ha) + len(hb)
                if tot_h > peak_hanging:
                    peak_hanging = tot_h
                    peak_hanging_ply = p
                    peak_hanging_list = ha + hb

            # Joint-eval metrics (strictly separating Talisman's own Value Head, Counterfactual, and Talisman's own MCTS!)
            pre_plies = list(range(start_ply - 1, cap_ply))
            wp_seq_start = win_probs[start_ply - 1]
            wp_min_before = min(win_probs[p] for p in pre_plies)
            wp_pre_cap = win_probs[cap_ply - 1]
            wp_no_transfer = cf_win_probs[(cap_ply, p_drop)]
            wp_post_transfer = raw_vh_probs[cap_ply]

            our_mcts_before_vals = [
                (moves[p - 1]["our_mcts_eval"] + 1.0) * 50.0
                for p in range(max(1, start_ply - 2), cap_ply)
                if moves[p - 1]["our_mcts_eval"] is not None
            ]
            our_mcts_after_vals = [
                (moves[p - 1]["our_mcts_eval"] + 1.0) * 50.0
                for p in range(cap_ply, N + 1)
                if moves[p - 1]["our_mcts_eval"] is not None
            ]
            opp_mcts_before_vals = [
                (moves[p - 1]["opp_mcts_our_eval"] + 1.0) * 50.0
                for p in range(max(1, start_ply - 1), cap_ply + 1)
                if moves[p - 1]["opp_mcts_our_eval"] is not None
            ]

            our_mcts_before = min(our_mcts_before_vals) if our_mcts_before_vals else wp_min_before
            our_mcts_after = max(our_mcts_after_vals) if our_mcts_after_vals else 100.0
            opp_blind_min = min(opp_mcts_before_vals) if opp_mcts_before_vals else None

            # Joint win-prob spike metrics:
            # 1) Actual pre-sac/pre-transfer Value-Head -> post-transfer / checkmate (99.9%/100%)
            actual_vh_to_mate_swing = max(0.0, 100.0 - wp_min_before)
            actual_vh_instant_jump = max(0.0, wp_post_transfer - wp_min_before)
            # 2) Causal transfer jump: exact ONNX value head right after sacrifice WITHOUT transfer vs WITH transfer
            causal_transfer_vh_jump = max(0.0, wp_post_transfer - wp_no_transfer)
            causal_transfer_to_mate = max(0.0, 100.0 - wp_no_transfer)
            # 3) Talisman's own live MCTS search swing
            our_mcts_swing = max(0.0, our_mcts_after - our_mcts_before)

            # Clock-stall / sit metrics
            seq_start_ts = states[start_ply - 1]["ts"]
            seq_end_ts = states[N]["ts"]
            our_stalls = [
                s
                for s in g["stalls"]
                if s["team"] == g["us_team"]
                and s["end_ts"] >= seq_start_ts
                and s["start_ts"] <= seq_end_ts
            ]
            explicit_stall_ms = sum(s["dur_ms"] for s in our_stalls)
            cap_ts = moves[cap_ply - 1]["ts"]
            drop_ts = moves[drop_ply - 1]["ts"]
            drop_turn_start_ts = moves[drop_ply - 1]["turn_started_ts"]
            killer_sat_for_piece_ms = max(0, cap_ts - drop_turn_start_ts) if drop_turn_start_ts < cap_ts else 0
            snap_after_transfer_ms = max(0, drop_ts - cap_ts)

            # --- Composite `insanity_score` ---
            score = 0.0

            # 1) Cross-board causal tightness
            transfer_gap = drop_ply - cap_ply
            score += {1: 12.0, 2: 10.0, 3: 5.0, 4: 3.0}[transfer_gap]
            score += 6.0 if mate_kind == "mate-in-1" else 4.0

            # 2) True Sacrifice Magnitude (Heavy weight for genuine Queen sac / >=8pt sac / King hang)
            capped_sac = min(sac["true_sac_pts"], 18)
            if sac["is_true_active_queen_sac"]:
                score += 46.0 + 1.8 * capped_sac
                if sac["our_queens_eaten"] >= 2 and sac["opp_queens_eaten"] == 0:
                    score += 10.0  # Double Queen sacrifice!
            elif sac["is_true_hung_queen"]:
                score += 40.0 + 1.5 * capped_sac
            elif sac["true_sac_pts"] >= 8:
                score += 34.0 + 1.5 * capped_sac
            else:
                score += 2.6 * capped_sac

            if sac["king_left_in_mate1"]:
                score += 18.0

            # Local Feeder doom bonus (Board 1 looks completely lost locally!)
            feeder_doom = max(0, -sac["projected_local_diff"])
            score += min(18.0, 1.4 * feeder_doom)

            # Dropped piece visual punch
            score += {"Q": 6.0, "R": 5.5, "N": 5.5, "B": 4.5, "P": 3.0}.get(p_drop, 3.0)

            # 3) Hanging-piece chaos across both boards
            score += 2.5 * peak_hanging

            # 4) Joint-eval spike (Talisman value head & live MCTS & counterfactual transfer spike)
            score += (
                0.35 * actual_vh_to_mate_swing
                + 0.35 * causal_transfer_vh_jump
                + 0.30 * our_mcts_swing
                + 0.25 * actual_vh_instant_jump
            )
            # Sweet-spot bonus when Talisman's own pre-sac Win% (or no-transfer Win%) is ~25-65% and snaps to 99%+!
            if 20.0 <= wp_min_before <= 68.0:
                score += 14.0
            elif 20.0 <= wp_no_transfer <= 58.0:
                score += 9.0

            # 5) Clock-stall bonus
            if explicit_stall_ms > 0:
                score += 7.0 + min(7.0, explicit_stall_ms / 700.0)
            if killer_sat_for_piece_ms >= 400:
                score += 5.0 + min(6.0, killer_sat_for_piece_ms / 600.0)

            # 6) Pacing penalty (>10 plies penalized; trim idle lead-in plies before the sac begins)
            if seq_plies > 10:
                score -= 14.0 * (seq_plies - 10)
            elif 5 <= seq_plies <= 9:
                score += 5.0

            first_sac_ply = min(
                [
                    d["ply"]
                    for d in sac["move_sac_details"]
                    if d["net_dest_sac"] >= 2 or d["ignored_elsewhere_gain"] >= 2 or d["allows_mate_in_1"]
                ]
                or [cap_ply]
            )
            lead_in_plies = max(0, first_sac_ply - start_ply)
            if lead_in_plies > 2:
                score -= 4.0 * (lead_in_plies - 2)

            cand = {
                "uid": g["uid"],
                "global_game_num": g["global_game_num"],
                "game_id": g["game_id"],
                "part": g["part"],
                "file": g["file"],
                "opponent": g["opponent"],
                "opening": g["opening"],
                "us_team": g["us_team"],
                "feeder_board": feeder_board,
                "feeder_seat": feeder_seat,
                "killer_board": killer_board,
                "killer_seat": killer_seat,
                "start_ply": start_ply,
                "end_ply": N,
                "seq_plies": seq_plies,
                "first_sac_ply": first_sac_ply,
                "cap_ply": cap_ply,
                "drop_ply": drop_ply,
                "transfer_gap_plies": transfer_gap,
                "mate_kind": mate_kind,
                "sac_summary": sac["sac_label"],
                "sac_details": sac,
                "captured_and_dropped_piece": p_drop,
                "cap_san": m_cap["san"],
                "cap_uci": m_cap["uci"],
                "drop_san": m_drop["san"],
                "drop_uci": m_drop["uci"],
                "mate_san": m_end["san"],
                "mate_uci": m_end["uci"],
                "peak_hanging_pieces": peak_hanging,
                "peak_hanging_ply": peak_hanging_ply,
                "peak_hanging_details": peak_hanging_list,
                "eval_metrics": {
                    "vh_win_pct_seq_start": round(wp_seq_start, 1),
                    "vh_win_pct_min_before": round(wp_min_before, 1),
                    "vh_win_pct_pre_cap": round(wp_pre_cap, 1),
                    "vh_win_pct_no_transfer_cf": round(wp_no_transfer, 1),
                    "vh_win_pct_post_transfer_raw": round(wp_post_transfer, 1),
                    "vh_win_pct_mate": 100.0,
                    "talisman_mcts_win_pct_before": round(our_mcts_before, 1),
                    "talisman_mcts_win_pct_after": round(our_mcts_after, 1),
                    "opponent_eval_our_win_pct_low": round(opp_blind_min, 1) if opp_blind_min is not None else None,
                    "actual_vh_to_mate_swing_pct": round(actual_vh_to_mate_swing, 1),
                    "causal_transfer_vh_jump_pct": round(causal_transfer_vh_jump, 1),
                    "causal_transfer_to_mate_pct": round(causal_transfer_to_mate, 1),
                    "talisman_mcts_swing_pct": round(our_mcts_swing, 1),
                },
                "clock_stall": {
                    "explicit_stall_ms": explicit_stall_ms,
                    "explicit_stalls": our_stalls,
                    "killer_sat_for_piece_ms": killer_sat_for_piece_ms,
                    "snap_after_transfer_ms": snap_after_transfer_ms,
                },
                "insanity_score": round(score, 2),
                "sequence_moves": [
                    {
                        "ply": p,
                        "ts": moves[p - 1]["ts"],
                        "board": moves[p - 1]["board"],
                        "seat": moves[p - 1]["seat"],
                        "is_us": moves[p - 1]["is_us"],
                        "san": moves[p - 1]["san"],
                        "uci": moves[p - 1]["uci"],
                        "is_drop": moves[p - 1]["is_drop"],
                        "board_captured": moves[p - 1]["board_captured_piece"],
                        "passed_piece": moves[p - 1]["passed_piece"],
                        "passed_to": moves[p - 1]["passed_to"],
                        "vh_win_pct": round(win_probs[p], 1),
                        "vh_raw_win_pct": round(raw_vh_probs[p], 1),
                        "vh_raw_value": round(raw_values[p], 4),
                        "talisman_mcts_win_pct": (
                            round((moves[p - 1]["our_mcts_eval"] + 1.0) * 50.0, 1)
                            if moves[p - 1]["our_mcts_eval"] is not None
                            else None
                        ),
                        "opp_view_our_win_pct": (
                            round((moves[p - 1]["opp_mcts_our_eval"] + 1.0) * 50.0, 1)
                            if moves[p - 1]["opp_mcts_our_eval"] is not None
                            else None
                        ),
                        "fens_after": states[p]["fens"],
                        "clocks_after": states[p]["clocks"],
                    }
                    for p in range(start_ply, N + 1)
                ],
                "initial_state": {
                    "ply": start_ply - 1,
                    "ts": states[start_ply - 1]["ts"],
                    "fens": states[start_ply - 1]["fens"],
                    "clocks": states[start_ply - 1]["clocks"],
                    "vh_win_pct": round(win_probs[start_ply - 1], 1),
                    "vh_raw_value": round(raw_values[start_ply - 1], 4),
                },
            }

            if best_for_game is None or cand["insanity_score"] > best_for_game["insanity_score"]:
                best_for_game = cand

    return [best_for_game] if best_for_game is not None else []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--bench-dir",
        default=str(REPO_ROOT / "runs/bench_v9/after_p1/stock_equal_120s"),
        help="Path to the 392-4-4 benchmark directory",
    )
    ap.add_argument(
        "--model",
        default=str(REPO_ROOT / "runs/release_v9/talisman-v9-phase1.onnx"),
        help="Path to Talisman v9 ONNX model for value-head scoring",
    )
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "runs/insane_sac_candidates.json"),
        help="Output JSON path with full ply-by-ply sequence states for rendering",
    )
    args = ap.parse_args()

    model = OnnxTheoryModel("talisman_v9_p1", args.model, threads=8)

    results_files = sorted(glob.glob(os.path.join(args.bench_dir, "part*", "results.jsonl")))
    if not results_files:
        single = os.path.join(args.bench_dir, "results.jsonl")
        if os.path.isfile(single):
            results_files = [single]
    if not results_files:
        raise SystemExit(f"No results.jsonl found under {args.bench_dir}")

    total_games = 0
    total_wins = 0
    checkmate_wins = 0
    candidates: list[dict] = []

    for rf in results_files:
        part_dir = Path(rf).parent
        part_name = part_dir.name
        for line in open(rf):
            if not line.strip():
                continue
            row = json.loads(line)
            total_games += 1
            if row["result"] != row["contender_team"]:
                continue
            total_wins += 1
            if row.get("reason") != "checkmate":
                continue
            checkmate_wins += 1
            gpath = part_dir / row["file"]
            g = parse_and_replay_game(gpath, row, part_name, total_games)
            if g is not None:
                candidates.extend(detect_candidates_in_game(g, model))

    candidates.sort(key=lambda c: c["insanity_score"], reverse=True)

    out_payload = {
        "benchmark_dir": args.bench_dir,
        "model": args.model,
        "total_games_scanned": total_games,
        "total_wins_scanned": total_wins,
        "checkmate_wins_scanned": checkmate_wins,
        "qualifying_cross_board_sac_wins": len(candidates),
        "top_candidates": candidates[: max(args.top, 20)],
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out_payload, f, indent=2)

    print(
        f"Scanned {total_games} benchmark games -> {total_wins} wins "
        f"({checkmate_wins} checkmates) -> {len(candidates)} true cross-board sac->mate sequences."
    )
    print(f"Saved detailed JSON to: {args.out_json}\n")

    for rank, c in enumerate(candidates[: args.top], 1):
        em = c["eval_metrics"]
        cs = c["clock_stall"]
        sd = c["sac_details"]
        print(
            f"=== #{rank} | Game {c['uid']} [Match #{c['global_game_num']}] ({c['file']}) | Score: {c['insanity_score']:.1f} ==="
        )
        print(
            f"  Opponent: {c['opponent']} | Opening: {c['opening']} | Plies: {c['start_ply']}..{c['end_ply']} ({c['seq_plies']} plies)"
        )
        print(
            f"  Boards: Feeder={c['feeder_board']} ({c['feeder_seat']}) -> Killer={c['killer_board']} ({c['killer_seat']}) | Finish: {c['mate_kind']}"
        )
        print(
            f"  Sac -> Drop: {c['sac_summary']} on Board {c['feeder_board']} -> passes {c['captured_and_dropped_piece']} ({c['cap_san']}) -> dropped {c['drop_san']} ({c['transfer_gap_plies']} ply later) -> {c['mate_san']}"
        )
        print(
            f"  True Net Sac: -{sd['true_sac_pts']} pts (Feeder projected local diff: {sd['projected_local_diff']:+d}, unplayed threat: {sd['unplayed_opp_san']}) | Peak Hanging: {c['peak_hanging_pieces']} (at ply {c['peak_hanging_ply']})"
        )
        print(
            f"  Value-Head Win%: start={em['vh_win_pct_seq_start']}% | min_before={em['vh_win_pct_min_before']}% | no_transfer_cf={em['vh_win_pct_no_transfer_cf']}% -> post_transfer={em['vh_win_pct_post_transfer_raw']}% -> mate=100.0%"
        )
        print(
            f"  Talisman MCTS:   before={em['talisman_mcts_win_pct_before']}% -> after={em['talisman_mcts_win_pct_after']}% (Opp thought our win% was {em['opponent_eval_our_win_pct_low']}%) | Sit: stall={cs['explicit_stall_ms']}ms, waited={cs['killer_sat_for_piece_ms']}ms, snap={cs['snap_after_transfer_ms']}ms"
        )
        for mv in c["sequence_moves"]:
            tag = "US  " if mv["is_us"] else "THEM"
            p_note = f" [PASS {mv['passed_piece']}->{mv['passed_to']}]" if mv["passed_piece"] else ""
            m_note = (
                f", TalMCTS={mv['talisman_mcts_win_pct']}%"
                if mv["talisman_mcts_win_pct"] is not None
                else (f", OppView={mv['opp_view_our_win_pct']}%" if mv["opp_view_our_win_pct"] is not None else "")
            )
            print(
                f"    ply {mv['ply']:>3} (t={mv['ts']/1000:5.2f}s) | {tag} | {mv['seat']:<7} | {mv['san']:<9} | VH={mv['vh_win_pct']:5.1f}%{m_note}{p_note}"
            )
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
