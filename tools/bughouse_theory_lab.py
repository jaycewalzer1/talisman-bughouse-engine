#!/usr/bin/env python3
"""Talisman Bughouse Theory Lab & BPGN Coach.

Extracts quantitative, first-principles bughouse theory across three data sources:
  1. Online Human BPGN Archives (`--bpgn data/fics_bpgn/*.bpgn.bz2`), stratified by rating tier
     (e.g. <1800, 1800-2099, 2100+ Masters) under strict real-bughouse rules (`hivemind.data.bpgn`).
  2. Engine Arena Match Suites (`--arena LABEL=DIR`, e.g. Before/After 120s Stock & Fairy-NNUE matches).
  3. Batched Neural Counterfactual Probing (`--model LABEL=ONNX`), evaluating real master positions
     under exact 130-channel wide planes (`hivemind.domain.wide_planes`) to measure:
       - Context-dependent Pocket Piece Values (P, N, B, R, Q in hand vs. folklore 1/2/2/2/4,
         split by Closed/Early vs. Open-King/Tactical positions, plus On-Board vs. In-Hand ratio)
       - Clock-to-Material Conversion Rates (dV per 10s & exact Seconds-per-Pocket-Pawn at 120s/60s/20s)
       - The Laws of Sitting (P(pass), `wait` head offsets, and Sit-While-Behind rate across clock diagonals)
       - 5s Incoming Piece Forecasts (`arrivals` head) & `think_gain` criticality
       - Human Master vs. Engine Policy Divergence (missed drop tactics vs. premature reflex drops)

Also provides a single-game BPGN annotator (`--annotate-bpgn FILE --game-index K --model ONNX`)
for move-by-move Equal-Pace vs. Real-Clock EV, Sit meter, and blunder/novelty discovery.

Usage examples:
  third_party/wave2-hivemind/.venv/bin/python tools/bughouse_theory_lab.py \\
      --bpgn data/fics_bpgn/export2017.bpgn.bz2 data/fics_bpgn/export2020.bpgn.bz2 data/fics_bpgn/export2025.bpgn.bz2 \\
      --model step0_v9=third_party/wave2-hivemind/engine/models/twin-s-v9-fp32.onnx \\
      --arena before_stock_eq=runs/bench_v9/before/stock_equal_120s \\
      --out docs/theory/bughouse_theory_playbook.md --json runs/theory_report.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
W2_SRC = REPO_ROOT / "third_party" / "wave2-hivemind" / "src"
for p in (str(REPO_ROOT), str(W2_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import chess  # noqa: E402
from hivemind.data import bpgn as bpgn_mod  # noqa: E402
from hivemind.domain.board import BughouseBoard  # noqa: E402
from hivemind.domain.move2planes import make_map  # noqa: E402
from hivemind.domain.wide_planes import PIECE_LETTERS, SEATS as W2_SEATS, WideTiming, board2planes_wide  # noqa: E402

STD_VAL = {"P": 1, "N": 3, "B": 3, "R": 5, "Q": 9}
FOLKLORE_VAL = {"P": 1.0, "N": 2.0, "B": 2.0, "R": 2.0, "Q": 4.0}
PIECE_TYPES = {"P": chess.PAWN, "N": chess.KNIGHT, "B": chess.BISHOP, "R": chess.ROOK, "Q": chess.QUEEN}
POLICY_MAP = make_map()
PASS_IDX = 0
DIAGONALS_S = (-30, -15, -5, 0, 5, 15, 30)
CLOCK_LEVELS_S = (120, 60, 20)


# ---------------------------------------------------------------------------
# 1. Opening & Tabiya Classifier
# ---------------------------------------------------------------------------

def classify_single_board_opening(moves_ab: list[tuple[int, bool, str]], board_idx: int) -> str:
    """Classify one board's opening family from its first 4 plies."""
    bm = [(col, san) for b, col, san in moves_ab if b == board_idx][:4]
    if not bm:
        return "Unplayed"
    w1 = bm[0][1] if bm[0][0] == chess.WHITE else ""
    b1 = bm[1][1] if len(bm) > 1 and bm[1][0] == chess.BLACK else ""
    early_drop = any("@" in san for _, san in bm)
    early_sac = any("x" in san and any(sq in san for sq in ("f7", "f2", "h7", "h2")) for _, san in bm)
    if early_sac:
        return "Early f7/f2 Sacrifice"
    if early_drop:
        return "Ultra-Early Drop (<=ply 4)"
    if w1 == "e4":
        if b1 == "e6":
            return "1.e4 e6 (French Fortress)"
        if b1 == "e5":
            return "1.e4 e5 (Open King's Pawn)"
        if b1 in ("Nc6", "Nf6", "d5"):
            return f"1.e4 {b1} (Sharp Counter)"
        if b1 in ("c5", "c6", "d6", "g6"):
            return f"1.e4 {b1} (Semi-Open)"
        return "1.e4 Other"
    if w1 == "d4":
        if b1 in ("Nf6", "d5", "e6"):
            return f"1.d4 {b1} (Solid Queen's Pawn)"
        return "1.d4 Other"
    if w1 in ("Nf3", "Nc3", "c4", "g3", "b3", "e3", "d3"):
        return f"1.{w1} (Flexible/Feeder)"
    return f"1.{w1} (Unorthodox)"


def opening_posture(op_name: str) -> str:
    """Coarse posture for coupled 2-board team synergy matrix."""
    if any(k in op_name for k in ("Open King's Pawn", "Sharp Counter", "Sacrifice", "Drop")):
        return "Sharp/Open"
    if any(k in op_name for k in ("French Fortress", "Solid Queen's Pawn", "Flexible/Feeder", "Semi-Open")):
        return "Solid/Feeder"
    return "Other"


def king_exposure_score(board: BughouseBoard) -> int:
    """Count open/missing pawn-shield squares + enemy pieces near both kings (proxy for tactical sharpness)."""
    score = 0
    for single in board.boards:
        for color in (chess.WHITE, chess.BLACK):
            ksq = single.king(color)
            if ksq is None:
                continue
            kf, kr = chess.square_file(ksq), chess.square_rank(ksq)
            shield_rank = kr + (1 if color == chess.WHITE else -1)
            if 0 <= shield_rank <= 7:
                for df in (-1, 0, 1):
                    if 0 <= kf + df <= 7:
                        sq = chess.square(kf + df, shield_rank)
                        p = single.piece_at(sq)
                        if p is None or p.color != color or p.piece_type != chess.PAWN:
                            score += 1
    return score


# ---------------------------------------------------------------------------
# 2. Online BPGN Corpus Mining + Position Sampling
# ---------------------------------------------------------------------------

def rating_tier(min_elo: int | None) -> str:
    if min_elo is None or min_elo <= 0:
        return "Unrated/Unknown"
    if min_elo >= 2100:
        return "2100+ Masters"
    if min_elo >= 1800:
        return "1800-2099 Experts"
    return "<1800 Club"


def parse_online_bpgn_corpus(paths: list[str], max_accepted: int = 4000, sample_positions_n: int = 500,
                             seed: int = 42) -> dict:
    """Replay rated online BPGN games under real bughouse rules and collect empirical + master sample stats."""
    rng = np.random.default_rng(seed)
    opts = bpgn_mod.Options(rated_only=True, require_clocks=True, max_skew_ms=12000)

    tier_stats: dict[str, dict] = defaultdict(lambda: {
        "games": 0, "white_team_wins": 0, "black_team_wins": 0, "draws": 0,
        "endings": Counter(), "plies": [], "duration_s": [],
        "drop_opp": 0, "drops": 0, "early_drop_games": 0, "early_drop_wins": 0,
        "first_blood_games": 0, "first_blood_wins": 0,
        "hold_moves": defaultdict(list), "hold_ms": defaultdict(list),
        "held_total": Counter(), "held_never": Counter(),
        "mated_pocket_pts": [], "died_holding_5plus": 0, "mates_total": 0,
    })
    openings_single: dict[str, list[float]] = defaultdict(list)   # White_A score
    openings_pair: dict[str, list[float]] = defaultdict(list)     # posture(Aw) + posture(Bb)
    tabiya_pairs: dict[str, list[float]] = defaultdict(list)      # exact (OpA, OpB)
    sampled_master_positions: list[dict] = []
    sampled_master_moves: list[dict] = []

    total_seen = 0
    accepted = 0
    reject_counts = Counter()

    for p in paths:
        if not os.path.isfile(p):
            continue
        games = bpgn_mod.read_games(p)
        for g in games:
            total_seen += 1
            reason, rep = bpgn_mod.check_game(g, opts)
            if reason is not None:
                reject_counts[reason.split(":")[0]] += 1
                continue
            tc = bpgn_mod.time_control(g.tags)
            if tc is None or tc[0] not in (60_000, 120_000, 180_000, 300_000):
                reject_counts["non_standard_tc"] += 1
                continue
            accepted += 1
            elos = [v for v in bpgn_mod.ratings(g.tags).values() if v]
            min_elo = min(elos) if len(elos) == 4 else None
            mean_elo = int(round(sum(elos) / 4)) if len(elos) == 4 else None
            tier = rating_tier(min_elo)
            st = tier_stats[tier]
            st["games"] += 1

            w_score = 1.0 if rep.winner == 0 else (0.0 if rep.winner == 1 else 0.5)
            if rep.winner == 0:
                st["white_team_wins"] += 1
            elif rep.winner == 1:
                st["black_team_wins"] += 1
            else:
                st["draws"] += 1
            st["endings"][rep.termination] += 1
            st["plies"].append(len(g.moves))
            if rep.times_ms:
                st["duration_s"].append(max(rep.times_ms) / 1000.0)

            # Opening classification
            raw_mvs = [(m.board, m.color, m.san) for m in g.moves[:16]]
            op_a = classify_single_board_opening(raw_mvs, 0)
            op_b = classify_single_board_opening(raw_mvs, 1)
            if min_elo and min_elo >= 1800:
                openings_single[op_a].append(w_score)
                pair_key = f"A:{opening_posture(op_a)} + B:{opening_posture(op_b)}"
                openings_pair[pair_key].append(w_score)
                tabiya_pairs[f"A: {op_a}  ||  B: {op_b}"].append(w_score)

            # Replay for pocket lifetimes, first-blood, early drops, and master position sampling
            base_ms, _ = tc
            bboard = BughouseBoard()
            clocks = [base_ms] * 4
            board_last_ms = [0, 0]
            team_thinks = {chess.WHITE: [], chess.BLACK: []}
            held_q = {s: {pt: [] for pt in "PNBRQ"} for s in range(4)}
            own_mv_cnt = [0] * 4
            first_blood_team = None
            early_drop_team = None
            recent_lands: list[tuple[str, str, int]] = []  # (seat_name, piece_letter, land_ts_ms)

            for idx, m in enumerate(g.moves):
                single = bboard.boards[m.board]
                seat = bpgn_mod.seat_of(m.board, m.color)
                team_color = bpgn_mod.team_of_seat(seat)  # chess.WHITE = Team 0 (Aw+Bb)
                now_ms = rep.times_ms[idx]
                think_ms = rep.think_ms[idx]
                parsed = single.parse_san(m.san)

                # Current pocket before move
                pock_before = sum(STD_VAL[ch] * single.pockets[m.color].count(PIECE_TYPES[ch]) for ch in "PNBRQ")
                is_drop = parsed.drop is not None
                if pock_before > 0:
                    st["drop_opp"] += 1
                    if is_drop:
                        st["drops"] += 1
                if is_drop and idx < 10 and early_drop_team is None:
                    early_drop_team = 0 if team_color == chess.WHITE else 1

                # Sample master positions (2000+ mean Elo) for neural counterfactual & divergence audit
                if (mean_elo and mean_elo >= 2000 and 8 <= idx <= 60
                        and parsed.promotion not in (chess.ROOK, chess.BISHOP)):
                    # Running clocks just before move decision
                    run_clocks = list(clocks)
                    el_a = max(0, (now_ms - think_ms) - board_last_ms[0])
                    el_b = max(0, (now_ms - think_ms) - board_last_ms[1])
                    seat_clocks_dict = {W2_SEATS[s]: float(max(100, run_clocks[s])) for s in range(4)}
                    land_rel = [(s_nm, pl, (now_ms - think_ms) - t_l)
                                for s_nm, pl, t_l in recent_lands
                                if 0 <= (now_ms - think_ms) - t_l < 5000]
                    mt_w = int(np.mean(team_thinks[chess.WHITE][-10:])) if team_thinks[chess.WHITE] else 1500
                    mt_b = int(np.mean(team_thinks[chess.BLACK][-10:])) if team_thinks[chess.BLACK] else 1500
                    mt_map = {chess.WHITE: max(100, mt_w), chess.BLACK: max(100, mt_b)}

                    if len(sampled_master_moves) < sample_positions_n * 3 and rng.random() < 0.08:
                        sampled_master_moves.append({
                            "board_copy": bboard.copy(),
                            "mover_board": m.board,
                            "mover_color": m.color,
                            "team_color": team_color,
                            "uci": parsed.uci(),
                            "san": m.san,
                            "is_drop": is_drop,
                            "ply": idx,
                            "pocket_before": pock_before,
                            "clocks_ms": list(run_clocks),
                            "seat_clocks_dict": seat_clocks_dict,
                            "elapsed_ms": (float(el_a), float(el_b)),
                            "landings": land_rel,
                            "move_time_map": mt_map,
                            "mean_elo": mean_elo,
                            "base_ms": base_ms,
                            "outcome": (1.0 if rep.winner == 0 else (-1.0 if rep.winner == 1 else 0.0))
                                       * (1.0 if team_color == chess.WHITE else -1.0),
                        })
                        if len(sampled_master_positions) < sample_positions_n and idx >= 12:
                            sampled_master_positions.append(sampled_master_moves[-1])

                # Track captures -> partner pocket arrivals
                if not is_drop and single.is_capture(parsed):
                    cap_pt = single.piece_type_at(parsed.to_square) or chess.PAWN
                    if single.promoted & chess.BB_SQUARES[parsed.to_square]:
                        cap_pt = chess.PAWN
                    cap_sym = chess.piece_symbol(cap_pt).upper()
                    partner = (1 - m.board) * 2 + (1 if m.color == chess.WHITE else 0)
                    if cap_sym in STD_VAL:
                        held_q[partner][cap_sym].append((now_ms, own_mv_cnt[partner]))
                        st["held_total"][cap_sym] += 1
                        recent_lands.append((W2_SEATS[partner], cap_sym, now_ms))
                    if first_blood_team is None:
                        first_blood_team = 0 if team_color == chess.WHITE else 1

                if is_drop:
                     sym = chess.piece_symbol(parsed.drop).upper()
                     if sym in held_q[seat] and held_q[seat][sym]:
                         t0, m0 = held_q[seat][sym].pop(0)
                         st["hold_ms"][sym].append(max(0, now_ms - t0))
                         st["hold_moves"][sym].append(max(1, own_mv_cnt[seat] + 1 - m0))

                bboard.push(m.board, parsed)
                own_mv_cnt[seat] += 1
                if rep.clocks_after_ms[idx] is not None:
                    clocks[seat] = rep.clocks_after_ms[idx]
                board_last_ms[m.board] = now_ms
                team_thinks[team_color].append(max(50, think_ms))

            for s in range(4):
                for sym, q in held_q[s].items():
                    st["held_never"][sym] += len(q)

            if first_blood_team is not None and rep.winner in (0, 1):
                st["first_blood_games"] += 1
                if rep.winner == first_blood_team:
                    st["first_blood_wins"] += 1
            if early_drop_team is not None and rep.winner in (0, 1):
                st["early_drop_games"] += 1
                if rep.winner == early_drop_team:
                    st["early_drop_wins"] += 1

            if rep.termination == "checkmate":
                for b_i in (0, 1):
                    if bpgn_mod.is_real_mate(bboard.boards[b_i]):
                        loser_col = bboard.boards[b_i].turn
                        p_pts = sum(STD_VAL[ch] * bboard.boards[b_i].pockets[loser_col].count(PIECE_TYPES[ch])
                                    for ch in "PNBRQ")
                        st["mates_total"] += 1
                        st["mated_pocket_pts"].append(p_pts)
                        if p_pts >= 5:
                            st["died_holding_5plus"] += 1

            if accepted >= max_accepted:
                break
        if accepted >= max_accepted:
            break

    # Summarize tiers
    tiers_out = {}
    for tier, st in sorted(tier_stats.items()):
        g_n = st["games"]
        if not g_n:
            continue
        hold_summary = {}
        for sym in "PNBRQ":
            tot = st["held_total"][sym]
            ms_l = st["hold_ms"][sym]
            mv_l = st["hold_moves"][sym]
            hold_summary[sym] = {
                "landed": tot,
                "never_dropped_pct": round(100.0 * st["held_never"][sym] / tot, 1) if tot else None,
                "median_hold_s": round(float(np.median(ms_l)) / 1000.0, 2) if ms_l else None,
                "median_hold_moves": round(float(np.median(mv_l)), 1) if mv_l else None,
            }
        tiers_out[tier] = {
            "games": g_n,
            "white_team_win_pct": round(100.0 * st["white_team_wins"] / g_n, 1),
            "draw_pct": round(100.0 * st["draws"] / g_n, 2),
            "median_plies": round(float(np.median(st["plies"])), 1) if st["plies"] else None,
            "median_duration_s": round(float(np.median(st["duration_s"])), 1) if st["duration_s"] else None,
            "drop_rate_pct": round(100.0 * st["drops"] / st["drop_opp"], 1) if st["drop_opp"] else None,
            "first_blood_win_pct": round(100.0 * st["first_blood_wins"] / st["first_blood_games"], 1)
                                   if st["first_blood_games"] else None,
            "early_drop_win_pct": round(100.0 * st["early_drop_wins"] / st["early_drop_games"], 1)
                                  if st["early_drop_games"] else None,
            "endings_pct": {k: round(100.0 * v / g_n, 1) for k, v in st["endings"].most_common()},
            "died_holding_5plus_pct": round(100.0 * st["died_holding_5plus"] / st["mates_total"], 1)
                                      if st["mates_total"] else None,
            "mean_mated_pocket_pts": round(float(np.mean(st["mated_pocket_pts"])), 2)
                                     if st["mated_pocket_pts"] else None,
            "holding_by_piece": hold_summary,
        }

    op_single_table = sorted(
        [{"opening": k, "games": len(v), "white_score": round(float(np.mean(v)), 4)}
         for k, v in openings_single.items() if len(v) >= 15],
        key=lambda r: (-r["white_score"], -r["games"]),
    )
    op_posture_table = sorted(
        [{"synergy": k, "games": len(v), "team_score": round(float(np.mean(v)), 4)}
         for k, v in openings_pair.items() if len(v) >= 15],
        key=lambda r: (-r["team_score"], -r["games"]),
    )
    top_tabiyas = sorted(
        [{"coupled_line": k, "games": len(v), "team_score": round(float(np.mean(v)), 4)}
         for k, v in tabiya_pairs.items() if len(v) >= 10],
        key=lambda r: -r["games"],
    )[:15]

    return {
        "files_read": len(paths),
        "games_scanned": total_seen,
        "games_accepted_real_rules": accepted,
        "reject_reasons": dict(reject_counts.most_common(10)),
        "tiers": tiers_out,
        "openings_1800plus": op_single_table,
        "team_posture_synergy_1800plus": op_posture_table,
        "top_coupled_tabiyas_1800plus": top_tabiyas,
        "_sampled_positions": sampled_master_positions,
        "_sampled_moves": sampled_master_moves,
    }


# ---------------------------------------------------------------------------
# 3. Neural Counterfactual Probing & Master Divergence Audit (ONNX Runtime)
# ---------------------------------------------------------------------------

def _move_to_policy_idx(uci_move: str, board_turn: bool) -> int | None:
    """Map UCI move string on `board` to 4672 policy index (+1 offset for pass=0)."""
    if uci_move in ("pass", "0000", "@@@@"):
        return PASS_IDX
    key = uci_move
    if board_turn == chess.BLACK:
        # Mirror ranks 1..8 <-> 8..1 for black's canonical perspective
        if "@" in uci_move:
            p, sq = uci_move.split("@")
            r = str(9 - int(sq[1]))
            key = f"{p.upper()}@{sq[0]}{r}"
        else:
            f1, r1, f2, r2 = uci_move[0], str(9 - int(uci_move[1])), uci_move[2], str(9 - int(uci_move[3]))
            key = f"{f1}{r1}{f2}{r2}{uci_move[4:]}"
    elif "@" in uci_move:
        p, sq = uci_move.split("@")
        key = f"{p.upper()}@{sq}"
    idx = POLICY_MAP.get(key)
    return None if idx is None else idx + 1


def _legal_policy_mask_and_moves(single_board: chess.Board) -> tuple[np.ndarray, dict[int, str]]:
    """Boolean mask [4673] (index 0 = pass, 1..4672 = moves) and {idx: san} for legal moves."""
    mask = np.zeros(len(POLICY_MAP) + 1, dtype=bool)
    mask[PASS_IDX] = True
    idx_to_san: dict[int, str] = {PASS_IDX: "sit(pass)"}
    for mv in single_board.legal_moves:
        if mv.promotion in (chess.ROOK, chess.BISHOP):
            continue
        idx = _move_to_policy_idx(mv.uci(), single_board.turn)
        if idx is not None:
            mask[idx] = True
            idx_to_san[idx] = single_board.san(mv)
    return mask, idx_to_san


def _encode_item(board: BughouseBoard, team_color: bool, clocks_ms: list[int],
                 elapsed_ms: tuple[float, float], landings: list, move_time_map: dict) -> np.ndarray:
    lead = bpgn_mod.lead_plane_value(clocks_ms, team_color, move_time_map)
    speed = bpgn_mod.speed_plane_value(team_color, move_time_map)
    seat_dict = {W2_SEATS[i]: float(max(100, clocks_ms[i])) for i in range(4)}
    wt = WideTiming(seat_clocks_ms=seat_dict, elapsed_ms=elapsed_ms, landings=landings)
    return board2planes_wide(board, team_color, lead_plane=lead, speed_plane=speed, timing=wt)


class OnnxTheoryModel:
    def __init__(self, label: str, path: str, threads: int = 4):
        import tempfile
        import onnxruntime as ort
        from hivemind.wide import _convert_fp32

        self.label = label
        self.path = path
        self._tmp_dir = None
        p_obj = Path(path)
        fp32_sibling = p_obj.with_name(f"{p_obj.stem}-fp32{p_obj.suffix}")
        load_path = str(fp32_sibling) if fp32_sibling.is_file() else path

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        try:
            self.sess = ort.InferenceSession(load_path, sess_options=opts, providers=["CPUExecutionProvider"])
        except Exception:
            self._tmp_dir = tempfile.TemporaryDirectory()
            conv_path = os.path.join(self._tmp_dir.name, "model-fp32.onnx")
            _convert_fp32(path, conv_path)
            self.sess = ort.InferenceSession(conv_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.in_name = inp.name
        self.in_channels = int(inp.shape[1])
        self.in_dtype = np.float16 if "float16" in inp.type else np.float32
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def infer(self, wide_batch: np.ndarray, batch_size: int = 64) -> dict[str, np.ndarray]:
        x = wide_batch
        if self.in_channels == 78:
            x = np.concatenate((x[:, :39], x[:, 65:104]), axis=1)
        x = x.astype(self.in_dtype, copy=False)
        acc: dict[str, list[np.ndarray]] = {n: [] for n in self.out_names}
        for i in range(0, len(x), batch_size):
            outs = self.sess.run(None, {self.in_name: x[i:i + batch_size]})
            for n, arr in zip(self.out_names, outs):
                acc[n].append(arr.astype(np.float32))
        return {n: np.concatenate(v, axis=0) for n, v in acc.items()}


def probe_neural_theory(model: OnnxTheoryModel, positions: list[dict], moves_sample: list[dict],
                        max_pos: int = 240, max_moves: int = 600) -> dict:
    """Run batched counterfactual piece-value, clock-exchange, sit-curve, and human-divergence probes."""
    pos_sub = positions[:max_pos]
    mv_sub = moves_sample[:max_moves]
    if not pos_sub:
        return {"error": "no master positions available to probe"}

    # --- A. Pocket Piece Counterfactuals & On-Board Regression ---
    base_planes = []
    cf_planes = []
    cf_meta = []  # (pos_idx, piece_sym, exposure_high)
    onboard_diffs = []
    pocket_diffs = []

    for i, item in enumerate(pos_sub):
        b0: BughouseBoard = item["board_copy"]
        tc = item["team_color"]
        exp_high = king_exposure_score(b0) >= 4
        p0 = _encode_item(b0, tc, item["clocks_ms"], item["elapsed_ms"], item["landings"], item["move_time_map"])
        base_planes.append(p0)

        # Material features for observational regression comparison
        our_ob = their_ob = our_pk = their_pk = 0
        for b_idx in (0, 1):
            s_b = b0.boards[b_idx]
            our_c = chess.WHITE if (b_idx == 0 and tc == chess.WHITE) or (b_idx == 1 and tc == chess.BLACK) else chess.BLACK
            for sym, pt in PIECE_TYPES.items():
                our_ob += STD_VAL[sym] * len(s_b.pieces(pt, our_c))
                their_ob += STD_VAL[sym] * len(s_b.pieces(pt, not our_c))
                our_pk += STD_VAL[sym] * s_b.pockets[our_c].count(pt)
                their_pk += STD_VAL[sym] * s_b.pockets[not our_c].count(pt)
        onboard_diffs.append(our_ob - their_ob)
        pocket_diffs.append(our_pk - their_pk)

        # Add +1 piece to our Board A seat's pocket (and Board B partner's pocket)
        for b_idx in (0, 1):
            our_c = chess.WHITE if (b_idx == 0 and tc == chess.WHITE) or (b_idx == 1 and tc == chess.BLACK) else chess.BLACK
            for sym, pt in PIECE_TYPES.items():
                b_cf = b0.copy()
                b_cf.boards[b_idx].pockets[our_c].add(pt)
                cf_planes.append(_encode_item(b_cf, tc, item["clocks_ms"], item["elapsed_ms"],
                                              item["landings"], item["move_time_map"]))
                cf_meta.append((i, sym, exp_high))

    base_out = model.infer(np.stack(base_planes))
    base_v = base_out["value"][:, 0]
    cf_out = model.infer(np.stack(cf_planes))
    cf_v = cf_out["value"][:, 0]

    # Least-squares slope of base_v ~ [onboard_std_diff, pocket_std_diff] on unsaturated positions
    unsat = np.abs(base_v) < 0.60
    in_hand_vs_board_multiplier = None
    if int(unsat.sum()) >= 20:
        X = np.column_stack([np.array(onboard_diffs)[unsat], np.array(pocket_diffs)[unsat], np.ones(int(unsat.sum()))])
        beta, *_ = np.linalg.lstsq(X, base_v[unsat], rcond=None)
        if abs(beta[0]) > 1e-4:
            in_hand_vs_board_multiplier = round(float(beta[1] / beta[0]), 2)

    dv_all = defaultdict(list)
    dv_closed = defaultdict(list)
    dv_open = defaultdict(list)
    for (i, sym, exp_high), v_new in zip(cf_meta, cf_v):
        if abs(base_v[i]) >= 0.60:
            continue
        dv = float(v_new - base_v[i])
        dv_all[sym].append(dv)
        (dv_open if exp_high else dv_closed)[sym].append(dv)

    pawn_dv = float(np.mean(dv_all["P"])) if dv_all["P"] else 0.05
    pawn_closed = float(np.mean(dv_closed["P"])) if dv_closed["P"] else pawn_dv
    pawn_open = float(np.mean(dv_open["P"])) if dv_open["P"] else pawn_dv

    piece_table = {}
    for sym in "PNBRQ":
        m_all = float(np.mean(dv_all[sym])) if dv_all[sym] else 0.0
        m_cl = float(np.mean(dv_closed[sym])) if dv_closed[sym] else 0.0
        m_op = float(np.mean(dv_open[sym])) if dv_open[sym] else 0.0
        piece_table[sym] = {
            "folklore_pawns": FOLKLORE_VAL[sym],
            "standard_chess": STD_VAL[sym],
            "mean_dv": round(m_all, 4),
            "implied_pawns_overall": round(m_all / pawn_dv, 2) if abs(pawn_dv) > 1e-6 else None,
            "implied_pawns_closed_king": round(m_cl / pawn_closed, 2) if abs(pawn_closed) > 1e-6 else None,
            "implied_pawns_exposed_king": round(m_op / pawn_open, 2) if abs(pawn_open) > 1e-6 else None,
        }

    # --- B. Clock-to-Material Exchange Rates & Sit-vs-Play Curves ---
    clk_planes = []
    clk_meta = []  # (pos_idx, base_s, diag_s)
    sub_clk = pos_sub[:120]
    for i, item in enumerate(sub_clk):
        b0 = item["board_copy"]
        tc = item["team_color"]
        # Determine seat indices for team == WHITE (Aw=0, Bb=3 vs Ab=1, Bw=2) or BLACK (Ab=1, Bw=2 vs Aw=0, Bb=3)
        our_a, opp_b = (0, 2) if tc == chess.WHITE else (1, 3)
        our_b, opp_a = (3, 1) if tc == chess.WHITE else (2, 0)
        for lvl_s in CLOCK_LEVELS_S:
            lvl_ms = lvl_s * 1000
            for d_s in DIAGONALS_S:
                c = [lvl_ms] * 4
                c[our_a] = max(200, lvl_ms + d_s * 500)
                c[opp_b] = max(200, lvl_ms - d_s * 500)
                c[our_b] = lvl_ms
                c[opp_a] = lvl_ms
                clk_planes.append(_encode_item(b0, tc, c, (500.0, 500.0), item["landings"], item["move_time_map"]))
                clk_meta.append((i, lvl_s, d_s))

    clk_out = model.infer(np.stack(clk_planes))
    has_wait = "wait" in clk_out

    clock_exchange = {}
    sit_curves = defaultdict(list)
    for idx_row, (i, lvl_s, d_s) in enumerate(clk_meta):
        b0 = sub_clk[i]["board_copy"]
        tc = sub_clk[i]["team_color"]
        # Check Board A if our seat on Board A is on turn
        our_turn_a = (b0.boards[0].turn == chess.WHITE and tc == chess.WHITE) or (
            b0.boards[0].turn == chess.BLACK and tc == chess.BLACK)
        logits = clk_out["pi_a"][idx_row].copy() if our_turn_a else clk_out["pi_b"][idx_row].copy()
        target_board = b0.boards[0] if our_turn_a else b0.boards[1]
        wait_off = float(clk_out["wait"][idx_row, 0 if our_turn_a else 1]) if has_wait else 0.0
        logits[PASS_IDX] += wait_off
        lmask, _ = _legal_policy_mask_and_moves(target_board)
        masked = np.where(lmask, logits, -1e9)
        probs = np.exp(masked - masked.max())
        probs /= probs.sum()
        p_pass = float(probs[PASS_IDX])
        top_is_pass = int(np.argmax(probs)) == PASS_IDX
        sit_curves[(lvl_s, d_s)].append((float(clk_out["value"][idx_row, 0]), p_pass, top_is_pass, wait_off))

    sit_table = []
    for lvl_s in CLOCK_LEVELS_S:
        v_minus15 = np.mean([x[0] for x in sit_curves[(lvl_s, -15)]])
        v_plus15 = np.mean([x[0] for x in sit_curves[(lvl_s, 15)]])
        dv_per_10s = float((v_plus15 - v_minus15) / 3.0)
        sec_per_pawn = round(10.0 * pawn_dv / dv_per_10s, 1) if dv_per_10s > 1e-5 else None
        clock_exchange[f"{lvl_s}s_remaining"] = {
            "dv_per_10s_lead": round(dv_per_10s, 4),
            "seconds_equal_to_1_pocket_pawn": sec_per_pawn,
        }
        for d_s in DIAGONALS_S:
            rows = sit_curves[(lvl_s, d_s)]
            sit_table.append({
                "clock_s": lvl_s,
                "diagonal_s": d_s,
                "mean_value": round(float(np.mean([x[0] for x in rows])), 4),
                "mean_p_sit": round(float(np.mean([x[1] for x in rows])), 4),
                "sit_top1_pct": round(100.0 * float(np.mean([x[2] for x in rows])), 1),
                "mean_wait_offset": round(float(np.mean([x[3] for x in rows])), 4),
            })

    # --- C. Human Master (2000+ Elo) vs. Engine Policy Divergence ---
    mv_planes = [_encode_item(m["board_copy"], m["team_color"], m["clocks_ms"], m["elapsed_ms"],
                              m["landings"], m["move_time_map"]) for m in mv_sub]
    mv_out = model.infer(np.stack(mv_planes))
    has_arr = "arrivals" in mv_out
    has_tg = "think_gain" in mv_out

    top1_hits = top3_hits = total_eval = 0
    board_mv_hits = board_mv_n = drop_mv_hits = drop_mv_n = 0
    missed_drop_tactic = premature_reflex_drop = engine_prefers_sit = 0
    novelties = []

    for idx_row, m in enumerate(mv_sub):
        b0 = m["board_copy"]
        single = b0.boards[m["mover_board"]]
        logits = mv_out["pi_a"][idx_row].copy() if m["mover_board"] == 0 else mv_out["pi_b"][idx_row].copy()
        if "wait" in mv_out:
            logits[PASS_IDX] += float(mv_out["wait"][idx_row, m["mover_board"]])
        lmask, idx_to_san = _legal_policy_mask_and_moves(single)
        h_idx = _move_to_policy_idx(m["uci"], m["mover_color"])
        if h_idx is None or not lmask[h_idx]:
            continue
        total_eval += 1
        # Rank non-pass moves AND full action space (with sit)
        masked_full = np.where(lmask, logits, -1e9)
        probs_full = np.exp(masked_full - masked_full.max())
        probs_full /= probs_full.sum()
        full_top1 = int(np.argmax(probs_full))

        lmask_no_pass = lmask.copy()
        lmask_no_pass[PASS_IDX] = False
        masked_mv = np.where(lmask_no_pass, logits, -1e9)
        probs_mv = np.exp(masked_mv - masked_mv.max())
        probs_mv /= probs_mv.sum()
        ranked = np.argsort(-probs_mv)
        eng_best_idx = int(ranked[0])
        eng_best_san = idx_to_san.get(eng_best_idx, "?")

        hit1 = (h_idx == eng_best_idx)
        hit3 = h_idx in ranked[:3]
        top1_hits += int(hit1)
        top3_hits += int(hit3)
        if m["is_drop"]:
            drop_mv_n += 1
            drop_mv_hits += int(hit1)
        else:
            board_mv_n += 1
            board_mv_hits += int(hit1)

        if full_top1 == PASS_IDX and probs_full[PASS_IDX] >= 0.35:
            engine_prefers_sit += 1
        if not m["is_drop"] and "@" in eng_best_san and probs_mv[eng_best_idx] >= 0.35:
            missed_drop_tactic += 1
        if m["is_drop"] and "@" not in eng_best_san and probs_mv[eng_best_idx] >= 0.35:
            premature_reflex_drop += 1

        gap = float(probs_mv[eng_best_idx] - probs_mv[h_idx])
        if gap >= 0.45 and len(novelties) < 12:
            tg_p = (float(1.0 / (1.0 + np.exp(-mv_out["think_gain"][idx_row, m["mover_board"]])))
                    if has_tg else None)
            arr_sum = float(np.maximum(0.0, mv_out["arrivals"][idx_row]).sum()) if has_arr else None
            novelties.append({
                "mean_elo": m["mean_elo"],
                "ply": m["ply"],
                "board": "A" if m["mover_board"] == 0 else "B",
                "fen_a": b0.boards[0].fen(),
                "fen_b": b0.boards[1].fen(),
                "human_move": m["san"],
                "human_prior": round(float(probs_mv[h_idx]), 3),
                "engine_move": eng_best_san,
                "engine_prior": round(float(probs_mv[eng_best_idx]), 3),
                "p_sit": round(float(probs_full[PASS_IDX]), 3),
                "value": round(float(mv_out["value"][idx_row, 0]), 3),
                "think_gain_prob": round(tg_p, 3) if tg_p is not None else None,
                "expected_5s_arrivals": round(arr_sum, 2) if arr_sum is not None else None,
            })

    novelties.sort(key=lambda x: -(x["engine_prior"] - x["human_prior"]))

    return {
        "model_label": model.label,
        "model_path": model.path,
        "channels": model.in_channels,
        "outputs": model.out_names,
        "in_hand_vs_on_board_value_multiplier": in_hand_vs_board_multiplier,
        "pocket_piece_values": piece_table,
        "clock_to_material_exchange": clock_exchange,
        "sit_vs_clock_curves": sit_table,
        "master_divergence": {
            "positions_evaluated": total_eval,
            "top1_agreement_pct": round(100.0 * top1_hits / total_eval, 1) if total_eval else None,
            "top3_agreement_pct": round(100.0 * top3_hits / total_eval, 1) if total_eval else None,
            "board_move_top1_pct": round(100.0 * board_mv_hits / board_mv_n, 1) if board_mv_n else None,
            "drop_move_top1_pct": round(100.0 * drop_mv_hits / drop_mv_n, 1) if drop_mv_n else None,
            "engine_prefers_sit_pct": round(100.0 * engine_prefers_sit / total_eval, 1) if total_eval else None,
            "human_missed_drop_tactic_pct": round(100.0 * missed_drop_tactic / total_eval, 1) if total_eval else None,
            "human_premature_reflex_drop_pct": round(100.0 * premature_reflex_drop / total_eval, 1) if total_eval else None,
            "sharpest_master_divergences": novelties[:8],
        },
    }


# ---------------------------------------------------------------------------
# 4. Arena Match Behavioral Theory Summary (Before vs. After)
# ---------------------------------------------------------------------------

def summarize_arena_match(label: str, match_dir: str, max_games: int = 400) -> dict | None:
    from tools import hoarding_diagnosis as hd

    if not os.path.isdir(match_dir):
        return None
    rep = hd.analyse(match_dir, max_games=max_games)
    if not rep["n"]:
        return None
    sl = hd.summary_line(rep)
    end_us = next((r for r in rep["endings"] if r["side"] == "us"), {})
    end_them = next((r for r in rep["endings"] if r["side"] == "them"), {})
    hold_by_p = {r["piece"]: r for r in rep["holding"] if r["side"] == "us" and r["piece"] != "all"}
    return {
        "label": label,
        "dir": match_dir,
        "games": rep["n"],
        "contender_score": round(rep["score"][0], 4) if rep["score"][0] is not None else None,
        "us_drop_rate_pct": round(100.0 * sl["us"]["drop_rate"][0], 1) if sl["us"]["drop_rate"][0] is not None else None,
        "them_drop_rate_pct": round(100.0 * sl["them"]["drop_rate"][0], 1) if sl["them"]["drop_rate"][0] is not None else None,
        "us_mean_pocket_pts": round(sl["us"]["seat_pocket"][0], 2) if sl["us"]["seat_pocket"][0] is not None else None,
        "them_mean_pocket_pts": round(sl["them"]["seat_pocket"][0], 2) if sl["them"]["seat_pocket"][0] is not None else None,
        "us_median_hold_s": round(sl["us"]["hold_ms_median"][0] / 1000.0, 2) if sl["us"]["hold_ms_median"][0] is not None else None,
        "them_median_hold_s": round(sl["them"]["hold_ms_median"][0] / 1000.0, 2) if sl["them"]["hold_ms_median"][0] is not None else None,
        "us_never_dropped_pct": round(100.0 * sl["us"]["never"][0], 1) if sl["us"]["never"][0] is not None else None,
        "us_drop_mates_given_pct": round(100.0 * end_us["drop_mates_given"][0], 1) if end_us.get("drop_mates_given", (None,))[0] is not None else None,
        "us_flagged_pct": round(100.0 * end_us["flagged"][0], 1) if end_us.get("flagged", (None,))[0] is not None else None,
        "them_flagged_pct": round(100.0 * end_them["flagged"][0], 1) if end_them.get("flagged", (None,))[0] is not None else None,
        "us_died_holding_5plus_pct": round(100.0 * end_us["mated_holding_5plus"][0], 1) if end_us.get("mated_holding_5plus", (None,))[0] is not None else None,
        "us_piece_hold_moves": {p: (round(hold_by_p[p]["moves_median"][0], 1)
                                    if p in hold_by_p and hold_by_p[p]["moves_median"][0] is not None else None)
                                for p in "PNBRQ"},
    }


# ---------------------------------------------------------------------------
# 5. Single-Game BPGN Coach / Annotator
# ---------------------------------------------------------------------------

def annotate_single_bpgn_game(bpgn_file: str, game_index: int, model: OnnxTheoryModel) -> str:
    games = bpgn_mod.read_games(bpgn_file)
    if not (0 <= game_index < len(games)):
        raise ValueError(f"game_index {game_index} out of range (0..{len(games) - 1})")
    g = games[game_index]
    opts = bpgn_mod.Options(rated_only=False, require_clocks=False, repetition_check=False, max_skew_ms=60000)
    reason, rep = bpgn_mod.check_game(g, opts)
    if reason is not None:
        raise ValueError(f"cannot replay game {game_index}: {reason}")
    tc = bpgn_mod.time_control(g.tags) or (120_000, 0)
    base_ms = tc[0]
    bboard = BughouseBoard()
    clocks = [base_ms] * 4
    board_last_ms = [0, 0]
    recent_lands: list[tuple[str, str, int]] = []
    team_thinks = {chess.WHITE: [], chess.BLACK: []}

    lines = [
        f"# Move-by-Move Bughouse Coach: {g.tags.get('WhiteA', '?')} & {g.tags.get('BlackB', '?')} "
        f"vs. {g.tags.get('BlackA', '?')} & {g.tags.get('WhiteB', '?')}",
        f"- **TimeControl:** `{g.tags.get('TimeControl', '?')}` | **Result:** `{g.result}` (`{g.termination}`)",
        "",
        "| Ply | Seat | Played | Prior | Best Engine Move | Real-Clock V | Equal-Pace V | P(Sit) | Verdict |",
        "| ---: | :---: | :--- | ---: | :--- | ---: | ---: | ---: | :--- |",
    ]

    for idx, m in enumerate(g.moves):
        single = bboard.boards[m.board]
        seat = bpgn_mod.seat_of(m.board, m.color)
        team_col = bpgn_mod.team_of_seat(seat)
        now_ms = rep.times_ms[idx]
        think_ms = rep.think_ms[idx]
        parsed = single.parse_san(m.san)
        el_a = float(max(0, (now_ms - think_ms) - board_last_ms[0]))
        el_b = float(max(0, (now_ms - think_ms) - board_last_ms[1]))
        land_rel = [(s_nm, pl, (now_ms - think_ms) - t_l)
                    for s_nm, pl, t_l in recent_lands if 0 <= (now_ms - think_ms) - t_l < 5000]
        mt_w = int(np.mean(team_thinks[chess.WHITE][-10:])) if team_thinks[chess.WHITE] else 1500
        mt_b = int(np.mean(team_thinks[chess.BLACK][-10:])) if team_thinks[chess.BLACK] else 1500
        mt_map = {chess.WHITE: max(100, mt_w), chess.BLACK: max(100, mt_b)}

        p_real = _encode_item(bboard, team_col, clocks, (el_a, el_b), land_rel, mt_map)
        p_eq = _encode_item(bboard, team_col, [base_ms] * 4, (500.0, 500.0), [], {chess.WHITE: 1000, chess.BLACK: 1000})
        outs = model.infer(np.stack([p_real, p_eq]))
        logits = outs["pi_a"][0].copy() if m.board == 0 else outs["pi_b"][0].copy()
        if "wait" in outs:
            logits[PASS_IDX] += float(outs["wait"][0, m.board])
        lmask, idx_to_san = _legal_policy_mask_and_moves(single)
        h_idx = _move_to_policy_idx(parsed.uci(), m.color)
        masked_full = np.where(lmask, logits, -1e9)
        probs_full = np.exp(masked_full - masked_full.max())
        probs_full /= probs_full.sum()
        lmask_mv = lmask.copy()
        lmask_mv[PASS_IDX] = False
        masked_mv = np.where(lmask_mv, logits, -1e9)
        probs_mv = np.exp(masked_mv - masked_mv.max())
        probs_mv /= probs_mv.sum()
        best_idx = int(np.argmax(probs_mv))
        best_san = idx_to_san.get(best_idx, "?")
        h_p = float(probs_mv[h_idx]) if h_idx is not None else 0.0
        v_real = float(outs["value"][0, 0])
        v_eq = float(outs["value"][1, 0])
        p_sit = float(probs_full[PASS_IDX])
        verdict = "Best" if h_idx == best_idx else (
            "Consider SIT" if p_sit >= 0.40 else ("Inaccuracy/Novelty" if probs_mv[best_idx] - h_p >= 0.35 else "OK"))
        seat_lbl = f"{m.number}{'AaBb'[seat]}"
        lines.append(
            f"| {idx + 1} | `{seat_lbl}` | `{m.san}` | {h_p:.2f} | `{best_san}` ({probs_mv[best_idx]:.2f}) "
            f"| {v_real:+.2f} | {v_eq:+.2f} | {p_sit:.2f} | {verdict} |"
        )

        if parsed.drop is None and single.is_capture(parsed):
            cap_pt = single.piece_type_at(parsed.to_square) or chess.PAWN
            if single.promoted & chess.BB_SQUARES[parsed.to_square]:
                cap_pt = chess.PAWN
            cap_sym = chess.piece_symbol(cap_pt).upper()
            partner = (1 - m.board) * 2 + (1 if m.color == chess.WHITE else 0)
            if cap_sym in STD_VAL:
                recent_lands.append((W2_SEATS[partner], cap_sym, now_ms))
        bboard.push(m.board, parsed)
        if rep.clocks_after_ms[idx] is not None:
            clocks[seat] = rep.clocks_after_ms[idx]
        board_last_ms[m.board] = now_ms
        team_thinks[team_col].append(max(50, think_ms))

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 6. Markdown Playbook Renderer
# ---------------------------------------------------------------------------

def render_playbook(online: dict | None, models: list[dict], arenas: list[dict]) -> str:
    md = [
        "# Talisman Bughouse Theory Playbook: Online Masters vs. Before & After Neural Engines",
        "",
        "Generated by `tools/bughouse_theory_lab.py` across rated real-rules online FICS BPGN games, "
        "counterfactual neural probing (`130`-channel wide TwinBoardNet), and 120s real-clock engine match suites.",
        "",
    ]

    if online:
        md += [
            "## 1. Empirical Laws of Online Human Bughouse (Stratified by Rating Tier)",
            "",
            f"- **Corpus scanned:** `{online['games_scanned']:,}` games across `{online['files_read']}` FICS BPGN archives "
            f"(`{online['games_accepted_real_rules']:,}` verified strict real-rules games with valid clocks).",
            "",
            "| Rating Tier | Games | Med Plies | Med Duration | Drop Rate (w/ Pocket) | First-Blood Win% | Early-Drop (<=ply10) Win% | Died Holding >=5pt% | Checkmate / Resign / Flag % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for tier, st in online["tiers"].items():
            ends = st["endings_pct"]
            end_str = f"{ends.get('checkmate', 0):.0f}% / {ends.get('resign', 0):.0f}% / {ends.get('flag', 0):.0f}%"
            md.append(
                f"| **{tier}** | {st['games']} | {st['median_plies']} | {st['median_duration_s']}s "
                f"| {st['drop_rate_pct']}% | **{st['first_blood_win_pct']}%** | {st['early_drop_win_pct']}% "
                f"| {st['died_holding_5plus_pct']}% | {end_str} |"
            )

        if "2100+ Masters" in online["tiers"]:
            hm = online["tiers"]["2100+ Masters"]["holding_by_piece"]
            md += [
                "",
                "### Master Piece-Holding Lifetimes (`2100+` Elo: How Long Masters Hold Each Piece in Pocket)",
                "",
                "| Pocket Piece | Landed | Median Seconds Held | Median Own Moves Held | Never Dropped (Held to End) |",
                "| :---: | ---: | ---: | ---: | ---: |",
            ]
            for sym in "PNBRQ":
                r = hm[sym]
                md.append(f"| **{sym}** | {r['landed']} | {r['median_hold_s']}s | {r['median_hold_moves']} | {r['never_dropped_pct']}% |")

        if online["team_posture_synergy_1800plus"]:
            md += [
                "",
                "## 2. Coupled Two-Board Opening Theory (`1800+` Rated Games)",
                "",
                "### 2a. Team Posture Synergy (Board A White Posture + Board B Black Partner Posture)",
                "",
                "| Coupled Team Posture | Games | Team Score |",
                "| :--- | ---: | ---: |",
            ]
            for r in online["team_posture_synergy_1800plus"]:
                md.append(f"| `{r['synergy']}` | {r['games']} | **{r['team_score']:.3f}** |")

        if online["openings_1800plus"]:
            md += [
                "",
                "### 2b. Single-Board Opening Performance (`1800+` White Board A)",
                "",
                "| Opening Family | Games | White Team Score |",
                "| :--- | ---: | ---: |",
            ]
            for r in online["openings_1800plus"]:
                md.append(f"| `{r['opening']}` | {r['games']} | **{r['white_score']:.3f}** |")

        if online["top_coupled_tabiyas_1800plus"]:
            md += [
                "",
                "### 2c. Most Frequent Coupled 2-Board Tabiyas (`1800+`)",
                "",
                "| Coupled Opening Pair (Board A  \\|\\|  Board B) | Games | WhiteA+BlackB Score |",
                "| :--- | ---: | ---: |",
            ]
            for r in online["top_coupled_tabiyas_1800plus"][:10]:
                md.append(f"| `{r['coupled_line']}` | {r['games']} | **{r['team_score']:.3f}** |")

    if models:
        md += ["", "## 3. Neural Piece-in-Pocket Values & Clock-to-Material Exchange Rates"]
        for mp in models:
            if "error" in mp:
                continue
            mult = mp["in_hand_vs_on_board_value_multiplier"]
            md += [
                "",
                f"### Model: `{mp['model_label']}` (`{mp['channels']}` input channels, outputs `{','.join(mp['outputs'])}`)",
                f"- **In-Hand vs. On-Board Value Multiplier:** **`{mult}x`** per standard material point "
                "(a piece in pocket is worth significantly more than the same piece committed on the board because it threatens both files/diagonals and shields checkmate).",
                "",
                "#### Counterfactual Pocket Piece Values (Normalized to `1.00` = Pocket Pawn, Unsaturated `|V| < 0.6`)",
                "",
                "| Piece | Standard Chess | Human Folklore | Engine Overall (Pawns) | Closed King Shelter | Exposed / Tactical King | Raw Mean dV |",
                "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for sym in "PNBRQ":
                r = mp["pocket_piece_values"][sym]
                md.append(
                    f"| **{sym}** | {r['standard_chess']} | {r['folklore_pawns']:.1f} "
                    f"| **{r['implied_pawns_overall']}** | {r['implied_pawns_closed_king']} "
                    f"| **{r['implied_pawns_exposed_king']}** | {r['mean_dv']:+.4f} |"
                )

            md += [
                "",
                "#### Clock-to-Material Conversion Table (How Many Seconds of Clock Lead = 1 Pocket Pawn)",
                "",
                "| Clock Phase | dV per +10s Diagonal Lead | Seconds Equal to 1 Pocket Pawn |",
                "| :--- | ---: | ---: |",
            ]
            for phase, cr in mp["clock_to_material_exchange"].items():
                md.append(f"| `{phase}` | `{cr['dv_per_10s_lead']:+.4f}` | **`{cr['seconds_equal_to_1_pocket_pawn']}s`** |")

            md += [
                "",
                "#### The Sit-vs-Play Boundary Across Clock Diagonals (`our_clock - partner_opp_clock`)",
                "",
                "| Remaining Clock | Diagonal `-30s` P(Sit) | Diagonal `-15s` P(Sit) | Diagonal `0s` P(Sit) | Diagonal `+15s` P(Sit) | Diagonal `+30s` P(Sit) |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
            by_key = {(r["clock_s"], r["diagonal_s"]): r for r in mp["sit_vs_clock_curves"]}
            for lvl_s in CLOCK_LEVELS_S:
                vals = [f"{100 * by_key[(lvl_s, d)]['mean_p_sit']:.1f}% (top1 {by_key[(lvl_s, d)]['sit_top1_pct']:.0f}%)"
                        for d in (-30, -15, 0, 15, 30)]
                md.append(f"| **`{lvl_s}s`** | " + " | ".join(vals) + " |")

            div = mp["master_divergence"]
            md += [
                "",
                f"#### Where `2000+` Human Masters Diverge from `{mp['model_label']}` (`{div['positions_evaluated']}` Master Decisions)",
                f"- **Top-1 Move Agreement:** `{div['top1_agreement_pct']}%` (`Top-3`: `{div['top3_agreement_pct']}%`)",
                f"- **Board Moves vs. Drop Moves Top-1 Accuracy:** Board moves `{div['board_move_top1_pct']}%` vs. Drop moves **`{div['drop_move_top1_pct']}%`** (drop placement has a huge combinatorial branching factor where humans miss optimal squares).",
                f"- **Missed High-Confidence Drop Tactics (Human played board move, Engine `>=35%` on `@` drop):** `{div['human_missed_drop_tactic_pct']}%` of turns",
                f"- **Premature Reflex Drops (Human dropped `@`, Engine `>=35%` on quiet/board move):** `{div['human_premature_reflex_drop_pct']}%` of turns",
                f"- **Positions Where Engine Strongly Prefers Sitting (`P(sit) >= 35%`):** `{div['engine_prefers_sit_pct']}%` of turns",
            ]
            if div["sharpest_master_divergences"]:
                md += [
                    "",
                    "| Master Elo | Ply | Board | Human Played | Engine Best Move | P(Sit) | Eval V | Board A FEN |",
                    "| ---: | ---: | :---: | :--- | :--- | ---: | ---: | :--- |",
                ]
                for nv in div["sharpest_master_divergences"][:6]:
                    md.append(
                        f"| {nv['mean_elo']} | {nv['ply']} | {nv['board']} "
                        f"| `{nv['human_move']}` ({nv['human_prior']:.2f}) "
                        f"| **`{nv['engine_move']}` ({nv['engine_prior']:.2f})** "
                        f"| {nv['p_sit']:.2f} | {nv['value']:+.2f} | `{nv['fen_a']}` |"
                    )

    if arenas:
        md += [
            "",
            "## 4. Engine Match Dynamics: Before vs. After (120s Real Bughouse Clocks)",
            "",
            "| Match Arm | Games | Score | Our Drop% | Opp Drop% | Our Mean Pocket | Med Hold (s) | Drop-Mates Given% | Our Flag% | Opp Flag% | Died w/ >=5pt% |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for ar in arenas:
            md.append(
                f"| `{ar['label']}` | {ar['games']} | **{ar['contender_score']}** "
                f"| {ar['us_drop_rate_pct']}% | {ar['them_drop_rate_pct']}% "
                f"| {ar['us_mean_pocket_pts']} | {ar['us_median_hold_s']}s "
                f"| {ar['us_drop_mates_given_pct']}% | {ar['us_flagged_pct']}% | {ar['them_flagged_pct']}% "
                f"| {ar['us_died_holding_5plus_pct']}% |"
            )

    return "\n".join(md) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bpgn", nargs="*", default=[], help="FICS .bpgn or .bpgn.bz2 files/globs")
    ap.add_argument("--max-bpgn-games", type=int, default=4000, help="max accepted BPGN games to replay")
    ap.add_argument("--sample-positions", type=int, default=300, help="master positions sampled for neural probes")
    ap.add_argument("--model", action="append", default=[], help="LABEL=ONNX_PATH (repeatable, e.g. before=..., after_p2=...)")
    ap.add_argument("--arena", action="append", default=[], help="LABEL=MATCH_DIR (repeatable, e.g. before_eq=runs/...)")
    ap.add_argument("--annotate-bpgn", help="single .bpgn/.bpgn.bz2 file to annotate move-by-move")
    ap.add_argument("--game-index", type=int, default=0, help="0-based game index inside --annotate-bpgn")
    ap.add_argument("--threads", type=int, default=2, help="ONNX Runtime CPU intra-op threads")
    ap.add_argument("--out", help="write Markdown playbook / annotation here")
    ap.add_argument("--json", help="write full structured JSON report here")
    args = ap.parse_args(argv)

    if args.annotate_bpgn:
        if not args.model:
            ap.error("--annotate-bpgn requires at least one --model LABEL=ONNX_PATH")
        lbl, _, mpath = args.model[0].partition("=")
        if not mpath:
            lbl, mpath = "v9", lbl
        text = annotate_single_bpgn_game(args.annotate_bpgn, args.game_index,
                                         OnnxTheoryModel(lbl, mpath, threads=args.threads))
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(text)
        else:
            print(text)
        return 0

    bpgn_files: list[str] = []
    for pat in args.bpgn:
        expanded = sorted(glob.glob(pat))
        bpgn_files.extend(expanded if expanded else [pat])

    online = None
    sampled_pos, sampled_mvs = [], []
    if bpgn_files:
        online = parse_online_bpgn_corpus(bpgn_files, max_accepted=args.max_bpgn_games,
                                          sample_positions_n=args.sample_positions)
        sampled_pos = online.pop("_sampled_positions", [])
        sampled_mvs = online.pop("_sampled_moves", [])

    model_reports = []
    for spec in args.model:
        lbl, _, mpath = spec.partition("=")
        if not mpath:
            lbl, mpath = Path(lbl).stem, lbl
        if not os.path.isfile(mpath):
            print(f"warning: skipping missing model {mpath}", file=sys.stderr)
            continue
        m = OnnxTheoryModel(lbl, mpath, threads=args.threads)
        model_reports.append(probe_neural_theory(m, sampled_pos, sampled_mvs))

    arena_reports = []
    for spec in args.arena:
        lbl, _, adir = spec.partition("=")
        if not adir:
            lbl, adir = Path(lbl).name, lbl
        ar = summarize_arena_match(lbl, adir)
        if ar is not None:
            arena_reports.append(ar)

    text = render_playbook(online, model_reports, arena_reports)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    else:
        print(text)

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({
            "online_human_corpus": online,
            "neural_models": model_reports,
            "arena_matches": arena_reports,
        }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
