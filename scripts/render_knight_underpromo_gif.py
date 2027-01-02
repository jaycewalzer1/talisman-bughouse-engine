#!/usr/bin/env python3
"""Programmatic ICC BlitzIn (2006) 1080p60 MP4 (with synced chess SFX) & looping GIF
renderer for Talisman v9's Knight under-promotion to victory (`knight under-promotion`,
`after_p2/stock_equal_120s/part4/game_0077.jsonl`, Plies 95..104).

Outputs:
  - media/talisman_v9_knight_underpromo_1080p60.mp4  (1920x1080 @ 60fps H.264 + 192kbps AAC SFX)
  - media/talisman_v9_knight_underpromo.gif          (1280x720 @ 25fps 2-pass palette looping GIF)
  - media/talisman_v9_knight_underpromo_frame0.png   (Frame 0 PNG check)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

from icc_blitzin_theme import (
    B1_X,
    B1_Y,
    B2_X,
    BOARD_PX,
    BOT_BAR_Y0,
    BOT_BAR_Y1,
    COL_BG_WHITE,
    COL_ICC_RED_HL,
    COL_OUR_TEAM,
    COL_OUR_TINT,
    COL_TRANSFER_ORANGE,
    COL_TXT_BLACK,
    COL_TXT_DARK,
    H,
    MID_X0,
    MID_X1,
    POCK1_W,
    POCK1_X0,
    POCK2_W,
    POCK2_X0,
    REPO_ROOT,
    SQ,
    TOP_BAR_Y0,
    TOP_BAR_Y1,
    U1_X1,
    U2_X1,
    W,
    build_icc_piece_sprites,
    build_static_icc_base,
    draw_icc_clock,
    draw_icc_eval_panel,
    draw_icc_red_highlight,
    draw_icc_vertical_pocket_column,
    draw_icc_win32_movesheet,
    draw_win32_box,
    load_icc_fonts,
    mux_chess_sfx_into_mp4,
    parse_board_placement,
    square_center,
    square_top_left,
)

FPS = 60
DURATION_S = 11.6
TOTAL_FRAMES = int(round(FPS * DURATION_S))

# Board 1 (Left)  = Arena A (flipped=False, Talisman = A_white at bottom)
# Board 2 (Right) = Arena B (flipped=True,  Talisman = B_black at bottom)
FEN_A_S0 = "5q1k/ppp1b1pp/3p4/4n3/4Pn1P/2PP2Q1/PP1r2P1/RK5R"
FEN_A_S1 = "5q1k/ppp1b1Qp/3p4/4n3/4Pn1P/2PP4/PP1r2P1/RK5R"    # 97. Qxg7+!!
FEN_A_S2 = "5q2/ppp1b1kp/3p4/4n3/4Pn1P/2PP4/PP1r2P1/RK5R"      # 99. Kxg7

FEN_B_S0 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P1n2/2P1RP1n/P1P4P/R1Bb1K2"   # 95. Kf1
FEN_B_S1 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P1n2/2P1RP1n/P1P1p2P/R1Bb1K2" # 96. P@e2+
FEN_B_S2 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P1n2/2P1RP1n/P1P1p2P/R1BbK3"  # 98. Ke1
FEN_B_S3 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P1n2/2P1RP1n/P1P1pp1P/R1BbK3" # 100. P@f2+!
FEN_B_S4 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P1n2/2P1RP1n/P1PKpp1P/R1Bb4"  # 101. Kd2
FEN_B_S5 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P1n2/2P1RP1n/P1PKp2P/R1Bb1n2" # 102. f1=N+!!
FEN_B_S6 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P1n2/2P1RP1n/P1P1p2P/R1BbKn2" # 103. Ke1
FEN_B_S7 = "r1bqkb1r/2p1pppp/p1p5/3pP3/3P4/2P1RP1n/P1P1p1nP/R1BbKn2"  # 104. Ng2#!!

T_E2_START, T_E2_END = 1.05, 1.42
T_QXG7_START, T_QXG7_END = 1.68, 2.12
T_KE1A_START, T_KE1A_END = 2.30, 2.65
T_ARC_START, T_ARC_LAND = 2.60, 3.85
T_KXG7_START, T_KXG7_END = 2.85, 3.25
T_PF2_START, T_PF2_END = 4.15, 4.58
T_KD2_START, T_KD2_END = 5.05, 5.45
T_PROMO_START, T_PROMO_END = 5.85, 6.32
T_KE1B_START, T_KE1B_END = 7.35, 7.75
T_MATE_START, T_MATE_END = 8.15, 8.60

GRAPH_POINTS = [
    (0, "93", 80.3, -1.0),
    (1, "94:R@d2", 73.3, -1.0),
    (2, "95:Kf1", 66.1, 0.0),
    (3, "96:P@e2+", 69.3, T_E2_END),
    (4, "97:Qxg7+!", 74.0, T_QXG7_END),
    (5, "98:Ke1", 68.5, T_KE1A_END),
    (6, "99:Kxg7", 58.4, T_KXG7_END),
    (7, "PASS p", 99.9, T_ARC_LAND),
    (8, "100:P@f2+", 99.9, T_PF2_END),
    (9, "101:Kd2", 99.9, T_KD2_END),
    (10, "102:f1=N+!", 99.9, T_PROMO_END),
    (11, "104:Ng2#", 100.0, T_MATE_END),
]

SFX_EVENTS: list[tuple[float, str, float]] = [
    (T_E2_END, "move", 0.95),
    (T_E2_END, "check", 0.35),
    (T_QXG7_END, "capture", 1.05),
    (T_QXG7_END, "check", 0.45),
    (T_KE1A_END, "move", 0.85),
    (T_KXG7_END, "capture", 0.95),
    (T_ARC_LAND, "pocket", 0.95),
    (T_PF2_END, "move", 1.00),
    (T_PF2_END, "check", 0.40),
    (T_KD2_END, "move", 0.85),
    (T_PROMO_END, "capture", 1.05),
    (T_PROMO_END, "check", 0.60),
    (T_KE1B_END, "move", 0.85),
    (T_MATE_END, "move", 1.05),
    (T_MATE_END, "check", 0.65),
    (T_MATE_END + 0.22, "notify", 1.00),
]


def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def ease_snappy(t: float) -> float:
    t = clamp01(t)
    return 1.0 - (1.0 - t) * (1.0 - t)


def quadratic_bezier(p0: tuple[float, float], p1: tuple[float, float],
                     p2: tuple[float, float], t: float) -> tuple[float, float]:
    u = 1.0 - t
    return (
        u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
        u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1],
    )


def state_at_time(t: float) -> dict:
    # Board 1 (Arena A, flipped=False)
    if t < T_QXG7_START:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_A_S0), None, ("d2", "d2")
    elif t < T_QXG7_END:
        b1_map = parse_board_placement(FEN_A_S0)
        b1_map.pop("g3", None)
        p = ease_snappy((t - T_QXG7_START) / (T_QXG7_END - T_QXG7_START))
        b1_anim, b1_hl = ("Q", "g3", "g7", p, False), ("g3", "g7")
    elif t < T_KXG7_START:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_A_S1), None, ("g3", "g7")
    elif t < T_KXG7_END:
        b1_map = parse_board_placement(FEN_A_S1)
        b1_map.pop("h8", None)
        p = ease_snappy((t - T_KXG7_START) / (T_KXG7_END - T_KXG7_START))
        b1_anim, b1_hl = ("k", "h8", "g7", p, False), ("h8", "g7")
    else:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_A_S2), None, ("h8", "g7")

    # Board 2 (Arena B, flipped=True)
    if t < T_E2_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S0), None, ("f4", "f4")
    elif t < T_E2_END:
        b2_map = parse_board_placement(FEN_B_S0)
        p = ease_snappy((t - T_E2_START) / (T_E2_END - T_E2_START))
        b2_anim, b2_hl = ("p", "POCKET_P", "e2", p, True), ("e2", "e2")
    elif t < T_KE1A_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S1), None, ("e2", "e2")
    elif t < T_KE1A_END:
        b2_map = parse_board_placement(FEN_B_S1)
        b2_map.pop("f1", None)
        p = ease_snappy((t - T_KE1A_START) / (T_KE1A_END - T_KE1A_START))
        b2_anim, b2_hl = ("K", "f1", "e1", p, False), ("f1", "e1")
    elif t < T_PF2_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S2), None, ("f1", "e1")
    elif t < T_PF2_END:
        b2_map = parse_board_placement(FEN_B_S2)
        p = ease_snappy((t - T_PF2_START) / (T_PF2_END - T_PF2_START))
        b2_anim, b2_hl = ("p", "POCKET_P", "f2", p, True), ("f2", "f2")
    elif t < T_KD2_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S3), None, ("f2", "f2")
    elif t < T_KD2_END:
        b2_map = parse_board_placement(FEN_B_S3)
        b2_map.pop("e1", None)
        p = ease_snappy((t - T_KD2_START) / (T_KD2_END - T_KD2_START))
        b2_anim, b2_hl = ("K", "e1", "d2", p, False), ("e1", "d2")
    elif t < T_PROMO_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S4), None, ("e1", "d2")
    elif t < T_PROMO_END:
        b2_map = parse_board_placement(FEN_B_S4)
        b2_map.pop("f2", None)
        p = ease_snappy((t - T_PROMO_START) / (T_PROMO_END - T_PROMO_START))
        sym_p = "n" if p >= 0.72 else "p"
        b2_anim, b2_hl = (sym_p, "f2", "f1", p, False), ("f2", "f1")
    elif t < T_KE1B_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S5), None, ("f2", "f1")
    elif t < T_KE1B_END:
        b2_map = parse_board_placement(FEN_B_S5)
        b2_map.pop("d2", None)
        p = ease_snappy((t - T_KE1B_START) / (T_KE1B_END - T_KE1B_START))
        b2_anim, b2_hl = ("K", "d2", "e1", p, False), ("d2", "e1")
    elif t < T_MATE_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S6), None, ("d2", "e1")
    elif t < T_MATE_END:
        b2_map = parse_board_placement(FEN_B_S6)
        b2_map.pop("f4", None)
        p = ease_snappy((t - T_MATE_START) / (T_MATE_END - T_MATE_START))
        b2_anim, b2_hl = ("n", "f4", "g2", p, False), ("f4", "g2")
    else:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_B_S7), None, ("f4", "g2")

    b1_our_pocket: list[str] = []
    b1_opp_pocket = ["r", "p"]

    if t < T_E2_START:
        b2_our_pocket = ["p"]
    elif t < T_ARC_LAND:
        b2_our_pocket = []
    elif t < T_PF2_START:
        b2_our_pocket = ["p"]
    else:
        b2_our_pocket = []

    if t < T_KXG7_END:
        b2_opp_pocket = ["Q", "B", "B", "B", "N", "N", "N", "N"]
    else:
        b2_opp_pocket = ["Q", "Q", "B", "B", "B", "N", "N", "N", "N"]

    active_pts = [pt for pt in GRAPH_POINTS if pt[3] <= t]
    win_pct = active_pts[-1][2]

    b1_our_clk = 95.2 - (0.5 if t >= T_QXG7_END else 0.0)
    b1_opp_clk = 83.9 - (1.1 if t >= T_KXG7_END else 0.0)
    b2_our_clk = 84.8 - min(0.6, max(0.0, (t - 1.0) * 0.08))
    b2_opp_clk = 93.8 - min(1.1, max(0.0, (t - 2.0) * 0.16))

    return {
        "b1_map": b1_map,
        "b1_anim": b1_anim,
        "b1_hl": b1_hl,
        "b2_map": b2_map,
        "b2_anim": b2_anim,
        "b2_hl": b2_hl,
        "b1_our_pocket": b1_our_pocket,
        "b1_opp_pocket": b1_opp_pocket,
        "b2_our_pocket": b2_our_pocket,
        "b2_opp_pocket": b2_opp_pocket,
        "win_pct": win_pct,
        "active_pts": active_pts,
        "clocks": (b1_opp_clk, b1_our_clk, b2_opp_clk, b2_our_clk),
    }


def render_frame_at_time(
    t: float,
    static_base: Image.Image,
    sprites: dict,
    fonts: dict,
) -> Image.Image:
    st = state_at_time(t)
    frame = static_base.copy()

    # 1. Tactical Target Highlights + Exact ICC 3px Red Square Outlines
    hl_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hl_layer)

    if t < T_QXG7_START:
        sx, sy = square_top_left(B1_X, B1_Y, "g3", False)
        hd.rectangle([sx, sy, sx + SQ - 1, sy + SQ - 1], fill=(255, 224, 90, 125))
        hd.rectangle([sx + 1, sy + 1, sx + SQ - 2, sy + SQ - 2], outline=(225, 110, 0, 255), width=4)

    if T_KD2_END <= t < T_MATE_END:
        sx, sy = square_top_left(B2_X, B1_Y, "f1", True)
        hd.rectangle([sx, sy, sx + SQ - 1, sy + SQ - 1], fill=(255, 224, 90, 135))
        hd.rectangle([sx + 1, sy + 1, sx + SQ - 2, sy + SQ - 2], outline=(225, 110, 0, 255), width=4)

    if t >= T_MATE_END:
        kx, ky = square_top_left(B2_X, B1_Y, "e1", True)
        hd.rectangle([kx, ky, kx + SQ - 1, ky + SQ - 1],
                     fill=(209, 19, 55, 215), outline=(120, 0, 15, 255), width=3)
        for kn_sq in ("f1", "g2", "h3"):
            nx, ny = square_top_left(B2_X, B1_Y, kn_sq, True)
            hd.rectangle([nx, ny, nx + SQ - 1, ny + SQ - 1],
                         fill=(255, 232, 110, 105), outline=(26, 127, 55, 255), width=3)

    frame.alpha_composite(hl_layer)
    draw = ImageDraw.Draw(frame)

    for bx, flipped, hl in ((B1_X, False, st["b1_hl"]), (B2_X, True, st["b2_hl"])):
        if hl is not None:
            for sq_nm in ({hl[0], hl[1]}):
                draw_icc_red_highlight(draw, bx, B1_Y, sq_nm, flipped)

    # 2. ICC BlitzIn Clocks & Status Tags
    b1_opp_c, b1_our_c, b2_opp_c, b2_our_c = st["clocks"]
    b2_sitting = T_KE1A_END <= t < T_ARC_LAND

    draw_icc_clock(draw, fonts, U1_X1 - 132, TOP_BAR_Y0 + 4, U1_X1 - 4, TOP_BAR_Y1 - 4,
                   b1_opp_c, active=(T_QXG7_END <= t < T_KXG7_END))
    draw_icc_clock(draw, fonts, U1_X1 - 132, BOT_BAR_Y0 + 4, U1_X1 - 4, BOT_BAR_Y1 - 4,
                   b1_our_c, active=(t < T_QXG7_END))
    draw_icc_clock(draw, fonts, U2_X1 - 132, TOP_BAR_Y0 + 4, U2_X1 - 4, TOP_BAR_Y1 - 4,
                   b2_opp_c, active=((T_E2_END <= t < T_KE1A_END) or (T_PF2_END <= t < T_KD2_END) or (T_PROMO_END <= t < T_KE1B_END)))
    draw_icc_clock(draw, fonts, U2_X1 - 132, BOT_BAR_Y0 + 4, U2_X1 - 4, BOT_BAR_Y1 - 4,
                   b2_our_c, active=(T_ARC_LAND <= t < T_MATE_END), sit_wait=b2_sitting)

    cy_bot = (BOT_BAR_Y0 + BOT_BAR_Y1) // 2
    if b2_sitting:
        draw.rectangle([U2_X1 - 238, cy_bot - 12, U2_X1 - 140, cy_bot + 12],
                       fill=(255, 236, 195), outline=COL_TRANSFER_ORANGE, width=2)
        draw.text((U2_X1 - 189, cy_bot), "SIT: WAIT P", font=fonts["badge"], fill=(165, 72, 0), anchor="mm")
    elif t >= T_PROMO_END:
        draw.rectangle([U2_X1 - 238, cy_bot - 12, U2_X1 - 140, cy_bot + 12],
                       fill=COL_OUR_TINT, outline=COL_OUR_TEAM, width=2)
        draw.text((U2_X1 - 189, cy_bot), "f1=N+! CAGE", font=fonts["badge"], fill=COL_OUR_TEAM, anchor="mm")

    if t >= T_QXG7_END:
        draw.rectangle([U1_X1 - 238, cy_bot - 12, U1_X1 - 140, cy_bot + 12],
                       fill=(255, 224, 226), outline=COL_ICC_RED_HL, width=2)
        draw.text((U1_X1 - 189, cy_bot), "QUEEN SAC!", font=fonts["badge"], fill=COL_ICC_RED_HL, anchor="mm")

    # 3. Vertical ICC BlitzIn Pocket Strips (shows `Q2`, `B3`, `N4` in Opp B2 strip!)
    draw_icc_vertical_pocket_column(
        frame, draw, sprites, fonts, POCK1_X0, POCK1_W,
        opp_pieces=st["b1_opp_pocket"], our_pieces=st["b1_our_pocket"], board_num=1,
    )
    b2_p_slot = draw_icc_vertical_pocket_column(
        frame, draw, sprites, fonts, POCK2_X0, POCK2_W,
        opp_pieces=st["b2_opp_pocket"], our_pieces=st["b2_our_pocket"], board_num=2,
        flash_our_piece="p" if (T_ARC_LAND <= t < T_PF2_START) else None,
    )

    # 4. Center Win32 3-Column Move Sheet + Readout beside `Actions` button
    rows: list[tuple[str, str, str, bool]] = [
        ("95", "B2 White", "Kf1      (holds Q B3 N4!)", False),
    ]
    if t >= T_E2_START:
        rows.append(("96", "B2 Black", "P@e2+!   (uses last pawn)", True))
    if t >= T_QXG7_START:
        rows.append(("97", "B1 White", "Qxg7+!!  [SAC Q FOR PAWN]", True))
    if t >= T_KE1A_START:
        rows.append(("98", "B2 White", "Ke1      (B2 waits for P)", False))
    if t >= T_KXG7_START:
        rows.append(("99", "B1 Black", "Kxg7     (opp B2 has 2Q!)", False))
    if t >= T_ARC_LAND:
        rows.append((">>", "PASS p", "Pawn -> Partner B2 [+M3]", True))
    if t >= T_PF2_START:
        rows.append(("100", "B2 Black", "P@f2+!   (forces 24.Kd2)", True))
    if t >= T_KD2_START:
        rows.append(("101", "B2 White", "Kd2", False))
    if t >= T_PROMO_START:
        rows.append(("102", "B2 Black", "f1=N+!!  [UNDERPROMO!]", True))
    if t >= T_KE1B_START:
        rows.append(("103", "B2 White", "Ke1      (forced back)", False))
    if t >= T_MATE_START:
        rows.append(("104", "B2 Black", "Ng2#!!   3-KNIGHT MATE!", True))
    draw_icc_win32_movesheet(draw, fonts, rows, active_idx=len(rows) - 1)

    rx0, ry0, rx1, ry1 = MID_X0 + 124, B1_Y + 422, MID_X1 - 12, B1_Y + 468
    draw_win32_box(draw, rx0, ry0, rx1, ry1, fill=COL_BG_WHITE, sunken=True)
    opp_q_txt = "OPP B2 POCKET: 2 QUEENS + 7 MINORS!" if t >= T_KXG7_END else "OPP B2 POCKET: 1 QUEEN + 7 MINORS!"
    draw.text(((rx0 + rx1) // 2, (ry0 + ry1) // 2), opp_q_txt,
              font=fonts["lv_row_b"], fill=COL_ICC_RED_HL, anchor="mm")

    sx0, sy0, sx1, sy1 = MID_X0 + 12, B1_Y + 478, MID_X1 - 12, B1_Y + 532
    draw_win32_box(draw, sx0, sy0, sx1, sy1, fill=COL_OUR_TINT if t >= T_ARC_LAND else COL_BG_WHITE, sunken=True)
    if t < T_QXG7_START:
        st_txt, st_col = "B2 NEEDS 1 MORE PAWN BEFORE OPP DROPS 2Q!", COL_TXT_DARK
    elif t < T_ARC_LAND:
        st_txt, st_col = "B1 SACS QUEEN (Qxg7+!) TO FEED PAWN -> B2!", COL_ICC_RED_HL
    elif t < T_PROMO_START:
        st_txt, st_col = "B2 DROPS FED PAWN: 100. P@f2+! -> 101. Kd2", COL_OUR_TEAM
    elif t < T_MATE_END:
        st_txt, st_col = "102. f1=N+!!  (f1=Q?? IS NOT CHECK & LOSES!)", COL_OUR_TEAM
    else:
        st_txt, st_col = "104. Ng2#!!  3-KNIGHT SMOTHERED CHECKMATE!", COL_OUR_TEAM
    draw.text(((sx0 + sx1) // 2, (sy0 + sy1) // 2), st_txt, font=fonts["lv_row_b"], fill=st_col, anchor="mm")

    # 5. Pieces (Static + Animated)
    piece_px = 62
    pad = (SQ - piece_px) // 2
    for bx, flipped, pmap in ((B1_X, False, st["b1_map"]), (B2_X, True, st["b2_map"])):
        for sq_nm, sym in pmap.items():
            sx, sy = square_top_left(bx, B1_Y, sq_nm, flipped)
            frame.alpha_composite(sprites[(sym, piece_px)], dest=(sx + pad, sy + pad))

    for bx, flipped, anim in ((B1_X, False, st["b1_anim"]), (B2_X, True, st["b2_anim"])):
        if anim is not None:
            sym, src_id, dst_sq, p, is_drop = anim
            x0, y0 = b2_p_slot if src_id == "POCKET_P" else square_center(bx, B1_Y, src_id, flipped)
            x1, y1 = square_center(bx, B1_Y, dst_sq, flipped)
            cx_m = x0 + (x1 - x0) * p
            cy_m = y0 + (y1 - y0) * p
            sp_sz = 72 if is_drop and 0.05 < p < 0.95 else piece_px
            frame.alpha_composite(sprites[(sym, sp_sz)],
                                  dest=(int(round(cx_m - sp_sz * 0.5)), int(round(cy_m - sp_sz * 0.5))))

    # Clean `f1=N+!!` badge centered inside empty square `f2` right beneath promoted Knight on `f1`
    if t >= T_PROMO_END:
        f1x, f1y = square_top_left(B2_X, B1_Y, "f1", True)
        tag_cx = f1x + SQ // 2
        tag_y = f1y + SQ + 15
        draw.rectangle([tag_cx - 32, tag_y - 11, tag_cx + 32, tag_y + 11],
                       fill=(255, 244, 175), outline=COL_ICC_RED_HL, width=2)
        draw.text((tag_cx, tag_y), "f1=N+!!", font=fonts["badge"], fill=COL_TXT_BLACK, anchor="mm")

    if t >= T_MATE_END:
        kx, ky = square_top_left(B2_X, B1_Y, "e1", True)
        bx_c, by_c = kx + SQ - 12, ky + 12
        draw.ellipse([bx_c - 12, by_c - 12, bx_c + 12, by_c + 12],
                     fill=COL_ICC_RED_HL, outline=(255, 255, 255), width=2)
        draw.text((bx_c, by_c), "#", font=fonts["player"], fill=(255, 255, 255), anchor="mm")

    # 6. Cross-Board Pawn Transfer Arc (`2.60s .. 3.85s`)
    p0 = square_center(B1_X, B1_Y, "g7", False)
    p2 = b2_p_slot
    p1 = ((p0[0] + p2[0]) * 0.5 + 20.0, min(p0[1], p2[1]) - 90.0)

    if T_QXG7_END <= t < T_ARC_START:
        rx, ry = int(round(p0[0])), int(round(p0[1]))
        draw.rectangle([rx - 33, ry - 33, rx + 33, ry + 33],
                       fill=(255, 244, 180), outline=COL_ICC_RED_HL, width=3)
        frame.alpha_composite(sprites[("p", 62)], dest=(rx - 31, ry - 31))
    elif T_ARC_START <= t < T_ARC_LAND:
        u = clamp01((t - T_ARC_START) / (T_ARC_LAND - T_ARC_START))
        n_segs_arc = 34
        for i in range(0, n_segs_arc, 2):
            sa, sb = i / float(n_segs_arc), min(1.0, (i + 1) / float(n_segs_arc))
            draw.line([quadratic_bezier(p0, p1, p2, sa), quadratic_bezier(p0, p1, p2, sb)],
                      fill=(185, 120, 60), width=3)
        steps = 44
        prev = None
        for i in range(steps + 1):
            pt = quadratic_bezier(p0, p1, p2, u * (i / float(steps)))
            if prev is not None:
                draw.line([prev, pt], fill=COL_TRANSFER_ORANGE, width=6)
            prev = pt
        hx, hy = quadratic_bezier(p0, p1, p2, u)
        ix, iy = int(round(hx)), int(round(hy))
        draw.rectangle([ix - 38, iy - 38, ix + 38, iy + 38],
                       fill=(255, 246, 195), outline=COL_ICC_RED_HL, width=3)
        frame.alpha_composite(sprites[("p", 72)], dest=(ix - 36, iy - 36))
    elif T_ARC_LAND <= t < T_ARC_LAND + 0.40:
        lx, ly = int(round(b2_p_slot[0])), int(round(b2_p_slot[1]))
        pad_f = int(26 + 18 * ((t - T_ARC_LAND) / 0.40))
        draw.rectangle([lx - pad_f, ly - pad_f, lx + pad_f, ly + pad_f], outline=COL_ICC_RED_HL, width=3)

    # 7. Bottom ICC Win32 Eval Bar & Jagged Graph
    draw_icc_eval_panel(
        frame, draw, fonts, t, st["win_pct"], GRAPH_POINTS, st["active_pts"],
        spike_slot=7, spike_time=T_ARC_LAND, mate_time=T_MATE_END,
        spike_callout="PAWN PASS -> +M3 (f1=N+!)",
        mate_label_fn=lambda tt: "+M1" if tt >= T_PROMO_END else ("+M2" if tt >= T_PF2_END else "+M3"),
    )

    # 8. Top Headline (`knight under-promotion`)
    draw.text((W // 2, 34), "knight under-promotion", font=fonts["headline"], fill=COL_TXT_BLACK, anchor="mm")

    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-gif", default=str(REPO_ROOT / "media/knight_underpromotion.gif"))
    ap.add_argument("--out-mp4", default=str(REPO_ROOT / "media/knight_underpromotion_1080p60.mp4"))
    ap.add_argument("--out-frame0", default=str(REPO_ROOT / "media/knight_underpromotion_frame0.png"))
    ap.add_argument("--keyframes-dir", default="")
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_mp4)), exist_ok=True)
    if args.keyframes_dir:
        os.makedirs(args.keyframes_dir, exist_ok=True)

    fonts = load_icc_fonts()
    print("1/4 Building ICC BlitzIn vector pieces & static dual-board canvas...")
    sprites = build_icc_piece_sprites()
    static_base = build_static_icc_base(
        fonts,
        b1_flipped=False,
        b2_flipped=True,
        b1_our_color_label="White",
        b2_our_color_label="Black",
        b1_opp_color_label="Black",
        b2_opp_color_label="White",
        teammate_bridge_text="<--  OUR TEAM (PARTNERS):  B1 QUEEN SAC FEEDS B2 PAWN  -->",
    )

    silent_mp4 = args.out_mp4 + ".silent.mp4"
    ffmpeg_mp4 = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "10",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.2",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        silent_mp4,
    ]

    qa_times = {
        0: "00_frame0_setup.png",
        int(2.05 * FPS): "01_queen_sac_Qxg7.png",
        int(3.25 * FPS): "02_pawn_transfer_arc.png",
        int(4.65 * FPS): "03_pawn_drop_Pf2_cliff.png",
        int(6.50 * FPS): "04_knight_underpromo_f1N.png",
        int(9.20 * FPS): "05_smothered_mate_Ng2.png",
    }

    print(f"2/4 Encoding {TOTAL_FRAMES} video frames (1080p60)...")
    proc = subprocess.Popen(ffmpeg_mp4, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / float(FPS)
        rgb = render_frame_at_time(t, static_base, sprites, fonts).convert("RGB")
        if f_idx == 0:
            rgb.save(args.out_frame0, format="PNG", optimize=True)
        if args.keyframes_dir and f_idx in qa_times:
            rgb.save(os.path.join(args.keyframes_dir, qa_times[f_idx]), format="PNG")
        proc.stdin.write(rgb.tobytes())

    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        sys.stderr.write(err.decode("utf-8", errors="replace"))
        raise SystemExit("ffmpeg MP4 encode failed")

    print(f"3/4 Mixing frame-accurate chess sound effects -> {args.out_mp4} ...")
    mux_chess_sfx_into_mp4(silent_mp4, args.out_mp4, DURATION_S, SFX_EVENTS)
    os.remove(silent_mp4)

    print(f"4/4 Generating 2-pass palette-optimized looping GIF -> {args.out_gif} ...")
    with tempfile.TemporaryDirectory() as tmpd:
        pal_png = os.path.join(tmpd, "palette.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", args.out_mp4,
                "-vf", "fps=25,scale=1280:720:flags=lanczos,palettegen=max_colors=256:stats_mode=full",
                pal_png,
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", args.out_mp4, "-i", pal_png,
                "-lavfi", "fps=25,scale=1280:720:flags=lanczos[x];[x][1:v]paletteuse=dither=sierra2_4a:diff_mode=rectangle",
                "-loop", "0",
                args.out_gif,
            ],
            check=True,
            capture_output=True,
        )

    gif_mb = os.path.getsize(args.out_gif) / (1024 * 1024)
    mp4_mb = os.path.getsize(args.out_mp4) / (1024 * 1024)
    print(f"Done in {time.time() - t_start:.1f}s! MP4: {mp4_mb:.2f} MB | GIF: {gif_mb:.2f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
