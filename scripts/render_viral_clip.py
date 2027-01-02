#!/usr/bin/env python3
"""Programmatic 1:1 Square (`1440x1440 @ 60fps`) MP4 renderer for Talisman v9 (`double queen sac`)
optimized for X feeds, using the ~2006 ICC BlitzIn background, red square-outline highlights,
outside coordinates, vertical reserve strips, Win32 move list & clocks, obvious `OUR TEAM` vs
`OPPONENT` docks, jagged 2006 eval graph, and synced stereo AAC chess SFX.

Outputs:
  - media/double_queen_sac.mp4        (1440x1440, 60fps, H.264 + 192kbps AAC SFX, +faststart)
  - media/double_queen_sac_frame0.png (Frame 0 PNG check)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from PIL import Image, ImageDraw

from icc_blitzin_theme import (
    B1_X,
    B1_Y,
    B2_X,
    BOT_BAR_Y0,
    BOT_BAR_Y1,
    COL_BG_PANEL,
    COL_BG_WHITE,
    COL_ICC_RED_HL,
    COL_OUR_TEAM,
    COL_TRANSFER_ORANGE,
    COL_TXT_BLACK,
    COL_TXT_DARK,
    H,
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
    draw_icc_console_status,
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
DURATION_S = 15.0
TOTAL_FRAMES = int(FPS * DURATION_S)  # 900

FEN_B_S0 = "r1k4r/1bN1Bp1p/2n1pP1p/2N4Q/1n1q1q2/8/PPP2PPP/R4RK1"
FEN_B_S1 = "r1k4r/1bN1Bp1p/2n1pP1p/2N4Q/1n1q4/8/PPP2qPP/R4RK1"
FEN_B_S3 = "r1k4r/1bN1Bp1p/2n1pP1p/2N4Q/1n1q4/8/PPP2RPP/R5K1"
FEN_B_S4 = "r1k4r/1bN1Bp1p/2n1pP1p/2N4Q/1n6/8/PPP2qPP/R5K1"
FEN_B_S5 = "r1k4r/1bN1Bp1p/2n1pP1p/2N4Q/1n6/8/PPP2KPP/R7"

FEN_A_S0 = "r1b1kb1r/pPp2pp1/2p4p/2NpPp2/3P1n1B/2N2p2/PPP2PPP/R2QK1R1"
FEN_A_S2 = "r1b1k2r/pPp2pp1/2p4p/2bpPp2/3P1n1B/2N2p2/PPP2PPP/R2QK1R1"
FEN_A_S6 = "r1bRk2r/pPp2pp1/2p4p/2bpPp2/3P1n1B/2N2p2/PPP2PPP/R2QK1R1"

HANGING_B1 = ["f2", "a8", "h6", "f7", "c7", "a2", "b2", "c2"]
HANGING_B2 = ["a8", "c8", "c5", "f3", "b7", "g2"]

T_M1_START, T_M1_END = 1.55, 1.98
T_M2_START, T_M2_END = 2.48, 2.90
T_M3_START, T_M3_END = 3.65, 4.05
T_M4_START, T_M4_END = 4.75, 5.18
T_ARC_START, T_ARC_LAND = 6.02, 7.55
T_M5_START, T_M5_END = 6.20, 6.62
T_M6_START, T_M6_END = 9.65, 10.12
T_ENDCARD = 12.50

GRAPH_POINTS = [
    (0, "56", 74.2, -1.0),
    (1, "57", 78.1, -1.0),
    (2, "58", 80.5, -1.0),
    (3, "59", 81.4, -1.0),
    (4, "60:P@b7", 68.1, 0.0),
    (5, "61:Qxf2+", 74.5, T_M1_END),
    (6, "62:Bxc5", 66.2, T_M2_END),
    (7, "63:Rxf2", 62.5, T_M3_END),
    (8, "64:Qxf2+", 54.8, T_M4_END),
    (9, "65:Kxf2", 52.4, T_M5_END),
    (10, "PASS R", 99.9, T_ARC_LAND),
    (11, "66:R@d8#", 100.0, T_M6_END),
]

SFX_EVENTS: list[tuple[float, str, float]] = [
    (T_M1_END, "capture", 1.00),
    (T_M1_END, "check", 0.42),
    (T_M2_END, "capture", 0.90),
    (T_M3_END, "capture", 0.95),
    (T_M4_END, "capture", 1.05),
    (T_M4_END, "check", 0.50),
    (T_M5_END, "capture", 0.92),
    (T_ARC_LAND, "pocket", 0.95),
    (T_M6_END, "move", 1.05),
    (T_M6_END, "check", 0.65),
    (T_M6_END + 0.22, "notify", 1.00),
    (T_ENDCARD, "pocket", 0.50),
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
    if t < T_M1_START:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_B_S0), None, ("d4", "d4")
    elif t < T_M1_END:
        b1_map = parse_board_placement(FEN_B_S0)
        b1_map.pop("f4", None)
        p = ease_snappy((t - T_M1_START) / (T_M1_END - T_M1_START))
        b1_anim, b1_hl = ("q", "f4", "f2", p, False), ("f4", "f2")
    elif t < T_M3_START:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_B_S1), None, ("f4", "f2")
    elif t < T_M3_END:
        b1_map = parse_board_placement(FEN_B_S1)
        b1_map.pop("f1", None)
        p = ease_snappy((t - T_M3_START) / (T_M3_END - T_M3_START))
        b1_anim, b1_hl = ("R", "f1", "f2", p, False), ("f1", "f2")
    elif t < T_M4_START:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_B_S3), None, ("f1", "f2")
    elif t < T_M4_END:
        b1_map = parse_board_placement(FEN_B_S3)
        b1_map.pop("d4", None)
        p = ease_snappy((t - T_M4_START) / (T_M4_END - T_M4_START))
        b1_anim, b1_hl = ("q", "d4", "f2", p, False), ("d4", "f2")
    elif t < T_M5_START:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_B_S4), None, ("d4", "f2")
    elif t < T_M5_END:
        b1_map = parse_board_placement(FEN_B_S4)
        b1_map.pop("g1", None)
        p = ease_snappy((t - T_M5_START) / (T_M5_END - T_M5_START))
        b1_anim, b1_hl = ("K", "g1", "f2", p, False), ("g1", "f2")
    else:
        b1_map, b1_anim, b1_hl = parse_board_placement(FEN_B_S5), None, ("g1", "f2")

    if t < T_M2_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_A_S0), None, ("b7", "b7")
    elif t < T_M2_END:
        b2_map = parse_board_placement(FEN_A_S0)
        b2_map.pop("f8", None)
        p = ease_snappy((t - T_M2_START) / (T_M2_END - T_M2_START))
        b2_anim, b2_hl = ("b", "f8", "c5", p, False), ("f8", "c5")
    elif t < T_M6_START:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_A_S2), None, ("f8", "c5")
    elif t < T_M6_END:
        b2_map = parse_board_placement(FEN_A_S2)
        p = ease_snappy((t - T_M6_START) / (T_M6_END - T_M6_START))
        b2_anim, b2_hl = ("R", "POCKET_R", "d8", p, True), ("d8", "d8")
    else:
        b2_map, b2_anim, b2_hl = parse_board_placement(FEN_A_S6), None, ("d8", "d8")

    b1_our_pocket = ["n"] if t >= T_M2_END else []
    b1_opp_pocket = ["P", "P"]

    if t < T_M1_END:
        b2_our_pocket = ["B", "P"]
    elif t < T_ARC_LAND:
        b2_our_pocket = ["B", "P", "P"]
    elif t < T_M6_START:
        b2_our_pocket = ["R", "B", "P", "P"]
    else:
        b2_our_pocket = ["B", "P", "P"]

    if t < T_M3_END:
        b2_opp_pocket = ["q", "b", "n", "p"]
    elif t < T_M5_END:
        b2_opp_pocket = ["q", "q", "b", "n", "p"]
    else:
        b2_opp_pocket = ["q", "q", "q", "b", "n", "p"]

    active_pts = [pt for pt in GRAPH_POINTS if pt[3] <= t]
    win_pct = active_pts[-1][2]

    b1_our_clk = 102.4 - (0.3 if t >= T_M1_END else 0.0) - (0.3 if t >= T_M4_END else 0.0)
    b1_opp_clk = 103.9 - min(1.3, max(0.0, (t - 2.0) * 0.28))
    b2_our_clk = 104.0 - (0.3 if t >= T_M6_END else 0.0)
    b2_opp_clk = 97.6 - (1.0 if t >= T_M2_END else max(0.0, (t - 1.8) * 0.9))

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

    hl_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hl_layer)

    if t < T_M1_START:
        for q_sq in ("f4", "d4"):
            sx, sy = square_top_left(B1_X, B1_Y, q_sq, True)
            hd.rectangle([sx, sy, sx + SQ - 1, sy + SQ - 1], fill=(255, 224, 90, 125))
            hd.rectangle([sx + 1, sy + 1, sx + SQ - 2, sy + SQ - 2], outline=(225, 110, 0, 255), width=4)

    if 2.10 <= t < 5.95:
        for sq_nm in HANGING_B1:
            sx, sy = square_top_left(B1_X, B1_Y, sq_nm, True)
            hd.rectangle([sx + 2, sy + 2, sx + SQ - 3, sy + SQ - 3], outline=(209, 19, 55, 155), width=2)
        for sq_nm in HANGING_B2:
            sx, sy = square_top_left(B2_X, B1_Y, sq_nm, False)
            hd.rectangle([sx + 2, sy + 2, sx + SQ - 3, sy + SQ - 3], outline=(209, 19, 55, 155), width=2)

    if t >= T_M6_END:
        kx, ky = square_top_left(B2_X, B1_Y, "e8", False)
        hd.rectangle([kx, ky, kx + SQ - 1, ky + SQ - 1],
                     fill=(209, 19, 55, 215), outline=(120, 0, 15, 255), width=3)

    frame.alpha_composite(hl_layer)
    draw = ImageDraw.Draw(frame)

    for bx, flipped, hl in ((B1_X, True, st["b1_hl"]), (B2_X, False, st["b2_hl"])):
        if hl is not None:
            for sq_nm in ({hl[0], hl[1]}):
                draw_icc_red_highlight(draw, bx, B1_Y, sq_nm, flipped)

    # Clocks & Tactical Status Badges
    b1_opp_c, b1_our_c, b2_opp_c, b2_our_c = st["clocks"]
    b2_sitting = T_M2_END <= t < T_ARC_LAND

    draw_icc_clock(draw, fonts, U1_X1 - 144, TOP_BAR_Y0 + 4, U1_X1 - 4, TOP_BAR_Y1 - 4,
                   b1_opp_c, active=((T_M1_END <= t < T_M3_END) or (T_M4_END <= t < T_M5_END)))
    draw_icc_clock(draw, fonts, U1_X1 - 144, BOT_BAR_Y0 + 4, U1_X1 - 4, BOT_BAR_Y1 - 4,
                   b1_our_c, active=((t < T_M1_END) or (T_M3_END <= t < T_M4_END)))
    draw_icc_clock(draw, fonts, U2_X1 - 144, TOP_BAR_Y0 + 4, U2_X1 - 4, TOP_BAR_Y1 - 4,
                   b2_opp_c, active=(T_M1_END <= t < T_M2_END))
    draw_icc_clock(draw, fonts, U2_X1 - 144, BOT_BAR_Y0 + 4, U2_X1 - 4, BOT_BAR_Y1 - 4,
                   b2_our_c, active=(T_ARC_LAND <= t < T_M6_END), sit_wait=b2_sitting)

    cy_bot = (BOT_BAR_Y0 + BOT_BAR_Y1) // 2
    if b2_sitting:
        draw.rectangle([U2_X1 - 256, cy_bot - 13, U2_X1 - 152, cy_bot + 13],
                       fill=(255, 236, 195), outline=COL_TRANSFER_ORANGE, width=2)
        draw.text((U2_X1 - 204, cy_bot), "SIT: WAIT R", font=fonts["badge"], fill=(165, 72, 0), anchor="mm")

    if t >= T_M5_END:
        draw.rectangle([U1_X1 - 256, cy_bot - 13, U1_X1 - 152, cy_bot + 13],
                       fill=(255, 224, 226), outline=COL_ICC_RED_HL, width=2)
        draw.text((U1_X1 - 204, cy_bot), "-2 QUEENS!", font=fonts["badge"], fill=COL_ICC_RED_HL, anchor="mm")

    # Vertical ICC Pocket Columns right between Board 1 & Board 2
    draw_icc_vertical_pocket_column(
        frame, draw, sprites, fonts, POCK1_X0, POCK1_W,
        opp_pieces=st["b1_opp_pocket"], our_pieces=st["b1_our_pocket"], board_num=1,
    )
    b2_r_slot = draw_icc_vertical_pocket_column(
        frame, draw, sprites, fonts, POCK2_X0, POCK2_W,
        opp_pieces=st["b2_opp_pocket"], our_pieces=st["b2_our_pocket"], board_num=2,
        flash_our_piece="R" if (T_ARC_LAND <= t < T_M6_START) else None,
    )

    # Mid-Bottom Win32 Split Console: Move Sheet (Left) + Actions/Status (Right)
    rows: list[tuple[str, str, str, bool]] = [
        ("60", "B2 White", "P@b7!    (pins queenside, prepares d8 net)", True),
    ]
    if t >= T_M1_START:
        rows.append(("61", "B1 Black", "Qfxf2+!  [QUEEN SACRIFICE #1 ON f2]", True))
    if t >= T_M2_START:
        rows.append(("62", "B2 Black", "Bxc5     (14 hanging pieces; B2 now sits!)", False))
    if t >= T_M3_START:
        rows.append(("63", "B1 White", "Rxf2     (forced to eat Queen #1 w/ Rook)", False))
    if t >= T_M4_START:
        rows.append(("64", "B1 Black", "Qxf2+!!  [QUEEN SACRIFICE #2 — WINS ROOK]", True))
    if t >= T_M5_START:
        rows.append(("65", "B1 White", "Kxf2     (opp B2 holds 3 Queens, 1 ply late)", False))
    if t >= T_ARC_LAND:
        rows.append((">>", "PASS R", "Rook -> Partner B2 Pocket  [99.9% / +M1]", True))
    if t >= T_M6_START:
        rows.append(("66", "B2 White", "R@d8#    1-0  TEAMMATE DROP CHECKMATE!", True))
    draw_icc_win32_movesheet(draw, fonts, rows, active_idx=len(rows) - 1)

    hang_txt = "CHAOS: 14 HANGING PIECES!" if t >= T_M2_END else "CHAOS: 12 HANGING PIECES"
    if t < T_M1_START:
        st_txt, st_col = "B1 HAS TWO QUEENS AIMED AT f2...", COL_TXT_DARK
    elif t < T_ARC_START:
        st_txt, st_col = "B1 SACS BOTH QUEENS TO WIN WHITE'S f2 ROOK!", COL_ICC_RED_HL
    elif t < T_ARC_LAND:
        st_txt, st_col = "PASSING CAPTURED ROOK -> PARTNER B2...", COL_TRANSFER_ORANGE
    elif t < T_M6_END:
        st_txt, st_col = "ROOK LANDS IN B2 POCKET -> MATE IN 1 (R@d8#)", COL_OUR_TEAM
    else:
        st_txt, st_col = "66. R@d8#  TEAMMATE DROP CHECKMATE!", COL_OUR_TEAM
    draw_icc_console_status(draw, fonts, hang_txt, t >= T_M2_END, st_txt, st_col, t >= T_ARC_LAND)

    # Static & Animated Pieces (`68px` inside `74px` squares!)
    piece_px = 68
    pad = (SQ - piece_px) // 2
    for bx, flipped, pmap in ((B1_X, True, st["b1_map"]), (B2_X, False, st["b2_map"])):
        for sq_nm, sym in pmap.items():
            sx, sy = square_top_left(bx, B1_Y, sq_nm, flipped)
            frame.alpha_composite(sprites[(sym, piece_px)], dest=(sx + pad, sy + pad))

    for bx, flipped, anim in ((B1_X, True, st["b1_anim"]), (B2_X, False, st["b2_anim"])):
        if anim is not None:
            sym, src_id, dst_sq, p, is_drop = anim
            x0, y0 = b2_r_slot if src_id == "POCKET_R" else square_center(bx, B1_Y, src_id, flipped)
            x1, y1 = square_center(bx, B1_Y, dst_sq, flipped)
            cx_m = x0 + (x1 - x0) * p
            cy_m = y0 + (y1 - y0) * p
            sp_sz = 78 if is_drop and 0.05 < p < 0.95 else piece_px
            frame.alpha_composite(sprites[(sym, sp_sz)],
                                  dest=(int(round(cx_m - sp_sz * 0.5)), int(round(cy_m - sp_sz * 0.5))))

    if t >= T_M6_END:
        kx, ky = square_top_left(B2_X, B1_Y, "e8", False)
        bx_c, by_c = kx + SQ - 13, ky + 13
        draw.ellipse([bx_c - 13, by_c - 13, bx_c + 13, by_c + 13],
                     fill=COL_ICC_RED_HL, outline=(255, 255, 255), width=2)
        draw.text((bx_c, by_c), "#", font=fonts["player"], fill=(255, 255, 255), anchor="mm")

    # Cross-Board Rook Transfer Arc (`6.02s .. 7.55s`)
    p0 = square_center(B1_X, B1_Y, "f2", True)
    p2 = b2_r_slot
    p1 = ((p0[0] + p2[0]) * 0.5, min(p0[1], p2[1]) - 140.0)

    if T_M4_END <= t < T_ARC_START:
        rx, ry = int(round(p0[0])), int(round(p0[1]))
        draw.rectangle([rx - 36, ry - 36, rx + 36, ry + 36],
                       fill=(255, 244, 180), outline=COL_ICC_RED_HL, width=3)
        frame.alpha_composite(sprites[("R", 68)], dest=(rx - 34, ry - 34))
    elif T_ARC_START <= t < T_ARC_LAND:
        u = clamp01((t - T_ARC_START) / (T_ARC_LAND - T_ARC_START))
        n_segs_arc = 36
        for i in range(0, n_segs_arc, 2):
            sa, sb = i / float(n_segs_arc), min(1.0, (i + 1) / float(n_segs_arc))
            draw.line([quadratic_bezier(p0, p1, p2, sa), quadratic_bezier(p0, p1, p2, sb)],
                      fill=(185, 120, 60), width=3)
        steps = 46
        prev = None
        for i in range(steps + 1):
            pt = quadratic_bezier(p0, p1, p2, u * (i / float(steps)))
            if prev is not None:
                draw.line([prev, pt], fill=COL_TRANSFER_ORANGE, width=6)
            prev = pt
        hx, hy = quadratic_bezier(p0, p1, p2, u)
        ix, iy = int(round(hx)), int(round(hy))
        draw.rectangle([ix - 41, iy - 41, ix + 41, iy + 41],
                       fill=(255, 246, 195), outline=COL_ICC_RED_HL, width=3)
        frame.alpha_composite(sprites[("R", 78)], dest=(ix - 39, iy - 39))
    elif T_ARC_LAND <= t < T_ARC_LAND + 0.40:
        lx, ly = int(round(b2_r_slot[0])), int(round(b2_r_slot[1]))
        pad_f = int(28 + 18 * ((t - T_ARC_LAND) / 0.40))
        draw.rectangle([lx - pad_f, ly - pad_f, lx + pad_f, ly + pad_f], outline=COL_ICC_RED_HL, width=3)

    # Bottom ICC Win32 Eval Bar & Jagged Graph
    draw_icc_eval_panel(
        frame, draw, fonts, t, st["win_pct"], GRAPH_POINTS, st["active_pts"],
        spike_slot=10, spike_time=T_ARC_LAND, mate_time=T_M6_END,
        spike_callout="ROOK PASS -> 99.9% (+M1)",
    )

    # Top Headline (`double queen sac`)
    draw.text((W // 2, 40), "double queen sac", font=fonts["headline"], fill=COL_TXT_BLACK, anchor="mm")

    # End Card (`12.50s .. 15.00s`) — Classic 2006 ICC Match Result Modal Window
    if t >= T_ENDCARD:
        a = clamp01((t - T_ENDCARD) / 0.16)
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.rectangle([0, 0, W, H], fill=(22, 28, 36, int(round(135 * a))))
        frame.alpha_composite(ov)
        if a > 0.45:
            draw = ImageDraw.Draw(frame)
            wx0, wy0, wx1, wy1 = 190, 440, 1250, 940
            draw_win32_box(draw, wx0, wy0, wx1, wy1, fill=COL_BG_PANEL, sunken=False)
            draw.rectangle([wx0 + 4, wy0 + 4, wx1 - 4, wy0 + 38], fill=(10, 96, 180))
            draw.text((wx0 + 16, wy0 + 21),
                      "ICC Match Result  —  talisman-bughouse-engine (v9)",
                      font=fonts["player"], fill=(255, 255, 255), anchor="lm")
            draw_win32_box(draw, wx1 - 32, wy0 + 8, wx1 - 8, wy0 + 34, fill=COL_BG_PANEL, sunken=False)
            draw.text((wx1 - 20, wy0 + 21), "X", font=fonts["team_pill"], fill=COL_TXT_BLACK, anchor="mm")

            draw_win32_box(draw, wx0 + 28, wy0 + 60, wx1 - 28, wy1 - 88, fill=COL_BG_WHITE, sunken=True)
            draw.text((W // 2, wy0 + 108),
                      "400-GAME HEAD-TO-HEAD BENCHMARK  (vs. Hivemind v3)",
                      font=fonts["end_kicker"], fill=COL_OUR_TEAM, anchor="mm")
            draw.text((W // 2, wy0 + 206), "392 W · 4 D · 4 L",
                      font=fonts["end_hero"], fill=COL_TXT_BLACK, anchor="mm")
            draw.line([(wx0 + 120, wy0 + 278), (wx1 - 120, wy0 + 278)], fill=(195, 202, 210), width=2)
            draw.text((W // 2, wy0 + 332), "10,000 GPU hours",
                      font=fonts["end_sub"], fill=(10, 96, 180), anchor="mm")

            draw_win32_box(draw, W // 2 - 70, wy1 - 66, W // 2 + 70, wy1 - 22, fill=(236, 238, 236), sunken=False)
            draw.text((W // 2, wy1 - 44), "OK", font=fonts["actions_btn"], fill=COL_TXT_BLACK, anchor="mm")

    return frame


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-mp4", default=str(REPO_ROOT / "media/double_queen_sac.mp4"))
    ap.add_argument("--out-frame0", default=str(REPO_ROOT / "media/double_queen_sac_frame0.png"))
    ap.add_argument("--keyframes-dir", default="")
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out_mp4)), exist_ok=True)
    if args.keyframes_dir:
        os.makedirs(args.keyframes_dir, exist_ok=True)

    fonts = load_icc_fonts()
    print("1/3 Building 1440x1440 (1:1 Square) ICC BlitzIn canvas...")
    sprites = build_icc_piece_sprites()
    static_base = build_static_icc_base(
        fonts,
        b1_flipped=True,
        b2_flipped=False,
        b1_our_color_label="Black",
        b2_our_color_label="White",
        b1_opp_color_label="White",
        b2_opp_color_label="Black",
        teammate_bridge_text="PARTNERS:  B1 SACS 2 QUEENS -> FEEDS B2 ROOK",
    )

    silent_mp4 = args.out_mp4 + ".silent.mp4"
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "10",
        "-pix_fmt", "yuv420p", "-profile:v", "high", "-level:v", "4.2",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        silent_mp4,
    ]

    qa_frames = {
        0: "00_frame0_hook.png",
        int(6.85 * FPS): "03_rook_transfer_arc.png",
        int(10.80 * FPS): "05_checkmate_Rd8.png",
        int(13.50 * FPS): "06_endcard.png",
    }

    print(f"2/3 Encoding {TOTAL_FRAMES} square frames ({W}x{H} @ {FPS}fps)...")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    for f_idx in range(TOTAL_FRAMES):
        t = f_idx / float(FPS)
        rgb = render_frame_at_time(t, static_base, sprites, fonts).convert("RGB")
        if f_idx == 0:
            rgb.save(args.out_frame0, format="PNG", optimize=True)
        if args.keyframes_dir and f_idx in qa_frames:
            rgb.save(os.path.join(args.keyframes_dir, qa_frames[f_idx]), format="PNG")
        proc.stdin.write(rgb.tobytes())

    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        sys.stderr.write(err.decode("utf-8", errors="replace"))
        raise SystemExit("ffmpeg video encode failed")

    print(f"3/3 Mixing frame-accurate chess sound effects -> {args.out_mp4} ...")
    mux_chess_sfx_into_mp4(silent_mp4, args.out_mp4, DURATION_S, SFX_EVENTS)
    os.remove(silent_mp4)

    mb = os.path.getsize(args.out_mp4) / (1024 * 1024)
    print(f"Done in {time.time() - t_start:.1f}s -> {args.out_mp4} ({mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
