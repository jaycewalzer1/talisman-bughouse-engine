#!/usr/bin/env python3
"""Shared 2006 ICC (Internet Chess Club / BlitzIn) 1:1 Square (`1440x1440 @ 60fps`)
visual theme & frame-accurate chess sound-effects mixer optimized for X (Twitter) feeds.

Why `1440x1440` (1:1 Square):
  - Displays full-width x full-height natively on both mobile & desktop X feeds with zero cropping
    (1.78x taller mobile presence than 16:9).
  - Side-by-side 592x592 (`SQ=74`) ICC boards span 82% of frame width (~45% larger pieces on phones),
    with vertical ICC pocket strips between them and the Win32 Move Sheet + Jagged Eval Graph below.
"""
from __future__ import annotations

import array
import io
import os
import subprocess
from collections import Counter
from pathlib import Path

import chess
import chess.svg
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
SFX_DIR = REPO_ROOT / "media" / "sfx"

# ---------------------------------------------------------------------------
# 1:1 Square X-Optimized Canvas (`1440 x 1440`) & Symmetric Dual-Board Geometry
# ---------------------------------------------------------------------------
W, H = 1440, 1440

SQ = 74
BOARD_PX = SQ * 8  # 592

# Left unit (`22..704`, width 682): Rank gutter (22..48) + Board 1 (48..640) + B1 Pocket strip (644..704)
U1_X0, U1_X1 = 22, 704
B1_X, B1_Y = 48, 152
POCK1_X0, POCK1_W = 644, 60

# Center Spine Gap (`704..736`, centered at x = 720)
GAP_X0, GAP_X1 = 704, 736

# Right unit (`736..1418`, width 682): B2 Pocket strip (736..796) + Rank gutter (796..822) + Board 2 (822..1414)
U2_X0, U2_X1 = 736, 1418
POCK2_X0, POCK2_W = 736, 60
B2_X, B2_Y = 822, 152

TOP_BAR_Y0, TOP_BAR_Y1 = 94, 144
BOT_BAR_Y0, BOT_BAR_Y1 = 778, 828

# Mid-Bottom Win32 Split Console (`y = 842..1096`): Left = Move Sheet, Right = Match Info & Actions
CONSOLE_Y0, CONSOLE_Y1 = 842, 1096
LV_PANEL_X0, LV_PANEL_X1 = U1_X0, 826
INFO_PANEL_X0, INFO_PANEL_X1 = 838, U2_X1

# Bottom Full-Width Jagged 2006 Engine Eval Panel (`y = 1108..1418`)
PANEL_X0, PANEL_X1 = U1_X0, U2_X1
PANEL_Y0, PANEL_Y1 = 1108, 1418

# ---------------------------------------------------------------------------
# Sampled ICC BlitzIn Palette
# ---------------------------------------------------------------------------
COL_BG_CANVAS = (238, 239, 233)      # #EEEFE9 authentic ICC BlitzIn margin/background
COL_BG_PANEL = (237, 239, 236)       # #EDEFEC Windows dialog gray
COL_BG_WHITE = (255, 255, 255)       # #FFFFFF listview / plot interior
COL_WIN_HI = (255, 255, 255)         # Win32 3D highlight
COL_WIN_SHADOW = (132, 136, 140)     # Win32 3D shadow
COL_WIN_DK = (76, 80, 84)            # Win32 outer dark edge
COL_GRID_LINE = (214, 218, 222)      # Win32 listview cell border

COL_SQ_LIGHT = (253, 255, 252)       # #FDFFFC ICC white square
COL_SQ_DARK = (143, 204, 249)        # #8FCCF9 ICC sky-blue square
COL_BOARD_BORDER = (115, 148, 175)
COL_ICC_RED_HL = (209, 19, 55)       # #D11337 ICC red square outline highlight

COL_ICC_BLUE = (8, 157, 255)         # #089DFF ICC active clock bar & active row selection
COL_ICC_BLUE_DARK = (0, 106, 190)
COL_CLK_INACTIVE = (240, 242, 241)   # #F0F2F1 ICC inactive clock bg

COL_OUR_TEAM = (26, 127, 55)         # #1A7F37 rich tournament green (OUR TEAM)
COL_OUR_TINT = (224, 242, 228)
COL_OPP_TEAM = (196, 40, 48)         # #C42830 crisp crimson (OPPONENT TEAM)
COL_OPP_TINT = (246, 226, 227)

COL_TRANSFER_ORANGE = (230, 108, 0)
COL_TARGET_GOLD = (235, 158, 0)
COL_TXT_BLACK = (16, 18, 20)
COL_TXT_DARK = (48, 52, 56)
COL_TXT_MUTED = (104, 110, 116)


# ---------------------------------------------------------------------------
# Classic Windows / ICC Fonts & Vector Pieces
# ---------------------------------------------------------------------------
def load_icc_fonts() -> dict[str, ImageFont.FreeTypeFont]:
    sup = "/System/Library/Fonts/Supplemental"
    sys_f = "/System/Library/Fonts"
    arial = f"{sup}/Arial.ttf"
    arial_b = f"{sup}/Arial Bold.ttf"
    tahoma = f"{sup}/Tahoma.ttf"
    tahoma_b = f"{sup}/Tahoma Bold.ttf"
    verdana_b = f"{sup}/Verdana Bold.ttf"
    courier_b = f"{sup}/Courier New Bold.ttf"
    monaco = f"{sys_f}/Monaco.ttf"

    return {
        "headline": ImageFont.truetype(arial_b if os.path.exists(arial_b) else verdana_b, 48),
        "coord": ImageFont.truetype(arial_b, 23),
        "clock_b": ImageFont.truetype(arial_b, 30),
        "player": ImageFont.truetype(tahoma_b, 16),
        "team_pill": ImageFont.truetype(tahoma_b, 13),
        "match_hdr": ImageFont.truetype(arial_b, 17),
        "lv_hdr": ImageFont.truetype(tahoma_b, 13),
        "lv_row": ImageFont.truetype(tahoma, 14),
        "lv_row_b": ImageFont.truetype(tahoma_b, 14),
        "actions_btn": ImageFont.truetype(arial, 18),
        "pock_cnt": ImageFont.truetype(arial_b, 15),
        "title_bar": ImageFont.truetype(tahoma_b, 14),
        "badge": ImageFont.truetype(tahoma_b, 12),
        "mono_sm": ImageFont.truetype(monaco, 12),
        "mono_md": ImageFont.truetype(courier_b, 15),
        "mono_lg": ImageFont.truetype(courier_b, 20),
        "end_kicker": ImageFont.truetype(tahoma_b, 17),
        "end_hero": ImageFont.truetype(arial_b, 76),
        "end_sub": ImageFont.truetype(courier_b, 34),
    }


def build_icc_piece_sprites() -> dict[tuple[str, int], Image.Image]:
    """Pure white `#FFFFFF` & jet black `#000000` flat 2D BlitzIn vector pieces."""
    raw_hi: dict[str, Image.Image] = {}
    hi_px = 256
    for sym in ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"):
        svg_str = chess.svg.piece(chess.Piece.from_symbol(sym), size=hi_px)
        png_bytes = subprocess.run(
            ["rsvg-convert", "-w", str(hi_px), "-h", str(hi_px), "-f", "png"],
            input=svg_str.encode("utf-8"),
            capture_output=True,
            check=True,
        ).stdout
        raw_hi[sym] = Image.open(io.BytesIO(png_bytes)).convert("RGBA")

    sprites: dict[tuple[str, int], Image.Image] = {}
    for target_px in (68, 44, 78):
        for sym, hi_im in raw_hi.items():
            sprites[(sym, target_px)] = hi_im.resize((target_px, target_px), Image.Resampling.LANCZOS)
    return sprites


# ---------------------------------------------------------------------------
# Win32 / ICC Drawing Primitives
# ---------------------------------------------------------------------------
def draw_win32_box(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    fill: tuple[int, int, int] | None,
    sunken: bool = True,
) -> None:
    if fill is not None:
        draw.rectangle([x0, y0, x1, y1], fill=fill)
    tl = COL_WIN_SHADOW if sunken else COL_WIN_HI
    br = COL_WIN_HI if sunken else COL_WIN_DK
    draw.line([(x0, y0), (x1, y0)], fill=tl, width=1)
    draw.line([(x0, y0), (x0, y1)], fill=tl, width=1)
    draw.line([(x0, y1), (x1, y1)], fill=br, width=1)
    draw.line([(x1, y0), (x1, y1)], fill=br, width=1)
    if not sunken:
        draw.line([(x0 + 1, y1 - 1), (x1 - 1, y1 - 1)], fill=COL_WIN_SHADOW, width=1)
        draw.line([(x1 - 1, y0 + 1), (x1 - 1, y1 - 1)], fill=COL_WIN_SHADOW, width=1)


def parse_board_placement(fen_placement: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for r_idx_from_8, row_str in enumerate(fen_placement.split("/")):
        rank_num = 8 - r_idx_from_8
        file_idx = 0
        for ch in row_str:
            if ch == "~":
                continue
            if ch.isdigit():
                file_idx += int(ch)
            else:
                out[f"{'abcdefgh'[file_idx]}{rank_num}"] = ch
                file_idx += 1
    return out


def square_col_row(sq_name: str, flipped: bool) -> tuple[int, int]:
    file_idx = ord(sq_name[0]) - ord("a")
    rank_idx = int(sq_name[1]) - 1
    if not flipped:
        return file_idx, 7 - rank_idx
    return 7 - file_idx, rank_idx


def square_top_left(board_x: int, board_y: int, sq_name: str, flipped: bool) -> tuple[int, int]:
    col, row = square_col_row(sq_name, flipped)
    return board_x + col * SQ, board_y + row * SQ


def square_center(board_x: int, board_y: int, sq_name: str, flipped: bool) -> tuple[float, float]:
    x0, y0 = square_top_left(board_x, board_y, sq_name, flipped)
    return x0 + SQ * 0.5, y0 + SQ * 0.5


def draw_icc_red_highlight(draw: ImageDraw.ImageDraw, bx: int, by: int, sq_name: str, flipped: bool) -> None:
    sx, sy = square_top_left(bx, by, sq_name, flipped)
    draw.rectangle([sx, sy, sx + SQ - 1, sy + SQ - 1], outline=COL_ICC_RED_HL, width=3)


def fmt_icc_clock(sec: float) -> str:
    m = int(sec) // 60
    s = int(sec) % 60
    tenths = int((sec - int(sec)) * 10)
    return f"{m}:{s:02d}.{tenths}"


def draw_icc_clock(
    draw: ImageDraw.ImageDraw,
    fonts: dict[str, ImageFont.FreeTypeFont],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    sec: float,
    active: bool,
    sit_wait: bool = False,
) -> None:
    if sit_wait:
        bg, fg, border = (255, 148, 20), (255, 255, 255), (175, 88, 0)
    elif active:
        bg, fg, border = COL_ICC_BLUE, (255, 255, 255), COL_ICC_BLUE_DARK
    else:
        bg, fg, border = COL_CLK_INACTIVE, COL_TXT_BLACK, COL_WIN_SHADOW
    draw.rectangle([x0, y0, x1, y1], fill=bg, outline=border, width=1)
    draw.text(((x0 + x1) // 2, (y0 + y1) // 2), fmt_icc_clock(sec),
              font=fonts["clock_b"], fill=fg, anchor="mm")


# ---------------------------------------------------------------------------
# Static 1440x1440 ICC BlitzIn Dual-Board Base Canvas
# ---------------------------------------------------------------------------
def build_static_icc_base(
    fonts: dict[str, ImageFont.FreeTypeFont],
    b1_flipped: bool,
    b2_flipped: bool,
    b1_our_color_label: str,
    b2_our_color_label: str,
    b1_opp_color_label: str,
    b2_opp_color_label: str,
    teammate_bridge_text: str,
) -> Image.Image:
    base = Image.new("RGBA", (W, H), COL_BG_CANVAS + (255,))
    draw = ImageDraw.Draw(base)

    # Top Window Header Strip (`y = 0..80`)
    draw.rectangle([0, 0, W - 1, 80], fill=COL_BG_PANEL)
    draw.line([(0, 80), (W - 1, 80)], fill=COL_WIN_SHADOW, width=1)
    draw.line([(0, 81), (W - 1, 81)], fill=COL_WIN_HI, width=1)

    # 1. Top OPPONENT TEAM Dock (`y = 94..144`, connected across center gap!)
    cy_top = (TOP_BAR_Y0 + TOP_BAR_Y1) // 2
    draw.line([(U1_X1, cy_top), (U2_X0, cy_top)], fill=COL_OPP_TEAM, width=5)
    for b_lbl, ux0, ux1, col_lbl in (
        ("B1", U1_X0, U1_X1, b1_opp_color_label),
        ("B2", U2_X0, U2_X1, b2_opp_color_label),
    ):
        sw_fill = (255, 255, 255) if "White" in col_lbl else (20, 20, 20)
        draw.rectangle([ux0, TOP_BAR_Y0, ux1, TOP_BAR_Y1], fill=COL_OPP_TINT, outline=COL_OPP_TEAM, width=2)
        draw.rectangle([ux0, TOP_BAR_Y0, ux0 + 106, TOP_BAR_Y1], fill=COL_OPP_TEAM)
        draw.text((ux0 + 53, cy_top), "OPPONENT", font=fonts["team_pill"], fill=(255, 255, 255), anchor="mm")
        draw.rectangle([ux0 + 118, cy_top - 9, ux0 + 136, cy_top + 9], fill=sw_fill, outline=(60, 60, 60))
        draw.text((ux0 + 144, cy_top), f"{b_lbl}: Hivemind v3 (2740) · {col_lbl}",
                  font=fonts["player"], fill=COL_TXT_BLACK, anchor="lm")

    # 2. Both Huge 592x592 (`SQ=74`) ICC Sky-Blue & White Boards + Outside Bold Coordinates
    for bx, flipped in ((B1_X, b1_flipped), (B2_X, b2_flipped)):
        draw.rectangle([bx - 1, B1_Y - 1, bx + BOARD_PX, B1_Y + BOARD_PX], outline=COL_BOARD_BORDER, width=1)
        for row in range(8):
            for col in range(8):
                is_dark = (row + col) % 2 == 1
                sq_c = COL_SQ_DARK if is_dark else COL_SQ_LIGHT
                x0 = bx + col * SQ
                y0 = B1_Y + row * SQ
                draw.rectangle([x0, y0, x0 + SQ - 1, y0 + SQ - 1], fill=sq_c)

            rank_str = str(row + 1) if flipped else str(8 - row)
            draw.text((bx - 13, B1_Y + row * SQ + SQ // 2), rank_str,
                      font=fonts["coord"], fill=COL_TXT_BLACK, anchor="mm")

        for col in range(8):
            file_str = "hgfedcba"[col] if flipped else "abcdefgh"[col]
            draw.text((bx + col * SQ + SQ // 2, B1_Y + BOARD_PX + 15), file_str,
                      font=fonts["coord"], fill=COL_TXT_BLACK, anchor="mm")

    # 3. Bottom OUR TEAM Dock (`y = 778..828`, connected across center gap!)
    cy_bot = (BOT_BAR_Y0 + BOT_BAR_Y1) // 2
    draw.line([(U1_X1, cy_bot), (U2_X0, cy_bot)], fill=COL_OUR_TEAM, width=6)
    for b_lbl, ux0, ux1, col_lbl in (
        ("B1", U1_X0, U1_X1, b1_our_color_label),
        ("B2", U2_X0, U2_X1, b2_our_color_label),
    ):
        sw_fill = (255, 255, 255) if "White" in col_lbl else (20, 20, 20)
        draw.rectangle([ux0, BOT_BAR_Y0, ux1, BOT_BAR_Y1], fill=COL_OUR_TINT, outline=COL_OUR_TEAM, width=2)
        draw.rectangle([ux0, BOT_BAR_Y0, ux0 + 110, BOT_BAR_Y1], fill=COL_OUR_TEAM)
        draw.text((ux0 + 55, cy_bot), "OUR TEAM", font=fonts["team_pill"], fill=(255, 255, 255), anchor="mm")
        draw.rectangle([ux0 + 122, cy_bot - 9, ux0 + 140, cy_bot + 9], fill=sw_fill, outline=(60, 60, 60))
        draw.text((ux0 + 148, cy_bot), f"{b_lbl}: Talisman (GM) · {col_lbl}",
                  font=fonts["player"], fill=COL_TXT_BLACK, anchor="lm")

    # 4. Mid-Bottom Win32 Split Console (`y = 842..1096`):
    #    Left = Win32 3-Column Move Sheet Frame (`22..826`), Right = Match Info & `Actions` (`838..1418`)
    draw_win32_box(draw, LV_PANEL_X0, CONSOLE_Y0, LV_PANEL_X1, CONSOLE_Y1, fill=COL_BG_PANEL, sunken=False)
    draw_win32_box(draw, INFO_PANEL_X0, CONSOLE_Y0, INFO_PANEL_X1, CONSOLE_Y1, fill=COL_BG_PANEL, sunken=False)

    draw.text((INFO_PANEL_X0 + 16, CONSOLE_Y0 + 22),
              "2 0 r Bughouse   (ICC Rated Team Match)",
              font=fonts["match_hdr"], fill=COL_TXT_BLACK, anchor="lm")
    # Classic mini Win32 horizontal scrollbar (`< ... >`)
    sb_y0, sb_y1 = CONSOLE_Y0 + 40, CONSOLE_Y0 + 58
    draw_win32_box(draw, INFO_PANEL_X0 + 14, sb_y0, INFO_PANEL_X1 - 14, sb_y1, fill=(246, 246, 246), sunken=True)
    draw_win32_box(draw, INFO_PANEL_X0 + 15, sb_y0 + 1, INFO_PANEL_X0 + 33, sb_y1 - 1, fill=COL_BG_PANEL, sunken=False)
    draw_win32_box(draw, INFO_PANEL_X1 - 33, sb_y0 + 1, INFO_PANEL_X1 - 15, sb_y1 - 1, fill=COL_BG_PANEL, sunken=False)
    draw.text((INFO_PANEL_X0 + 24, (sb_y0 + sb_y1) // 2), "<", font=fonts["badge"], fill=COL_TXT_BLACK, anchor="mm")
    draw.text((INFO_PANEL_X1 - 24, (sb_y0 + sb_y1) // 2), ">", font=fonts["badge"], fill=COL_TXT_BLACK, anchor="mm")

    # Teammate partnership banner inside right info box (`y = CONSOLE_Y0 + 68 .. + 104`)
    tb_y0, tb_y1 = CONSOLE_Y0 + 68, CONSOLE_Y0 + 104
    draw.rectangle([INFO_PANEL_X0 + 14, tb_y0, INFO_PANEL_X1 - 14, tb_y1],
                   fill=COL_OUR_TINT, outline=COL_OUR_TEAM, width=2)
    draw.text(((INFO_PANEL_X0 + INFO_PANEL_X1) // 2, (tb_y0 + tb_y1) // 2),
              teammate_bridge_text, font=fonts["team_pill"], fill=COL_OUR_TEAM, anchor="mm")

    # Classic raised Win32 `Actions` Button (`y = CONSOLE_Y0 + 116 .. + 166`)
    act_x0, act_y0 = INFO_PANEL_X0 + 14, CONSOLE_Y0 + 116
    act_x1, act_y1 = INFO_PANEL_X0 + 128, CONSOLE_Y0 + 166
    draw_win32_box(draw, act_x0, act_y0, act_x1, act_y1, fill=(236, 238, 236), sunken=False)
    draw.text(((act_x0 + act_x1) // 2, (act_y0 + act_y1) // 2), "Actions",
              font=fonts["actions_btn"], fill=COL_TXT_BLACK, anchor="mm")

    # 5. Bottom Win32 Engine Joint Win-Probability & Jagged Eval Graph Panel (`y = 1108..1418`)
    draw_win32_box(draw, PANEL_X0, PANEL_Y0, PANEL_X1, PANEL_Y1, fill=COL_BG_PANEL, sunken=False)
    draw.rectangle([PANEL_X0 + 3, PANEL_Y0 + 3, PANEL_X1 - 3, PANEL_Y0 + 28], fill=(10, 96, 180))
    draw.text((PANEL_X0 + 12, PANEL_Y0 + 15),
              "ICC ENGINE EVAL GRAPH  //  OUR TEAM JOINT WIN PROBABILITY  (Talisman v9 · RealJointTree)",
              font=fonts["title_bar"], fill=(255, 255, 255), anchor="lm")

    return base


# ---------------------------------------------------------------------------
# Vertical ICC BlitzIn Pocket Strip (Between Board 1 & Board 2)
# ---------------------------------------------------------------------------
def draw_icc_vertical_pocket_column(
    frame: Image.Image,
    draw: ImageDraw.ImageDraw,
    sprites: dict[tuple[str, int], Image.Image],
    fonts: dict[str, ImageFont.FreeTypeFont],
    x0: int,
    w: int,
    opp_pieces: list[str],
    our_pieces: list[str],
    board_num: int,
    flash_our_piece: str | None = None,
) -> tuple[float, float]:
    y_top = B1_Y
    y_mid = B1_Y + BOARD_PX // 2
    y_bot = B1_Y + BOARD_PX

    draw.rectangle([x0, y_top, x0 + w, y_mid - 6], fill=(244, 236, 236), outline=COL_OPP_TEAM, width=1)
    draw.rectangle([x0, y_top, x0 + w, y_top + 20], fill=COL_OPP_TEAM)
    draw.text((x0 + w // 2, y_top + 10), f"OPP B{board_num}", font=fonts["badge"], fill=(255, 255, 255), anchor="mm")

    draw.rectangle([x0, y_mid + 6, x0 + w, y_bot], fill=(232, 244, 234), outline=COL_OUR_TEAM, width=2)
    draw.rectangle([x0, y_bot - 20, x0 + w, y_bot], fill=COL_OUR_TEAM)
    draw.text((x0 + w // 2, y_bot - 10), f"OUR B{board_num}", font=fonts["badge"], fill=(255, 255, 255), anchor="mm")

    order = ["Q", "R", "B", "N", "P", "q", "r", "b", "n", "p"]
    cell_px = 48
    icon_px = 44
    cx_col = x0 + (w - cell_px) // 2

    opp_counts = Counter(opp_pieces)
    opp_uniq = [s for s in order if opp_counts[s] > 0]
    for idx, sym in enumerate(opp_uniq[:4]):
        cy0 = y_top + 26 + idx * (cell_px + 6)
        draw.rectangle([cx_col, cy0, cx_col + cell_px, cy0 + cell_px],
                       fill=(232, 234, 231), outline=COL_WIN_SHADOW, width=1)
        frame.alpha_composite(sprites[(sym, icon_px)], dest=(cx_col + 2, cy0 + 2))
        cnt = opp_counts[sym]
        if cnt >= 2:
            draw.rectangle([cx_col + cell_px - 17, cy0 + 1, cx_col + cell_px - 1, cy0 + 18], fill=(15, 15, 15))
            draw.text((cx_col + cell_px - 9, cy0 + 10), str(cnt), font=fonts["pock_cnt"],
                      fill=(255, 255, 255), anchor="mm")

    our_counts = Counter(our_pieces)
    our_uniq = [s for s in order if our_counts[s] > 0]
    slot0_y0 = y_bot - 26 - cell_px
    primary_slot_center = (cx_col + cell_px * 0.5, slot0_y0 + cell_px * 0.5)

    n_slots = max(2, len(our_uniq))
    for idx in range(min(4, n_slots)):
        cy0 = y_bot - 26 - cell_px - idx * (cell_px + 6)
        sym = our_uniq[idx] if idx < len(our_uniq) else None
        is_flash = (sym is not None and flash_our_piece is not None and sym.lower() == flash_our_piece.lower()) or (
            idx == 0 and flash_our_piece == "*"
        )
        if is_flash:
            bg_c, bd_c, bd_w = (255, 238, 150), COL_ICC_RED_HL, 3
        elif sym is not None:
            bg_c, bd_c, bd_w = (255, 255, 255), COL_OUR_TEAM, 2
        else:
            bg_c, bd_c, bd_w = (224, 232, 225), (175, 190, 178), 1
        draw.rectangle([cx_col, cy0, cx_col + cell_px, cy0 + cell_px], fill=bg_c, outline=bd_c, width=bd_w)
        if sym is not None:
            frame.alpha_composite(sprites[(sym, icon_px)], dest=(cx_col + 2, cy0 + 2))
            cnt = our_counts[sym]
            if cnt >= 2:
                draw.rectangle([cx_col + cell_px - 17, cy0 + 1, cx_col + cell_px - 1, cy0 + 18], fill=(15, 15, 15))
                draw.text((cx_col + cell_px - 9, cy0 + 10), str(cnt), font=fonts["pock_cnt"],
                          fill=(255, 255, 255), anchor="mm")
            if is_flash:
                primary_slot_center = (cx_col + cell_px * 0.5, cy0 + cell_px * 0.5)

    return primary_slot_center


# ---------------------------------------------------------------------------
# Classic Win32 3-Column Move ListView (`# | Board | Move / Joint PV`)
# ---------------------------------------------------------------------------
def draw_icc_win32_movesheet(
    draw: ImageDraw.ImageDraw,
    fonts: dict[str, ImageFont.FreeTypeFont],
    rows: list[tuple[str, str, str, bool]],
    active_idx: int,
) -> None:
    lx0, ly0, lx1, ly1 = LV_PANEL_X0 + 10, CONSOLE_Y0 + 10, LV_PANEL_X1 - 10, CONSOLE_Y1 - 10
    draw_win32_box(draw, lx0, ly0, lx1, ly1, fill=COL_BG_WHITE, sunken=True)

    sb_w = 18
    tbl_x1 = lx1 - sb_w
    col1_x = lx0 + 68
    col2_x = lx0 + 186

    hdr_y1 = ly0 + 25
    for cx0, cx1, h_txt in (
        (lx0 + 1, col1_x, "Ply #"),
        (col1_x + 1, col2_x, "Seat / Board"),
        (col2_x + 1, tbl_x1, "Move  //  Engine Joint Search Log"),
    ):
        draw_win32_box(draw, cx0, ly0 + 1, cx1, hdr_y1, fill=COL_BG_PANEL, sunken=False)
        draw.text((cx0 + 8, (ly0 + 1 + hdr_y1) // 2), h_txt, font=fonts["lv_hdr"], fill=COL_TXT_BLACK, anchor="lm")

    row_h = 25
    max_vis = (ly1 - hdr_y1 - 2) // row_h  # 8 visible rows
    start_r = max(0, len(rows) - max_vis)
    vis_rows = rows[start_r:]
    vis_active = active_idx - start_r

    for r_i in range(max_vis):
        ry0 = hdr_y1 + 1 + r_i * row_h
        ry1 = ry0 + row_h
        draw.line([(lx0 + 1, ry1), (tbl_x1, ry1)], fill=COL_GRID_LINE, width=1)
        draw.line([(col1_x, ry0), (col1_x, ry1)], fill=COL_GRID_LINE, width=1)
        draw.line([(col2_x, ry0), (col2_x, ry1)], fill=COL_GRID_LINE, width=1)

        if r_i < len(vis_rows):
            ply_s, brd_s, mv_s, is_our = vis_rows[r_i]
            is_sel = (r_i == vis_active)
            if is_sel:
                draw.rectangle([lx0 + 2, ry0 + 1, tbl_x1 - 1, ry1 - 1], fill=COL_ICC_BLUE)
                fg = (255, 255, 255)
            else:
                fg = COL_OUR_TEAM if is_our else COL_TXT_BLACK
            fnt = fonts["lv_row_b"] if (is_sel or is_our) else fonts["lv_row"]
            cy = (ry0 + ry1) // 2
            draw.text((lx0 + 10, cy), ply_s, font=fonts["lv_row"],
                      fill=(255, 255, 255) if is_sel else COL_TXT_MUTED, anchor="lm")
            draw.text((col1_x + 9, cy), brd_s, font=fnt, fill=fg, anchor="lm")
            draw.text((col2_x + 10, cy), mv_s, font=fnt, fill=fg, anchor="lm")

    # Classic Win32 Vertical Scrollbar
    sx0, sx1 = tbl_x1 + 1, lx1 - 1
    draw.rectangle([sx0, ly0 + 1, sx1, ly1 - 1], fill=(242, 242, 242))
    draw_win32_box(draw, sx0, ly0 + 1, sx1, ly0 + 18, fill=COL_BG_PANEL, sunken=False)
    draw_win32_box(draw, sx0, ly1 - 18, sx1, ly1 - 1, fill=COL_BG_PANEL, sunken=False)
    draw.text(((sx0 + sx1) // 2, ly0 + 9), "^", font=fonts["badge"], fill=COL_TXT_BLACK, anchor="mm")
    draw.text(((sx0 + sx1) // 2, ly1 - 10), "v", font=fonts["badge"], fill=COL_TXT_BLACK, anchor="mm")
    draw_win32_box(draw, sx0, ly0 + 52, sx1, ly1 - 36, fill=COL_BG_PANEL, sunken=False)


# ---------------------------------------------------------------------------
# Right Console Readout Boxes (beside & below `Actions` button)
# ---------------------------------------------------------------------------
def draw_icc_console_status(
    draw: ImageDraw.ImageDraw,
    fonts: dict[str, ImageFont.FreeTypeFont],
    danger_text: str,
    danger_highlight: bool,
    status_text: str,
    status_color: tuple[int, int, int],
    spiked: bool,
) -> None:
    rx0, ry0 = INFO_PANEL_X0 + 140, CONSOLE_Y0 + 116
    rx1, ry1 = INFO_PANEL_X1 - 14, CONSOLE_Y0 + 166
    draw_win32_box(draw, rx0, ry0, rx1, ry1, fill=COL_BG_WHITE, sunken=True)
    draw.text(((rx0 + rx1) // 2, (ry0 + ry1) // 2), danger_text,
              font=fonts["lv_row_b"], fill=COL_ICC_RED_HL if danger_highlight else COL_TXT_DARK, anchor="mm")

    sx0, sy0 = INFO_PANEL_X0 + 14, CONSOLE_Y0 + 178
    sx1, sy1 = INFO_PANEL_X1 - 14, CONSOLE_Y1 - 12
    draw_win32_box(draw, sx0, sy0, sx1, sy1, fill=COL_OUR_TINT if spiked else COL_BG_WHITE, sunken=True)
    draw.text(((sx0 + sx1) // 2, (sy0 + sy1) // 2), status_text,
              font=fonts["lv_row_b"], fill=status_color, anchor="mm")


# ---------------------------------------------------------------------------
# Bottom Win32 Segmented Joint Win-% Bar + Jagged 2006 Eval Graph
# ---------------------------------------------------------------------------
def draw_icc_eval_panel(
    frame: Image.Image,
    draw: ImageDraw.ImageDraw,
    fonts: dict[str, ImageFont.FreeTypeFont],
    t: float,
    win_pct: float,
    graph_points: list[tuple[int, str, float, float]],
    active_pts: list[tuple[int, str, float, float]],
    spike_slot: int,
    spike_time: float,
    mate_time: float,
    spike_callout: str,
    mate_label_fn=None,
) -> None:
    is_spiked = t >= spike_time
    is_mated = t >= mate_time
    just_spiked = spike_time <= t < spike_time + 0.35

    bx0, bx1 = PANEL_X0 + 14, PANEL_X1 - 264
    by0, by1 = PANEL_Y0 + 36, PANEL_Y0 + 70
    draw_win32_box(draw, bx0, by0, bx1, by1, fill=COL_BG_WHITE, sunken=True)

    inner_w = (bx1 - bx0) - 4
    fill_w = int(round(inner_w * (win_pct / 100.0)))

    n_segs = 48
    seg_step = inner_w / float(n_segs)
    lit_col = COL_OUR_TEAM if is_spiked else COL_ICC_BLUE
    if just_spiked:
        lit_col = (40, 185, 75)
    for s_i in range(n_segs):
        sx_a = int(round(bx0 + 2 + s_i * seg_step))
        sx_b = int(round(bx0 + 2 + (s_i + 1) * seg_step)) - 2
        if sx_a - (bx0 + 2) < fill_w:
            draw.rectangle([sx_a, by0 + 3, min(sx_b, bx0 + 2 + fill_w), by1 - 3], fill=lit_col)

    for pct_tick, w_tick in ((25, 1), (50, 2), (75, 1)):
        tx = int(round(bx0 + 2 + inner_w * (pct_tick / 100.0)))
        tc = (40, 44, 48) if pct_tick == 50 else (180, 186, 192)
        draw.line([(tx, by0 + 1), (tx, by1 - 1)], fill=tc, width=w_tick)

    rx0, rx1 = bx1 + 12, PANEL_X1 - 14
    draw_win32_box(draw, rx0, by0, rx1, by1, fill=COL_BG_WHITE, sunken=True)
    if is_mated:
        r_txt, r_col = "100.0% [#MATE]", COL_ICC_RED_HL
    elif is_spiked:
        m_tag = mate_label_fn(t) if mate_label_fn else "+M1"
        r_txt, r_col = f"{win_pct:5.1f}%  [{m_tag}]", COL_OUR_TEAM
    else:
        r_txt, r_col = f"WIN: {win_pct:5.1f}%", COL_TXT_BLACK
    draw.text(((rx0 + rx1) // 2, (by0 + by1) // 2), r_txt, font=fonts["mono_lg"], fill=r_col, anchor="mm")

    gx0, gx1 = PANEL_X0 + 60, PANEL_X1 - 14
    gy0, gy1 = PANEL_Y0 + 80, PANEL_Y1 - 28
    draw_win32_box(draw, gx0, gy0, gx1, gy1, fill=COL_BG_WHITE, sunken=True)

    gw = (gx1 - gx0) - 56
    gh = (gy1 - gy0) - 18
    px_origin = gx0 + 18
    py_bottom = gy1 - 9
    max_slot = float(len(graph_points) - 1)

    def pt_xy(slot_idx: int, wp_val: float) -> tuple[int, int]:
        x = int(round(px_origin + (slot_idx / max_slot) * gw))
        y = int(round(py_bottom - (wp_val / 100.0) * gh))
        return x, y

    for y_pct in (0, 25, 50, 75, 100):
        _, yy = pt_xy(0, float(y_pct))
        is_mid = y_pct == 50
        g_col = (130, 138, 146) if is_mid else (216, 222, 228)
        for xx in range(gx0 + 2, gx1 - 2, 6 if is_mid else 8):
            draw.line([(xx, yy), (min(gx1 - 2, xx + 3), yy)], fill=g_col, width=1)
        if y_pct in (0, 50, 100):
            draw.text((gx0 - 6, yy), f"{y_pct}%", font=fonts["mono_sm"], fill=COL_TXT_DARK, anchor="rm")

    for slot_i, lbl, _, unlock_t in graph_points:
        xx, _ = pt_xy(slot_i, 0.0)
        draw.line([(xx, gy0 + 2), (xx, gy1 - 2)], fill=(232, 236, 240), width=1)
        lbl_col = COL_OUR_TEAM if (slot_i == spike_slot and is_spiked) else (
            COL_TXT_BLACK if unlock_t <= t else (155, 160, 166)
        )
        draw.text((xx, gy1 + 6), lbl, font=fonts["badge"], fill=lbl_col, anchor="mt")

    if len(active_pts) >= 2:
        poly_overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pd = ImageDraw.Draw(poly_overlay)

        coords: list[tuple[int, int]] = []
        for idx_p, (s_i, _, wp_v, _) in enumerate(active_pts):
            x_cur, y_cur = pt_xy(s_i, wp_v)
            if s_i == spike_slot and idx_p > 0:
                _, y_prev = coords[-1]
                coords.append((x_cur, y_prev))
            coords.append((x_cur, y_cur))

        last_slot = active_pts[-1][0]
        if last_slot < int(max_slot):
            next_t = graph_points[last_slot + 1][3]
            prev_t = max(0.0, active_pts[-1][3])
            if next_t > prev_t and t > prev_t:
                frac = max(0.0, min(1.0, (t - prev_t) / (next_t - prev_t)))
                x_next, _ = pt_xy(last_slot + 1, active_pts[-1][2])
                x_tail = int(round(coords[-1][0] + (x_next - coords[-1][0]) * frac))
                coords.append((x_tail, coords[-1][1]))

        fill_poly = [(coords[0][0], py_bottom)] + coords + [(coords[-1][0], py_bottom)]
        fill_rgba = (26, 127, 55, 48) if is_spiked else (8, 157, 255, 44)
        pd.polygon(fill_poly, fill=fill_rgba)
        frame.alpha_composite(poly_overlay)

        for i in range(len(coords) - 1):
            p_a, p_b = coords[i], coords[i + 1]
            is_cliff = is_spiked and p_a[0] == p_b[0] and abs(p_a[1] - p_b[1]) > 30
            seg_c = COL_OUR_TEAM if (is_cliff or (is_spiked and p_a[1] <= pt_xy(0, 95.0)[1])) else COL_ICC_BLUE_DARK
            draw.line([p_a, p_b], fill=seg_c, width=3 if is_cliff else 2)

        for s_i, _, wp_v, _ in active_pts:
            vx, vy = pt_xy(s_i, wp_v)
            vc = COL_ICC_RED_HL if s_i == int(max_slot) else (COL_OUR_TEAM if s_i >= spike_slot else COL_ICC_BLUE_DARK)
            draw.rectangle([vx - 3, vy - 3, vx + 3, vy + 3], fill=vc, outline=(255, 255, 255))

        if is_spiked:
            sx_sp, sy_sp = pt_xy(spike_slot, 99.9)
            tag_x0, tag_y0 = sx_sp - 224, sy_sp + 7
            draw.rectangle([tag_x0, tag_y0, sx_sp - 8, tag_y0 + 24],
                           fill=COL_OUR_TINT, outline=COL_OUR_TEAM, width=2)
            draw.text(((tag_x0 + sx_sp - 8) // 2, tag_y0 + 12),
                      spike_callout, font=fonts["mono_sm"], fill=COL_OUR_TEAM, anchor="mm")


# ---------------------------------------------------------------------------
# Frame-Accurate Chess Sound-Effects Audio Mixer (`Move`, `Capture`, `PocketTick`, `Notify`)
# ---------------------------------------------------------------------------
def _decode_pcm16(path: Path, rate: int = 44100, atempo_or_asetrate: str | None = None) -> array.array:
    cmd = ["ffmpeg", "-loglevel", "error", "-i", str(path)]
    if atempo_or_asetrate:
        cmd += ["-af", atempo_or_asetrate]
    cmd += ["-f", "s16le", "-ac", "1", "-ar", str(rate), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return array.array("h", raw)


def mux_chess_sfx_into_mp4(
    silent_mp4: str,
    out_mp4: str,
    duration_s: float,
    events: list[tuple[float, str, float]],
) -> None:
    rate = 44100
    sounds = {
        "move": _decode_pcm16(SFX_DIR / "Move.mp3", rate),
        "capture": _decode_pcm16(SFX_DIR / "Capture.mp3", rate),
        "pocket": _decode_pcm16(SFX_DIR / "Move.mp3", rate, "asetrate=44100*1.38,aresample=44100"),
        "check": _decode_pcm16(SFX_DIR / "Capture.mp3", rate, "asetrate=44100*1.22,aresample=44100"),
        "notify": _decode_pcm16(SFX_DIR / "GenericNotify.mp3", rate),
    }

    total_samples = int((duration_s + 0.5) * rate)
    mix = [0.0] * total_samples

    for ts, kind, gain in events:
        buf = sounds[kind]
        s0 = max(0, int(round(ts * rate)))
        for j, val in enumerate(buf):
            idx = s0 + j
            if idx >= total_samples:
                break
            mix[idx] += val * gain

    stereo_pcm = array.array("h")
    for sample in mix[: int(round(duration_s * rate))]:
        clamped = int(max(-32000.0, min(32000.0, sample)))
        stereo_pcm.append(clamped)
        stereo_pcm.append(clamped)

    tmp_out = out_mp4 + ".mux.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", silent_mp4,
            "-f", "s16le", "-ar", str(rate), "-ac", "2", "-i", "-",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            tmp_out,
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    proc.stdin.write(stereo_pcm.tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        raise RuntimeError(f"Audio mux failed: {err.decode('utf-8', errors='replace')}")
    os.replace(tmp_out, out_mp4)
