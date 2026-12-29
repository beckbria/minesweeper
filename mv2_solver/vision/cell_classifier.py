"""Relative-luminance cell state and glyph classifier."""

from __future__ import annotations

from PIL import Image

from mv2_solver.models import Board, Cell, CellState, GridGeometry, RuleId
from mv2_solver.vision.glyphs import recognize_board_glyph, segment_text_line


def _classify_cell(
    rgb_im: Image.Image,
    grid: GridGeometry,
    r: int,
    c: int,
    has_coloring: bool,
    rules: list[RuleId],
) -> Cell:
    rect = grid.cell_rect(r, c)
    pad_x = max(2, int(rect.w * 0.11))
    pad_y = max(2, int(rect.h * 0.11))
    crop_rgb = rgb_im.crop(
        (rect.x + pad_x, rect.y + pad_y, rect.x + rect.w - pad_x, rect.y + rect.h - pad_y)
    )
    cw, ch = crop_rgb.size
    if cw <= 2 or ch <= 2:
        return Cell(row=r, col=c, state=CellState.UNKNOWN)

    raw_rgb = crop_rgb.tobytes()
    crop_l = crop_rgb.convert("L")
    raw_l = crop_l.tobytes()
    total_px = cw * ch

    # Estimate local background luminance from 2px perimeter ring of inset crop
    ring: list[int] = []
    for x in range(cw):
        ring.append(raw_l[x])
        ring.append(raw_l[(ch - 1) * cw + x])
    for y in range(ch):
        ring.append(raw_l[y * cw])
        ring.append(raw_l[y * cw + cw - 1])
    ring.sort()
    bg_lum = ring[len(ring) // 2]
    colored = has_coloring and (45 <= bg_lum <= 108)

    # Check yellow flag pixels
    yellow_px = 0
    for i in range(0, len(raw_rgb), 3):
        rv, gv, bv = raw_rgb[i], raw_rgb[i + 1], raw_rgb[i + 2]
        if rv > 160 and gv > 160 and bv < 70:
            yellow_px += 1
    if yellow_px > total_px * 0.005:
        return Cell(row=r, col=c, state=CellState.FLAG, colored=colored)

    # Build foreground mask relative to local background luminance
    fg_thresh = bg_lum + 35
    fg_bytes = bytearray(total_px)
    fg_count = 0
    peak_lum = 0
    min_x, min_y, max_x, max_y = cw, ch, -1, -1
    denom = max(1, 255 - bg_lum)
    for y in range(ch):
        roff = y * cw
        for x in range(cw):
            v = raw_l[roff + x]
            if v > fg_thresh:
                fg_count += 1
                if v > peak_lum:
                    peak_lum = v
                fg_bytes[roff + x] = min(255, int((v - bg_lum) * 255 / denom))
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y

    if fg_count < total_px * 0.004 or max_x < min_x:
        return Cell(row=r, col=c, state=CellState.UNREVEALED, colored=colored)

    dimmed = peak_lum < 190
    fg_full = Image.frombytes("L", (cw, ch), bytes(fg_bytes))
    fg_tight = fg_full.crop((min_x, min_y, max_x + 1, max_y + 1))

    # Detect multi-component clues (e.g. 2X two-digit pair) with strict safety guard
    is_2x = RuleId.R2X in rules
    if is_2x:
        # Check '?' first (it has two vertically stacked components that segment_text_line may see as 1)
        ch_q, score_q = recognize_board_glyph(fg_tight)
        if ch_q == "?" and score_q > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.HIDDEN_CLUE,
                raw_text="?",
                colored=colored,
                dimmed=dimmed,
            )
        for split_th in (80, 110, 135):
            boxes = segment_text_line(fg_tight, thresh=80, do_strip=False, split_thresh=split_th)
            if len(boxes) == 2:
                d1, s1 = recognize_board_glyph(fg_tight.crop(boxes[0]))
                d2, s2 = recognize_board_glyph(fg_tight.crop(boxes[1]))
                if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_pair=(int(d1), int(d2)),
                        raw_text=f"{d1}{d2}",
                        colored=colored,
                        dimmed=dimmed,
                    )
        # Never silently fall back to single-digit CLUE on a 2X board
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=ch_q,
            colored=colored,
            dimmed=dimmed,
        )

    ch_pred, score = recognize_board_glyph(fg_tight)
    if ch_pred == "?" and score > 0.35:
        return Cell(
            row=r,
            col=c,
            state=CellState.HIDDEN_CLUE,
            raw_text="?",
            colored=colored,
            dimmed=dimmed,
        )
    if ch_pred.isdigit() and score > 0.35:
        return Cell(
            row=r,
            col=c,
            state=CellState.CLUE,
            clue_value=int(ch_pred),
            raw_text=ch_pred,
            colored=colored,
            dimmed=dimmed,
        )

    return Cell(
        row=r,
        col=c,
        state=CellState.UNKNOWN,
        raw_text=ch_pred,
        colored=colored,
        dimmed=dimmed,
    )


def classify_board(
    im: Image.Image,
    grid: GridGeometry,
    has_coloring: bool = False,
    rules: list[RuleId] | None = None,
) -> Board:
    """Classify every cell of a detected board grid."""
    rgb = im.convert("RGB")
    active_rules = rules or []
    cells: list[list[Cell]] = []
    colored_count = 0
    for r in range(grid.rows):
        row_cells: list[Cell] = []
        for c in range(grid.cols):
            cell = _classify_cell(rgb, grid, r, c, has_coloring=has_coloring, rules=active_rules)
            if cell.colored:
                colored_count += 1
            row_cells.append(cell)
        cells.append(row_cells)
    is_checker = has_coloring or (colored_count >= (grid.rows * grid.cols) // 4)
    return Board(
        rows=grid.rows,
        cols=grid.cols,
        cells=cells,
        geometry=grid,
        is_checkerboard=is_checker,
    )
