"""Relative-luminance cell state and glyph classifier."""

from __future__ import annotations

import re

from PIL import Image

from mv2_solver.models import Board, Cell, CellState, GridGeometry, RuleId
from mv2_solver.vision.glyphs import (
    recognize_board_glyph,
    recognize_board_letter,
    segment_text_line,
)

_RADICAL_RE = re.compile(r"^(\d*)√(\d+)$")


def _achievable_product_squares(rows: int, cols: int) -> set[int]:
    """Return all exact integer squared products `d1^2 * d2^2` achievable on rows x cols."""
    sq_set = {
        dr * dr + dc * dc
        for dr in range(rows)
        for dc in range(cols)
        if dr > 0 or dc > 0
    }
    sq_list = sorted(sq_set)
    out: set[int] = set()
    for i, a in enumerate(sq_list):
        for b in sq_list[i:]:
            out.add(a * b)
    return out


def _classify_cell(
    rgb_im: Image.Image,
    grid: GridGeometry,
    r: int,
    c: int,
    has_coloring: bool,
    rules: list[RuleId],
    valid_product_sqs: set[int] | None = None,
    max_letters: int = 8,
) -> Cell:
    rect = grid.cell_rect(r, c)
    is_2p = RuleId.R2P in rules
    is_2l = RuleId.R2L in rules
    if is_2p:
        pad_x = max(2, int(rect.w * 0.04))
        pad_y = max(2, int(rect.h * 0.08))
    elif is_2l:
        pad_x = max(2, int(rect.w * 0.06))
        pad_y = max(2, int(rect.h * 0.06))
    else:
        pad_x = max(2, int(rect.w * 0.11))
        pad_y = max(2, int(rect.h * 0.11))
    # At lower resolutions (e.g. 1280x720), small fractional padding can touch the
    # anti-aliased grid border line; ensure at least 3px inset when cell is wide enough.
    if (is_2p or is_2l) and rect.w >= 40:
        pad_x = max(pad_x, 3)
        pad_y = max(pad_y, 3)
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

    # Rule [2P] Product: exact integer / radical parsing with achievability safety guard
    if is_2p:
        ch_q, score_q = recognize_board_glyph(fg_tight, allow_radical=False, allow_question=True)
        if ch_q == "?" and score_q > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.HIDDEN_CLUE,
                raw_text="?",
                colored=colored,
                dimmed=dimmed,
            )
        # Strip any residual edge border line pixels before segmenting
        achievable = valid_product_sqs if valid_product_sqs is not None else _achievable_product_squares(grid.rows, grid.cols)
        parsed_text = ""
        parsed_psq: int | None = None
        for split_th in (65, 95, 120, 145):
            boxes = segment_text_line(fg_tight, thresh=55, do_strip=False, split_thresh=split_th)
            if not (1 <= len(boxes) <= 4):
                continue
            chars: list[str] = []
            ok_boxes = True
            for box in boxes:
                ch_b, sc_b = recognize_board_glyph(
                    fg_tight.crop(box), allow_radical=True, allow_question=False
                )
                if not ch_b or sc_b <= 0.32:
                    ok_boxes = False
                    break
                chars.append(ch_b)
            if not ok_boxes:
                continue
            s = "".join(chars)
            psq: int | None = None
            if s.isdigit():
                a = int(s)
                if a >= 1:
                    psq = a * a
            else:
                m = _RADICAL_RE.match(s)
                if m:
                    a = int(m.group(1)) if m.group(1) else 1
                    b = int(m.group(2))
                    if a >= 1 and b >= 2:
                        psq = a * a * b
            if psq is not None and psq in achievable:
                parsed_text = s
                parsed_psq = psq
                break

        if parsed_psq is not None:
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                product_sq=parsed_psq,
                raw_text=parsed_text,
                colored=colored,
                dimmed=dimmed,
            )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=parsed_text or ch_q,
            colored=colored,
            dimmed=dimmed,
        )

    # Rule [2E] Encrypted: single uppercase letter clue or '?'
    if RuleId.R2E in rules:
        ch_q, score_q = recognize_board_glyph(fg_tight, allow_radical=False, allow_question=True)
        if ch_q == "?" and score_q > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.HIDDEN_CLUE,
                raw_text="?",
                colored=colored,
                dimmed=dimmed,
            )
        ch_l, score_l = recognize_board_letter(fg_tight, max_letters=max_letters)
        if ch_l and score_l > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                clue_letter=ch_l,
                raw_text=ch_l,
                colored=colored,
                dimmed=dimmed,
            )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=ch_l,
            colored=colored,
            dimmed=dimmed,
        )

    # Rule [2L] Liar: digit clue with optional upper-right `±` superscript
    if is_2l:
        ch_q, score_q = recognize_board_glyph(fg_tight, allow_radical=False, allow_question=True)
        if ch_q == "?" and score_q > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.HIDDEN_CLUE,
                raw_text="?",
                colored=colored,
                dimmed=dimmed,
            )
        for split_th in (70, 95, 120):
            boxes = segment_text_line(fg_tight, thresh=60, do_strip=False, split_thresh=split_th)
            if len(boxes) == 2:
                b0, b1 = boxes[0], boxes[1]
                b0_h = b0[3] - b0[1]
                b1_h = b1[3] - b1[1]
                if b1_h <= b0_h * 0.58 and b1[3] <= b0[1] + b0_h * 0.50:
                    d_ch, d_sc = recognize_board_glyph(fg_tight.crop(b0), allow_question=False)
                    if d_ch.isdigit() and d_sc > 0.35:
                        return Cell(
                            row=r,
                            col=c,
                            state=CellState.CLUE,
                            clue_value=int(d_ch),
                            raw_text=f"{d_ch}±",
                            colored=colored,
                            dimmed=dimmed,
                            liar_marked=True,
                        )
        ch_d, score_d = recognize_board_glyph(fg_tight, allow_question=False)
        if ch_d.isdigit() and score_d > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                clue_value=int(ch_d),
                raw_text=ch_d,
                colored=colored,
                dimmed=dimmed,
                liar_marked=False,
            )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=ch_d,
            colored=colored,
            dimmed=dimmed,
        )

    # Rule [2A] Area: support multi-digit clues >= 10
    if RuleId.R2A in rules:
        ch_q, score_q = recognize_board_glyph(fg_tight, allow_radical=False, allow_question=True)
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
                d1, s1 = recognize_board_glyph(fg_tight.crop(boxes[0]), allow_question=False)
                d2, s2 = recognize_board_glyph(fg_tight.crop(boxes[1]), allow_question=False)
                if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=int(d1 + d2),
                        raw_text=f"{d1}{d2}",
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
    max_letters: int | None = None,
) -> Board:
    """Classify every cell of a detected board grid."""
    rgb = im.convert("RGB")
    active_rules = rules or []
    valid_psqs = (
        _achievable_product_squares(grid.rows, grid.cols)
        if RuleId.R2P in active_rules
        else None
    )
    letter_limit = max_letters if max_letters is not None else max(grid.rows, grid.cols)
    cells: list[list[Cell]] = []
    colored_count = 0
    for r in range(grid.rows):
        row_cells: list[Cell] = []
        for c in range(grid.cols):
            cell = _classify_cell(
                rgb,
                grid,
                r,
                c,
                has_coloring=has_coloring,
                rules=active_rules,
                valid_product_sqs=valid_psqs,
                max_letters=letter_limit,
            )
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


def classify_secondary_board(
    im: Image.Image,
    grid: GridGeometry,
    rules: list[RuleId] | None = None,
) -> Board:
    """Classify every cell of a secondary tracking board ([2E] cipher or [2L] liar grid)."""
    rgb = im.convert("RGB")
    active_rules = rules or []
    is_2e = RuleId.R2E in active_rules
    cells: list[list[Cell]] = []
    for r in range(grid.rows):
        row_cells: list[Cell] = []
        for c in range(grid.cols):
            rect = grid.cell_rect(r, c)
            pad_x = max(2, int(rect.w * 0.10))
            pad_y = max(2, int(rect.h * 0.10))
            if rect.w >= 40:
                pad_x = max(pad_x, 3)
                pad_y = max(pad_y, 3)
            crop_rgb = rgb.crop(
                (rect.x + pad_x, rect.y + pad_y, rect.x + rect.w - pad_x, rect.y + rect.h - pad_y)
            )
            cw, ch = crop_rgb.size
            if cw <= 2 or ch <= 2:
                row_cells.append(Cell(row=r, col=c, state=CellState.UNKNOWN))
                continue

            raw_rgb = crop_rgb.tobytes()
            raw_l = crop_rgb.convert("L").tobytes()
            total_px = cw * ch

            # Local perimeter background luminance (immune to hover highlight bg~51)
            ring: list[int] = []
            for x in range(cw):
                ring.append(raw_l[x])
                ring.append(raw_l[(ch - 1) * cw + x])
            for y in range(ch):
                ring.append(raw_l[y * cw])
                ring.append(raw_l[y * cw + cw - 1])
            ring.sort()
            bg_lum = ring[len(ring) // 2]

            # Yellow 'O' lock marker (used in [2L] and optionally highlighted)
            yellow_px = 0
            for i in range(0, len(raw_rgb), 3):
                if raw_rgb[i] > 160 and raw_rgb[i + 1] > 160 and raw_rgb[i + 2] < 70:
                    yellow_px += 1
            if yellow_px > total_px * 0.005:
                row_cells.append(
                    Cell(row=r, col=c, state=CellState.SECONDARY_LOCKED, raw_text="O")
                )
                continue

            fg_thresh = bg_lum + 30
            fg_count = 0
            peak_lum = 0
            min_x, min_y, max_x, max_y = cw, ch, -1, -1
            for y in range(ch):
                roff = y * cw
                for x in range(cw):
                    v = raw_l[roff + x]
                    if v > fg_thresh:
                        fg_count += 1
                        if v > peak_lum:
                            peak_lum = v
                        if x < min_x:
                            min_x = x
                        if x > max_x:
                            max_x = x
                        if y < min_y:
                            min_y = y
                        if y > max_y:
                            max_y = y

            if fg_count < total_px * 0.004 or max_x < min_x:
                row_cells.append(
                    Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED, raw_text=".")
                )
                continue

            rel_w = (max_x - min_x + 1) / cw
            rel_h = (max_y - min_y + 1) / ch

            if is_2e:
                if rel_h > 0.50 and rel_w > 0.50 and peak_lum > 165:
                    st_cell = CellState.SECONDARY_REJECTED
                    sym = "X"
                elif rel_h <= 0.50 and peak_lum > 165:
                    st_cell = CellState.SECONDARY_LOCKED
                    sym = "O"
                else:
                    st_cell = CellState.SECONDARY_UNDECIDED
                    sym = "."
            else:
                if fg_count > total_px * 0.01 and rel_h > 0.45:
                    st_cell = CellState.SECONDARY_REJECTED
                    sym = "X"
                else:
                    st_cell = CellState.SECONDARY_UNDECIDED
                    sym = "."

            row_cells.append(Cell(row=r, col=c, state=st_cell, raw_text=sym))
        cells.append(row_cells)

    return Board(rows=grid.rows, cols=grid.cols, cells=cells, geometry=grid)
