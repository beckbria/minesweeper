"""Relative-luminance cell state and glyph classifier."""

from __future__ import annotations

import re

from PIL import Image

from mv2_solver.models import Board, Cell, CellState, GridGeometry, RuleId, VALID_RULE_CODES
from mv2_solver.solver.rules.mv1_ring_clues import VALID_WALL_TUPLES
from mv2_solver.vision.glyphs import (
    find_text_lines,
    recognize_board_encrypted_glyph,
    recognize_board_glyph,
    recognize_hash_subscript,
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


def _crop_tight_fg(gray: Image.Image, thresh: int = 30) -> Image.Image | None:
    """Tightly crop a grayscale foreground image to pixels above `thresh`."""
    gw, gh = gray.size
    if gw <= 0 or gh <= 0:
        return None
    raw = gray.tobytes()
    min_x, min_y, max_x, max_y = gw, gh, -1, -1
    for y in range(gh):
        off = y * gw
        for x in range(gw):
            if raw[off + x] > thresh:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < min_x:
        return None
    return gray.crop((min_x, min_y, max_x + 1, max_y + 1))


def _parse_single_digit_clue(fg_tight: Image.Image) -> int | None:
    ch, score = recognize_board_glyph(fg_tight, allow_question=False)
    if ch.isdigit() and score > 0.35:
        return int(ch)
    return None


def _parse_multi_digit_clue(fg_tight: Image.Image, max_val: int) -> int | None:
    for split_th in (80, 110, 135):
        boxes = segment_text_line(fg_tight, thresh=80, do_strip=False, split_thresh=split_th)
        if len(boxes) == 2:
            d1, s1 = recognize_board_glyph(fg_tight.crop(boxes[0]), allow_question=False)
            d2, s2 = recognize_board_glyph(fg_tight.crop(boxes[1]), allow_question=False)
            if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                val = int(d1 + d2)
                if 10 <= val <= max_val:
                    return val
    return _parse_single_digit_clue(fg_tight)


def _parse_wall_clue(fg_tight: Image.Image) -> tuple[int, ...] | None:
    """Parse MV1 `[W]` Wall clue (1 or 2 rows, 1..4 digits) with exact ring-tuple guard."""
    fh = fg_tight.size[1]
    row_spans = find_text_lines(
        fg_tight, thresh=55, min_line_height=max(4, int(fh * 0.16))
    )
    if not (1 <= len(row_spans) <= 2):
        return None
    digits: list[int] = []
    for ry0, ry1 in row_spans:
        row_im = fg_tight.crop((0, ry0, fg_tight.size[0], ry1))
        parsed_row: list[int] | None = None
        for split_th in (65, 90, 115, 140):
            boxes = segment_text_line(
                row_im, thresh=50, do_strip=False, split_thresh=split_th
            )
            if not (1 <= len(boxes) <= 3):
                continue
            cand: list[int] = []
            ok = True
            for box in boxes:
                d_ch, d_sc = recognize_board_glyph(
                    row_im.crop(box), allow_question=False
                )
                if not d_ch.isdigit() or d_sc <= 0.35:
                    ok = False
                    break
                cand.append(int(d_ch))
            if ok and cand:
                parsed_row = cand
                break
        if parsed_row is None:
            return None
        digits.extend(parsed_row)
    if not (1 <= len(digits) <= 4):
        return None
    wt = tuple(sorted(digits))
    if wt not in VALID_WALL_TUPLES:
        return None
    return wt


def _parse_eyesight_prime_clue(
    fg_tight: Image.Image, max_diff: int
) -> tuple[int, str | None] | None:
    """Parse MV1 `[E']` Eyesight' clue: `(diff, 'H'|'V'|None)`."""
    fw, fh = fg_tight.size
    v_lines = find_text_lines(
        fg_tight, thresh=55, min_line_height=max(4, int(fh * 0.15))
    )
    if len(v_lines) == 2:
        top_im = _crop_tight_fg(fg_tight.crop((0, v_lines[0][0], fw, v_lines[0][1])))
        bot_im = _crop_tight_fg(fg_tight.crop((0, v_lines[1][0], fw, v_lines[1][1])))
        if top_im is not None and bot_im is not None:
            if top_im.size[0] / max(1, top_im.size[1]) > 1.25:
                d_ch, d_sc = recognize_board_glyph(bot_im, allow_question=False)
                if d_ch.isdigit() and d_sc > 0.35:
                    d = int(d_ch)
                    if 1 <= d <= max_diff:
                        return (d, "H")
    for split_th in (65, 95, 120):
        boxes = segment_text_line(
            fg_tight, thresh=55, do_strip=False, split_thresh=split_th
        )
        if len(boxes) == 2:
            b0, b1 = boxes[0], boxes[1]
            lw = b0[2] - b0[0]
            lh = b0[3] - b0[1]
            if lw / max(1, lh) < 0.85:
                d_ch, d_sc = recognize_board_glyph(
                    fg_tight.crop(b1), allow_question=False
                )
                if d_ch.isdigit() and d_sc > 0.35:
                    d = int(d_ch)
                    if 1 <= d <= max_diff:
                        return (d, "V")
    if len(v_lines) == 1:
        ch_d, sc_d = recognize_board_glyph(fg_tight, allow_question=False)
        if ch_d == "0" and sc_d > 0.40:
            return (0, None)
    return None


def _extract_hash_subscript_and_main(
    fg_full: Image.Image,
) -> tuple[Image.Image | None, Image.Image | None]:
    """Split a normalized `[#]` cell foreground image into `(subscript_crop, main_crop)`."""
    iw, ih = fg_full.size
    raw = fg_full.tobytes()
    sx0, sy0 = int(iw * 0.66), int(ih * 0.755)
    sw, sh = iw - sx0, ih - sy0
    if sw <= 2 or sh <= 2:
        return None, None
    # Build subscript mask while stripping any horizontal main-digit bar that
    # leaks across x=sx0 in the upper band (y < 0.795 * ih, e.g. bottom of '2'/'3').
    leak_y_end = int(ih * 0.795)
    sub_mask = [
        1 if raw[(sy0 + y) * iw + (sx0 + x)] > 30 else 0
        for y in range(sh)
        for x in range(sw)
    ]
    for y in range(min(sh, max(0, leak_y_end - sy0))):
        gy = sy0 + y
        if raw[gy * iw + sx0 - 1] > 30 or raw[gy * iw + sx0] > 30:
            row_off = y * sw
            x = 0
            while x < sw and sub_mask[row_off + x]:
                sub_mask[row_off + x] = 0
                x += 1
    vis = [0] * (sw * sh)
    keep_boxes: list[tuple[int, int, int, int]] = []
    all_comps: list[tuple[int, int, int, int, int]] = []
    for idx in range(sw * sh):
        if sub_mask[idx] and not vis[idx]:
            st = [idx]
            vis[idx] = 1
            mnx, mny, mxx, mxy, area = sw, sh, -1, -1, 0
            while st:
                cur = st.pop()
                area += 1
                py, px = divmod(cur, sw)
                if px < mnx:
                    mnx = px
                if px > mxx:
                    mxx = px
                if py < mny:
                    mny = py
                if py > mxy:
                    mxy = py
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nx, ny = px + dx, py + dy
                        if 0 <= nx < sw and 0 <= ny < sh:
                            ni = ny * sw + nx
                            if sub_mask[ni] and not vis[ni]:
                                vis[ni] = 1
                                st.append(ni)
            if area >= 6:
                all_comps.append((mnx, mny, mxx + 1, mxy + 1, area))
                if sy0 + mxy + 1 >= ih * 0.88:
                    keep_boxes.append((mnx, mny, mxx + 1, mxy + 1))
    if not keep_boxes and all_comps:
        best = max(all_comps, key=lambda t: t[4])
        keep_boxes.append(best[:4])
    if not keep_boxes:
        return None, None
    bx0 = sx0 + min(b[0] for b in keep_boxes)
    by0 = sy0 + min(b[1] for b in keep_boxes)
    bx1 = sx0 + max(b[2] for b in keep_boxes)
    by1 = sy0 + max(b[3] for b in keep_boxes)
    sub_buf = bytearray((bx1 - bx0) * (by1 - by0))
    for gy in range(by0, by1):
        my = gy - sy0
        dst = (gy - by0) * (bx1 - bx0)
        for gx in range(bx0, bx1):
            mx = gx - sx0
            if sub_mask[my * sw + mx]:
                sub_buf[dst + (gx - bx0)] = raw[gy * iw + gx]
    sub_crop = Image.frombytes("L", (bx1 - bx0, by1 - by0), bytes(sub_buf))

    # Zero out subscript pixels plus the anti-aliased halo box around the subscript
    # so faint halo pixels (e.g. around 'V' at 1920x1080) never stretch main_tight.
    main_buf = bytearray(raw)
    for my in range(sh):
        gy = sy0 + my
        row_off = gy * iw
        for mx in range(sw):
            if sub_mask[my * sw + mx]:
                main_buf[row_off + sx0 + mx] = 0
    hx0 = bx0
    hy0 = max(0, by0 - 2)
    for gy in range(hy0, ih):
        row_off = gy * iw
        for gx in range(hx0, iw):
            main_buf[row_off + gx] = 0
    main_im = Image.frombytes("L", (iw, ih), bytes(main_buf))
    main_tight = _crop_tight_fg(main_im, thresh=35)
    return sub_crop, main_tight


def _classify_2l_superscript(sup_img: Image.Image) -> str:
    """Distinguish a [2L] upper-right superscript: '±' (locked liar) vs '?' (undecided)."""
    sw, sh = sup_img.size
    if sw <= 1 or sh <= 1:
        return ""
    raw = sup_img.tobytes()
    peak = max(raw)
    if peak <= 0:
        return ""
    thresh = peak * 0.35
    bot_y0 = max(0, int(sh * 0.75))
    bot_max_w = (
        max(
            sum(1 for x in range(sw) if raw[y * sw + x] > thresh)
            for y in range(bot_y0, sh)
        )
        / sw
    )
    mid_y0 = int(sh * 0.20)
    mid_y1 = max(mid_y0 + 1, int(sh * 0.60))
    mid_max_w = (
        max(
            sum(1 for x in range(sw) if raw[y * sw + x] > thresh)
            for y in range(mid_y0, mid_y1)
        )
        / sw
    )

    # '±' has two full-width horizontal bars (middle '+' bar and bottom '-' bar).
    # Check this before '?' template/topology matching because a separated '+' and '-'
    # also has a horizontal blank gap that mimics '?' topology.
    if bot_max_w >= 0.75 and mid_max_w >= 0.75:
        return "±"
    s_ch, s_sc = recognize_board_glyph(sup_img, allow_radical=False, allow_question=True)
    # '?' has a narrow bottom dot and matches the '?' glyph template/topology.
    if (s_ch == "?" and s_sc > 0.35) or bot_max_w < 0.65:
        return "?"
    return ""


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
    is_2e = RuleId.R2E in rules
    is_2x = RuleId.R2X in rules
    is_2a = RuleId.R2A in rules
    is_hash = RuleId.HASH in rules
    is_tight_mv1 = any(
        rid in rules
        for rid in (RuleId.HASH, RuleId.W, RuleId.E_PRIME, RuleId.E, RuleId.M)
    )
    if is_tight_mv1:
        pad_x = max(3, int(rect.w * 0.05))
        pad_y = max(3, int(rect.h * 0.05))
    elif is_2p:
        pad_x = max(2, int(rect.w * 0.04))
        pad_y = max(2, int(rect.h * 0.08))
    elif is_2l or (is_2x and is_2e):
        pad_x = max(2, int(rect.w * 0.06))
        pad_y = max(2, int(rect.h * 0.06))
    else:
        pad_x = max(2, int(rect.w * 0.11))
        pad_y = max(2, int(rect.h * 0.11))
    # At lower resolutions (e.g. 1280x720), small fractional padding can touch the
    # anti-aliased grid border line; ensure at least 3px inset when cell is wide enough.
    if (is_2p or is_2l or (is_2x and is_2e)) and rect.w >= 40:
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
    bg_lum = ring[len(ring) // 4] if is_hash else ring[len(ring) // 2]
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

    # Detect multi-component clues (e.g. 2X pair, optionally combined with 2E or 2L) with strict safety guard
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
        if is_2e:
            for split_th in (70, 80, 110, 135):
                boxes = segment_text_line(fg_tight, thresh=70, do_strip=False, split_thresh=split_th)
                if len(boxes) == 2:
                    t1, s1 = recognize_board_encrypted_glyph(
                        fg_tight.crop(boxes[0]), max_letters=max_letters
                    )
                    t2, s2 = recognize_board_encrypted_glyph(
                        fg_tight.crop(boxes[1]), max_letters=max_letters
                    )
                    if t1 and t2 and s1 > 0.35 and s2 > 0.35:
                        pair_ints = (
                            (int(t1), int(t2)) if (t1.isdigit() and t2.isdigit()) else None
                        )
                        return Cell(
                            row=r,
                            col=c,
                            state=CellState.CLUE,
                            clue_pair=pair_ints,
                            clue_pair_tokens=(t1, t2),
                            raw_text=f"{t1}{t2}",
                            colored=colored,
                            dimmed=dimmed,
                        )
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text=ch_q,
                colored=colored,
                dimmed=dimmed,
            )
        if is_2l:
            # [2L][2X]: two digits + optional upper-right '±' (confirmed liar) or '?' (undecided)
            for split_th in (70, 95, 120, 140):
                boxes = segment_text_line(fg_tight, thresh=60, do_strip=False, split_thresh=split_th)
                if len(boxes) == 3:
                    b0, b1, b2 = boxes
                    main_h = max(b0[3] - b0[1], b1[3] - b1[1])
                    main_top = min(b0[1], b1[1])
                    b2_h = b2[3] - b2[1]
                    if b2_h <= main_h * 0.68 and b2[3] <= main_top + main_h * 0.55:
                        d1, s1 = recognize_board_glyph(fg_tight.crop(b0), allow_question=False)
                        d2, s2 = recognize_board_glyph(fg_tight.crop(b1), allow_question=False)
                        if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                            sup = _classify_2l_superscript(fg_tight.crop(b2))
                            if sup == "±":
                                return Cell(
                                    row=r,
                                    col=c,
                                    state=CellState.CLUE,
                                    clue_pair=(int(d1), int(d2)),
                                    raw_text=f"{d1}{d2}±",
                                    colored=colored,
                                    dimmed=dimmed,
                                    liar_marked=True,
                                )
                            if sup == "?":
                                return Cell(
                                    row=r,
                                    col=c,
                                    state=CellState.CLUE,
                                    clue_pair=(int(d1), int(d2)),
                                    raw_text=f"{d1}{d2}?",
                                    colored=colored,
                                    dimmed=dimmed,
                                    liar_marked=False,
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
                        clue_pair=(int(d1), int(d2)),
                        raw_text=f"{d1}{d2}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=False,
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

    # Rule [2E] Encrypted: single uppercase letter clue, decoded digit(s), or '?'
    if is_2e:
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
        if is_2a:
            # Handle decoded 2-digit Area clues (>= 10) if segmented into 2 digits
            for split_th in (80, 110, 135):
                boxes = segment_text_line(fg_tight, thresh=80, do_strip=False, split_thresh=split_th)
                if len(boxes) == 2:
                    d1, s1 = recognize_board_glyph(fg_tight.crop(boxes[0]), allow_question=False)
                    d2, s2 = recognize_board_glyph(fg_tight.crop(boxes[1]), allow_question=False)
                    if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                        val = int(d1 + d2)
                        if 10 <= val <= 64:
                            return Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_value=val,
                                raw_text=str(val),
                                colored=colored,
                                dimmed=dimmed,
                            )
        ch_e, score_e = recognize_board_encrypted_glyph(fg_tight, max_letters=max_letters)
        if ch_e and score_e > 0.35:
            if ch_e.isdigit():
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=int(ch_e),
                    raw_text=ch_e,
                    colored=colored,
                    dimmed=dimmed,
                )
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                clue_letter=ch_e,
                raw_text=ch_e,
                colored=colored,
                dimmed=dimmed,
            )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=ch_e,
            colored=colored,
            dimmed=dimmed,
        )

    # Rule [2L] Liar: digit clue (1 or 2 digits for [2L][2A]) with optional upper-right
    # `±` (confirmed liar) or `?` (undecided liar status) superscript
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
            if is_2a and len(boxes) == 3:
                b0, b1, b2 = boxes
                main_h = max(b0[3] - b0[1], b1[3] - b1[1])
                main_top = min(b0[1], b1[1])
                b2_h = b2[3] - b2[1]
                if b2_h <= main_h * 0.68 and b2[3] <= main_top + main_h * 0.55:
                    d1, s1 = recognize_board_glyph(fg_tight.crop(b0), allow_question=False)
                    d2, s2 = recognize_board_glyph(fg_tight.crop(b1), allow_question=False)
                    if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                        val = int(d1 + d2)
                        if 10 <= val <= 64:
                            sup = _classify_2l_superscript(fg_tight.crop(b2))
                            if sup == "±":
                                return Cell(
                                    row=r,
                                    col=c,
                                    state=CellState.CLUE,
                                    clue_value=val,
                                    raw_text=f"{val}±",
                                    colored=colored,
                                    dimmed=dimmed,
                                    liar_marked=True,
                                )
                            if sup == "?":
                                return Cell(
                                    row=r,
                                    col=c,
                                    state=CellState.CLUE,
                                    clue_value=val,
                                    raw_text=f"{val}?",
                                    colored=colored,
                                    dimmed=dimmed,
                                    liar_marked=False,
                                )
            if len(boxes) == 2:
                b0, b1 = boxes[0], boxes[1]
                b0_h = b0[3] - b0[1]
                b1_h = b1[3] - b1[1]
                if b1_h <= b0_h * 0.68 and b1[3] <= b0[1] + b0_h * 0.50:
                    d_ch, d_sc = recognize_board_glyph(fg_tight.crop(b0), allow_question=False)
                    if d_ch.isdigit() and d_sc > 0.35:
                        sup = _classify_2l_superscript(fg_tight.crop(b1))
                        if sup == "±":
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
                        if sup == "?":
                            return Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_value=int(d_ch),
                                raw_text=f"{d_ch}?",
                                colored=colored,
                                dimmed=dimmed,
                                liar_marked=False,
                            )
                elif is_2a:
                    d1, s1 = recognize_board_glyph(fg_tight.crop(b0), allow_question=False)
                    d2, s2 = recognize_board_glyph(fg_tight.crop(b1), allow_question=False)
                    if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                        val = int(d1 + d2)
                        if 10 <= val <= 64:
                            return Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_value=val,
                                raw_text=str(val),
                                colored=colored,
                                dimmed=dimmed,
                                liar_marked=False,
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

    # MV1 Rule [#] Hashtag: per-cell rule tag in bottom-right corner
    if is_hash:
        corner_x0, corner_y0 = int(cw * 0.65), int(ch * 0.75)
        corner_px = sum(
            1
            for y in range(corner_y0, ch)
            for x in range(corner_x0, cw)
            if fg_bytes[y * cw + x] > 30
        )
        if corner_px < max(8, int(cw * ch * 0.005)):
            ch_q, score_q = recognize_board_glyph(fg_tight, allow_question=True)
            if ch_q == "?" and score_q > 0.35:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.HIDDEN_CLUE,
                    raw_text="?",
                    colored=colored,
                    dimmed=dimmed,
                )
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text=ch_q,
                colored=colored,
                dimmed=dimmed,
            )
        sub_crop, main_tight = _extract_hash_subscript_and_main(fg_full)
        if sub_crop is None or main_tight is None:
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text="hash_split_fail",
                colored=colored,
                dimmed=dimmed,
            )
        sub_ch, sub_sc = recognize_hash_subscript(sub_crop)
        if not sub_ch or sub_sc <= 0.35 or sub_ch not in VALID_RULE_CODES:
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text=f"sub:{sub_ch}",
                colored=colored,
                dimmed=dimmed,
            )
        cell_rule = VALID_RULE_CODES[sub_ch]
        if cell_rule == RuleId.W:
            wt = _parse_wall_clue(main_tight)
            if wt is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    wall_lengths=wt,
                    cell_rule=RuleId.W,
                    raw_text=f"{' '.join(str(d) for d in wt)}_W",
                    colored=colored,
                    dimmed=dimmed,
                )
        elif cell_rule == RuleId.E:
            val = _parse_multi_digit_clue(main_tight, max_val=grid.rows + grid.cols - 1)
            if val is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=val,
                    cell_rule=RuleId.E,
                    raw_text=f"{val}_E",
                    colored=colored,
                    dimmed=dimmed,
                )
        elif cell_rule == RuleId.M:
            val = _parse_multi_digit_clue(main_tight, max_val=12)
            if val is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=val,
                    cell_rule=RuleId.M,
                    raw_text=f"{val}_M",
                    colored=colored,
                    dimmed=dimmed,
                )
        else:
            val = _parse_single_digit_clue(main_tight)
            if val is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=val,
                    cell_rule=cell_rule,
                    raw_text=f"{val}_{sub_ch}",
                    colored=colored,
                    dimmed=dimmed,
                )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=f"main_{sub_ch}",
            colored=colored,
            dimmed=dimmed,
        )

    # MV1 Rule [W] Wall: 1..2 rows of cyclic run lengths
    if RuleId.W in rules:
        ch_q, score_q = recognize_board_glyph(fg_tight, allow_question=True)
        if ch_q == "?" and score_q > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.HIDDEN_CLUE,
                raw_text="?",
                colored=colored,
                dimmed=dimmed,
            )
        wt = _parse_wall_clue(fg_tight)
        if wt is not None:
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                wall_lengths=wt,
                raw_text=" ".join(str(d) for d in wt),
                colored=colored,
                dimmed=dimmed,
            )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=ch_q,
            colored=colored,
            dimmed=dimmed,
        )

    # MV1 Rule [E'] Eyesight': arrow (`↔` top / `↕` left) + digit, or `0`
    # Check E' BEFORE '?' because `↔1` has a horizontal gap between `↔` and `1`
    # that mimics the two-row topology of `?`.
    if RuleId.E_PRIME in rules:
        res = _parse_eyesight_prime_clue(
            fg_tight, max_diff=max(grid.rows, grid.cols) * 2
        )
        if res is not None:
            val, cdir = res
            prefix = "↕" if cdir == "V" else ("↔" if cdir == "H" else "")
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                clue_value=val,
                clue_dir=cdir,
                raw_text=f"{prefix}{val}",
                colored=colored,
                dimmed=dimmed,
            )
        ch_q, score_q = recognize_board_glyph(fg_tight, allow_question=True)
        if ch_q == "?" and score_q > 0.35:
            return Cell(
                row=r,
                col=c,
                state=CellState.HIDDEN_CLUE,
                raw_text="?",
                colored=colored,
                dimmed=dimmed,
            )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=ch_q,
            colored=colored,
            dimmed=dimmed,
        )

    # Rule [2A] Area, MV1 [E] Eyesight, MV1 [M] Multiple: support multi-digit clues >= 10
    if any(rid in rules for rid in (RuleId.R2A, RuleId.E, RuleId.M)):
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
        max_v = 64 if RuleId.R2A in rules else (grid.rows + grid.cols - 1 if RuleId.E in rules else 12)
        val = _parse_multi_digit_clue(fg_tight, max_val=max_v)
        if val is not None:
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                clue_value=val,
                raw_text=str(val),
                colored=colored,
                dimmed=dimmed,
            )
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
