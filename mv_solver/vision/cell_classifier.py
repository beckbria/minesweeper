"""Relative-luminance cell state and glyph classifier."""

from __future__ import annotations

from collections import Counter
import math
import re

from PIL import Image

from mv_solver.models import Board, Cell, CellState, GridGeometry, Rect, RuleId, VALID_RULE_CODES
from mv_solver.solver.rules.mv1_ring_clues import VALID_WALL_TUPLES
from mv_solver.vision.glyphs import (
    count_holes,
    find_text_lines,
    recognize_board_encrypted_glyph,
    recognize_board_glyph,
    recognize_board_letter,
    recognize_hash_subscript,
    recognize_mixed_hash_subscript,
    recognize_mv2_hash_subscript,
    segment_text_line,
)

_RADICAL_RE = re.compile(r"^(\d*)√(\d+)$")
_OFFSET_RADICAL_PREFIX_RE = re.compile(r"^([+-]?1)\+(\d*)√(\d+)$")
_OFFSET_RADICAL_SUFFIX_RE = re.compile(r"^(\d*)√(\d+)([+-]1)$")

_VALID_WALL_LIAR_TUPLES: frozenset[tuple[int, ...]] = frozenset(
    tuple(sorted(wt[:i] + (wt[i] + delta,) + wt[i + 1 :]))
    for wt in VALID_WALL_TUPLES
    for i in range(len(wt))
    for delta in (-1, 1)
    if wt[i] + delta >= 0
)


def _is_valid_wall_tuple(wt: tuple[int, ...], *, allow_liar: bool = False) -> bool:
    """Return True if `wt` is a valid `[W]`/`[1W]` tuple (or ±1 liar variant when `allow_liar`)."""
    if wt in VALID_WALL_TUPLES:
        return True
    return allow_liar and wt in _VALID_WALL_LIAR_TUPLES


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


def _recognize_plus_minus_token(glyph: Image.Image, line_h: int) -> str:
    """Geometrically recognize '+' or '-' operators for [2L][2P] offset-radical clues."""
    gw, gh = glyph.size
    if gw <= 0 or gh <= 0:
        return ""
    raw = glyph.tobytes()
    peak = max(raw)
    if peak <= 30:
        return ""
    thresh = max(30, int(peak * 0.35))

    # Minus '-': wide thin horizontal bar with high fill
    if gw >= 4 and gh <= max(4, int(line_h * 0.35)) and (gw / max(1, gh)) >= 1.6:
        fg_cnt = sum(1 for v in raw if v > thresh)
        if fg_cnt / (gw * gh) >= 0.55:
            return "-"

    # Plus '+': roughly square cross with full central bars, 0 holes, and empty corners
    if (
        gw >= 5
        and gh >= 5
        and 0.65 <= (gw / gh) <= 1.50
        and gh <= int(line_h * 0.90) + 1
        and count_holes(glyph) == 0
    ):
        my0 = int(gh * 0.35)
        my1 = max(my0 + 1, int(gh * 0.65) + 1)
        mx0 = int(gw * 0.35)
        mx1 = max(mx0 + 1, int(gw * 0.65) + 1)
        max_row_w = max(
            sum(1 for x in range(gw) if raw[y * gw + x] > thresh)
            for y in range(my0, min(gh, my1))
        )
        max_col_h = max(
            sum(1 for y in range(gh) if raw[y * gw + x] > thresh)
            for x in range(mx0, min(gw, mx1))
        )
        if max_row_w >= gw * 0.80 and max_col_h >= gh * 0.80:
            cw = max(1, int(gw * 0.28))
            ch = max(1, int(gh * 0.28))
            c_area = cw * ch
            corners = (
                (0, 0),
                (gw - cw, 0),
                (0, gh - ch),
                (gw - cw, gh - ch),
            )
            if all(
                sum(
                    1
                    for y in range(cy, cy + ch)
                    for x in range(cx, cx + cw)
                    if raw[y * gw + x] > thresh
                )
                <= c_area * 0.12
                for cx, cy in corners
            ):
                return "+"
    return ""


def _is_square_free(n: int) -> bool:
    """Return True iff `n >= 1` has no prime factor squared dividing it."""
    if n < 1:
        return False
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1
    return True


def _parse_2p_string(
    s: str,
    achievable: set[int],
    *,
    allow_liar_offset: bool = False,
) -> tuple[int, int] | None:
    """Validate and decode a [2P] (or [2L][2P]) string into `(product_sq, product_offset)`."""
    if not s:
        return None
    if s.isdigit():
        if len(s) > 1 and s[0] == "0":
            return None
        a = int(s)
        if allow_liar_offset:
            if (
                (a >= 1 and a * a in achievable)
                or (a >= 2 and (a - 1) ** 2 in achievable)
                or ((a + 1) ** 2 in achievable)
            ):
                return (a * a, 0)
        elif a >= 1 and a * a in achievable:
            return (a * a, 0)
        return None

    m = _RADICAL_RE.match(s)
    if m:
        coeff_str, rad_str = m.group(1), m.group(2)
        if (coeff_str and coeff_str[0] == "0") or rad_str[0] == "0":
            return None
        a = int(coeff_str) if coeff_str else 1
        b = int(rad_str)
        if (not coeff_str or a >= 2) and b >= 2 and _is_square_free(b):
            psq = a * a * b
            if psq in achievable:
                return (psq, 0)
        return None

    if allow_liar_offset:
        mp = _OFFSET_RADICAL_PREFIX_RE.match(s)
        if mp:
            off = int(mp.group(1))
            coeff_str, rad_str = mp.group(2), mp.group(3)
            if not ((coeff_str and coeff_str[0] == "0") or rad_str[0] == "0"):
                a = int(coeff_str) if coeff_str else 1
                b = int(rad_str)
                if (
                    off in (-1, 1)
                    and (not coeff_str or a >= 2)
                    and b >= 2
                    and _is_square_free(b)
                ):
                    psq = a * a * b
                    if psq in achievable:
                        return (psq, off)
        ms = _OFFSET_RADICAL_SUFFIX_RE.match(s)
        if ms:
            coeff_str, rad_str = ms.group(1), ms.group(2)
            off = int(ms.group(3))
            if not ((coeff_str and coeff_str[0] == "0") or rad_str[0] == "0"):
                a = int(coeff_str) if coeff_str else 1
                b = int(rad_str)
                if (
                    off in (-1, 1)
                    and (not coeff_str or a >= 2)
                    and b >= 2
                    and _is_square_free(b)
                ):
                    psq = a * a * b
                    if psq in achievable:
                        return (psq, off)
    return None


def _parse_encrypted_2p_string(
    s: str,
    achievable: set[int],
    max_letters: int,
) -> tuple[int | None, tuple[str, str]] | None:
    """Validate and decode a [2E][2P] expression into `(product_sq_or_None, (coeff_tok, radicand_tok))`."""
    if not s:
        return None
    limit_char = chr(ord("A") + max(1, min(26, max_letters)) - 1)

    if s.isdigit():
        if len(s) > 1 and s[0] == "0":
            return None
        a = int(s)
        if a >= 1 and a * a in achievable:
            return (a * a, (s, "1"))
        return None

    if len(s) == 1 and "A" <= s <= limit_char:
        if any(a * a in achievable for a in range(1, max_letters)):
            return (None, (s, "1"))
        return None

    if s.count("√") != 1:
        return None
    left, right = s.split("√")
    if not right:
        return None

    # Parse coefficient `a` (implicit 1 when omitted)
    if left == "":
        coeff_tok = "1"
        a_cands = [1]
    elif left.isdigit():
        if len(left) > 1 and left[0] == "0":
            return None
        a = int(left)
        if a < 2:
            return None
        coeff_tok = left
        a_cands = [a]
    elif len(left) == 1 and "A" <= left <= limit_char:
        coeff_tok = left
        a_cands = list(range(2, max_letters))
    else:
        return None

    # Parse radicand `b` (MV2 [2E][2P] can display unsimplified radicals such as √D with D=4 -> √4 = 2;
    # unencrypted radicands outside the cipher alphabet `>= max_letters` are always square-free).
    if right.isdigit():
        if len(right) > 1 and right[0] == "0":
            return None
        b = int(right)
        if b < (1 if left == "" else 2):
            return None
        if b >= max_letters and not _is_square_free(b):
            return None
        rad_tok = right
        b_cands = [b]
    elif len(right) == 1 and "A" <= right <= limit_char:
        rad_tok = right
        b_cands = list(range(1 if left == "" else 2, max_letters))
    else:
        return None

    if coeff_tok.isdigit() and rad_tok.isdigit():
        psq = int(coeff_tok) ** 2 * int(rad_tok)
        if psq in achievable:
            return (psq, (coeff_tok, rad_tok))
        return None

    both_letters = coeff_tok.isalpha() and rad_tok.isalpha()
    same_letter = both_letters and coeff_tok == rad_tok
    diff_letters = both_letters and coeff_tok != rad_tok
    for a in a_cands:
        for b in b_cands:
            if same_letter and a != b:
                continue
            if diff_letters and a == b:
                continue
            if a * a * b in achievable:
                return (None, (coeff_tok, rad_tok))
    return None


def _tokenize_2p_line(
    line_im: Image.Image,
    split_th: int,
    *,
    allow_liar_offset: bool,
    max_boxes: int,
    allow_encrypted: bool = False,
    max_letters: int = 8,
) -> tuple[str, float, float] | None:
    xbounds = _row_fg_x_bounds(line_im, thresh=55)
    if xbounds is None:
        return None
    fg_x0, fg_x1 = xbounds
    boxes = segment_text_line(line_im, thresh=55, do_strip=False, split_thresh=split_th)
    if not (1 <= len(boxes) <= max_boxes):
        return None
    line_h = max(b[3] - b[1] for b in boxes)
    # Guard against a high split_th dropping an entire dim/thin glyph at an edge or interior.
    edge_tol = max(3, int(line_h * 0.25))
    if boxes[0][0] > fg_x0 + edge_tol or boxes[-1][2] < fg_x1 - edge_tol:
        return None
    min_drop_w = max(3, int(line_h * 0.16))
    lh = line_im.size[1]
    for i in range(len(boxes) - 1):
        gx0, gx1 = boxes[i][2], boxes[i + 1][0]
        if gx1 - gx0 >= min_drop_w:
            gap_bounds = _row_fg_x_bounds(line_im.crop((gx0, 0, gx1, lh)), thresh=85)
            if gap_bounds is not None and (gap_bounds[1] - gap_bounds[0]) >= min_drop_w:
                return None
    chars: list[str] = []
    scores: list[float] = []
    for box in boxes:
        crop = line_im.crop(box)
        if allow_liar_offset:
            op = _recognize_plus_minus_token(crop, line_h)
            if op:
                chars.append(op)
                scores.append(0.85)
                continue
        if allow_encrypted:
            ch_b, sc_b = recognize_board_encrypted_glyph(
                crop,
                max_letters=max_letters,
                allow_radical=True,
                allow_all_digits=True,
            )
        else:
            ch_b, sc_b = recognize_board_glyph(
                crop, allow_radical=True, allow_question=False
            )
        if not ch_b or sc_b <= 0.32:
            return None
        chars.append(ch_b)
        scores.append(sc_b)
    return "".join(chars), min(scores), sum(scores) / len(scores)


def _parse_encrypted_2p_expression(
    fg_img: Image.Image,
    achievable: set[int],
    max_letters: int,
) -> tuple[int | None, tuple[str, str], str] | None:
    """Parse a [2E][2P] clue crop into `(product_sq_or_None, product_tokens, text)`."""
    best: tuple[tuple[float, float], tuple[int | None, tuple[str, str], str]] | None = None
    for split_th in (65, 95, 120, 145, 170):
        tok = _tokenize_2p_line(
            fg_img,
            split_th,
            allow_liar_offset=False,
            max_boxes=4,
            allow_encrypted=True,
            max_letters=max_letters,
        )
        if tok is None:
            continue
        s, min_sc, mean_sc = tok
        parsed = _parse_encrypted_2p_string(s, achievable, max_letters=max_letters)
        if parsed is not None:
            key = (min_sc, mean_sc)
            if best is None or key > best[0]:
                psq, ptoks = parsed
                best = (key, (psq, ptoks, s))
    return best[1] if best is not None else None


def _parse_2p_expression(
    fg_img: Image.Image,
    achievable: set[int],
    *,
    allow_liar_offset: bool = False,
) -> tuple[int, int, str] | None:
    """Parse a [2P] or [2L][2P] clue crop into `(product_sq, product_offset, text)`."""
    max_boxes = 6 if allow_liar_offset else 4
    best: tuple[tuple[float, float], tuple[int, int, str]] | None = None
    for split_th in (65, 95, 120, 145, 170):
        tok = _tokenize_2p_line(
            fg_img, split_th, allow_liar_offset=allow_liar_offset, max_boxes=max_boxes
        )
        if tok is None:
            continue
        s, min_sc, mean_sc = tok
        parsed = _parse_2p_string(s, achievable, allow_liar_offset=allow_liar_offset)
        if parsed is not None:
            key = (min_sc, mean_sc)
            if best is None or key > best[0]:
                best = (key, (parsed[0], parsed[1], s))
    if best is not None:
        return best[1]

    if allow_liar_offset:
        fw, fh = fg_img.size
        row_spans = find_text_lines(
            fg_img, thresh=55, min_line_height=max(4, int(fh * 0.16))
        )
        if len(row_spans) == 2:
            top_im = fg_img.crop((0, row_spans[0][0], fw, row_spans[0][1]))
            bot_im = fg_img.crop((0, row_spans[1][0], fw, row_spans[1][1]))
            best2: tuple[tuple[float, float], tuple[int, int, str]] | None = None
            for st_top in (65, 95, 120, 145):
                tok_top = _tokenize_2p_line(
                    top_im, st_top, allow_liar_offset=True, max_boxes=4
                )
                if tok_top is None:
                    continue
                s_top, min_top, mean_top = tok_top
                for st_bot in (65, 95, 120, 145):
                    tok_bot = _tokenize_2p_line(
                        bot_im, st_bot, allow_liar_offset=True, max_boxes=4
                    )
                    if tok_bot is None:
                        continue
                    s_bot, min_bot, mean_bot = tok_bot
                    comb = s_top + s_bot
                    parsed = _parse_2p_string(
                        comb, achievable, allow_liar_offset=True
                    )
                    if parsed is not None:
                        key2 = (min(min_top, min_bot), 0.5 * (mean_top + mean_bot))
                        if best2 is None or key2 > best2[0]:
                            best2 = (key2, (parsed[0], parsed[1], comb))
            if best2 is not None:
                return best2[1]
    return None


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


def _parse_2ecaret_pipe_clue(
    fg_tight: Image.Image,
    *,
    max_letters: int,
    allow_multi_digit: bool = False,
) -> tuple[str, str] | None:
    """Parse a `[2E^]` pipe-separated clue (`1|D`, `2|B`, `0|1`, `3|4`, etc.).

    When one or both values of a letter in `[2E^]` are locked on the secondary
    board, the game replaces the single letter with `<val1>|<val2>` (such as
    `1|D` when one value is locked or `0|1` when both values are locked).
    """
    raw = fg_tight.tobytes()
    if not raw:
        return None
    peak = max(raw)
    if peak < 35:
        return None
    if peak < 240:
        norm = bytes(min(255, int(v * 255 / peak)) for v in raw)
        norm_im = Image.frombytes("L", fg_tight.size, norm)
    else:
        norm_im = fg_tight

    def _recognize_side(side_boxes: list[tuple[int, int, int, int]]) -> str | None:
        if len(side_boxes) == 1:
            ch, sc = recognize_board_encrypted_glyph(
                norm_im.crop(side_boxes[0]),
                max_letters=max_letters,
                allow_all_digits=True,
            )
            if ch and sc > 0.35:
                return ch
            return None
        if allow_multi_digit and len(side_boxes) == 2:
            d1, s1 = recognize_board_glyph(
                norm_im.crop(side_boxes[0]), allow_question=False
            )
            d2, s2 = recognize_board_glyph(
                norm_im.crop(side_boxes[1]), allow_question=False
            )
            if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                val = int(d1 + d2)
                if 10 <= val <= 64:
                    return str(val)
        return None

    for split_th in (65, 90, 115, 140):
        boxes = segment_text_line(
            norm_im, thresh=50, do_strip=False, split_thresh=split_th
        )
        max_boxes = 5 if allow_multi_digit else 3
        if not (3 <= len(boxes) <= max_boxes):
            continue
        for pi in range(1, len(boxes) - 1):
            left_boxes = boxes[:pi]
            right_boxes = boxes[pi + 1 :]
            if not allow_multi_digit and (len(left_boxes) != 1 or len(right_boxes) != 1):
                continue
            if len(left_boxes) > 2 or len(right_boxes) > 2:
                continue
            bp = boxes[pi]
            pw = bp[2] - bp[0]
            ph = bp[3] - bp[1]
            if ph < 8 or pw / ph > 0.28:
                continue
            max_side_h = max(b[3] - b[1] for b in left_boxes + right_boxes)
            if ph < max_side_h * 1.12:
                continue
            pipe_raw = norm_im.crop(bp).tobytes()
            if not pipe_raw:
                continue
            fill = sum(1 for v in pipe_raw if v > 80) / len(pipe_raw)
            if fill < 0.50:
                continue
            t1 = _recognize_side(left_boxes)
            if t1 is None:
                continue
            t2 = _recognize_side(right_boxes)
            if t2 is None:
                continue
            if not (t1.isdigit() or t2.isdigit()):
                continue
            return (t1, t2)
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


def _parse_wall_clue(
    fg_tight: Image.Image, *, allow_liar: bool = False
) -> tuple[int, ...] | None:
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
    if not _is_valid_wall_tuple(wt, allow_liar=allow_liar):
        return None
    return wt


def _parse_encrypted_wall_clue(
    fg_tight: Image.Image, max_letters: int
) -> tuple[str, ...] | None:
    """Parse an encrypted `[2E]`/`[2E^]` + `[1W]` Wall clue (1..2 rows, 1..4 letters/digits)."""
    fh = fg_tight.size[1]
    row_spans = find_text_lines(
        fg_tight, thresh=55, min_line_height=max(4, int(fh * 0.16))
    )
    if not (1 <= len(row_spans) <= 2):
        return None
    tokens: list[str] = []
    for ry0, ry1 in row_spans:
        row_im = fg_tight.crop((0, ry0, fg_tight.size[0], ry1))
        parsed_row: list[str] | None = None
        for split_th in (65, 90, 115, 140):
            boxes = segment_text_line(
                row_im, thresh=50, do_strip=False, split_thresh=split_th
            )
            if not (1 <= len(boxes) <= 3):
                continue
            cand: list[str] = []
            ok = True
            for box in boxes:
                ch, sc = recognize_board_encrypted_glyph(
                    row_im.crop(box),
                    max_letters=max_letters,
                    allow_all_digits=True,
                )
                if not ch or sc <= 0.35:
                    ok = False
                    break
                if ch.isdigit() and int(ch) > 8:
                    ok = False
                    break
                cand.append(ch)
            if ok and cand:
                parsed_row = cand
                break
        if parsed_row is None:
            return None
        tokens.extend(parsed_row)
    if not (1 <= len(tokens) <= 4):
        return None
    if len(tokens) > 1 and any(t == "0" for t in tokens):
        return None
    if all(t.isdigit() for t in tokens):
        wt = tuple(sorted(int(t) for t in tokens))
        if wt not in VALID_WALL_TUPLES:
            return None
        return tuple(str(d) for d in wt)
    return tuple(tokens)


def _parse_encrypted_eyesight_prime_clue(
    fg_tight: Image.Image, max_diff: int, max_letters: int
) -> tuple[int | None, str | None, str | None] | None:
    """Parse `[2E]`/`[2E^]` + `[1E']` Eyesight' clue: `(val_or_None, letter_or_None, 'H'|'V'|None)`."""
    fw, fh = fg_tight.size
    peak = max(fg_tight.tobytes(), default=0)
    if peak < 35:
        return None
    line_th = min(55, max(20, int(peak * 0.35)))
    crop_th = min(35, line_th)
    v_lines = find_text_lines(
        fg_tight, thresh=line_th, min_line_height=max(4, int(fh * 0.15))
    )
    if len(v_lines) == 2:
        top_im = _crop_tight_fg(
            fg_tight.crop((0, v_lines[0][0], fw, v_lines[0][1])), thresh=crop_th
        )
        bot_im = _crop_tight_fg(
            fg_tight.crop((0, v_lines[1][0], fw, v_lines[1][1])), thresh=crop_th
        )
        if top_im is not None and bot_im is not None and (
            top_im.size[0] / max(1, top_im.size[1]) > 1.25
        ):
            ch, sc = recognize_board_encrypted_glyph(
                bot_im, max_letters=max_letters, allow_all_digits=True
            )
            if ch and sc > 0.35:
                if ch.isdigit():
                    d = int(ch)
                    if 1 <= d <= max_diff:
                        return (d, None, "H")
                else:
                    return (None, ch, "H")
    split_ths = sorted(
        {min(st, max(line_th, int(peak * 0.45))) for st in (65, 95, 120)}
        | {65, 95, 120}
    )
    for split_th in split_ths:
        if split_th >= peak:
            continue
        boxes = segment_text_line(
            fg_tight, thresh=line_th, do_strip=False, split_thresh=split_th
        )
        if len(boxes) == 2:
            b0, b1 = boxes[0], boxes[1]
            lw = b0[2] - b0[0]
            lh = b0[3] - b0[1]
            if lw / max(1, lh) >= 0.85:
                continue
            b1_im = _crop_tight_fg(fg_tight.crop(b1), thresh=crop_th)
            if b1_im is None:
                continue
            ch, sc = recognize_board_encrypted_glyph(
                b1_im, max_letters=max_letters, allow_all_digits=True
            )
            if ch and sc > 0.35:
                if ch.isdigit():
                    d = int(ch)
                    if 1 <= d <= max_diff:
                        return (d, None, "V")
                else:
                    return (None, ch, "V")
    if len(v_lines) == 1:
        ch, sc = recognize_board_encrypted_glyph(
            fg_tight, max_letters=max_letters, allow_all_digits=False
        )
        if ch and sc > 0.40:
            if ch == "0":
                return (0, None, None)
            if ch.isalpha():
                return (None, ch, None)
    return None


def _row_fg_x_bounds(row_im: Image.Image, thresh: int = 50) -> tuple[int, int] | None:
    """Return horizontal `(min_x, max_x_exclusive)` of foreground pixels above `thresh`."""
    rw, rh = row_im.size
    if rw <= 0 or rh <= 0:
        return None
    raw = row_im.tobytes()
    min_x, max_x = rw, -1
    for y in range(rh):
        roff = y * rw
        for x in range(rw):
            if raw[roff + x] > thresh:
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
    if max_x < min_x:
        return None
    return (min_x, max_x + 1)


def _parse_unannotated_hash_wall(
    fg_tight: Image.Image, *, allow_liar: bool = False
) -> tuple[int, ...] | None:
    """Parse an unannotated 2-row `[W]`/`[1W]` Wall clue inside `[#]` / `[1#][2#]`.

    Handles 4-segment (`1 1 / 1 1`) and both 3-segment layouts:
    - 2-over-1 (`1 1 / 1`, `1 1 / 2`, `1 1 / 3`, `1 2 / 2`)
    - 1-over-2 (`1 / 1 1`, `1 / 1 2`, `1 / 1 3`, `1 / 2 2`, as rendered under
      `[2L]`/`[2L']` upper-right `?`/`±` superscripts)
    that omit their bottom-right `W` / `1W` subscript because two equal-height
    digit rows fill the cell.
    """
    fw, fh = fg_tight.size
    if fw < 6 or fh < 10:
        return None
    min_digit_h = max(4, int(fh * 0.22))
    row_spans = find_text_lines(fg_tight, thresh=55, min_line_height=min_digit_h)
    if len(row_spans) != 2:
        return None
    h0 = row_spans[0][1] - row_spans[0][0]
    h1 = row_spans[1][1] - row_spans[1][0]
    # Both rows of a 2-row Wall clue share the same digit font size, whereas
    # a bottom-right rule subscript under a clue is noticeably shorter.
    if h1 < h0 * 0.75 or h1 > h0 * 1.35:
        return None
    min_box_h = max(min_digit_h, h0 * 0.75)

    def _parse_row(row_im: Image.Image) -> tuple[tuple[int, int] | None, int | None]:
        xbounds = _row_fg_x_bounds(row_im, thresh=50)
        if xbounds is None:
            return None, None
        r_min_x, r_max_x = xbounds
        pair_val: tuple[int, int] | None = None
        single_val: int | None = None
        for split_th in (65, 90, 115, 140):
            boxes = segment_text_line(row_im, thresh=50, do_strip=False, split_thresh=split_th)
            if len(boxes) == 2 and pair_val is None:
                if any((b[3] - b[1]) < min_box_h for b in boxes):
                    continue
                d0, s0 = recognize_board_glyph(row_im.crop(boxes[0]), allow_question=False)
                d1, s1 = recognize_board_glyph(row_im.crop(boxes[1]), allow_question=False)
                if d0.isdigit() and d1.isdigit() and s0 > 0.35 and s1 > 0.35:
                    pair_val = (int(d0), int(d1))
            elif len(boxes) == 1 and single_val is None:
                bx0, by0, bx1, by1 = boxes[0]
                if (by1 - by0) < min_box_h:
                    continue
                # Ensure no extra glyph on this row was dropped at a high split threshold.
                if bx0 > r_min_x + 2 or bx1 < r_max_x - 2:
                    continue
                # A 3-segment Wall's singleton row is horizontally centered, unlike a
                # right-aligned bottom-right rule subscript.
                cx = 0.5 * (bx0 + bx1)
                if not (0.30 * fw <= cx <= 0.70 * fw):
                    continue
                d0, s0 = recognize_board_glyph(row_im.crop(boxes[0]), allow_question=False)
                if d0.isdigit() and s0 > 0.35:
                    single_val = int(d0)
        return pair_val, single_val

    row0_im = fg_tight.crop((0, row_spans[0][0], fw, row_spans[0][1]))
    row1_im = fg_tight.crop((0, row_spans[1][0], fw, row_spans[1][1]))
    top_pair, top_single = _parse_row(row0_im)
    bot_pair, bot_single = _parse_row(row1_im)

    if top_pair is not None and bot_pair is not None:
        wt = tuple(sorted((top_pair[0], top_pair[1], bot_pair[0], bot_pair[1])))
        if _is_valid_wall_tuple(wt, allow_liar=allow_liar):
            return wt
    if top_pair is not None and bot_single is not None:
        wt = tuple(sorted((top_pair[0], top_pair[1], bot_single)))
        if _is_valid_wall_tuple(wt, allow_liar=allow_liar):
            return wt
    if top_single is not None and bot_pair is not None:
        wt = tuple(sorted((top_single, bot_pair[0], bot_pair[1])))
        if _is_valid_wall_tuple(wt, allow_liar=allow_liar):
            return wt
    return None


def _parse_unannotated_encrypted_hash_wall(
    fg_tight: Image.Image, max_letters: int, *, allow_liar: bool = False
) -> tuple[str, ...] | None:
    """Parse an unannotated 2-row encrypted `[W]`/`[1W]` Wall clue inside `[2E]`+`[1#]`."""
    fw, fh = fg_tight.size
    if fw < 6 or fh < 10:
        return None
    min_digit_h = max(4, int(fh * 0.22))
    row_spans = find_text_lines(fg_tight, thresh=55, min_line_height=min_digit_h)
    if len(row_spans) != 2:
        return None
    h0 = row_spans[0][1] - row_spans[0][0]
    h1 = row_spans[1][1] - row_spans[1][0]
    if h1 < h0 * 0.75 or h1 > h0 * 1.35:
        return None
    min_box_h = max(min_digit_h, h0 * 0.75)

    def _valid_wall_tok(ch: str, sc: float, *, max_d: int) -> bool:
        if not ch or sc <= 0.35:
            return False
        if ch.isdigit():
            min_d = 0 if allow_liar else 1
            return min_d <= int(ch) <= max_d
        return ch.isalpha()

    max_3seg_d = 4 if allow_liar else 3

    def _parse_enc_row(
        row_im: Image.Image,
    ) -> tuple[tuple[str, str] | None, str | None]:
        xbounds = _row_fg_x_bounds(row_im, thresh=50)
        if xbounds is None:
            return None, None
        r_min_x, r_max_x = xbounds
        pair_toks: tuple[str, str] | None = None
        single_tok: str | None = None
        for split_th in (65, 90, 115, 140):
            boxes = segment_text_line(row_im, thresh=50, do_strip=False, split_thresh=split_th)
            if len(boxes) == 2 and pair_toks is None:
                if any((b[3] - b[1]) < min_box_h for b in boxes):
                    continue
                t0, s0 = recognize_board_encrypted_glyph(
                    row_im.crop(boxes[0]), max_letters=max_letters, allow_all_digits=True
                )
                t1, s1 = recognize_board_encrypted_glyph(
                    row_im.crop(boxes[1]), max_letters=max_letters, allow_all_digits=True
                )
                if _valid_wall_tok(t0, s0, max_d=max_3seg_d) and _valid_wall_tok(
                    t1, s1, max_d=max_3seg_d
                ):
                    pair_toks = (t0, t1)
            elif len(boxes) == 1 and single_tok is None:
                bx0, by0, bx1, by1 = boxes[0]
                if (by1 - by0) < min_box_h:
                    continue
                if bx0 > r_min_x + 2 or bx1 < r_max_x - 2:
                    continue
                cx = 0.5 * (bx0 + bx1)
                if not (0.30 * fw <= cx <= 0.70 * fw):
                    continue
                t0, s0 = recognize_board_encrypted_glyph(
                    row_im.crop(boxes[0]), max_letters=max_letters, allow_all_digits=True
                )
                if _valid_wall_tok(t0, s0, max_d=max_3seg_d):
                    single_tok = t0
        return pair_toks, single_tok

    row0_im = fg_tight.crop((0, row_spans[0][0], fw, row_spans[0][1]))
    row1_im = fg_tight.crop((0, row_spans[1][0], fw, row_spans[1][1]))
    top_pair, top_single = _parse_enc_row(row0_im)
    bot_pair, bot_single = _parse_enc_row(row1_im)

    if top_pair is not None and bot_pair is not None:
        toks = (top_pair[0], top_pair[1], bot_pair[0], bot_pair[1])
        if all(t.isdigit() for t in toks):
            wt = tuple(sorted(int(t) for t in toks))
            if _is_valid_wall_tuple(wt, allow_liar=allow_liar):
                return tuple(str(d) for d in wt)
        elif not any(t.isdigit() and (t != "1" and not allow_liar) for t in toks):
            if not allow_liar or not any(t.isdigit() and int(t) > 2 for t in toks):
                return toks

    for cand_3 in (
        (top_pair[0], top_pair[1], bot_single)
        if (top_pair is not None and bot_single is not None)
        else None,
        (top_single, bot_pair[0], bot_pair[1])
        if (top_single is not None and bot_pair is not None)
        else None,
    ):
        if cand_3 is None:
            continue
        if all(t.isdigit() for t in cand_3):
            wt = tuple(sorted(int(t) for t in cand_3))
            if _is_valid_wall_tuple(wt, allow_liar=allow_liar):
                return tuple(str(d) for d in wt)
        else:
            return cand_3
    return None


def _is_vertical_double_arrow(img: Image.Image) -> bool:
    """Return True if a tight foreground crop matches a vertical double arrow (`↕`)."""
    raw0 = img.tobytes()
    if not raw0:
        return False
    peak = max(raw0)
    if peak < 35:
        return False
    th = max(20, int(peak * 0.30))
    tight = _crop_tight_fg(img, thresh=th)
    if tight is None:
        return False
    w, h = tight.size
    if w < 5 or h < 10:
        return False
    aspect = w / h
    if not (0.30 <= aspect <= 0.90):
        return False

    raw = tight.tobytes()
    rows_fg: list[list[int]] = []
    for y in range(h):
        roff = y * w
        rows_fg.append([x for x in range(w) if raw[roff + x] > th])

    def _span(y: int) -> int:
        xs = rows_fg[y]
        return (xs[-1] - xs[0] + 1) if xs else 0

    # Pointed top and bottom tips
    if _span(0) > w * 0.55 or _span(h - 1) > w * 0.55:
        return False

    # Wide flared top and bottom arrowheads
    th_y0, th_y1 = max(1, int(h * 0.14)), min(h - 1, int(h * 0.40) + 1)
    bh_y0, bh_y1 = max(1, int(h * 0.60)), min(h - 1, int(h * 0.86) + 1)
    if max((_span(y) for y in range(th_y0, th_y1)), default=0) < w * 0.78:
        return False
    if max((_span(y) for y in range(bh_y0, bh_y1)), default=0) < w * 0.78:
        return False

    # Continuous, narrow, solid, horizontally centered middle shaft
    m_y0 = int(h * 0.42)
    m_y1 = max(m_y0 + 1, int(h * 0.58))
    mid_spans: list[int] = []
    for y in range(m_y0, m_y1):
        xs = rows_fg[y]
        if not xs:
            return False
        s = xs[-1] - xs[0] + 1
        if xs[0] < w * 0.15 or xs[-1] > w * 0.85:
            return False
        if len(xs) < 0.70 * s:
            return False
        mid_spans.append(s)
    if (sum(mid_spans) / len(mid_spans)) > w * 0.55:
        return False

    # Vertical and horizontal reflection symmetry
    fg = [1 if b > th else 0 for b in raw]
    v_inter = v_union = h_inter = h_union = 0
    for y in range(h):
        roff = y * w
        vroff = (h - 1 - y) * w
        for x in range(w):
            a = fg[roff + x]
            bv = fg[vroff + x]
            bh = fg[roff + (w - 1 - x)]
            if a and bv:
                v_inter += 1
            if a or bv:
                v_union += 1
            if a and bh:
                h_inter += 1
            if a or bh:
                h_union += 1
    if v_inter / max(1, v_union) < 0.55 or h_inter / max(1, h_union) < 0.55:
        return False

    return count_holes(tight) == 0


def _is_double_arrow(img: Image.Image, orientation: str) -> bool:
    """Return True if a foreground crop matches a vertical (`V`) or horizontal (`H`) double arrow."""
    if orientation == "H":
        img = img.transpose(Image.Transpose.TRANSPOSE)
    return _is_vertical_double_arrow(img)


def _parse_eyesight_prime_clue(
    fg_tight: Image.Image, max_diff: int, *, require_arrow: bool = False
) -> tuple[int, str | None] | None:
    """Parse MV1 `[E']` Eyesight' clue: `(diff, 'H'|'V'|None)`.

    When `require_arrow=True`, strictly verifies the double-arrow glyph (`↔` / `↕`)
    and a clean single-digit companion so unannotated `[E']` clues can be recognized
    safely inside `[#]` / `[#']` boards without false positives.
    """
    fw, fh = fg_tight.size
    peak = max(fg_tight.tobytes(), default=0)
    if peak < 35:
        return None
    line_th = min(55, max(20, int(peak * 0.35)))
    crop_th = min(35, line_th)
    v_lines = find_text_lines(
        fg_tight, thresh=line_th, min_line_height=max(4, int(fh * 0.15))
    )
    if len(v_lines) == 2:
        top_im = _crop_tight_fg(
            fg_tight.crop((0, v_lines[0][0], fw, v_lines[0][1])), thresh=crop_th
        )
        bot_im = _crop_tight_fg(
            fg_tight.crop((0, v_lines[1][0], fw, v_lines[1][1])), thresh=crop_th
        )
        if top_im is not None and bot_im is not None:
            arrow_ok = (
                _is_double_arrow(top_im, "H")
                if require_arrow
                else (top_im.size[0] / max(1, top_im.size[1]) > 1.25)
            )
            bot_ok = True
            if require_arrow and arrow_ok:
                bot_boxes = segment_text_line(
                    bot_im, thresh=line_th, do_strip=False, split_thresh=line_th
                )
                bot_ok = (
                    bot_im.size[0] / max(1, bot_im.size[1]) <= 1.15
                    and len(bot_boxes) == 1
                )
            if arrow_ok and bot_ok:
                d_ch, d_sc = recognize_board_glyph(bot_im, allow_question=False)
                if d_ch.isdigit() and d_sc > 0.35:
                    d = int(d_ch)
                    if 1 <= d <= max_diff:
                        return (d, "H")
    split_ths = sorted(
        {min(st, max(line_th, int(peak * 0.45))) for st in (65, 95, 120)}
        | {65, 95, 120}
    )
    for split_th in split_ths:
        if split_th >= peak:
            continue
        boxes = segment_text_line(
            fg_tight, thresh=line_th, do_strip=False, split_thresh=split_th
        )
        if len(boxes) == 2:
            b0, b1 = boxes[0], boxes[1]
            lw = b0[2] - b0[0]
            lh = b0[3] - b0[1]
            arrow_ok = (
                _is_double_arrow(fg_tight.crop(b0), "V")
                if require_arrow
                else (lw / max(1, lh) < 0.85)
            )
            if not arrow_ok:
                continue
            b1_im = _crop_tight_fg(fg_tight.crop(b1), thresh=crop_th)
            if b1_im is None:
                continue
            if require_arrow:
                b1_lines = find_text_lines(
                    b1_im,
                    thresh=line_th,
                    min_line_height=max(4, int(b1_im.size[1] * 0.15)),
                )
                if len(b1_lines) != 1 or b1_im.size[0] / max(1, b1_im.size[1]) > 1.15:
                    continue
            d_ch, d_sc = recognize_board_glyph(b1_im, allow_question=False)
            if d_ch.isdigit() and d_sc > 0.35:
                d = int(d_ch)
                if 1 <= d <= max_diff:
                    return (d, "V")
    if not require_arrow and len(v_lines) == 1:
        ch_d, sc_d = recognize_board_glyph(fg_tight, allow_question=False)
        if ch_d == "0" and sc_d > 0.40:
            return (0, None)
    return None


def _extract_hash_subscript_and_main(
    fg_full: Image.Image,
) -> tuple[Image.Image | None, Image.Image | None]:
    """Split a normalized `[#]` / `[#']` cell foreground image into `(subscript_crop, main_crop)`.

    Supports both single-rule subscripts (`N`, `W`, `X'`) and multi-rule
    subscripts (`MX`, `LX'`, `LMK`, etc.) positioned in the bottom-right band.
    """
    iw, ih = fg_full.size
    raw = fg_full.tobytes()
    sx0 = int(iw * 0.20)
    sy0 = int(ih * 0.755)
    sw, sh = iw - sx0, ih - sy0
    if sw <= 2 or sh <= 2:
        return None, None

    # Build subscript-band mask and surgically sever any main-digit strokes
    # descending from above `sy0` into the upper interface rows (`y < 0.795 * ih`).
    leak_rows = min(sh, max(1, int(ih * 0.795) - sy0))
    direct_leak_rows = min(leak_rows, max(2, int(ih * 0.780) - sy0))
    sub_mask = [
        1 if raw[(sy0 + y) * iw + (sx0 + x)] > 30 else 0
        for y in range(sh)
        for x in range(sw)
    ]
    if sy0 >= 2:
        leak_stack: list[int] = []
        for x in range(sw):
            gx = sx0 + x
            if sub_mask[x] and raw[(sy0 - 1) * iw + gx] > 30 and raw[(sy0 - 2) * iw + gx] > 30:
                # Clear vertical continuation of main-digit strokes (e.g. the bottom
                # bar of `2` above `W'`) within the direct interface band even when
                # a subscript glyph sits underneath in the same column.
                for y in range(direct_leak_rows):
                    idx_yx = y * sw + x
                    if not sub_mask[idx_yx]:
                        break
                    sub_mask[idx_yx] = 0
                    leak_stack.append(idx_yx)
        while leak_stack:
            cur = leak_stack.pop()
            cy, cx = divmod(cur, sw)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < sw and 0 <= ny < leak_rows:
                    ni = ny * sw + nx
                    if sub_mask[ni]:
                        # Don't bleed horizontally into a subscript letter that extends
                        # all the way to the bottom baseline in this column.
                        col_deep = any(
                            sub_mask[ry * sw + nx]
                            for ry in range(leak_rows, sh)
                        )
                        if not col_deep:
                            sub_mask[ni] = 0
                            leak_stack.append(ni)

    # Extract 8-connected components inside the bottom band
    vis = [0] * (sw * sh)
    comps: list[tuple[int, int, int, int, int, list[int]]] = []
    for idx in range(sw * sh):
        if sub_mask[idx] and not vis[idx]:
            st = [idx]
            vis[idx] = 1
            mnx, mny, mxx, mxy = sw, sh, -1, -1
            pixels: list[int] = []
            while st:
                cur = st.pop()
                pixels.append(cur)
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
            comps.append((mnx, mny, mxx + 1, mxy + 1, len(pixels), pixels))

    min_letter_area = max(5, int(iw * ih * 0.0012))
    min_letter_h = max(5, int(sh * 0.50))

    # Subscript letters sit flush with the bottom baseline (gy1 >= 0.94*ih),
    # cleanly separating them from main digits (including 2-row Wall clues at <=0.92*ih).
    # If a descending main-digit stroke (e.g. the lower bowl of `3` in a 2-row `[W]`
    # clue) touches the left edge of a subscript letter (e.g. `W`) below `leak_rows`,
    # trim the merged main-digit overhang at the vertical intensity valley so both the
    # subscript and the main digit remain intact.
    letter_cands: list[tuple[int, int, int, int, int, list[int]]] = []
    for comp in comps:
        mnx, mny, mxx, mxy, area, pixels = comp
        if not (
            area >= min_letter_area
            and (mxy - mny) >= min_letter_h
            and (sy0 + mxy) >= ih * 0.94
        ):
            continue
        sub_h = mxy - mny
        base_y = max(mny, mxy - max(1, int(sub_h * 0.15)))
        base_xs = [p % sw for p in pixels if p // sw >= base_y]
        if base_xs:
            base_x0 = min(base_xs)
            overhang = base_x0 - mnx
            if overhang > max(3, int(sub_h * 0.55)) and sy0 >= 2:
                has_main_descent = any(
                    raw[(sy0 - 1) * iw + (sx0 + x)] > 30
                    and raw[(sy0 - 2) * iw + (sx0 + x)] > 30
                    for x in range(mnx, base_x0)
                )
                if has_main_descent:
                    x_lo = max(mnx + 1, base_x0 - max(2, int(round(sub_h * 0.50))))
                    x_hi = base_x0
                    col_sums: dict[int, int] = {}
                    for p in pixels:
                        py, px = divmod(p, sw)
                        if x_lo <= px <= x_hi:
                            col_sums[px] = col_sums.get(px, 0) + raw[(sy0 + py) * iw + (sx0 + px)]
                    cut_x = min(
                        range(x_lo, x_hi + 1),
                        key=lambda x: (
                            1
                            if (
                                raw[(sy0 - 1) * iw + (sx0 + x)] > 30
                                and raw[(sy0 - 2) * iw + (sx0 + x)] > 30
                            )
                            else 0,
                            col_sums.get(x, 0),
                            -x,
                        ),
                    )
                    trimmed = [p for p in pixels if (p % sw) >= cut_x]
                    if len(trimmed) >= min_letter_area:
                        txs = [p % sw for p in trimmed]
                        tys = [p // sw for p in trimmed]
                        if (max(tys) + 1 - min(tys)) >= min_letter_h:
                            comp = (
                                min(txs),
                                min(tys),
                                max(txs) + 1,
                                max(tys) + 1,
                                len(trimmed),
                                trimmed,
                            )
        letter_cands.append(comp)

    kept: list[tuple[int, int, int, int, int, list[int]]] = []
    if letter_cands:
        # Walk right-to-left from the rightmost letter anchored near the right cell edge
        letter_cands.sort(key=lambda c: c[2], reverse=True)
        if sx0 + letter_cands[0][2] >= iw * 0.80:
            kept.append(letter_cands[0])
            leftmost = letter_cands[0][0]
            max_hgap = max(6, int(sh * 0.85))
            for cand in letter_cands[1:]:
                if leftmost - cand[2] <= max_hgap:
                    kept.append(cand)
                    if cand[0] < leftmost:
                        leftmost = cand[0]

        # Attach any prime mark (') sitting in the upper-right of a kept subscript letter
        if kept:
            kept_ids = {id(c) for c in kept}
            for comp in comps:
                if id(comp) in kept_ids:
                    continue
                mnx, mny, mxx, mxy, area, _px = comp
                bw, bh = mxx - mnx, mxy - mny
                if (
                    area >= 3
                    and bh <= sh * 0.65
                    and mxy <= sh * 0.78
                    and bw <= sh * 0.62
                ):
                    for lc in kept:
                        if lc[2] - 1 <= mnx <= lc[2] + max(4, int(sh * 0.55)):
                            kept.append(comp)
                            kept_ids.add(id(comp))
                            break

    if not kept:
        # Fallback to traditional bottom-right corner component selection
        fallback = [
            comp
            for comp in comps
            if comp[4] >= 6 and (sx0 + comp[0]) >= iw * 0.64 and (sy0 + comp[3]) >= ih * 0.88
        ]
        if fallback:
            kept = fallback
        else:
            corner_comps = [comp for comp in comps if comp[4] >= 6 and (sx0 + comp[0]) >= iw * 0.64]
            if corner_comps:
                kept = [max(corner_comps, key=lambda t: t[4])]

    if not kept:
        return None, None

    kept_mask = bytearray(sw * sh)
    for comp in kept:
        for p in comp[5]:
            kept_mask[p] = 1

    bx0 = sx0 + min(b[0] for b in kept)
    by0 = sy0 + min(b[1] for b in kept)
    bx1 = sx0 + max(b[2] for b in kept)
    by1 = sy0 + max(b[3] for b in kept)
    sub_w = bx1 - bx0
    sub_h = by1 - by0
    sub_buf = bytearray(sub_w * sub_h)
    for gy in range(by0, by1):
        my = gy - sy0
        dst = (gy - by0) * sub_w
        for gx in range(bx0, bx1):
            mx = gx - sx0
            if kept_mask[my * sw + mx]:
                sub_buf[dst + (gx - bx0)] = raw[gy * iw + gx]
    sub_crop = Image.frombytes("L", (sub_w, sub_h), bytes(sub_buf))

    # Zero out kept subscript pixels plus their halo (including 2px above `by0`
    # when not connected to main-digit strokes, so faint halo pixels around 'V'
    # at 1920x1080 never stretch `main_tight` while preserving stems like '4' above 'MX').
    main_buf = bytearray(raw)
    for my in range(sh):
        gy = sy0 + my
        row_off = gy * iw
        for mx in range(sw):
            if kept_mask[my * sw + mx]:
                main_buf[row_off + sx0 + mx] = 0
    hx0 = bx0
    hy0 = max(0, by0 - 2)
    for gy in range(hy0, ih):
        row_off = gy * iw
        above_check = gy < sy0
        for gx in range(hx0, iw):
            if above_check and gy >= 2 and raw[(gy - 2) * iw + gx] > 30:
                continue
            main_buf[row_off + gx] = 0
    main_im = Image.frombytes("L", (iw, ih), bytes(main_buf))
    main_tight = _crop_tight_fg(main_im, thresh=35)
    return sub_crop, main_tight


_PRIME_UPGRADE: dict[RuleId, RuleId] = {
    RuleId.E: RuleId.E_PRIME,
    RuleId.W: RuleId.W_PRIME,
    RuleId.X: RuleId.X_PRIME,
}

_MV1_HASH_SUBSCRIPT_MAP: dict[str, RuleId] = {
    "E": RuleId.E,
    "K": RuleId.K,
    "L": RuleId.L,
    "M": RuleId.M,
    "N": RuleId.N,
    "P": RuleId.P,
    "W": RuleId.W,
    "X": RuleId.X,
}
_MV1_HASH_SUB_CHARS: frozenset[str] = frozenset(_MV1_HASH_SUBSCRIPT_MAP)

_MV2_HASH_SUBSCRIPT_MAP: dict[str, RuleId] = {
    "V": RuleId.V,
    "A": RuleId.R2A,
    "D": RuleId.R2D,
    "M": RuleId.R2M,
    "P": RuleId.R2P,
    "X": RuleId.R2X,
}
_MV2_PREFIXED_SUB_CHARS: frozenset[str] = frozenset({"A", "D", "M", "P", "X"})

_UNAMBIGUOUS_MIXED_SUBSCRIPT_MAP: dict[str, RuleId] = {
    "V": RuleId.V,
    "E": RuleId.E,
    "K": RuleId.K,
    "L": RuleId.L,
    "N": RuleId.N,
    "W": RuleId.W,
    "A": RuleId.R2A,
    "D": RuleId.R2D,
}

_MV2_HASH_PRIME_UPGRADE: dict[RuleId, RuleId] = {
    RuleId.R2D: RuleId.R2D_PRIME,
    RuleId.R2X: RuleId.R2X_PRIME,
}

_MIXED_HASH_PRIME_UPGRADE: dict[RuleId, RuleId] = {
    **_PRIME_UPGRADE,
    **_MV2_HASH_PRIME_UPGRADE,
}

_MV1_PER_CELL_RULES: frozenset[RuleId] = frozenset(
    {
        RuleId.E,
        RuleId.E_PRIME,
        RuleId.K,
        RuleId.L,
        RuleId.M,
        RuleId.N,
        RuleId.P,
        RuleId.W,
        RuleId.W_PRIME,
        RuleId.X,
        RuleId.X_PRIME,
    }
)


def _parse_subscript_rules_with(
    sub_crop: Image.Image,
    recognizer,
    code_map: dict[str, RuleId],
    prime_upgrade: dict[RuleId, RuleId],
) -> tuple[tuple[RuleId, ...], str]:
    """Recognize one or more bottom-right subscript rule tags using the given recognizer/code map."""
    sub_w, sub_h = sub_crop.size
    if sub_w <= 1 or sub_h <= 1:
        return (), ""

    best_rules: tuple[RuleId, ...] = ()
    best_score = -1.0
    last_label = ""

    # Candidate 0: whole-crop single-letter match (prevents thin 720p strokes like
    # 'M'/'W' from over-splitting when the subscript is a single letter).
    if sub_w / max(1, sub_h) <= 1.75:
        w_ch, w_sc = recognizer(sub_crop)
        last_label = w_ch
        if w_ch and w_sc > 0.35 and w_ch in code_map:
            best_rules = (code_map[w_ch],)
            best_score = w_sc

    for split_th in (45, 65, 85, 105, 130):
        raw_boxes = segment_text_line(sub_crop, thresh=30, do_strip=False, split_thresh=split_th)
        min_box_h = max(2, int(sub_h * 0.20))
        boxes = [b for b in raw_boxes if (b[3] - b[1]) >= min_box_h]
        if not boxes or len(boxes) > 5:
            continue
        # If any box is much wider than the widest single subscript letter ('W' ~1.57),
        # adjacent letters are likely merged; prefer a higher split threshold if possible.
        has_wide = any((b[2] - b[0]) / max(1, sub_h) > 1.90 for b in boxes)

        parsed: list[RuleId] = []
        scores: list[float] = []
        ok = True
        label_parts: list[str] = []
        has_prime = False
        for x0, y0, x1, y1 in boxes:
            bw, bh = x1 - x0, y1 - y0
            # Check prime mark (`'`) in upper-right after an upgradeable rule letter
            if (
                parsed
                and parsed[-1] in prime_upgrade
                and bh <= sub_h * 0.65
                and y1 <= sub_h * 0.78
                and bw <= sub_h * 0.65
            ):
                parsed[-1] = prime_upgrade[parsed[-1]]
                label_parts.append("'")
                has_prime = True
                continue
            ch, sc = recognizer(sub_crop.crop((x0, y0, x1, y1)))
            label_parts.append(ch or "?")
            if not ch or sc <= 0.35 or ch not in code_map:
                ok = False
                break
            rid = code_map[ch]
            if rid not in parsed:
                parsed.append(rid)
            scores.append(sc)

        if not last_label:
            last_label = "".join(label_parts)
        if ok and parsed and scores:
            avg_sc = sum(scores) / len(scores)
            # Strongly prefer clean non-merged splits and explicit prime/multi-rule matches
            rank_sc = avg_sc - (0.25 if has_wide else 0.0) + (0.05 if (has_prime or len(parsed) > 1) else 0.0)
            if rank_sc > best_score:
                best_score = rank_sc
                best_rules = tuple(parsed)
                last_label = "".join(r.value for r in best_rules)
            if not has_wide and (len(parsed) > 1 or has_prime) and avg_sc > 0.65:
                break

    if best_rules:
        return best_rules, "".join(r.value for r in best_rules)
    return (), last_label


def _parse_hash_subscript_rules(sub_crop: Image.Image) -> tuple[tuple[RuleId, ...], str]:
    """Recognize one or more MV1 `[#]` / `[#']` subscript rules (e.g. `N`, `X'`, `MX`, `LX'`)."""
    return _parse_subscript_rules_with(
        sub_crop, recognize_hash_subscript, VALID_RULE_CODES, _PRIME_UPGRADE
    )


def _parse_mv2_hash_subscript_rules(sub_crop: Image.Image) -> tuple[tuple[RuleId, ...], str]:
    """Recognize one or more MV2 `[2#]` subscript rules (e.g. `V`, `M`, `D`, `X`, `A`, `P`, `D'`, `X'`)."""
    return _parse_subscript_rules_with(
        sub_crop,
        recognize_mv2_hash_subscript,
        _MV2_HASH_SUBSCRIPT_MAP,
        _MV2_HASH_PRIME_UPGRADE,
    )


def _parse_mixed_hash_subscript_rules(
    sub_crop: Image.Image,
    *,
    allow_mv2: bool = True,
) -> tuple[tuple[RuleId, ...], str]:
    """Recognize `[1#][2#]` mixed-game (or `1`-prefixed `[1#]`) subscript rules.

    Supports Vanilla (`V`), `1`-prefixed MV1 rules (`1M`, `1L`, `1W`, `1W'`, `1N`, `1X`, `1X'`,
    `1P`, `1E`, `1E'`, `1K`), `2`-prefixed MV2 rules (`2X`, `2X'`, `2D`, `2D'`, `2A`, `2M`, `2P`),
    unambiguous unprefixed letters, and multi-rule sequences.
    """
    sub_w, sub_h = sub_crop.size
    if sub_w <= 1 or sub_h <= 1:
        return (), ""

    if allow_mv2:
        unprefixed_map = _UNAMBIGUOUS_MIXED_SUBSCRIPT_MAP
        prefix_digits = frozenset({"1", "2"})
        prime_upgrade = _MIXED_HASH_PRIME_UPGRADE
    else:
        unprefixed_map = {"V": RuleId.V, **_MV1_HASH_SUBSCRIPT_MAP}
        prefix_digits = frozenset({"1"})
        prime_upgrade = _PRIME_UPGRADE
    unprefixed_chars = frozenset(unprefixed_map)
    first_with_prefix_chars = unprefixed_chars | prefix_digits

    best_rules: tuple[RuleId, ...] = ()
    best_score = -1.0
    last_label = ""

    # Candidate 0: whole-crop single-glyph match (only valid for unprefixed unambiguous letters like `V`).
    if sub_w / max(1, sub_h) <= 1.75:
        w_ch, w_sc = recognize_mixed_hash_subscript(sub_crop, allowed_chars=unprefixed_chars)
        last_label = w_ch
        if w_ch and w_sc > 0.35 and w_ch in unprefixed_map:
            best_rules = (unprefixed_map[w_ch],)
            best_score = w_sc

    for split_th in (45, 65, 85, 105, 130, 155):
        raw_boxes = segment_text_line(sub_crop, thresh=30, do_strip=False, split_thresh=split_th)
        min_box_h = max(2, int(sub_h * 0.20))
        boxes = [b for b in raw_boxes if (b[3] - b[1]) >= min_box_h]
        if not boxes or len(boxes) > 6:
            continue
        has_wide = any((b[2] - b[0]) / max(1, sub_h) > 1.90 for b in boxes)

        parsed: list[RuleId] = []
        scores: list[float] = []
        ok = True
        label_parts: list[str] = []
        has_prime = False
        has_prefix = False
        pending_prefix: str | None = None
        n_boxes = len(boxes)

        for bi, (x0, y0, x1, y1) in enumerate(boxes):
            bw, bh = x1 - x0, y1 - y0
            if (
                pending_prefix is None
                and parsed
                and parsed[-1] in prime_upgrade
                and bh <= sub_h * 0.65
                and y1 <= sub_h * 0.78
                and bw <= sub_h * 0.65
            ):
                parsed[-1] = prime_upgrade[parsed[-1]]
                label_parts.append("'")
                has_prime = True
                continue

            g = sub_crop.crop((x0, y0, x1, y1))
            if pending_prefix == "1":
                ch, sc = recognize_mixed_hash_subscript(g, allowed_chars=_MV1_HASH_SUB_CHARS)
                label_parts.append(ch or "?")
                if not ch or sc <= 0.35 or ch not in _MV1_HASH_SUBSCRIPT_MAP:
                    ok = False
                    break
                rid = _MV1_HASH_SUBSCRIPT_MAP[ch]
                if rid not in parsed:
                    parsed.append(rid)
                scores.append(sc)
                pending_prefix = None
                has_prefix = True
            elif pending_prefix == "2":
                ch, sc = recognize_mixed_hash_subscript(g, allowed_chars=_MV2_PREFIXED_SUB_CHARS)
                label_parts.append(ch or "?")
                if not ch or sc <= 0.35 or ch not in _MV2_HASH_SUBSCRIPT_MAP:
                    ok = False
                    break
                rid = _MV2_HASH_SUBSCRIPT_MAP[ch]
                if rid not in parsed:
                    parsed.append(rid)
                scores.append(sc)
                pending_prefix = None
                has_prefix = True
            else:
                allowed = first_with_prefix_chars if bi + 1 < n_boxes else unprefixed_chars
                ch, sc = recognize_mixed_hash_subscript(g, allowed_chars=allowed)
                label_parts.append(ch or "?")
                if not ch or sc <= 0.35:
                    ok = False
                    break
                if ch in prefix_digits:
                    pending_prefix = ch
                    scores.append(sc)
                elif ch in unprefixed_map:
                    rid = unprefixed_map[ch]
                    if rid not in parsed:
                        parsed.append(rid)
                    scores.append(sc)
                else:
                    ok = False
                    break

        if pending_prefix is not None:
            ok = False
        if not last_label:
            last_label = "".join(label_parts)
        if ok and parsed and scores:
            avg_sc = sum(scores) / len(scores)
            bonus = 0.08 if has_prefix else (0.05 if (has_prime or len(parsed) > 1) else 0.0)
            rank_sc = avg_sc - (0.25 if has_wide else 0.0) + bonus
            if rank_sc > best_score:
                best_score = rank_sc
                best_rules = tuple(parsed)
                last_label = "".join(r.value for r in best_rules)
            if not has_wide and (has_prefix or has_prime or len(parsed) > 1) and avg_sc > 0.65:
                break

    if best_rules:
        return best_rules, "".join(r.value for r in best_rules)
    return (), last_label


def _extract_2l_superscript_parts(
    fg_full: Image.Image,
) -> tuple[Image.Image | None, Image.Image | None, Image.Image | None]:
    """Split a `[2L]` cell foreground into `(superscript_crop, main_tight, main_full)`.

    Extracts an upper-right `?` (undecided) or `±` (confirmed liar) superscript both
    when horizontally separated from a single digit and when positioned directly above
    the rightmost digit in two-digit `[2L][2X]` / `[2L][2A]` or 2-row `[2L][1W]` clues,
    erasing only the superscript's connected pixels from `main_full`.
    """
    iw, ih = fg_full.size
    if iw <= 4 or ih <= 4:
        return None, None, None
    raw = fg_full.tobytes()

    # Genuine [2L] superscripts sit anchored in the upper-right crown
    # (x >= 0.70 * iw, y < 0.22 * ih), well above plain single- and two-digit clues.
    crown_x0 = int(iw * 0.70)
    crown_y1 = max(3, int(ih * 0.22))
    crown_px = sum(
        1
        for y in range(crown_y1)
        for x in range(crown_x0, iw)
        if raw[y * iw + x] > 30
    )
    if crown_px < max(6, int(iw * ih * 0.006)):
        return None, None, None

    peak_fg = max(raw)
    strong_th = max(35, int(peak_fg * 0.35))

    # Upper-right search band covering the full height of '?' (hook + dot) and '±'
    sx0 = int(iw * 0.68)
    sy1 = min(ih, max(crown_y1 + 2, int(ih * 0.35)))
    sw, sh = iw - sx0, sy1
    if sw <= 2 or sh <= 2:
        return None, None, None

    sup_mask = [
        1 if raw[y * iw + (sx0 + x)] > 30 else 0
        for y in range(sh)
        for x in range(sw)
    ]

    # Surgically sever any main-digit strokes intruding upward from y >= sy1 into the
    # lower interface rows (y >= leak_y0), preserving superscript columns that extend
    # upward into the crown (y < leak_y0).
    leak_y0 = max(crown_y1, int(ih * 0.30))
    strong_up_th = max(strong_th, int(peak_fg * 0.45))
    if sy1 + 1 < ih and leak_y0 < sh:
        leak_stack: list[int] = []
        for x in range(sw):
            gx = sx0 + x
            bot_idx = (sh - 1) * sw + x
            if (
                sup_mask[bot_idx]
                and raw[sy1 * iw + gx] > strong_th
                and raw[(sy1 + 1) * iw + gx] > strong_th
            ):
                sup_mask[bot_idx] = 0
                leak_stack.append(bot_idx)
        while leak_stack:
            cur = leak_stack.pop()
            cy, cx = divmod(cur, sw)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < sw and leak_y0 <= ny < sh:
                    ni = ny * sw + nx
                    if sup_mask[ni]:
                        # Only protect a pixel that connects strongly upward into the
                        # crown (no blank or faint anti-aliased gap above it).
                        col_up = all(
                            raw[ry * iw + (sx0 + nx)] > strong_up_th
                            for ry in range(leak_y0 - 1, ny + 1)
                        )
                        if not col_up:
                            sup_mask[ni] = 0
                            leak_stack.append(ni)

    # Extract 8-connected components inside the upper-right band
    vis = [0] * (sw * sh)
    comps: list[tuple[int, int, int, int, int, list[int]]] = []
    for idx in range(sw * sh):
        if sup_mask[idx] and not vis[idx]:
            st = [idx]
            vis[idx] = 1
            mnx, mny, mxx, mxy = sw, sh, -1, -1
            pixels: list[int] = []
            while st:
                cur = st.pop()
                pixels.append(cur)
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
                            if sup_mask[ni] and not vis[ni]:
                                vis[ni] = 1
                                st.append(ni)
            comps.append((mnx, mny, mxx + 1, mxy + 1, len(pixels), pixels))

    # Anchor on components that start in the upper-right crown
    crown_comps = [
        comp
        for comp in comps
        if comp[1] < crown_y1 and comp[4] >= 4 and (sx0 + comp[2]) >= iw * 0.78
    ]
    if not crown_comps:
        return None, None, None

    # Attach any lower piece directly below the crown component ('?' dot or '±' minus bar)
    kept = list(crown_comps)
    kept_ids = {id(c) for c in kept}
    c_x0 = min(c[0] for c in kept)
    c_x1 = max(c[2] for c in kept)
    c_y1 = max(c[3] for c in kept)
    max_vgap = max(2, int(ih * 0.06))
    for comp in comps:
        if id(comp) in kept_ids:
            continue
        mnx, mny, mxx, mxy, area, _px = comp
        if (
            area >= 2
            and mny >= c_y1 - 1
            and mny <= c_y1 + max_vgap
            and mnx >= c_x0 - 2
            and mxx <= c_x1 + 2
        ):
            kept.append(comp)
            kept_ids.add(id(comp))

    kept_mask = bytearray(sw * sh)
    for comp in kept:
        for p in comp[5]:
            kept_mask[p] = 1

    bx0 = sx0 + min(c[0] for c in kept)
    by0 = min(c[1] for c in kept)
    bx1 = sx0 + max(c[2] for c in kept)
    by1 = max(c[3] for c in kept)
    sub_w = bx1 - bx0
    sub_h = by1 - by0
    sub_buf = bytearray(sub_w * sub_h)
    for gy in range(by0, by1):
        row_off = gy * iw
        dst = (gy - by0) * sub_w
        for gx in range(bx0, bx1):
            if kept_mask[gy * sw + (gx - sx0)]:
                sub_buf[dst + (gx - bx0)] = raw[row_off + gx]
    sup_crop = Image.frombytes("L", (sub_w, sub_h), bytes(sub_buf))

    main_buf = bytearray(raw)
    for gy in range(sh):
        row_off = gy * iw
        for mx in range(sw):
            if kept_mask[gy * sw + mx]:
                main_buf[row_off + sx0 + mx] = 0
    main_im = Image.frombytes("L", (iw, ih), bytes(main_buf))
    main_tight = _crop_tight_fg(main_im, thresh=35)
    return sup_crop, main_tight, main_im


def _extract_2l_superscript_and_main(
    fg_full: Image.Image,
) -> tuple[Image.Image | None, Image.Image | None]:
    """Split a `[2L]` cell foreground image into `(superscript_crop, main_tight)`."""
    sup_crop, main_tight, _main_full = _extract_2l_superscript_parts(fg_full)
    return sup_crop, main_tight


def _classify_2l_superscript(sup_img: Image.Image) -> str:
    """Distinguish a [2L] upper-right superscript: '±' (locked liar) vs '?' (undecided)."""
    sw, sh = sup_img.size
    if sw < 3 or sh < 4:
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

    # '±' has two full-width horizontal bars (middle '+' bar and bottom '-' bar)
    # and a roughly square aspect ratio (unlike a thin vertical digit fragment).
    # Check this before '?' template/topology matching because a separated '+' and '-'
    # also has a horizontal blank gap that mimics '?' topology.
    if sw >= 4 and (sw / sh) >= 0.50 and bot_max_w >= 0.75 and mid_max_w >= 0.75:
        return "±"
    s_ch, s_sc = recognize_board_glyph(sup_img, allow_radical=False, allow_question=True)
    # '?' has a narrow bottom dot and matches the '?' glyph template/topology.
    if sh >= 5 and ((s_ch == "?" and s_sc > 0.35) or bot_max_w < 0.65):
        return "?"
    return ""


def _measure_hash_right_bottom_pad(rgb_im: Image.Image, rect: Rect) -> tuple[int, int]:
    """Measure exact right/bottom grid-border thickness for flush MV2 Hashtag subscripts."""
    w, h = rect.w, rect.h
    max_pr = max(2, int(w * 0.055))
    max_pb = max(2, int(h * 0.055))
    if w <= max_pr + 4 or h <= max_pb + 4:
        return 1, 1
    gray = rgb_im.crop((rect.x, rect.y, rect.x + w, rect.y + h)).convert("L")

    ry0, ry1 = max(2, int(h * 0.22)), max(3, int(h * 0.58))
    ref_x = max(2, w - max_pr - 2)
    r_ref_vals = sorted(gray.getpixel((ref_x, y)) for y in range(ry0, ry1))
    r_bg = r_ref_vals[len(r_ref_vals) // 4]
    pad_right = max_pr
    for pr in range(1, max_pr + 1):
        cx = w - pr - 1
        vals = sorted(gray.getpixel((cx, y)) for y in range(ry0, ry1))
        if vals[len(vals) // 2] <= r_bg + 20:
            pad_right = pr
            break

    bx0, bx1 = max(2, int(w * 0.12)), max(3, int(w * 0.35))
    ref_y = max(2, h - max_pb - 2)
    b_ref_vals = sorted(gray.getpixel((x, ref_y)) for x in range(bx0, bx1))
    b_bg = b_ref_vals[len(b_ref_vals) // 4]
    pad_bottom = max_pb
    for pb in range(1, max_pb + 1):
        cy = h - pb - 1
        vals = sorted(gray.getpixel((x, cy)) for x in range(bx0, bx1))
        if vals[len(vals) // 2] <= b_bg + 20:
            pad_bottom = pb
            break
    return pad_right, pad_bottom


def _measure_cell_lr_pad(rgb_im: Image.Image, rect: Rect) -> tuple[int, int]:
    """Measure exact left/right grid-border thickness so wide [2P] clues aren't clipped."""
    w, h = rect.w, rect.h
    max_p = max(3, int(w * 0.08))
    if w <= 2 * max_p + 6 or h <= 10:
        fallback = max(2, int(w * 0.04))
        return fallback, fallback
    gray = rgb_im.crop((rect.x, rect.y, rect.x + w, rect.y + h)).convert("L")
    y0 = max(2, int(h * 0.12))
    y1 = min(h - 2, int(h * 0.88))
    if y1 - y0 < 4:
        fallback = max(2, int(w * 0.04))
        return fallback, fallback

    strip = max(2, int(h * 0.12))
    bg_ys = list(range(y0, min(y1, y0 + strip))) + list(range(max(y0, y1 - strip), y1))
    bg_samples = sorted(
        gray.getpixel((x, y))
        for y in bg_ys
        for x in range(max_p, w - max_p)
    )
    bg = bg_samples[len(bg_samples) // 4] if bg_samples else 0

    pad_left = max_p
    for x in range(0, max_p + 1):
        vals = sorted(gray.getpixel((x, y)) for y in range(y0, y1))
        if vals[len(vals) // 6] <= bg + 20:
            pad_left = x
            break

    pad_right = max_p
    for p in range(0, max_p + 1):
        x = w - 1 - p
        vals = sorted(gray.getpixel((x, y)) for y in range(y0, y1))
        if vals[len(vals) // 6] <= bg + 20:
            pad_right = p
            break

    return pad_left, pad_right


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
    is_2l = RuleId.R2L in rules or RuleId.R2L_PRIME in rules
    is_2e = RuleId.R2E in rules or RuleId.R2E_CARET in rules
    is_2e_caret = RuleId.R2E_CARET in rules
    is_2e_prime = RuleId.R2E_PRIME in rules
    is_2x = RuleId.R2X in rules
    is_2a = RuleId.R2A in rules
    is_hash = RuleId.HASH in rules
    is_2hash = RuleId.R2HASH in rules
    is_mixed_hash = is_hash and is_2hash
    is_tight_mv1 = any(
        rid in rules
        for rid in (RuleId.HASH, RuleId.W, RuleId.E_PRIME, RuleId.E, RuleId.M)
    )
    pad_top: int | None = None
    pad_bottom: int | None = None
    if is_mixed_hash or ((is_hash or is_2hash) and min(rect.w, rect.h) < 55):
        # MV2 `[1#][2#]` (and compact <55px Hashtag cells) place rule subscripts
        # flush against the bottom-right grid border; measure exact border thickness
        # so multi-char subscripts like `2M` or `1W` are never clipped.
        pad_left = max(3, int(rect.w * 0.05))
        pad_right, pad_bottom = _measure_hash_right_bottom_pad(rgb_im, rect)
        pad_top = max(3, int(rect.h * 0.05))
        pad_y = pad_top
    elif is_hash:
        # Preserve right-edge subscript strokes (`W` right arm and prime `'`)
        # while still trimming the 1-2px right cell border.
        pad_left = max(3, int(rect.w * 0.05))
        pad_right = max(2, int(rect.w * 0.02))
        pad_y = max(3, int(rect.h * 0.05))
    elif is_2hash:
        # Preserve wide left-edge glyphs (e.g. `√G` / `√10` in [2P]) and right-edge
        # subscripts while trimming the cell border.
        pad_left = max(3, int(rect.w * 0.04))
        pad_right = max(2, int(rect.w * 0.02))
        pad_y = max(3, int(rect.h * 0.05))
    elif is_tight_mv1:
        pad_left = pad_right = max(3, int(rect.w * 0.05))
        pad_y = max(3, int(rect.h * 0.05))
    elif is_2p and is_2l:
        pad_left, pad_right = _measure_cell_lr_pad(rgb_im, rect)
        pad_y = max(2, int(rect.h * 0.06))
    elif is_2p:
        pad_left, pad_right = _measure_cell_lr_pad(rgb_im, rect)
        pad_y = max(2, int(rect.h * 0.08))
    elif is_2l or (is_2x and is_2e):
        pad_left = pad_right = max(2, int(rect.w * 0.06))
        pad_y = max(2, int(rect.h * 0.06))
    elif is_2e_caret:
        # Preserve wide pipe-separated clues (`2|B`, `3|4`, `1|D`, `0|1`) while
        # clearing the cell border cleanly across low and high resolutions.
        pad_left = pad_right = max(2, int(round(rect.w * 0.055)))
        pad_y = max(3, int(round(rect.h * 0.07)))
    else:
        pad_left = pad_right = max(2, int(rect.w * 0.11))
        pad_y = max(2, int(rect.h * 0.11))
    # At lower resolutions (e.g. 1280x720), small fractional padding can touch the
    # anti-aliased grid border line; ensure at least 3px inset when cell is wide enough.
    # For [2P], left/right borders were already measured exactly above so wide 4-char
    # clues (e.g. `3√10`, `6√2`) are never clipped on the edges.
    if not (is_hash or is_2hash) and (is_2p or is_2l or (is_2x and is_2e)) and rect.w >= 40:
        if not is_2p:
            pad_left = max(pad_left, 3)
            pad_right = max(pad_right, 3)
        pad_y = max(pad_y, 3)
    if pad_top is None:
        pad_top = pad_y
    if pad_bottom is None:
        pad_bottom = pad_y
    crop_rgb = rgb_im.crop(
        (rect.x + pad_left, rect.y + pad_top, rect.x + rect.w - pad_right, rect.y + rect.h - pad_bottom)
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
    bg_lum = ring[len(ring) // 4] if (is_hash or is_2hash) else ring[len(ring) // 2]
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

    # Rule [2E'] Self-Referential: unrevealed cells display a dim, short, wide
    # coordinate tag like `A=0` .. `E=4` across the middle of the cell.
    if is_2e_prime:
        rel_h = (max_y - min_y + 1) / ch
        bbox_aspect = (max_x - min_x + 1) / max(1, max_y - min_y + 1)
        if rel_h < 0.40 and bbox_aspect > 1.45 and (peak_lum - bg_lum) < 150:
            return Cell(row=r, col=c, state=CellState.UNREVEALED, colored=colored)

    dimmed = peak_lum < 190
    fg_full = Image.frombytes("L", (cw, ch), bytes(fg_bytes))
    fg_tight = fg_full.crop((min_x, min_y, max_x + 1, max_y + 1))

    # Hashtag modes: MV1 `[#]` / `[#']`, MV2 `[2#]`, and mixed MV1+MV2 `[1#][2#]`
    # (standalone or combined with [2E]/[2E^] Encrypted, [2L]/[2L'] Liar, or global rules).
    if is_hash or is_2hash:
        # If combined with [2L] Liar, peel off any upper-right `?`/`±` superscript before
        # checking unannotated clues or extracting the bottom-right rule subscript.
        sup_detected = ""
        work_full = fg_full
        work_tight = fg_tight
        if is_2l:
            sup_crop, main_no_sup, main_full_no_sup = _extract_2l_superscript_parts(fg_full)
            if (
                sup_crop is not None
                and main_no_sup is not None
                and main_full_no_sup is not None
            ):
                cand_sup = _classify_2l_superscript(sup_crop)
                if cand_sup in ("±", "?"):
                    sup_detected = cand_sup
                    work_full = main_full_no_sup
                    work_tight = main_no_sup
        liar_marked = sup_detected == "±"

        if is_hash:
            # Special case: 2-row 3- or 4-segment [W]/[1W] Wall clues (`1 1 / 2`,
            # `1 / 1 1`, `1 1 / 1 1`, etc.) fill the cell and may omit their
            # bottom-right `W` / `1W` annotation (especially in `[1#][2#]` where
            # `1W` is wide or under `[2L]` where `?`/`±` sits in the upper-right).
            if is_2e:
                wtoks_u = _parse_unannotated_encrypted_hash_wall(
                    work_tight, max_letters=max_letters, allow_liar=is_2l
                )
                if wtoks_u is not None:
                    wlen_u = (
                        tuple(sorted(int(t) for t in wtoks_u))
                        if all(t.isdigit() for t in wtoks_u)
                        else None
                    )
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        wall_lengths=wlen_u,
                        wall_tokens=wtoks_u,
                        cell_rule=RuleId.W,
                        cell_rules=(RuleId.W,),
                        raw_text=f"{' '.join(wtoks_u)}{sup_detected}_W",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            else:
                wt_u = _parse_unannotated_hash_wall(work_tight, allow_liar=is_2l)
                if wt_u is not None:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        wall_lengths=wt_u,
                        cell_rule=RuleId.W,
                        cell_rules=(RuleId.W,),
                        raw_text=f"{' '.join(str(d) for d in wt_u)}{sup_detected}_W",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            if not is_2e and not is_2l:
                # Special case: arrowed [E'] Eyesight' clues (`↔d` / `↕d`) omit their
                # bottom-right `E'` annotation in `[#]` / `[#']` (and `[+#]` / `[+#']`).
                ep_res = _parse_eyesight_prime_clue(
                    fg_tight, max_diff=max(grid.rows, grid.cols) * 2, require_arrow=True
                )
                if ep_res is not None:
                    val, cdir = ep_res
                    prefix = "↕" if cdir == "V" else "↔"
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=val,
                        clue_dir=cdir,
                        cell_rule=RuleId.E_PRIME,
                        cell_rules=(RuleId.E_PRIME,),
                        raw_text=f"{prefix}{val}_E'",
                        colored=colored,
                        dimmed=dimmed,
                    )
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

        sub_crop, main_tight = _extract_hash_subscript_and_main(work_full)
        if sub_crop is None or main_tight is None:
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text="hash2_split_fail" if (is_2hash and not is_hash) else "hash_split_fail",
                colored=colored,
                dimmed=dimmed,
            )
        if is_mixed_hash:
            cell_rules, sub_label = _parse_mixed_hash_subscript_rules(sub_crop, allow_mv2=True)
        elif is_2hash:
            cell_rules, sub_label = _parse_mv2_hash_subscript_rules(sub_crop)
        elif any(rid.value.startswith("2") for rid in rules):
            cell_rules, sub_label = _parse_mixed_hash_subscript_rules(sub_crop, allow_mv2=False)
        else:
            cell_rules, sub_label = _parse_hash_subscript_rules(sub_crop)
        if not cell_rules:
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text=f"sub2:{sub_label}" if (is_2hash and not is_hash) else f"sub:{sub_label}",
                colored=colored,
                dimmed=dimmed,
            )
        single_rule = cell_rules[0] if len(cell_rules) == 1 else None
        rule_set = set(cell_rules)

        if RuleId.R2X in rule_set:
            for split_th in (70, 80, 110, 135):
                boxes = segment_text_line(
                    main_tight, thresh=70, do_strip=False, split_thresh=split_th
                )
                if len(boxes) == 2:
                    if is_2e:
                        t1, s1 = recognize_board_encrypted_glyph(
                            main_tight.crop(boxes[0]), max_letters=max_letters
                        )
                        t2, s2 = recognize_board_encrypted_glyph(
                            main_tight.crop(boxes[1]), max_letters=max_letters
                        )
                        if t1 and t2 and s1 > 0.35 and s2 > 0.35:
                            pair_ints = (
                                (int(t1), int(t2))
                                if (t1.isdigit() and t2.isdigit())
                                else None
                            )
                            return Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_pair=pair_ints,
                                clue_pair_tokens=(t1, t2),
                                cell_rule=single_rule,
                                cell_rules=cell_rules,
                                raw_text=f"{t1}{t2}{sup_detected}_{sub_label}",
                                colored=colored,
                                dimmed=dimmed,
                                liar_marked=liar_marked,
                            )
                    else:
                        d1, s1 = recognize_board_glyph(
                            main_tight.crop(boxes[0]), allow_question=False
                        )
                        d2, s2 = recognize_board_glyph(
                            main_tight.crop(boxes[1]), allow_question=False
                        )
                        if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                            return Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_pair=(int(d1), int(d2)),
                                cell_rule=single_rule,
                                cell_rules=cell_rules,
                                raw_text=f"{d1}{d2}{sup_detected}_{sub_label}",
                                colored=colored,
                                dimmed=dimmed,
                                liar_marked=liar_marked,
                            )
        elif RuleId.R2P in rule_set:
            achievable = (
                valid_product_sqs
                if valid_product_sqs is not None
                else _achievable_product_squares(grid.rows, grid.cols)
            )
            if is_2e:
                parsed_e = _parse_encrypted_2p_expression(
                    main_tight, achievable, max_letters=max_letters
                )
                if parsed_e is not None:
                    psq_e, ptoks_e, expr_text = parsed_e
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        product_sq=psq_e,
                        product_tokens=ptoks_e,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{expr_text}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            else:
                parsed = _parse_2p_expression(
                    main_tight, achievable, allow_liar_offset=is_2l
                )
                if parsed is not None:
                    psq, poff, expr_text = parsed
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        product_sq=psq,
                        product_offset=poff,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{expr_text}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
        elif RuleId.R2A in rule_set:
            if is_2e:
                if is_2e_caret:
                    pipe_toks = _parse_2ecaret_pipe_clue(
                        main_tight, max_letters=max_letters, allow_multi_digit=True
                    )
                    if pipe_toks is not None:
                        return Cell(
                            row=r,
                            col=c,
                            state=CellState.CLUE,
                            clue_options=pipe_toks,
                            cell_rule=single_rule,
                            cell_rules=cell_rules,
                            raw_text=f"{pipe_toks[0]}|{pipe_toks[1]}{sup_detected}_{sub_label}",
                            colored=colored,
                            dimmed=dimmed,
                            liar_marked=liar_marked,
                        )
                val = _parse_multi_digit_clue(main_tight, max_val=64)
                if val is not None and val >= 10:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=val,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{val}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
                ch_e, sc_e = recognize_board_encrypted_glyph(
                    main_tight, max_letters=max_letters
                )
                if ch_e and sc_e > 0.35:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=int(ch_e) if ch_e.isdigit() else None,
                        clue_letter=None if ch_e.isdigit() else ch_e,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{ch_e}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            else:
                val = _parse_multi_digit_clue(main_tight, max_val=64)
                if val is not None:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=val,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{val}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
        elif RuleId.W in rule_set:
            if is_2e:
                wtoks = _parse_encrypted_wall_clue(main_tight, max_letters=max_letters)
                if wtoks is not None:
                    wlen = (
                        tuple(sorted(int(t) for t in wtoks))
                        if all(t.isdigit() for t in wtoks)
                        else None
                    )
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        wall_lengths=wlen,
                        wall_tokens=wtoks,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{' '.join(wtoks)}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            else:
                wt = _parse_wall_clue(main_tight, allow_liar=is_2l)
                if wt is not None:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        wall_lengths=wt,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{' '.join(str(d) for d in wt)}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
        elif RuleId.E_PRIME in rule_set:
            if is_2e:
                ep_e = _parse_encrypted_eyesight_prime_clue(
                    main_tight,
                    max_diff=max(grid.rows, grid.cols) * 2,
                    max_letters=max_letters,
                )
                if ep_e is not None:
                    ev, el, cdir = ep_e
                    prefix = "↕" if cdir == "V" else ("↔" if cdir == "H" else "")
                    tok_s = str(ev) if ev is not None else (el or "")
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=ev,
                        clue_letter=el,
                        clue_dir=cdir,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{prefix}{tok_s}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            else:
                res = _parse_eyesight_prime_clue(
                    main_tight, max_diff=max(grid.rows, grid.cols) * 2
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
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{prefix}{val}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
        elif is_2e:
            allow_md = RuleId.E in rule_set or RuleId.M in rule_set
            if is_2e_caret:
                pipe_toks = _parse_2ecaret_pipe_clue(
                    main_tight, max_letters=max_letters, allow_multi_digit=allow_md
                )
                if pipe_toks is not None:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_options=pipe_toks,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{pipe_toks[0]}|{pipe_toks[1]}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            if allow_md:
                val = _parse_multi_digit_clue(
                    main_tight, max_val=20 if RuleId.M in rule_set else grid.rows + grid.cols
                )
                if val is not None and val >= 10:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=val,
                        cell_rule=single_rule,
                        cell_rules=cell_rules,
                        raw_text=f"{val}{sup_detected}_{sub_label}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=liar_marked,
                    )
            allow_all_d = (not is_2hash) or bool(rule_set & _MV1_PER_CELL_RULES)
            ch_e, sc_e = recognize_board_encrypted_glyph(
                main_tight, max_letters=max_letters, allow_all_digits=allow_all_d
            )
            if ch_e and sc_e > 0.35:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=int(ch_e) if ch_e.isdigit() else None,
                    clue_letter=None if ch_e.isdigit() else ch_e,
                    cell_rule=single_rule,
                    cell_rules=cell_rules,
                    raw_text=f"{ch_e}{sup_detected}_{sub_label}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=liar_marked,
                )
        elif RuleId.E in rule_set:
            val = _parse_multi_digit_clue(main_tight, max_val=grid.rows + grid.cols)
            if val is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=val,
                    cell_rule=single_rule,
                    cell_rules=cell_rules,
                    raw_text=f"{val}{sup_detected}_{sub_label}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=liar_marked,
                )
        elif RuleId.M in rule_set:
            val = _parse_multi_digit_clue(main_tight, max_val=20)
            if val is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=val,
                    cell_rule=single_rule,
                    cell_rules=cell_rules,
                    raw_text=f"{val}{sup_detected}_{sub_label}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=liar_marked,
                )
        else:
            val = _parse_single_digit_clue(main_tight)
            if val is None and is_2l and RuleId.L in rule_set:
                val = _parse_multi_digit_clue(main_tight, max_val=10)
            if val is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=val,
                    cell_rule=single_rule,
                    cell_rules=cell_rules,
                    raw_text=f"{val}{sup_detected}_{sub_label}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=liar_marked,
                )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=f"main2_{sub_label}" if (is_2hash and not is_hash) else f"main_{sub_label}",
            colored=colored,
            dimmed=dimmed,
        )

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
            work_tight = fg_tight
            sup_detected = ""
            if is_2l:
                sup_crop, main_no_sup = _extract_2l_superscript_and_main(fg_full)
                if sup_crop is not None and main_no_sup is not None:
                    cand_sup = _classify_2l_superscript(sup_crop)
                    if cand_sup in ("±", "?"):
                        sup_detected = cand_sup
                        work_tight = main_no_sup
            for split_th in (70, 80, 110, 135):
                boxes = segment_text_line(work_tight, thresh=70, do_strip=False, split_thresh=split_th)
                if len(boxes) == 2:
                    t1, s1 = recognize_board_encrypted_glyph(
                        work_tight.crop(boxes[0]), max_letters=max_letters
                    )
                    t2, s2 = recognize_board_encrypted_glyph(
                        work_tight.crop(boxes[1]), max_letters=max_letters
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
                            raw_text=f"{t1}{t2}{sup_detected}",
                            colored=colored,
                            dimmed=dimmed,
                            liar_marked=(sup_detected == "±"),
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
            # [2L][2X]: two digits + optional upper-right '±' (confirmed liar) or '?' (undecided).
            # Extract upper-right corner superscript in 2D first so '?' / '±' positioned directly
            # above the rightmost digit is cleanly separated before horizontal segmentation.
            sup_crop, main_tight = _extract_2l_superscript_and_main(fg_full)
            sup_detected = ""
            if sup_crop is not None and main_tight is not None:
                sup_detected = _classify_2l_superscript(sup_crop)
                if sup_detected in ("±", "?"):
                    for split_th in (80, 110, 135, 70):
                        boxes = segment_text_line(
                            main_tight, thresh=80, do_strip=False, split_thresh=split_th
                        )
                        if len(boxes) == 2:
                            d1, s1 = recognize_board_glyph(
                                main_tight.crop(boxes[0]), allow_question=False
                            )
                            d2, s2 = recognize_board_glyph(
                                main_tight.crop(boxes[1]), allow_question=False
                            )
                            if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                                return Cell(
                                    row=r,
                                    col=c,
                                    state=CellState.CLUE,
                                    clue_pair=(int(d1), int(d2)),
                                    raw_text=f"{d1}{d2}{sup_detected}",
                                    colored=colored,
                                    dimmed=dimmed,
                                    liar_marked=(sup_detected == "±"),
                                )
            # Fallback for horizontally separated upper-right superscripts
            for split_th in (70, 95, 120, 140):
                boxes = segment_text_line(fg_tight, thresh=60, do_strip=False, split_thresh=split_th)
                if len(boxes) == 3:
                    b0, b1, b2 = boxes
                    main_h = max(b0[3] - b0[1], b1[3] - b1[1])
                    main_top = min(b0[1], b1[1])
                    b2_h = b2[3] - b2[1]
                    if b2[1] < main_top and b2_h <= main_h * 0.68 and b2[3] <= main_top + main_h * 0.55:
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
            if sup_detected in ("±", "?"):
                # Do not fall through and misread an unstripped superscript+digit as a plain pair
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.UNKNOWN,
                    raw_text=ch_q,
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

    # Rule [2P] Product (optionally combined with [2L] Liar): exact integer / radical parsing
    if is_2p:
        achievable = (
            valid_product_sqs
            if valid_product_sqs is not None
            else _achievable_product_squares(grid.rows, grid.cols)
        )
        if is_2l:
            # Extract upper-right '?' (undecided) or '±' (confirmed liar) superscript in 2D first
            # so wide clues like '2√2?' and narrow clues like '1?' never merge '?' into digits.
            sup_crop, main_tight = _extract_2l_superscript_and_main(fg_full)
            sup_detected = ""
            if sup_crop is not None and main_tight is not None:
                sup_detected = _classify_2l_superscript(sup_crop)
                if sup_detected in ("±", "?"):
                    parsed = _parse_2p_expression(
                        main_tight, achievable, allow_liar_offset=True
                    )
                    if parsed is not None:
                        psq, poff, expr_text = parsed
                        return Cell(
                            row=r,
                            col=c,
                            state=CellState.CLUE,
                            product_sq=psq,
                            product_offset=poff,
                            raw_text=f"{expr_text}{sup_detected}",
                            colored=colored,
                            dimmed=dimmed,
                            liar_marked=(sup_detected == "±"),
                        )
            ch_q, score_q = recognize_board_glyph(
                fg_tight, allow_radical=False, allow_question=True
            )
            if not sup_detected and ch_q == "?" and score_q > 0.35:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.HIDDEN_CLUE,
                    raw_text="?",
                    colored=colored,
                    dimmed=dimmed,
                )
            # Fallback for horizontally separated upper-right superscripts
            for split_th in (65, 95, 120, 145):
                boxes = segment_text_line(
                    fg_tight, thresh=55, do_strip=False, split_thresh=split_th
                )
                if len(boxes) >= 2:
                    main_boxes = boxes[:-1]
                    b_sup = boxes[-1]
                    main_h = max(b[3] - b[1] for b in main_boxes)
                    main_top = min(b[1] for b in main_boxes)
                    sup_h = b_sup[3] - b_sup[1]
                    if (
                        b_sup[1] < main_top
                        and sup_h <= main_h * 0.68
                        and b_sup[3] <= main_top + main_h * 0.55
                    ):
                        sup = _classify_2l_superscript(fg_tight.crop(b_sup))
                        if sup in ("±", "?"):
                            mx0 = min(b[0] for b in main_boxes)
                            my0 = min(b[1] for b in main_boxes)
                            mx1 = max(b[2] for b in main_boxes)
                            my1 = max(b[3] for b in main_boxes)
                            parsed = _parse_2p_expression(
                                fg_tight.crop((mx0, my0, mx1, my1)),
                                achievable,
                                allow_liar_offset=True,
                            )
                            if parsed is not None:
                                psq, poff, expr_text = parsed
                                return Cell(
                                    row=r,
                                    col=c,
                                    state=CellState.CLUE,
                                    product_sq=psq,
                                    product_offset=poff,
                                    raw_text=f"{expr_text}{sup}",
                                    colored=colored,
                                    dimmed=dimmed,
                                    liar_marked=(sup == "±"),
                                )
            if sup_detected in ("±", "?"):
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.UNKNOWN,
                    raw_text=ch_q,
                    colored=colored,
                    dimmed=dimmed,
                )
            parsed = _parse_2p_expression(fg_tight, achievable, allow_liar_offset=True)
            if parsed is not None:
                psq, poff, expr_text = parsed
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    product_sq=psq,
                    product_offset=poff,
                    raw_text=expr_text,
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=False,
                )
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text=ch_q,
                colored=colored,
                dimmed=dimmed,
            )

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
        if is_2e:
            parsed_e = _parse_encrypted_2p_expression(
                fg_tight, achievable, max_letters=max_letters
            )
            if parsed_e is not None:
                psq_e, ptoks_e, expr_text = parsed_e
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    product_sq=psq_e,
                    product_tokens=ptoks_e,
                    raw_text=expr_text,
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
        parsed = _parse_2p_expression(fg_tight, achievable, allow_liar_offset=False)
        if parsed is not None:
            psq, _poff, expr_text = parsed
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                product_sq=psq,
                raw_text=expr_text,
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

    # Rule [2E'] Self-Referential: single uppercase letter clue (`A`..) or `?`
    if is_2e_prime:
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
            raw_text=ch_l or ch_q,
            colored=colored,
            dimmed=dimmed,
        )

    # Combined MV1 [W] Wall with MV2 [2E]/[2E^] or [2L]/[2L']
    if RuleId.W in rules and (is_2e or is_2l):
        sup_detected = ""
        work_tight = fg_tight
        if is_2l:
            sup_crop, main_no_sup = _extract_2l_superscript_and_main(fg_full)
            if sup_crop is not None and main_no_sup is not None:
                cand_sup = _classify_2l_superscript(sup_crop)
                if cand_sup in ("±", "?"):
                    sup_detected = cand_sup
                    work_tight = main_no_sup
        if not sup_detected:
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
        if is_2e:
            wtoks = _parse_encrypted_wall_clue(work_tight, max_letters=max_letters)
            if wtoks is not None:
                wlen = (
                    tuple(sorted(int(t) for t in wtoks))
                    if all(t.isdigit() for t in wtoks)
                    else None
                )
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    wall_lengths=wlen,
                    wall_tokens=wtoks,
                    raw_text=f"{' '.join(wtoks)}{sup_detected}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=(sup_detected == "±"),
                )
        else:
            wt = _parse_wall_clue(work_tight, allow_liar=is_2l)
            if wt is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    wall_lengths=wt,
                    raw_text=f"{' '.join(str(d) for d in wt)}{sup_detected}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=(sup_detected == "±"),
                )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text="",
            colored=colored,
            dimmed=dimmed,
        )

    # Combined MV1 [E'] Eyesight' with MV2 [2E]/[2E^] or [2L]/[2L']
    if RuleId.E_PRIME in rules and (is_2e or is_2l):
        sup_detected = ""
        work_tight = fg_tight
        if is_2l:
            sup_crop, main_no_sup = _extract_2l_superscript_and_main(fg_full)
            if sup_crop is not None and main_no_sup is not None:
                cand_sup = _classify_2l_superscript(sup_crop)
                if cand_sup in ("±", "?"):
                    sup_detected = cand_sup
                    work_tight = main_no_sup
        if is_2e:
            ep_e = _parse_encrypted_eyesight_prime_clue(
                work_tight,
                max_diff=max(grid.rows, grid.cols) * 2,
                max_letters=max_letters,
            )
            if ep_e is not None:
                ev, el, cdir = ep_e
                prefix = "↕" if cdir == "V" else ("↔" if cdir == "H" else "")
                tok_s = str(ev) if ev is not None else (el or "")
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=ev,
                    clue_letter=el,
                    clue_dir=cdir,
                    raw_text=f"{prefix}{tok_s}{sup_detected}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=(sup_detected == "±"),
                )
        else:
            ep_l = _parse_eyesight_prime_clue(
                work_tight, max_diff=max(grid.rows, grid.cols) * 2
            )
            if ep_l is not None:
                ev, cdir = ep_l
                prefix = "↕" if cdir == "V" else ("↔" if cdir == "H" else "")
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=ev,
                    clue_dir=cdir,
                    raw_text=f"{prefix}{ev}{sup_detected}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=(sup_detected == "±"),
                )
        if not sup_detected:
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
            raw_text="",
            colored=colored,
            dimmed=dimmed,
        )

    # Rule [2E] / [2E^] Encrypted (optionally combined with [2L]/[2L'] Liar, [2A] Area, or MV1 clue rules):
    # single uppercase letter clue, decoded digit(s), or '?' (with optional upper-right `?` / `±` superscript)
    if is_2e:
        allow_multi_digit_e = is_2a or RuleId.M in rules or RuleId.E in rules
        max_multi_e = (
            64
            if is_2a
            else (17 if RuleId.M in rules else grid.rows + grid.cols)
        )
        allow_all_digits_e = is_2a or any(
            rid in rules
            for rid in (
                RuleId.M,
                RuleId.E,
                RuleId.K,
                RuleId.X,
                RuleId.W_PRIME,
                RuleId.L,
                RuleId.HASH,
            )
        )
        sup_detected = ""
        work_tight = fg_tight
        if is_2l:
            sup_crop, main_no_sup = _extract_2l_superscript_and_main(fg_full)
            if sup_crop is not None and main_no_sup is not None:
                cand_sup = _classify_2l_superscript(sup_crop)
                if cand_sup in ("±", "?"):
                    sup_detected = cand_sup
                    work_tight = main_no_sup

        if is_2e_caret:
            # Check pipe-separated [2E^] clues (`1|D`, `2|B`, `0|1`, `3|4`) BEFORE `?`
            # because wide multi-glyph crops can otherwise false-match `?` at some scales.
            pipe_toks = _parse_2ecaret_pipe_clue(
                work_tight, max_letters=max_letters, allow_multi_digit=allow_multi_digit_e
            )
            if pipe_toks is not None:
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_options=pipe_toks,
                    raw_text=f"{pipe_toks[0]}|{pipe_toks[1]}{sup_detected}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=(sup_detected == "±"),
                )

        if not sup_detected:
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

        if allow_multi_digit_e:
            # Handle decoded/unencrypted 2-digit clues (>= 10) for [2A], [1M], [1E]
            for split_th in (80, 110, 135):
                boxes = segment_text_line(work_tight, thresh=80, do_strip=False, split_thresh=split_th)
                if len(boxes) == 2:
                    d1, s1 = recognize_board_glyph(work_tight.crop(boxes[0]), allow_question=False)
                    d2, s2 = recognize_board_glyph(work_tight.crop(boxes[1]), allow_question=False)
                    if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                        val = int(d1 + d2)
                        if 10 <= val <= max_multi_e:
                            return Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_value=val,
                                raw_text=f"{val}{sup_detected}",
                                colored=colored,
                                dimmed=dimmed,
                                liar_marked=(sup_detected == "±"),
                            )

        if is_2l and not sup_detected:
            # Fallback for horizontally separated upper-right superscript next to letter/digit
            for split_th in (70, 95, 120):
                boxes = segment_text_line(fg_tight, thresh=60, do_strip=False, split_thresh=split_th)
                if len(boxes) == 2:
                    b0, b1 = boxes[0], boxes[1]
                    b0_h = b0[3] - b0[1]
                    b1_h = b1[3] - b1[1]
                    if b1[1] < b0[1] and b1_h <= b0_h * 0.68 and b1[3] <= b0[1] + b0_h * 0.50:
                        e_ch, e_sc = recognize_board_encrypted_glyph(
                            fg_tight.crop(b0),
                            max_letters=max_letters,
                            allow_all_digits=allow_all_digits_e,
                        )
                        if e_ch and e_sc > 0.35:
                            sup = _classify_2l_superscript(fg_tight.crop(b1))
                            if sup in ("±", "?"):
                                return Cell(
                                    row=r,
                                    col=c,
                                    state=CellState.CLUE,
                                    clue_value=int(e_ch) if e_ch.isdigit() else None,
                                    clue_letter=None if e_ch.isdigit() else e_ch,
                                    raw_text=f"{e_ch}{sup}",
                                    colored=colored,
                                    dimmed=dimmed,
                                    liar_marked=(sup == "±"),
                                )

        ch_e, score_e = recognize_board_encrypted_glyph(
            work_tight, max_letters=max_letters, allow_all_digits=allow_all_digits_e
        )
        if ch_e and score_e > 0.35:
            if ch_e.isdigit():
                return Cell(
                    row=r,
                    col=c,
                    state=CellState.CLUE,
                    clue_value=int(ch_e),
                    raw_text=f"{ch_e}{sup_detected}",
                    colored=colored,
                    dimmed=dimmed,
                    liar_marked=(sup_detected == "±"),
                )
            return Cell(
                row=r,
                col=c,
                state=CellState.CLUE,
                clue_letter=ch_e,
                raw_text=f"{ch_e}{sup_detected}",
                colored=colored,
                dimmed=dimmed,
                liar_marked=(sup_detected == "±"),
            )
        return Cell(
            row=r,
            col=c,
            state=CellState.UNKNOWN,
            raw_text=ch_e,
            colored=colored,
            dimmed=dimmed,
        )

    # Rule [2L] Liar: digit clue (1 or 2 digits for [2L][2A], [2L][1M], [2L][1E], [2L][1L]) with optional upper-right
    # `±` (confirmed liar) or `?` (undecided liar status) superscript
    if is_2l:
        allow_multi_digit_l = (
            is_2a or RuleId.M in rules or RuleId.E in rules or RuleId.L in rules
        )
        max_multi_l = (
            64
            if is_2a
            else (
                17
                if RuleId.M in rules
                else (10 if RuleId.L in rules else grid.rows + grid.cols)
            )
        )
        sup_crop, main_tight = _extract_2l_superscript_and_main(fg_full)
        sup_detected = ""
        if sup_crop is not None and main_tight is not None:
            sup_detected = _classify_2l_superscript(sup_crop)
            if sup_detected in ("±", "?"):
                val = (
                    _parse_multi_digit_clue(main_tight, max_val=max_multi_l)
                    if allow_multi_digit_l
                    else _parse_single_digit_clue(main_tight)
                )
                if val is not None:
                    return Cell(
                        row=r,
                        col=c,
                        state=CellState.CLUE,
                        clue_value=val,
                        raw_text=f"{val}{sup_detected}",
                        colored=colored,
                        dimmed=dimmed,
                        liar_marked=(sup_detected == "±"),
                    )
        ch_q, score_q = recognize_board_glyph(fg_tight, allow_radical=False, allow_question=True)
        if not sup_detected and ch_q == "?" and score_q > 0.35:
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
            if allow_multi_digit_l and len(boxes) == 3:
                b0, b1, b2 = boxes
                main_h = max(b0[3] - b0[1], b1[3] - b1[1])
                main_top = min(b0[1], b1[1])
                b2_h = b2[3] - b2[1]
                if b2[1] < main_top and b2_h <= main_h * 0.68 and b2[3] <= main_top + main_h * 0.55:
                    d1, s1 = recognize_board_glyph(fg_tight.crop(b0), allow_question=False)
                    d2, s2 = recognize_board_glyph(fg_tight.crop(b1), allow_question=False)
                    if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                        val = int(d1 + d2)
                        if 10 <= val <= max_multi_l:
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
                if b1[1] < b0[1] and b1_h <= b0_h * 0.68 and b1[3] <= b0[1] + b0_h * 0.50:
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
                elif allow_multi_digit_l and not sup_detected:
                    d1, s1 = recognize_board_glyph(fg_tight.crop(b0), allow_question=False)
                    d2, s2 = recognize_board_glyph(fg_tight.crop(b1), allow_question=False)
                    if d1.isdigit() and d2.isdigit() and s1 > 0.35 and s2 > 0.35:
                        val = int(d1 + d2)
                        if 10 <= val <= max_multi_l:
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
        if sup_detected in ("±", "?"):
            return Cell(
                row=r,
                col=c,
                state=CellState.UNKNOWN,
                raw_text=ch_q,
                colored=colored,
                dimmed=dimmed,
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
        max_v = 64 if RuleId.R2A in rules else (grid.rows + grid.cols - 1 if RuleId.E in rules else 16)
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
        if (RuleId.R2P in active_rules or RuleId.R2HASH in active_rules)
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
    # On checkerboard-colored boards ([@c]), a cell that is transiently hover-highlighted
    # or mid-click animation can shift its background luminance outside [45, 108].
    # When >= 85% of the grid agrees with one checkerboard parity, snap outlier cells.
    total_cells = grid.rows * grid.cols
    if has_coloring and total_cells >= 9:
        agree0 = sum(
            1
            for r in range(grid.rows)
            for c in range(grid.cols)
            if cells[r][c].colored == ((r + c) % 2 == 0)
        )
        agree1 = total_cells - agree0
        best_parity = 0 if agree0 >= agree1 else 1
        if max(agree0, agree1) >= total_cells * 0.85:
            for r in range(grid.rows):
                for c in range(grid.cols):
                    cells[r][c].colored = (r + c) % 2 == best_parity
            is_checker = True
    return Board(
        rows=grid.rows,
        cols=grid.cols,
        cells=cells,
        geometry=grid,
        is_checkerboard=is_checker,
    )


def _classify_secondary_cell_from_rgb(
    rgb: Image.Image,
    grid: GridGeometry,
    r: int,
    c: int,
    *,
    is_2e: bool,
    is_2i: bool,
) -> Cell:
    rect = grid.cell_rect(r, c)
    pad_x = max(2, int(rect.w * 0.10))
    pad_y = max(2, int(rect.h * 0.10))
    if rect.w >= 40:
        pad_x = max(pad_x, 3)
        pad_y = max(pad_y, 3)
    crop_rgb = rgb.crop(
        (rect.x + pad_x, rect.y + pad_y, rect.x + rect.w - pad_x, rect.y + rect.h - pad_y)
    )
    if crop_rgb.mode != "RGB":
        crop_rgb = crop_rgb.convert("RGB")
    cw, ch = crop_rgb.size
    if cw <= 2 or ch <= 2:
        return Cell(row=r, col=c, state=CellState.UNKNOWN)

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
        return Cell(row=r, col=c, state=CellState.SECONDARY_LOCKED, raw_text="O")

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
        return Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED, raw_text=".")

    # Rule [2I] Incompleteness: center cell (1, 1) of 3x3 secondary board holds clue count '7'
    if is_2i and grid.rows == 3 and grid.cols == 3 and r == 1 and c == 1:
        denom = max(1, 255 - bg_lum)
        fg_bytes = bytearray(total_px)
        for y in range(ch):
            roff = y * cw
            for x in range(cw):
                v = raw_l[roff + x]
                if v > fg_thresh:
                    fg_bytes[roff + x] = min(255, int((v - bg_lum) * 255 / denom))
        fg_im = Image.frombytes("L", (cw, ch), bytes(fg_bytes)).crop(
            (min_x, min_y, max_x + 1, max_y + 1)
        )
        ch_d, sc_d = recognize_board_glyph(fg_im, allow_radical=False, allow_question=False)
        val = int(ch_d) if (ch_d.isdigit() and sc_d > 0.35) else 7
        return Cell(row=r, col=c, state=CellState.CLUE, clue_value=val, raw_text=str(val))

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

    return Cell(row=r, col=c, state=st_cell, raw_text=sym)


_DIM_LABEL_SEC_RULES: frozenset[RuleId] = frozenset(
    {RuleId.R2E, RuleId.R2E_CARET, RuleId.R2U, RuleId.R2U_PRIME}
)
_ENC_OR_MASK_SEC_RULES: frozenset[RuleId] = frozenset(
    {RuleId.R2E, RuleId.R2E_CARET, RuleId.R2I}
)
_LIAR_SEC_RULES: frozenset[RuleId] = frozenset({RuleId.R2L, RuleId.R2L_PRIME})


def tracking_board_rules(
    rules: list[RuleId],
    board_target: str,
    has_tertiary: bool,
) -> list[RuleId]:
    """Return the active rule subset governing `"secondary"` vs `"tertiary"` cell vision."""
    if not has_tertiary:
        return rules
    has_enc_or_mask = any(r in _ENC_OR_MASK_SEC_RULES for r in rules)
    has_liar = any(r in _LIAR_SEC_RULES for r in rules)
    has_2u = RuleId.R2U in rules
    has_2u_prime = RuleId.R2U_PRIME in rules
    if has_enc_or_mask and has_liar:
        if board_target == "tertiary":
            return [r for r in rules if r in _LIAR_SEC_RULES]
        return [r for r in rules if r in _ENC_OR_MASK_SEC_RULES]
    if has_2u and has_2u_prime:
        if board_target == "tertiary":
            return [RuleId.R2U_PRIME]
        if has_enc_or_mask:
            return [r for r in rules if r in _ENC_OR_MASK_SEC_RULES or r == RuleId.R2U]
        return [RuleId.R2U]
    if (has_2u or has_2u_prime) and (has_enc_or_mask or has_liar):
        unbal_rule = RuleId.R2U if has_2u else RuleId.R2U_PRIME
        if board_target == "tertiary":
            return [unbal_rule]
        return [r for r in rules if r != unbal_rule]
    return rules


def has_dim_secondary_labels(im: Image.Image, grid: GridGeometry) -> bool:
    """Return True if a tracking grid displays `X=N` coordinate tags (on undecided or locked `O` cells)."""
    rgb = im.convert("RGB")
    for r in range(grid.rows):
        for c in range(grid.cols):
            rect = grid.cell_rect(r, c)
            pad_x = max(2, int(rect.w * 0.10))
            pad_y = max(2, int(rect.h * 0.10))
            if rect.w >= 40:
                pad_x = max(pad_x, 3)
                pad_y = max(pad_y, 3)
            crop = rgb.crop(
                (rect.x + pad_x, rect.y + pad_y, rect.x + rect.w - pad_x, rect.y + rect.h - pad_y)
            )
            cw, ch = crop.size
            if cw <= 2 or ch <= 2:
                continue
            raw_rgb = crop.tobytes()
            total_px = cw * ch
            yellow_px = sum(
                1
                for i in range(0, len(raw_rgb), 3)
                if raw_rgb[i] > 160 and raw_rgb[i + 1] > 160 and raw_rgb[i + 2] < 70
            )
            raw_l = crop.convert("L").tobytes()
            ring_coords = (
                [(x, 0) for x in range(cw)]
                + [(x, ch - 1) for x in range(cw)]
                + [(0, y) for y in range(ch)]
                + [(cw - 1, y) for y in range(ch)]
            )
            ring_non_yel = []
            for rx, ry in ring_coords:
                off = ry * cw + rx
                off3 = off * 3
                if not (
                    raw_rgb[off3] > 160
                    and raw_rgb[off3 + 1] > 160
                    and raw_rgb[off3 + 2] < 70
                ):
                    ring_non_yel.append(raw_l[off])
            if ring_non_yel:
                ring_non_yel.sort()
                bg_lum = ring_non_yel[len(ring_non_yel) // 2]
            else:
                ring = sorted(raw_l[ry * cw + rx] for rx, ry in ring_coords)
                bg_lum = ring[len(ring) // 2]
            fg_thresh = bg_lum + 30

            if yellow_px > total_px * 0.005:
                # Locked yellow 'O': [2E]/[2E^]/[2U] draw `X=N` inside the circle,
                # whereas [2L]/[2L'] draw a hollow yellow ring with an empty interior.
                cx_f = (cw - 1) / 2.0
                cy_f = (ch - 1) / 2.0
                rad2 = (min(cw, ch) * 0.28) ** 2
                inner_tot = 0
                inner_fg = 0
                for y in range(ch):
                    roff = y * cw
                    dy = y - cy_f
                    for x in range(cw):
                        dx = x - cx_f
                        if dx * dx + dy * dy <= rad2:
                            inner_tot += 1
                            off3 = (roff + x) * 3
                            if (
                                not (
                                    raw_rgb[off3] > 160
                                    and raw_rgb[off3 + 1] > 160
                                    and raw_rgb[off3 + 2] < 70
                                )
                                and raw_l[roff + x] > fg_thresh
                            ):
                                inner_fg += 1
                if inner_tot > 0 and inner_fg >= max(4, int(inner_tot * 0.04)):
                    return True
                continue

            fg_cnt = 0
            min_x, min_y, max_x, max_y = cw, ch, -1, -1
            for y in range(ch):
                roff = y * cw
                for x in range(cw):
                    v = raw_l[roff + x]
                    if v > fg_thresh:
                        fg_cnt += 1
                        if x < min_x:
                            min_x = x
                        if x > max_x:
                            max_x = x
                        if y < min_y:
                            min_y = y
                        if y > max_y:
                            max_y = y
            if fg_cnt >= total_px * 0.006 and max_x >= min_x:
                rel_w = (max_x - min_x + 1) / cw
                rel_h = (max_y - min_y + 1) / ch
                if rel_h <= 0.45 and rel_w >= 0.35:
                    return True
    return False


def classify_secondary_cell(
    im: Image.Image,
    grid: GridGeometry,
    r: int,
    c: int,
    rules: list[RuleId] | None = None,
) -> Cell:
    """Classify a single cell of a secondary tracking board."""
    active_rules = rules or []
    return _classify_secondary_cell_from_rgb(
        im,
        grid,
        r,
        c,
        is_2e=any(r in _DIM_LABEL_SEC_RULES for r in active_rules),
        is_2i=RuleId.R2I in active_rules,
    )


def _detect_secondary_row_offset(
    rgb: Image.Image,
    grid: GridGeometry,
    cells: list[list[Cell]],
) -> int | None:
    """Infer the row-0 numeric value (`0` for `A=0..`, `1` for `A=1..`, etc.) from dim `X=N` labels."""
    votes: Counter[int] = Counter()
    total_votes = 0

    for r in range(grid.rows):
        for c in range(grid.cols):
            if cells[r][c].state != CellState.SECONDARY_UNDECIDED:
                continue
            rect = grid.cell_rect(r, c)
            pad_x = max(2, int(rect.w * 0.10))
            pad_y = max(2, int(rect.h * 0.10))
            if rect.w >= 40:
                pad_x = max(pad_x, 3)
                pad_y = max(pad_y, 3)
            crop = rgb.crop(
                (rect.x + pad_x, rect.y + pad_y, rect.x + rect.w - pad_x, rect.y + rect.h - pad_y)
            ).convert("L")
            cw, ch = crop.size
            if cw <= 4 or ch <= 4:
                continue
            raw_l = crop.tobytes()
            ring: list[int] = []
            for x in range(cw):
                ring.append(raw_l[x])
                ring.append(raw_l[(ch - 1) * cw + x])
            for y in range(ch):
                ring.append(raw_l[y * cw])
                ring.append(raw_l[y * cw + cw - 1])
            ring.sort()
            bg_lum = ring[len(ring) // 2]
            peak_lum = max(raw_l)
            if peak_lum <= bg_lum + 22:
                continue
            fg_thresh = max(bg_lum + 22, bg_lum + int((peak_lum - bg_lum) * 0.30))

            # Split foreground into horizontal x-runs (`[letter, '=', digit(s)...]`).
            runs: list[tuple[int, int, int, int]] = []
            in_run = False
            run_x0 = 0
            for x in range(cw):
                has_fg = any(raw_l[y * cw + x] > fg_thresh for y in range(ch))
                if has_fg and not in_run:
                    run_x0 = x
                    in_run = True
                elif not has_fg and in_run:
                    runs.append((run_x0, x - 1, 0, 0))
                    in_run = False
            if in_run:
                runs.append((run_x0, cw - 1, 0, 0))

            if len(runs) < 3 or len(runs) > 5:
                continue

            # Measure vertical bounds of each run.
            sized_runs: list[tuple[int, int, int, int]] = []
            max_h = 0
            for x0, x1, _, _ in runs:
                y0, y1 = ch, -1
                for y in range(ch):
                    roff = y * cw
                    for x in range(x0, x1 + 1):
                        if raw_l[roff + x] > fg_thresh:
                            if y < y0:
                                y0 = y
                            if y > y1:
                                y1 = y
                            break
                if y1 < y0:
                    continue
                rh = y1 - y0 + 1
                if rh > max_h:
                    max_h = rh
                sized_runs.append((x0, x1, y0, y1))

            if len(sized_runs) < 3 or max_h < 6:
                continue

            # Locate the short `=` sign run between the letter (left) and digit(s) (right).
            eq_idx = -1
            for idx_r in range(1, len(sized_runs) - 1):
                _, _, ry0, ry1 = sized_runs[idx_r]
                if (ry1 - ry0 + 1) <= max_h * 0.65:
                    eq_idx = idx_r
                    break
            if eq_idx < 1:
                continue
            digit_runs = sized_runs[eq_idx + 1 :]
            if not (1 <= len(digit_runs) <= 2):
                continue

            digits: list[str] = []
            ok = True
            for x0, x1, y0, y1 in digit_runs:
                rw, rh = x1 - x0 + 1, y1 - y0 + 1
                if rh < max_h * 0.70:
                    ok = False
                    break
                sub_peak = 0
                for y in range(y0, y1 + 1):
                    roff = y * cw
                    for x in range(x0, x1 + 1):
                        v = raw_l[roff + x]
                        if v > sub_peak:
                            sub_peak = v
                denom = max(1, sub_peak - bg_lum)
                buf = bytearray(rw * rh)
                bi = 0
                for y in range(y0, y1 + 1):
                    roff = y * cw
                    for x in range(x0, x1 + 1):
                        v = raw_l[roff + x]
                        if v > fg_thresh:
                            buf[bi] = min(255, int((v - bg_lum) * 255 / denom))
                        bi += 1
                sub_im = Image.frombytes("L", (rw, rh), bytes(buf))
                ch_d, sc_d = recognize_board_glyph(
                    sub_im, allow_radical=False, allow_question=False
                )
                if not ch_d.isdigit() or sc_d < 0.45:
                    ok = False
                    break
                digits.append(ch_d)
            if not ok:
                continue

            val = int("".join(digits))
            offset = val - r
            if 0 <= offset <= 16:
                votes[offset] += 1
                total_votes += 1
                best_off, best_cnt = votes.most_common(1)[0]
                if best_cnt >= 6 and best_cnt / total_votes >= 0.85:
                    return best_off

    if not votes:
        return None
    best_off, best_cnt = votes.most_common(1)[0]
    if best_cnt >= 2 and best_cnt / total_votes >= 0.65:
        return best_off
    if total_votes == 1:
        return best_off
    return None


def classify_secondary_board(
    im: Image.Image,
    grid: GridGeometry,
    rules: list[RuleId] | None = None,
) -> Board:
    """Classify every cell of a secondary tracking board ([2E]/[2E^]/[2U] or [2L]/[2L'])."""
    rgb = im.convert("RGB")
    active_rules = rules or []
    is_2e = any(r in _DIM_LABEL_SEC_RULES for r in active_rules)
    is_2i = RuleId.R2I in active_rules
    cells: list[list[Cell]] = []
    for r in range(grid.rows):
        row_cells = [
            _classify_secondary_cell_from_rgb(rgb, grid, r, c, is_2e=is_2e, is_2i=is_2i)
            for c in range(grid.cols)
        ]
        cells.append(row_cells)

    row_offset = _detect_secondary_row_offset(rgb, grid, cells) if is_2e else None
    return Board(
        rows=grid.rows,
        cols=grid.cols,
        cells=cells,
        geometry=grid,
        cipher_row_offset=row_offset,
    )
