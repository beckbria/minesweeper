"""Modal dialog (intro rules, rule combo, end-of-level) and solved-state detection."""

from __future__ import annotations

from PIL import Image

from mv_solver.models import DialogInfo, DialogKind, Rect
from mv_solver.vision.glyphs import find_text_lines, recognize_hud_line


def _find_yellow_slot3_rect(rgb: Image.Image) -> Rect | None:
    """Locate a highlighted yellow slot-3 top-right button (`>>` Next or `✓` Auto-Finish)."""
    w, h = rgb.size
    # Slot 2 (Hint lightbulb) ends near 0.797w; slot 3 sits in [0.805w, 0.862w];
    # slot 4 (Restart) begins near 0.875w.
    x0, y0 = int(w * 0.798), int(h * 0.01)
    x1, y1 = int(w * 0.875), int(h * 0.15)
    cw, ch = x1 - x0, y1 - y0
    if cw <= 0 or ch <= 0:
        return None
    raw = rgb.crop((x0, y0, x1, y1)).tobytes()
    col_counts = [0] * cw
    col_ymin = [ch] * cw
    col_ymax = [-1] * cw
    for ry in range(ch):
        row_off = ry * cw * 3
        for rx in range(cw):
            i = row_off + rx * 3
            if raw[i] > 140 and raw[i + 1] > 140 and raw[i + 2] < 60:
                col_counts[rx] += 1
                if ry < col_ymin[rx]:
                    col_ymin[rx] = ry
                if ry > col_ymax[rx]:
                    col_ymax[rx] = ry
    # Group horizontal runs across the button box
    max_gap = max(2, int(w * 0.006))
    runs: list[tuple[int, int]] = []
    start = -1
    for rx in range(cw + 1):
        on = rx < cw and col_counts[rx] >= 2
        if on and start == -1:
            start = rx
        elif not on and start != -1:
            if runs and start - runs[-1][1] <= max_gap:
                runs[-1] = (runs[-1][0], rx)
            else:
                runs.append((start, rx))
            start = -1
    min_pixels = w * h * 0.0003
    best: Rect | None = None
    best_px = 0
    for s, e in runs:
        px = sum(col_counts[s:e])
        if px <= min_pixels:
            continue
        ymin = min(col_ymin[rx] for rx in range(s, e) if col_counts[rx] >= 2)
        ymax = max(col_ymax[rx] for rx in range(s, e) if col_counts[rx] >= 2)
        bw = e - s
        bh = ymax - ymin + 1
        if bw < max(8, int(w * 0.02)) or bh < max(8, int(h * 0.03)):
            continue
        if px > best_px:
            best_px = px
            best = Rect(x0 + s, y0 + ymin, bw, bh)
    return best


def _is_checkmark_icon(rgb: Image.Image, rect: Rect) -> bool:
    """Distinguish a yellow checkmark (`✓`) from yellow fast-forward (`>>`) inside slot 3.

    Both icons share the same yellow-bordered square box. Inset by 15% to exclude the
    border: a checkmark runs diagonally from bottom-left to top-right (leaving top-left
    and bottom-right quadrants mostly empty), whereas `>>` fills all four quadrants
    roughly symmetrically.
    """
    pad_x = max(2, int(rect.w * 0.15))
    pad_y = max(2, int(rect.h * 0.15))
    ix0 = rect.x + pad_x
    iy0 = rect.y + pad_y
    ix1 = rect.x + rect.w - pad_x
    iy1 = rect.y + rect.h - pad_y
    iw = ix1 - ix0
    ih = iy1 - iy0
    if iw < 6 or ih < 6:
        return False
    raw = rgb.crop((ix0, iy0, ix1, iy1)).tobytes()
    half_x = iw // 2
    half_y = ih // 2
    tl = tr = bl = br = 0
    for ry in range(ih):
        row_off = ry * iw * 3
        is_top = ry < half_y
        for rx in range(iw):
            i = row_off + rx * 3
            if raw[i] > 140 and raw[i + 1] > 140 and raw[i + 2] < 60:
                if is_top:
                    if rx < half_x:
                        tl += 1
                    else:
                        tr += 1
                else:
                    if rx < half_x:
                        bl += 1
                    else:
                        br += 1
    tl_f = tl / max(1, half_y * half_x)
    tr_f = tr / max(1, half_y * (iw - half_x))
    bl_f = bl / max(1, (ih - half_y) * half_x)
    br_f = br / max(1, (ih - half_y) * (iw - half_x))
    return (
        tl_f <= 0.16
        and br_f <= 0.26
        and tr_f >= 0.15
        and bl_f >= 0.18
        and (tr_f + bl_f) - (tl_f + br_f) >= 0.25
    )


def detect_yellow_slot3_button(im: Image.Image) -> tuple[Rect | None, Rect | None]:
    """Detect the highlighted yellow top-right slot-3 button as `(next_button, finish_button)`.

    Returns `(rect, None)` for the yellow `>>` Next Level button, `(None, rect)` for the
    yellow `✓` Auto-Finish checkmark button, or `(None, None)` when slot 3 is not yellow.
    """
    rgb = im.convert("RGB")
    rect = _find_yellow_slot3_rect(rgb)
    if rect is None:
        return None, None
    if _is_checkmark_icon(rgb, rect):
        return None, rect
    return rect, None


def find_next_button_rect(im: Image.Image) -> Rect | None:
    """Locate the highlighted yellow top-right `>>` Next Level button, if present."""
    return detect_yellow_slot3_button(im)[0]


def find_finish_button_rect(im: Image.Image) -> Rect | None:
    """Locate the highlighted yellow top-right `✓` Auto-Finish checkmark button, if present."""
    return detect_yellow_slot3_button(im)[1]


def is_next_button_yellow(im: Image.Image) -> bool:
    """Detect whether the top-right `>>` Next Level button is highlighted yellow."""
    return find_next_button_rect(im) is not None


def is_finish_button_yellow(im: Image.Image) -> bool:
    """Detect whether the top-right slot-3 button is the yellow `✓` Auto-Finish checkmark."""
    return find_finish_button_rect(im) is not None


def _is_modal_bg(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return 32 <= r <= 62 and 32 <= g <= 62 and 32 <= b <= 62 and abs(r - g) < 8 and abs(g - b) < 8


def _is_black_modal_bg(rgb: tuple[int, int, int]) -> bool:
    r, g, b = rgb
    return r <= 18 and g <= 18 and b <= 18


def _find_modal_rect_and_bg(im: Image.Image) -> tuple[Rect, bool] | None:
    """Locate a medium-gray bordered modal dialog and return `(modal_rect, is_black_bg)`."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    if w <= 0 or h <= 0:
        return None

    gray = rgb.convert("L")
    data = gray.tobytes()

    # Step 1: Collect candidate left and right medium-gray modal vertical border runs
    # over the middle band [0.25h, 0.75h]. Multiple runs may appear when an external UI
    # element (e.g. MV1's right-hand navigation sidebar) has a vertical border outside
    # the modal, so we test candidate (left_x, right_x) pairs against Step 2.
    mid_y0 = int(h * 0.25)
    mid_y1 = int(h * 0.75)
    mid_h = mid_y1 - mid_y0
    if mid_h <= 0:
        return None
    vstep = 8 if mid_h >= 128 else 1
    v_sample_thresh = ((mid_h + vstep - 1) // vstep) * 0.70

    def _is_v_border(x: int) -> bool:
        if vstep > 1:
            sc = sum(1 for y in range(mid_y0, mid_y1, vstep) if data[y * w + x] >= 100)
            if sc <= v_sample_thresh:
                return False
        bright = 0
        gray_cnt = 0
        for y in range(mid_y0, mid_y1):
            v = data[y * w + x]
            if v >= 100:
                bright += 1
                if v <= 175:
                    gray_cnt += 1
        return bright >= mid_h * 0.85 and gray_cnt >= mid_h * 0.65

    def _collect_v_runs(x0: int, x1: int) -> list[tuple[int, int]]:
        runs: list[tuple[int, int]] = []
        start = -1
        for x in range(x0, x1 + 1):
            on = x < x1 and _is_v_border(x)
            if on and start == -1:
                start = x
            elif not on and start != -1:
                runs.append((start, x - 1))
                start = -1
        return runs

    left_runs = _collect_v_runs(int(w * 0.02), int(w * 0.16))
    right_runs = _collect_v_runs(int(w * 0.84), int(w * 0.98))
    left_candidates: list[int] = []
    for s, e in left_runs:
        left_candidates.append(s)
        if e > s:
            left_candidates.append(e)
    right_candidates: list[int] = []
    for s, e in reversed(right_runs):
        right_candidates.append(e)
        if s < e:
            right_candidates.append(s)
    if not left_candidates or not right_candidates:
        return None

    # Step 2: For each (left_x, right_x) pair (widest first), find top & bottom modal
    # borders spanning [left_x, right_x] continuously with connected corners so external
    # sidebar edges and protruding board borders cannot match.
    corner_pad = max(2, int(w * 0.004))
    # Sample a 9x5 interior grid spanning safe top/bottom bands (fy=0.05, 0.96) and the
    # modal interior (fx<=0.94 stays left of the close 'x' and MV1's right-hand sidebar).
    # Wide 3-grid (`[&&]`) layouts extend dimmed tracking boards right up to the modal's
    # left/right edges (fx≈0.02..0.98, fy≈0.24..0.91), so edge-only points can hit X/O/grid
    # strokes behind the translucent overlay.
    interior_fracs = tuple(
        (fx, fy)
        for fy in (0.05, 0.20, 0.45, 0.70, 0.96)
        for fx in (0.04, 0.16, 0.28, 0.40, 0.52, 0.64, 0.76, 0.88, 0.94)
    )
    min_bg_samples = int(len(interior_fracs) * 0.60)

    for left_x in left_candidates:
        for right_x in right_candidates:
            if right_x <= left_x or (right_x - left_x) < w * 0.70:
                continue
            span_w = right_x - left_x + 1
            hstep = 8 if span_w >= 256 else 1
            h_sample_thresh = ((span_w + hstep - 1) // hstep) * 0.80

            def _is_h_border(y: int) -> bool:
                off = y * w
                if not any(data[off + x] >= 100 for x in range(left_x, min(w, left_x + corner_pad + 1))):
                    return False
                if not any(data[off + x] >= 100 for x in range(max(0, right_x - corner_pad), right_x + 1)):
                    return False
                row = data[off + left_x : off + right_x + 1]
                if hstep > 1 and sum(1 for v in row[::hstep] if v >= 100) <= h_sample_thresh:
                    return False
                if sum(1 for v in row if v >= 100) < span_w * 0.92:
                    return False
                return sum(1 for v in row if 100 <= v <= 175) >= span_w * 0.60

            top_y = -1
            for y in range(int(h * 0.06), int(h * 0.24)):
                if _is_h_border(y):
                    top_y = y
                    break
            bot_y = -1
            for y in range(int(h * 0.94), int(h * 0.76), -1):
                if _is_h_border(y):
                    bot_y = y
                    break
            if top_y < 0 or bot_y <= top_y:
                continue

            full_h = bot_y - top_y + 1
            if sum(1 for y in range(top_y, bot_y + 1) if data[y * w + left_x] >= 100) < full_h * 0.80:
                continue
            if sum(1 for y in range(top_y, bot_y + 1) if data[y * w + right_x] >= 100) < full_h * 0.80:
                continue

            # Expand to the exact outer border edges when an inner edge matched past an abutting sidebar
            adj_left = left_x
            while adj_left > 0 and sum(
                1 for y in range(top_y, bot_y + 1) if data[y * w + (adj_left - 1)] >= 100
            ) >= full_h * 0.80:
                adj_left -= 1
            adj_right = right_x
            while adj_right + 1 < w and sum(
                1 for y in range(top_y, bot_y + 1) if data[y * w + (adj_right + 1)] >= 100
            ) >= full_h * 0.80:
                adj_right += 1

            modal = Rect(adj_left, top_y, adj_right - adj_left, bot_y - top_y)
            # Verify interior background across the 9x5 grid (distinguishing translucent gray
            # modals from solid black rule-combo modals, tolerant to dimmed 3-grid boards,
            # diagrams, and MV1's right-hand sidebar behind the modal).
            samples = [
                rgb.getpixel((int(modal.x + modal.w * fx), int(modal.y + modal.h * fy)))
                for fx, fy in interior_fracs
            ]
            gray_bg = sum(1 for s in samples if _is_modal_bg(s))
            black_bg = sum(1 for s in samples if _is_black_modal_bg(s))
            if gray_bg < min_bg_samples and black_bg < min_bg_samples:
                continue
            is_black_modal = black_bg >= min_bg_samples and gray_bg < min_bg_samples
            return modal, is_black_modal

    return None


def _find_modal_rect(im: Image.Image) -> Rect | None:
    res = _find_modal_rect_and_bg(im)
    return res[0] if res is not None else None


def _find_modal_buttons(gray: Image.Image, modal: Rect) -> list[Rect]:
    """Detect solid gray button rectangles along the bottom of the modal dialog."""
    w, h = gray.size
    data = gray.tobytes()
    y_lo = int(modal.y + modal.h * 0.865)
    y_hi = int(modal.y + modal.h * 0.935)
    x_lo = int(modal.x + modal.w * 0.05)
    x_hi = int(modal.x + modal.w * 0.99)

    # Modal background is ~45; button fill is ~88 and button text (incl. AA) is 88..255.
    col_fill: list[bool] = []
    scan_h = max(1, y_hi - y_lo)
    for x in range(x_lo, x_hi):
        cnt = 0
        for y in range(y_lo, y_hi):
            if data[y * w + x] >= 65:
                cnt += 1
        col_fill.append(cnt >= scan_h * 0.70)

    # Collect horizontal runs and bridge tiny gaps from resampling ringing
    max_gap = max(2, int(modal.w * 0.003))
    raw_runs: list[tuple[int, int]] = []
    start = -1
    for i in range(len(col_fill) + 1):
        on = i < len(col_fill) and col_fill[i]
        if on and start == -1:
            start = i
        elif not on and start != -1:
            if raw_runs and start - raw_runs[-1][1] <= max_gap:
                raw_runs[-1] = (raw_runs[-1][0], i)
            else:
                raw_runs.append((start, i))
            start = -1

    min_btn_w = max(25, int(modal.w * 0.08))
    vy_lo = int(modal.y + modal.h * 0.83)
    vy_hi = min(h, int(modal.y + modal.h * 0.97))
    buttons: list[Rect] = []
    for s, e in raw_runs:
        bw = e - s
        if bw < min_btn_w:
            continue
        bx0 = x_lo + s
        bx1 = x_lo + e
        # Pick the longest contiguous vertical run across the button width so dimmed
        # board cells above the button do not shift the detected button rect.
        best_run: tuple[int, int] | None = None
        rstart = -1
        for y in range(vy_lo, vy_hi + 1):
            if y < vy_hi:
                roff = y * w
                cnt = sum(1 for x in range(bx0, bx1) if data[roff + x] >= 65)
                on = cnt >= bw * 0.80
            else:
                on = False
            if on and rstart == -1:
                rstart = y
            elif not on and rstart != -1:
                if best_run is None or (y - rstart) > (best_run[1] - best_run[0]):
                    best_run = (rstart, y)
                rstart = -1
        if best_run is not None:
            by0, by1 = best_run
            buttons.append(Rect(bx0, by0, bx1 - bx0, by1 - by0))
    return buttons


def _find_modal_close_button(gray: Image.Image, modal: Rect) -> Rect | None:
    """Detect the upper-right gray `'x'` close button inside a modal dialog, if present."""
    w, h = gray.size
    data = gray.tobytes()
    y_lo = int(modal.y + modal.h * 0.055)
    y_hi = int(modal.y + modal.h * 0.115)
    x_lo = int(modal.x + modal.w * 0.91)
    x_hi = min(w, int(modal.x + modal.w * 0.99))
    scan_h = max(1, y_hi - y_lo)
    if x_hi <= x_lo or y_hi <= y_lo:
        return None

    col_fill = [
        sum(1 for y in range(y_lo, y_hi) if data[y * w + x] >= 65) >= scan_h * 0.75
        for x in range(x_lo, x_hi)
    ]
    max_gap = max(1, int(modal.w * 0.002))
    raw_runs: list[tuple[int, int]] = []
    start = -1
    for i in range(len(col_fill) + 1):
        on = i < len(col_fill) and col_fill[i]
        if on and start == -1:
            start = i
        elif not on and start != -1:
            if raw_runs and start - raw_runs[-1][1] <= max_gap:
                raw_runs[-1] = (raw_runs[-1][0], i)
            else:
                raw_runs.append((start, i))
            start = -1

    min_w = max(10, int(modal.w * 0.015))
    max_w = max(min_w + 1, int(modal.w * 0.06))
    min_h = max(12, int(modal.h * 0.04))
    max_h = max(min_h + 1, int(modal.h * 0.12))
    vy_lo = max(0, int(modal.y + modal.h * 0.02))
    vy_hi = min(h, int(modal.y + modal.h * 0.16))

    # Prefer the rightmost matching close button in the upper-right corner
    for s, e in reversed(raw_runs):
        bw = e - s
        if not (min_w <= bw <= max_w):
            continue
        bx0 = x_lo + s
        bx1 = x_lo + e
        best_run: tuple[int, int] | None = None
        rstart = -1
        for y in range(vy_lo, vy_hi + 1):
            if y < vy_hi:
                roff = y * w
                on = sum(1 for x in range(bx0, bx1) if data[roff + x] >= 65) >= bw * 0.80
            else:
                on = False
            if on and rstart == -1:
                rstart = y
            elif not on and rstart != -1:
                if best_run is None or (y - rstart) > (best_run[1] - best_run[0]):
                    best_run = (rstart, y)
                rstart = -1
        if best_run is None:
            continue
        by0, by1 = best_run
        bh = by1 - by0
        if not (min_h <= bh <= max_h):
            continue
        if not (0.50 <= bw / bh <= 1.40):
            continue
        crop_bytes = gray.crop((bx0, by0, bx1, by1)).tobytes()
        if not crop_bytes:
            continue
        white_frac = sum(1 for v in crop_bytes if v >= 180) / len(crop_bytes)
        if white_frac < 0.02:
            continue
        return Rect(bx0, by0, bw, bh)
    return None


def has_modal_dialog(im: Image.Image) -> bool:
    """Fast check for whether a modal dialog backdrop/border is present (no OCR)."""
    return _find_modal_rect(im) is not None


def detect_dialog(im: Image.Image) -> tuple[DialogInfo, bool]:
    """Detect modal dialog (Rules start / Rule combo / Failure / Perfect clear) and yellow Next state."""
    yellow_next = is_next_button_yellow(im)
    modal_res = _find_modal_rect_and_bg(im)
    if modal_res is None:
        return DialogInfo(kind=DialogKind.NONE), yellow_next
    modal, is_black_modal = modal_res

    gray = im.convert("L")
    # Extract white header text lines inside the upper/middle portion of the modal
    hx0 = int(modal.x + modal.w * 0.03)
    hy0 = int(modal.y + modal.h * 0.05)
    hx1 = int(modal.x + modal.w * 0.88)
    hy1 = int(modal.y + modal.h * 0.82)
    header_crop = gray.crop((hx0, hy0, hx1, hy1))
    lines = find_text_lines(header_crop, thresh=185)

    recognized_lines: list[str] = []
    for ly0, ly1 in lines:
        line_im = header_crop.crop((0, ly0, header_crop.size[0], ly1))
        txt = recognize_hud_line(line_im, do_strip=False, thresh=110)
        if txt:
            recognized_lines.append(txt)

    header_text = recognized_lines[0] if recognized_lines else ""
    header_lower = header_text.lower()
    joined_lower = " ".join(recognized_lines).lower()
    raw_buttons = _find_modal_buttons(gray, modal)
    button_texts = [
        recognize_hud_line(
            gray.crop((rect.x, rect.y, rect.x + rect.w, rect.y + rect.h)),
            do_strip=True,
            thresh=140,
        )
        .strip()
        .lower()
        for rect in raw_buttons
    ]

    kind = DialogKind.NONE
    ok_idx = next((i for i, txt in enumerate(button_texts) if txt in ("ok", "0k")), None)
    start_idx = next((i for i, txt in enumerate(button_texts) if txt == "start"), None)
    single_bottom_right_button = (
        len(raw_buttons) == 1 and (raw_buttons[0].x - modal.x) / max(1, modal.w) >= 0.70
    )

    if ok_idx is not None:
        kind = DialogKind.RULE_COMBO
    elif start_idx is not None:
        kind = DialogKind.RULES_START
    elif (
        single_bottom_right_button
        and not yellow_next
        and not any(k in header_lower for k in ("perfect", "clear", "clicked"))
    ):
        if is_black_modal:
            kind = DialogKind.RULE_COMBO
            ok_idx = 0
        else:
            kind = DialogKind.RULES_START
            start_idx = 0
    elif any(k in joined_lower for k in ("perfect", "clear")):
        kind = DialogKind.PERFECT_CLEAR
    elif any("next" in txt or "level" in txt for txt in button_texts):
        kind = DialogKind.PERFECT_CLEAR
    elif any(k in joined_lower for k in ("clicked", "mine", "undo", "mistake")):
        kind = DialogKind.FAILURE
    elif any(k in txt for txt in button_texts for k in ("undo", "why", "hint")):
        kind = DialogKind.FAILURE
    elif yellow_next and len(lines) == 1 and len(raw_buttons) == 3:
        kind = DialogKind.PERFECT_CLEAR
    elif not yellow_next and len(lines) >= 2:
        kind = DialogKind.FAILURE
    elif yellow_next:
        kind = DialogKind.PERFECT_CLEAR
    else:
        kind = DialogKind.FAILURE

    buttons: dict[str, Rect] = {}
    if kind == DialogKind.RULE_COMBO:
        for idx, rect in enumerate(raw_buttons):
            if idx == ok_idx:
                buttons["OK"] = rect
            else:
                buttons[f"button_{idx}"] = rect
    elif kind == DialogKind.RULES_START:
        for idx, rect in enumerate(raw_buttons):
            if idx == start_idx:
                buttons["Start"] = rect
            else:
                buttons[f"button_{idx}"] = rect
    else:
        if kind == DialogKind.PERFECT_CLEAR:
            labels = ["Next Level", "Restart", "Back"]
        else:
            labels = ["Why?", "Hint", "Restart", "Undo"]

        if len(raw_buttons) == len(labels):
            for label, rect in zip(labels, raw_buttons):
                buttons[label] = rect
        else:
            # Match OCR'd button labels before falling back to indexed keys
            canonical_rules = (
                ("back", "Back"),
                ("restart", "Restart"),
                ("next", "Next Level"),
                ("undo", "Undo"),
                ("hint", "Hint"),
                ("why", "Why?"),
            )
            for idx, (rect, txt) in enumerate(zip(raw_buttons, button_texts)):
                matched_label = next(
                    (label for key, label in canonical_rules if key in txt and label not in buttons),
                    None,
                )
                if matched_label is not None:
                    buttons[matched_label] = rect
                else:
                    buttons[f"button_{idx}"] = rect

    close_button = None if is_black_modal else _find_modal_close_button(gray, modal)

    return (
        DialogInfo(
            kind=kind,
            header_text=header_text,
            modal_rect=modal,
            buttons=buttons,
            close_button=close_button,
        ),
        yellow_next,
    )
