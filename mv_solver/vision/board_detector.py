"""Canvas normalization and single/dual grid detection."""

from __future__ import annotations

from PIL import Image, ImageChops

from mv_solver.models import GridGeometry

# Game viewport is always a centered 16:9 landscape rectangle (Godot `keep` aspect).
_CANVAS_ASPECT = 16.0 / 9.0
_LETTERBOX_MAX_ASPECT = 1.72
_PILLARBOX_MIN_ASPECT = 1.82


def _nonblack_pixel_count(
    rgb: Image.Image, box: tuple[int, int, int, int], thresh: int = 25
) -> int:
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return 0
    crop = rgb.crop(box)
    r, g, b = crop.split()
    mx = ImageChops.lighter(ImageChops.lighter(r, g), b)
    hist = mx.histogram()
    return sum(hist[thresh + 1 :])


def _is_empty_black_region(
    rgb: Image.Image,
    box: tuple[int, int, int, int],
    thresh: int = 25,
    max_nonblack_frac: float = 0.003,
) -> bool:
    x0, y0, x1, y1 = box
    area = max(0, x1 - x0) * max(0, y1 - y0)
    if area == 0:
        return True
    return _nonblack_pixel_count(rgb, box, thresh=thresh) <= area * max_nonblack_frac


def normalize_canvas(im: Image.Image) -> tuple[Image.Image, int, int]:
    """Trim top window title bars and empty black letterbox/pillarbox regions.

    Returns (cropped_rgb_image, offset_x, offset_y) where offset shifts cropped
    coordinates back into the original screenshot coordinate frame.
    """
    rgb = im.convert("RGB")
    w, h = rgb.size
    top_trim = 0
    step = max(1, w // 200)
    x_start = int(w * 0.05)
    x_end = int(w * 0.95)
    for y in range(int(h * 0.05)):
        non_black = 0
        total = 0
        for x in range(x_start, x_end, step):
            r, g, b = rgb.getpixel((x, y))
            total += 1
            if max(r, g, b) > 25:
                non_black += 1
        if total > 0 and non_black > total * 0.80:
            top_trim = y + 1
        else:
            break
    if top_trim > 0:
        rgb = rgb.crop((0, top_trim, w, h))
        w, h = rgb.size

    off_x = 0
    off_y = top_trim

    if w > 0 and h > 0:
        aspect = w / h
        if aspect < _LETTERBOX_MAX_ASPECT:
            target_h = int(round(w / _CANVAS_ASPECT))
            if 0 < target_h < h:
                y0 = (h - target_h) // 2
                y1 = y0 + target_h
                if (
                    _is_empty_black_region(rgb, (0, 0, w, y0))
                    and _is_empty_black_region(rgb, (0, y1, w, h))
                    and _nonblack_pixel_count(rgb, (0, y0, w, y1)) > 0
                ):
                    rgb = rgb.crop((0, y0, w, y1))
                    off_y += y0
        elif aspect > _PILLARBOX_MIN_ASPECT:
            target_w = int(round(h * _CANVAS_ASPECT))
            if 0 < target_w < w:
                x0 = (w - target_w) // 2
                x1 = x0 + target_w
                if (
                    _is_empty_black_region(rgb, (0, 0, x0, h))
                    and _is_empty_black_region(rgb, (x1, 0, w, h))
                    and _nonblack_pixel_count(rgb, (x0, 0, x1, h)) > 0
                ):
                    rgb = rgb.crop((x0, 0, x1, h))
                    off_x += x0

    return rgb, off_x, off_y


def _group_centers(indices: list[int], max_gap: int = 3) -> list[int]:
    if not indices:
        return []
    runs: list[list[int]] = []
    for idx in indices:
        if not runs or idx > runs[-1][1] + max_gap:
            runs.append([idx, idx])
        else:
            runs[-1][1] = idx
    return [(a + b) // 2 for a, b in runs]


def _is_uniform(lines: list[int], tol: float = 0.14) -> bool:
    if len(lines) < 2:
        return False
    diffs = [lines[i + 1] - lines[i] for i in range(len(lines) - 1)]
    med = sorted(diffs)[len(diffs) // 2]
    if med < 10:
        return False
    return all(abs(d - med) <= max(4, med * tol) for d in diffs)


def _select_best_uniform_run(
    lines: list[int], min_cells: int = 5, max_cells: int = 8, tol: float = 0.14
) -> list[int] | None:
    """Find the longest uniformly spaced arithmetic subsequence of grid lines.

    Handles both clean contiguous runs and boards with spurious horizontal
    lines injected by adjacent UI boxes (e.g., MV1 `[#]` legend box).
    """
    if len(lines) < min_cells + 1:
        return None
    if min_cells + 1 <= len(lines) <= max_cells + 1 and _is_uniform(lines, tol=tol):
        return lines

    # General path: longest arithmetic progression subsequence (breaks ties by uniformity)
    best: list[int] | None = None
    best_key: tuple[int, float] = (0, -1e9)
    n_lines = len(lines)
    for i in range(n_lines):
        for j in range(i + 1, n_lines):
            step = lines[j] - lines[i]
            if step < 10:
                continue
            seq = [lines[i], lines[j]]
            last_idx = j
            while len(seq) < max_cells + 1:
                target = seq[-1] + step
                max_err = max(4.0, step * tol)
                cand_idx = -1
                cand_err = max_err + 1.0
                for k in range(last_idx + 1, n_lines):
                    err = abs(lines[k] - target)
                    if err <= max_err and err < cand_err:
                        cand_err = err
                        cand_idx = k
                    elif lines[k] - target > max_err:
                        break
                if cand_idx < 0:
                    break
                seq.append(lines[cand_idx])
                last_idx = cand_idx
            if min_cells + 1 <= len(seq) <= max_cells + 1 and _is_uniform(seq, tol=tol):
                diffs = [seq[m + 1] - seq[m] for m in range(len(seq) - 1)]
                med = sorted(diffs)[len(diffs) // 2]
                max_dev = max(abs(d - med) for d in diffs)
                key = (len(seq), -max_dev)
                if key > best_key:
                    best_key = key
                    best = seq
    return best


def _has_bright_run(row: bytes, lum_thresh: int, min_run: int) -> bool:
    """Return True if `row` contains at least `min_run` consecutive pixels > `lum_thresh`."""
    cur = 0
    for v in row:
        if v > lum_thresh:
            cur += 1
            if cur >= min_run:
                return True
        else:
            cur = 0
    return False


def _line_has_span_coverage(
    data: bytes,
    w: int,
    h: int,
    y: int,
    x0: int,
    x1: int,
    lum_thresh: int,
    min_frac: float = 0.70,
) -> bool:
    span = max(1, x1 - x0 + 1)
    bright = 0
    y_lo = max(0, y - 2)
    y_hi = min(h, y + 3)
    for x in range(x0, x1 + 1):
        if any(data[ty * w + x] > lum_thresh for ty in range(y_lo, y_hi)):
            bright += 1
    return bright >= span * min_frac


def _detect_secondary_grid_right(
    data: bytes,
    w: int,
    h: int,
    primary: GridGeometry,
    y_lo: int,
    y_hi: int,
    x_hi: int,
    max_gap: int,
    lum_thresh: int,
) -> GridGeometry | None:
    """Detect a square secondary board (3x3..10x10) to the right of `primary`.

    Handles both differently-sized secondary boards (e.g. 3x3 for [2E][2M],
    5x5 for [2E][2X] next to a 6x6-8x8 primary board) and downscaled frames
    where a thin border line drops slightly below `lum_thresh`.
    """
    pri_ch = (primary.y_lines[-1] - primary.y_lines[0]) / max(1, primary.rows)
    sec_x_lo = primary.x_lines[-1] + max(8, int(pri_ch * 0.35))
    if sec_x_lo + 30 >= x_hi:
        return None

    min_row_white = max(30, int(pri_ch * 2.2))
    min_row_run = max(20, min(min_row_white, int(pri_ch * 1.2)))
    thresholds = [lum_thresh]
    lower = max(150, lum_thresh - 30)
    if lower < lum_thresh:
        thresholds.append(lower)

    for thresh in thresholds:
        h_rows: list[int] = []
        for y in range(y_lo, y_hi):
            row = data[y * w + sec_x_lo : y * w + x_hi]
            if (
                sum(1 for v in row if v > thresh) >= min_row_white
                and _has_bright_run(row, thresh, min_row_run)
            ):
                h_rows.append(y)
        ys_all = _group_centers(h_rows, max_gap=max_gap)
        ys = _select_best_uniform_run(ys_all, min_cells=3, max_cells=10)
        if ys is None:
            continue
        sec_rows = len(ys) - 1
        sy0, sy1 = ys[0], ys[-1]
        sec_ch = (sy1 - sy0) / sec_rows
        if not (0.55 <= sec_ch / max(1.0, pri_ch) <= 1.45):
            continue

        span = max(1, sy1 - sy0 + 1)
        min_col_white = int(span * 0.82)
        v_cols: list[int] = []
        for x in range(sec_x_lo, x_hi):
            cnt = 0
            for y in range(sy0, sy1 + 1):
                if data[y * w + x] > thresh:
                    cnt += 1
            if cnt >= min_col_white:
                v_cols.append(x)
        xs_all = _group_centers(v_cols, max_gap=max_gap)
        xs = _select_best_uniform_run(
            xs_all, min_cells=max(3, sec_rows - 1), max_cells=min(10, sec_rows + 1)
        )
        if xs is None:
            continue
        sec_cols = len(xs) - 1
        sec_cw = (xs[-1] - xs[0]) / sec_cols
        if not (0.80 <= sec_cw / max(1.0, sec_ch) <= 1.25):
            continue
        if not all(
            _line_has_span_coverage(data, w, h, y, xs[0], xs[-1], thresh, min_frac=0.70)
            for y in ys
        ):
            continue
        return GridGeometry(rows=sec_rows, cols=sec_cols, x_lines=xs, y_lines=ys)

    return None


def _detect_secondary_grid_left(
    data: bytes,
    w: int,
    h: int,
    primary: GridGeometry,
    y_lo: int,
    y_hi: int,
    x_lo: int,
    max_gap: int,
    lum_thresh: int,
) -> GridGeometry | None:
    """Detect a secondary board (3x3..10x10) to the left of `primary`."""
    pri_ch = (primary.y_lines[-1] - primary.y_lines[0]) / max(1, primary.rows)
    sec_x_hi = primary.x_lines[0] - max(8, int(pri_ch * 0.35))
    if x_lo + 30 >= sec_x_hi:
        return None

    min_row_white = max(30, int(pri_ch * 2.2))
    min_row_run = max(20, min(min_row_white, int(pri_ch * 1.2)))
    thresholds = [lum_thresh]
    lower = max(150, lum_thresh - 30)
    if lower < lum_thresh:
        thresholds.append(lower)

    for thresh in thresholds:
        h_rows: list[int] = []
        for y in range(y_lo, y_hi):
            row = data[y * w + x_lo : y * w + sec_x_hi]
            if (
                sum(1 for v in row if v > thresh) >= min_row_white
                and _has_bright_run(row, thresh, min_row_run)
            ):
                h_rows.append(y)
        ys_all = _group_centers(h_rows, max_gap=max_gap)
        ys = _select_best_uniform_run(ys_all, min_cells=3, max_cells=10)
        if ys is None:
            continue
        sec_rows = len(ys) - 1
        sy0, sy1 = ys[0], ys[-1]
        sec_ch = (sy1 - sy0) / sec_rows
        if not (0.55 <= sec_ch / max(1.0, pri_ch) <= 1.45):
            continue

        span = max(1, sy1 - sy0 + 1)
        min_col_white = int(span * 0.82)
        v_cols: list[int] = []
        for x in range(x_lo, sec_x_hi):
            cnt = 0
            for y in range(sy0, sy1 + 1):
                if data[y * w + x] > thresh:
                    cnt += 1
            if cnt >= min_col_white:
                v_cols.append(x)
        xs_all = _group_centers(v_cols, max_gap=max_gap)
        xs = _select_best_uniform_run(
            xs_all, min_cells=max(3, sec_rows - 1), max_cells=min(10, sec_rows + 1)
        )
        if xs is None:
            continue
        sec_cols = len(xs) - 1
        sec_cw = (xs[-1] - xs[0]) / sec_cols
        if not (0.80 <= sec_cw / max(1.0, sec_ch) <= 1.25):
            continue
        if not all(
            _line_has_span_coverage(data, w, h, y, xs[0], xs[-1], thresh, min_frac=0.70)
            for y in ys
        ):
            continue
        return GridGeometry(rows=sec_rows, cols=sec_cols, x_lines=xs, y_lines=ys)

    return None


def _scan_primary_and_same_height_grids(
    data: bytes,
    w: int,
    h: int,
    x_lo: int,
    x_hi: int,
    y_lo: int,
    y_hi: int,
    min_row_white: int,
    max_gap: int,
    lum_thresh: int,
) -> list[GridGeometry]:
    min_row_run = max(24, min(min_row_white, int(w * 0.08)))
    h_rows: list[int] = []
    for y in range(y_lo, y_hi):
        row = data[y * w + x_lo : y * w + x_hi]
        cnt = sum(1 for v in row if v > lum_thresh)
        if cnt >= min_row_white and _has_bright_run(row, lum_thresh, min_row_run):
            h_rows.append(y)

    y_lines_all = _group_centers(h_rows, max_gap=max_gap)
    y_lines = _select_best_uniform_run(y_lines_all, min_cells=5, max_cells=8)
    if y_lines is None:
        return []

    rows = len(y_lines) - 1
    y0, y1 = y_lines[0], y_lines[-1]
    span = max(1, y1 - y0 + 1)
    cell_h = (y1 - y0) / rows
    min_col_white = int(span * 0.82)

    v_cols: list[int] = []
    for x in range(x_lo, x_hi):
        cnt = 0
        for y in range(y0, y1 + 1):
            if data[y * w + x] > lum_thresh:
                cnt += 1
        if cnt >= min_col_white:
            v_cols.append(x)

    x_lines_all = _group_centers(v_cols, max_gap=max_gap)
    if len(x_lines_all) < 6:
        return []

    # Split vertical lines into clusters representing separate boards.
    # For dual boards (e.g. 2E, 2L), the gap between boards is ~1 cell width
    # (no connecting horizontal border segment spans across the gap!).
    y0_top = y_lines[0]
    clusters: list[list[int]] = [[x_lines_all[0]]]
    for x in x_lines_all[1:]:
        prev_x = clusters[-1][-1]
        gap = x - prev_x
        has_top_bridge = False
        if gap <= cell_h * 1.3:
            mid_lo = prev_x + max(2, int(gap * 0.15))
            mid_hi = x - max(2, int(gap * 0.15))
            span_mid = max(1, mid_hi - mid_lo)
            bright_cnt = 0
            for mx in range(mid_lo, mid_hi):
                if any(
                    data[ty * w + mx] > lum_thresh
                    for ty in range(max(0, y0_top - 2), min(h, y0_top + 3))
                ):
                    bright_cnt += 1
            has_top_bridge = bright_cnt >= span_mid * 0.65
        if gap > cell_h * 1.3 or not has_top_bridge:
            clusters.append([x])
        else:
            clusters[-1].append(x)

    valid_grids: list[GridGeometry] = []
    for cl in clusters:
        xs = _select_best_uniform_run(cl, min_cells=5, max_cells=8)
        if xs is not None:
            cols = len(xs) - 1
            cell_w = (xs[-1] - xs[0]) / cols
            if (
                0.80 <= cell_w / max(1.0, cell_h) <= 1.25
                and all(
                    _line_has_span_coverage(
                        data, w, h, y, xs[0], xs[-1], lum_thresh, min_frac=0.70
                    )
                    for y in y_lines
                )
            ):
                valid_grids.append(
                    GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=y_lines)
                )
    return valid_grids


def detect_all_grids(
    im: Image.Image, lum_thresh: int = 190
) -> tuple[GridGeometry | None, GridGeometry | None, GridGeometry | None]:
    """Detect primary, optional secondary (right), and optional tertiary (left) grid geometries.

    Handles single boards (5x5..8x8), dual boards (primary + right secondary),
    and three-grid layouts (left tertiary + center primary + right secondary,
    such as `[2E][2L][&&]`) across arbitrary screen resolutions.
    """
    gray = im.convert("L")
    w, h = gray.size
    data = gray.tobytes()

    y_lo = int(h * 0.18)
    y_hi = int(h * 0.920)
    x_lo = int(w * 0.05)
    x_hi = int(w * 0.95)
    min_row_white = max(40, int(w * 0.15))
    max_gap = max(3, int(round(h / 450)))

    valid_grids = _scan_primary_and_same_height_grids(
        data, w, h, x_lo, x_hi, y_lo, y_hi, min_row_white, max_gap, lum_thresh
    )
    if not valid_grids:
        # Fallback for 3-grid or 2-grid boards whose rightmost secondary grid has different height
        # (e.g. 6x6 + 6x6 + 3x3, 6x6 + 5x5, or 5x5 + 3x3), where full-width horizontal lines interleave.
        for sub_x_lo, sub_x_hi, wf in (
            (x_lo, int(w * 0.66), 0.12),
            (x_lo, int(w * 0.56), 0.12),
            (int(w * 0.34), int(w * 0.66), 0.10),
        ):
            valid_grids = _scan_primary_and_same_height_grids(
                data,
                w,
                h,
                sub_x_lo,
                sub_x_hi,
                y_lo,
                y_hi,
                max(40, int(w * wf)),
                max_gap,
                lum_thresh,
            )
            if valid_grids:
                break

    if not valid_grids:
        return None, None, None

    if len(valid_grids) >= 3:
        # 3-grid layout: [left_tertiary, center_primary, right_secondary]
        return valid_grids[1], valid_grids[2], valid_grids[0]

    if len(valid_grids) == 2:
        g0, g1 = valid_grids[0], valid_grids[1]
        right3 = _detect_secondary_grid_right(
            data, w, h, g1, y_lo, y_hi, x_hi, max_gap, lum_thresh
        )
        if right3 is not None:
            return g1, right3, g0
        left3 = _detect_secondary_grid_left(
            data, w, h, g0, y_lo, y_hi, x_lo, max_gap, lum_thresh
        )
        if left3 is not None:
            return g0, g1, left3
        return g0, g1, None

    primary = valid_grids[0]
    right_sec = _detect_secondary_grid_right(
        data, w, h, primary, y_lo, y_hi, x_hi, max_gap, lum_thresh
    )
    left_sec = _detect_secondary_grid_left(
        data, w, h, primary, y_lo, y_hi, x_lo, max_gap, lum_thresh
    )
    if right_sec is not None and left_sec is not None:
        return primary, right_sec, left_sec
    if right_sec is not None:
        return primary, right_sec, None
    if left_sec is not None:
        return primary, left_sec, None
    return primary, None, None


def detect_grids(
    im: Image.Image, lum_thresh: int = 190
) -> tuple[GridGeometry | None, GridGeometry | None]:
    """Detect primary and optional secondary board grid geometries."""
    pri, sec, _tert = detect_all_grids(im, lum_thresh=lum_thresh)
    return pri, sec
