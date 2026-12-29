"""Canvas normalization and single/dual grid detection."""

from __future__ import annotations

from PIL import Image

from mv2_solver.models import GridGeometry


def normalize_canvas(im: Image.Image) -> tuple[Image.Image, int, int]:
    """Trim any full-width non-black top window title bar (e.g., windowed mode).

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
        return rgb.crop((0, top_trim, w, h)), 0, top_trim
    return rgb, 0, 0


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


def detect_grids(
    im: Image.Image, lum_thresh: int = 190
) -> tuple[GridGeometry | None, GridGeometry | None]:
    """Detect primary and optional secondary board grid geometries.

    Handles 5x5 through 8x8 boards across arbitrary screen resolutions.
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
    h_rows: list[int] = []
    for y in range(y_lo, y_hi):
        row = data[y * w + x_lo : y * w + x_hi]
        cnt = sum(1 for v in row if v > lum_thresh)
        if cnt >= min_row_white:
            h_rows.append(y)

    y_lines_all = _group_centers(h_rows, max_gap=max_gap)
    y_lines = _select_best_uniform_run(y_lines_all, min_cells=5, max_cells=8)
    if y_lines is None:
        return None, None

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
        return None, None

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
            # Check if the top border line is actually drawn between prev_x and x
            mid_lo = prev_x + max(2, int(gap * 0.15))
            mid_hi = x - max(2, int(gap * 0.15))
            span_mid = max(1, mid_hi - mid_lo)
            bright_cnt = 0
            for mx in range(mid_lo, mid_hi):
                if any(data[ty * w + mx] > lum_thresh for ty in range(max(0, y0_top - 2), min(h, y0_top + 3))):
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
            valid_grids.append(
                GridGeometry(rows=rows, cols=len(xs) - 1, x_lines=xs, y_lines=y_lines)
            )

    if not valid_grids:
        return None, None
    primary = valid_grids[0]
    secondary = valid_grids[1] if len(valid_grids) >= 2 else None
    return primary, secondary
