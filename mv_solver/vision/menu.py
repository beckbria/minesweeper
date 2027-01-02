"""Menu screen detection (Level List / Grid), entry classification, and exit button finder."""

from __future__ import annotations

from PIL import Image

from mv_solver.models import (
    DialogKind,
    MenuEntry,
    MenuEntryStatus,
    MenuScreenKind,
    MenuState,
    Rect,
)
from mv_solver.vision.board_detector import _group_centers, normalize_canvas
from mv_solver.vision.dialog import detect_dialog
from mv_solver.vision.glyphs import recognize_board_glyph, segment_text_line


def _has_hamburger_icon(canvas: Image.Image) -> bool:
    """Detect the three-bar hamburger icon in the top-left corner of menu screens."""
    w, h = canvas.size
    g = canvas.convert("L")
    data = g.tobytes()
    x0, x1 = int(w * 0.015), int(w * 0.055)
    y0, y1 = int(h * 0.03), int(h * 0.11)
    span_x = max(1, x1 - x0)
    bars: list[int] = []
    in_bar = False
    bs = 0
    for y in range(y0, y1):
        roff = y * w
        cnt = sum(1 for x in range(x0, x1) if data[roff + x] > 180)
        if cnt > span_x * 0.50:
            if not in_bar:
                bs = y
                in_bar = True
        else:
            if in_bar:
                bars.append(y - bs)
                in_bar = False
    if in_bar:
        bars.append(y1 - bs)
    if len(bars) != 3:
        return False
    min_h = max(2, int(h * 0.005))
    return all(b >= min_h for b in bars) and max(bars) - min(bars) <= max(3, int(h * 0.004))


def _has_top_right_toolbar(canvas: Image.Image) -> bool:
    """Detect the bright top-right X button toolbar present on puzzle screens."""
    w, h = canvas.size
    g = canvas.convert("L")
    data = g.tobytes()
    x0, x1 = int(w * 0.92), int(w * 0.995)
    y0, y1 = int(h * 0.01), int(h * 0.15)
    cnt = sum(
        1
        for y in range(y0, y1)
        for x in range(x0, x1)
        if data[y * w + x] > 160
    )
    return cnt > max(50, int(w * h * 0.0004))


def _extract_interior_features(
    rgb: Image.Image,
    rect: Rect,
    pad_frac: float,
    bright_thresh: int,
) -> tuple[float, float, int, int, list[list[int]]]:
    """Compute (bright_frac, yellow_frac, cw, ch, mask) inside a padded cell crop."""
    pad = max(3, int(min(rect.w, rect.h) * pad_frac))
    x0 = rect.x + pad
    y0 = rect.y + pad
    x1 = rect.x + rect.w - pad
    y1 = rect.y + rect.h - pad
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, 0, 0, []
    crop = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    raw = crop.tobytes()
    total = cw * ch
    yellow = 0
    bright = 0
    mask = [[0] * cw for _ in range(ch)]
    for py in range(ch):
        row = mask[py]
        base = py * cw * 3
        for px in range(cw):
            idx = base + px * 3
            r, g, b = raw[idx], raw[idx + 1], raw[idx + 2]
            if r > 170 and g > 170 and b < 80:
                yellow += 1
            if max(r, g, b) > bright_thresh:
                bright += 1
                row[px] = 1
    return bright / max(1, total), yellow / max(1, total), cw, ch, mask


def _is_lock_shape(mask: list[list[int]], cw: int, ch: int, bright_count: int) -> bool:
    """Return True if the binary interior mask has the solid lower body and tall aspect of a lock icon."""
    if not mask or cw <= 0 or ch <= 0 or bright_count <= 0:
        return False
    mx0, my0 = cw, ch
    mx1, my1 = -1, -1
    for py in range(ch):
        row = mask[py]
        for px in range(cw):
            if row[px]:
                if px < mx0:
                    mx0 = px
                if px > mx1:
                    mx1 = px
                if py < my0:
                    my0 = py
                if py > my1:
                    my1 = py
    if mx1 < mx0 or my1 < my0:
        return False
    mw = mx1 - mx0 + 1
    mh = my1 - my0 + 1
    fill = bright_count / max(1, mw * mh)
    mid_y = my0 + mh // 2
    lower_on = 0
    for py in range(mid_y, my1 + 1):
        row = mask[py]
        for px in range(mx0, mx1 + 1):
            lower_on += row[px]
    lower_fill = lower_on / max(1, (my1 - mid_y + 1) * mw)
    aspect = mw / max(1, mh)
    return fill > 0.50 and lower_fill > 0.60 and 0.45 <= aspect < 1.0


def _compute_glyph_fingerprint(mask: list[list[int]], cw: int, ch: int, size: int = 16) -> tuple[int, ...]:
    """Resample the binary glyph bounding box to a flat size x size binary tuple."""
    if not mask or cw <= 0 or ch <= 0:
        return ()
    mx0, my0 = cw, ch
    mx1, my1 = -1, -1
    for py in range(ch):
        row = mask[py]
        for px in range(cw):
            if row[px]:
                if px < mx0:
                    mx0 = px
                if px > mx1:
                    mx1 = px
                if py < my0:
                    my0 = py
                if py > my1:
                    my1 = py
    if mx1 < mx0 or my1 < my0:
        return ()
    mw = mx1 - mx0 + 1
    mh = my1 - my0 + 1
    out: list[int] = []
    for sy in range(size):
        src_y = my0 + min(mh - 1, (sy * mh) // size)
        row = mask[src_y]
        for sx in range(size):
            src_x = mx0 + min(mw - 1, (sx * mw) // size)
            out.append(row[src_x])
    return tuple(out)


def _classify_grid_cell(
    rgb: Image.Image,
    data: bytes,
    w: int,
    h: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    grid_pos: tuple[int, int],
    *,
    is_hashtag: bool = False,
    solve_to_target: int | None = None,
) -> MenuEntry:
    """Classify a single Grid menu cell (primary or hashtag column)."""
    bw = x1 - x0
    bh = y1 - y0
    rect = Rect(x0, y0, bw, bh)
    bright_frac, yellow_frac, cw, ch, mask = _extract_interior_features(
        rgb, rect, pad_frac=0.16, bright_thresh=95
    )
    bright_count = int(round(bright_frac * cw * ch))
    if yellow_frac > 0.015:
        status = MenuEntryStatus.COMPLETED
    elif bright_frac < 0.015:
        status = MenuEntryStatus.ELIGIBLE
    elif _is_lock_shape(mask, cw, ch, bright_count):
        status = MenuEntryStatus.LOCKED
    else:
        # Non-yellow, non-lock interior is treated as unsolved/eligible so only yellow cells count as solved.
        status = MenuEntryStatus.ELIGIBLE

    mid_x = (x0 + x1) // 2
    mid_y = (y0 + y1) // 2
    top_lum = max(data[ty * w + mid_x] for ty in range(max(0, y0 - 1), min(h, y0 + 2)))
    bot_lum = max(data[ty * w + mid_x] for ty in range(max(0, y1 - 1), min(h, y1 + 2)))
    left_lum = max(data[mid_y * w + tx] for tx in range(max(0, x0 - 1), min(w, x0 + 2)))
    right_lum = max(data[mid_y * w + tx] for tx in range(max(0, x1 - 1), min(w, x1 + 2)))
    bright_border = min(top_lum, bot_lum, left_lum, right_lum) > 190
    cx, cy = rect.center
    return MenuEntry(
        rect=rect,
        status=status,
        norm_center=(cx / max(1, w), cy / max(1, h)),
        norm_size=(bw / max(1, w), bh / max(1, h)),
        grid_pos=grid_pos,
        bright_border=bright_border,
        is_hashtag=is_hashtag,
        solve_to_target=solve_to_target,
    )


def _has_floating_header_strip(
    rgb: Image.Image,
    rects: list[Rect],
    dx: int,
    dy: int,
) -> bool:
    """Return True if at least half of `rects` have floating unboxed header text shifted by `(dx, dy)`."""
    if not rects:
        return False
    w, h = rgb.size
    hits = 0
    checked = 0
    for r in rects:
        px = r.x + dx
        py = r.y + dy
        if px < 0 or py < 0 or px + r.w > w or py + r.h > h:
            continue
        checked += 1
        bright_frac, _yellow_frac, _cw, _ch, _mask = _extract_interior_features(
            rgb, Rect(px, py, r.w, r.h), pad_frac=0.12, bright_thresh=90
        )
        if bright_frac >= 0.04:
            hits += 1
    return checked > 0 and hits * 2 >= checked


def _is_boxed_header_line(rgb: Image.Image, rects: list[Rect]) -> bool:
    """Return True if a row or column of boxed cells contains rule header labels rather than puzzle squares."""
    if not rects:
        return False
    header_like = 0
    for r in rects:
        bright_frac, yellow_frac, cw, ch, mask = _extract_interior_features(
            rgb, r, pad_frac=0.14, bright_thresh=80
        )
        if bright_frac < 0.015:
            return False
        bright_count = int(round(bright_frac * cw * ch))
        if _is_lock_shape(mask, cw, ch, bright_count):
            return False
        if yellow_frac <= 0.015:
            header_like += 1
        else:
            mx0, mx1 = cw, -1
            for py in range(ch):
                row = mask[py]
                for px in range(cw):
                    if row[px]:
                        if px < mx0:
                            mx0 = px
                        if px > mx1:
                            mx1 = px
            wfrac = (mx1 - mx0 + 1) / max(1, cw) if mx1 >= mx0 else 0.0
            if wfrac >= 0.68:
                header_like += 1
    return header_like * 2 >= len(rects)


def _detect_menu_grid_from_rects(
    canvas: Image.Image,
    rects: list[Rect],
    *,
    rgb: Image.Image | None = None,
    data: bytes | None = None,
) -> tuple[tuple[int, int], list[MenuEntry]] | None:
    """Cluster detected square cells into grid blocks and extract puzzle cells on Grid menu screens.

    Supports both classic single-band boxed-header grids (MV1 `5`..`8`, MV2 `5`..`8`) and
    multi-band unboxed-header crossover grids (MV2 `5+`..`8+`, such as `mv2-grid2.png`).
    """
    if len(rects) < 25:
        return None
    w, h = canvas.size
    if rgb is None:
        rgb = canvas.convert("RGB")
    if data is None:
        data = canvas.convert("L").tobytes()

    widths = sorted(r.w for r in rects)
    heights = sorted(r.h for r in rects)
    median_w = widths[len(widths) // 2]
    median_h = heights[len(heights) // 2]
    row_tol = max(1.0, 0.4 * median_h)
    col_tol = max(1.0, 0.4 * median_w)
    edge_tol_x = max(4.0, 0.18 * median_w)
    edge_tol_y = max(4.0, 0.18 * median_h)

    # Build adjacency graph between rects sharing a horizontal or vertical grid border
    n = len(rects)
    adj: list[list[int]] = [[] for _ in range(n)]
    centers = [r.center for r in rects]
    for i in range(n):
        ra = rects[i]
        ax, ay = centers[i]
        ax2 = ra.x + ra.w
        ay2 = ra.y + ra.h
        for j in range(i + 1, n):
            rb = rects[j]
            bx, by = centers[j]
            horiz = abs(ay - by) <= row_tol and (
                abs(ax2 - rb.x) <= edge_tol_x or abs((rb.x + rb.w) - ra.x) <= edge_tol_x
            )
            vert = abs(ax - bx) <= col_tol and (
                abs(ay2 - rb.y) <= edge_tol_y or abs((rb.y + rb.h) - ra.y) <= edge_tol_y
            )
            if horiz or vert:
                adj[i].append(j)
                adj[j].append(i)

    # Connected components -> rectangular grid blocks
    visited = [False] * n
    blocks: list[dict[str, object]] = []
    has_primary_grid = False

    for i in range(n):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp: list[Rect] = []
        while stack:
            cur = stack.pop()
            comp.append(rects[cur])
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)

        # Group component rects into local rows and columns
        row_centers: list[float] = []
        for r in sorted(comp, key=lambda b: b.center[1]):
            cy = r.center[1]
            if not row_centers or abs(cy - row_centers[-1]) > row_tol:
                row_centers.append(float(cy))
        col_centers: list[float] = []
        for r in sorted(comp, key=lambda b: b.center[0]):
            cx = r.center[0]
            if not col_centers or abs(cx - col_centers[-1]) > col_tol:
                col_centers.append(float(cx))

        n_rows = len(row_centers)
        n_cols = len(col_centers)
        if n_rows < 2 or n_cols < 1 or len(comp) != n_rows * n_cols:
            continue

        cells: dict[tuple[int, int], Rect] = {}
        valid = True
        for r in comp:
            cx, cy = r.center
            ri = min(range(n_rows), key=lambda k: abs(cy - row_centers[k]))
            ci = min(range(n_cols), key=lambda k: abs(cx - col_centers[k]))
            if (ri, ci) in cells:
                valid = False
                break
            cells[(ri, ci)] = r
        if not valid or len(cells) != n_rows * n_cols:
            continue

        x0 = min(r.x for r in comp)
        y0 = min(r.y for r in comp)
        x1 = max(r.x + r.w for r in comp)
        y1 = max(r.y + r.h for r in comp)
        if n_rows >= 5 and n_cols >= 5 and 0.55 <= n_cols / n_rows <= 1.80:
            has_primary_grid = True
        blocks.append(
            {
                "n_rows": n_rows,
                "n_cols": n_cols,
                "cells": cells,
                "row_ys": row_centers,
                "col_xs": col_centers,
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
            }
        )

    if not has_primary_grid or not blocks:
        return None

    # Group blocks into horizontal bands (top-to-bottom), then sort left-to-right within each band
    blocks.sort(key=lambda b: (int(b["y0"]), int(b["x0"])))  # type: ignore[arg-type]
    bands: list[list[dict[str, object]]] = []
    for blk in blocks:
        by0 = int(blk["y0"])  # type: ignore[arg-type]
        if not bands or abs(by0 - int(bands[-1][0]["y0"])) > 0.5 * median_h:  # type: ignore[arg-type]
            bands.append([blk])
        else:
            bands[-1].append(blk)
    for band in bands:
        band.sort(key=lambda b: int(b["x0"]))  # type: ignore[arg-type]

    # Determine boxed header offsets (start_row, start_col) for each block
    cell_w_step = int(round(median_w))
    cell_h_step = int(round(median_h))
    processed_blocks: list[tuple[int, dict[str, object]]] = []

    for band_idx, band in enumerate(bands):
        for blk in band:
            n_rows = int(blk["n_rows"])  # type: ignore[arg-type]
            n_cols = int(blk["n_cols"])  # type: ignore[arg-type]
            cells = blk["cells"]  # type: ignore[assignment]
            col_xs: list[float] = blk["col_xs"]  # type: ignore[assignment]
            bx0 = int(blk["x0"])  # type: ignore[arg-type]
            bx1 = int(blk["x1"])  # type: ignore[arg-type]

            # Find closest earlier-band block overlapping horizontally directly above this block
            upper_blk: dict[str, object] | None = None
            if band_idx > 0:
                for prev_band_idx, prev_blk in processed_blocks:
                    if prev_band_idx >= band_idx:
                        continue
                    px0 = int(prev_blk["puzzle_x0"])  # type: ignore[arg-type]
                    px1 = int(prev_blk["puzzle_x1"])  # type: ignore[arg-type]
                    overlap = min(px1, bx1) - max(px0, bx0)
                    if overlap >= 0.5 * median_w:
                        if upper_blk is None or int(prev_blk["y1"]) > int(upper_blk["y1"]):  # type: ignore[arg-type]
                            upper_blk = prev_blk

            row0_rects = [cells[(0, c)] for c in range(n_cols)]
            if upper_blk is not None:
                start_row = 0
            elif n_rows >= 2 and not _has_floating_header_strip(rgb, row0_rects, 0, -cell_h_step):
                start_row = 1 if _is_boxed_header_line(rgb, row0_rects) else 0
            else:
                start_row = 0

            col0_rects = [cells[(r, 0)] for r in range(start_row, n_rows)]
            solve10_col0 = False
            if n_cols < 2:
                start_col = 0
            elif upper_blk is not None:
                up_col_xs: list[float] = upper_blk["puzzle_col_xs"]  # type: ignore[assignment]
                if up_col_xs and (up_col_xs[0] - col_xs[0]) >= 0.5 * median_w:
                    if int(upper_blk["start_col"]) == 0:  # type: ignore[arg-type]
                        # Multi-band unboxed-header crossover layout (e.g. mv2-grid2.png):
                        # the protruding lower-left column (#, E2#, L2#) is clickable and
                        # must be solved to count 10 rather than treated as row captions.
                        start_col = 0
                        solve10_col0 = True
                    else:
                        start_col = 1
                elif _has_floating_header_strip(rgb, col0_rects, -cell_w_step, 0):
                    start_col = 0
                else:
                    start_col = 1 if _is_boxed_header_line(rgb, col0_rects) else 0
            elif _has_floating_header_strip(rgb, col0_rects, -cell_w_step, 0):
                start_col = 0
            else:
                start_col = 1 if _is_boxed_header_line(rgb, col0_rects) else 0

            align_col_start = 1 if solve10_col0 else start_col
            blk["start_row"] = start_row
            blk["start_col"] = start_col
            blk["solve10_col0"] = solve10_col0
            blk["puzzle_col_xs"] = col_xs[align_col_start:]
            blk["puzzle_x0"] = min(cells[(start_row, c)].x for c in range(align_col_start, n_cols))
            blk["puzzle_x1"] = max(
                cells[(start_row, c)].x + cells[(start_row, c)].w for c in range(align_col_start, n_cols)
            )
            processed_blocks.append((band_idx, blk))

    primary_blk = bands[0][0]
    p_rows = int(primary_blk["n_rows"])  # type: ignore[arg-type]
    p_cols = int(primary_blk["n_cols"])  # type: ignore[arg-type]

    global_col_xs: dict[int, float] = {}
    next_col_offset = p_cols
    next_neg_col = -1
    primary_entries: list[MenuEntry] = []
    secondary_tagged: list[tuple[int, int, MenuEntry]] = []

    row_offset = 0
    for band_idx, band in enumerate(bands):
        band_max_row = row_offset
        for block_idx, blk in enumerate(band):
            is_primary = band_idx == 0 and block_idx == 0
            n_rows = int(blk["n_rows"])  # type: ignore[arg-type]
            n_cols = int(blk["n_cols"])  # type: ignore[arg-type]
            start_row = int(blk["start_row"])  # type: ignore[arg-type]
            start_col = int(blk["start_col"])  # type: ignore[arg-type]
            solve10_col0 = bool(blk["solve10_col0"])
            cells = blk["cells"]  # type: ignore[assignment]
            col_xs = blk["col_xs"]  # type: ignore[assignment]

            col_map: dict[int, int] = {}
            for c in range(start_col, n_cols):
                if is_primary:
                    col_map[c] = c
                    global_col_xs[c] = col_xs[c]
                elif solve10_col0 and c == 0:
                    matched_gc = next(
                        (gc for gc, gx in global_col_xs.items() if abs(col_xs[c] - gx) <= col_tol),
                        None,
                    )
                    if matched_gc is not None:
                        col_map[c] = matched_gc
                    else:
                        col_map[c] = next_neg_col
                        global_col_xs[next_neg_col] = col_xs[c]
                        next_neg_col -= 1
                else:
                    matched_gc = next(
                        (gc for gc, gx in global_col_xs.items() if abs(col_xs[c] - gx) <= col_tol),
                        None,
                    )
                    if matched_gc is not None:
                        col_map[c] = matched_gc
                    else:
                        col_map[c] = next_col_offset
                        global_col_xs[next_col_offset] = col_xs[c]
                        next_col_offset += 1

            for r in range(start_row, n_rows):
                gr = row_offset + r
                if gr > band_max_row:
                    band_max_row = gr
                for c in range(start_col, n_cols):
                    rect = cells[(r, c)]
                    entry = _classify_grid_cell(
                        rgb,
                        data,
                        w,
                        h,
                        rect.x,
                        rect.y,
                        rect.x + rect.w,
                        rect.y + rect.h,
                        (gr, col_map[c]),
                        is_hashtag=not is_primary,
                        solve_to_target=10 if (solve10_col0 and c == 0) else None,
                    )
                    if is_primary:
                        primary_entries.append(entry)
                    else:
                        secondary_tagged.append((band_idx, block_idx, entry))
        row_offset = band_max_row + 1

    # Sort primary cells: bright-bordered first, then row-major (r, c)
    primary_entries.sort(key=lambda e: (not e.bright_border, e.grid_pos or (0, 0)))

    # Sort secondary/hashtag blocks: bright-bordered first, then band/block order
    # (column-major in band 0 to preserve MV1 #/#' & MV2 right-grid behavior; row-major in lower bands)
    secondary_tagged.sort(
        key=lambda item: (
            not item[2].bright_border,
            item[0],
            item[1],
            (item[2].grid_pos[1], item[2].grid_pos[0])
            if (item[0] == 0 and item[2].grid_pos is not None)
            else (item[2].grid_pos or (0, 0)),
        )
    )
    secondary_entries = [item[2] for item in secondary_tagged]

    # Prioritize all bright-bordered squares before dimmed ones:
    # primary bright (left 7x7) -> secondary bright (e.g. MV2 right 2x7 / MV1 # 1x7)
    # -> primary dim -> secondary dim.
    ordered_entries = (
        [e for e in primary_entries if e.bright_border]
        + [e for e in secondary_entries if e.bright_border]
        + [e for e in primary_entries if not e.bright_border]
        + [e for e in secondary_entries if not e.bright_border]
    )

    return (p_rows, p_cols), ordered_entries


def _detect_menu_grid(canvas: Image.Image) -> tuple[tuple[int, int], list[MenuEntry]] | None:
    """Detect the primary grid and any secondary grid rectangles on Grid menu screens."""
    w, _h = canvas.size
    rgb = canvas.convert("RGB")
    data = canvas.convert("L").tobytes()
    rects = _find_atomic_rects(canvas, int(w * 0.04), int(w * 0.81), gray_data=data)
    return _detect_menu_grid_from_rects(canvas, rects, rgb=rgb, data=data)


def _is_plus_glyph(glyph: Image.Image, cell_h: int) -> bool:
    """Return True if a segmented foreground crop has the symmetric cross shape of `'+'`."""
    gw, gh = glyph.size
    if gw < 4 or gh < 4 or gh < cell_h * 0.22:
        return False
    if not (0.65 <= gw / max(1, gh) <= 1.40):
        return False
    gdata = glyph.tobytes()
    my0 = max(0, gh // 2 - max(1, gh // 6))
    my1 = min(gh, gh // 2 + max(1, gh // 6) + 1)
    h_cov = sum(
        1 for x in range(gw) if any(gdata[y * gw + x] > 100 for y in range(my0, my1))
    ) / gw
    mx0 = max(0, gw // 2 - max(1, gw // 6))
    mx1 = min(gw, gw // 2 + max(1, gw // 6) + 1)
    v_cov = sum(
        1 for y in range(gh) if any(gdata[y * gw + x] > 100 for x in range(mx0, mx1))
    ) / gh
    if h_cov < 0.80 or v_cov < 0.75:
        return False
    cw3, ch3 = max(1, gw // 3), max(1, gh // 3)
    corners = (
        (0, cw3, 0, ch3),
        (gw - cw3, gw, 0, ch3),
        (0, cw3, gh - ch3, gh),
        (gw - cw3, gw, gh - ch3, gh),
    )
    for cx0, cx1, cy0, cy1 in corners:
        on = sum(
            1
            for y in range(cy0, cy1)
            for x in range(cx0, cx1)
            if gdata[y * gw + x] > 100
        )
        if on / max(1, (cx1 - cx0) * (cy1 - cy0)) > 0.25:
            return False
    return True


def _is_grid_nav_box(rgb: Image.Image, rect: Rect, status: MenuEntryStatus) -> bool:
    """Return True if a sidebar navigation box displays a numeric grid label (optionally followed by `'+'` and/or `'!'`)."""
    if status == MenuEntryStatus.LOCKED:
        return False
    pad = max(2, int(min(rect.w, rect.h) * 0.08))
    x0 = rect.x + pad
    y0 = rect.y + pad
    x1 = rect.x + rect.w - pad
    y1 = rect.y + rect.h - pad
    if x1 <= x0 or y1 <= y0:
        return False
    crop_rgb = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop_rgb.size
    raw = crop_rgb.tobytes()
    fg_bytes = bytearray(cw * ch)
    for idx in range(cw * ch):
        pr, pg, pb = raw[idx * 3], raw[idx * 3 + 1], raw[idx * 3 + 2]
        if max(pr, pg, pb) > 155:
            fg_bytes[idx] = int(0.299 * pr + 0.587 * pg + 0.114 * pb)
    fg_im = Image.frombytes("L", (cw, ch), bytes(fg_bytes))
    boxes = segment_text_line(fg_im, thresh=100, do_strip=False, split_thresh=140)
    if not (1 <= len(boxes) <= 4):
        return False
    digit_boxes = list(boxes)
    while len(digit_boxes) >= 2:
        lx0, ly0, lx1, ly1 = digit_boxes[-1]
        lw, lh = lx1 - lx0, ly1 - ly0
        if lw / max(1, lh) < 0.45 and lh >= ch * 0.35:
            digit_boxes.pop()
            continue
        if _is_plus_glyph(fg_im.crop((lx0, ly0, lx1, ly1)), ch):
            digit_boxes.pop()
            continue
        break
    if not digit_boxes:
        return False
    for bx0, by0, bx1, by1 in digit_boxes:
        if (by1 - by0) < ch * 0.35:
            return False
        g = fg_im.crop((bx0, by0, bx1, by1))
        ch_pred, score = recognize_board_glyph(g, allow_radical=False, allow_question=True)
        if not (ch_pred.isdigit() and score >= 0.55):
            return False
    return True


def _is_ampersand_nav_box(rgb: Image.Image, rect: Rect, status: MenuEntryStatus) -> bool:
    """Return True if a sidebar navigation box displays MV2's `&'` or `&'!` label.

    These MV2 level-list pages contain darker-grey optional rows (such as `EM`, `EP`,
    `LA`, `EL`, `UL`, `UEL`) that can remain unsolved even after the sidebar tab turns
    yellow, so `--fullauto` verifies them in Phase 2 alongside numeric grid tabs.
    """
    if status == MenuEntryStatus.LOCKED:
        return False
    pad = max(2, int(min(rect.w, rect.h) * 0.08))
    x0 = rect.x + pad
    y0 = rect.y + pad
    x1 = rect.x + rect.w - pad
    y1 = rect.y + rect.h - pad
    if x1 <= x0 or y1 <= y0:
        return False
    crop_rgb = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop_rgb.size
    raw = crop_rgb.tobytes()
    fg_bytes = bytearray(cw * ch)
    for idx in range(cw * ch):
        pr, pg, pb = raw[idx * 3], raw[idx * 3 + 1], raw[idx * 3 + 2]
        if max(pr, pg, pb) > 155:
            fg_bytes[idx] = int(0.299 * pr + 0.587 * pg + 0.114 * pb)
    fg_im = Image.frombytes("L", (cw, ch), bytes(fg_bytes))
    boxes = segment_text_line(fg_im, thresh=100, do_strip=False, split_thresh=140)
    if not (2 <= len(boxes) <= 3):
        return False
    work = list(boxes)
    if len(work) == 3:
        lx0, ly0, lx1, ly1 = work[-1]
        lw, lh = lx1 - lx0, ly1 - ly0
        if lw / max(1, lh) < 0.45 and lh >= ch * 0.35:
            work.pop()
        else:
            return False
    if len(work) != 2:
        return False
    # Second box must be a small superscript prime in the upper half
    _px0, py0, _px1, py1 = work[1]
    ph = py1 - py0
    if not (ph <= ch * 0.35 and (py0 + py1) / 2 < ch * 0.50):
        return False
    # First box must be ampersand (roughly square, tall, neither `+` nor a digit)
    ax0, ay0, ax1, ay1 = work[0]
    aw, ah = ax1 - ax0, ay1 - ay0
    if ah < ch * 0.35 or not (0.70 <= aw / max(1, ah) <= 1.35):
        return False
    ag = fg_im.crop((ax0, ay0, ax1, ay1))
    if _is_plus_glyph(ag, ch):
        return False
    ch_pred, score = recognize_board_glyph(ag, allow_radical=False, allow_question=True)
    if ch_pred.isdigit() and score >= 0.55:
        return False
    return True


def _is_double_bang_nav_box(rgb: Image.Image, rect: Rect, status: MenuEntryStatus) -> bool:
    """Return True if a sidebar navigation box displays MV2's `!!` label.

    Unlike other non-grid (`LEVEL_LIST`) pages (including `!`), squares on the `!!`
    page require only a single solve rather than 10.
    """
    if status == MenuEntryStatus.LOCKED:
        return False
    pad = max(2, int(min(rect.w, rect.h) * 0.08))
    x0 = rect.x + pad
    y0 = rect.y + pad
    x1 = rect.x + rect.w - pad
    y1 = rect.y + rect.h - pad
    if x1 <= x0 or y1 <= y0:
        return False
    crop_rgb = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop_rgb.size
    raw = crop_rgb.tobytes()
    fg_bytes = bytearray(cw * ch)
    for idx in range(cw * ch):
        pr, pg, pb = raw[idx * 3], raw[idx * 3 + 1], raw[idx * 3 + 2]
        if max(pr, pg, pb) > 155:
            fg_bytes[idx] = int(0.299 * pr + 0.587 * pg + 0.114 * pb)
    fg_im = Image.frombytes("L", (cw, ch), bytes(fg_bytes))
    boxes = segment_text_line(fg_im, thresh=100, do_strip=False, split_thresh=140)
    if len(boxes) != 2:
        return False
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = boxes
    aw, ah = ax1 - ax0, ay1 - ay0
    bw, bh = bx1 - bx0, by1 - by0
    if ah < ch * 0.35 or bh < ch * 0.35:
        return False
    if aw / max(1, ah) >= 0.40 or bw / max(1, bh) >= 0.40:
        return False
    if min(ah, bh) / max(1, max(ah, bh)) < 0.80:
        return False
    v_tol = max(2, int(ch * 0.10))
    return abs(ay0 - by0) <= v_tol and abs(ay1 - by1) <= v_tol


def _has_selected_background(rgb: Image.Image, rect: Rect, pad_frac: float = 0.14) -> bool:
    """Return True if a box interior has the olive-yellow active-section highlight background."""
    pad = max(3, int(min(rect.w, rect.h) * pad_frac))
    x0 = rect.x + pad
    y0 = rect.y + pad
    x1 = rect.x + rect.w - pad
    y1 = rect.y + rect.h - pad
    if x1 <= x0 or y1 <= y0:
        return False
    crop = rgb.crop((x0, y0, x1, y1))
    cw, ch = crop.size
    raw = crop.tobytes()
    total = cw * ch
    olive = 0
    for i in range(0, len(raw), 3):
        r, g, b = raw[i], raw[i + 1], raw[i + 2]
        if 25 <= r <= 140 and 25 <= g <= 140 and b <= 40 and (r - b) >= 20 and (g - b) >= 20:
            olive += 1
    return (olive / max(1, total)) > 0.30


def _find_atomic_rects(
    canvas: Image.Image,
    x_lo: int,
    x_hi: int,
    *,
    gray_data: bytes | None = None,
) -> list[Rect]:
    """Detect closed atomic square box rectangles in `[x_lo, x_hi)`."""
    w, h = canvas.size
    data = gray_data if gray_data is not None else canvas.convert("L").tobytes()
    border_thresh = 80
    y_lo, y_hi = int(h * 0.02), int(h * 0.97)
    max_gap = max(2, int(round(h / 350)))
    min_seg = max(10, int(h * 0.035))

    hy_set: list[int] = []
    for y in range(y_lo, y_hi):
        row = data[y * w : (y + 1) * w]
        run = 0
        for x in range(x_lo, x_hi):
            if row[x] > border_thresh:
                run += 1
                if run >= min_seg:
                    hy_set.append(y)
                    break
            else:
                run = 0
    hy_groups = _group_centers(hy_set, max_gap=max_gap)

    vx_set: list[int] = []
    for x in range(x_lo, x_hi):
        run = 0
        for y in range(y_lo, y_hi):
            if data[y * w + x] > border_thresh:
                run += 1
                if run >= min_seg:
                    vx_set.append(x)
                    break
            else:
                run = 0
    vx_groups = _group_centers(vx_set, max_gap=max_gap)

    band = max(2, int(round(h / 500)))

    def has_h_edge(y: int, xa: int, xb: int) -> bool:
        span = xb - xa
        if span <= 4:
            return False
        cnt = 0
        ty0 = max(0, y - band)
        ty1 = min(h, y + band + 1)
        for x in range(xa + 2, xb - 1):
            if any(data[ty * w + x] > border_thresh for ty in range(ty0, ty1)):
                cnt += 1
        return cnt >= (span - 3) * 0.85

    def has_v_edge(x: int, ya: int, yb: int) -> bool:
        span = yb - ya
        if span <= 4:
            return False
        cnt = 0
        tx0 = max(0, x - band)
        tx1 = min(w, x + band + 1)
        for y in range(ya + 2, yb - 1):
            roff = y * w
            if any(data[roff + tx] > border_thresh for tx in range(tx0, tx1)):
                cnt += 1
        return cnt >= (span - 3) * 0.85

    min_s = int(h * 0.04)
    max_s = int(h * 0.12)
    boxes: list[Rect] = []

    for yi_idx, y0 in enumerate(hy_groups):
        for xi_idx, x0 in enumerate(vx_groups):
            found: Rect | None = None
            for yj_idx in range(yi_idx + 1, len(hy_groups)):
                y1 = hy_groups[yj_idx]
                bh = y1 - y0
                if bh < min_s:
                    continue
                if bh > max_s:
                    break
                for xj_idx in range(xi_idx + 1, len(vx_groups)):
                    x1 = vx_groups[xj_idx]
                    bw = x1 - x0
                    if bw < min_s:
                        continue
                    if bw > max_s:
                        break
                    if not (0.85 <= bw / bh <= 1.15):
                        continue
                    if (
                        has_h_edge(y0, x0, x1)
                        and has_h_edge(y1, x0, x1)
                        and has_v_edge(x0, y0, y1)
                        and has_v_edge(x1, y0, y1)
                    ):
                        sub = False
                        for ym in hy_groups[yi_idx + 1 : yj_idx]:
                            if ym - y0 >= min_s and y1 - ym >= min_s and has_h_edge(ym, x0, x1):
                                sub = True
                                break
                        if not sub:
                            for xm in vx_groups[xi_idx + 1 : xj_idx]:
                                if xm - x0 >= min_s and x1 - xm >= min_s and has_v_edge(xm, y0, y1):
                                    sub = True
                                    break
                        if not sub:
                            found = Rect(x0, y0, bw, bh)
                            break
                if found is not None:
                    break
            if found is not None:
                boxes.append(found)
    return boxes


def _classify_atomic_boxes(
    canvas: Image.Image,
    boxes: list[Rect],
    *,
    detect_selected: bool = False,
    rgb: Image.Image | None = None,
    gray_data: bytes | None = None,
) -> list[MenuEntry]:
    """Classify a list of atomic box rectangles in row-major order."""
    if not boxes:
        return []
    w, h = canvas.size
    if rgb is None:
        rgb = canvas.convert("RGB")
    data = gray_data if gray_data is not None else canvas.convert("L").tobytes()

    heights = sorted(b.h for b in boxes)
    median_h = heights[len(heights) // 2]
    row_tol = max(1.0, 0.4 * median_h)

    # Group boxes into rows by y-center within 0.4 * median_h, then sort left-to-right
    boxes_by_y = sorted(boxes, key=lambda b: b.center[1])
    rows_grouped: list[list[Rect]] = []
    for box in boxes_by_y:
        cy = box.center[1]
        if not rows_grouped or abs(cy - rows_grouped[-1][0].center[1]) > row_tol:
            rows_grouped.append([box])
        else:
            rows_grouped[-1].append(box)

    entries: list[MenuEntry] = []
    for row_boxes in rows_grouped:
        row_boxes.sort(key=lambda b: b.center[0])
        for rect in row_boxes:
            bright_frac, yellow_frac, cw, ch, mask = _extract_interior_features(
                rgb, rect, pad_frac=0.14, bright_thresh=90 if detect_selected else 75
            )
            bright_count = int(round(bright_frac * cw * ch))
            if yellow_frac > 0.015:
                status = MenuEntryStatus.COMPLETED
            elif bright_frac < 0.015:
                status = MenuEntryStatus.LOCKED
            elif _is_lock_shape(mask, cw, ch, bright_count):
                status = MenuEntryStatus.LOCKED
            else:
                status = MenuEntryStatus.ELIGIBLE
            fp = _compute_glyph_fingerprint(mask, cw, ch)
            is_selected = _has_selected_background(rgb, rect, pad_frac=0.14) if detect_selected else False
            is_grid_nav = _is_grid_nav_box(rgb, rect, status) if detect_selected else False
            has_optional = _is_ampersand_nav_box(rgb, rect, status) if detect_selected else False
            is_double_bang = _is_double_bang_nav_box(rgb, rect, status) if detect_selected else False
            rx0, ry0 = rect.x, rect.y
            rx1, ry1 = rect.x + rect.w, rect.y + rect.h
            mid_x, mid_y = (rx0 + rx1) // 2, (ry0 + ry1) // 2
            top_lum = max(data[ty * w + mid_x] for ty in range(max(0, ry0 - 1), min(h, ry0 + 2)))
            bot_lum = max(data[ty * w + mid_x] for ty in range(max(0, ry1 - 1), min(h, ry1 + 2)))
            left_lum = max(data[mid_y * w + tx] for tx in range(max(0, rx0 - 1), min(w, rx0 + 2)))
            right_lum = max(data[mid_y * w + tx] for tx in range(max(0, rx1 - 1), min(w, rx1 + 2)))
            bright_border = min(top_lum, bot_lum, left_lum, right_lum) > 190
            cx, cy = rect.center
            entries.append(
                MenuEntry(
                    rect=rect,
                    status=status,
                    norm_center=(cx / max(1, w), cy / max(1, h)),
                    norm_size=(rect.w / max(1, w), rect.h / max(1, h)),
                    grid_pos=None,
                    bright_border=bright_border,
                    fingerprint=fp,
                    selected=is_selected,
                    is_grid_nav=is_grid_nav,
                    has_optional_levels=has_optional,
                    is_double_bang_nav=is_double_bang,
                )
            )
    return entries


def _detect_atomic_boxes(
    canvas: Image.Image,
    x_lo: int,
    x_hi: int,
    *,
    detect_selected: bool = False,
) -> list[MenuEntry]:
    """Detect closed atomic square boxes in `[x_lo, x_hi)` and classify each by interior glyph."""
    rgb = canvas.convert("RGB")
    data = canvas.convert("L").tobytes()
    boxes = _find_atomic_rects(canvas, x_lo, x_hi, gray_data=data)
    return _classify_atomic_boxes(canvas, boxes, detect_selected=detect_selected, rgb=rgb, gray_data=data)


def _detect_level_list_boxes(canvas: Image.Image) -> list[MenuEntry]:
    """Detect closed atomic square boxes in the main area of Level List screens."""
    w, _h = canvas.size
    return _detect_atomic_boxes(canvas, int(w * 0.05), int(w * 0.81), detect_selected=False)


def order_entries_column_major(entries: list[MenuEntry]) -> list[MenuEntry]:
    """Order menu entries column-by-column (left-to-right columns, top-to-bottom within each column)."""
    if len(entries) <= 1:
        return list(entries)
    widths = sorted(e.rect.w for e in entries)
    median_w = widths[len(widths) // 2]
    col_tol = max(1.0, 0.4 * median_w)

    by_x = sorted(entries, key=lambda e: (e.rect.center[0], e.rect.center[1]))
    cols_grouped: list[list[MenuEntry]] = []
    for entry in by_x:
        cx = entry.rect.center[0]
        if not cols_grouped or abs(cx - cols_grouped[-1][0].rect.center[0]) > col_tol:
            cols_grouped.append([entry])
        else:
            cols_grouped[-1].append(entry)

    ordered: list[MenuEntry] = []
    for col_entries in cols_grouped:
        col_entries.sort(key=lambda e: (e.rect.center[1], e.rect.center[0]))
        ordered.extend(col_entries)
    return ordered


def _detect_section_nav_boxes(canvas: Image.Image) -> list[MenuEntry]:
    """Detect the right-hand section navigation grid boxes on menu screens in column-major order."""
    w, _h = canvas.size
    return order_entries_column_major(
        _detect_atomic_boxes(canvas, int(w * 0.81), w, detect_selected=True)
    )


def _offset_entry(entry: MenuEntry, dx: int, dy: int) -> MenuEntry:
    if dx == 0 and dy == 0:
        return entry
    return MenuEntry(
        rect=entry.rect.offset(dx, dy),
        status=entry.status,
        norm_center=entry.norm_center,
        norm_size=entry.norm_size,
        grid_pos=entry.grid_pos,
        bright_border=entry.bright_border,
        fingerprint=entry.fingerprint,
        selected=entry.selected,
        is_hashtag=entry.is_hashtag,
        is_grid_nav=entry.is_grid_nav,
        has_optional_levels=entry.has_optional_levels,
        is_double_bang_nav=entry.is_double_bang_nav,
        solve_to_target=entry.solve_to_target,
    )


def detect_menu(im: Image.Image) -> MenuState:
    """Identify the current screenshot as LEVEL_LIST, GRID, or UNKNOWN and extract entries."""
    orig_size = im.size
    canvas, off_x, off_y = normalize_canvas(im)
    dialog, _ = detect_dialog(canvas)
    if (
        dialog.kind != DialogKind.NONE
        or _has_top_right_toolbar(canvas)
        or not _has_hamburger_icon(canvas)
    ):
        return MenuState(
            kind=MenuScreenKind.UNKNOWN,
            image_size=orig_size,
            canvas_offset=(off_x, off_y),
        )

    w, _h = canvas.size
    rgb = canvas.convert("RGB")
    data = canvas.convert("L").tobytes()
    main_rects = _find_atomic_rects(canvas, int(w * 0.04), int(w * 0.81), gray_data=data)

    grid_res = _detect_menu_grid_from_rects(canvas, main_rects, rgb=rgb, data=data)
    if grid_res is not None:
        grid_shape, entries = grid_res
        nav_sections = _detect_section_nav_boxes(canvas)
        if off_x or off_y:
            entries = [_offset_entry(e, off_x, off_y) for e in entries]
            nav_sections = [_offset_entry(e, off_x, off_y) for e in nav_sections]
        return MenuState(
            kind=MenuScreenKind.GRID,
            entries=entries,
            grid_shape=grid_shape,
            image_size=orig_size,
            canvas_offset=(off_x, off_y),
            nav_sections=nav_sections,
        )

    boxes = _classify_atomic_boxes(canvas, main_rects, detect_selected=False, rgb=rgb, gray_data=data)
    if boxes:
        nav_sections = _detect_section_nav_boxes(canvas)
        if off_x or off_y:
            boxes = [_offset_entry(e, off_x, off_y) for e in boxes]
            nav_sections = [_offset_entry(e, off_x, off_y) for e in nav_sections]
        return MenuState(
            kind=MenuScreenKind.LEVEL_LIST,
            entries=boxes,
            image_size=orig_size,
            canvas_offset=(off_x, off_y),
            nav_sections=nav_sections,
        )

    return MenuState(
        kind=MenuScreenKind.UNKNOWN,
        image_size=orig_size,
        canvas_offset=(off_x, off_y),
    )


def detect_exit_button(im: Image.Image) -> Rect | None:
    """Locate the top-right square `X` exit button on puzzle screens."""
    canvas, off_x, off_y = normalize_canvas(im)
    w, h = canvas.size
    gray = canvas.convert("L")
    data = gray.tobytes()
    max_gap = max(2, int(round(h / 350)))
    x0, x1 = int(w * 0.92), int(w * 0.995)
    y0, y1 = int(h * 0.01), int(h * 0.15)
    vcols = [
        x
        for x in range(x0, x1)
        if sum(1 for y in range(y0, y1) if data[y * w + x] > 140) >= h * 0.05
    ]
    vxs = _group_centers(vcols, max_gap=max_gap)
    if len(vxs) < 2:
        return None
    bx0, bx1 = vxs[-2], vxs[-1]
    bw = bx1 - bx0
    if bw < h * 0.04:
        return None
    hrows = [
        y
        for y in range(y0, y1)
        if sum(1 for x in range(bx0, bx1 + 1) if data[y * w + x] > 140) >= bw * 0.70
    ]
    hys = _group_centers(hrows, max_gap=max_gap)
    if len(hys) < 2:
        return None
    by0, by1 = hys[0], hys[-1]
    bh = by1 - by0
    if bh <= 0 or not (0.80 <= bw / bh <= 1.25):
        return None
    rect = Rect(bx0, by0, bw, bh)
    return rect.offset(off_x, off_y) if (off_x or off_y) else rect


def _fingerprint_iou(a: tuple[int, ...], b: tuple[int, ...]) -> float:
    inter = 0
    union = 0
    for x, y in zip(a, b):
        if x and y:
            inter += 1
            union += 1
        elif x or y:
            union += 1
    return inter / max(1, union)


def entries_match(a: MenuEntry, b: MenuEntry) -> bool:
    """Return True if two menu entries refer to the same section/square across scans."""
    if a.grid_pos is not None and b.grid_pos is not None:
        return a.grid_pos == b.grid_pos
    max_w = max(a.norm_size[0], b.norm_size[0])
    max_h = max(a.norm_size[1], b.norm_size[1])
    if (
        abs(a.norm_center[0] - b.norm_center[0]) <= 0.45 * max_w
        and abs(a.norm_center[1] - b.norm_center[1]) <= 0.45 * max_h
    ):
        return True
    # Secondary fallback only if box scale changed significantly
    scale_diff = abs(a.norm_size[0] - b.norm_size[0]) / max(1e-6, b.norm_size[0])
    if (
        scale_diff > 0.05
        and a.fingerprint
        and b.fingerprint
        and len(a.fingerprint) == len(b.fingerprint)
    ):
        return _fingerprint_iou(a.fingerprint, b.fingerprint) >= 0.90
    return False
