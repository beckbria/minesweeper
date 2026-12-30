#!/usr/bin/env python3
"""Deterministically extract scale-invariant glyph templates from rules2/ screenshots."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RULES1 = ROOT / "rules1"
RULES2 = ROOT / "rules2"
UX = ROOT / "ux"
OUT_PATH = ROOT / "mv_solver" / "vision" / "glyph_templates.json"

sys.path.insert(0, str(ROOT))
from mv_solver.vision.board_detector import detect_grids as mv_detect_grids

TEMPLATE_SIZE = 16


def normalize_canvas(im: Image.Image) -> tuple[Image.Image, int, int]:
    """Trim any full-width non-black top window title bar."""
    rgb = im.convert("RGB")
    w, h = rgb.size
    top_trim = 0
    step = max(1, w // 200)
    for y in range(int(h * 0.05)):
        row = [rgb.getpixel((x, y)) for x in range(int(w * 0.05), int(w * 0.95), step)]
        non_black = sum(1 for r, g, b in row if max(r, g, b) > 25)
        if non_black > len(row) * 0.80:
            top_trim = y + 1
        else:
            break
    if top_trim > 0:
        return rgb.crop((0, top_trim, w, h)), 0, top_trim
    return rgb, 0, 0


def strip_underline(gray_crop: Image.Image, thresh: int = 100) -> Image.Image:
    """Clear thin horizontal underlines in the bottom 28% of a HUD line crop."""
    cw, ch = gray_crop.size
    px = bytearray(gray_crop.tobytes())
    y_start = int(ch * 0.72)
    min_run = max(8, int(ch * 1.4))
    for y in range(y_start, ch):
        off = y * cw
        run_start = -1
        for x in range(cw + 1):
            on = x < cw and px[off + x] > thresh
            if on and run_start == -1:
                run_start = x
            elif not on and run_start != -1:
                if x - run_start > min_run:
                    for rx in range(run_start, x):
                        px[off + rx] = 0
                run_start = -1
    return Image.frombytes("L", (cw, ch), bytes(px))


def find_lines(gray_crop: Image.Image, thresh: int = 140) -> list[tuple[int, int]]:
    cw, ch = gray_crop.size
    data = gray_crop.tobytes()
    row_on = [max(data[y * cw : (y + 1) * cw]) > thresh for y in range(ch)]
    lines: list[tuple[int, int]] = []
    start = -1
    min_h = max(6, int(ch * 0.04))
    for y in range(ch + 1):
        on = y < ch and row_on[y]
        if on and start == -1:
            start = y
        elif not on and start != -1:
            if y - start >= min_h:
                lines.append((start, y))
            start = -1
    return lines


def segment_line(
    gray_crop: Image.Image, thresh: int = 80, do_strip: bool = True
) -> list[tuple[int, int, int, int]]:
    """Return list of tight (x0, y0, x1, y1) glyph boxes in a line crop.

    Uses a higher column-projection threshold (`max(thresh, 130)`) when finding
    gaps between characters so anti-aliased fringes of bold glyphs like `R]` or
    `fe` do not merge adjacent characters.
    """
    work = strip_underline(gray_crop) if do_strip else gray_crop
    cw, ch = work.size
    data = work.tobytes()
    split_thresh = max(thresh, 135)
    col_on = [any(data[y * cw + x] > split_thresh for y in range(ch)) for x in range(cw)]
    runs: list[tuple[int, int]] = []
    start = -1
    for x in range(cw + 1):
        on = x < cw and col_on[x]
        if on and start == -1:
            start = x
        elif not on and start != -1:
            runs.append((start, x))
            start = -1

    boxes: list[tuple[int, int, int, int]] = []
    for x0, x1 in runs:
        y0, y1 = ch, 0
        for y in range(ch):
            off = y * cw
            if any(data[off + x] > thresh for x in range(x0, x1)):
                if y < y0:
                    y0 = y
                if y + 1 > y1:
                    y1 = y + 1
        if y1 > y0 and x1 > x0:
            boxes.append((x0, y0, x1, y1))
    return boxes


def normalize_glyph(gray: Image.Image, size: int = TEMPLATE_SIZE) -> list[float]:
    """Normalize a tight grayscale glyph crop to a unit-norm flattened size x size vector."""
    gw, gh = gray.size
    if gw <= 0 or gh <= 0:
        return [0.0] * (size * size)
    # Stretch slightly or keep aspect? Keep inside padded square?
    # Better: resize directly to (size, size) for NCC and store aspect ratio separately!
    # That maximizes pixel overlap for thin glyphs like '1', 'I', 'l', ':', '['.
    resized = gray.resize((size, size), Image.Resampling.BILINEAR)
    raw = resized.tobytes()
    peak = max(raw) or 1
    vals = [b / peak for b in raw]
    return [round(v, 4) for v in vals]


def count_holes(gray: Image.Image, thresh_frac: float = 0.40) -> int:
    """Count enclosed interior background holes via 4-connected flood-fill from border."""
    gw, gh = gray.size
    if gw <= 2 or gh <= 2:
        return 0
    raw = gray.tobytes()
    peak = max(raw) or 1
    thresh = peak * thresh_frac
    pw, ph = gw + 2, gh + 2
    fg = bytearray(pw * ph)
    for y in range(gh):
        roff = y * gw
        poff = (y + 1) * pw + 1
        for x in range(gw):
            if raw[roff + x] > thresh:
                fg[poff + x] = 1

    visited = bytearray(pw * ph)
    holes = 0
    # First flood fill exterior background from (0, 0)
    stack = [0]
    visited[0] = 1
    while stack:
        cur = stack.pop()
        cy, cx = divmod(cur, pw)
        if cx > 0 and not fg[cur - 1] and not visited[cur - 1]:
            visited[cur - 1] = 1
            stack.append(cur - 1)
        if cx + 1 < pw and not fg[cur + 1] and not visited[cur + 1]:
            visited[cur + 1] = 1
            stack.append(cur + 1)
        if cy > 0 and not fg[cur - pw] and not visited[cur - pw]:
            visited[cur - pw] = 1
            stack.append(cur - pw)
        if cy + 1 < ph and not fg[cur + pw] and not visited[cur + pw]:
            visited[cur + pw] = 1
            stack.append(cur + pw)

    min_hole_area = max(3, int(gw * gh * 0.015))
    for i in range(pw * ph):
        if not fg[i] and not visited[i]:
            stack = [i]
            visited[i] = 1
            area = 0
            while stack:
                cur = stack.pop()
                area += 1
                cy, cx = divmod(cur, pw)
                if cx > 0 and not fg[cur - 1] and not visited[cur - 1]:
                    visited[cur - 1] = 1
                    stack.append(cur - 1)
                if cx + 1 < pw and not fg[cur + 1] and not visited[cur + 1]:
                    visited[cur + 1] = 1
                    stack.append(cur + 1)
                if cy > 0 and not fg[cur - pw] and not visited[cur - pw]:
                    visited[cur - pw] = 1
                    stack.append(cur - pw)
                if cy + 1 < ph and not fg[cur + pw] and not visited[cur + pw]:
                    visited[cur + pw] = 1
                    stack.append(cur + pw)
            if area >= min_hole_area:
                holes += 1
    return holes


def mean_vector(vecs: list[list[float]]) -> list[float]:
    n = len(vecs)
    m = len(vecs[0])
    return [round(sum(v[i] for v in vecs) / n, 4) for i in range(m)]


def avg_dict_templates(
    buckets: dict[str, list[tuple[list[float], float, int]]]
) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for ch, items in sorted(buckets.items()):
        vec = mean_vector([it[0] for it in items])
        aspect = round(sum(it[1] for it in items) / len(items), 4)
        # Most common hole count
        hole_counts: dict[int, int] = defaultdict(int)
        for _, _, hc in items:
            hole_counts[hc] += 1
        holes = max(hole_counts.items(), key=lambda kv: kv[1])[0]
        out[ch] = {"vec": vec, "aspect": aspect, "holes": holes, "samples": len(items)}
    return out


def extract_hud_templates() -> dict[str, dict]:
    # Ground-truth non-space characters for known HUD lines (verified visually from rules2/)
    hud_specs: list[tuple[str, int, str]] = [
        ("2g-board.png", 0, "[R]MineCount:8(Remainingmines/cells:8/23)"),
        ("2g-board.png", 1, "[2G]Group:eachcontinuousmineregionisofsize4"),
        ("plus-board.png", 0, "[R]MineCount:10(Remainingmines/cells:0/0)"),
        ("plus-board.png", 1, "[2H]Horizontal:anyminemusthaveahorizontallyadjacentmine"),
        ("plus-board.png", 2, "[2P]Product:cluesrepresenttheproductofthedistancestothenearesttwomines"),
        ("plus-board2.png", 0, "[R]MineCount:12(Remainingmines/cells:0/0)"),
        ("plus-board2.png", 2, "[2X]Cross:cluesrepresentthenumberofminesinthecoloredcellsandnon-coloredcellsin"),
        ("plus-board2.png", 3, "neighboring8cells(unordered)"),
        ("v-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/18)"),
        ("v-board.png", 1, "[V]Vanilla:nothingspecial"),
        ("2a-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/21)"),
        ("2a-board.png", 1, "[2A]Area:cluesrepresentthesumoftheareasofadjacent"),
        ("2a-board.png", 2, "orthogonallyconnectedmineregions"),
        ("2b-board.png", 0, "[R]MineCount:10(Remainingmines/cells:0/0)"),
        ("2b-board.png", 1, "[2B]Bridge:minesform2chainsfromlefttoright(3chainsonaboard7x7orlarger).Achain"),
        ("2b-board.png", 2, "isagroupofminesthatconnecttheboard'sleftandrightsidebyhorizontallyordiagonally"),
        ("2c-board.png", 0, "[R]MineCount:10(Remainingmines/cells:9/20)"),
        ("2c-board.png", 1, "[2C]Connected:(1)eachorthogonallyconnectedmineregionisa"),
        ("2c-board.png", 2, "rectangle,and(2)allmineregionsarediagonallyconnected"),
        ("2d-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/20)"),
        ("2d-board.png", 1, "[2D]Deviation:cluesindicatethenumberofminesinthe3x3"),
        ("2d-board.png", 2, "areacenteredonthecellabove"),
        ("2e-board.png", 0, "[R]MineCount:14(Remainingmines/cells:14/28)"),
        ("2e-board.png", 1, "[2E]Encrypted:cluesareencodedbyletters.Eachlettercorrespondstoanumber,andeach"),
        ("2e-board.png", 2, "numbercorrespondstoaletter"),
        ("2f-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/18)"),
        ("2f-board.png", 1, "[2F]Flowers:thereisexactly1minewithinfourcellsarounda"),
        ("2f-board.png", 2, "colored-cellmine"),
        ("2l-board.png", 0, "[R]MineCount:14(Remainingmines/cells:0/0)"),
        ("2l-board.png", 1, "[2L]Liar:aliariseitheronegreateroronelessthantheactual"),
        ("2l-board.png", 2, "value.Eachrowandeachcolumnhasexactlyoneliar"),
        ("2m-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/21)"),
        ("2m-board.png", 1, "[2M]Modulo:cluesindicatetheremainderofnumberofminesin"),
        ("2m-board.png", 2, "thesurrounding8cellsdividedby3"),
        ("2p-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/23)"),
        ("2s-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/22)"),
        ("2s-board.png", 1, "[2S]Segment:eachrowcontainsoneconsecutivesegmentof"),
        ("2t-board.png", 0, "[R]MineCount:12(Remainingmines/cells:0/0)"),
        ("2t-board.png", 1, "[2T]Triplet:(1)minescannotformatripleinaroworcolumn;(2)"),
        ("2t-board.png", 2, "non-minescannotformatripleinaroworcolumn"),
        ("2x-board.png", 0, "[R]MineCount:10(Remainingmines/cells:10/22)"),
    ]
    # Also bottom-left tags for '@', '5', '6', '7', '8', '9', 'M', 'E'
    bl_specs: list[tuple[str, str]] = [
        ("2g-board.png", "[2G]5x5-8-541(ExpertMode)"),
        ("plus-board.png", "[2H][2P]5x5-10-541(ExpertMode)"),
        ("plus-board2.png", "[2G][2X][@c]6x6-12-819(ExpertMode)"),
        ("2f-board.png", "[2F][@c]5x5-10-354(ExpertMode)"),
        ("2x-board.png", "[2X][@c]5x5-10-299(ExpertMode)"),
        ("v-board.png", "[V]5x5-10-492(ExpertMode)"),
        ("2a-board.png", "[2A]5x5-10-819(ExpertMode)"),
        ("2c-board.png", "[2C]5x5-10-672(ExpertMode)"),
        ("2d-board.png", "[2D]5x5-10-234(ExpertMode)"),
        ("2e-board.png", "[2E]6x12-14-544(ExpertMode)"),
        ("2h-board.png", "[2H]5x5-10-280(ExpertMode)"),
        ("2l-board.png", "[2L]6x12-14-485(ExpertMode)"),
        ("2m-board.png", "[2M]5x5-10-187(ExpertMode)"),
        ("2p-board.png", "[2P]5x5-10-155(ExpertMode)"),
        ("2s-board.png", "[2S]5x5-10-948(ExpertMode)"),
        ("2t-board.png", "[2T]5x5-12-700(ExpertMode)"),
        ("2b-board.png", "[2B]5x5-10-120(ExpertMode)"),
    ]
    # Also modal headers for '!', 'P', 'Y', 'k', etc.
    modal_specs: list[tuple[str, str]] = [
        ("perfectclear.png", "Perfectclear!"),
        ("failure.png", "Youclickedamine!"),
    ]

    buckets: dict[str, list[tuple[list[float], float, int]]] = defaultdict(list)
    used_lines = 0
    skipped_lines = 0

    for fname, line_idx, text in hud_specs:
        im, _, _ = normalize_canvas(Image.open(RULES2 / fname))
        w, h = im.size
        tl = im.crop((int(w * 0.01), int(h * 0.01), int(w * 0.67), int(h * 0.20))).convert("L")
        lines = find_lines(tl)
        if line_idx >= len(lines):
            skipped_lines += 1
            continue
        ly0, ly1 = lines[line_idx]
        line_img = tl.crop((0, ly0, tl.size[0], ly1))
        boxes = segment_line(line_img, thresh=80, do_strip=True)
        if len(boxes) != len(text):
            print(f"SKIP HUD {fname} line {line_idx}: got {len(boxes)} boxes, expected {len(text)}")
            skipped_lines += 1
            continue
        stripped = strip_underline(line_img)
        used_lines += 1
        for (x0, y0, x1, y1), ch in zip(boxes, text):
            g = stripped.crop((x0, y0, x1, y1))
            buckets[ch].append((normalize_glyph(g), g.size[0] / max(1, g.size[1]), count_holes(g)))

    for fname, text in bl_specs:
        im, _, _ = normalize_canvas(Image.open(RULES2 / fname))
        w, h = im.size
        bl = im.crop((int(w * 0.048), int(h * 0.90), int(w * 0.52), int(h * 0.99))).convert("L")
        lines = find_lines(bl, thresh=160)
        if not lines:
            continue
        ly0, ly1 = lines[0]
        line_img = bl.crop((0, ly0, bl.size[0], ly1))
        boxes = segment_line(line_img, thresh=80, do_strip=True)
        # Skip partial star glyph at far left edge if present (first box before '[')
        if len(boxes) == len(text) + 1:
            boxes = boxes[1:]
        if len(boxes) != len(text):
            print(f"SKIP BL {fname}: got {len(boxes)} boxes, expected {len(text)}")
            skipped_lines += 1
            continue
        stripped = strip_underline(line_img)
        used_lines += 1
        for (x0, y0, x1, y1), ch in zip(boxes, text):
            g = stripped.crop((x0, y0, x1, y1))
            buckets[ch].append((normalize_glyph(g), g.size[0] / max(1, g.size[1]), count_holes(g)))

    for fname, text in modal_specs:
        im, _, _ = normalize_canvas(Image.open(UX / fname))
        w, h = im.size
        mc = im.crop((int(w * 0.10), int(h * 0.17), int(w * 0.85), int(h * 0.30))).convert("L")
        lines = find_lines(mc, thresh=180)
        if not lines:
            continue
        ly0, ly1 = lines[0]
        line_img = mc.crop((0, ly0, mc.size[0], ly1))
        boxes = segment_line(line_img, thresh=120, do_strip=False)
        if len(boxes) != len(text):
            print(f"SKIP MODAL {fname}: got {len(boxes)} boxes, expected {len(text)}")
            skipped_lines += 1
            continue
        used_lines += 1
        for (x0, y0, x1, y1), ch in zip(boxes, text):
            g = line_img.crop((x0, y0, x1, y1))
            buckets[ch].append((normalize_glyph(g), g.size[0] / max(1, g.size[1]), count_holes(g)))

    # Additional MV1 HUD glyphs (', #, K, N, O, Q, W, U, !) from rules1/
    mv1_hud_specs: list[tuple[str, int, str]] = [
        ("dprime-board.png", 1, "[D']Battleship:allminesmustform1x1,1x2,1x3or1x4blocks."),
        ("eprime-board.png", 1, "[E']Eyesight':theclueindicatesthedifferenceofnon-minesitcanseeverticallyand"),
        ("tprime-board.png", 1, "[T']Triplet':Minesmustbeapartofrowofthreeorthogonallyor"),
        ("wprime-board.png", 1, "[W']LongestWall:theclueindicatesthelargestlengthof"),
        ("xprime-board.png", 1, "[X']MiniCross:theclueindicatesthenumberofminesinacross"),
        ("hash-board.png", 1, "[#]Hashtag:cluesmayhavedifferentrules;theruleofeachclue"),
        ("hash-plus-board.png", 2, "[#]Hashtag:cluesmayhavedifferentrules;theruleofeachclueisannotatedindividually"),
        ("k-board.png", 1, "[K]Knight:theclueindicatesthenumberofmineswithina"),
        ("n-board.png", 1, "[N]Negation:theclueindicatesthedifferenceinthenumberof"),
        ("h-board.png", 1, "[H]Horizontal:Notwominescantouchhorizontally"),
        ("o-board.png", 1, "[O]Outside:allnon-minesareorthogonallyconnectedandall"),
        ("q-board.png", 1, "[Q]Quad:theremustbeatleast1mineinevery2x2area"),
        ("w-board.png", 1, "[W]Wall:theclueindicatesthelengthsofconsecutiveminesin"),
    ]
    for fname, line_idx, text in mv1_hud_specs:
        im, _, _ = normalize_canvas(Image.open(RULES1 / fname))
        w, h = im.size
        tl = im.crop((int(w * 0.01), int(h * 0.01), int(w * 0.67), int(h * 0.21))).convert("L")
        lines = find_lines(tl)
        if line_idx >= len(lines):
            skipped_lines += 1
            continue
        ly0, ly1 = lines[line_idx]
        line_img = tl.crop((0, ly0, tl.size[0], ly1))
        boxes = segment_line(line_img, thresh=80, do_strip=True)
        if len(boxes) != len(text):
            print(f"SKIP MV1 HUD {fname} line {line_idx}: got {len(boxes)} boxes, expected {len(text)}")
            skipped_lines += 1
            continue
        stripped = strip_underline(line_img)
        used_lines += 1
        for (x0, y0, x1, y1), ch in zip(boxes, text):
            if ch in ("'", "#", "K", "N", "O", "Q", "W", "U"):
                g = stripped.crop((x0, y0, x1, y1))
                buckets[ch].append((normalize_glyph(g), g.size[0] / max(1, g.size[1]), count_holes(g)))

    # Extract 'U' from u-rule.png caption ("Unary: mines must not touch each other")
    im_ur = Image.open(RULES1 / "u-rule.png").convert("L")
    uw, uh = im_ur.size
    ucap = im_ur.crop((0, int(uh * 0.80), uw, int(uh * 0.98)))
    ulines = find_lines(ucap, thresh=160)
    if ulines:
        ly0, ly1 = ulines[0]
        uline = ucap.crop((0, ly0, ucap.size[0], ly1))
        uboxes = segment_line(uline, thresh=80, do_strip=False)
        if uboxes:
            x0, y0, x1, y1 = uboxes[0]
            gu = uline.crop((x0, y0, x1, y1))
            buckets["U"].append((normalize_glyph(gu), gu.size[0] / max(1, gu.size[1]), count_holes(gu)))
            used_lines += 1

    # Extract extra '!' and prime samples from MV1 BL tags
    mv1_bl_specs: list[tuple[str, str]] = [
        ("s-bang-board.png", "[S]5x5-10-8523!(ExpertMode)"),
        ("dprime-board.png", "[D']8x8-20-11690(ExpertMode)"),
        ("eprime-board.png", "[E']8x8-26-10206(ExpertMode)"),
        ("hash-board.png", "[#][@c]8x8-26-11524(ExpertMode)"),
        ("tprime-board.png", "[T']8x8-26-11716(ExpertMode)"),
        ("wprime-board.png", "[W']8x8-26-11470(ExpertMode)"),
        ("xprime-board.png", "[X']8x8-26-9110(ExpertMode)"),
    ]
    for fname, text in mv1_bl_specs:
        im, _, _ = normalize_canvas(Image.open(RULES1 / fname))
        w, h = im.size
        bl = im.crop((int(w * 0.048), int(h * 0.914), int(w * 0.55), int(h * 0.99))).convert("L")
        lines = find_lines(bl, thresh=160)
        if not lines:
            continue
        ly0, ly1 = lines[0]
        line_img = bl.crop((0, ly0, bl.size[0], ly1))
        boxes = segment_line(line_img, thresh=80, do_strip=True)
        if len(boxes) == len(text) + 1:
            boxes = boxes[1:]
        if len(boxes) != len(text):
            print(f"SKIP MV1 BL {fname}: got {len(boxes)} boxes, expected {len(text)}")
            skipped_lines += 1
            continue
        stripped = strip_underline(line_img)
        used_lines += 1
        for (x0, y0, x1, y1), ch in zip(boxes, text):
            if ch in ("'", "#", "!"):
                g = stripped.crop((x0, y0, x1, y1))
                buckets[ch].append((normalize_glyph(g), g.size[0] / max(1, g.size[1]), count_holes(g)))

    # Additional MV2 HUD glyphs ('I', 'Z') from newer rules2/ boards
    mv2_extra_hud_specs: list[tuple[str, int, str]] = [
        ("2i-board.png", 1, "[2I]Incompleteness:thenumberrepresentsthenumberofminesin7ofthesurrounding8"),
        ("2z-board.png", 1, "[2Z]Zero-sum:eachrowhasthesamenumberofminesin"),
    ]
    for fname, line_idx, text in mv2_extra_hud_specs:
        im, _, _ = normalize_canvas(Image.open(RULES2 / fname))
        w, h = im.size
        tl = im.crop((int(w * 0.01), int(h * 0.01), int(w * 0.67), int(h * 0.21))).convert("L")
        lines = find_lines(tl)
        if line_idx >= len(lines):
            skipped_lines += 1
            continue
        ly0, ly1 = lines[line_idx]
        line_img = tl.crop((0, ly0, tl.size[0], ly1))
        boxes = segment_line(line_img, thresh=80, do_strip=True)
        if len(boxes) != len(text):
            print(f"SKIP MV2 EXTRA HUD {fname} line {line_idx}: got {len(boxes)} boxes, expected {len(text)}")
            skipped_lines += 1
            continue
        stripped = strip_underline(line_img)
        used_lines += 1
        for (x0, y0, x1, y1), ch in zip(boxes, text):
            if ch in ("I", "Z"):
                g = stripped.crop((x0, y0, x1, y1))
                buckets[ch].append((normalize_glyph(g), g.size[0] / max(1, g.size[1]), count_holes(g)))

    mv2_extra_bl_specs: list[tuple[str, str]] = [
        ("2i-board.png", "[2I]5x8-10-377(ExpertMode)"),
        ("2z-board.png", "[2Z][@c]5x5-10-823(ExpertMode)"),
    ]
    for fname, text in mv2_extra_bl_specs:
        im, _, _ = normalize_canvas(Image.open(RULES2 / fname))
        w, h = im.size
        bl = im.crop((int(w * 0.048), int(h * 0.914), int(w * 0.55), int(h * 0.99))).convert("L")
        lines = find_lines(bl, thresh=160)
        if not lines:
            continue
        ly0, ly1 = lines[0]
        line_img = bl.crop((0, ly0, bl.size[0], ly1))
        boxes = segment_line(line_img, thresh=80, do_strip=True)
        if len(boxes) == len(text) + 1:
            boxes = boxes[1:]
        if len(boxes) != len(text):
            print(f"SKIP MV2 EXTRA BL {fname}: got {len(boxes)} boxes, expected {len(text)}")
            skipped_lines += 1
            continue
        stripped = strip_underline(line_img)
        used_lines += 1
        for (x0, y0, x1, y1), ch in zip(boxes, text):
            if ch in ("I", "Z"):
                g = stripped.crop((x0, y0, x1, y1))
                buckets[ch].append((normalize_glyph(g), g.size[0] / max(1, g.size[1]), count_holes(g)))

    print(f"HUD extraction: used {used_lines} lines, skipped {skipped_lines}, chars={len(buckets)}")
    return avg_dict_templates(buckets)


def detect_grid_lines(im: Image.Image) -> tuple[list[int], list[int]]:
    """Simple helper for known single-grid screenshots in rules2/."""
    g = im.convert("L")
    w, h = g.size
    data = g.tobytes()

    def group(vals: list[int]) -> list[int]:
        if not vals:
            return []
        runs: list[list[int]] = []
        for v in vals:
            if not runs or v > runs[-1][1] + 3:
                runs.append([v, v])
            else:
                runs[-1][1] = v
        return [(a + b) // 2 for a, b in runs]

    h_rows = [
        y
        for y in range(int(h * 0.18), int(h * 0.88))
        if sum(1 for v in data[y * w + int(w * 0.05) : y * w + int(w * 0.95)] if v > 190)
        > int(w * 0.15)
    ]
    ys = group(h_rows)
    y0, y1 = ys[0], ys[-1]
    span = max(1, y1 - y0)
    v_cols = [
        x
        for x in range(int(w * 0.05), int(w * 0.95))
        if sum(1 for y in range(y0, y1 + 1) if data[y * w + x] > 190) >= span * 0.85
    ]
    xs = group(v_cols)
    return xs, ys


def extract_cell_fg(
    im: Image.Image,
    xs: list[int],
    ys: list[int],
    r: int,
    c: int,
    pad_x_frac: float = 0.11,
    pad_y_frac: float = 0.11,
) -> Image.Image:
    x0, x1 = xs[c], xs[c + 1]
    y0, y1 = ys[r], ys[r + 1]
    cw, ch = x1 - x0, y1 - y0
    pad_x = max(2, int(cw * pad_x_frac))
    pad_y = max(2, int(ch * pad_y_frac))
    crop = im.crop((x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y)).convert("L")
    iw, ih = crop.size
    raw = crop.tobytes()
    # Border median bg_lum
    ring = []
    for x in range(iw):
        ring.append(raw[x])
        ring.append(raw[(ih - 1) * iw + x])
    for y in range(ih):
        ring.append(raw[y * iw])
        ring.append(raw[y * iw + iw - 1])
    ring.sort()
    bg_lum = ring[len(ring) // 2]
    fg_bytes = bytearray(iw * ih)
    min_x, min_y, max_x, max_y = iw, ih, -1, -1
    for y in range(ih):
        roff = y * iw
        for x in range(iw):
            v = raw[roff + x]
            if v > bg_lum + 35:
                fg_bytes[roff + x] = min(255, int((v - bg_lum) * 255 / max(1, 255 - bg_lum)))
                if x < min_x:
                    min_x = x
                if x > max_x:
                    max_x = x
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
    if max_x < min_x:
        raise ValueError(f"Empty foreground in cell ({r}, {c})")
    fg_im = Image.frombytes("L", (iw, ih), bytes(fg_bytes))
    return fg_im.crop((min_x, min_y, max_x + 1, max_y + 1))


def extract_board_templates() -> dict[str, dict]:
    buckets: dict[str, list[tuple[list[float], float, int]]] = defaultdict(list)

    board_coords: list[tuple[str, int, int, str]] = [
        ("2d-board.png", 0, 4, "0"),
        ("2m-board.png", 0, 0, "0"),
        ("2g-board.png", 4, 2, "1"),
        ("v-board.png", 4, 2, "1"),
        ("2d-board.png", 3, 3, "1"),
        ("2f-board.png", 3, 0, "1"),
        ("2f-board.png", 4, 0, "1"),
        ("2s-board.png", 2, 0, "1"),
        ("v-board.png", 4, 1, "2"),
        ("2d-board.png", 2, 3, "2"),
        ("2f-board.png", 2, 2, "2"),
        ("2h-board.png", 3, 4, "2"),
        ("2m-board.png", 4, 4, "2"),
        ("2b-board.png", 0, 0, "2"),
        ("2b-board.png", 2, 0, "2"),
        ("v-board.png", 0, 2, "3"),
        ("v-board.png", 2, 4, "3"),
        ("v-board.png", 3, 0, "3"),
        ("2a-board.png", 2, 0, "3"),
        ("2c-board.png", 2, 0, "3"),
        ("2c-board.png", 3, 2, "3"),
        ("2c-board.png", 4, 3, "3"),
        ("2d-board.png", 2, 0, "3"),
        ("2f-board.png", 1, 4, "3"),
        ("2f-board.png", 3, 2, "3"),
        ("2s-board.png", 4, 3, "3"),
        ("2d-board.png", 4, 1, "4"),
        ("2h-board.png", 1, 3, "4"),
        ("2b-board.png", 2, 3, "4"),
        ("2a-board.png", 0, 2, "6"),
        ("2a-board.png", 0, 4, "6"),
        ("2a-board.png", 1, 3, "6"),
        ("2g-board.png", 2, 4, "?"),
        ("v-board.png", 0, 3, "?"),
        ("2c-board.png", 3, 1, "?"),
        ("2f-board.png", 0, 3, "?"),
        ("2f-board.png", 3, 4, "?"),
        ("2m-board.png", 0, 1, "?"),
        ("2s-board.png", 0, 3, "?"),
    ]

    cache: dict[str, tuple[Image.Image, list[int], list[int]]] = {}
    for fname, r, c, ch in board_coords:
        if fname not in cache:
            im, _, _ = normalize_canvas(Image.open(RULES2 / fname))
            xs, ys = detect_grid_lines(im)
            cache[fname] = (im, xs, ys)
        im, xs, ys = cache[fname]
        fg = extract_cell_fg(im, xs, ys, r, c)
        buckets[ch].append((normalize_glyph(fg), fg.size[0] / max(1, fg.size[1]), count_holes(fg)))

    # Extract '5' and '√' from 2p-board.png and plus-board.png with tight pad_x_frac=0.04
    im2p, _, _ = normalize_canvas(Image.open(RULES2 / "2p-board.png"))
    xs2p, ys2p = detect_grid_lines(im2p)
    fg2p = extract_cell_fg(im2p, xs2p, ys2p, 0, 0, pad_x_frac=0.04, pad_y_frac=0.08)
    boxes2p = segment_line(fg2p, thresh=60, do_strip=False)
    if len(boxes2p) == 2:
        g_rad = fg2p.crop(boxes2p[0])
        buckets["√"].append((normalize_glyph(g_rad), g_rad.size[0] / max(1, g_rad.size[1]), count_holes(g_rad)))
        g5 = fg2p.crop(boxes2p[1])
        buckets["5"].append((normalize_glyph(g5), g5.size[0] / max(1, g5.size[1]), count_holes(g5)))

    fg2p_10 = extract_cell_fg(im2p, xs2p, ys2p, 3, 4, pad_x_frac=0.04, pad_y_frac=0.08)
    boxes2p_10 = segment_line(fg2p_10, thresh=60, do_strip=False)
    if len(boxes2p_10) == 3:
        for ch, box in zip(("√", "1", "0"), boxes2p_10):
            gb = fg2p_10.crop(box)
            buckets[ch].append((normalize_glyph(gb), gb.size[0] / max(1, gb.size[1]), count_holes(gb)))

    im_pl, _, _ = normalize_canvas(Image.open(RULES2 / "plus-board.png"))
    xs_pl, ys_pl = detect_grid_lines(im_pl)
    for (pr, pc), chars in [
        ((0, 4), ("2", "√", "5")),
        ((1, 3), ("√", "2")),
        ((1, 4), ("2", "√", "2")),
        ((2, 0), ("√", "2")),
        ((3, 0), ("2", "√", "2")),
    ]:
        fg_pl = extract_cell_fg(im_pl, xs_pl, ys_pl, pr, pc, pad_x_frac=0.04, pad_y_frac=0.08)
        boxes_pl = segment_line(fg_pl, thresh=60, do_strip=False)
        if len(boxes_pl) == len(chars):
            for ch, box in zip(chars, boxes_pl):
                gb = fg_pl.crop(box)
                if ch == "√":
                    buckets[ch].append((normalize_glyph(gb), gb.size[0] / max(1, gb.size[1]), count_holes(gb)))
        else:
            print(f"WARN plus-board ({pr},{pc}): got {len(boxes_pl)} boxes, expected {len(chars)}")

    # Derive '9' by rotating extracted '6' foreground crops by 180 degrees
    for fname, r, c in [("2a-board.png", 0, 2), ("2a-board.png", 0, 4), ("2a-board.png", 1, 3)]:
        im, xs, ys = cache[fname]
        fg9 = extract_cell_fg(im, xs, ys, r, c).rotate(180)
        buckets["9"].append((normalize_glyph(fg9), fg9.size[0] / max(1, fg9.size[1]), count_holes(fg9)))

    # Extract '5' and '7' from rule illustration images (2a-rule.png and v-rule.png)
    # 2a-rule.png right 5x5 grid has '5' at (3, 2) and center cluster has '7' at (1, 1)
    # Better: detect right 5x5 grid in v-rule.png ('7' in middle 3x3) and 2a-rule.png ('5' in right 5x5)
    im_vr = Image.open(RULES2 / "v-rule.png").convert("L")
    vw, vh = im_vr.size
    # Middle 3x3 grid around x in [0.35w, 0.58w], y in [0.15h, 0.65h]
    mid_vr = im_vr.crop((int(vw * 0.35), int(vh * 0.15), int(vw * 0.58), int(vh * 0.65)))
    mxs, mys = detect_grid_lines(mid_vr)
    # Use raw manual bright-line scan on cropped image
    mw, mh = mid_vr.size
    md = mid_vr.tobytes()
    def local_lines(crop_im: Image.Image) -> tuple[list[int], list[int]]:
        cw, ch = crop_im.size
        cd = crop_im.tobytes()
        def grp(vs: list[int]) -> list[int]:
            runs: list[list[int]] = []
            for v in vs:
                if not runs or v > runs[-1][1] + 4:
                    runs.append([v, v])
                else:
                    runs[-1][1] = v
            return [(a + b) // 2 for a, b in runs]
        hr = grp([y for y in range(ch) if sum(1 for v in cd[y*cw:(y+1)*cw] if v > 190) > cw * 0.5])
        vc = grp([x for x in range(cw) if sum(1 for y in range(ch) if cd[y*cw + x] > 190) > ch * 0.5])
        return vc, hr

    vxs, vys = local_lines(mid_vr)
    if len(vxs) == 4 and len(vys) == 4:
        g7 = extract_cell_fg(mid_vr, vxs, vys, 1, 1)
        buckets["7"].append((normalize_glyph(g7), g7.size[0] / max(1, g7.size[1]), count_holes(g7)))
    else:
        print(f"WARN v-rule 7 grid: xs={len(vxs)} ys={len(vys)}")

    im_2ar = Image.open(RULES2 / "2a-rule.png").convert("L")
    aw, ah = im_2ar.size
    right_2a = im_2ar.crop((int(aw * 0.58), int(ah * 0.04), int(aw * 0.88), int(ah * 0.70)))
    axs, ays = local_lines(right_2a)
    if len(axs) == 6 and len(ays) == 6:
        g5b = extract_cell_fg(right_2a, axs, ays, 3, 2)
        buckets["5"].append((normalize_glyph(g5b), g5b.size[0] / max(1, g5b.size[1]), count_holes(g5b)))
    else:
        print(f"WARN 2a-rule 5 grid: xs={len(axs)} ys={len(ays)}")

    # Replace synthetic '8' with real game-rendered '8' samples from rules1/,
    # plus additional real '5', '7', '9' samples for sharper matching.
    mv1_board_coords: list[tuple[str, int, int, str]] = [
        ("m-board.png", 1, 4, "8"),
        ("m-board.png", 1, 6, "8"),
        ("m-board.png", 6, 6, "8"),
        ("plus-board.png", 1, 3, "8"),
        ("m-board.png", 5, 5, "5"),
        ("k-board.png", 3, 5, "5"),
        ("l-board.png", 4, 1, "5"),
        ("l-board.png", 5, 1, "5"),
        ("m-board.png", 1, 5, "7"),
        ("l-board.png", 6, 6, "7"),
        ("e-board.png", 6, 4, "7"),
        ("e-board.png", 4, 0, "9"),
        ("e-board.png", 4, 4, "9"),
    ]
    mv1_cache: dict[str, tuple[Image.Image, list[int], list[int]]] = {}
    mv1_8_samples: list[tuple[list[float], float, int]] = []
    for fname, r, c, ch in mv1_board_coords:
        if fname not in mv1_cache:
            im, _, _ = normalize_canvas(Image.open(RULES1 / fname))
            g1, _ = mv_detect_grids(im)
            if g1 is None:
                print(f"WARN mv1 board grid failed for {fname}")
                continue
            mv1_cache[fname] = (im, g1.x_lines, g1.y_lines)
        im, xs, ys = mv1_cache[fname]
        fg = extract_cell_fg(im, xs, ys, r, c)
        item = (normalize_glyph(fg), fg.size[0] / max(1, fg.size[1]), count_holes(fg))
        if ch == "8":
            mv1_8_samples.append(item)
        else:
            buckets[ch].append(item)
    if mv1_8_samples:
        buckets["8"] = mv1_8_samples
    else:
        im8 = Image.new("L", (48, 64), 0)
        d8 = ImageDraw.Draw(im8)
        d8.ellipse((6, 3, 42, 33), outline=255, width=6)
        d8.ellipse((4, 29, 44, 61), outline=255, width=6)
        bbox8 = im8.getbbox()
        if bbox8:
            g8 = im8.crop(bbox8)
            buckets["8"].append((normalize_glyph(g8), g8.size[0] / max(1, g8.size[1]), count_holes(g8)))

    print(f"Board glyph extraction: { {k: len(v) for k, v in sorted(buckets.items())} }")
    return avg_dict_templates(buckets)


def extract_board_letter_templates() -> dict[str, dict]:
    """Extract uppercase board letters A..H for Rule [2E] (Encrypted)."""
    buckets: dict[str, list[tuple[list[float], float, int]]] = defaultdict(list)

    def local_lines(crop_im: Image.Image) -> tuple[list[int], list[int]]:
        cw, ch = crop_im.size
        cd = crop_im.tobytes()

        def grp(vs: list[int]) -> list[int]:
            runs: list[list[int]] = []
            for v in vs:
                if not runs or v > runs[-1][1] + 4:
                    runs.append([v, v])
                else:
                    runs[-1][1] = v
            return [(a + b) // 2 for a, b in runs]

        hr = grp([y for y in range(ch) if sum(1 for v in cd[y * cw : (y + 1) * cw] if v > 190) > cw * 0.5])
        vc = grp([x for x in range(cw) if sum(1 for y in range(ch) if cd[y * cw + x] > 190) > ch * 0.5])
        return vc, hr

    # 1. Extract A..E from left 5x5 grid in 2e-rule.png
    im_er = Image.open(RULES2 / "2e-rule.png").convert("L")
    ew, eh = im_er.size
    left_er = im_er.crop((int(ew * 0.20), int(eh * 0.02), int(ew * 0.52), int(eh * 0.70)))
    exs, eys = local_lines(left_er)
    if len(exs) == 6 and len(eys) == 6:
        rule_coords = [
            (3, 2, "A"),
            (0, 2, "B"), (0, 3, "B"), (1, 0, "B"), (1, 4, "B"), (2, 4, "B"), (3, 0, "B"),
            (2, 0, "C"),
            (1, 1, "D"), (1, 3, "D"), (2, 2, "D"), (3, 1, "D"), (3, 4, "D"), (4, 3, "D"),
            (2, 1, "E"),
        ]
        for r, c, ch in rule_coords:
            fg = extract_cell_fg(left_er, exs, eys, r, c)
            buckets[ch].append((normalize_glyph(fg), fg.size[0] / max(1, fg.size[1]), count_holes(fg)))
    else:
        print(f"WARN 2e-rule grid: xs={len(exs)} ys={len(eys)}")

    # 2. Extract C..F from primary 6x6 grid in 2e-board.png
    im2e, _, _ = normalize_canvas(Image.open(RULES2 / "2e-board.png"))
    g2e = im2e.convert("L")
    w2e, h2e = g2e.size
    left_2e = g2e.crop((int(w2e * 0.18), int(h2e * 0.28), int(w2e * 0.50), int(h2e * 0.85)))
    bxs, bys = local_lines(left_2e)
    if len(bxs) == 7 and len(bys) == 7:
        board_coords = [
            (1, 4, "C"), (4, 5, "C"),
            (0, 3, "D"),
            (5, 3, "E"),
            (0, 0, "F"), (0, 1, "F"), (0, 4, "F"),
        ]
        for r, c, ch in board_coords:
            fg = extract_cell_fg(left_2e, bxs, bys, r, c)
            buckets[ch].append((normalize_glyph(fg), fg.size[0] / max(1, fg.size[1]), count_holes(fg)))
    else:
        print(f"WARN 2e-board primary grid: xs={len(bxs)} ys={len(bys)}")

    # 3. Synthesize geometric 'G' and 'H' matching ~6px stroke weight on 54px height (for 7x7 and 8x8)
    im_g = Image.new("L", (56, 56), 0)
    dg = ImageDraw.Draw(im_g)
    dg.arc((3, 2, 53, 52), start=35, end=330, fill=255, width=7)
    dg.rectangle((30, 26, 52, 33), fill=255)
    dg.rectangle((45, 26, 52, 48), fill=255)
    bb_g = im_g.getbbox()
    if bb_g:
        gg = im_g.crop(bb_g)
        buckets["G"].append((normalize_glyph(gg), gg.size[0] / max(1, gg.size[1]), count_holes(gg)))

    im_h = Image.new("L", (52, 56), 0)
    dh = ImageDraw.Draw(im_h)
    dh.rectangle((3, 2, 10, 54), fill=255)
    dh.rectangle((41, 2, 48, 54), fill=255)
    dh.rectangle((3, 24, 48, 31), fill=255)
    bb_h = im_h.getbbox()
    if bb_h:
        gh = im_h.crop(bb_h)
        buckets["H"].append((normalize_glyph(gh), gh.size[0] / max(1, gh.size[1]), count_holes(gh)))

    print(f"Board letter extraction: { {k: len(v) for k, v in sorted(buckets.items())} }")
    return avg_dict_templates(buckets)


def extract_hash_subscript_crop(
    im: Image.Image,
    xs: list[int],
    ys: list[int],
    r: int,
    c: int,
) -> Image.Image:
    """Extract bottom-right subscript glyph crop for MV1 `[#]` Hashtag cells."""
    x0, x1 = xs[c], xs[c + 1]
    y0, y1 = ys[r], ys[r + 1]
    cw, ch = x1 - x0, y1 - y0
    pad_x = max(3, int(cw * 0.05))
    pad_y = max(3, int(ch * 0.05))
    crop = im.crop((x0 + pad_x, y0 + pad_y, x1 - pad_x, y1 - pad_y)).convert("L")
    iw, ih = crop.size
    raw = crop.tobytes()
    ring = []
    for x in range(iw):
        ring.append(raw[x])
        ring.append(raw[(ih - 1) * iw + x])
    for y in range(ih):
        ring.append(raw[y * iw])
        ring.append(raw[y * iw + iw - 1])
    ring.sort()
    bg_lum = ring[len(ring) // 4]
    denom = max(1, 255 - bg_lum)
    fg = [
        min(255, int((v - bg_lum) * 255 / denom)) if v > bg_lum + 35 else 0
        for v in raw
    ]
    sx0, sy0 = int(iw * 0.66), int(ih * 0.755)
    sw, sh = iw - sx0, ih - sy0
    leak_y_end = int(ih * 0.785)
    sub_mask = [1 if fg[(sy0 + y) * iw + (sx0 + x)] > 30 else 0 for y in range(sh) for x in range(sw)]
    for y in range(min(sh, max(0, leak_y_end - sy0))):
        gy = sy0 + y
        if fg[gy * iw + sx0 - 1] > 30 or fg[gy * iw + sx0] > 30:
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
        raise ValueError(f"No subscript found in cell ({r}, {c})")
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
                sub_buf[dst + (gx - bx0)] = fg[gy * iw + gx]
    return Image.frombytes("L", (bx1 - bx0, by1 - by0), bytes(sub_buf))


def extract_hash_subscript_templates() -> dict[str, dict]:
    """Extract MV1 `[#]` Hashtag subscript rule letters V, M, L, W, N, X, P, E."""
    buckets: dict[str, list[tuple[list[float], float, int]]] = defaultdict(list)
    specs: dict[str, list[tuple[int, int, str]]] = {
        "hash-board.png": [
            (0, 2, "X"), (7, 4, "X"),
            (0, 3, "V"), (3, 3, "V"),
            (0, 4, "L"), (4, 0, "L"), (6, 2, "L"), (7, 2, "L"),
            (0, 6, "W"), (1, 0, "W"), (2, 0, "W"), (2, 4, "W"), (6, 4, "W"), (6, 6, "W"),
            (1, 3, "N"),
            (1, 4, "P"), (3, 4, "P"),
            (1, 6, "M"), (5, 3, "M"), (7, 3, "M"),
            (2, 5, "E"), (3, 0, "E"), (4, 3, "E"), (5, 6, "E"), (6, 3, "E"),
        ],
        "hash-plus-board.png": [
            (0, 0, "L"), (1, 2, "L"), (3, 1, "L"), (6, 3, "L"), (7, 6, "L"),
            (0, 4, "E"), (5, 6, "E"),
            (1, 0, "P"), (4, 4, "P"),
            (1, 5, "V"), (2, 4, "V"), (5, 2, "V"),
            (2, 6, "W"), (3, 6, "W"),
            (3, 4, "N"),
            (5, 5, "M"),
        ],
    }
    for fname, coords in specs.items():
        im, _, _ = normalize_canvas(Image.open(RULES1 / fname))
        g1, _ = mv_detect_grids(im)
        if g1 is None:
            print(f"WARN hash subscript grid failed for {fname}")
            continue
        for r, c, ch in coords:
            sub = extract_hash_subscript_crop(im, g1.x_lines, g1.y_lines, r, c)
            buckets[ch].append((normalize_glyph(sub), sub.size[0] / max(1, sub.size[1]), count_holes(sub)))
    print(f"Hash subscript extraction: { {k: len(v) for k, v in sorted(buckets.items())} }")
    return avg_dict_templates(buckets)


def main() -> None:
    hud = extract_hud_templates()
    board = extract_board_templates()
    board_letters = extract_board_letter_templates()
    hash_subscripts = extract_hash_subscript_templates()
    if OUT_PATH.exists():
        existing = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        for ch, entry in existing.get("hash_subscripts", {}).items():
            if ch not in hash_subscripts:
                hash_subscripts[ch] = entry
        hash_subscripts = dict(sorted(hash_subscripts.items()))
    payload = {
        "template_size": TEMPLATE_SIZE,
        "hud": hud,
        "board": board,
        "board_letters": board_letters,
        "hash_subscripts": hash_subscripts,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print("HUD chars:", "".join(sorted(hud.keys())))
    print("Board chars:", "".join(sorted(board.keys())))
    print("Board letters:", "".join(sorted(board_letters.keys())))
    print("Hash subscripts:", "".join(sorted(hash_subscripts.keys())))
    for k, v in sorted(board.items()):
        print(f"  board[{k!r}]: samples={v['samples']} aspect={v['aspect']} holes={v['holes']}")
    for k, v in sorted(board_letters.items()):
        print(f"  letter[{k!r}]: samples={v['samples']} aspect={v['aspect']} holes={v['holes']}")
    for k, v in sorted(hash_subscripts.items()):
        print(f"  hash_sub[{k!r}]: samples={v['samples']} aspect={v['aspect']} holes={v['holes']}")


if __name__ == "__main__":
    main()
