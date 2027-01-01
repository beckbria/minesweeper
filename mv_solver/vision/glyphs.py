"""Scale-invariant template matching and topological glyph recognition."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

_TEMPLATE_PATH = Path(__file__).resolve().parent / "glyph_templates.json"


@dataclass(frozen=True)
class _Template:
    char: str
    vec: list[float]  # zero-mean, unit-norm
    norm_vec: list[float]  # raw [0..1] flattened
    aspect: float
    holes: int


class GlyphBank:
    """Loads pre-extracted HUD and board glyph templates once and caches them."""

    def __init__(self, path: Path = _TEMPLATE_PATH) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        self.size: int = int(data["template_size"])
        self.hud: list[_Template] = self._build(data["hud"])
        self.board: list[_Template] = self._build(data["board"])
        self.board_letters: list[_Template] = self._build(data.get("board_letters", {}))
        self.hash_subscripts: list[_Template] = self._build(data.get("hash_subscripts", {}))
        self.truncated_radicals: list[_Template] = self._build_truncated_radicals(
            self.board, self.size
        )

    @staticmethod
    def _build_truncated_radicals(board_templates: list[_Template], size: int) -> list[_Template]:
        """Build left/top-truncated '√' variants for large-font cell clipping."""
        sqrt_t = next((t for t in board_templates if t.char == "√"), None)
        if sqrt_t is None:
            return []
        w_hi, h_hi = 40, 48
        raw = bytes(min(255, max(0, int(round(v * 255)))) for v in sqrt_t.norm_vec)
        sqrt_im = Image.frombytes("L", (size, size), raw).resize(
            (w_hi, h_hi), Image.Resampling.BILINEAR
        )
        out: list[_Template] = []
        for cut_left, cut_top in (
            (0.15, 0.0),
            (0.28, 0.0),
            (0.40, 0.0),
            (0.48, 0.0),
            (0.0, 0.15),
            (0.25, 0.15),
        ):
            x0 = int(round(w_hi * cut_left))
            y0 = int(round(h_hi * cut_top))
            crop = sqrt_im.crop((x0, y0, w_hi, h_hi))
            vec = normalize_glyph(crop, size=size)
            out.append(
                _Template(
                    char="√",
                    vec=_zero_mean_unit(vec),
                    norm_vec=vec,
                    aspect=sqrt_t.aspect * (1.0 - cut_left) / max(0.2, 1.0 - cut_top),
                    holes=0,
                )
            )
        return out

    @staticmethod
    def _build(raw_map: dict[str, dict]) -> list[_Template]:
        templates: list[_Template] = []
        for ch, entry in raw_map.items():
            vec = [float(x) for x in entry["vec"]]
            centered = _zero_mean_unit(vec)
            templates.append(
                _Template(
                    char=ch,
                    vec=centered,
                    norm_vec=vec,
                    aspect=float(entry["aspect"]),
                    holes=int(entry["holes"]),
                )
            )
        return templates


_CACHE: GlyphBank | None = None


def get_glyph_bank() -> GlyphBank:
    global _CACHE
    if _CACHE is None:
        _CACHE = GlyphBank()
    return _CACHE


def _zero_mean_unit(vec: list[float]) -> list[float]:
    n = len(vec)
    mean = sum(vec) / n
    c = [v - mean for v in vec]
    norm = math.sqrt(sum(v * v for v in c))
    if norm < 1e-9:
        return [0.0] * n
    inv = 1.0 / norm
    return [v * inv for v in c]


def normalize_glyph(gray: Image.Image, size: int = 16) -> list[float]:
    """Resize a tight grayscale glyph crop to size x size in [0..1]."""
    gw, gh = gray.size
    if gw <= 0 or gh <= 0:
        return [0.0] * (size * size)
    resized = gray.resize((size, size), Image.Resampling.BILINEAR)
    raw = resized.tobytes()
    peak = max(raw) or 1
    inv = 1.0 / peak
    return [b * inv for b in raw]


def count_holes(gray: Image.Image, thresh_frac: float = 0.40) -> int:
    """Count enclosed interior background holes via 4-connected border flood-fill."""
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
    holes = 0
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


def _is_question_mark_topology(gray: Image.Image) -> bool:
    """Return True if glyph has a small bottom dot separated by a horizontal gap."""
    gw, gh = gray.size
    if gw < 5 or gh < 10:
        return False
    raw = gray.tobytes()
    peak = max(raw) or 1
    thresh = peak * 0.35
    row_on = [any(raw[y * gw + x] > thresh for x in range(gw)) for y in range(gh)]
    # Find blank gap in lower half (between 55% and 88% height)
    has_top = any(row_on[: int(gh * 0.55)])
    has_bottom = any(row_on[int(gh * 0.78) :])
    has_gap = any(not row_on[y] for y in range(int(gh * 0.58), int(gh * 0.88)))
    return has_top and has_bottom and has_gap


def strip_underline(gray_crop: Image.Image, thresh: int = 100) -> Image.Image:
    """Clear thin horizontal underlines in the bottom 28% of a HUD line crop."""
    cw, ch = gray_crop.size
    if cw == 0 or ch == 0:
        return gray_crop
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


def find_text_lines(
    gray_crop: Image.Image, thresh: int = 140, min_line_height: int | None = None
) -> list[tuple[int, int]]:
    """Return vertical (y0, y1) spans for bright horizontal text lines."""
    cw, ch = gray_crop.size
    if cw == 0 or ch == 0:
        return []
    data = gray_crop.tobytes()
    row_on = [max(data[y * cw : (y + 1) * cw]) > thresh for y in range(ch)]
    min_h = min_line_height if min_line_height is not None else max(5, int(ch * 0.04))
    lines: list[tuple[int, int]] = []
    start = -1
    for y in range(ch + 1):
        on = y < ch and row_on[y]
        if on and start == -1:
            start = y
        elif not on and start != -1:
            if y - start >= min_h:
                lines.append((start, y))
            start = -1
    return lines


def segment_text_line(
    gray_crop: Image.Image,
    thresh: int = 80,
    do_strip: bool = True,
    split_thresh: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """Segment a single text line into tight (x0, y0, x1, y1) character boxes."""
    work = strip_underline(gray_crop) if do_strip else gray_crop
    cw, ch = work.size
    if cw == 0 or ch == 0:
        return []
    data = work.tobytes()
    # Scale-adaptive split threshold: high enough to break AA fringes of bold glyphs
    if split_thresh is None:
        split_thresh = max(thresh, 130 if ch >= 20 else 110)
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


def _match_templates(
    gray: Image.Image,
    templates: list[_Template],
    size: int,
    hole_weight: float = 0.08,
    aspect_weight: float = 0.12,
    use_topology_override: bool = False,
) -> tuple[str, float]:
    gw, gh = gray.size
    if gw <= 0 or gh <= 0 or not templates:
        return ("", -1.0)
    vec = normalize_glyph(gray, size=size)
    centered = _zero_mean_unit(vec)
    aspect = gw / max(1, gh)
    holes = count_holes(gray)

    if use_topology_override and _is_question_mark_topology(gray):
        return ("?", 0.99)

    best_ch = ""
    best_score = -1e9
    for t in templates:
        dot = sum(a * b for a, b in zip(centered, t.vec))
        asp_pen = aspect_weight * min(1.0, abs(aspect - t.aspect) / max(0.35, t.aspect))
        hole_pen = hole_weight * abs(holes - t.holes)
        score = dot - asp_pen - hole_pen
        if use_topology_override and t.char == "8" and holes == 2:
            score += 0.25
        if score > best_score:
            best_score = score
            best_ch = t.char
    return best_ch, best_score


def recognize_hud_glyph(gray: Image.Image) -> tuple[str, float]:
    bank = get_glyph_bank()
    return _match_templates(
        gray,
        bank.hud,
        size=bank.size,
        hole_weight=0.05,
        aspect_weight=0.14,
        use_topology_override=False,
    )


def recognize_hud_line(
    line_img: Image.Image, do_strip: bool = True, thresh: int = 80
) -> str:
    """Recognize a single horizontal line of HUD/tag/modal text including spaces."""
    work = strip_underline(line_img) if do_strip else line_img
    ch = work.size[1]
    boxes = segment_text_line(work, thresh=thresh, do_strip=False)
    if not boxes:
        return ""
    space_gap = max(3, ch * 0.28)
    out: list[str] = []
    prev_x1: int | None = None
    for x0, y0, x1, y1 in boxes:
        if prev_x1 is not None and (x0 - prev_x1) > space_gap:
            out.append(" ")
        g = work.crop((x0, y0, x1, y1))
        ch_pred, score = recognize_hud_glyph(g)
        best_chars: list[str] | None = None
        if score < 0.55 and (x1 - x0) >= ch * 0.70:
            best_mean = score + 0.15
            for sub_th in (150, 175, 200):
                sub_boxes = segment_text_line(
                    g, thresh=thresh, do_strip=False, split_thresh=sub_th
                )
                if not (2 <= len(sub_boxes) <= 4):
                    continue
                sub_chars: list[str] = []
                sub_scores: list[float] = []
                ok = True
                for sx0, sy0, sx1, sy1 in sub_boxes:
                    sc_ch, sc_val = recognize_hud_glyph(g.crop((sx0, sy0, sx1, sy1)))
                    if not sc_ch or sc_val <= 0.45:
                        ok = False
                        break
                    sub_chars.append(sc_ch)
                    sub_scores.append(sc_val)
                if ok and sub_scores:
                    mean_sc = sum(sub_scores) / len(sub_scores)
                    if mean_sc > best_mean:
                        best_mean = mean_sc
                        best_chars = sub_chars
        if best_chars is not None:
            out.extend(best_chars)
        elif score > 0.20:
            out.append(ch_pred)
        prev_x1 = x1
    return "".join(out).strip()


def recognize_board_glyph(
    cell_fg_img: Image.Image,
    allow_radical: bool = False,
    allow_question: bool = True,
) -> tuple[str, float]:
    """Recognize a single board cell glyph ('0'..'9', '?', and optionally '√')."""
    bank = get_glyph_bank()
    templates = [
        t
        for t in bank.board
        if (allow_radical or t.char != "√") and (allow_question or t.char != "?")
    ]
    if allow_radical:
        templates.extend(bank.truncated_radicals)
    return _match_templates(
        cell_fg_img,
        templates,
        size=bank.size,
        hole_weight=0.18,
        aspect_weight=0.22,
        use_topology_override=allow_question,
    )


def recognize_board_letter(
    cell_fg_img: Image.Image,
    max_letters: int = 8,
) -> tuple[str, float]:
    """Recognize a single uppercase board letter ('A'..'H') for Rule [2E]."""
    bank = get_glyph_bank()
    limit_char = chr(ord("A") + max(1, min(26, max_letters)) - 1)
    templates = [t for t in bank.board_letters if "A" <= t.char <= limit_char]
    return _match_templates(
        cell_fg_img,
        templates,
        size=bank.size,
        hole_weight=0.20,
        aspect_weight=0.22,
        use_topology_override=False,
    )


def recognize_board_encrypted_glyph(
    cell_fg_img: Image.Image,
    max_letters: int = 8,
    *,
    allow_radical: bool = False,
    allow_all_digits: bool = False,
) -> tuple[str, float]:
    """Recognize a single Rule [2E] clue glyph: uppercase letter ('A'..), digit, or optional '√'."""
    bank = get_glyph_bank()
    limit_char = chr(ord("A") + max(1, min(26, max_letters)) - 1)
    max_digit = "9" if allow_all_digits else str(min(9, max(0, max_letters - 1)))
    templates = [t for t in bank.board_letters if "A" <= t.char <= limit_char] + [
        t for t in bank.board if t.char.isdigit() and "0" <= t.char <= max_digit
    ]
    if allow_radical:
        templates.extend(t for t in bank.board if t.char == "√")
        templates.extend(bank.truncated_radicals)
    return _match_templates(
        cell_fg_img,
        templates,
        size=bank.size,
        hole_weight=0.20,
        aspect_weight=0.22,
        use_topology_override=False,
    )


def recognize_hash_subscript(sub_fg_img: Image.Image) -> tuple[str, float]:
    """Recognize a bottom-right subscript rule tag ('V','M','L','W','N','X','P','E','K') for Rule [#]."""
    bank = get_glyph_bank()
    return _match_templates(
        sub_fg_img,
        bank.hash_subscripts,
        size=bank.size,
        hole_weight=0.16,
        aspect_weight=0.22,
        use_topology_override=False,
    )


_MV2_HASH_SUB_CHARS: frozenset[str] = frozenset({"A", "D", "M", "P", "V", "X"})
_MIXED_HASH_SUB_CHARS: frozenset[str] = frozenset(
    {"1", "2", "A", "D", "E", "K", "L", "M", "N", "P", "V", "W", "X"}
)


def recognize_mv2_hash_subscript(sub_fg_img: Image.Image) -> tuple[str, float]:
    """Recognize a bottom-right subscript rule tag ('A','D','M','P','V','X') for MV2 Rule [2#]."""
    bank = get_glyph_bank()
    by_char: dict[str, _Template] = {
        t.char: t for t in bank.hash_subscripts if t.char in _MV2_HASH_SUB_CHARS
    }
    for t in bank.board_letters:
        if t.char in _MV2_HASH_SUB_CHARS and t.char not in by_char:
            by_char[t.char] = t
    templates = [by_char[ch] for ch in sorted(by_char)]
    return _match_templates(
        sub_fg_img,
        templates,
        size=bank.size,
        hole_weight=0.16,
        aspect_weight=0.22,
        use_topology_override=False,
    )


def recognize_mixed_hash_subscript(
    sub_fg_img: Image.Image,
    allowed_chars: frozenset[str] | None = None,
) -> tuple[str, float]:
    """Recognize a bottom-right subscript glyph for mixed `[1#][2#]` (or `1`-prefixed `[1#]`) rules."""
    bank = get_glyph_bank()
    charset = allowed_chars if allowed_chars is not None else _MIXED_HASH_SUB_CHARS
    by_char: dict[str, _Template] = {
        t.char: t for t in bank.hash_subscripts if t.char in charset
    }
    for t in bank.board_letters:
        if t.char in charset and t.char not in by_char:
            by_char[t.char] = t
    for t in bank.board:
        if t.char in charset and t.char not in by_char:
            by_char[t.char] = t
    templates = [by_char[ch] for ch in sorted(by_char)]
    return _match_templates(
        sub_fg_img,
        templates,
        size=bank.size,
        hole_weight=0.16,
        aspect_weight=0.22,
        use_topology_override=False,
    )
