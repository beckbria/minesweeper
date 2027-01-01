"""Upper-left HUD and lower-left puzzle tag parser."""

from __future__ import annotations

import re

from PIL import Image

from mv_solver.models import HudInfo, RuleId, VALID_RULE_CODES
from mv_solver.vision.glyphs import find_text_lines, recognize_hud_line

_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_MINE_COUNT_RE = re.compile(r"(?:M[i\-]n[eQ]|Mine)\s*[Cc][oQ]unt\s*[:;]?\s*(\d[0-9oO]*)(?=\s|\(|$)", re.IGNORECASE)
_REMAINING_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*\)?")
_REMAINING_FALLBACK_RE = re.compile(r"[:\s]([0-9SO]+)\s*/\s*([0-9SO]+)\s*\)")
_PERFECT_CLEAR_COUNTER_RE = re.compile(r"(\d+)\s*/\s*(\d+)")
_TAG_SPEC_RE = re.compile(r"(\d+)\s*[xX]\s*(\d+)\s*[-.l]\s*(\d+)\s*[-.l]\s*(\d+)")


_RULE_NAME_PREFIXES: tuple[tuple[str, RuleId], ...] = (
    ("longest wall", RuleId.W_PRIME),
    ("mini cross", RuleId.X_PRIME),
    ("anti-knight", RuleId.A),
    ("antiknight", RuleId.A),
    ("anti.knight", RuleId.A),
    ("battleship", RuleId.D_PRIME),
    ("eyesight'", RuleId.E_PRIME),
    ("eyesightt", RuleId.E_PRIME),
    ("eyesight", RuleId.E),
    ("horizontal", RuleId.H),
    ("connected", RuleId.C),
    ("partition", RuleId.P),
    ("negation", RuleId.N),
    ("multiple", RuleId.M),
    ("triplet'", RuleId.T_PRIME),
    ("tripletl", RuleId.T_PRIME),
    ("triplet", RuleId.T),
    ("balance", RuleId.B),
    ("vanilla", RuleId.V),
    ("hashtag", RuleId.HASH),
    ("outside", RuleId.O),
    ("knight", RuleId.K),
    ("rnight", RuleId.K),
    ("snake", RuleId.S),
    ("unary", RuleId.U),
    ("cross", RuleId.X),
    ("dual", RuleId.D),
    ("liar", RuleId.L),
    ("quad", RuleId.Q),
    ("ouad", RuleId.Q),
    ("wall", RuleId.W),
)


def _normalize_rule_token(tok: str) -> str:
    """Fix minor OCR confusions inside rule code brackets like `[2l]` -> `2L`, `[Df]` -> `D'`."""
    t = tok.strip()
    if t.lower() == "@c":
        return "@c"
    if t in ("#",) or (len(t) == 2 and t[0] == "#" and t[1] in ("'", "`", "’", ".", ",", "-", "l", "1", "I", "f", "!")):
        return "#"
    if (
        len(t) in (2, 3)
        and t[0] == "1"
        and t[1] == "#"
        and (len(t) == 2 or t[2] in ("'", "`", "’", ".", ",", "-", "l", "1", "I", "f", "!"))
    ):
        return "#"
    if (
        len(t) in (2, 3)
        and t[0] in ("2", "Z", "z")
        and t[1] == "#"
        and (len(t) == 2 or t[2] in ("'", "`", "’", ".", ",", "-", "l", "1", "I", "f", "!"))
    ):
        return "2#"
    t_up = t.upper()
    if t_up in VALID_RULE_CODES:
        return t_up
    # Common MV2 caret / prime substitutions (`2E^`, `2B'`, `2D'`, `2E'`, `2G'`, `2L'`, `2S'`, `2U'`, `2X'`)
    if len(t) == 3 and t[0] in ("2", "Z", "z"):
        mid = t[1].upper()
        if t[1] in ("l", "1"):
            mid = "L"
        elif mid == "8":
            mid = "B"
        elif mid == "O":
            mid = "D"
        if mid == "E" and t[2] in ("^", "A", "a"):
            return "2E^"
        if mid in ("B", "D", "E", "G", "L", "S", "U", "X") and t[2] in (
            "'",
            "`",
            "’",
            ",",
            ".",
            "-",
            ":",
            ";",
            "l",
            "1",
            "I",
            "f",
            "!",
        ):
            return f"2{mid}'"
    # Common MV2 substitutions
    if len(t) == 2 and t[0] in ("2", "Z", "z"):
        ch1 = t[1]
        if ch1 in ("l", "1"):
            return "2L"
        c1_up = ch1.upper()
        if c1_up == "8":
            return "2B"
        if c1_up == "O":
            return "2D"
        cand = "2" + c1_up
        if cand in VALID_RULE_CODES:
            return cand
        return cand
    # MV1 rules prefixed with `1` in MV2 crossover levels (`[1W]`, `[1W']`, `[1E']`, `[1A]`, etc.)
    if len(t) == 3 and t[0] == "1":
        mid = t[1].upper()
        if mid in ("D", "E", "T", "W", "X") and t[2] in (
            "'",
            "`",
            "’",
            ",",
            ".",
            "-",
            ":",
            ";",
            "l",
            "1",
            "I",
            "f",
            "!",
        ):
            return f"{mid}'"
        rest_up = t[1:].upper()
        if rest_up in _MV1_COMBINED_BRACKET_CODES:
            return rest_up
    if len(t) == 2 and t[0] == "1":
        ch1 = t[1]
        if ch1 in ("l", "1"):
            return "L"
        c1_up = ch1.upper()
        if c1_up == "8":
            return "B"
        if c1_up in VALID_RULE_CODES and not c1_up.startswith("2") and c1_up != "R":
            return c1_up
    # Common MV1 prime substitutions (`D'`, `E'`, `T'`, `W'`, `X'`)
    if len(t) == 2 and t[0].upper() in ("D", "E", "T", "W", "X"):
        if t[1] in ("'", "`", "’", ",", ".", "-", ":", ";", "l", "1", "I", "f", "!"):
            return f"{t[0].upper()}'"
    # Common MV1 single-letter substitutions
    if t_up == "R":
        return "R"
    return t_up


def _extract_hud_line_rule(
    line: str,
    out_rules: list[RuleId],
    explicit_1hash_flag: list[bool] | None = None,
) -> bool:
    """Extract rule code from an upper-left HUD definition line `[CODE] RuleName: ...`."""
    low = line.lower()
    m = _BRACKET_RE.search(line)
    # Treat overly long bracket captures (e.g. `[M) Mu]tip]e`) as broken punctuation
    if m is not None and len(m.group(1).strip()) > 4:
        m = None
    raw_tok = ""
    if m is not None:
        raw_tok = m.group(1).strip()
        tok = _normalize_rule_token(raw_tok)
        if tok == "#" and raw_tok.startswith("1") and explicit_1hash_flag is not None:
            explicit_1hash_flag[0] = True
        if tok == "@c":
            return True
        if tok == "R":
            return False
        after = line[m.end() :].lstrip().lower()
        # Cross-check distinctive MV2 rule descriptions before trusting 2-prefixed token OCR
        # (e.g. low-res apostrophe loss `[2B']` -> `[2B]` or `[2I]` -> `[2T]`).
        if (tok.startswith("2") or raw_tok[:1] in ("2", "Z", "z")) and after:
            name_part = after.split(":", 1)[0].strip()
            mv2_override: RuleId | None = None
            if "completeness" in name_part or "7 of" in after or "7of" in after:
                mv2_override = RuleId.R2I
            elif "zero" in name_part:
                mv2_override = RuleId.R2Z
            elif (
                tok == "2U'"
                or (
                    "unbalanced" in name_part
                    and ("row" in after or "unbalanced'" in name_part or len(name_part) >= 11)
                )
                or (
                    "each row" in after
                    and "number of mines" in after
                    and "colored" not in after
                    and "same" not in after
                )
            ):
                mv2_override = RuleId.R2U_PRIME
            elif (
                "unbalanced" in name_part
                or (
                    "each column" in after
                    and "number of mines" in after
                    and "colored" not in after
                    and "same" not in after
                )
                or (
                    "column" in after
                    and ("different number" in after or "dixerent number" in after)
                )
            ):
                mv2_override = RuleId.R2U
            elif "referential" in name_part or "sees n mines" in after or "marked" in after:
                mv2_override = RuleId.R2E_PRIME
            elif (
                tok == "2E^"
                or "to 2" in after
                or "to2" in after
                or "2 letters" in after
                or "^" in name_part
                or name_part.startswith(("encrypted", "encwpted"))
                and len(name_part) >= 10
            ):
                mv2_override = RuleId.R2E_CARET
            elif "to a number" in after or (
                ("encrypted" in name_part or "encwpted" in name_part) and len(name_part) <= 9
            ):
                mv2_override = RuleId.R2E
            elif tok == "2L'" or "non-liar" in after or ("liar" in name_part and len(name_part) >= 5):
                mv2_override = RuleId.R2L_PRIME
            elif "liar" in name_part or "one greater or one less" in after:
                mv2_override = RuleId.R2L
            elif "flowers" in name_part or "colored-cell" in after:
                mv2_override = RuleId.R2F
            elif "bridge" in name_part and ("only diagonally" in after or "bridge'" in name_part):
                mv2_override = RuleId.R2B_PRIME
            elif "deviation" in name_part and ("excluding" in after or "deviation'" in name_part):
                mv2_override = RuleId.R2D_PRIME
            elif "group" in name_part and ("size 3" in after or "size3" in after or "group'" in name_part):
                mv2_override = RuleId.R2G_PRIME
            elif "no two consecutive" in after or ("segment" in name_part and ("same length" in after or "segment'" in name_part)):
                mv2_override = RuleId.R2S_PRIME
            elif "cross" in name_part and ("or non" in after or "cross'" in name_part or "cross-" in name_part):
                mv2_override = RuleId.R2X_PRIME
            elif "hash" in name_part or "different rules" in after or "annotated" in after:
                mv2_override = RuleId.R2HASH
            if mv2_override is not None:
                if mv2_override not in out_rules:
                    out_rules.append(mv2_override)
                return False
        # Trust exact MV2 2-prefixed tokens directly (do not confuse with MV1 rule names).
        if tok.startswith("2"):
            if tok in VALID_RULE_CODES:
                rid = VALID_RULE_CODES[tok]
                if rid not in out_rules:
                    out_rules.append(rid)
            return False
    else:
        # Fallback when bracket punctuation is garbled at lower resolutions (e.g. `[M)` or `m Hashtag:`).
        if "counts as two" in low or "mu]tip" in low or "mu[tip" in low:
            if RuleId.M not in out_rules:
                out_rules.append(RuleId.M)
            return False
        if ":" not in line or "remaining" in low or "mine count" in low or _MINE_COUNT_RE.search(line):
            return False
        tok = ""
        parts = line.split(" ", 1)
        after = parts[1].lstrip().lower() if len(parts) == 2 else ""

    if after:
        # Check distinctive MV1 descriptions when OCR garbles short rule names (e.g. `[Q] Qua-` vs `[D] Dual`, `[E']` vs `[E]`).
        name_part = after.split(":", 1)[0].strip()
        if "battleship" in name_part or "1x1" in after or "1x3" in after or "1x4" in after:
            if RuleId.D_PRIME not in out_rules:
                out_rules.append(RuleId.D_PRIME)
            return False
        if "1x2" in after or "2x1" in after:
            if RuleId.D not in out_rules:
                out_rules.append(RuleId.D)
            return False
        if "eyesight" in name_part:
            compact_tok = "".join(raw_tok.split())
            raw_inner = (
                compact_tok[1:]
                if (len(compact_tok) >= 2 and compact_tok[0] == "1")
                else compact_tok
            )
            rid = (
                RuleId.E_PRIME
                if (
                    tok == "E'"
                    or (m is not None and len(raw_inner) >= 2)
                    or len(name_part) >= 9
                    or "vertically" in after
                    or "vertica" in after
                    or "arrow" in after
                    or "difference" in after
                    or "dirence" in after
                    or "dixerence" in after
                    or "dinerence" in after
                )
                else RuleId.E
            )
            if rid not in out_rules:
                out_rules.append(rid)
            return False
        if "hashtag" in name_part:
            prefix = line[: m.end()] if m is not None else line.split(" ", 1)[0]
            if "1" in prefix and "2" not in prefix:
                rid = RuleId.HASH
                if explicit_1hash_flag is not None:
                    explicit_1hash_flag[0] = True
            elif "2" in prefix or any(r.value.startswith("2") for r in out_rules):
                rid = RuleId.R2HASH
            else:
                rid = RuleId.HASH
            if rid not in out_rules:
                out_rules.append(rid)
            return False
        if "segment" in name_part:
            rid = (
                RuleId.R2S_PRIME
                if ("no two consecutive" in after or "same length" in after or "segment'" in name_part)
                else RuleId.R2S
            )
            if rid not in out_rules:
                out_rules.append(rid)
            return False
        if (
            (
                "consecutive min" in after
                or ("consecutive" in after and "neighbor" in after and "group" not in after)
            )
            and "number of" not in after
            and not name_part.startswith("p")
            and tok != "P"
        ):
            rid = (
                RuleId.W_PRIME
                if (tok == "W'" or "largest" in after or "longest" in name_part)
                else RuleId.W
            )
            if rid not in out_rules:
                out_rules.append(rid)
            return False
        if ("mu]tip]e" in name_part or "mu[tip[e" in name_part or "colored" in after) and "counts as two" in after:
            if RuleId.M not in out_rules:
                out_rules.append(RuleId.M)
            return False
        for prefix, rid in _RULE_NAME_PREFIXES:
            if name_part.startswith(prefix):
                if rid != RuleId.R and rid not in out_rules:
                    out_rules.append(rid)
                return False
    if tok in VALID_RULE_CODES:
        rid = VALID_RULE_CODES[tok]
        if rid != RuleId.R and rid not in out_rules:
            out_rules.append(rid)
    elif tok in _MV1_COMBINED_BRACKET_CODES:
        for rid in _MV1_COMBINED_BRACKET_CODES[tok]:
            if rid not in out_rules:
                out_rules.append(rid)
    return False


_MV1_COMBINED_BRACKET_CODES: dict[str, tuple[RuleId, RuleId]] = {
    "CD": (RuleId.C, RuleId.D),
    "CQ": (RuleId.C, RuleId.Q),
    "CT": (RuleId.C, RuleId.T),
    "OQ": (RuleId.O, RuleId.Q),
    "OT": (RuleId.O, RuleId.T),
    "QT": (RuleId.Q, RuleId.T),
    "LM": (RuleId.L, RuleId.M),
    "MX": (RuleId.M, RuleId.X),
    "MN": (RuleId.M, RuleId.N),
    "NX": (RuleId.N, RuleId.X),
    "UW": (RuleId.U, RuleId.W),
}


def _extract_rules(
    text: str,
    out_rules: list[RuleId],
    one_prefixed_out: set[RuleId] | None = None,
) -> bool:
    has_coloring = False
    for m in _BRACKET_RE.finditer(text):
        raw_tok = m.group(1).strip()
        is_one_prefixed = len(raw_tok) >= 2 and raw_tok[0] == "1"
        tok = _normalize_rule_token(raw_tok)
        if tok == "@c":
            has_coloring = True
            continue
        if tok in VALID_RULE_CODES:
            rid = VALID_RULE_CODES[tok]
            if rid != RuleId.R:
                if rid not in out_rules:
                    out_rules.append(rid)
                if is_one_prefixed and one_prefixed_out is not None:
                    one_prefixed_out.add(rid)
        elif tok in _MV1_COMBINED_BRACKET_CODES:
            for rid in _MV1_COMBINED_BRACKET_CODES[tok]:
                if rid not in out_rules:
                    out_rules.append(rid)
                if is_one_prefixed and one_prefixed_out is not None:
                    one_prefixed_out.add(rid)
    return has_coloring


def _read_region_lines(
    im: Image.Image,
    x0_frac: float,
    y0_frac: float,
    x1_frac: float,
    y1_frac: float,
    thresh: int = 140,
    do_strip: bool = True,
) -> list[str]:
    w, h = im.size
    crop = im.crop(
        (int(w * x0_frac), int(h * y0_frac), int(w * x1_frac), int(h * y1_frac))
    ).convert("L")
    lines = find_text_lines(crop, thresh=thresh)
    texts: list[str] = []
    for ly0, ly1 in lines:
        line_im = crop.crop((0, ly0, crop.size[0], ly1))
        txt = recognize_hud_line(line_im, do_strip=do_strip, thresh=80)
        if txt:
            texts.append(txt)
    return texts


def _read_perfect_clear_counter(im: Image.Image) -> tuple[int | None, int | None, list[str]]:
    """Read the lower-right perfect-solve counter (e.g. `3/10`, `10/10`)."""
    w, h = im.size
    crop = im.crop(
        (int(w * 0.78), int(h * 0.90), int(w * 0.995), int(h * 0.99))
    ).convert("L")
    raw = crop.tobytes()
    if not raw:
        return None, None, []
    # The lower-right HUD sits on a pure-black background; an elevated median luminance
    # indicates an overlay/popup (e.g. Steam achievement notification) obstructing the counter.
    sorted_px = sorted(raw)
    if sorted_px[len(sorted_px) // 2] > 20:
        return None, None, []
    peak = sorted_px[-1]
    if 50 < peak < 245:
        scale = 255.0 / peak
        crop = crop.point(lambda p: min(255, int(p * scale)))
    lines = find_text_lines(crop, thresh=110)
    texts: list[str] = []
    for ly0, ly1 in lines:
        line_im = crop.crop((0, ly0, crop.size[0], ly1))
        txt = recognize_hud_line(line_im, do_strip=False, thresh=80)
        if txt:
            texts.append(txt)
    m = _PERFECT_CLEAR_COUNTER_RE.search(" ".join(texts))
    if m:
        return int(m.group(1)), int(m.group(2)), texts
    return None, None, texts


def parse_hud(im: Image.Image) -> HudInfo:
    """Parse active rules, mine counts, coloring flag, and puzzle ID from HUD."""
    raw_lines = _read_region_lines(im, 0.01, 0.01, 0.67, 0.21, thresh=140, do_strip=True)
    tag_lines = _read_region_lines(im, 0.048, 0.914, 0.55, 0.99, thresh=160, do_strip=True)
    perfect_clears, perfect_clears_target, counter_lines = _read_perfect_clear_counter(im)

    rules: list[RuleId] = []
    has_coloring = False
    total_mines: int | None = None
    remaining_mines: int | None = None
    remaining_cells: int | None = None
    puzzle_id: str | None = None
    grid_spec: tuple[int, int] | None = None

    # Parse upper-left HUD lines (use rule-name cross-check for rock-solid MV1 disambiguation)
    explicit_1hash = [False]
    for i, line in enumerate(raw_lines):
        if _extract_hud_line_rule(line, rules, explicit_1hash_flag=explicit_1hash):
            has_coloring = True
        if i == 0 or "mine" in line.lower() or "count" in line.lower():
            mc = _MINE_COUNT_RE.search(line)
            if mc:
                total_mines = int(mc.group(1).replace("o", "0").replace("O", "0"))
            # Parse Remaining mines/cells: m/c (usually the last `m/c` pair on line 0)
            pairs = _REMAINING_RE.findall(line)
            if pairs:
                rm, rc = pairs[-1]
                remaining_mines = int(rm)
                remaining_cells = int(rc)
            else:
                fb_pairs = _REMAINING_FALLBACK_RE.findall(line)
                if fb_pairs:
                    rm, rc = fb_pairs[-1]
                    rm = rm.replace("S", "5").replace("O", "0")
                    rc = rc.replace("S", "5").replace("O", "0")
                    remaining_mines = int(rm)
                    remaining_cells = int(rc)

    # Parse bottom-left puzzle tag line (e.g. `[2G][2X][@c]6x6-12-819 (Expert Mode)`)
    tag = ""
    for cand in tag_lines:
        if "[" in cand:
            tag = cand
            break
    if not tag and tag_lines:
        tag = tag_lines[0]
    if tag:
        if tag.startswith("]") or (len(tag) > 1 and tag[0] not in "["):
            # Strip occasional partial star glyph at far left edge
            bracket_pos = tag.find("[")
            if bracket_pos > 0:
                tag = tag[bracket_pos:]
        # Always check for `[@c]` coloring in tag; only extract rules from tag
        # if none were found in the upper-left HUD (prevents OCR confusion like `[K]`->`[R]` or `[O]`->`[o]`).
        tag_rules: list[RuleId] = []
        one_prefixed_tag_rules: set[RuleId] = set()
        if _extract_rules(tag, tag_rules, one_prefixed_out=one_prefixed_tag_rules):
            has_coloring = True
        if RuleId.HASH in one_prefixed_tag_rules:
            explicit_1hash[0] = True
        if not rules:
            rules.extend(tag_rules)
        else:
            # Merge any 2-prefixed MV2 rules or explicit 1-prefixed MV1 crossover rules
            # from the bottom-left tag so 3+ rule HUDs or garbled HUD lines never drop a rule.
            # Also recover wrapped MV1 rules when the bottom-left tag clearly lists
            # more distinct rules than were visible above y=0.21h.
            existing_bases = {r.value.rstrip("'^") for r in rules}
            has_mv2_rule = any(r.value.startswith("2") for r in rules)
            tag_has_both_2u = RuleId.R2U in tag_rules and RuleId.R2U_PRIME in tag_rules
            for tr in tag_rules:
                if tr in rules:
                    continue
                if tr.value.startswith("2"):
                    if tr.value.rstrip("'^") in existing_bases and not (
                        tag_has_both_2u and tr in (RuleId.R2U, RuleId.R2U_PRIME)
                    ):
                        continue
                    if tr == RuleId.R2T and RuleId.R2I in rules:
                        continue
                    rules.append(tr)
                    existing_bases.add(tr.value.rstrip("'^"))
                elif tr in one_prefixed_tag_rules:
                    if tr.value.rstrip("'^") in existing_bases:
                        continue
                    rules.append(tr)
                    existing_bases.add(tr.value.rstrip("'^"))
                elif not has_mv2_rule and len(tag_rules) > len(rules):
                    if tr.value.rstrip("'^") in existing_bases:
                        continue
                    rules.append(tr)
                    existing_bases.add(tr.value.rstrip("'^"))
        puzzle_id = tag.split(" ")[0]
        sm = _TAG_SPEC_RE.search(tag)
        if sm:
            r_spec, c_spec, t_spec, _seed = (int(g) for g in sm.groups())
            grid_spec = (r_spec, c_spec)
            if total_mines is None or (
                remaining_mines is not None and total_mines < remaining_mines <= t_spec
            ):
                total_mines = t_spec

    # Bare MV1 [#] (not explicit [1#]) never stacks with MV2 `2*` rules; upgrade to [2#] if an MV2 rule is active.
    if RuleId.HASH in rules and not explicit_1hash[0] and any(r.value.startswith("2") for r in rules):
        upgraded: list[RuleId] = []
        for r in rules:
            nr = RuleId.R2HASH if r == RuleId.HASH else r
            if nr not in upgraded:
                upgraded.append(nr)
        rules = upgraded

    if any(
        r
        in (
            RuleId.R2F,
            RuleId.R2X,
            RuleId.R2X_PRIME,
            RuleId.R2Z,
            RuleId.R2B_PRIME,
            RuleId.M,
            RuleId.N,
            RuleId.HASH,
            RuleId.R2HASH,
        )
        for r in rules
    ):
        has_coloring = True

    return HudInfo(
        rules=rules,
        has_coloring=has_coloring,
        total_mines=total_mines,
        remaining_mines=remaining_mines,
        remaining_cells=remaining_cells,
        perfect_clears=perfect_clears,
        perfect_clears_target=perfect_clears_target,
        puzzle_id=puzzle_id,
        grid_spec=grid_spec,
        raw_lines=raw_lines + tag_lines + counter_lines,
    )
