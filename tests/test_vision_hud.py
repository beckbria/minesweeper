"""HUD and puzzle-tag recognition tests across all rules2/ board screenshots."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv_solver.models import RuleId
from mv_solver.vision.board_detector import normalize_canvas
from mv_solver.vision.hud import parse_hud

RULES2 = Path(__file__).resolve().parent.parent / "rules2"
UX = Path(__file__).resolve().parent.parent / "ux"

# Ground-truth (rules, total_mines, remaining_mines, remaining_cells, has_coloring)
EXPECTED_HUDS: dict[str, tuple[list[RuleId], int, int, int, bool]] = {
    "2a-board.png": ([RuleId.R2A], 10, 10, 21, False),
    "2b-board.png": ([RuleId.R2B], 10, 0, 0, False),
    "2bprime-board.png": ([RuleId.R2B_PRIME], 10, 10, 24, True),
    "2c-board.png": ([RuleId.R2C], 10, 9, 20, False),
    "2d-board.png": ([RuleId.R2D], 10, 10, 20, False),
    "2dprime-board.png": ([RuleId.R2D_PRIME], 10, 10, 20, False),
    "2e-board.png": ([RuleId.R2E], 14, 14, 28, False),
    "2ecaret-board.png": ([RuleId.R2E_CARET], 10, 10, 16, False),
    "2el-board.png": ([RuleId.R2E, RuleId.R2L], 10, 10, 14, False),
    "2eprime-board.png": ([RuleId.R2E_PRIME], 10, 10, 16, False),
    "2f-board.png": ([RuleId.R2F], 10, 10, 18, True),
    "2g-board.png": ([RuleId.R2G], 8, 8, 23, False),
    "2gprime-board.png": ([RuleId.R2G_PRIME], 9, 9, 23, False),
    "2h-board.png": ([RuleId.R2H], 10, 10, 23, False),
    "2i-board.png": ([RuleId.R2I], 10, 10, 19, False),
    "2l-board.png": ([RuleId.R2L], 14, 0, 0, False),
    "2lprime-board.png": ([RuleId.R2L_PRIME], 10, 10, 19, False),
    "2m-board.png": ([RuleId.R2M], 10, 10, 21, False),
    "2p-board.png": ([RuleId.R2P], 10, 10, 23, False),
    "2s-board.png": ([RuleId.R2S], 10, 10, 22, False),
    "2sprime-board.png": ([RuleId.R2S_PRIME], 10, 10, 20, False),
    "2t-board.png": ([RuleId.R2T], 12, 0, 0, False),
    "2u-board.png": ([RuleId.R2U], 10, 10, 20, False),
    "2w-board.png": ([RuleId.R2U_PRIME, RuleId.R2U], 10, 10, 21, False),
    "2x-board.png": ([RuleId.R2X], 10, 10, 22, True),
    "2xprime-board.png": ([RuleId.R2X_PRIME], 10, 10, 16, True),
    "2z-board.png": ([RuleId.R2Z], 10, 10, 21, True),
    "plus-board.png": ([RuleId.R2H, RuleId.R2P], 10, 0, 0, False),
    "plus-board2.png": ([RuleId.R2G, RuleId.R2X], 12, 0, 0, True),
    "v-board.png": ([RuleId.V], 10, 10, 18, False),
}


EXPECTED_PERFECT_CLEARS: dict[str, tuple[int, int]] = {
    "2a-board.png": (3, 10),
    "2b-board.png": (3, 10),
    "2bprime-board.png": (0, 10),
    "2c-board.png": (4, 10),
    "2d-board.png": (3, 10),
    "2dprime-board.png": (0, 10),
    "2e-board.png": (2, 10),
    "2ecaret-board.png": (0, 10),
    "2el-board.png": (0, 10),
    "2eprime-board.png": (0, 10),
    "2f-board.png": (3, 10),
    "2g-board.png": (3, 10),
    "2gprime-board.png": (0, 10),
    "2h-board.png": (3, 10),
    "2i-board.png": (0, 10),
    "2l-board.png": (2, 10),
    "2lprime-board.png": (0, 10),
    "2m-board.png": (3, 10),
    "2p-board.png": (3, 10),
    "2s-board.png": (3, 10),
    "2sprime-board.png": (0, 10),
    "2t-board.png": (3, 10),
    "2u-board.png": (0, 10),
    "2w-board.png": (0, 10),
    "2x-board.png": (5, 10),
    "2xprime-board.png": (0, 10),
    "2z-board.png": (0, 10),
    "plus-board.png": (3, 10),
    "plus-board2.png": (3, 10),
    "v-board.png": (10, 10),
    "failure.png": (3, 10),
    "perfectclear.png": (4, 10),
}


class TestVisionHud(unittest.TestCase):
    def test_all_boards_native_resolution(self) -> None:
        for fname, (rules, total, rem_m, rem_c, coloring) in EXPECTED_HUDS.items():
            with self.subTest(file=fname):
                im, _, _ = normalize_canvas(Image.open(RULES2 / fname))
                hud = parse_hud(im)
                self.assertEqual(hud.rules, rules, f"raw={hud.raw_lines}")
                self.assertEqual(hud.total_mines, total, f"raw={hud.raw_lines}")
                self.assertEqual(hud.remaining_mines, rem_m, f"raw={hud.raw_lines}")
                self.assertEqual(hud.remaining_cells, rem_c, f"raw={hud.raw_lines}")
                self.assertEqual(hud.has_coloring, coloring, f"raw={hud.raw_lines}")
                exp_pc, exp_target = EXPECTED_PERFECT_CLEARS[fname]
                self.assertEqual(hud.perfect_clears, exp_pc, f"raw={hud.raw_lines}")
                self.assertEqual(hud.perfect_clears_target, exp_target, f"raw={hud.raw_lines}")

    def test_perfect_clear_counter_dialogs_and_multiresolution(self) -> None:
        sizes = [(1280, 720), (1920, 1080), (3840, 2160)]
        for fname, (exp_pc, exp_target) in EXPECTED_PERFECT_CLEARS.items():
            img_dir = UX if fname in ("failure.png", "perfectclear.png") else RULES2
            base_im = Image.open(img_dir / fname).convert("RGB")
            with self.subTest(file=fname, size=base_im.size):
                canvas, _, _ = normalize_canvas(base_im)
                hud = parse_hud(canvas)
                self.assertEqual((hud.perfect_clears, hud.perfect_clears_target), (exp_pc, exp_target), f"raw={hud.raw_lines}")
            for sz in sizes:
                if fname not in ("2g-board.png", "2e-board.png", "2x-board.png", "v-board.png", "perfectclear.png", "failure.png"):
                    continue
                with self.subTest(file=fname, size=sz):
                    scaled = base_im.resize(sz, Image.Resampling.LANCZOS)
                    canvas, _, _ = normalize_canvas(scaled)
                    hud = parse_hud(canvas)
                    self.assertEqual((hud.perfect_clears, hud.perfect_clears_target), (exp_pc, exp_target), f"raw={hud.raw_lines}")

    def test_dimmed_yellow_perfect_clear_counter(self) -> None:
        im = Image.open(RULES2 / "v-board.png").convert("RGB")
        dimmed = im.point(lambda p: int(p * 0.60))
        for sz in [None, (1280, 720), (1920, 1080)]:
            test_im = dimmed if sz is None else dimmed.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or dimmed.size):
                hud = parse_hud(test_im)
                self.assertEqual((hud.perfect_clears, hud.perfect_clears_target), (10, 10), f"raw={hud.raw_lines}")

    def test_obstructed_perfect_clear_counter_returns_none(self) -> None:
        """A Steam achievement popup covering the lower-right corner must return perfect_clears=None."""
        from PIL import ImageDraw

        im = Image.open(RULES2 / "v-board.png").convert("RGB")
        w, h = im.size
        # Overlay a Steam-like dark-slate notification card in the lower-right corner
        ImageDraw.Draw(im).rectangle(
            (int(w * 0.76), int(h * 0.85), w, h),
            fill=(38, 44, 54),
            outline=(90, 105, 125),
            width=3,
        )
        hud = parse_hud(im)
        self.assertIsNone(hud.perfect_clears)
        self.assertIsNone(hud.perfect_clears_target)

    def test_multiresolution_hud(self) -> None:
        files = [
            "2g-board.png",
            "plus-board.png",
            "plus-board2.png",
            "v-board.png",
            "2h-board.png",
            "2xprime-board.png",
            "2i-board.png",
            "2dprime-board.png",
            "2eprime-board.png",
            "2z-board.png",
            "2gprime-board.png",
            "2sprime-board.png",
            "2bprime-board.png",
            "2ecaret-board.png",
            "2lprime-board.png",
            "2u-board.png",
            "2w-board.png",
            "2el-board.png",
        ]
        sizes = [(1280, 720), (1920, 1080), (3840, 2160)]
        for fname in files:
            rules, total, rem_m, rem_c, coloring = EXPECTED_HUDS[fname]
            base_im = Image.open(RULES2 / fname).convert("RGB")
            for sz in sizes:
                with self.subTest(file=fname, size=sz):
                    scaled = base_im.resize(sz, Image.Resampling.LANCZOS)
                    canvas, _, _ = normalize_canvas(scaled)
                    hud = parse_hud(canvas)
                    self.assertEqual(hud.rules, rules, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.total_mines, total, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.remaining_mines, rem_m, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.remaining_cells, rem_c, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.has_coloring, coloring, f"raw={hud.raw_lines}")

    def test_mv1_one_prefixed_crossover_tokens_and_hud_lines(self) -> None:
        from unittest.mock import patch

        from mv_solver.vision.hud import _extract_hud_line_rule, _normalize_rule_token

        # Token normalization for MV2 crossover `[1*]` MV1 rules
        for raw_tok, expected in [
            ("1W", "W"),
            ("1w", "W"),
            ("1W'", "W'"),
            ("1Wf", "W'"),
            ("1A", "A"),
            ("1B", "B"),
            ("18", "B"),
            ("1D'", "D'"),
            ("1E", "E"),
            ("1E'", "E'"),
            ("1L", "L"),
            ("1l", "L"),
            ("11", "L"),
            ("1#", "#"),
            ("1#'", "#"),
            ("1UW", "UW"),
        ]:
            with self.subTest(token=raw_tok):
                self.assertEqual(_normalize_rule_token(raw_tok), expected)
        self.assertEqual(_normalize_rule_token("1Z"), "1Z")
        self.assertEqual(_normalize_rule_token("1R"), "1R")

        # HUD line extraction for clean and OCR-degraded `[1W]` / `[1E]` / `[1#]` lines
        cases: list[tuple[str, list[RuleId], list[RuleId]]] = [
            (
                "[1W] Wall: the clue indicates the lengths of consecutive mines in the neighboring 8 cells",
                [],
                [RuleId.W],
            ),
            (
                "[1W] wQ--: the clue indicates the !engths ofconsecutive mines in the neighboring 8 cells",
                [],
                [RuleId.W],
            ),
            (
                "[1- Wa[-: the c-ue indicates the -.n9th5 d consecutive min.s in the neighboring 8 c..-5",
                [],
                [RuleId.W],
            ),
            (
                "[1W'] L0ngest Wa--: the clue indicates the largest length of consecutive mines in the neighboring 8 cells",
                [],
                [RuleId.W_PRIME],
            ),
            (
                "[P] Partition: the clue indicates the number of consecutive groups of mines in the neighboring 8 cells",
                [],
                [RuleId.P],
            ),
            (
                "[1E] Eyesight: the clue indicates the total number of non-mine cells seen",
                [],
                [RuleId.E],
            ),
            (
                "[1 E] Eyesight: the clue indicates the number of non-mines it can see in 4 directions",
                [],
                [RuleId.E],
            ),
            (
                "[1E'] Eyesight': the clue indicates the difference between vertically and horizontally seen cells",
                [],
                [RuleId.E_PRIME],
            ),
            (
                "[1#] Hashtag: each clue follows a different rule",
                [RuleId.R2S],
                [RuleId.R2S, RuleId.HASH],
            ),
            (
                "pS] Segment: each row conuins one consecutive segment of mines",
                [],
                [RuleId.R2S],
            ),
        ]
        for line, initial, expected in cases:
            with self.subTest(line=line[:40]):
                rules = list(initial)
                _extract_hud_line_rule(line, rules)
                self.assertEqual(rules, expected)

        # Bottom-left tag recovery merges explicit `[1*]` rules alongside `[2*]` rules,
        # preserves explicit `[1#]` without upgrading to `[2#]`, and still ignores stray unprefixed MV1 noise.
        dummy = Image.new("RGB", (100, 100), (0, 0, 0))
        with patch("mv_solver.vision.hud._read_region_lines") as mock_read, patch(
            "mv_solver.vision.hud._read_perfect_clear_counter", return_value=(2, 10, [])
        ):
            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/23)",
                    "[2S] Segment: each row contains one consecutive segment of mines",
                    "[1?] ????",
                ],
                ["[2S][1W]5x5-10-555 (Expert Mode)"],
            ]
            hud = parse_hud(dummy)
            self.assertEqual(hud.rules, [RuleId.R2S, RuleId.W])
            self.assertEqual(hud.total_mines, 10)
            self.assertEqual(hud.grid_spec, (5, 5))

            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/23)",
                    "[2S] Segment: each row contains one consecutive segment of mines",
                ],
                ["[2S][1#]5x5-10-555 (Expert Mode)"],
            ]
            hud_hash = parse_hud(dummy)
            self.assertEqual(hud_hash.rules, [RuleId.R2S, RuleId.HASH])
            self.assertTrue(hud_hash.has_coloring)

            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/23)",
                    "[2S] Segment: each row contains one consecutive segment of mines",
                ],
                ["[2S][S]5x5-10-555 (Expert Mode)"],
            ]
            hud_no_stray = parse_hud(dummy)
            self.assertEqual(hud_no_stray.rules, [RuleId.R2S])

            # Mixed MV1+MV2 `1+2#` mode: single `[#] Hashtag:` HUD line + `[1#][2#]` tag
            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/20)",
                    "[#] Hashtag: clues may have different rules; the rule of each clue is annotated individually",
                ],
                ["[1#][2#][@c]5x5-10-208 (Expert Mode)"],
            ]
            hud_mixed = parse_hud(dummy)
            self.assertEqual(hud_mixed.rules, [RuleId.HASH, RuleId.R2HASH])
            self.assertTrue(hud_mixed.has_coloring)
            self.assertEqual(hud_mixed.total_mines, 10)
            self.assertEqual(hud_mixed.grid_spec, (5, 5))

            # Garbled opening bracket in tag must not swallow the following `[2#]` token
            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/20)",
                    "[#] Hashtag: clues may have different rules; the rule of each clue is annotated individually",
                ],
                ["[1-[2#][@c]5x5-10-208 (Expert Mode)"],
            ]
            hud_garbled = parse_hud(dummy)
            self.assertIn(RuleId.R2HASH, hud_garbled.rules)
            self.assertTrue(hud_garbled.has_coloring)

            # `[2E][1#][2#]` preserves all three rules when bottom tag lists `[1#]` and `[2#]`
            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/20)",
                    "[2E] Encrypted: each letter corresponds to a number",
                    "[#] Hashtag: clues may have different rules; the rule of each clue is annotated individually",
                ],
                ["[2E][1#][2#][@c]5x5-10-208 (Expert Mode)"],
            ]
            hud_2e_mixed = parse_hud(dummy)
            self.assertEqual(set(hud_2e_mixed.rules), {RuleId.R2E, RuleId.HASH, RuleId.R2HASH})

    def test_hud_line_splits_merged_hash_close_bracket(self) -> None:
        """Tightly kerned `#]` in `[1#][2#]` tag line splits cleanly at higher threshold."""
        from mv_solver.vision.glyphs import get_glyph_bank, recognize_hud_line

        bank = get_glyph_bank()
        hud_map = {t.char: t for t in bank.hud}

        def _render(ch: str, w: int, h: int) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in hud_map[ch].norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        line = Image.new("L", (140, 20), 0)
        cursor = 6
        specs = [
            ("[", 5, 18, 1, 2),
            ("1", 7, 15, 1, 2),
            ("#", 12, 15, 1, 0),  # 0px gap + 140 bridge into `]` to mimic 1024x584 AA touch
            ("]", 5, 18, 1, 2),
            ("[", 5, 18, 1, 2),
            ("2", 10, 15, 1, 1),
            ("#", 12, 15, 1, 1),
            ("]", 5, 18, 1, 2),
        ]
        bridge_x = None
        for idx, (ch, w, h, y0, gap) in enumerate(specs):
            g = _render(ch, w, h)
            line.paste(g, (cursor, y0))
            if idx == 2:
                bridge_x = cursor + w
                # Add a 1px 140-intensity AA bridge between `#` and `]`
                for yy in range(1, 3):
                    line.putpixel((bridge_x, yy), 140)
                cursor += w + 1
            else:
                cursor += w + gap
        text = recognize_hud_line(line, do_strip=False, thresh=80)
        self.assertEqual(text, "[1#][2#]")


if __name__ == "__main__":
    unittest.main()
