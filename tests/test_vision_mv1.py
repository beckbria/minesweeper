"""Vision regression tests for all MV1 (`rules1/`) screenshots."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv_solver.models import CellState, GameStatus, RuleId
from mv_solver.vision.reader import ScreenReader

RULES1 = Path(__file__).resolve().parent.parent / "rules1"

EXPECTED_BOARDS: list[tuple[str, list[RuleId], bool, tuple[int, int], int, str]] = [
    ("a-board.png", [RuleId.A], False, (8, 8), 20, "[A]8x8-20-12452"),
    ("b-board.png", [RuleId.B], False, (8, 8), 24, "[B]8x8-24-10554"),
    ("c-board.png", [RuleId.C], False, (8, 8), 26, "[C]8x8-26-8013"),
    ("d-board.png", [RuleId.D], False, (8, 8), 20, "[D]8x8-20-8340"),
    ("dprime-board.png", [RuleId.D_PRIME], False, (8, 8), 20, "[D']8x8-20-11690"),
    ("e-board.png", [RuleId.E], False, (8, 8), 26, "[E]8x8-26-9013"),
    ("eprime-board.png", [RuleId.E_PRIME], False, (8, 8), 26, "[E']8x8-26-10206"),
    ("h-board.png", [RuleId.H], False, (8, 8), 20, "[H]8x8-20-8186"),
    ("hash-board.png", [RuleId.HASH], True, (8, 8), 26, "[#][@c]8x8-26-11524"),
    ("hash-plus-board.png", [RuleId.D, RuleId.HASH], True, (8, 8), 20, "[D][#][@c]8x8-20-12741"),
    ("k-board.png", [RuleId.K], False, (8, 8), 26, "[K]8x8-26-7899"),
    ("l-board.png", [RuleId.L], False, (8, 8), 26, "[L]8x8-26-11123"),
    ("m-board.png", [RuleId.M], True, (8, 8), 26, "[M][@c]8x8-26-10012"),
    ("n-board.png", [RuleId.N], True, (8, 8), 26, "[N][@c]8x8-26-11940"),
    ("o-board.png", [RuleId.O], False, (8, 8), 26, "[O]8x8-26-7852"),
    ("p-board.png", [RuleId.P], False, (8, 8), 26, "[P]8x8-26-7683"),
    ("plus-board.png", [RuleId.C, RuleId.M], True, (7, 7), 20, "[C][M][@c]7x7-20-12283"),
    ("q-board.png", [RuleId.Q], False, (8, 8), 26, "[Q]8x8-26-12012"),
    ("s-bang-board.png", [RuleId.S], False, (5, 5), 10, "[S]5x5-10-8523!"),
    ("s-board.png", [RuleId.S], False, (8, 8), 26, "[S]8x8-26-9796"),
    ("t-board.png", [RuleId.T], False, (8, 8), 26, "[T]8x8-26-7984"),
    ("tprime-board.png", [RuleId.T_PRIME], False, (8, 8), 26, "[T']8x8-26-11716"),
    ("w-board.png", [RuleId.W], False, (8, 8), 26, "[W]8x8-26-7106"),
    ("wprime-board.png", [RuleId.W_PRIME], False, (8, 8), 26, "[W']8x8-26-11470"),
    ("x-board.png", [RuleId.X], False, (8, 8), 26, "[X]8x8-26-9826"),
    ("xprime-board.png", [RuleId.X_PRIME], False, (8, 8), 26, "[X']8x8-26-9110"),
]


class TestVisionMV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()

    def test_all_mv1_boards_native_resolution(self) -> None:
        for fname, rules, has_col, dims, mines, pid in EXPECTED_BOARDS:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES1 / fname))
                self.assertEqual(st.status, GameStatus.SOLVED)
                self.assertEqual(st.hud.rules, rules)
                self.assertEqual(st.hud.has_coloring, has_col)
                self.assertEqual(st.hud.total_mines, mines)
                self.assertEqual(st.hud.remaining_mines, 0)
                self.assertEqual(st.hud.remaining_cells, 0)
                self.assertEqual(st.hud.puzzle_id, pid)
                self.assertIsNotNone(st.board)
                assert st.board is not None
                self.assertEqual((st.board.rows, st.board.cols), dims)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.board.count_state(CellState.FLAG), mines)

    def test_hash_and_hash_plus_exact_special_cells(self) -> None:
        st = self.reader.read(Image.open(RULES1 / "hash-board.png"))
        assert st.board is not None
        self.assertEqual((st.board.cell(0, 2).clue_value, st.board.cell(0, 2).cell_rule), (2, RuleId.X))
        self.assertEqual((st.board.cell(0, 3).clue_value, st.board.cell(0, 3).cell_rule), (1, RuleId.V))
        self.assertEqual((st.board.cell(0, 6).wall_lengths, st.board.cell(0, 6).cell_rule), ((1, 1), RuleId.W))
        self.assertEqual((st.board.cell(1, 3).clue_value, st.board.cell(1, 3).cell_rule), (1, RuleId.N))
        self.assertEqual((st.board.cell(1, 4).clue_value, st.board.cell(1, 4).cell_rule), (1, RuleId.P))
        self.assertEqual((st.board.cell(1, 6).clue_value, st.board.cell(1, 6).cell_rule), (6, RuleId.M))
        self.assertEqual((st.board.cell(6, 3).clue_value, st.board.cell(6, 3).cell_rule), (13, RuleId.E))
        self.assertEqual((st.board.cell(6, 4).wall_lengths, st.board.cell(6, 4).cell_rule), ((1, 2), RuleId.W))
        self.assertEqual((st.board.cell(6, 6).wall_lengths, st.board.cell(6, 6).cell_rule), ((1, 3), RuleId.W))
        self.assertEqual((st.board.cell(7, 3).clue_value, st.board.cell(7, 3).cell_rule), (0, RuleId.M))

        stp = self.reader.read(Image.open(RULES1 / "hash-plus-board.png"))
        assert stp.board is not None
        self.assertEqual((stp.board.cell(2, 6).wall_lengths, stp.board.cell(2, 6).cell_rule), ((1, 1, 2), RuleId.W))
        self.assertEqual((stp.board.cell(3, 6).wall_lengths, stp.board.cell(3, 6).cell_rule), ((2, 2), RuleId.W))
        self.assertEqual((stp.board.cell(5, 2).clue_value, stp.board.cell(5, 2).cell_rule), (2, RuleId.V))
        self.assertEqual((stp.board.cell(5, 6).clue_value, stp.board.cell(5, 6).cell_rule), (12, RuleId.E))

    def test_eprime_and_wall_exact_clues(self) -> None:
        ste = self.reader.read(Image.open(RULES1 / "eprime-board.png"))
        assert ste.board is not None
        self.assertEqual((ste.board.cell(0, 0).clue_value, ste.board.cell(0, 0).clue_dir), (2, "V"))
        self.assertEqual((ste.board.cell(0, 3).clue_value, ste.board.cell(0, 3).clue_dir), (0, None))
        self.assertEqual((ste.board.cell(0, 7).clue_value, ste.board.cell(0, 7).clue_dir), (1, "H"))
        self.assertEqual((ste.board.cell(2, 5).clue_value, ste.board.cell(2, 5).clue_dir), (1, "H"))
        self.assertEqual((ste.board.cell(3, 2).clue_value, ste.board.cell(3, 2).clue_dir), (1, "H"))
        self.assertEqual((ste.board.cell(3, 5).clue_value, ste.board.cell(3, 5).clue_dir), (1, "H"))
        self.assertEqual((ste.board.cell(5, 5).clue_value, ste.board.cell(5, 5).clue_dir), (5, "H"))
        self.assertEqual((ste.board.cell(7, 6).clue_value, ste.board.cell(7, 6).clue_dir), (1, "H"))
        self.assertEqual((ste.board.cell(7, 7).clue_value, ste.board.cell(7, 7).clue_dir), (2, "H"))

        stw = self.reader.read(Image.open(RULES1 / "w-board.png"))
        assert stw.board is not None
        self.assertEqual(stw.board.cell(0, 4).wall_lengths, (2,))
        self.assertEqual(stw.board.cell(0, 7).wall_lengths, (1, 1))
        self.assertEqual(stw.board.cell(1, 1).wall_lengths, (1, 3))
        self.assertEqual(stw.board.cell(2, 1).wall_lengths, (1, 1, 1))
        self.assertEqual(stw.board.cell(2, 6).wall_lengths, (1, 5))
        self.assertEqual(stw.board.cell(4, 1).wall_lengths, (1, 1, 2))

    def test_multiresolution_representative_mv1_boards(self) -> None:
        sample = [
            ("a-board.png", [RuleId.A], (8, 8), 20),
            ("dprime-board.png", [RuleId.D_PRIME], (8, 8), 20),
            ("eprime-board.png", [RuleId.E_PRIME], (8, 8), 26),
            ("w-board.png", [RuleId.W], (8, 8), 26),
            ("plus-board.png", [RuleId.C, RuleId.M], (7, 7), 20),
            ("hash-board.png", [RuleId.HASH], (8, 8), 26),
            ("hash-plus-board.png", [RuleId.D, RuleId.HASH], (8, 8), 20),
            ("s-bang-board.png", [RuleId.S], (5, 5), 10),
        ]
        for size in ((1920, 1080), (1280, 720)):
            for fname, rules, dims, mines in sample:
                with self.subTest(file=fname, size=size):
                    im = Image.open(RULES1 / fname).resize(size, Image.Resampling.LANCZOS)
                    st = self.reader.read(im)
                    self.assertEqual(st.status, GameStatus.SOLVED)
                    self.assertEqual(st.hud.rules, rules)
                    self.assertEqual(st.hud.total_mines, mines)
                    self.assertIsNotNone(st.board)
                    assert st.board is not None
                    self.assertEqual((st.board.rows, st.board.cols), dims)
                    if fname == "hash-plus-board.png" and size == (1280, 720):
                        # At 720p downscale, two ~11px `L` subscripts hit the low-confidence guard
                        # rather than misclassifying; verify <= 2 UNKNOWN and all parsed clues match ground truth.
                        self.assertLessEqual(st.board.count_state(CellState.UNKNOWN), 2)
                        native = self.reader.read(Image.open(RULES1 / fname))
                        assert native.board is not None
                        for r in range(st.board.rows):
                            for c in range(st.board.cols):
                                cur = st.board.cell(r, c)
                                ref = native.board.cell(r, c)
                                if cur.state == CellState.CLUE:
                                    self.assertEqual(cur.cell_rule, ref.cell_rule)
                                    self.assertEqual(cur.clue_value, ref.clue_value)
                                    self.assertEqual(cur.wall_lengths, ref.wall_lengths)
                    else:
                        self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                    self.assertEqual(st.board.count_state(CellState.FLAG), mines)

    def test_hash_prime_multi_rule_and_prime_subscripts(self) -> None:
        """Verify `[#']` parser recognizes single, prime (`X'`, `W'`, `E'`), `K`, and multi-rule (`MX`, `LX'`, `MK`) cell subscripts."""
        from PIL import ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank
        from mv_solver.vision.hud import _normalize_rule_token

        self.assertEqual(_normalize_rule_token("#'"), "#")
        self.assertEqual(_normalize_rule_token("#."), "#")

        bank = get_glyph_bank()
        sub_map = {t.char: t for t in bank.hash_subscripts}
        dig_map = {t.char: t for t in bank.board}

        def render_tmpl(tmpl, w: int, h: int) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def paste_gray(dst: Image.Image, src: Image.Image, gx: int, gy: int) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        dst.putpixel((gx + px, gy + py), (v, v, v))

        cell_sz = 100
        rows, cols = 3, 4
        im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        ox, oy = 20, 20
        xs = [ox + c * cell_sz for c in range(cols + 1)]
        ys = [oy + r * cell_sz for r in range(rows + 1)]
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 1:
                    draw.rectangle([xs[c], ys[r], xs[c + 1], ys[r + 1]], fill=(76, 76, 76))
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        def draw_hash_cell(r: int, c: int, digit: str, sub_tokens: list[str]) -> None:
            x0, y0 = xs[c], ys[r]
            # Main digit in upper-center (y0+20..y0+72)
            dg = render_tmpl(dig_map[digit], 34, 48)
            paste_gray(im, dg, x0 + 30, y0 + 22)
            # Subscript tokens right-aligned at bottom (y0+75..y0+94)
            sub_h = 19
            # Compute right-to-left positions
            widths = [
                7 if tok == "'" else max(14, int(round(sub_h * sub_map[tok].aspect)))
                for tok in sub_tokens
            ]
            gap = 3
            total_w = sum(widths) + gap * (len(widths) - 1)
            cur_x = x0 + cell_sz - 6 - total_w
            for tok, tw in zip(sub_tokens, widths):
                if tok == "'":
                    draw.line(
                        [(cur_x + tw // 2, y0 + 75), (cur_x + tw // 2, y0 + 83)],
                        fill=(255, 255, 255),
                        width=2,
                    )
                else:
                    sg = render_tmpl(sub_map[tok], tw, sub_h)
                    paste_gray(im, sg, cur_x, y0 + 75)
                cur_x += tw + gap

        cases = [
            (0, 0, "4", ["M", "X"], (RuleId.M, RuleId.X), "4_MX"),
            (0, 1, "3", ["K"], (RuleId.K,), "3_K"),
            (0, 2, "2", ["X", "'"], (RuleId.X_PRIME,), "2_X'"),
            (0, 3, "5", ["L", "X", "'"], (RuleId.L, RuleId.X_PRIME), "5_LX'"),
            (1, 0, "6", ["M", "K"], (RuleId.M, RuleId.K), "6_MK"),
            (1, 1, "2", ["N", "X"], (RuleId.N, RuleId.X), "2_NX"),
            (1, 2, "3", ["L", "W", "'"], (RuleId.L, RuleId.W_PRIME), "3_LW'"),
            (1, 3, "1", ["L", "M", "X"], (RuleId.L, RuleId.M, RuleId.X), "1_LMX"),
            (2, 0, "2", ["M", "N"], (RuleId.M, RuleId.N), "2_MN"),
            (2, 1, "1", ["L", "M"], (RuleId.L, RuleId.M), "1_LM"),
            (2, 2, "3", ["M", "N", "X"], (RuleId.M, RuleId.N, RuleId.X), "3_MNX"),
            (2, 3, "4", ["L", "M", "N"], (RuleId.L, RuleId.M, RuleId.N), "4_LMN"),
        ]
        for r, c, d, toks, _exp_rules, _exp_txt in cases:
            draw_hash_cell(r, c, d, toks)

        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(im, grid, has_coloring=True, rules=[RuleId.HASH])
        self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
        for r, c, d, _toks, exp_rules, exp_txt in cases:
            cell = board.cell(r, c)
            self.assertEqual(cell.clue_value, int(d), f"Cell ({r},{c}) value mismatch")
            self.assertEqual(cell.effective_cell_rules, exp_rules, f"Cell ({r},{c}) rules mismatch")
            self.assertEqual(cell.raw_text, exp_txt)

    def test_mv1_combination_tag_parsing(self) -> None:
        from mv_solver.vision.hud import _extract_hud_line_rule, _extract_rules

        combos = [
            ("CD", [RuleId.C, RuleId.D]),
            ("CQ", [RuleId.C, RuleId.Q]),
            ("CT", [RuleId.C, RuleId.T]),
            ("OQ", [RuleId.O, RuleId.Q]),
            ("OT", [RuleId.O, RuleId.T]),
            ("QT", [RuleId.Q, RuleId.T]),
            ("LM", [RuleId.L, RuleId.M]),
            ("MX", [RuleId.M, RuleId.X]),
            ("MN", [RuleId.M, RuleId.N]),
            ("NX", [RuleId.N, RuleId.X]),
            ("UW", [RuleId.U, RuleId.W]),
        ]
        for code, expected in combos:
            with self.subTest(combo=code):
                r1: list[RuleId] = []
                _extract_rules(f"[{code[0]}][{code[1]}]5x5-10-123", r1)
                self.assertEqual(r1, expected)
                r2: list[RuleId] = []
                _extract_rules(f"[{code}]5x5-10-123", r2)
                self.assertEqual(r2, expected)
                r3: list[RuleId] = []
                _extract_hud_line_rule(f"[{code}] Combined", r3)
                self.assertEqual(r3, expected)

    def test_hash_wall_touching_w_subscript(self) -> None:
        """Regression for [#][@c]7x7-20-9068!: 2-row `[W]` digit touching `W` subscript."""
        from PIL import ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        sub_map = {t.char: t for t in bank.hash_subscripts}
        dig_map = {t.char: t for t in bank.board}

        def render_tmpl(tmpl, w: int, h: int) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def paste_gray(dst: Image.Image, src: Image.Image, gx: int, gy: int) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        cur = dst.getpixel((gx + px, gy + py))[0]
                        nv = max(cur, v)
                        dst.putpixel((gx + px, gy + py), (nv, nv, nv))

        for cell_sz in (100, 50):
            with self.subTest(cell_sz=cell_sz):
                rows, cols = 1, 3
                im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
                draw = ImageDraw.Draw(im)
                ox, oy = 20, 20
                xs = [ox + c * cell_sz for c in range(cols + 1)]
                ys = [oy + r * cell_sz for r in range(rows + 1)]
                for x in xs:
                    draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
                for y in ys:
                    draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

                # Render 2-row Wall clues where the bottom digit touches/overlaps W's left tip
                # (matching [#][@c]7x7-20-9068! cell (3, 5): `1 1` above `3` touching `W`).
                s = cell_sz / 100.0
                cases = [
                    (0, ("1", "1"), "3", (1, 1, 3)),
                    (1, ("1", "1"), "2", (1, 1, 2)),
                    (2, ("1", "2"), "2", (1, 2, 2)),
                ]
                for c, top_ds, bot_d, _exp in cases:
                    x0, y0 = xs[c], ys[0]
                    dw, dh = max(10, int(round(26 * s))), max(14, int(round(34 * s)))
                    paste_gray(im, render_tmpl(dig_map[top_ds[0]], dw, dh), x0 + int(round(18 * s)), y0 + int(round(14 * s)))
                    paste_gray(im, render_tmpl(dig_map[top_ds[1]], dw, dh), x0 + int(round(52 * s)), y0 + int(round(14 * s)))
                    # Place bottom digit from y=54%..88% and x=36%..66%, overlapping W at x=64%..96%, y=76%..97%
                    bw, bh = max(12, int(round(30 * s))), max(14, int(round(34 * s)))
                    paste_gray(im, render_tmpl(dig_map[bot_d], bw, bh), x0 + int(round(36 * s)), y0 + int(round(54 * s)))
                    sub_h = max(10, int(round(21 * s)))
                    sub_w = max(14, int(round(sub_h * sub_map["W"].aspect)))
                    paste_gray(im, render_tmpl(sub_map["W"], sub_w, sub_h), x0 + cell_sz - int(round(4 * s)) - sub_w, y0 + cell_sz - int(round(3 * s)) - sub_h)

                grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
                board = classify_board(im, grid, has_coloring=False, rules=[RuleId.HASH])
                self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
                for c, _top_ds, _bot_d, exp_wt in cases:
                    cell = board.cell(0, c)
                    self.assertEqual(cell.cell_rule, RuleId.W)
                    self.assertEqual(cell.wall_lengths, exp_wt)

    def test_hash_unannotated_four_segment_wall_1111(self) -> None:
        """Regression for [B][#][@c]7x7-21-11443!: unannotated `1 1 / 1 1` in `[#]` is `1 1 1 1_W`."""
        from PIL import ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        sub_map = {t.char: t for t in bank.hash_subscripts}
        dig_map = {t.char: t for t in bank.board}

        def render_tmpl(tmpl, w: int, h: int, scale: float = 1.0) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255 * scale)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def paste_gray(dst: Image.Image, src: Image.Image, gx: int, gy: int) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        cur = dst.getpixel((gx + px, gy + py))[0]
                        nv = max(cur, v)
                        dst.putpixel((gx + px, gy + py), (nv, nv, nv))

        for cell_sz in (100, 50):
            with self.subTest(cell_sz=cell_sz):
                rows, cols = 1, 5
                im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
                draw = ImageDraw.Draw(im)
                ox, oy = 20, 20
                xs = [ox + c * cell_sz for c in range(cols + 1)]
                ys = [oy + r * cell_sz for r in range(rows + 1)]
                for c in range(cols):
                    if c % 2 == 1:
                        draw.rectangle([xs[c], ys[0], xs[c + 1], ys[1]], fill=(76, 76, 76))
                for x in xs:
                    draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
                for y in ys:
                    draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

                s = cell_sz / 100.0
                dw, dh = max(8, int(round(20 * s))), max(14, int(round(36 * s)))

                # Col 0 (black bg, bright): unannotated 2x2 `1 1 / 1 1`
                # Col 1 (gray bg, bright): unannotated 2x2 `1 1 / 1 1` (matches (5,4) in screenshot)
                # Col 2 (black bg, dimmed): unannotated 2x2 `1 1 / 1 1`
                for c, brightness in ((0, 1.0), (1, 1.0), (2, 0.55)):
                    x0, y0 = xs[c], ys[0]
                    one = render_tmpl(dig_map["1"], dw, dh, scale=brightness)
                    paste_gray(im, one, x0 + int(round(22 * s)), y0 + int(round(12 * s)))
                    paste_gray(im, one, x0 + int(round(56 * s)), y0 + int(round(12 * s)))
                    paste_gray(im, one, x0 + int(round(22 * s)), y0 + int(round(54 * s)))
                    paste_gray(im, one, x0 + int(round(56 * s)), y0 + int(round(54 * s)))

                # Col 3 (gray bg, bright): control `11_M` must still parse as 11_M, not Wall
                x0, y0 = xs[3], ys[0]
                one_m = render_tmpl(dig_map["1"], dw, max(16, int(round(44 * s))), scale=1.0)
                paste_gray(im, one_m, x0 + int(round(22 * s)), y0 + int(round(20 * s)))
                paste_gray(im, one_m, x0 + int(round(52 * s)), y0 + int(round(20 * s)))
                sub_h = max(10, int(round(20 * s)))
                sub_w = max(12, int(round(sub_h * sub_map["M"].aspect)))
                paste_gray(
                    im,
                    render_tmpl(sub_map["M"], sub_w, sub_h),
                    x0 + cell_sz - int(round(5 * s)) - sub_w,
                    y0 + cell_sz - int(round(4 * s)) - sub_h,
                )

                # Col 4 (black bg, bright): control `1 1 / 1_W` must still parse as (1, 1, 1) W
                x0, y0 = xs[4], ys[0]
                one_w = render_tmpl(
                    dig_map["1"], dw, max(14, int(round(34 * s))), scale=1.0
                )
                paste_gray(im, one_w, x0 + int(round(22 * s)), y0 + int(round(12 * s)))
                paste_gray(im, one_w, x0 + int(round(56 * s)), y0 + int(round(12 * s)))
                paste_gray(im, one_w, x0 + int(round(38 * s)), y0 + int(round(54 * s)))
                sub_w_h = max(10, int(round(21 * s)))
                sub_w_w = max(14, int(round(sub_w_h * sub_map["W"].aspect)))
                paste_gray(
                    im,
                    render_tmpl(sub_map["W"], sub_w_w, sub_w_h),
                    x0 + cell_sz - int(round(4 * s)) - sub_w_w,
                    y0 + cell_sz - int(round(3 * s)) - sub_w_h,
                )

                grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
                board = classify_board(im, grid, has_coloring=True, rules=[RuleId.HASH])
                self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
                for c in (0, 1, 2):
                    cell = board.cell(0, c)
                    self.assertEqual(cell.state, CellState.CLUE)
                    self.assertEqual(cell.cell_rule, RuleId.W)
                    self.assertEqual(cell.effective_cell_rules, (RuleId.W,))
                    self.assertEqual(cell.wall_lengths, (1, 1, 1, 1))
                    self.assertEqual(cell.raw_text, "1 1 1 1_W")
                ctrl_m = board.cell(0, 3)
                self.assertEqual(ctrl_m.state, CellState.CLUE)
                self.assertEqual(ctrl_m.cell_rule, RuleId.M)
                self.assertEqual(ctrl_m.clue_value, 11)
                self.assertEqual(ctrl_m.raw_text, "11_M")
                ctrl_w = board.cell(0, 4)
                self.assertEqual(ctrl_w.state, CellState.CLUE)
                self.assertEqual(ctrl_w.cell_rule, RuleId.W)
                self.assertEqual(ctrl_w.wall_lengths, (1, 1, 1))
                self.assertEqual(ctrl_w.raw_text, "1 1 1_W")

    def test_hash_w_prime_and_flush_right_w_unclipped(self) -> None:
        """Regression for [#'][@c]5x5-10-8130: standalone `W'` and flush-right `W` must both match unclipped `W`."""
        from PIL import ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        sub_map = {t.char: t for t in bank.hash_subscripts}
        dig_map = {t.char: t for t in bank.board}
        # Unclipped W template must preserve the full width/right arm (aspect ~1.57, not clipped ~1.43)
        self.assertGreaterEqual(sub_map["W"].aspect, 1.50)

        def render_tmpl(tmpl, w: int, h: int) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def paste_gray(dst: Image.Image, src: Image.Image, gx: int, gy: int) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        cur = dst.getpixel((gx + px, gy + py))[0]
                        nv = max(cur, v)
                        dst.putpixel((gx + px, gy + py), (nv, nv, nv))

        for cell_sz in (120, 50):
            with self.subTest(cell_sz=cell_sz):
                rows, cols = 1, 2
                im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
                draw = ImageDraw.Draw(im)
                ox, oy = 20, 20
                xs = [ox + c * cell_sz for c in range(cols + 1)]
                ys = [oy + r * cell_sz for r in range(rows + 1)]
                for x in xs:
                    draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
                for y in ys:
                    draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

                s = cell_sz / 100.0
                # Col 0: `2_W'` with prime mark flush near the right border (3px inset)
                x0, y0 = xs[0], ys[0]
                paste_gray(
                    im,
                    render_tmpl(dig_map["2"], max(14, int(round(36 * s))), max(18, int(round(46 * s)))),
                    x0 + int(round(28 * s)),
                    y0 + int(round(24 * s)),
                )
                sub_h = max(10, int(round(21 * s)))
                sub_w = max(15, int(round(sub_h * sub_map["W"].aspect)))
                prime_x = x0 + cell_sz - max(3, int(round(4 * s)))
                draw.line(
                    [(prime_x, y0 + cell_sz - int(round(3 * s)) - sub_h), (prime_x, y0 + cell_sz - int(round(3 * s)) - sub_h + max(4, int(round(7 * s))))],
                    fill=(255, 255, 255),
                    width=max(1, int(round(2 * s))),
                )
                paste_gray(
                    im,
                    render_tmpl(sub_map["W"], sub_w, sub_h),
                    prime_x - max(2, int(round(4 * s))) - sub_w,
                    y0 + cell_sz - int(round(3 * s)) - sub_h,
                )

                # Col 1: `1 1_W` with `W` flush near the right border (3px inset)
                x0, y0 = xs[1], ys[0]
                dw, dh = max(8, int(round(18 * s))), max(14, int(round(34 * s)))
                one = render_tmpl(dig_map["1"], dw, dh)
                paste_gray(im, one, x0 + int(round(20 * s)), y0 + int(round(26 * s)))
                paste_gray(im, one, x0 + int(round(48 * s)), y0 + int(round(26 * s)))
                paste_gray(
                    im,
                    render_tmpl(sub_map["W"], sub_w, sub_h),
                    x0 + cell_sz - max(3, int(round(3 * s))) - sub_w,
                    y0 + cell_sz - int(round(3 * s)) - sub_h,
                )

                grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
                board = classify_board(im, grid, has_coloring=False, rules=[RuleId.HASH])
                self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
                c0 = board.cell(0, 0)
                self.assertEqual(c0.state, CellState.CLUE)
                self.assertEqual(c0.clue_value, 2)
                self.assertEqual(c0.cell_rule, RuleId.W_PRIME)
                self.assertEqual(c0.raw_text, "2_W'")
                c1 = board.cell(0, 1)
                self.assertEqual(c1.state, CellState.CLUE)
                self.assertEqual(c1.wall_lengths, (1, 1))
                self.assertEqual(c1.cell_rule, RuleId.W)
                self.assertEqual(c1.raw_text, "1 1_W")

    def test_hash_unannotated_eyesight_prime_arrows(self) -> None:
        """Regression for [#'][@c]5x5-10-9619: unannotated `↕d` / `↔d` in `[#]`/`[#']`/`[+#]` are `[E']`."""
        from PIL import ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.board_detector import detect_grids, normalize_canvas
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank
        from mv_solver.vision.hud import _normalize_rule_token

        self.assertEqual(_normalize_rule_token("#-"), "#")
        self.assertEqual(_normalize_rule_token("2#-"), "2#")

        # Extract genuine `↕1`, `↕2`, `↔1`, `↔3` cell foreground masks from rules1/eprime-board.png
        ep_im = Image.open(RULES1 / "eprime-board.png").convert("RGB")
        ep_canvas, _, _ = normalize_canvas(ep_im)
        ep_grid = detect_grids(ep_canvas)[0]

        def extract_ep_fg(r: int, c: int) -> Image.Image:
            rect = ep_grid.cell_rect(r, c)
            pad = max(3, int(rect.w * 0.05))
            crop = ep_canvas.crop(
                (rect.x + pad, rect.y + pad, rect.x + rect.w - pad, rect.y + rect.h - pad)
            ).convert("L")
            raw = crop.tobytes()
            peak = max(raw) or 1
            norm = bytes(min(255, int(v * 255 / peak)) if v > 35 else 0 for v in raw)
            return Image.frombytes("L", crop.size, norm)

        ep_samples = {
            "V1": extract_ep_fg(2, 0),  # ↕1
            "V2": extract_ep_fg(0, 0),  # ↕2
            "H1": extract_ep_fg(0, 7),  # ↔1
            "H3": extract_ep_fg(5, 2),  # ↔3 (digit reaches bottom-right corner!)
        }

        bank = get_glyph_bank()
        sub_map = {t.char: t for t in bank.hash_subscripts}
        dig_map = {t.char: t for t in bank.board}

        def render_tmpl(tmpl, w: int, h: int, scale: float = 1.0) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255 * scale)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def paste_fg(dst: Image.Image, src: Image.Image, gx: int, gy: int, brightness: float = 1.0) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        bg = dst.getpixel((gx + px, gy + py))[0]
                        fg = bg + int(round((255 - bg) * (v / 255.0) * brightness))
                        fg = min(255, max(bg, fg))
                        dst.putpixel((gx + px, gy + py), (fg, fg, fg))

        for cell_sz in (100, 50):
            for rules in ([RuleId.HASH], [RuleId.D, RuleId.HASH]):
                with self.subTest(cell_sz=cell_sz, rules=rules):
                    rows, cols = 2, 5
                    im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
                    draw = ImageDraw.Draw(im)
                    ox, oy = 20, 20
                    xs = [ox + c * cell_sz for c in range(cols + 1)]
                    ys = [oy + r * cell_sz for r in range(rows + 1)]
                    for r in range(rows):
                        for c in range(cols):
                            if (r + c) % 2 == 1:
                                draw.rectangle([xs[c], ys[r], xs[c + 1], ys[r + 1]], fill=(76, 76, 76))
                    for x in xs:
                        draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
                    for y in ys:
                        draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

                    s = cell_sz / 100.0
                    inner_sz = max(10, int(round(cell_sz * 0.90)))
                    pad_i = (cell_sz - inner_sz) // 2

                    # Row 0: unannotated arrowed E' clues (bright & dimmed, colored & uncolored)
                    ep_placements = [
                        (0, 0, "V1", 1.0, 1, "V", "↕1_E'"),
                        (0, 1, "V1", 0.55, 1, "V", "↕1_E'"),  # gray bg + dimmed
                        (0, 2, "V2", 1.0, 2, "V", "↕2_E'"),
                        (0, 3, "H1", 0.55, 1, "H", "↔1_E'"),  # gray bg + dimmed
                        (0, 4, "H3", 1.0, 3, "H", "↔3_E'"),   # corner_px > threshold!
                    ]
                    for r, c, key, bright, _ev, _ed, _et in ep_placements:
                        fg_scaled = ep_samples[key].resize(
                            (inner_sz, inner_sz), Image.Resampling.LANCZOS
                        )
                        paste_fg(im, fg_scaled, xs[c] + pad_i, ys[r] + pad_i, brightness=bright)

                    # Row 1: controls that must NOT be misclassified as unannotated E'
                    # (1, 0): dimmed ↔3 on colored cell -> still E'
                    fg_h3_dim = ep_samples["H3"].resize((inner_sz, inner_sz), Image.Resampling.LANCZOS)
                    paste_fg(im, fg_h3_dim, xs[0] + pad_i, ys[1] + pad_i, brightness=0.55)

                    # (1, 1): annotated `0_E'`
                    x0, y0 = xs[1], ys[1]
                    paste_fg(
                        im,
                        render_tmpl(dig_map["0"], max(14, int(round(34 * s))), max(18, int(round(46 * s)))),
                        x0 + int(round(30 * s)),
                        y0 + int(round(22 * s)),
                    )
                    sub_h = max(10, int(round(19 * s)))
                    sub_w = max(10, int(round(sub_h * sub_map["E"].aspect)))
                    prime_x = x0 + cell_sz - max(3, int(round(5 * s)))
                    draw.line(
                        [
                            (prime_x, y0 + cell_sz - int(round(4 * s)) - sub_h),
                            (prime_x, y0 + cell_sz - int(round(4 * s)) - sub_h + max(4, int(round(7 * s)))),
                        ],
                        fill=(255, 255, 255),
                        width=max(1, int(round(2 * s))),
                    )
                    paste_fg(
                        im,
                        render_tmpl(sub_map["E"], sub_w, sub_h),
                        prime_x - max(2, int(round(4 * s))) - sub_w,
                        y0 + cell_sz - int(round(4 * s)) - sub_h,
                    )

                    # (1, 2): `12_M` (2-digit Multiple with narrow leading `1` — must not match `↕2`)
                    x0, y0 = xs[2], ys[1]
                    paste_fg(
                        im,
                        render_tmpl(dig_map["1"], max(8, int(round(18 * s))), max(16, int(round(42 * s)))),
                        x0 + int(round(18 * s)),
                        y0 + int(round(20 * s)),
                    )
                    paste_fg(
                        im,
                        render_tmpl(dig_map["2"], max(12, int(round(28 * s))), max(16, int(round(42 * s)))),
                        x0 + int(round(44 * s)),
                        y0 + int(round(20 * s)),
                    )
                    sub_mw = max(12, int(round(sub_h * sub_map["M"].aspect)))
                    paste_fg(
                        im,
                        render_tmpl(sub_map["M"], sub_mw, sub_h),
                        x0 + cell_sz - max(4, int(round(5 * s))) - sub_mw,
                        y0 + cell_sz - int(round(4 * s)) - sub_h,
                    )

                    # (1, 3): `1 2_W` (Wall)
                    x0, y0 = xs[3], ys[1]
                    paste_fg(
                        im,
                        render_tmpl(dig_map["1"], max(8, int(round(18 * s))), max(14, int(round(34 * s)))),
                        x0 + int(round(18 * s)),
                        y0 + int(round(24 * s)),
                    )
                    paste_fg(
                        im,
                        render_tmpl(dig_map["2"], max(12, int(round(26 * s))), max(14, int(round(34 * s)))),
                        x0 + int(round(46 * s)),
                        y0 + int(round(24 * s)),
                    )
                    sub_ww = max(14, int(round(sub_h * sub_map["W"].aspect)))
                    paste_fg(
                        im,
                        render_tmpl(sub_map["W"], sub_ww, sub_h),
                        x0 + cell_sz - max(3, int(round(4 * s))) - sub_ww,
                        y0 + cell_sz - int(round(3 * s)) - sub_h,
                    )

                    # (1, 4): `?` (hidden clue)
                    x0, y0 = xs[4], ys[1]
                    paste_fg(
                        im,
                        render_tmpl(dig_map["?"], max(12, int(round(30 * s))), max(18, int(round(48 * s)))),
                        x0 + int(round(34 * s)),
                        y0 + int(round(22 * s)),
                    )

                    grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
                    board = classify_board(im, grid, has_coloring=True, rules=rules)
                    self.assertEqual(board.count_state(CellState.UNKNOWN), 0)

                    for r, c, _key, _bright, exp_val, exp_dir, exp_txt in ep_placements:
                        cell = board.cell(r, c)
                        self.assertEqual(cell.state, CellState.CLUE)
                        self.assertEqual(cell.cell_rule, RuleId.E_PRIME)
                        self.assertEqual(cell.effective_cell_rules, (RuleId.E_PRIME,))
                        self.assertEqual(cell.clue_value, exp_val)
                        self.assertEqual(cell.clue_dir, exp_dir)
                        self.assertEqual(cell.raw_text, exp_txt)

                    c10 = board.cell(1, 0)
                    self.assertEqual((c10.state, c10.cell_rule, c10.clue_value, c10.clue_dir), (CellState.CLUE, RuleId.E_PRIME, 3, "H"))
                    c11 = board.cell(1, 1)
                    self.assertEqual((c11.state, c11.cell_rule, c11.clue_value, c11.clue_dir), (CellState.CLUE, RuleId.E_PRIME, 0, None))
                    c12 = board.cell(1, 2)
                    self.assertEqual((c12.state, c12.cell_rule, c12.clue_value), (CellState.CLUE, RuleId.M, 12))
                    c13 = board.cell(1, 3)
                    self.assertEqual((c13.state, c13.cell_rule, c13.wall_lengths), (CellState.CLUE, RuleId.W, (1, 2)))
                    c14 = board.cell(1, 4)
                    self.assertEqual(c14.state, CellState.HIDDEN_CLUE)

    def test_hash_prime_w_prime_under_main_digit_bar(self) -> None:
        """Regression for [#'][@c]6x6-14-7522!: `2` bottom bar extending to ~0.77h directly above `W'`."""
        from PIL import ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        sub_map = {t.char: t for t in bank.hash_subscripts}
        dig_map = {t.char: t for t in bank.board}

        def render_tmpl(tmpl, w: int, h: int) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def paste_gray(dst: Image.Image, src: Image.Image, gx: int, gy: int) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        cur = dst.getpixel((gx + px, gy + py))[0]
                        nv = max(cur, v)
                        dst.putpixel((gx + px, gy + py), (nv, nv, nv))

        for cell_sz in (100, 50):
            with self.subTest(cell_sz=cell_sz):
                rows, cols = 1, 2
                im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
                draw = ImageDraw.Draw(im)
                ox, oy = 20, 20
                xs = [ox + c * cell_sz for c in range(cols + 1)]
                ys = [oy + r * cell_sz for r in range(rows + 1)]
                draw.rectangle([xs[0], ys[0], xs[1], ys[1]], fill=(76, 76, 76))
                for x in xs:
                    draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
                for y in ys:
                    draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

                s = cell_sz / 100.0
                for c, d_ch in ((0, "2"), (1, "3")):
                    x0, y0 = xs[c], ys[0]
                    # Main digit whose bottom bar sits at y = 0.72..0.775 * cell_sz, overlapping W' horizontally
                    dw = max(16, int(round(44 * s)))
                    dh = max(24, int(round(56 * s)))
                    paste_gray(im, render_tmpl(dig_map[d_ch], dw, dh), x0 + int(round(26 * s)), y0 + int(round(21 * s)))
                    # Subscript W' sitting directly underneath at y = 0.78..0.96 * cell_sz
                    sub_h = max(9, int(round(19 * s)))
                    sub_w = max(13, int(round(sub_h * sub_map["W"].aspect)))
                    prime_w = max(2, int(round(4 * s)))
                    gap = max(2, int(round(3 * s)))
                    wx = x0 + cell_sz - max(3, int(round(4 * s))) - prime_w - gap - sub_w
                    wy = y0 + cell_sz - max(3, int(round(4 * s))) - sub_h
                    paste_gray(im, render_tmpl(sub_map["W"], sub_w, sub_h), wx, wy)
                    px_mid = wx + sub_w + gap + prime_w // 2
                    draw.line(
                        [(px_mid, wy - max(1, int(round(2 * s)))), (px_mid, wy + max(3, int(round(7 * s))))],
                        fill=(255, 255, 255),
                        width=max(1, int(round(2 * s))),
                    )

                grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
                board = classify_board(im, grid, has_coloring=True, rules=[RuleId.HASH])
                self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
                for c, d_ch in ((0, "2"), (1, "3")):
                    cell = board.cell(0, c)
                    self.assertEqual(cell.state, CellState.CLUE)
                    self.assertEqual(cell.cell_rule, RuleId.W_PRIME)
                    self.assertEqual(cell.clue_value, int(d_ch))
                    self.assertEqual(cell.raw_text, f"{d_ch}_W'")


if __name__ == "__main__":
    unittest.main()
