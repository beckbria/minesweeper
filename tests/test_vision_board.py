"""Board grid detection and exact cell-by-cell classification tests."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv_solver.models import CellState
from mv_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"

# Ground-truth board layouts: '.' = UNREVEALED, 'F' = FLAG, '?' = HIDDEN_CLUE, '0'-'8' = CLUE
EXPECTED_BOARDS: dict[str, list[str]] = {
    "2g-board.png": [
        ".....",
        ".....",
        "....?",
        ".....",
        "..1..",
    ],
    "v-board.png": [
        "..3?.",
        ".....",
        "....3",
        "3....",
        ".21.1",
    ],
    "2a-board.png": [
        "..6.6",
        "...6.",
        "3....",
        ".....",
        ".....",
    ],
    "2b-board.png": [
        "2FF?2",
        "F??FF",
        "2224?",
        "F??FF",
        "?FF3?",
    ],
    "2c-board.png": [
        ".....",
        ".....",
        "3....",
        ".?3..",
        "..F3.",
    ],
    "2d-board.png": [
        "....0",
        ".....",
        "3..2.",
        "...1.",
        ".4...",
    ],
    "2f-board.png": [
        "...?.",
        "....3",
        "..2..",
        "1.3.?",
        "1....",
    ],
    "2h-board.png": [
        ".....",
        "...4.",
        ".....",
        "....2",
        ".....",
    ],
    "2m-board.png": [
        "0?.?.",
        ".....",
        ".....",
        ".....",
        "....2",
    ],
    "2s-board.png": [
        "...?.",
        ".....",
        "1....",
        ".....",
        "...3.",
    ],
    "2t-board.png": [
        "F?F3F",
        "F?3F?",
        "2F?3F",
        "3?F??",
        "FF?FF",
    ],
    "2xprime-board.png": [
        "?.3.0",
        ".....",
        "..12.",
        ".3...",
        "?..20",
    ],
    "2i-board.png": [
        ".....",
        "...33",
        "...1.",
        "?...1",
        "...2.",
    ],
    "2dprime-board.png": [
        ".2...",
        "....1",
        "...?.",
        ".....",
        "11...",
    ],
    "2z-board.png": [
        "...1.",
        ".?...",
        ".....",
        ".....",
        "?.?..",
    ],
    "2gprime-board.png": [
        ".....",
        ".....",
        "4....",
        "....1",
        ".....",
    ],
    "2sprime-board.png": [
        "..3..",
        "...?.",
        "..3.3",
        ".....",
        "0....",
    ],
    "2bprime-board.png": [
        ".....",
        ".....",
        ".....",
        ".....",
        "..1..",
    ],
    "2u-board.png": [
        ".....",
        "...41",
        ".3..1",
        "....1",
        ".....",
    ],
    "2lprime-board.png": [
        ".....",
        "?..6.",
        ".....",
        "...1.",
        "20.?.",
    ],
}


def _board_to_compact(board) -> list[str]:
    rows: list[str] = []
    for r in range(board.rows):
        s = []
        for c in range(board.cols):
            cell = board.cell(r, c)
            if cell.state == CellState.UNREVEALED:
                s.append(".")
            elif cell.state == CellState.FLAG:
                s.append("F")
            elif cell.state == CellState.HIDDEN_CLUE:
                s.append("?")
            elif cell.state == CellState.CLUE and cell.clue_value is not None:
                s.append(str(cell.clue_value))
            else:
                s.append(f"[{cell.raw_text}]")
        rows.append("".join(s))
    return rows


class TestVisionBoard(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = ScreenReader()

    def test_single_boards_exact_cells(self) -> None:
        for fname, expected_rows in EXPECTED_BOARDS.items():
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertIsNotNone(st.board)
                self.assertEqual(st.board.rows, len(expected_rows))
                self.assertEqual(st.board.cols, len(expected_rows[0]))
                self.assertEqual(_board_to_compact(st.board), expected_rows)

    def test_2f_checkerboard_coloring(self) -> None:
        st = self.reader.read(Image.open(RULES2 / "2f-board.png"))
        self.assertIsNotNone(st.board)
        self.assertTrue(st.board.is_checkerboard)
        for r in range(5):
            for c in range(5):
                # In 2f-board.png, (0,1) is colored gray, (0,0) is black
                expected_colored = (r + c) % 2 == 1
                self.assertEqual(st.board.cell(r, c).colored, expected_colored, f"at ({r},{c})")

    def test_2h_title_bar_offset(self) -> None:
        st = self.reader.read(Image.open(RULES2 / "2h-board.png"))
        self.assertGreater(st.canvas_offset[1], 15)
        self.assertIsNotNone(st.board)
        self.assertIsNotNone(st.board.geometry)
        # Verify cell (1,3) center is shifted into original screenshot coords and lands on white '4'
        cx, cy = st.board.geometry.cell_center(1, 3)
        im = Image.open(RULES2 / "2h-board.png").convert("L")
        patch = im.crop((cx - 25, cy - 25, cx + 25, cy + 25)).tobytes()
        self.assertGreater(max(patch), 240)

    def test_dual_board_detection(self) -> None:
        for fname in ["2e-board.png", "2l-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertIsNotNone(st.board)
                self.assertIsNotNone(st.secondary_board)
                self.assertEqual((st.board.rows, st.board.cols), (6, 6))
                self.assertEqual((st.secondary_board.rows, st.secondary_board.cols), (6, 6))

    def test_multiresolution_boards(self) -> None:
        for fname in ["2g-board.png", "v-board.png"]:
            expected_rows = EXPECTED_BOARDS[fname]
            base = Image.open(RULES2 / fname).convert("RGB")
            for sz in [(1280, 720), (1920, 1080)]:
                with self.subTest(file=fname, size=sz):
                    scaled = base.resize(sz, Image.Resampling.LANCZOS)
                    st = self.reader.read(scaled)
                    self.assertIsNotNone(st.board)
                    self.assertEqual(_board_to_compact(st.board), expected_rows)

    def test_2x_and_plus_board2_exact_pairs_and_coloring(self) -> None:
        expected_2x_pairs = {
            (0, 1): (2, 2),
            (2, 3): (1, 3),
            (4, 0): (0, 0),
        }
        expected_p2_pairs = {
            (0, 3): (0, 1),
            (2, 0): (1, 1),
            (2, 5): (1, 2),
            (3, 1): (1, 1),
            (3, 2): (1, 1),
            (3, 3): (0, 2),
            (3, 5): (0, 1),
            (4, 0): (1, 1),
            (4, 3): (1, 1),
            (4, 5): (0, 0),
            (5, 4): (0, 1),
            (5, 5): (0, 0),
        }
        for fname, exp_pairs in [
            ("2x-board.png", expected_2x_pairs),
            ("plus-board2.png", expected_p2_pairs),
        ]:
            base = Image.open(RULES2 / fname).convert("RGB")
            for sz in [None, (1280, 720), (1920, 1080)]:
                im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(file=fname, size=sz or base.size):
                    st = self.reader.read(im)
                    self.assertIsNotNone(st.board)
                    self.assertTrue(st.board.is_checkerboard)
                    self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                    for r in range(st.board.rows):
                        for c in range(st.board.cols):
                            cell = st.board.cell(r, c)
                            self.assertEqual(cell.colored, (r + c) % 2 == 1, f"({r},{c})")
                            if (r, c) in exp_pairs:
                                self.assertEqual(cell.state, CellState.CLUE, f"({r},{c})")
                                self.assertEqual(cell.clue_pair, exp_pairs[(r, c)], f"({r},{c})")
                            else:
                                self.assertIsNone(cell.clue_pair, f"({r},{c})")

    def test_2p_and_plus_board_exact_radicals(self) -> None:
        expected_2p = {
            (0, 0): (5, "√5"),
            (3, 4): (10, "√10"),
        }
        expected_plus = {
            (0, 4): (20, "2√5"),
            (1, 3): (2, "√2"),
            (1, 4): (8, "2√2"),
            (2, 0): (2, "√2"),
            (3, 0): (8, "2√2"),
        }
        for fname, exp_rad in [("2p-board.png", expected_2p), ("plus-board.png", expected_plus)]:
            base = Image.open(RULES2 / fname).convert("RGB")
            for sz in [None, (1280, 720), (1920, 1080)]:
                im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(file=fname, size=sz or base.size):
                    st = self.reader.read(im)
                    self.assertIsNotNone(st.board)
                    self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                    for (r, c), (psq, txt) in exp_rad.items():
                        cell = st.board.cell(r, c)
                        self.assertEqual(cell.state, CellState.CLUE, f"({r},{c})")
                        self.assertEqual(cell.product_sq, psq, f"({r},{c})")
                        self.assertEqual(cell.raw_text, txt, f"({r},{c})")

    def test_2e_board_letters_and_secondary(self) -> None:
        exp_letters = {
            (0, 0): "F",
            (0, 1): "F",
            (0, 3): "D",
            (0, 4): "F",
            (1, 4): "C",
            (4, 5): "C",
            (5, 3): "E",
        }
        exp_sec_x = {(2, 0), (2, 2), (2, 4), (5, 0)}
        base = Image.open(RULES2 / "2e-board.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                st = self.reader.read(im)
                self.assertIsNotNone(st.board)
                self.assertIsNotNone(st.secondary_board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
                for r in range(6):
                    for c in range(6):
                        cell = st.board.cell(r, c)
                        if (r, c) in exp_letters:
                            self.assertEqual(cell.state, CellState.CLUE)
                            self.assertEqual(cell.clue_letter, exp_letters[(r, c)])
                        elif (r, c) == (5, 5):
                            self.assertEqual(cell.state, CellState.HIDDEN_CLUE)
                        else:
                            self.assertEqual(cell.state, CellState.UNREVEALED)
                        scell = st.secondary_board.cell(r, c)
                        if (r, c) in exp_sec_x:
                            self.assertEqual(scell.state, CellState.SECONDARY_REJECTED)
                        else:
                            self.assertEqual(scell.state, CellState.SECONDARY_UNDECIDED)

    def test_2l_board_clues_superscripts_and_secondary(self) -> None:
        exp_liars = {(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 4)}
        exp_clues = {
            (0, 0): 1, (0, 1): 2, (0, 2): 3,
            (1, 2): 2,
            (2, 3): 4, (2, 5): 3,
            (3, 0): 4, (3, 3): 3, (3, 4): 3,
            (4, 3): 4, (4, 5): 4,
            (5, 4): 4,
        }
        base = Image.open(RULES2 / "2l-board.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                st = self.reader.read(im)
                self.assertIsNotNone(st.board)
                self.assertIsNotNone(st.secondary_board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
                for r in range(6):
                    for c in range(6):
                        cell = st.board.cell(r, c)
                        if (r, c) in exp_clues:
                            self.assertEqual(cell.state, CellState.CLUE)
                            self.assertEqual(cell.clue_value, exp_clues[(r, c)])
                            self.assertEqual(cell.liar_marked, (r, c) in exp_liars)
                        scell = st.secondary_board.cell(r, c)
                        if (r, c) in exp_liars:
                            self.assertEqual(scell.state, CellState.SECONDARY_LOCKED)
                        else:
                            self.assertEqual(scell.state, CellState.SECONDARY_REJECTED)

    def test_2l_undecided_question_superscript_not_liar_marked(self) -> None:
        from PIL import ImageDraw

        from mv_solver.models import GridGeometry, RuleId
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        by_char = {t.char: t for t in bank.board}
        sz = bank.size

        def _render_tmpl(ch: str, target_h: int) -> Image.Image:
            t = by_char[ch]
            raw = bytes(max(0, min(255, int(round(v * 255)))) for v in t.norm_vec)
            im = Image.frombytes("L", (sz, sz), raw)
            target_w = max(2, int(round(t.aspect * target_h)))
            return im.resize((target_w, target_h), Image.Resampling.BILINEAR)

        def _render_plusminus(w: int, h: int) -> Image.Image:
            im = Image.new("L", (w, h), 0)
            draw = ImageDraw.Draw(im)
            stroke = max(1, h // 5)
            cx = w // 2
            # Vertical stem of '+'
            draw.rectangle((cx - stroke // 2, 0, cx + (stroke - 1) // 2, int(h * 0.65)), fill=255)
            # Horizontal bar of '+'
            my = int(h * 0.32)
            draw.rectangle((0, my - stroke // 2, w - 1, my + (stroke - 1) // 2), fill=255)
            # Bottom '-' bar
            draw.rectangle((0, h - stroke, w - 1, h - 1), fill=255)
            return im

        # Build a 1x9 strip testing digits 0..8 with '?' superscript vs '±' superscript vs plain
        for cell_sz in (46, 80, 110):
            with self.subTest(cell_sz=cell_sz):
                w = cell_sz * 9 + 20
                h = cell_sz * 3 + 20
                img = Image.new("RGB", (w, h), (0, 0, 0))
                x_lines = [10 + i * cell_sz for i in range(10)]
                y_lines = [10 + r * cell_sz for r in range(4)]
                grid = GridGeometry(rows=3, cols=9, x_lines=x_lines, y_lines=y_lines)

                digit_h = max(16, int(cell_sz * 0.50))
                q_h = max(10, int(digit_h * 0.55))
                pm_h = max(9, int(digit_h * 0.42))
                pm_w = max(8, int(pm_h * 0.85))
                q_glyph = _render_tmpl("?", q_h)
                pm_glyph = _render_plusminus(pm_w, pm_h)

                for c in range(9):
                    d_glyph = _render_tmpl(str(c), digit_h)
                    dw, dh = d_glyph.size
                    for r, sup_kind in ((0, "?"), (1, "±"), (2, "")):
                        rect = grid.cell_rect(r, c)
                        dx = rect.x + (rect.w - dw) // 2 - (4 if sup_kind else 0)
                        dy = rect.y + (rect.h - dh) // 2 + (3 if sup_kind else 0)
                        img.paste((255, 255, 255), (dx, dy), d_glyph)
                        if sup_kind == "?":
                            sx = min(rect.x + rect.w - q_glyph.size[0] - 4, dx + dw + max(3, cell_sz // 12))
                            sy = max(rect.y + 4, dy - q_h // 2)
                            img.paste((255, 255, 255), (sx, sy), q_glyph)
                        elif sup_kind == "±":
                            sx = min(rect.x + rect.w - pm_w - 4, dx + dw + max(3, cell_sz // 12))
                            sy = max(rect.y + 4, dy - pm_h // 2)
                            img.paste((255, 255, 255), (sx, sy), pm_glyph)

                board = classify_board(img, grid, has_coloring=False, rules=[RuleId.R2L])
                for c in range(9):
                    # Row 0: d? (undecided) must NOT be liar_marked
                    c_q = board.cell(0, c)
                    self.assertEqual(c_q.state, CellState.CLUE)
                    self.assertEqual(c_q.clue_value, c)
                    self.assertFalse(c_q.liar_marked, f"digit {c}? wrongly marked as liar")
                    self.assertEqual(c_q.raw_text, f"{c}?")
                    # Row 1: d± (confirmed liar) MUST be liar_marked
                    c_pm = board.cell(1, c)
                    self.assertEqual(c_pm.state, CellState.CLUE)
                    self.assertEqual(c_pm.clue_value, c)
                    self.assertTrue(c_pm.liar_marked, f"digit {c}± missed liar_marked")
                    self.assertEqual(c_pm.raw_text, f"{c}±")
                    # Row 2: plain d (confirmed truth-teller) must NOT be liar_marked
                    c_plain = board.cell(2, c)
                    self.assertEqual(c_plain.state, CellState.CLUE)
                    self.assertEqual(c_plain.clue_value, c)
                    self.assertFalse(c_plain.liar_marked)
                    self.assertEqual(c_plain.raw_text, str(c))

    def test_2e_encrypted_glyph_digits_and_letters(self) -> None:
        from mv_solver.models import RuleId
        from mv_solver.vision.board_detector import detect_grids, normalize_canvas
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank, recognize_board_encrypted_glyph

        bank = get_glyph_bank()
        sz = bank.size

        def _tmpl_image(t) -> Image.Image:
            raw = bytes(max(0, min(255, int(round(v * 255)))) for v in t.norm_vec)
            im = Image.frombytes("L", (sz, sz), raw)
            target_h = 40
            target_w = max(1, int(round(t.aspect * target_h)))
            return im.resize((target_w, target_h), Image.Resampling.BILINEAR)

        # Verify no collision between similar letter/digit pairs (including 'B' vs '8' and 'D' vs '0')
        for t in bank.board_letters:
            ch, sc = recognize_board_encrypted_glyph(_tmpl_image(t), max_letters=9)
            self.assertEqual(ch, t.char, f"letter {t.char} misread as {ch} ({sc:.3f})")
            self.assertGreater(sc, 0.80)
        for t in bank.board:
            if t.char.isdigit() and "0" <= t.char <= "8":
                ch, sc = recognize_board_encrypted_glyph(_tmpl_image(t), max_letters=9)
                self.assertEqual(ch, t.char, f"digit {t.char} misread as {ch} ({sc:.3f})")
                self.assertGreater(sc, 0.80)

        # Verify classify_board with RuleId.R2E decodes real digit clues from 2d-board.png
        # while still reading letter clues on 2e-board.png
        im_2d, _, _ = normalize_canvas(Image.open(RULES2 / "2d-board.png"))
        grid_2d, _ = detect_grids(im_2d)
        self.assertIsNotNone(grid_2d)
        board_2d = classify_board(im_2d, grid_2d, rules=[RuleId.R2E], max_letters=6)
        self.assertEqual(board_2d.count_state(CellState.UNKNOWN), 0)
        exp_2d_digits = {(0, 4): 0, (2, 0): 3, (2, 3): 2, (3, 3): 1, (4, 1): 4}
        for (r, c), val in exp_2d_digits.items():
            cell = board_2d.cell(r, c)
            self.assertEqual(cell.state, CellState.CLUE, f"({r},{c})")
            self.assertEqual(cell.clue_value, val, f"({r},{c})")
            self.assertIsNone(cell.clue_letter, f"({r},{c})")

        # Verify real mixed board (2e letters pasted alongside 2d digits) classifies cleanly
        im_2e, _, _ = normalize_canvas(Image.open(RULES2 / "2e-board.png").convert("RGB"))
        grid_2e, sec_2e = detect_grids(im_2e)
        self.assertIsNotNone(grid_2e)
        self.assertIsNotNone(sec_2e)
        mixed = im_2e.copy()
        rgb_2d = im_2d.convert("RGB")
        for (src_r, src_c), (dst_r, dst_c) in [((2, 0), (1, 1)), ((2, 3), (2, 2)), ((3, 3), (3, 3))]:
            sr = grid_2d.cell_rect(src_r, src_c)
            dr = grid_2e.cell_rect(dst_r, dst_c)
            pad = 6
            patch = rgb_2d.crop((sr.x + pad, sr.y + pad, sr.x + sr.w - pad, sr.y + sr.h - pad))
            patch = patch.resize((dr.w - 2 * pad, dr.h - 2 * pad), Image.Resampling.LANCZOS)
            mixed.paste(patch, (dr.x + pad, dr.y + pad))
        board_mixed = classify_board(mixed, grid_2e, rules=[RuleId.R2E], max_letters=sec_2e.cols)
        self.assertEqual(board_mixed.count_state(CellState.UNKNOWN), 0)
        for (r, c), val in [((1, 1), 3), ((2, 2), 2), ((3, 3), 1)]:
            cell = board_mixed.cell(r, c)
            self.assertEqual(cell.state, CellState.CLUE)
            self.assertEqual(cell.clue_value, val)
            self.assertIsNone(cell.clue_letter)
        for (r, c), lt in [((0, 0), "F"), ((0, 3), "D"), ((1, 4), "C"), ((5, 3), "E")]:
            cell = board_mixed.cell(r, c)
            self.assertEqual(cell.state, CellState.CLUE)
            self.assertEqual(cell.clue_letter, lt)
            self.assertIsNone(cell.clue_value)

    def test_new_mv2_boards_vision_details_multiresolution(self) -> None:
        # 2E' Self-Referential: letters + '?' + dim X=N unrevealed cells
        exp_2eprime_letters = {
            (1, 2): "A",
            (1, 4): "B",
            (2, 0): "E",
            (3, 0): "D",
            (3, 3): "E",
            (4, 3): "E",
        }
        exp_2eprime_hidden = {(0, 4), (1, 0), (3, 2)}
        base_2ep = Image.open(RULES2 / "2eprime-board.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080)]:
            im = base_2ep if sz is None else base_2ep.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(file="2eprime-board.png", size=sz or base_2ep.size):
                st = self.reader.read(im)
                self.assertIsNotNone(st.board)
                self.assertIsNone(st.secondary_board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.board.count_state(CellState.UNREVEALED), 16)
                for r in range(5):
                    for c in range(5):
                        cell = st.board.cell(r, c)
                        if (r, c) in exp_2eprime_letters:
                            self.assertEqual(cell.state, CellState.CLUE)
                            self.assertEqual(cell.clue_letter, exp_2eprime_letters[(r, c)])
                        elif (r, c) in exp_2eprime_hidden:
                            self.assertEqual(cell.state, CellState.HIDDEN_CLUE)
                        else:
                            self.assertEqual(cell.state, CellState.UNREVEALED)

        # 2I Incompleteness: 5x5 primary + 3x3 secondary with '7' in center (1, 1)
        base_2i = Image.open(RULES2 / "2i-board.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080)]:
            im = base_2i if sz is None else base_2i.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(file="2i-board.png", size=sz or base_2i.size):
                st = self.reader.read(im)
                self.assertIsNotNone(st.board)
                self.assertIsNotNone(st.secondary_board)
                self.assertEqual((st.secondary_board.rows, st.secondary_board.cols), (3, 3))
                self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
                for r in range(3):
                    for c in range(3):
                        scell = st.secondary_board.cell(r, c)
                        if (r, c) == (1, 1):
                            self.assertEqual(scell.state, CellState.CLUE)
                            self.assertEqual(scell.clue_value, 7)
                        else:
                            self.assertEqual(scell.state, CellState.SECONDARY_UNDECIDED)

        # Checkerboard coloring on 2X', 2Z, 2B'
        for fname in ["2xprime-board.png", "2z-board.png", "2bprime-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertIsNotNone(st.board)
                self.assertTrue(st.board.is_checkerboard)
                for r in range(5):
                    for c in range(5):
                        self.assertEqual(st.board.cell(r, c).colored, (r + c) % 2 == 1, f"({r},{c})")

    def test_2l_overlapping_upper_right_superscripts_2x_and_2a(self) -> None:
        """Detect '?' and '±' in the upper-right corner directly above the right digit in [2L][2X] and [2L][2A]."""
        from PIL import ImageDraw

        from mv_solver.models import GridGeometry, RuleId
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        by_char = {t.char: t for t in bank.board}
        bsz = bank.size

        def _render_tmpl(ch: str, target_w: int, target_h: int) -> Image.Image:
            t = by_char[ch]
            raw = bytes(max(0, min(255, int(round(v * 255)))) for v in t.norm_vec)
            g = Image.frombytes("L", (bsz, bsz), raw)
            return g.resize((target_w, target_h), Image.Resampling.BILINEAR)

        def _render_pm(w: int, h: int) -> Image.Image:
            g = Image.new("L", (w, h), 0)
            d = ImageDraw.Draw(g)
            st = max(1, h // 5)
            cx = w // 2
            d.rectangle((cx - st // 2, 0, cx + (st - 1) // 2, int(h * 0.62)), fill=255)
            my = int(h * 0.31)
            d.rectangle((0, my - st // 2, w - 1, my + (st - 1) // 2), fill=255)
            d.rectangle((0, h - st, w - 1, h - 1), fill=255)
            return g

        for cell_sz in (45, 70, 108):
            for bright in (255, 160):
                with self.subTest(cell_sz=cell_sz, bright=bright):
                    rows, cols = 3, 10
                    img = Image.new("RGB", (cols * cell_sz + 20, rows * cell_sz + 20), (0, 0, 0))
                    draw = ImageDraw.Draw(img)
                    xs = [10 + c * cell_sz for c in range(cols + 1)]
                    ys = [10 + r * cell_sz for r in range(rows + 1)]
                    for r in range(rows):
                        for c in range(cols):
                            bg = 76 if (r + c) % 2 == 1 else 0
                            draw.rectangle((xs[c], ys[r], xs[c + 1], ys[r + 1]), fill=(bg, bg, bg))
                    for x in xs:
                        draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
                    for y in ys:
                        draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

                    dw = max(10, int(cell_sz * 0.34))
                    dh = max(14, int(cell_sz * 0.36))
                    dy_off = int(cell_sz * 0.33)
                    dx1_off = int(cell_sz * 0.10)
                    dx2_off = int(cell_sz * 0.54)
                    q_w = max(6, int(cell_sz * 0.18))
                    q_h = max(10, int(cell_sz * 0.27))
                    pm_w = max(7, int(cell_sz * 0.18))
                    pm_h = max(8, int(cell_sz * 0.20))
                    q_g = _render_tmpl("?", q_w, q_h)
                    pm_g = _render_pm(pm_w, pm_h)
                    inset = max(3, int(cell_sz * 0.07))

                    for c in range(cols):
                        d1_ch = str((c + 1) % 6)
                        d2_ch = str(c)
                        g1 = _render_tmpl(d1_ch, dw, dh)
                        g2 = _render_tmpl(d2_ch, dw, dh)
                        for r, sup_kind in ((0, "?"), (1, "±"), (2, "")):
                            x0, y0 = xs[c], ys[r]
                            bg = 76 if (r + c) % 2 == 1 else 0

                            def _paste(glyph: Image.Image, gx: int, gy: int, bg_v: int = bg) -> None:
                                for py in range(glyph.size[1]):
                                    for px in range(glyph.size[0]):
                                        v = glyph.getpixel((px, py))
                                        if v > 30:
                                            val = bg_v + int((bright - bg_v) * v / 255)
                                            img.putpixel((gx + px, gy + py), (val, val, val))

                            _paste(g1, x0 + dx1_off, y0 + dy_off)
                            _paste(g2, x0 + dx2_off, y0 + dy_off)
                            if sup_kind == "?":
                                _paste(q_g, x0 + cell_sz - q_w - inset, y0 + inset)
                            elif sup_kind == "±":
                                _paste(pm_g, x0 + cell_sz - pm_w - inset, y0 + inset)

                    grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)

                    b_2x = classify_board(img, grid, has_coloring=True, rules=[RuleId.R2L, RuleId.R2X])
                    for c in range(cols):
                        d1_i, d2_i = (c + 1) % 6, c
                        for r, sup_kind in ((0, "?"), (1, "±"), (2, "")):
                            cell = b_2x.cell(r, c)
                            self.assertEqual(cell.state, CellState.CLUE, f"2X ({r},{c}) {d1_i}{d2_i}{sup_kind}")
                            self.assertEqual(cell.clue_pair, (d1_i, d2_i), f"2X ({r},{c}) raw={cell.raw_text}")
                            self.assertEqual(cell.liar_marked, sup_kind == "±", f"2X ({r},{c})")
                            self.assertEqual(cell.raw_text, f"{d1_i}{d2_i}{sup_kind}", f"2X ({r},{c})")

                    b_2a = classify_board(img, grid, has_coloring=False, rules=[RuleId.R2L, RuleId.R2A])
                    for c in range(cols):
                        d1_i, d2_i = (c + 1) % 6, c
                        if d1_i == 0:
                            continue
                        exp_val = d1_i * 10 + d2_i
                        for r, sup_kind in ((0, "?"), (1, "±"), (2, "")):
                            cell = b_2a.cell(r, c)
                            self.assertEqual(cell.state, CellState.CLUE, f"2A ({r},{c}) {exp_val}{sup_kind}")
                            self.assertEqual(cell.clue_value, exp_val, f"2A ({r},{c}) raw={cell.raw_text}")
                            self.assertEqual(cell.liar_marked, sup_kind == "±", f"2A ({r},{c})")
                            self.assertEqual(cell.raw_text, f"{exp_val}{sup_kind}", f"2A ({r},{c})")

    def test_checkerboard_coloring_snaps_hovered_outlier_cell(self) -> None:
        """Hover-highlighted cell on a [@c] checkerboard board must retain its true parity."""
        from PIL import ImageDraw

        from mv_solver.models import GridGeometry, RuleId
        from mv_solver.vision.cell_classifier import classify_board

        cell_sz = 60
        rows, cols = 8, 8
        im = Image.new("RGB", (cols * cell_sz + 20, rows * cell_sz + 20), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        xs = [10 + c * cell_sz for c in range(cols + 1)]
        ys = [10 + r * cell_sz for r in range(rows + 1)]
        for r in range(rows):
            for c in range(cols):
                bg = 76 if (r + c) % 2 == 1 else 0
                if (r, c) == (5, 0):
                    bg = 128  # simulated bright hover/click flash on a colored cell
                elif (r, c) == (2, 2):
                    bg = 52  # simulated dim hover highlight on an uncolored cell
                draw.rectangle((xs[c], ys[r], xs[c + 1], ys[r + 1]), fill=(bg, bg, bg))
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(im, grid, has_coloring=True, rules=[RuleId.R2X])
        self.assertTrue(board.is_checkerboard)
        for r in range(rows):
            for c in range(cols):
                self.assertEqual(board.cell(r, c).colored, (r + c) % 2 == 1, f"({r},{c})")

    def test_truncated_sqrt_and_encrypted_2p_vision(self) -> None:
        """Truncated '√' (left/top clipped at large font sizes) and [2E][2P] / [2E][2#] clues classify cleanly."""
        from PIL import ImageDraw

        from mv_solver.models import GridGeometry, RuleId
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import (
            get_glyph_bank,
            recognize_board_encrypted_glyph,
            recognize_board_glyph,
        )

        bank = get_glyph_bank()
        bsz = bank.size
        board_map = {t.char: t for t in bank.board}
        letter_map = {t.char: t for t in bank.board_letters}
        sub_map = {t.char: t for t in bank.hash_subscripts}

        def _render(t, w: int, h: int) -> Image.Image:
            raw = bytes(max(0, min(255, int(round(v * 255)))) for v in t.norm_vec)
            return Image.frombytes("L", (bsz, bsz), raw).resize((w, h), Image.Resampling.BILINEAR)

        # 1. Progressive left/top truncation of '√' still matches '√' with high confidence
        sqrt_full = _render(board_map["√"], 36, 44)
        for cut_l, cut_t in [(0.0, 0.0), (0.15, 0.0), (0.28, 0.0), (0.40, 0.0), (0.45, 0.0), (0.0, 0.15)]:
            crop = sqrt_full.crop((int(36 * cut_l), int(44 * cut_t), 36, 44))
            ch_b, sc_b = recognize_board_glyph(crop, allow_radical=True, allow_question=False)
            ch_e, sc_e = recognize_board_encrypted_glyph(
                crop, max_letters=7, allow_radical=True, allow_all_digits=True
            )
            self.assertEqual(ch_b, "√", f"board failed at cut=({cut_l},{cut_t}): {(ch_b, sc_b)}")
            self.assertGreater(sc_b, 0.75)
            self.assertEqual(ch_e, "√", f"enc failed at cut=({cut_l},{cut_t}): {(ch_e, sc_e)}")
            self.assertGreater(sc_e, 0.75)

        # Zero false positives across all digits 0..9 and letters A..H
        for ch_d in "0123456789":
            t = board_map[ch_d]
            im_d = _render(t, max(8, int(round(44 * t.aspect))), 44)
            pred, sc = recognize_board_encrypted_glyph(
                im_d, max_letters=8, allow_radical=True, allow_all_digits=True
            )
            self.assertEqual(pred, ch_d, f"digit {ch_d} misread as {pred} ({sc:.3f})")
        for ch_l in "ABCDEFGH":
            t = letter_map[ch_l]
            im_l = _render(t, max(8, int(round(44 * t.aspect))), 44)
            pred, sc = recognize_board_encrypted_glyph(
                im_l, max_letters=8, allow_radical=True, allow_all_digits=True
            )
            self.assertEqual(pred, ch_l, f"letter {ch_l} misread as {pred} ({sc:.3f})")

        # 2. End-to-end [2E][2#] board with truncated √G, √10, G√G, B√10, 2√G, 1_P, G_P
        rows, cols = 2, 4
        cell_sz = 100
        ox, oy = 20, 20
        im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
        draw = ImageDraw.Draw(im)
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

        def paste_gray(gx: int, gy: int, g: Image.Image) -> None:
            for py in range(g.size[1]):
                for px in range(g.size[0]):
                    v = g.getpixel((px, py))
                    if v > 35:
                        im.putpixel((gx + px, gy + py), (v, v, v))

        def draw_p_sub(r: int, c: int) -> None:
            t = sub_map["P"]
            h = 19
            w = max(12, int(round(h * t.aspect)))
            sg = _render(t, w, h)
            paste_gray(xs[c] + cell_sz - 4 - w, ys[r] + cell_sz - 4 - h, sg)

        # (0,0): √G_P with left-truncated '√' (35% clipped on left)
        sqrt_trunc = _render(board_map["√"], 36, 44).crop((13, 0, 36, 44))
        paste_gray(xs[0] + 5, ys[0] + 22, sqrt_trunc)
        paste_gray(xs[0] + 40, ys[0] + 24, _render(letter_map["G"], 42, 42))
        draw_p_sub(0, 0)

        # (0,1): 1_P (unencrypted integer)
        paste_gray(xs[1] + 40, ys[0] + 22, _render(board_map["1"], 18, 44))
        draw_p_sub(0, 1)

        # (0,2): G_P (encrypted single-letter integer)
        paste_gray(xs[2] + 30, ys[0] + 22, _render(letter_map["G"], 40, 44))
        draw_p_sub(0, 2)

        # (0,3): √10_P with left-truncated '√' (28% clipped on left)
        sqrt_t28 = _render(board_map["√"], 34, 40).crop((10, 0, 34, 40))
        paste_gray(xs[3] + 5, ys[0] + 24, sqrt_t28)
        paste_gray(xs[3] + 36, ys[0] + 26, _render(board_map["1"], 14, 38))
        paste_gray(xs[3] + 58, ys[0] + 26, _render(board_map["0"], 32, 38))
        draw_p_sub(0, 3)

        # (1,0): G√G_P
        paste_gray(xs[0] + 6, ys[1] + 28, _render(letter_map["G"], 26, 36))
        paste_gray(xs[0] + 36, ys[1] + 26, _render(board_map["√"], 26, 38))
        paste_gray(xs[0] + 66, ys[1] + 28, _render(letter_map["G"], 26, 36))
        draw_p_sub(1, 0)

        # (1,1): 2√G_P
        paste_gray(xs[1] + 6, ys[1] + 28, _render(board_map["2"], 24, 36))
        paste_gray(xs[1] + 36, ys[1] + 26, _render(board_map["√"], 26, 38))
        paste_gray(xs[1] + 66, ys[1] + 28, _render(letter_map["G"], 26, 36))
        draw_p_sub(1, 1)

        # (1,2): B√2_P
        paste_gray(xs[2] + 6, ys[1] + 28, _render(letter_map["B"], 24, 36))
        paste_gray(xs[2] + 36, ys[1] + 26, _render(board_map["√"], 26, 38))
        paste_gray(xs[2] + 66, ys[1] + 28, _render(board_map["2"], 24, 36))
        draw_p_sub(1, 2)

        # (1,3): √2_P (decoded radical, truncated left)
        paste_gray(xs[3] + 5, ys[1] + 22, sqrt_trunc)
        paste_gray(xs[3] + 42, ys[1] + 24, _render(board_map["2"], 34, 42))
        draw_p_sub(1, 3)

        # Use a 7x7 achievable set via a 7x7 geometry wrapper? Note 2x4 has achievable={1,2,4,5,8,9,10,16,20,25,...};
        # all of {1, 2, 4, 8, 9, 10, 20} are achievable on 2x4! Wait: on 2x4, max d^2 = 1^2 + 3^2 = 10,
        # so d1^2*d2^2 includes 1, 2, 4, 5, 8, 9, 10, 16, 20, 25, 40, ...
        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(
            im, grid, has_coloring=True, rules=[RuleId.R2E, RuleId.R2HASH], max_letters=7
        )
        self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
        self.assertEqual(board.cell(0, 0).product_tokens, ("1", "G"))
        self.assertIsNone(board.cell(0, 0).product_sq)
        self.assertEqual(board.cell(0, 0).cell_rule, RuleId.R2P)
        self.assertEqual(board.cell(0, 0).raw_text, "√G_2P")

        self.assertEqual(board.cell(0, 1).product_sq, 1)
        self.assertEqual(board.cell(0, 1).product_tokens, ("1", "1"))
        self.assertEqual(board.cell(0, 2).product_tokens, ("G", "1"))
        self.assertIsNone(board.cell(0, 2).product_sq)
        self.assertEqual(board.cell(0, 3).product_sq, 10)
        self.assertEqual(board.cell(0, 3).product_tokens, ("1", "10"))
        self.assertEqual(board.cell(1, 0).product_tokens, ("G", "G"))
        self.assertEqual(board.cell(1, 1).product_tokens, ("2", "G"))
        self.assertEqual(board.cell(1, 2).product_tokens, ("B", "2"))
        self.assertEqual(board.cell(1, 3).product_sq, 2)
        self.assertEqual(board.cell(1, 3).product_tokens, ("1", "2"))

        # Unsimplified radicals in [2E][2P] (e.g. √D with D=4 -> √4=2, √1=1, 2√4=4)
        from mv_solver.vision.cell_classifier import _achievable_product_squares, _parse_encrypted_2p_string

        ach5 = _achievable_product_squares(5, 5)
        self.assertEqual(_parse_encrypted_2p_string("√D", ach5, max_letters=5), (None, ("1", "D")))
        self.assertEqual(_parse_encrypted_2p_string("√4", ach5, max_letters=5), (4, ("1", "4")))
        self.assertEqual(_parse_encrypted_2p_string("√1", ach5, max_letters=5), (1, ("1", "1")))
        self.assertEqual(_parse_encrypted_2p_string("2√4", ach5, max_letters=5), (16, ("2", "4")))
        self.assertIsNone(_parse_encrypted_2p_string("2√1", ach5, max_letters=5))

    def test_new_variations_2ecaret_2lprime_2u_2el_multiresolution(self) -> None:
        reader = ScreenReader()
        sizes = [None, (1280, 720), (1920, 1080), (3840, 2160)]

        exp_2ecaret_pri = ["D.D..", "B....", "C...A", "D..A.", "C.B.."]
        exp_2ecaret_sec = [".X...", ".X..X", "...X.", "....X", "....X"]

        exp_2lprime_raw = [
            [".", ".", ".", ".", "."],
            ["?", ".", ".", "6?", "."],
            [".", ".", ".", ".", "."],
            [".", ".", ".", "1?", "."],
            ["2?", "0?", ".", "?", "."],
        ]
        exp_2lprime_sec = [".....", "X....", ".....", ".....", "...X."]

        exp_2u_sec = [".....", ".....", ".....", "....X", "....X"]

        exp_2el_raw = [
            [".", ".", "B", "A?", "."],
            [".", "A?", ".", "A", "."],
            ["A?", "?", "C?", ".", "."],
            ["?", ".", "C?", ".", "."],
            ["D?", "B?", ".", ".", "."],
        ]
        exp_2el_sec = [".X.X.", ".....", ".....", ".....", "....X"]
        exp_2el_tert = ["..X..", "...X.", ".X...", "X....", "....."]

        def sec_compact(b) -> list[str]:
            out = []
            for r in range(b.rows):
                row = []
                for c in range(b.cols):
                    st = b.cell(r, c).state
                    if st == CellState.SECONDARY_LOCKED:
                        row.append("O")
                    elif st == CellState.SECONDARY_REJECTED:
                        row.append("X")
                    elif st == CellState.SECONDARY_UNDECIDED:
                        row.append(".")
                    else:
                        row.append("!")
                out.append("".join(row))
            return out

        for sz in sizes:
            with self.subTest(file="2ecaret-board.png", size=sz):
                im = Image.open(RULES2 / "2ecaret-board.png").convert("RGB")
                if sz is not None:
                    im = im.resize(sz, Image.Resampling.LANCZOS)
                st = reader.read(im)
                self.assertIsNotNone(st.board)
                self.assertIsNotNone(st.secondary_board)
                self.assertIsNone(st.tertiary_board)
                assert st.board is not None and st.secondary_board is not None
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
                pri_let = [
                    "".join(
                        st.board.cell(r, c).clue_letter or "."
                        for c in range(5)
                    )
                    for r in range(5)
                ]
                self.assertEqual(pri_let, exp_2ecaret_pri)
                self.assertEqual(sec_compact(st.secondary_board), exp_2ecaret_sec)

            with self.subTest(file="2lprime-board.png", size=sz):
                im = Image.open(RULES2 / "2lprime-board.png").convert("RGB")
                if sz is not None:
                    im = im.resize(sz, Image.Resampling.LANCZOS)
                st = reader.read(im)
                assert st.board is not None and st.secondary_board is not None
                self.assertIsNone(st.tertiary_board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
                raw_grid = [
                    [
                        "."
                        if st.board.cell(r, c).state == CellState.UNREVEALED
                        else st.board.cell(r, c).raw_text
                        for c in range(5)
                    ]
                    for r in range(5)
                ]
                self.assertEqual(raw_grid, exp_2lprime_raw)
                self.assertEqual(sec_compact(st.secondary_board), exp_2lprime_sec)

            with self.subTest(file="2u-board.png", size=sz):
                im = Image.open(RULES2 / "2u-board.png").convert("RGB")
                if sz is not None:
                    im = im.resize(sz, Image.Resampling.LANCZOS)
                st = reader.read(im)
                assert st.board is not None and st.secondary_board is not None
                self.assertIsNone(st.tertiary_board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(_board_to_compact(st.board), EXPECTED_BOARDS["2u-board.png"])
                self.assertEqual(sec_compact(st.secondary_board), exp_2u_sec)

            with self.subTest(file="2el-board.png", size=sz):
                im = Image.open(RULES2 / "2el-board.png").convert("RGB")
                if sz is not None:
                    im = im.resize(sz, Image.Resampling.LANCZOS)
                st = reader.read(im)
                self.assertIsNotNone(st.board)
                self.assertIsNotNone(st.secondary_board)
                self.assertIsNotNone(st.tertiary_board)
                assert (
                    st.board is not None
                    and st.secondary_board is not None
                    and st.tertiary_board is not None
                )
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(st.tertiary_board.count_state(CellState.UNKNOWN), 0)
                raw_grid = [
                    [
                        "."
                        if st.board.cell(r, c).state == CellState.UNREVEALED
                        else st.board.cell(r, c).raw_text
                        for c in range(5)
                    ]
                    for r in range(5)
                ]
                self.assertEqual(raw_grid, exp_2el_raw)
                self.assertEqual(sec_compact(st.secondary_board), exp_2el_sec)
                self.assertEqual(sec_compact(st.tertiary_board), exp_2el_tert)

    def test_long_wrapped_hud_text_above_7x7_grid_does_not_break_detection(self) -> None:
        """Regression for [O][E']7x7-20-10437!: wrapped HUD text below y=0.18h must not be mistaken for a grid row."""
        from PIL import ImageDraw

        from mv_solver.models import RuleId
        from mv_solver.vision.board_detector import detect_all_grids
        from mv_solver.vision.hud import _extract_hud_line_rule, _normalize_rule_token

        # Simulate 1024x585 canvas with a 7x7 grid at y=[156..507] (step=50) and dense
        # wrapped HUD text at y=107..113 (46px above the top grid line, inside y_lo=0.18h).
        w, h = 1024, 585
        im = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(im)

        # Draw dense letter-like short strokes across x=[20..660], y=[107..113] (total white > 250px,
        # but max contiguous horizontal run <= 6px, just like wrapped [O][E'] HUD prose).
        for y in range(107, 114):
            for x in range(20, 660, 8):
                draw.line([(x, y), (x + 4, y)], fill=(255, 255, 255), width=1)

        xs = [338 + i * 50 for i in range(8)]
        ys = [156 + i * 50 for i in range(8)]
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        pri, sec, tert = detect_all_grids(im)
        self.assertIsNotNone(pri)
        assert pri is not None
        self.assertIsNone(sec)
        self.assertIsNone(tert)
        self.assertEqual((pri.rows, pri.cols), (7, 7))
        self.assertEqual(pri.y_lines[0], 156)
        self.assertEqual(pri.y_lines[-1], 506)

        # Also verify degraded MV1 [E'] OCR punctuation variants (`[E.]`, `(E.] Eyesight.:`)
        self.assertEqual(_normalize_rule_token("E."), "E'")
        self.assertEqual(_normalize_rule_token("E-"), "E'")
        parsed_rules: list[RuleId] = []
        _extract_hud_line_rule(
            "(E.] Eyesight.: the c.ue indicates the dinerence of non-mines it can see Vertica.ly and",
            parsed_rules,
        )
        self.assertEqual(parsed_rules, [RuleId.E_PRIME])

    def test_secondary_board_cipher_row_offset_detection(self) -> None:
        """Vision detects `cipher_row_offset` (`0` for `A=0..`, `1` for `A=1..`) from dim secondary labels."""
        from mv_solver.models import GridGeometry, RuleId
        from mv_solver.vision.cell_classifier import classify_secondary_board
        from mv_solver.vision.glyphs import get_glyph_bank

        # 1. Real MV2 screenshots (`A=0..`) report `cipher_row_offset == 0`
        for fname in ("2e-board.png", "2ecaret-board.png", "2el-board.png", "2u-board.png"):
            p = Path(__file__).resolve().parent.parent / "rules2" / fname
            if not p.exists():
                continue
            gs = ScreenReader().read(Image.open(p))
            self.assertIsNotNone(gs.secondary_board, fname)
            self.assertEqual(gs.secondary_board.cipher_row_offset, 0, fname)

        # 2. Synthetic 5x5 secondary board displaying `A=1..E=5` reports `cipher_row_offset == 1`
        bank = get_glyph_bank()
        bmap = {t.char: t for t in bank.hud}
        bmap.update({t.char: t for t in bank.board})
        cell_sz = 44
        im = Image.new("RGB", (5 * cell_sz + 1, 5 * cell_sz + 1), (0, 0, 0))
        x_lines = [c * cell_sz for c in range(6)]
        y_lines = [r * cell_sz for r in range(6)]
        grid = GridGeometry(rows=5, cols=5, x_lines=x_lines, y_lines=y_lines)

        def _paste_dim(ch: str, dst_x: int, dst_y: int, w: int, h: int) -> None:
            raw = bytes(
                min(255, max(0, int(round(v * 105)))) for v in bmap[ch].norm_vec
            )
            g_im = Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )
            im.paste(Image.merge("RGB", (g_im, g_im, g_im)), (dst_x, dst_y))

        for r in range(5):
            for c in range(5):
                x0, y0 = c * cell_sz, r * cell_sz
                # Dim letter, `=` bars, and 1-based digit `r + 1`
                _paste_dim(chr(ord("A") + c), x0 + 8, y0 + 16, 9, 11)
                for dx in range(6):
                    im.putpixel((x0 + 19 + dx, y0 + 19), (95, 95, 95))
                    im.putpixel((x0 + 19 + dx, y0 + 23), (95, 95, 95))
                _paste_dim(str(r + 1), x0 + 27, y0 + 16, 8, 11)

        sec_b = classify_secondary_board(im, grid, rules=[RuleId.E, RuleId.R2E])
        self.assertEqual(sec_b.cipher_row_offset, 1)

    def test_2p_square_free_validation_and_flush_border_radicals(self) -> None:
        """Regression for [2G][2P]7x7-16-508: reject unsimplified radicals (e.g. `3√16`) and read border-flush `3√10`/`6√2`."""
        from PIL import ImageDraw

        from mv_solver.models import CellState, GridGeometry, RuleId
        from mv_solver.vision.cell_classifier import (
            _achievable_product_squares,
            _parse_2p_string,
            _parse_encrypted_2p_string,
            classify_board,
        )
        from mv_solver.vision.glyphs import get_glyph_bank

        ach7 = _achievable_product_squares(7, 7)

        # Unsimplified / non-square-free radicands and non-canonical prefixes must be rejected
        for bad in ("3√16", "√4", "√8", "√9", "√12", "2√8", "3√12", "1√2", "0√2", "02", "2√05"):
            self.assertIsNone(_parse_2p_string(bad, ach7, allow_liar_offset=False), bad)
        for bad_liar in ("1+3√16", "3√16-1", "1+√8", "√12-1", "1+1√2"):
            self.assertIsNone(_parse_2p_string(bad_liar, ach7, allow_liar_offset=True), bad_liar)

        # Valid simplified square-free [2P] and [2L][2P] expressions must be accepted
        self.assertEqual(_parse_2p_string("3√10", ach7), (90, 0))
        self.assertEqual(_parse_2p_string("6√2", ach7), (72, 0))
        self.assertEqual(_parse_2p_string("√10", ach7), (10, 0))
        self.assertEqual(_parse_2p_string("1+3√10", ach7, allow_liar_offset=True), (90, 1))
        self.assertEqual(_parse_2p_string("3√10-1", ach7, allow_liar_offset=True), (90, -1))
        self.assertEqual(_parse_2p_string("0", ach7, allow_liar_offset=True), (0, 0))

        # [2E][2P]: unencrypted multi-digit radicands (>= max_letters) must be square-free,
        # while single-digit cipher-alphabet radicands (< max_letters) still allow √4
        self.assertIsNone(_parse_encrypted_2p_string("3√16", ach7, max_letters=7))
        self.assertEqual(_parse_encrypted_2p_string("3√10", ach7, max_letters=7), (90, ("3", "10")))
        self.assertEqual(_parse_encrypted_2p_string("√4", ach7, max_letters=7), (4, ("1", "4")))

        # Synthetic 7x7 board with narrow 44px cells and asymmetric borders matching 1024x586:
        # (0, 3) has `3√10` flush right up to the right border (0px margin), and (0, 4) has
        # `6√2` next to a 2px-wide left border.
        bank = get_glyph_bank()
        bmap = {t.char: t for t in bank.board}

        def _paste_glyph(dst: Image.Image, ch: str, x: int, y: int, w: int, h: int, lum: int = 250) -> None:
            raw = bytes(min(255, max(0, int(round(v * lum)))) for v in bmap[ch].norm_vec)
            g_im = Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )
            dst.paste(Image.merge("RGB", (g_im, g_im, g_im)), (x, y))

        xs = [20 + c * 44 for c in range(8)]
        ys = [20 + r * 44 for r in range(8)]
        im = Image.new("RGB", (xs[-1] + 20, ys[-1] + 20), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        # (0, 3): `3√10` spanning almost the entire interior right up to xs[4] - 1
        x3, y0 = xs[3], ys[0]
        _paste_glyph(im, "3", x3 + 2, y0 + 16, 8, 12)
        _paste_glyph(im, "√", x3 + 12, y0 + 15, 10, 13)
        _paste_glyph(im, "1", x3 + 24, y0 + 16, 5, 12)
        _paste_glyph(im, "0", x3 + 31, y0 + 16, 11, 12)

        # (0, 4): `6√2` next to a thicker 3px left border inside the cell
        x4 = xs[4]
        draw.line([(x4 + 1, ys[0]), (x4 + 1, ys[-1])], fill=(235, 235, 235), width=1)
        draw.line([(x4 + 2, ys[0]), (x4 + 2, ys[-1])], fill=(90, 90, 90), width=1)
        _paste_glyph(im, "6", x4 + 4, y0 + 14, 11, 16)
        _paste_glyph(im, "√", x4 + 17, y0 + 13, 11, 17)
        _paste_glyph(im, "2", x4 + 30, y0 + 14, 11, 16)

        # (1, 5): dimmed `√10`
        x5, y1 = xs[5], ys[1]
        _paste_glyph(im, "√", x5 + 3, y1 + 14, 11, 16, lum=145)
        _paste_glyph(im, "1", x5 + 16, y1 + 15, 7, 15, lum=145)
        _paste_glyph(im, "0", x5 + 26, y1 + 15, 12, 15, lum=145)

        grid = GridGeometry(rows=7, cols=7, x_lines=xs, y_lines=ys)
        board = classify_board(im, grid, has_coloring=False, rules=[RuleId.R2G, RuleId.R2P])
        self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
        self.assertEqual((board.cell(0, 3).product_sq, board.cell(0, 3).raw_text), (90, "3√10"))
        self.assertEqual((board.cell(0, 4).product_sq, board.cell(0, 4).raw_text), (72, "6√2"))
        self.assertEqual((board.cell(1, 5).product_sq, board.cell(1, 5).raw_text), (10, "√10"))
        self.assertTrue(board.cell(1, 5).dimmed)


if __name__ == "__main__":
    unittest.main()
