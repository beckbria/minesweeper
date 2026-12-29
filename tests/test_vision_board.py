"""Board grid detection and exact cell-by-cell classification tests."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv2_solver.models import CellState
from mv2_solver.vision.reader import ScreenReader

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


if __name__ == "__main__":
    unittest.main()
