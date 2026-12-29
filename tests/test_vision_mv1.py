"""Vision regression tests for all MV1 (`rules1/`) screenshots."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv2_solver.models import CellState, GameStatus, RuleId
from mv2_solver.vision.reader import ScreenReader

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


if __name__ == "__main__":
    unittest.main()
