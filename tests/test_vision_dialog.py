"""Dialog and solved-state detection tests across native and rescaled resolutions."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv2_solver.models import DialogKind, GameStatus
from mv2_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


class TestVisionDialog(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = ScreenReader()

    def test_failure_dialog_native_and_rescaled(self) -> None:
        base = Image.open(RULES2 / "failure.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.FAILURE)
                self.assertEqual(st.dialog.kind, DialogKind.FAILURE)
                self.assertIn("Undo", st.dialog.buttons)
                self.assertIn("Restart", st.dialog.buttons)

    def test_perfect_clear_dialog_native_and_rescaled(self) -> None:
        base = Image.open(RULES2 / "perfectclear.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080), (3840, 2160)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.PERFECT_CLEAR)
                self.assertEqual(st.dialog.kind, DialogKind.PERFECT_CLEAR)
                self.assertIn("Next Level", st.dialog.buttons)
                self.assertIn("Restart", st.dialog.buttons)
                self.assertIn("Back", st.dialog.buttons)
                nxt = st.dialog.buttons["Next Level"]
                rst = st.dialog.buttons["Restart"]
                bck = st.dialog.buttons["Back"]
                self.assertLessEqual(abs(nxt.y - rst.y), 2)
                self.assertLessEqual(abs(nxt.h - rst.h), 2)
                self.assertLessEqual(abs(nxt.h - bck.h), 2)
                self.assertGreater(nxt.h, im.size[1] * 0.04)

    def test_solved_boards(self) -> None:
        for fname in ["plus-board.png", "plus-board2.png", "2b-board.png", "2l-board.png", "2t-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertEqual(st.status, GameStatus.SOLVED)
                self.assertEqual(st.dialog.kind, DialogKind.NONE)

    def test_playing_boards(self) -> None:
        for fname in ["2g-board.png", "v-board.png", "2a-board.png", "2c-board.png", "2d-board.png", "2f-board.png", "2h-board.png", "2m-board.png", "2s-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertEqual(st.status, GameStatus.PLAYING)
                self.assertEqual(st.dialog.kind, DialogKind.NONE)


if __name__ == "__main__":
    unittest.main()
