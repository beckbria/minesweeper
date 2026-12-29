"""Unit tests for MV1/MV2 window auto-detection, --game flag, and CLI errors."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr
from unittest import mock

from mv2_solver.cli import build_parser, main
from mv2_solver.win32.window import (
    MV1_CAPTION,
    MV2_CAPTION,
    Win32Error,
    _select_game_window,
)


class TestWindowSelection(unittest.TestCase):
    def test_auto_detect_single_mv1(self) -> None:
        cands = [(101, "Engine", MV1_CAPTION), (202, "Notepad", "Untitled")]
        self.assertEqual(_select_game_window(cands), (101, MV1_CAPTION))

    def test_auto_detect_single_mv2(self) -> None:
        cands = [(202, "Engine", MV2_CAPTION)]
        self.assertEqual(_select_game_window(cands), (202, MV2_CAPTION))

    def test_auto_detect_multiple_raises_error(self) -> None:
        cands = [
            (101, "Engine", MV1_CAPTION),
            (202, "Engine", MV2_CAPTION),
        ]
        with self.assertRaises(Win32Error) as ctx:
            _select_game_window(cands)
        msg = str(ctx.exception)
        self.assertIn(MV1_CAPTION, msg)
        self.assertIn(MV2_CAPTION, msg)
        self.assertIn("--game", msg)

    def test_explicit_game_1_and_2_when_both_open(self) -> None:
        cands = [
            (101, "Engine", MV1_CAPTION),
            (202, "Engine", MV2_CAPTION),
        ]
        self.assertEqual(_select_game_window(cands, game=1), (101, MV1_CAPTION))
        self.assertEqual(_select_game_window(cands, game=2), (202, MV2_CAPTION))

    def test_game_1_does_not_match_mv2_prefix_collision(self) -> None:
        cands = [(202, "Engine", MV2_CAPTION)]
        with self.assertRaises(Win32Error):
            _select_game_window(cands, game=1)

    def test_game_2_does_not_match_mv1(self) -> None:
        cands = [(101, "Engine", MV1_CAPTION)]
        with self.assertRaises(Win32Error):
            _select_game_window(cands, game=2)

    def test_no_matching_windows_raises(self) -> None:
        with self.assertRaises(Win32Error):
            _select_game_window([(1, "Other", MV1_CAPTION)])
        with self.assertRaises(Win32Error):
            _select_game_window([])

    def test_explicit_caption_override(self) -> None:
        cands = [
            (101, "Engine", MV1_CAPTION),
            (202, "Engine", MV2_CAPTION),
            (303, "Engine", "Custom Game"),
        ]
        self.assertEqual(_select_game_window(cands, caption="Custom Game"), (303, "Custom Game"))
        self.assertEqual(_select_game_window(cands, caption=MV1_CAPTION), (101, MV1_CAPTION))
        self.assertEqual(_select_game_window(cands, caption=MV2_CAPTION), (202, MV2_CAPTION))

    def test_invalid_game_number_raises(self) -> None:
        with self.assertRaises(Win32Error):
            _select_game_window([], game=3)


class TestCliGameSelection(unittest.TestCase):
    def test_parser_defaults_and_game_choices(self) -> None:
        p = build_parser()
        a_solve = p.parse_args(["solve"])
        self.assertIsNone(a_solve.game)
        self.assertIsNone(a_solve.caption)

        a_solve_1 = p.parse_args(["solve", "--game", "1"])
        self.assertEqual(a_solve_1.game, 1)

        a_cap_2 = p.parse_args(["capture", "out.png", "-g", "2"])
        self.assertEqual(a_cap_2.game, 2)

        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                p.parse_args(["solve", "--game", "1", "--caption", "Foo"])
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                p.parse_args(["capture", "out.png", "--game", "2", "--caption", "Foo"])

    def test_win32_error_exits_cleanly_with_code_2(self) -> None:
        buf = io.StringIO()
        with mock.patch(
            "mv2_solver.cli.Win32Backend",
            side_effect=Win32Error("Multiple Minesweeper Variants windows found"),
        ):
            with redirect_stderr(buf):
                rc = main(["solve"])
        self.assertEqual(rc, 2)
        self.assertIn("Multiple Minesweeper Variants windows found", buf.getvalue())

        buf2 = io.StringIO()
        with mock.patch(
            "mv2_solver.cli.Win32Backend",
            side_effect=Win32Error("Could not find game window"),
        ):
            with redirect_stderr(buf2):
                rc2 = main(["capture", "out.png", "--game", "1"])
        self.assertEqual(rc2, 2)
        self.assertIn("Could not find game window", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
