"""Unit tests for MV1/MV2 window auto-detection, --game flag, and CLI errors."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr
from unittest import mock

from mv2_solver.cli import build_parser, main
from mv2_solver.models import Rect
from mv2_solver.win32 import input_driver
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


class TestInputDriverClick(unittest.TestCase):
    def test_click_client_anchors_button_events_and_waits(self) -> None:
        move_flags = (
            input_driver.MOUSEEVENTF_MOVE
            | input_driver.MOUSEEVENTF_ABSOLUTE
            | input_driver.MOUSEEVENTF_VIRTUALDESK
        )
        for button, down_flag, up_flag in (
            ("left", input_driver.MOUSEEVENTF_LEFTDOWN, input_driver.MOUSEEVENTF_LEFTUP),
            ("right", input_driver.MOUSEEVENTF_RIGHTDOWN, input_driver.MOUSEEVENTF_RIGHTUP),
        ):
            with self.subTest(button=button):
                sent: list[tuple[int, int, int]] = []
                sleeps: list[float] = []

                def fake_to_abs(sx: int, sy: int) -> tuple[int, int]:
                    return (sx * 10, sy * 20)

                def fake_send(flags: int, abs_x: int = 0, abs_y: int = 0) -> None:
                    sent.append((flags, abs_x, abs_y))

                with (
                    mock.patch.object(input_driver, "IS_WINDOWS", True),
                    mock.patch.object(
                        input_driver,
                        "get_client_rect_screen",
                        return_value=Rect(100, 50, 1000, 500),
                    ),
                    mock.patch.object(input_driver, "_to_virtual_abs", side_effect=fake_to_abs),
                    mock.patch.object(input_driver, "_send_mouse", side_effect=fake_send),
                    mock.patch.object(input_driver.time, "sleep", side_effect=sleeps.append),
                ):
                    input_driver.click_client(1234, 200, 300, button=button)

                ax, ay = (100 + 200) * 10, (50 + 300) * 20
                px, py = (100 + 500) * 10, (50 + 60) * 20
                self.assertEqual(
                    sent,
                    [
                        (move_flags, ax, ay),
                        (move_flags | down_flag, ax, ay),
                        (move_flags | up_flag, ax, ay),
                        (move_flags, px, py),
                    ],
                )
                self.assertEqual(sleeps, [0.060, 0.040, 0.040])


if __name__ == "__main__":
    unittest.main()
