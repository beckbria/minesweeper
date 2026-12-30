"""Mocked end-to-end SolverController tests."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

from mv_solver.cli import build_parser
from mv_solver.controller import (
    FAILURE_REPORT_END,
    FAILURE_REPORT_START,
    SolverController,
    _prune_redundant_batch_moves,
)
from mv_solver.models import (
    Action,
    Board,
    Cell,
    CellState,
    DialogInfo,
    DialogKind,
    GameState,
    GameStatus,
    GridGeometry,
    HudInfo,
    Move,
    Rect,
    RuleId,
)

RULES2 = Path(__file__).resolve().parent.parent / "rules2"
UX = Path(__file__).resolve().parent.parent / "ux"


class _FakeBackend:
    """In-memory game simulator with distinct images per board state."""

    NEXT_LEVEL_RECT = Rect(350, 620, 120, 40)
    START_RECT = Rect(620, 620, 120, 40)
    OK_RECT = Rect(640, 560, 100, 40)
    TOP_NEXT_RECT = Rect(660, 40, 45, 45)

    def __init__(
        self,
        rows: int,
        cols: int,
        mines: set[tuple[int, int]],
        init_rev: set[tuple[int, int]],
        *,
        perfect_clears: int | None = 3,
        perfect_clears_target: int | None = 10,
        include_next_button: bool = True,
        solved_delay_frames: int = 0,
        start_on_perfect_clear: bool = False,
        start_on_rules_dialog: bool = False,
        include_start_button: bool = True,
        rules_dialog_stuck: bool = False,
        rule_combo_dialogs: int = 0,
        rule_combo_dialogs_per_puzzle: int = 0,
        include_ok_button: bool = True,
        rule_combo_stuck: bool = False,
        start_on_solved: bool = False,
        include_top_next_button: bool = True,
        solved_stuck: bool = False,
        abort_on_call: int | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.mines = mines
        self.init_rev = set(init_rev)
        self.revealed = set(init_rev)
        self.flagged: set[tuple[int, int]] = set()
        self.failed = False
        self.perfect_clears = perfect_clears
        self.perfect_clears_target = perfect_clears_target
        self.include_next_button = include_next_button
        self.solved_delay_frames = solved_delay_frames
        self._solved_frames_seen = 0
        self.on_perfect_clear_dialog = start_on_perfect_clear
        self.on_rules_start_dialog = start_on_rules_dialog
        self.include_start_button = include_start_button
        self.rules_dialog_stuck = rules_dialog_stuck
        self.rule_combo_dialogs_per_puzzle = rule_combo_dialogs_per_puzzle
        self.remaining_rule_combo_dialogs = max(rule_combo_dialogs, rule_combo_dialogs_per_puzzle)
        self.include_ok_button = include_ok_button
        self.rule_combo_stuck = rule_combo_stuck
        self.on_solved_board = start_on_solved
        self.include_top_next_button = include_top_next_button
        self.solved_stuck = solved_stuck
        self.abort_on_call = abort_on_call
        self._abort_calls = 0
        self.clicks: list[tuple[int, int, str]] = []
        self.next_level_clicks = 0
        self.start_clicks = 0
        self.ok_clicks = 0
        self.top_next_clicks = 0
        self.puzzle_index = 0
        self.geom = GridGeometry(
            rows=rows,
            cols=cols,
            x_lines=[100 + c * 100 for c in range(cols + 1)],
            y_lines=[100 + r * 100 for r in range(rows + 1)],
        )

    def _frame_key(self) -> int:
        return (
            hash(
                (
                    self.puzzle_index,
                    frozenset(self.revealed),
                    frozenset(self.flagged),
                    self.failed,
                    self.on_perfect_clear_dialog,
                    self.on_rules_start_dialog,
                    self.remaining_rule_combo_dialogs,
                    self.on_solved_board,
                    self._solved_frames_seen,
                )
            )
            & 0xFFFFFF
        )

    def capture(self) -> Image.Image:
        # Encode current state into a tiny RGB image so frame-diff detects changes
        key = self._frame_key()
        im = Image.new("RGB", (800, 700), (key & 0xFF, (key >> 8) & 0xFF, (key >> 16) & 0xFF))
        self._last_state = self.build_state()
        return im

    def build_state(self) -> GameState:
        if self.on_rules_start_dialog:
            buttons = {"Start": self.START_RECT} if self.include_start_button else {}
            return GameState(
                status=GameStatus.RULES_START,
                dialog=DialogInfo(
                    kind=DialogKind.RULES_START,
                    header_text="Rules (click for tutorials)",
                    buttons=buttons,
                ),
                hud=HudInfo(),
            )
        if self.remaining_rule_combo_dialogs > 0:
            buttons = {"OK": self.OK_RECT} if self.include_ok_button else {}
            return GameState(
                status=GameStatus.RULE_COMBO,
                dialog=DialogInfo(
                    kind=DialogKind.RULE_COMBO,
                    header_text=f"Rule Combo #{self.remaining_rule_combo_dialogs}",
                    buttons=buttons,
                ),
                hud=HudInfo(
                    rules=[RuleId.R2G],
                    total_mines=len(self.mines),
                    perfect_clears=self.perfect_clears,
                    perfect_clears_target=self.perfect_clears_target,
                ),
            )
        if self.on_solved_board:
            return GameState(
                status=GameStatus.SOLVED,
                dialog=DialogInfo(),
                hud=HudInfo(
                    rules=[RuleId.R2G],
                    total_mines=len(self.mines),
                    remaining_mines=0,
                    remaining_cells=0,
                    perfect_clears=self.perfect_clears,
                    perfect_clears_target=self.perfect_clears_target,
                ),
                next_button=self.TOP_NEXT_RECT if self.include_top_next_button else None,
            )
        if self.failed:
            return GameState(
                status=GameStatus.FAILURE,
                dialog=DialogInfo(kind=DialogKind.FAILURE, header_text="You clicked a mine!"),
                hud=HudInfo(
                    rules=[RuleId.R2G],
                    total_mines=len(self.mines),
                    perfect_clears=self.perfect_clears,
                    perfect_clears_target=self.perfect_clears_target,
                ),
            )
        if self.on_perfect_clear_dialog or len(self.revealed) + len(self.flagged) == self.rows * self.cols:
            if not self.on_perfect_clear_dialog and self._solved_frames_seen < self.solved_delay_frames:
                self._solved_frames_seen += 1
                return GameState(
                    status=GameStatus.SOLVED,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[RuleId.R2G],
                        total_mines=len(self.mines),
                        remaining_mines=0,
                        remaining_cells=0,
                        perfect_clears=self.perfect_clears,
                        perfect_clears_target=self.perfect_clears_target,
                    ),
                )
            if not self.on_perfect_clear_dialog:
                self.on_perfect_clear_dialog = True
                if self.perfect_clears is not None:
                    self.perfect_clears += 1
            buttons = {"Next Level": self.NEXT_LEVEL_RECT} if self.include_next_button else {}
            return GameState(
                status=GameStatus.PERFECT_CLEAR,
                dialog=DialogInfo(
                    kind=DialogKind.PERFECT_CLEAR,
                    header_text="Perfect clear!",
                    buttons=buttons,
                ),
                hud=HudInfo(
                    rules=[RuleId.R2G],
                    total_mines=len(self.mines),
                    remaining_mines=0,
                    remaining_cells=0,
                    perfect_clears=self.perfect_clears,
                    perfect_clears_target=self.perfect_clears_target,
                ),
            )
        cells = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                if (r, c) in self.flagged:
                    row.append(Cell(r, c, CellState.FLAG))
                elif (r, c) in self.revealed:
                    cnt = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and (r + dr, c + dc) in self.mines
                    )
                    row.append(Cell(r, c, CellState.CLUE, clue_value=cnt))
                else:
                    row.append(Cell(r, c, CellState.UNREVEALED))
            cells.append(row)
        hud = HudInfo(
            rules=[RuleId.R2G],
            total_mines=len(self.mines),
            remaining_mines=len(self.mines) - len(self.flagged),
            remaining_cells=self.rows * self.cols - len(self.revealed) - len(self.flagged),
            perfect_clears=self.perfect_clears,
            perfect_clears_target=self.perfect_clears_target,
        )
        return GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=hud,
            board=Board(self.rows, self.cols, cells, geometry=self.geom),
        )

    def click(self, x: int, y: int, button: str) -> None:
        self.clicks.append((x, y, button))
        if self.on_rules_start_dialog:
            r = self.START_RECT
            if button == "left" and r.x <= x <= r.x + r.w and r.y <= y <= r.y + r.h:
                self.start_clicks += 1
                if not self.rules_dialog_stuck:
                    self.on_rules_start_dialog = False
            return
        if self.remaining_rule_combo_dialogs > 0:
            r = self.OK_RECT
            if button == "left" and r.x <= x <= r.x + r.w and r.y <= y <= r.y + r.h:
                self.ok_clicks += 1
                if not self.rule_combo_stuck:
                    self.remaining_rule_combo_dialogs -= 1
            return
        if self.on_solved_board:
            r = self.TOP_NEXT_RECT
            if button == "left" and r.x <= x <= r.x + r.w and r.y <= y <= r.y + r.h:
                self.top_next_clicks += 1
                if not self.solved_stuck:
                    self.on_solved_board = False
                    self.puzzle_index += 1
                    self.revealed = set(self.init_rev)
                    self.flagged = set()
            return
        if self.on_perfect_clear_dialog:
            r = self.NEXT_LEVEL_RECT
            if button == "left" and r.x <= x <= r.x + r.w and r.y <= y <= r.y + r.h:
                self.next_level_clicks += 1
                self.puzzle_index += 1
                self.revealed = set(self.init_rev)
                self.flagged = set()
                self.on_perfect_clear_dialog = False
                self._solved_frames_seen = 0
                self.remaining_rule_combo_dialogs = self.rule_combo_dialogs_per_puzzle
            return
        c = (x - 100) // 100
        r = (y - 100) // 100
        if button == "left":
            if (r, c) in self.mines:
                self.failed = True
            else:
                self.revealed.add((r, c))
        elif button == "right":
            if (r, c) in self.flagged:
                self.flagged.remove((r, c))
            else:
                self.flagged.add((r, c))

    def should_abort(self) -> bool:
        self._abort_calls += 1
        return self.abort_on_call is not None and self._abort_calls >= self.abort_on_call


class _FakeReader:
    def __init__(self, backend: _FakeBackend) -> None:
        self.backend = backend

    def read(self, _im: Image.Image) -> GameState:
        return self.backend.build_state()


class TestControllerMock(unittest.TestCase):
    def test_controller_plays_2g_to_perfect_clear(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with self.assertLogs("mv_solver.controller", level="INFO") as logs:
            result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertFalse(backend.failed)
        self.assertEqual(backend.flagged, mines)
        joined = "\n".join(logs.output)
        self.assertIn("Initial board:", joined)
        self.assertIn("Board update", joined)

    def test_controller_stops_on_failure_dialog_real_screenshot(self) -> None:
        fail_im = Image.open(UX / "failure.png")

        class _StaticFailBackend:
            def __init__(self) -> None:
                self.clicks = 0

            def capture(self) -> Image.Image:
                return fail_im

            def click(self, _x: int, _y: int, _b: str) -> None:
                self.clicks += 1

            def should_abort(self) -> bool:
                return False

        backend = _StaticFailBackend()
        ctrl = SolverController(backend=backend)
        with self.assertLogs("mv_solver.controller", level="ERROR") as logs:
            result = ctrl.run(mode="single", click_delay=0.0)
        self.assertEqual(result.outcome, "FAILURE")
        self.assertEqual(backend.clicks, 0)
        self.assertIsNotNone(result.failure_report)
        report = result.failure_report or ""
        self.assertTrue(report.startswith(FAILURE_REPORT_START))
        self.assertTrue(report.endswith(FAILURE_REPORT_END))
        self.assertIn("FAILURE REPORT (FAILURE)", report)
        self.assertIn("Puzzle ID:  [2F][@c]5x5-10-354", report)
        self.assertIn("You clicked a mine!", report)
        self.assertIn(report, "\n".join(logs.output))

    def test_cli_parser_solve_count_and_solve_to(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.parse_args(["solve"]).mode, "batch")
        self.assertEqual(parser.parse_args(["solve", "--mode", "single"]).mode, "single")
        for flag in ("--solve-count", "--solve_count"):
            for val in ("1", "20"):
                args = parser.parse_args(["solve", flag, val])
                self.assertEqual(args.solve_count, int(val))
                self.assertIsNone(args.solve_to)
        for flag in ("--solve-to", "--solve_to"):
            for val in ("1", "20"):
                args = parser.parse_args(["solve", flag, val])
                self.assertEqual(args.solve_to, int(val))
                self.assertIsNone(args.solve_count)

        # Reject out-of-range, non-int, and mutually exclusive combinations
        invalid = [
            ["solve", "--solve-count", "0"],
            ["solve", "--solve-count", "21"],
            ["solve", "--solve-count", "-1"],
            ["solve", "--solve-count", "abc"],
            ["solve", "--solve-to", "0"],
            ["solve", "--solve-to", "21"],
            ["solve", "--solve_to", "-1"],
            ["solve", "--solve-to", "xyz"],
            ["solve", "--solve-count", "2", "--solve-to", "5"],
            ["solve", "--solve_count", "2", "--solve_to", "5"],
        ]
        for argv in invalid:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(argv)

    def test_controller_parameter_validation(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with self.assertRaises(ValueError):
            ctrl.run(solve_count=2, solve_to=5)
        for bad in (0, 21, -3, True, False, 2.5, "3"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    ctrl.run(solve_count=bad)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    ctrl.run(solve_to=bad)  # type: ignore[arg-type]

    def test_solve_count_clears_multiple_puzzles_with_2s_wait(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_count=3,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 3)
        self.assertEqual(backend.next_level_clicks, 2)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(2.0), mock.call(2.0)])
        self.assertEqual(backend.perfect_clears, 6)

    def test_solve_to_reaches_target_counter(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev, perfect_clears=3)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_to=5,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 2)
        self.assertEqual(backend.perfect_clears, 5)
        self.assertEqual(backend.next_level_clicks, 1)
        sleep_mock.assert_called_once_with(2.0)

    def test_solve_to_already_at_target_returns_immediately(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev, perfect_clears=3)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        result = ctrl.run(mode="batch", click_delay=0.0, solve_to=3)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 0)
        self.assertEqual(result.steps, 0)
        self.assertEqual(len(backend.clicks), 0)

    def test_solve_to_starting_on_perfect_clear_dialog(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(
            5, 5, mines, init_rev, perfect_clears=4, start_on_perfect_clear=True
        )
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_to=5,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 1)
        self.assertEqual(backend.perfect_clears, 5)
        self.assertEqual(backend.next_level_clicks, 1)

    def test_delayed_solved_to_perfect_clear_transition(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev, solved_delay_frames=2)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_count=2,
                modal_wait_timeout=1.0,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 2)
        self.assertEqual(backend.next_level_clicks, 1)

    def test_missing_next_level_button_or_counter_returns_error(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}

        backend_no_btn = _FakeBackend(5, 5, mines, init_rev, include_next_button=False)
        ctrl_no_btn = SolverController(backend=backend_no_btn, reader=_FakeReader(backend_no_btn))
        res_no_btn = ctrl_no_btn.run(
            mode="batch", click_delay=0.0, frame_wait_timeout=0.1, solve_count=2
        )
        self.assertEqual(res_no_btn.outcome, "ERROR")
        self.assertIn("Next Level", res_no_btn.message)

        backend_no_cnt = _FakeBackend(5, 5, mines, init_rev, perfect_clears=None)
        ctrl_no_cnt = SolverController(backend=backend_no_cnt, reader=_FakeReader(backend_no_cnt))
        res_no_cnt = ctrl_no_cnt.run(
            mode="batch",
            click_delay=0.0,
            frame_wait_timeout=0.1,
            solve_to=5,
            counter_retry_delay=0.0,
        )
        self.assertEqual(res_no_cnt.outcome, "ERROR")
        self.assertIn("counter", res_no_cnt.message.lower())

    def test_abort_during_next_level_wait(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev, start_on_perfect_clear=True)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        # Allow pre-click abort checks to pass, then abort inside the 2s wait loop.
        calls = 0

        def abort_after_click() -> bool:
            nonlocal calls
            calls += 1
            return backend.next_level_clicks >= 1

        backend.should_abort = abort_after_click  # type: ignore[method-assign]
        result = ctrl.run(mode="batch", click_delay=0.0, solve_count=2, next_level_delay=2.0)
        self.assertEqual(result.outcome, "ABORTED")
        self.assertEqual(backend.next_level_clicks, 1)

    def test_rules_start_dialog_clicked_waits_2s_and_solves(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(
            5, 5, mines, init_rev, perfect_clears=3, start_on_rules_dialog=True
        )
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_to=5,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 2)
        self.assertEqual(backend.start_clicks, 1)
        self.assertEqual(backend.perfect_clears, 5)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(2.0), mock.call(2.0)])

    def test_rules_start_dialog_solve_to_already_at_target_after_start(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(
            5, 5, mines, init_rev, perfect_clears=5, start_on_rules_dialog=True
        )
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_to=5,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 0)
        self.assertEqual(result.steps, 0)
        self.assertEqual(backend.start_clicks, 1)
        self.assertEqual(len(backend.clicks), 1)
        sleep_mock.assert_called_once_with(2.0)

    def test_rules_start_dialog_dry_run_does_not_click(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev, start_on_rules_dialog=True)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        result = ctrl.run(mode="batch", dry_run=True, click_delay=0.0)
        self.assertEqual(result.outcome, "DRY_RUN")
        self.assertEqual(backend.start_clicks, 0)
        self.assertEqual(len(backend.clicks), 0)

    def test_rules_start_dialog_missing_button_or_stuck_returns_error(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}

        backend_no_btn = _FakeBackend(
            5, 5, mines, init_rev, start_on_rules_dialog=True, include_start_button=False
        )
        ctrl_no_btn = SolverController(backend=backend_no_btn, reader=_FakeReader(backend_no_btn))
        res_no_btn = ctrl_no_btn.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(res_no_btn.outcome, "ERROR")
        self.assertIn("Start", res_no_btn.message)

        backend_stuck = _FakeBackend(
            5, 5, mines, init_rev, start_on_rules_dialog=True, rules_dialog_stuck=True
        )
        ctrl_stuck = SolverController(backend=backend_stuck, reader=_FakeReader(backend_stuck))
        with mock.patch.object(ctrl_stuck, "_sleep_abortable", return_value=False) as sleep_mock:
            res_stuck = ctrl_stuck.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(res_stuck.outcome, "ERROR")
        self.assertIn("Start", res_stuck.message)
        self.assertEqual(backend_stuck.start_clicks, 2)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(2.0), mock.call(2.0)])

    def test_rules_start_dialog_real_screenshot_clicks_start(self) -> None:
        rules_im = Image.open(UX / "rules-start-dialog.png")
        pc_im = Image.open(UX / "perfectclear.png")

        class _RealRulesBackend:
            def __init__(self) -> None:
                self.started = False
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return pc_im if self.started else rules_im

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                # Real Start button on ux/rules-start-dialog.png is Rect(1906, 1061, 313, 87)
                if button == "left" and 1906 <= x <= 1906 + 313 and 1061 <= y <= 1061 + 87:
                    self.started = True

            def should_abort(self) -> bool:
                return False

        backend = _RealRulesBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(mode="single", click_delay=0.0)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertTrue(backend.started)
        self.assertEqual(len(backend.clicks), 1)
        sleep_mock.assert_called_once_with(2.0)

    def test_rule_combo_dialog_single_and_multiple_clicks_ok_until_board(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        for count in (1, 4):
            with self.subTest(dialog_count=count):
                backend = _FakeBackend(5, 5, mines, init_rev, rule_combo_dialogs=count)
                ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
                with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
                    result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
                self.assertEqual(result.outcome, "PERFECT_CLEAR")
                self.assertFalse(backend.failed)
                self.assertEqual(backend.ok_clicks, count)
                self.assertEqual(sleep_mock.call_args_list, [mock.call(1.0)] * count)

    def test_rules_start_followed_by_multiple_rule_combo_dialogs_and_next_puzzle(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(
            5,
            5,
            mines,
            init_rev,
            start_on_rules_dialog=True,
            rule_combo_dialogs_per_puzzle=2,
        )
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_count=2,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 2)
        self.assertEqual(backend.start_clicks, 1)
        self.assertEqual(backend.ok_clicks, 4)  # 2 dialogs on puzzle 1 + 2 on puzzle 2
        self.assertEqual(backend.next_level_clicks, 1)
        self.assertEqual(
            sleep_mock.call_args_list,
            [
                mock.call(2.0),  # Start
                mock.call(1.0),  # Puzzle 1 OK #1
                mock.call(1.0),  # Puzzle 1 OK #2
                mock.call(2.0),  # Next Level
                mock.call(1.0),  # Puzzle 2 OK #1
                mock.call(1.0),  # Puzzle 2 OK #2
            ],
        )

    def test_rule_combo_dialog_dry_run_missing_button_and_stuck(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}

        backend_dry = _FakeBackend(5, 5, mines, init_rev, rule_combo_dialogs=2)
        ctrl_dry = SolverController(backend=backend_dry, reader=_FakeReader(backend_dry))
        res_dry = ctrl_dry.run(mode="batch", dry_run=True, click_delay=0.0)
        self.assertEqual(res_dry.outcome, "DRY_RUN")
        self.assertIn("OK", res_dry.message)
        self.assertEqual(backend_dry.ok_clicks, 0)
        self.assertEqual(len(backend_dry.clicks), 0)

        backend_no_btn = _FakeBackend(
            5, 5, mines, init_rev, rule_combo_dialogs=1, include_ok_button=False
        )
        ctrl_no_btn = SolverController(backend=backend_no_btn, reader=_FakeReader(backend_no_btn))
        res_no_btn = ctrl_no_btn.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(res_no_btn.outcome, "ERROR")
        self.assertIn("OK", res_no_btn.message)

        backend_stuck = _FakeBackend(
            5, 5, mines, init_rev, rule_combo_dialogs=1, rule_combo_stuck=True
        )
        ctrl_stuck = SolverController(backend=backend_stuck, reader=_FakeReader(backend_stuck))
        with mock.patch.object(ctrl_stuck, "_sleep_abortable", return_value=False) as sleep_mock:
            res_stuck = ctrl_stuck.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(res_stuck.outcome, "ERROR")
        self.assertIn("OK", res_stuck.message)
        self.assertEqual(backend_stuck.ok_clicks, 2)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(1.0), mock.call(1.0)])

    def test_rule_combo_dialog_real_screenshot_clicks_ok_repeatedly(self) -> None:
        combo1_im = Image.open(UX / "rules-combo-dialog.png").convert("RGB")
        # Construct a distinct 2nd rule combo dialog image (different interior pixels)
        combo2_im = combo1_im.copy()
        combo2_im.putpixel((200, 200), (255, 255, 255))
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")

        class _RealComboBackend:
            def __init__(self) -> None:
                self.frames = [combo1_im, combo2_im, pc_im]
                self.idx = 0
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return self.frames[self.idx]

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                # Real OK button on ux/rules-combo-dialog.png is Rect(848, 466, 100, 39)
                if self.idx < 2 and button == "left" and 848 <= x <= 848 + 100 and 466 <= y <= 466 + 39:
                    self.idx += 1

            def should_abort(self) -> bool:
                return False

        backend = _RealComboBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(mode="single", click_delay=0.0)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(backend.idx, 2)
        self.assertEqual(len(backend.clicks), 2)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(1.0), mock.call(1.0)])

    def test_solve_count_starting_on_solved_clicks_top_next_button(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev, start_on_solved=True)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_count=2,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 2)
        self.assertEqual(backend.top_next_clicks, 1)
        self.assertEqual(backend.next_level_clicks, 1)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(2.0), mock.call(2.0)])

    def test_solve_to_starting_on_solved_clicks_top_next_button(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(
            5, 5, mines, init_rev, perfect_clears=3, start_on_solved=True
        )
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.1,
                solve_to=5,
            )
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 2)
        self.assertEqual(backend.top_next_clicks, 1)
        self.assertEqual(backend.perfect_clears, 5)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(2.0), mock.call(2.0)])

    def test_solve_to_starting_on_solved_already_at_target(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(
            5, 5, mines, init_rev, perfect_clears=5, start_on_solved=True
        )
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        result = ctrl.run(mode="batch", click_delay=0.0, solve_to=5)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 0)
        self.assertEqual(backend.top_next_clicks, 0)
        self.assertEqual(len(backend.clicks), 0)

    def test_single_mode_starting_on_solved_returns_solved_without_clicking(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev, start_on_solved=True)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        result = ctrl.run(mode="batch", click_delay=0.0)
        self.assertEqual(result.outcome, "SOLVED")
        self.assertEqual(backend.top_next_clicks, 0)
        self.assertEqual(len(backend.clicks), 0)

    def test_starting_on_solved_dry_run_missing_button_and_stuck(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}

        backend_dry = _FakeBackend(5, 5, mines, init_rev, start_on_solved=True)
        ctrl_dry = SolverController(backend=backend_dry, reader=_FakeReader(backend_dry))
        res_dry = ctrl_dry.run(mode="batch", dry_run=True, click_delay=0.0, solve_count=2)
        self.assertEqual(res_dry.outcome, "DRY_RUN")
        self.assertEqual(backend_dry.top_next_clicks, 0)

        backend_no_btn = _FakeBackend(
            5, 5, mines, init_rev, start_on_solved=True, include_top_next_button=False
        )
        ctrl_no_btn = SolverController(backend=backend_no_btn, reader=_FakeReader(backend_no_btn))
        res_no_btn = ctrl_no_btn.run(mode="batch", click_delay=0.0, solve_count=2)
        self.assertEqual(res_no_btn.outcome, "ERROR")
        self.assertIn("Next button", res_no_btn.message)

        backend_stuck = _FakeBackend(
            5, 5, mines, init_rev, start_on_solved=True, solved_stuck=True
        )
        ctrl_stuck = SolverController(backend=backend_stuck, reader=_FakeReader(backend_stuck))
        with mock.patch.object(ctrl_stuck, "_sleep_abortable", return_value=False) as sleep_mock:
            res_stuck = ctrl_stuck.run(mode="batch", click_delay=0.0, solve_count=2)
        self.assertEqual(res_stuck.outcome, "ERROR")
        self.assertEqual(backend_stuck.top_next_clicks, 2)
        self.assertEqual(sleep_mock.call_args_list, [mock.call(2.0), mock.call(2.0)])

    def test_starting_on_solved_real_screenshot_clicks_top_next_button(self) -> None:
        solved_im = Image.open(RULES2 / "2b-board.png")
        pc_im = Image.open(UX / "perfectclear.png")

        class _RealSolvedBackend:
            def __init__(self) -> None:
                self.advanced = False
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return pc_im if self.advanced else solved_im

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                # Real >> button on rules2/2b-board.png is Rect(1991, 55, 111, 111)
                if button == "left" and 1991 <= x <= 1991 + 111 and 55 <= y <= 55 + 111:
                    self.advanced = True

            def should_abort(self) -> bool:
                return False

        backend = _RealSolvedBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False) as sleep_mock:
            result = ctrl.run(mode="batch", click_delay=0.0, solve_to=4)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertTrue(backend.advanced)
        self.assertEqual(len(backend.clicks), 1)
        sleep_mock.assert_called_once_with(2.0)

    def test_controller_plays_2e_dual_board_to_perfect_clear(self) -> None:
        # 5x5 [2E] Encrypted game with C=0, E=1, B=2, D=3, A=4 (exact layout from 2e-rule.png)
        mines = {(0, 0), (0, 1), (0, 4), (1, 2), (2, 3), (3, 3), (4, 0), (4, 1), (4, 2), (4, 4)}
        cipher = [4, 2, 0, 3, 1]  # letter idx -> digit
        digit_to_letter = {d: chr(ord("A") + l) for l, d in enumerate(cipher)}
        init_rev = {(0, 2), (0, 3), (1, 0), (1, 3), (2, 0), (2, 2), (3, 0), (3, 2), (4, 3)}
        # Reject A=0, A=1, A=2, B=4 so cipher resolves cleanly while still requiring secondary moves
        init_rej = {(0, 0), (1, 0), (2, 0)}

        pri_geom = GridGeometry(5, 5, [100 + c * 100 for c in range(6)], [100 + r * 100 for r in range(6)])
        sec_geom = GridGeometry(5, 5, [700 + c * 100 for c in range(6)], [100 + r * 100 for r in range(6)])

        class _Fake2EBackend:
            def __init__(self) -> None:
                self.revealed = set(init_rev)
                self.flagged: set[tuple[int, int]] = set()
                self.sec_rej = set(init_rej)
                self.sec_lock: set[tuple[int, int]] = set()
                self.failed = False
                self.sec_left_clicks = 0
                self.sec_right_clicks = 0
                self.pri_clicks = 0

            def capture(self) -> Image.Image:
                key = hash((
                    frozenset(self.revealed),
                    frozenset(self.flagged),
                    frozenset(self.sec_rej),
                    frozenset(self.sec_lock),
                    self.failed,
                )) & 0xFFFFFF
                return Image.new("RGB", (1300, 700), (key & 0xFF, (key >> 8) & 0xFF, (key >> 16) & 0xFF))

            def build_state(self) -> GameState:
                if self.failed:
                    return GameState(
                        status=GameStatus.FAILURE,
                        dialog=DialogInfo(kind=DialogKind.FAILURE),
                        hud=HudInfo(rules=[RuleId.R2E], total_mines=len(mines)),
                    )
                if len(self.revealed) + len(self.flagged) == 25:
                    return GameState(
                        status=GameStatus.PERFECT_CLEAR,
                        dialog=DialogInfo(kind=DialogKind.PERFECT_CLEAR),
                        hud=HudInfo(rules=[RuleId.R2E], total_mines=len(mines), remaining_mines=0, remaining_cells=0),
                    )
                pcells = []
                for r in range(5):
                    row = []
                    for c in range(5):
                        if (r, c) in self.flagged:
                            row.append(Cell(r, c, CellState.FLAG))
                        elif (r, c) in self.revealed:
                            cnt = sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc) and (r + dr, c + dc) in mines)
                            lt = digit_to_letter[cnt]
                            li = ord(lt) - ord("A")
                            if (cnt, li) in self.sec_lock:
                                row.append(Cell(r, c, CellState.CLUE, clue_value=cnt, raw_text=str(cnt)))
                            else:
                                row.append(Cell(r, c, CellState.CLUE, clue_letter=lt, raw_text=lt))
                        else:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                    pcells.append(row)
                scells = []
                for r in range(5):
                    row = []
                    for c in range(5):
                        if (r, c) in self.sec_lock:
                            row.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
                        elif (r, c) in self.sec_rej:
                            row.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
                        else:
                            row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
                    scells.append(row)
                hud = HudInfo(
                    rules=[RuleId.R2E],
                    total_mines=len(mines),
                    remaining_mines=len(mines) - len(self.flagged),
                    remaining_cells=25 - len(self.revealed) - len(self.flagged),
                )
                return GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=hud,
                    board=Board(5, 5, pcells, geometry=pri_geom),
                    secondary_board=Board(5, 5, scells, geometry=sec_geom),
                )

            def click(self, x: int, y: int, button: str) -> None:
                if x >= 700:
                    c = (x - 700) // 100
                    r = (y - 100) // 100
                    if button == "left":
                        self.sec_left_clicks += 1
                        self.assert_valid_reject(r, c)
                        self.sec_rej.add((r, c))
                    else:
                        self.sec_right_clicks += 1
                        self.assert_valid_lock(r, c)
                        self.sec_lock.add((r, c))
                else:
                    self.pri_clicks += 1
                    c = (x - 100) // 100
                    r = (y - 100) // 100
                    if button == "left":
                        if (r, c) in mines:
                            self.failed = True
                        else:
                            self.revealed.add((r, c))
                    else:
                        self.flagged.add((r, c))

            @staticmethod
            def assert_valid_reject(d: int, l: int) -> None:
                if cipher[l] == d:
                    raise AssertionError(f"Incorrectly rejected true mapping {chr(65+l)}={d}")

            @staticmethod
            def assert_valid_lock(d: int, l: int) -> None:
                if cipher[l] != d:
                    raise AssertionError(f"Incorrectly locked false mapping {chr(65+l)}={d}")

            def should_abort(self) -> bool:
                return False

        backend = _Fake2EBackend()
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))  # type: ignore[arg-type]
        result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertFalse(backend.failed)
        self.assertGreater(backend.sec_left_clicks, 0)
        self.assertGreater(backend.sec_right_clicks, 0)
        self.assertGreater(backend.pri_clicks, 0)

    def test_failure_report_on_wrong_reveal_single_mode(self) -> None:
        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        init_cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        step2_cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.CLUE, clue_value=1)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        hud1 = HudInfo(rules=[RuleId.R2G], total_mines=8, remaining_mines=8, remaining_cells=3, puzzle_id="[2G]5x5-8-123")
        hud2 = HudInfo(rules=[RuleId.R2G], total_mines=8, remaining_mines=8, remaining_cells=2, puzzle_id="[2G]5x5-8-123")
        states = [
            GameState(GameStatus.PLAYING, DialogInfo(), hud1, board=Board(2, 2, init_cells, geometry=geom)),
            GameState(GameStatus.PLAYING, DialogInfo(), hud2, board=Board(2, 2, step2_cells, geometry=geom)),
            GameState(GameStatus.FAILURE, DialogInfo(DialogKind.FAILURE, header_text="You clicked a mine!"), HudInfo(puzzle_id="[2G]5x5-8-123")),
        ]
        idx = [0]

        class _ScriptedBackend:
            def capture(self) -> Image.Image:
                c = idx[0] * 40
                return Image.new("RGB", (200, 200), (c, c, c))

            def click(self, _x: int, _y: int, _b: str) -> None:
                idx[0] += 1

            def should_abort(self) -> bool:
                return False

        class _ScriptedReader:
            def read(self, _im: Image.Image) -> GameState:
                return states[min(idx[0], len(states) - 1)]

        class _ScriptedSolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                if idx[0] == 0:
                    return [Move(0, 1, Action.REVEAL, reason="step1")]
                return [Move(1, 1, Action.REVEAL, reason="bad deduction")]

        ctrl = SolverController(backend=_ScriptedBackend(), reader=_ScriptedReader(), solver=_ScriptedSolver())  # type: ignore[arg-type]
        with self.assertLogs("mv_solver.controller", level="ERROR") as logs:
            result = ctrl.run(mode="single", click_delay=0.0, frame_wait_timeout=0.0)
        self.assertEqual(result.outcome, "FAILURE")
        report = result.failure_report or ""
        self.assertTrue(report.startswith(FAILURE_REPORT_START))
        self.assertTrue(report.endswith(FAILURE_REPORT_END))
        self.assertIn("FAILURE REPORT (FAILURE)", report)
        self.assertIn("Puzzle ID:  [2G]5x5-8-123", report)
        self.assertIn("Initial board (2x2, rem_mines=8/8, rem_cells=3):", report)
        self.assertIn("Final board (last observed before failure) (2x2, rem_mines=8/8, rem_cells=2):", report)
        self.assertIn("(1, 1) on primary board — believed EMPTY (safe)", report)
        self.assertIn("action=REVEAL", report)
        self.assertIn("Step 1: (0, 1)", report)
        self.assertIn(report, "\n".join(logs.output))

    def test_failure_report_on_wrong_flag_single_mode(self) -> None:
        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        hud = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=3, puzzle_id="[V]2x2-1-77")
        states = [
            GameState(GameStatus.PLAYING, DialogInfo(), hud, board=Board(2, 2, cells, geometry=geom)),
            GameState(GameStatus.FAILURE, DialogInfo(DialogKind.FAILURE, header_text="You flagged a safe cell!"), HudInfo(puzzle_id="[V]2x2-1-77")),
        ]
        idx = [0]

        class _ScriptedBackend:
            def capture(self) -> Image.Image:
                c = idx[0] * 50
                return Image.new("RGB", (200, 200), (c, c, c))

            def click(self, _x: int, _y: int, _b: str) -> None:
                idx[0] += 1

            def should_abort(self) -> bool:
                return False

        class _ScriptedReader:
            def read(self, _im: Image.Image) -> GameState:
                return states[min(idx[0], len(states) - 1)]

        class _ScriptedSolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                return [Move(1, 0, Action.FLAG, reason="wrong mine")]

        ctrl = SolverController(backend=_ScriptedBackend(), reader=_ScriptedReader(), solver=_ScriptedSolver())  # type: ignore[arg-type]
        with self.assertLogs("mv_solver.controller", level="ERROR") as logs:
            result = ctrl.run(mode="single", click_delay=0.0, frame_wait_timeout=0.0)
        self.assertEqual(result.outcome, "FAILURE")
        report = result.failure_report or ""
        self.assertIn("(1, 0) on primary board — believed MINE", report)
        self.assertIn("action=FLAG", report)
        self.assertIn("Puzzle ID:  [V]2x2-1-77", report)
        self.assertIn(report, "\n".join(logs.output))

    def test_failure_report_on_batch_mode_failure(self) -> None:
        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        hud = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=3, puzzle_id="[V]2x2-1-88")
        states = [
            GameState(GameStatus.PLAYING, DialogInfo(), hud, board=Board(2, 2, cells, geometry=geom)),
            GameState(GameStatus.FAILURE, DialogInfo(DialogKind.FAILURE, header_text="You clicked a mine!"), HudInfo(puzzle_id="[V]2x2-1-88")),
        ]
        done = [False]

        class _ScriptedBackend:
            def capture(self) -> Image.Image:
                c = 100 if done[0] else 0
                return Image.new("RGB", (200, 200), (c, c, c))

            def click(self, _x: int, _y: int, _b: str) -> None:
                done[0] = True

            def should_abort(self) -> bool:
                return False

        class _ScriptedReader:
            def read(self, _im: Image.Image) -> GameState:
                return states[1 if done[0] else 0]

        class _ScriptedSolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                return [
                    Move(0, 1, Action.REVEAL, reason="batch safe"),
                    Move(1, 0, Action.FLAG, reason="batch mine"),
                ]

        ctrl = SolverController(backend=_ScriptedBackend(), reader=_ScriptedReader(), solver=_ScriptedSolver())  # type: ignore[arg-type]
        with self.assertLogs("mv_solver.controller", level="ERROR") as logs:
            result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.0)
        self.assertEqual(result.outcome, "FAILURE")
        report = result.failure_report or ""
        self.assertIn("Clicked spaces (batch step", report)
        self.assertIn("1. (0, 1) on primary board — believed EMPTY (safe)", report)
        self.assertIn("2. (1, 0) on primary board — believed MINE", report)
        self.assertIn(report, "\n".join(logs.output))

    def test_failure_report_on_stuck(self) -> None:
        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        hud = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=3, puzzle_id="[V]2x2-1-99")
        st = GameState(GameStatus.PLAYING, DialogInfo(), hud, board=Board(2, 2, cells, geometry=geom))

        class _StaticBackend:
            def capture(self) -> Image.Image:
                return Image.new("RGB", (200, 200), (0, 0, 0))

            def click(self, _x: int, _y: int, _b: str) -> None:
                raise AssertionError("Should not click when stuck")

            def should_abort(self) -> bool:
                return False

        class _StaticReader:
            def read(self, _im: Image.Image) -> GameState:
                return st

        class _EmptySolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                return []

        ctrl = SolverController(backend=_StaticBackend(), reader=_StaticReader(), solver=_EmptySolver())  # type: ignore[arg-type]
        with self.assertLogs("mv_solver.controller", level="ERROR") as logs:
            result = ctrl.run(mode="single", click_delay=0.0)
        self.assertEqual(result.outcome, "STUCK")
        report = result.failure_report or ""
        self.assertTrue(report.startswith(FAILURE_REPORT_START))
        self.assertTrue(report.endswith(FAILURE_REPORT_END))
        self.assertIn("FAILURE REPORT (STUCK)", report)
        self.assertIn("Puzzle ID:  [V]2x2-1-99", report)
        self.assertIn("Clicked space: <none>", report)
        self.assertIn("Initial board (2x2", report)
        self.assertIn("Final board (2x2", report)
        self.assertIn(report, "\n".join(logs.output))

    def test_failure_report_on_solver_error(self) -> None:
        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        cells = [
            [Cell(0, 0, CellState.UNKNOWN, raw_text="X"), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        hud = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=3, puzzle_id="[V]2x2-1-101")
        st = GameState(GameStatus.PLAYING, DialogInfo(), hud, board=Board(2, 2, cells, geometry=geom))

        class _StaticBackend:
            def capture(self) -> Image.Image:
                return Image.new("RGB", (200, 200), (0, 0, 0))

            def click(self, _x: int, _y: int, _b: str) -> None:
                raise AssertionError("Should not click on solver error")

            def should_abort(self) -> bool:
                return False

        class _StaticReader:
            def read(self, _im: Image.Image) -> GameState:
                return st

        ctrl = SolverController(backend=_StaticBackend(), reader=_StaticReader())  # type: ignore[arg-type]
        with self.assertLogs("mv_solver.controller", level="ERROR") as logs:
            result = ctrl.run(mode="single", click_delay=0.0)
        self.assertEqual(result.outcome, "ERROR")
        report = result.failure_report or ""
        self.assertTrue(report.startswith(FAILURE_REPORT_START))
        self.assertTrue(report.endswith(FAILURE_REPORT_END))
        self.assertIn("FAILURE REPORT (ERROR)", report)
        self.assertIn("Unrecognized cell at (0, 0)", report)
        self.assertIn("Puzzle ID:  [V]2x2-1-101", report)
        self.assertIn("Clicked space: <none>", report)
        self.assertIn("Initial board (2x2", report)
        self.assertIn("Final board (2x2", report)
        self.assertIn(report, "\n".join(logs.output))

    def test_batch_stops_early_when_click_produces_no_visual_change(self) -> None:
        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        cells_init = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        cells_after_first = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.CLUE, clue_value=1)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        cells_after_flag = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.CLUE, clue_value=1)],
            [Cell(1, 0, CellState.FLAG), Cell(1, 1, CellState.UNREVEALED)],
        ]
        hud1 = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=3)
        hud2 = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=2)
        hud3 = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=0, remaining_cells=1)
        st_init = GameState(GameStatus.PLAYING, DialogInfo(), hud1, board=Board(2, 2, cells_init, geometry=geom))
        st_after_first = GameState(GameStatus.PLAYING, DialogInfo(), hud2, board=Board(2, 2, cells_after_first, geometry=geom))
        st_after_flag = GameState(GameStatus.PLAYING, DialogInfo(), hud3, board=Board(2, 2, cells_after_flag, geometry=geom))
        st_done = GameState(GameStatus.PERFECT_CLEAR, DialogInfo(DialogKind.PERFECT_CLEAR, header_text="Perfect clear!"), HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=0, remaining_cells=0))

        class _DropFirstBackend:
            def __init__(self) -> None:
                self.clicks: list[tuple[int, int, str]] = []
                self.stage = 0  # 0=init, 1=after (0,1), 2=after (1,0), 3=done
                self.dropped_once = False

            def capture(self) -> Image.Image:
                v = self.stage * 50
                return Image.new("RGB", (200, 200), (v, v, v))

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                if not self.dropped_once:
                    # Drop the very first click (no visual change)
                    self.dropped_once = True
                    return
                self.stage += 1

            def should_abort(self) -> bool:
                return False

        class _StageReader:
            def __init__(self, backend: _DropFirstBackend) -> None:
                self.backend = backend

            def read(self, _im: Image.Image) -> GameState:
                return [st_init, st_after_first, st_after_flag, st_done][self.backend.stage]

        class _BatchSolver:
            def find_forced_moves(self, st: GameState, find_all: bool = True) -> list[Move]:
                if st is st_init:
                    return [
                        Move(0, 1, Action.REVEAL, reason="safe"),
                        Move(1, 0, Action.FLAG, reason="mine"),
                    ]
                if st is st_after_first:
                    return [Move(1, 0, Action.FLAG, reason="mine")]
                if st is st_after_flag:
                    return [Move(1, 1, Action.REVEAL, reason="safe")]
                return []

        backend = _DropFirstBackend()
        ctrl = SolverController(backend=backend, reader=_StageReader(backend), solver=_BatchSolver())  # type: ignore[arg-type]
        with self.assertLogs("mv_solver.controller", level="WARNING") as logs:
            result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.05)

        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        # Dropped (0, 1), stopped batch before (1, 0), re-read init, then executed (0, 1), (1, 0), (1, 1).
        self.assertEqual(
            backend.clicks,
            [
                (150, 50, "left"),   # dropped
                (150, 50, "left"),   # retried after re-sync
                (50, 150, "right"),  # (1, 0)
                (150, 150, "left"),  # (1, 1)
            ],
        )
        self.assertTrue(any("stopping batch early" in msg for msg in logs.output))

    def test_batch_stops_early_when_modal_dialog_appears_mid_batch(self) -> None:
        failure_im = Image.open(UX / "failure.png").convert("RGB")
        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
        ]
        hud = HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=3, puzzle_id="[V]2x2-1-55")
        st_play = GameState(GameStatus.PLAYING, DialogInfo(), hud, board=Board(2, 2, cells, geometry=geom))
        st_fail = GameState(
            GameStatus.FAILURE,
            DialogInfo(DialogKind.FAILURE, header_text="You marked a wrong mine!"),
            HudInfo(puzzle_id="[V]2x2-1-55"),
        )

        class _ModalAfterFirstBackend:
            def __init__(self) -> None:
                self.clicks: list[tuple[int, int, str]] = []
                self.failed = False

            def capture(self) -> Image.Image:
                if self.failed:
                    return failure_im
                return Image.new("RGB", failure_im.size, (0, 0, 0))

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                self.failed = True

            def should_abort(self) -> bool:
                return False

        class _ModalReader:
            def __init__(self, backend: _ModalAfterFirstBackend) -> None:
                self.backend = backend

            def read(self, _im: Image.Image) -> GameState:
                return st_fail if self.backend.failed else st_play

        class _TwoMoveSolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                return [
                    Move(0, 1, Action.REVEAL, reason="first"),
                    Move(1, 0, Action.FLAG, reason="second"),
                ]

        backend = _ModalAfterFirstBackend()
        ctrl = SolverController(backend=backend, reader=_ModalReader(backend), solver=_TwoMoveSolver())  # type: ignore[arg-type]
        with self.assertLogs("mv_solver.controller", level="ERROR"):
            result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)

        self.assertEqual(result.outcome, "FAILURE")
        self.assertEqual(result.message, "Failure dialog detected (You marked a wrong mine!).")
        self.assertEqual(len(backend.clicks), 1)
        self.assertEqual(backend.clicks[0], (150, 50, "left"))

    def test_prune_redundant_batch_moves_2d_2l_and_2e(self) -> None:
        gs_2d2l = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2D, RuleId.R2L]),
        )
        moves_2l = [
            Move(1, 2, Action.REVEAL, "primary"),
            Move(2, 3, Action.FLAG, "primary"),
            Move(0, 4, Action.SECONDARY_LOCK, "secondary"),
            Move(0, 0, Action.SECONDARY_REJECT, "secondary"),  # same row as lock (0, 4)
            Move(0, 3, Action.SECONDARY_REJECT, "secondary"),  # same row as lock (0, 4)
            Move(3, 4, Action.SECONDARY_REJECT, "secondary"),  # same col as lock (0, 4)
            Move(2, 3, Action.SECONDARY_REJECT, "secondary"),  # flagged mine on primary
            Move(1, 1, Action.SECONDARY_REJECT, "secondary"),  # unrelated -> keep
        ]
        pruned_2l = _prune_redundant_batch_moves(moves_2l, gs_2d2l)
        self.assertEqual(
            pruned_2l,
            [
                Move(1, 2, Action.REVEAL, "primary"),
                Move(2, 3, Action.FLAG, "primary"),
                Move(0, 4, Action.SECONDARY_LOCK, "secondary"),
                Move(1, 1, Action.SECONDARY_REJECT, "secondary"),
            ],
        )

        # In [2E], primary FLAG (r, c) does NOT correspond to secondary (r, c),
        # while SECONDARY_LOCK (2, 4) still auto-rejects row 2 and col 4.
        gs_2e = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E]),
        )
        moves_2e = [
            Move(1, 1, Action.FLAG, "primary"),
            Move(2, 4, Action.SECONDARY_LOCK, "secondary"),
            Move(2, 0, Action.SECONDARY_REJECT, "secondary"),  # same row -> pruned
            Move(4, 4, Action.SECONDARY_REJECT, "secondary"),  # same col -> pruned
            Move(1, 1, Action.SECONDARY_REJECT, "secondary"),  # NOT pruned in [2E]
        ]
        pruned_2e = _prune_redundant_batch_moves(moves_2e, gs_2e)
        self.assertEqual(
            pruned_2e,
            [
                Move(1, 1, Action.FLAG, "primary"),
                Move(2, 4, Action.SECONDARY_LOCK, "secondary"),
                Move(1, 1, Action.SECONDARY_REJECT, "secondary"),
            ],
        )

    def test_controller_2d_2l_batch_never_clicks_auto_marked_secondary_cells(self) -> None:
        # 5x5 [2D][2L] puzzle where locking a liar auto-marks its entire row and column as X,
        # flagging a mine auto-marks that cell as X, and revealing a '?' cell auto-marks it as X.
        mines = {(0, 0), (0, 1), (1, 3), (1, 4), (3, 0), (3, 1), (4, 2), (4, 3)}
        liars = {(0, 4), (1, 0), (2, 3), (3, 2), (4, 1)}
        hidden_clues = {(1, 2), (2, 1)}
        init_rev = {(0, 2), (0, 4), (1, 0), (2, 0), (2, 3), (2, 4), (3, 2), (3, 4), (4, 0), (4, 1), (4, 4)}

        pri_geom = GridGeometry(5, 5, [100 + c * 100 for c in range(6)], [100 + r * 100 for r in range(6)])
        sec_geom = GridGeometry(5, 5, [700 + c * 100 for c in range(6)], [100 + r * 100 for r in range(6)])

        def _dev_count(r: int, c: int) -> int:
            return sum(
                1
                for rr in range(r - 2, r + 1)
                for cc in range(c - 1, c + 2)
                if 0 <= rr < 5 and 0 <= cc < 5 and (rr, cc) in mines
            )

        class _AutoMark2D2LBackend:
            def __init__(self) -> None:
                self.revealed = set(init_rev)
                self.flagged: set[tuple[int, int]] = set()
                self.sec_lock: set[tuple[int, int]] = set()
                self.sec_rej: set[tuple[int, int]] = set()
                self.failed = False
                self.sec_clicks: list[tuple[int, int, str]] = []
                self.redundant_sec_clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                key = hash((
                    frozenset(self.revealed),
                    frozenset(self.flagged),
                    frozenset(self.sec_lock),
                    frozenset(self.sec_rej),
                    self.failed,
                )) & 0xFFFFFF
                return Image.new("RGB", (1300, 700), (key & 0xFF, (key >> 8) & 0xFF, (key >> 16) & 0xFF))

            def build_state(self) -> GameState:
                if self.failed:
                    return GameState(
                        status=GameStatus.FAILURE,
                        dialog=DialogInfo(kind=DialogKind.FAILURE),
                        hud=HudInfo(rules=[RuleId.R2D, RuleId.R2L], total_mines=len(mines)),
                    )
                if len(self.revealed) + len(self.flagged) == 25:
                    return GameState(
                        status=GameStatus.PERFECT_CLEAR,
                        dialog=DialogInfo(kind=DialogKind.PERFECT_CLEAR),
                        hud=HudInfo(
                            rules=[RuleId.R2D, RuleId.R2L],
                            total_mines=len(mines),
                            remaining_mines=0,
                            remaining_cells=0,
                        ),
                    )
                pcells: list[list[Cell]] = []
                for r in range(5):
                    row: list[Cell] = []
                    for c in range(5):
                        if (r, c) in self.flagged:
                            row.append(Cell(r, c, CellState.FLAG))
                        elif (r, c) in self.revealed:
                            if (r, c) in hidden_clues:
                                row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                            else:
                                actual = _dev_count(r, c)
                                val = (actual + 1 if actual < 8 else actual - 1) if (r, c) in liars else actual
                                marked = (r, c) in self.sec_lock
                                row.append(
                                    Cell(
                                        r,
                                        c,
                                        CellState.CLUE,
                                        clue_value=val,
                                        raw_text=f"{val}±" if marked else str(val),
                                        liar_marked=marked,
                                    )
                                )
                        else:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                    pcells.append(row)
                scells: list[list[Cell]] = []
                for r in range(5):
                    row = []
                    for c in range(5):
                        if (r, c) in self.sec_lock:
                            row.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
                        elif (r, c) in self.sec_rej:
                            row.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
                        else:
                            row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
                    scells.append(row)
                hud = HudInfo(
                    rules=[RuleId.R2D, RuleId.R2L],
                    total_mines=len(mines),
                    remaining_mines=len(mines) - len(self.flagged),
                    remaining_cells=25 - len(self.revealed) - len(self.flagged),
                )
                return GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=hud,
                    board=Board(5, 5, pcells, geometry=pri_geom),
                    secondary_board=Board(5, 5, scells, geometry=sec_geom),
                )

            def click(self, x: int, y: int, button: str) -> None:
                if x >= 700:
                    c = (x - 700) // 100
                    r = (y - 100) // 100
                    self.sec_clicks.append((r, c, button))
                    if (r, c) in self.sec_lock or (r, c) in self.sec_rej:
                        self.redundant_sec_clicks.append((r, c, button))
                        return
                    if button == "right":
                        if (r, c) not in liars:
                            self.failed = True
                            return
                        self.sec_lock.add((r, c))
                        # MV2 automatically marks all other cells in row r and col c as truthful ('X')
                        for cc in range(5):
                            if cc != c:
                                self.sec_rej.add((r, cc))
                        for rr in range(5):
                            if rr != r:
                                self.sec_rej.add((rr, c))
                    else:
                        if (r, c) in liars:
                            self.failed = True
                            return
                        self.sec_rej.add((r, c))
                else:
                    c = (x - 100) // 100
                    r = (y - 100) // 100
                    if button == "left":
                        if (r, c) in mines:
                            self.failed = True
                            return
                        self.revealed.add((r, c))
                        if (r, c) in hidden_clues:
                            self.sec_rej.add((r, c))
                    else:
                        if (r, c) not in mines:
                            self.failed = True
                            return
                        self.flagged.add((r, c))
                        self.sec_rej.add((r, c))

            def should_abort(self) -> bool:
                return False

        backend = _AutoMark2D2LBackend()
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))  # type: ignore[arg-type]
        result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertFalse(backend.failed)
        self.assertGreater(len(backend.sec_clicks), 0)
        self.assertEqual(
            backend.redundant_sec_clicks,
            [],
            f"Clicked already-marked secondary cells: {backend.redundant_sec_clicks}",
        )

    def test_live_screen_reader_skips_mid_batch_auto_marked_secondary_cell(self) -> None:
        # Pixel-rendered 2x2 secondary grid with a real ScreenReader subclass:
        # Clicking move 0 (REVEAL on primary) draws a white 'X' into secondary (0, 1)
        # (simulating revealing a '?' clue or an auto-cascade), so move 1 (SECONDARY_REJECT (0, 1))
        # must be skipped by classify_secondary_cell without clicking it.
        from mv_solver.vision.reader import ScreenReader

        pri_geom = GridGeometry(2, 2, [20, 100, 180], [20, 100, 180])
        sec_geom = GridGeometry(2, 2, [240, 320, 400], [20, 100, 180])

        def _render_frame(*, mark_sec_01: bool, done: bool) -> Image.Image:
            im = Image.new("RGB", (440, 220), (0, 0, 0))
            draw = ImageDraw.Draw(im)
            for geom in (pri_geom, sec_geom):
                for x in geom.x_lines:
                    draw.line((x, geom.y_lines[0], x, geom.y_lines[-1]), fill=(255, 255, 255), width=2)
                for y in geom.y_lines:
                    draw.line((geom.x_lines[0], y, geom.x_lines[-1], y), fill=(255, 255, 255), width=2)
            if mark_sec_01:
                rect = sec_geom.cell_rect(0, 1)
                draw.line(
                    (rect.x + 14, rect.y + 14, rect.x + rect.w - 14, rect.y + rect.h - 14),
                    fill=(255, 255, 255),
                    width=5,
                )
                draw.line(
                    (rect.x + rect.w - 14, rect.y + 14, rect.x + 14, rect.y + rect.h - 14),
                    fill=(255, 255, 255),
                    width=5,
                )
            if done:
                draw.rectangle((0, 0, 8, 8), fill=(10, 20, 30))
            return im

        class _PixelAutoMarkBackend:
            def __init__(self) -> None:
                self.stage = 0
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return _render_frame(mark_sec_01=(self.stage >= 1), done=(self.stage >= 2))

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                self.stage += 1

            def should_abort(self) -> bool:
                return False

        class _PixelTestReader(ScreenReader):
            def __init__(self, backend: _PixelAutoMarkBackend) -> None:
                self.backend = backend

            def read(self, _im: Image.Image) -> GameState:
                if self.backend.stage >= 1:
                    return GameState(
                        status=GameStatus.PERFECT_CLEAR,
                        dialog=DialogInfo(kind=DialogKind.PERFECT_CLEAR),
                        hud=HudInfo(rules=[RuleId.R2D, RuleId.R2L], total_mines=1, remaining_mines=0, remaining_cells=0),
                    )
                pcells = [
                    [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
                    [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED)],
                ]
                scells = [
                    [Cell(0, 0, CellState.SECONDARY_UNDECIDED, raw_text="."), Cell(0, 1, CellState.SECONDARY_UNDECIDED, raw_text=".")],
                    [Cell(1, 0, CellState.SECONDARY_UNDECIDED, raw_text="."), Cell(1, 1, CellState.SECONDARY_UNDECIDED, raw_text=".")],
                ]
                return GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(rules=[RuleId.R2D, RuleId.R2L], total_mines=1, remaining_mines=1, remaining_cells=3),
                    board=Board(2, 2, pcells, geometry=pri_geom),
                    secondary_board=Board(2, 2, scells, geometry=sec_geom),
                )

        class _ScriptedBatchSolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                return [
                    Move(0, 1, Action.REVEAL, board_target="primary", reason="safe"),
                    Move(0, 1, Action.SECONDARY_REJECT, board_target="secondary", reason="not liar"),
                ]

        backend = _PixelAutoMarkBackend()
        ctrl = SolverController(
            backend=backend,
            reader=_PixelTestReader(backend),
            solver=_ScriptedBatchSolver(),  # type: ignore[arg-type]
        )
        with self.assertLogs("mv_solver.controller", level="INFO") as logs:
            result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)

        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        # Only the primary REVEAL (0, 1) should be clicked; secondary (0, 1) is auto-marked X and skipped.
        self.assertEqual(backend.clicks, [(140, 60, "left")])
        self.assertTrue(any("skipping SECONDARY_REJECT (0, 1)" in msg for msg in logs.output))

    def test_transient_unsat_after_final_move_retries_into_perfect_clear(self) -> None:
        """A transient post-click contradiction before Perfect clear settles must retry, not abort."""
        from mv_solver.solver.base import UnsatisfiableBoardError

        geom = GridGeometry(2, 2, [0, 100, 200], [0, 100, 200])
        cells_play = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.CLUE, clue_value=1), Cell(1, 1, CellState.CLUE, clue_value=1)],
        ]
        st_play = GameState(
            GameStatus.PLAYING,
            DialogInfo(),
            HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=1, perfect_clears=3, perfect_clears_target=10),
            board=Board(2, 2, cells_play, geometry=geom),
        )
        # Simulated mid-animation transient frame that contradicts rules
        st_transient = GameState(
            GameStatus.PLAYING,
            DialogInfo(),
            HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=1, perfect_clears=3, perfect_clears_target=10),
            board=Board(2, 2, cells_play, geometry=geom),
        )
        st_clear = GameState(
            GameStatus.PERFECT_CLEAR,
            DialogInfo(
                kind=DialogKind.PERFECT_CLEAR,
                header_text="Perfect clear!",
                buttons={"Next Level": Rect(100, 140, 60, 20)},
            ),
            HudInfo(perfect_clears=4, perfect_clears_target=10),
        )

        class _TransientBackend:
            def __init__(self) -> None:
                self.clicks: list[tuple[int, int, str]] = []
                self.captures = 0

            def capture(self) -> Image.Image:
                self.captures += 1
                # Return distinct pixels after click so frame_wait sees change
                val = 0 if not self.clicks else min(255, self.captures * 30)
                return Image.new("RGB", (200, 200), (val, val, val))

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))

            def should_abort(self) -> bool:
                return False

        class _TransientReader:
            def __init__(self, backend: _TransientBackend) -> None:
                self.backend = backend
                self.post_click_reads = 0

            def read(self, _im: Image.Image) -> GameState:
                if not self.backend.clicks:
                    return st_play
                self.post_click_reads += 1
                # First post-click read is transient/contradictory; second settles onto Perfect clear!
                if self.post_click_reads == 1:
                    return st_transient
                return st_clear

        class _TransientSolver:
            def find_forced_moves(self, st: GameState, find_all: bool = True) -> list[Move]:
                if st is st_play:
                    return [Move(0, 1, Action.FLAG, reason="last mine")]
                raise UnsatisfiableBoardError("Initial board state contradicts active rules")

        backend = _TransientBackend()
        ctrl = SolverController(
            backend=backend,
            reader=_TransientReader(backend),
            solver=_TransientSolver(),  # type: ignore[arg-type]
        )
        with self.assertLogs("mv_solver.controller", level="WARNING") as logs:
            result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.0, solve_to=4, next_level_delay=0.0)

        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertEqual(result.puzzles_cleared, 1)
        self.assertEqual(backend.clicks, [(150, 50, "right")])
        self.assertTrue(any("Transient board contradiction" in msg for msg in logs.output))

    def test_obstructed_perfect_counter_waits_5s_up_to_twice_and_recovers(self) -> None:
        """When lower-right counter is obstructed (e.g. Steam toast), wait 5s up to twice."""
        from unittest.mock import patch

        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}

        # Case 1: Obstructed on initial capture and 1st retry, clears on 2nd 5s retry -> succeeds
        backend = _FakeBackend(5, 5, mines, init_rev, perfect_clears=5, start_on_perfect_clear=True)
        sleep_calls: list[float] = []

        class _ObstructedReader(_FakeReader):
            def __init__(self, b: _FakeBackend) -> None:
                super().__init__(b)
                self.waits_seen = 0

            def read(self, im: Image.Image) -> GameState:
                st = super().read(im)
                if len(sleep_calls) < 2:
                    st.hud.perfect_clears = None
                    st.hud.perfect_clears_target = None
                return st

        ctrl = SolverController(backend=backend, reader=_ObstructedReader(backend))
        with patch.object(ctrl, "_sleep_abortable", side_effect=lambda s: sleep_calls.append(s) or False):
            with patch("mv_solver.controller.time.sleep", return_value=None):
                res = ctrl.run(mode="batch", click_delay=0.0, solve_to=5, next_level_delay=0.0)
        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        self.assertEqual(sleep_calls, [5.0, 5.0])

        # Case 2: Still obstructed after 2 retries -> waits 5s twice and returns ERROR
        backend_perm = _FakeBackend(5, 5, mines, init_rev, perfect_clears=None, start_on_perfect_clear=True)
        sleep_calls_2: list[float] = []
        ctrl_perm = SolverController(backend=backend_perm, reader=_FakeReader(backend_perm))
        with patch.object(ctrl_perm, "_sleep_abortable", side_effect=lambda s: sleep_calls_2.append(s) or False):
            with patch("mv_solver.controller.time.sleep", return_value=None):
                res_perm = ctrl_perm.run(mode="batch", click_delay=0.0, solve_to=5, next_level_delay=0.0)
        self.assertEqual(res_perm.outcome, "ERROR")
        self.assertIn("counter", res_perm.message.lower())
        self.assertEqual(sleep_calls_2, [5.0, 5.0])

        # Case 3: ESC abort during the 5s counter wait stops immediately
        backend_abort = _FakeBackend(5, 5, mines, init_rev, perfect_clears=None, start_on_perfect_clear=True)
        ctrl_abort = SolverController(backend=backend_abort, reader=_FakeReader(backend_abort))
        with patch.object(ctrl_abort, "_sleep_abortable", return_value=True) as mock_sleep:
            with patch("mv_solver.controller.time.sleep", return_value=None):
                res_abort = ctrl_abort.run(mode="batch", click_delay=0.0, solve_to=5)
        self.assertEqual(res_abort.outcome, "ABORTED")
        mock_sleep.assert_called_once_with(5.0)

    def test_yellow_checkmark_clicked_instead_of_remaining_cells_real_screenshot(self) -> None:
        """When the yellow checkmark is visible, click it once instead of filling remaining cells."""
        chk_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")

        from mv_solver.vision.reader import ScreenReader

        chk_rect = ScreenReader().read(chk_im).finish_button
        assert chk_rect is not None

        class _CheckmarkBackend:
            def __init__(self) -> None:
                self.finished = False
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return pc_im if self.finished else chk_im

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                if (
                    button == "left"
                    and chk_rect.x <= x <= chk_rect.x + chk_rect.w
                    and chk_rect.y <= y <= chk_rect.y + chk_rect.h
                ):
                    self.finished = True

            def should_abort(self) -> bool:
                return False

        # 1. Dry-run reports the checkmark without clicking
        backend_dry = _CheckmarkBackend()
        ctrl_dry = SolverController(backend=backend_dry)
        res_dry = ctrl_dry.run(mode="batch", dry_run=True, click_delay=0.0)
        self.assertEqual(res_dry.outcome, "DRY_RUN")
        self.assertIn("checkmark", res_dry.message.lower())
        self.assertEqual(backend_dry.clicks, [])

        # 2. solve_to already satisfied (3/10) exits immediately without clicking
        backend_target = _CheckmarkBackend()
        ctrl_target = SolverController(backend=backend_target)
        res_target = ctrl_target.run(mode="batch", click_delay=0.0, solve_to=3)
        self.assertEqual(res_target.outcome, "PERFECT_CLEAR")
        self.assertEqual(backend_target.clicks, [])

        # 3. Live run clicks the yellow checkmark once instead of clicking the 5 remaining squares
        backend = _CheckmarkBackend()
        ctrl = SolverController(backend=backend)
        with self.assertLogs("mv_solver.controller", level="INFO") as logs:
            res = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        self.assertEqual(res.puzzles_cleared, 1)
        self.assertEqual(res.steps, 1)
        self.assertTrue(backend.finished)
        self.assertEqual(backend.clicks, [(*chk_rect.center, "left")])
        self.assertTrue(any("Yellow checkmark auto-finish" in msg for msg in logs.output))

    def test_yellow_checkmark_stops_batch_mid_execution_and_finishes(self) -> None:
        """If the yellow checkmark appears partway through a batch, stop early and click it."""
        chk_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")
        from mv_solver.vision.reader import ScreenReader

        chk_rect = ScreenReader().read(chk_im).finish_button
        assert chk_rect is not None

        geom = GridGeometry(2, 3, [0, 100, 200, 300], [0, 100, 200])
        cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED), Cell(0, 2, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED), Cell(1, 2, CellState.UNREVEALED)],
        ]
        st_play = GameState(
            GameStatus.PLAYING,
            DialogInfo(),
            HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=1, remaining_cells=5, puzzle_id="[V]2x3-1-1"),
            board=Board(2, 3, cells, geometry=geom),
        )
        st_chk = GameState(
            GameStatus.PLAYING,
            DialogInfo(),
            HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=0, remaining_cells=4, puzzle_id="[V]2x3-1-1"),
            board=Board(2, 3, cells, geometry=geom),
            finish_button=chk_rect,
        )
        st_pc = GameState(
            GameStatus.PERFECT_CLEAR,
            DialogInfo(DialogKind.PERFECT_CLEAR, header_text="Perfect clear!"),
            HudInfo(rules=[RuleId.V], total_mines=1, remaining_mines=0, remaining_cells=0, puzzle_id="[V]2x3-1-1"),
        )

        class _MidBatchCheckmarkBackend:
            def __init__(self) -> None:
                self.phase = "play"  # play -> checkmark -> perfect
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                if self.phase == "play":
                    return Image.new("RGB", chk_im.size, (0, 0, 0))
                if self.phase == "checkmark":
                    return chk_im
                return pc_im

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                if self.phase == "play":
                    self.phase = "checkmark"
                elif (
                    self.phase == "checkmark"
                    and button == "left"
                    and chk_rect.x <= x <= chk_rect.x + chk_rect.w
                    and chk_rect.y <= y <= chk_rect.y + chk_rect.h
                ):
                    self.phase = "perfect"

            def should_abort(self) -> bool:
                return False

        class _MidBatchReader:
            def __init__(self, backend: _MidBatchCheckmarkBackend) -> None:
                self.backend = backend

            def read(self, _im: Image.Image) -> GameState:
                return {"play": st_play, "checkmark": st_chk, "perfect": st_pc}[self.backend.phase]

        class _FiveMoveSolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                return [
                    Move(0, 1, Action.FLAG, reason="last mine"),
                    Move(0, 2, Action.REVEAL, reason="safe"),
                    Move(1, 0, Action.REVEAL, reason="safe"),
                    Move(1, 1, Action.REVEAL, reason="safe"),
                    Move(1, 2, Action.REVEAL, reason="safe"),
                ]

        backend = _MidBatchCheckmarkBackend()
        ctrl = SolverController(
            backend=backend,
            reader=_MidBatchReader(backend),  # type: ignore[arg-type]
            solver=_FiveMoveSolver(),  # type: ignore[arg-type]
        )
        with self.assertLogs("mv_solver.controller", level="INFO") as logs:
            res = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)

        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        self.assertEqual(res.puzzles_cleared, 1)
        # Click 1: first move (0, 1); then batch aborted early; Click 2: yellow checkmark!
        self.assertEqual(backend.clicks, [(150, 50, "right"), (*chk_rect.center, "left")])
        self.assertTrue(any("detected mid-batch" in msg for msg in logs.output))

    def test_yellow_checkmark_stuck_falls_back_to_normal_moves(self) -> None:
        """If clicking the yellow checkmark twice does not complete the board, fall back to cell moves."""
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev)
        stuck_chk = Rect(660, 40, 45, 45)
        orig_click = backend.click

        def _click_ignore_stuck_chk(x: int, y: int, button: str) -> None:
            if (
                stuck_chk.x <= x <= stuck_chk.x + stuck_chk.w
                and stuck_chk.y <= y <= stuck_chk.y + stuck_chk.h
            ):
                backend.clicks.append((x, y, button))
                return
            orig_click(x, y, button)

        backend.click = _click_ignore_stuck_chk  # type: ignore[method-assign]

        class _StuckCheckmarkReader(_FakeReader):
            def read(self, im: Image.Image) -> GameState:
                st = super().read(im)
                if st.status == GameStatus.PLAYING:
                    st.finish_button = stuck_chk
                return st

        ctrl = SolverController(backend=backend, reader=_StuckCheckmarkReader(backend))
        with self.assertLogs("mv_solver.controller", level="WARNING") as logs:
            res = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.0)

        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        self.assertFalse(backend.failed)
        self.assertEqual(backend.flagged, mines)
        # First 2 clicks tried the stuck checkmark, then fell back to normal solving
        self.assertEqual(backend.clicks[:2], [(*stuck_chk.center, "left")] * 2)
        self.assertTrue(any("falling back to normal cell moves" in msg for msg in logs.output))

    def test_mid_batch_checkmark_check_only_runs_when_remaining_all_mines_or_all_safe(self) -> None:
        """Batch mode skips checkmark checks until est_rem_mines == 0 or est_rem_mines == est_rem_cells."""
        chk_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")
        from mv_solver.vision.reader import ScreenReader

        chk_rect = ScreenReader().read(chk_im).finish_button
        assert chk_rect is not None

        geom = GridGeometry(2, 3, [0, 100, 200, 300], [0, 100, 200])
        cells = [
            [Cell(0, 0, CellState.CLUE, clue_value=1), Cell(0, 1, CellState.UNREVEALED), Cell(0, 2, CellState.UNREVEALED)],
            [Cell(1, 0, CellState.UNREVEALED), Cell(1, 1, CellState.UNREVEALED), Cell(1, 2, CellState.UNREVEALED)],
        ]

        scenarios = [
            (
                "all_safe_remaining",
                2,  # rem_mines=2, rem_cells=5 -> after 2 FLAGs: 0/3 remaining
                [
                    Move(0, 1, Action.FLAG, reason="mine1"),
                    Move(0, 2, Action.FLAG, reason="mine2"),
                    Move(1, 0, Action.REVEAL, reason="safe1"),
                    Move(1, 1, Action.REVEAL, reason="safe2"),
                    Move(1, 2, Action.REVEAL, reason="safe3"),
                ],
                [(150, 50, "right"), (250, 50, "right"), (*chk_rect.center, "left")],
            ),
            (
                "all_mines_remaining",
                3,  # rem_mines=3, rem_cells=5 -> after 2 REVEALs: 3/3 remaining
                [
                    Move(0, 1, Action.REVEAL, reason="safe1"),
                    Move(0, 2, Action.REVEAL, reason="safe2"),
                    Move(1, 0, Action.FLAG, reason="mine1"),
                    Move(1, 1, Action.FLAG, reason="mine2"),
                    Move(1, 2, Action.FLAG, reason="mine3"),
                ],
                [(150, 50, "left"), (250, 50, "left"), (*chk_rect.center, "left")],
            ),
        ]

        for label, rem_mines, batch_moves, expected_clicks in scenarios:
            with self.subTest(case=label):
                st_play = GameState(
                    GameStatus.PLAYING,
                    DialogInfo(),
                    HudInfo(
                        rules=[RuleId.V],
                        total_mines=rem_mines,
                        remaining_mines=rem_mines,
                        remaining_cells=5,
                        puzzle_id="[V]2x3-test",
                    ),
                    board=Board(2, 3, cells, geometry=geom),
                )
                st_chk = GameState(
                    GameStatus.PLAYING,
                    DialogInfo(),
                    HudInfo(
                        rules=[RuleId.V],
                        total_mines=rem_mines,
                        remaining_mines=0 if label == "all_safe_remaining" else rem_mines,
                        remaining_cells=3,
                        puzzle_id="[V]2x3-test",
                    ),
                    board=Board(2, 3, cells, geometry=geom),
                    finish_button=chk_rect,
                )
                st_pc = GameState(
                    GameStatus.PERFECT_CLEAR,
                    DialogInfo(DialogKind.PERFECT_CLEAR, header_text="Perfect clear!"),
                    HudInfo(rules=[RuleId.V], total_mines=rem_mines, remaining_mines=0, remaining_cells=0),
                )

                class _HeuristicBackend:
                    def __init__(self) -> None:
                        self.phase = "play"
                        self.clicks: list[tuple[int, int, str]] = []

                    def capture(self) -> Image.Image:
                        if self.phase == "play":
                            v = len(self.clicks) * 20
                            return Image.new("RGB", chk_im.size, (v, v, v))
                        if self.phase == "checkmark":
                            return chk_im
                        return pc_im

                    def click(self, x: int, y: int, button: str) -> None:
                        self.clicks.append((x, y, button))
                        if self.phase == "play" and len(self.clicks) >= 2:
                            self.phase = "checkmark"
                        elif (
                            self.phase == "checkmark"
                            and button == "left"
                            and chk_rect.x <= x <= chk_rect.x + chk_rect.w
                            and chk_rect.y <= y <= chk_rect.y + chk_rect.h
                        ):
                            self.phase = "perfect"

                    def should_abort(self) -> bool:
                        return False

                class _HeuristicReader:
                    def __init__(self, b: _HeuristicBackend) -> None:
                        self.b = b
                        self.finish_checks = 0

                    def read(self, _im: Image.Image) -> GameState:
                        return {"play": st_play, "checkmark": st_chk, "perfect": st_pc}[self.b.phase]

                    def has_finish_button(self, _im: Image.Image) -> bool:
                        self.finish_checks += 1
                        return self.b.phase == "checkmark"

                class _BatchSolver:
                    def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                        return list(batch_moves)

                backend = _HeuristicBackend()
                reader = _HeuristicReader(backend)
                ctrl = SolverController(
                    backend=backend,
                    reader=reader,  # type: ignore[arg-type]
                    solver=_BatchSolver(),  # type: ignore[arg-type]
                )
                res = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)

                self.assertEqual(res.outcome, "PERFECT_CLEAR")
                self.assertEqual(backend.clicks, expected_clicks)
                # Not checked after click #1 (still mixed mines/safe); checked once after click #2
                self.assertEqual(reader.finish_checks, 1)


if __name__ == "__main__":
    unittest.main()
