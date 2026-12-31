"""Headless unit tests for the GUI core (state, logging, worker, and CLI hook)."""

from __future__ import annotations

import logging
import queue
import threading
import unittest
from pathlib import Path
from unittest import mock

from mv_solver.cli import build_parser, main
from mv_solver.controller import RunResult, Win32Backend
from mv_solver.gui.log_handler import QueueLogHandler
from mv_solver.gui.state import (
    GameTarget,
    RunConfig,
    RunMode,
    dispatch_run,
    format_run_summary,
    validate_config,
)
from mv_solver.gui.worker import SolverWorker, WorkerEvent
from mv_solver.models import Rect
from mv_solver.win32.window import WindowInfo, Win32Error


def _drain_events(q: queue.Queue[WorkerEvent]) -> list[WorkerEvent]:
    items: list[WorkerEvent] = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            break
    return items


class TestRunConfigAndDispatch(unittest.TestCase):
    def test_game_target_to_game_arg(self) -> None:
        self.assertIsNone(GameTarget.AUTO.to_game_arg())
        self.assertEqual(GameTarget.MV1.to_game_arg(), 1)
        self.assertEqual(GameTarget.MV2.to_game_arg(), 2)

    def test_validate_config_bounds(self) -> None:
        validate_config(RunConfig())
        validate_config(RunConfig(run_mode=RunMode.SOLVE_N, count=1))
        validate_config(RunConfig(run_mode=RunMode.SOLVE_N, count=20))
        validate_config(RunConfig(run_mode=RunMode.SOLVE_TO_N, target_clears=1))
        validate_config(RunConfig(run_mode=RunMode.SOLVE_TO_N, target_clears=20))

        for bad in (
            RunConfig(run_mode=RunMode.SOLVE_N, count=0),
            RunConfig(run_mode=RunMode.SOLVE_N, count=21),
            RunConfig(run_mode=RunMode.SOLVE_TO_N, target_clears=0),
            RunConfig(run_mode=RunMode.SOLVE_TO_N, target_clears=21),
            RunConfig(click_mode="invalid"),
            RunConfig(click_delay=-0.1),
            RunConfig(max_steps=0),
        ):
            with self.subTest(config=bad):
                with self.assertRaises(ValueError):
                    validate_config(bad)

    def test_dispatch_run_all_five_modes(self) -> None:
        ctrl = mock.MagicMock()
        dummy = RunResult(outcome="PERFECT_CLEAR", steps=3, puzzles_cleared=1, message="ok")
        ctrl.run.return_value = dummy
        ctrl.run_autocomplete.return_value = dummy
        ctrl.run_fullauto.return_value = dummy

        common = {
            "mode": "single",
            "dry_run": True,
            "click_delay": 0.25,
            "max_steps": 50,
            "debug_dir": Path("dbg"),
        }

        dispatch_run(
            ctrl,
            RunConfig(
                run_mode=RunMode.SINGLE,
                click_mode="single",
                dry_run=True,
                click_delay=0.25,
                max_steps=50,
                debug_dir=Path("dbg"),
            ),
        )
        ctrl.run.assert_called_with(**common, solve_count=None, solve_to=None)

        dispatch_run(
            ctrl,
            RunConfig(
                run_mode=RunMode.SOLVE_N,
                count=7,
                click_mode="single",
                dry_run=True,
                click_delay=0.25,
                max_steps=50,
                debug_dir=Path("dbg"),
            ),
        )
        ctrl.run.assert_called_with(**common, solve_count=7, solve_to=None)

        dispatch_run(
            ctrl,
            RunConfig(
                run_mode=RunMode.SOLVE_TO_N,
                target_clears=12,
                click_mode="single",
                dry_run=True,
                click_delay=0.25,
                max_steps=50,
                debug_dir=Path("dbg"),
            ),
        )
        ctrl.run.assert_called_with(**common, solve_count=None, solve_to=12)

        dispatch_run(
            ctrl,
            RunConfig(
                run_mode=RunMode.AUTOCOMPLETE,
                click_mode="single",
                dry_run=True,
                click_delay=0.25,
                max_steps=50,
                debug_dir=Path("dbg"),
            ),
        )
        ctrl.run_autocomplete.assert_called_once_with(**common)

        dispatch_run(
            ctrl,
            RunConfig(
                run_mode=RunMode.FULLAUTO,
                click_mode="single",
                dry_run=True,
                click_delay=0.25,
                max_steps=50,
                debug_dir=Path("dbg"),
            ),
        )
        ctrl.run_fullauto.assert_called_once_with(**common)

    def test_format_run_summary(self) -> None:
        s1 = format_run_summary(
            RunConfig(run_mode=RunMode.SINGLE),
            RunResult(outcome="PERFECT_CLEAR", steps=12, puzzles_cleared=1, message="Done!"),
        )
        self.assertIn("PERFECT_CLEAR", s1)
        self.assertIn("12 steps, 1 cleared", s1)
        self.assertIn("Done!", s1)

        s2 = format_run_summary(
            RunConfig(run_mode=RunMode.AUTOCOMPLETE),
            RunResult(
                outcome="AUTOCOMPLETE_DONE",
                sections_attempted=4,
                sections_completed=3,
                sections_failed=1,
                puzzles_cleared=10,
                message="page done",
            ),
        )
        self.assertIn("4 attempted, 3 completed, 1 failed, 10 cleared", s2)

        s3 = format_run_summary(
            RunConfig(run_mode=RunMode.FULLAUTO),
            RunResult(
                outcome="FULLAUTO_DONE",
                nav_sections_visited=2,
                sections_attempted=5,
                sections_completed=5,
                sections_failed=0,
                puzzles_cleared=20,
                message="all done",
            ),
        )
        self.assertIn("2 nav section(s)", s3)
        self.assertIn("5 attempted, 5 completed, 0 failed, 20 cleared", s3)


class TestQueueLogHandler(unittest.TestCase):
    def test_captures_levels_and_multiline_and_drains(self) -> None:
        handler = QueueLogHandler(maxsize=10)
        test_logger = logging.getLogger("mv_solver.test_gui_log")
        test_logger.setLevel(logging.DEBUG)
        test_logger.propagate = False
        test_logger.addHandler(handler)
        try:
            test_logger.info("Line 1\n  .  .\n  1  F")
            test_logger.warning("Heads up")
            test_logger.error("Boom")
        finally:
            test_logger.removeHandler(handler)

        first_two = handler.drain(2)
        self.assertEqual(len(first_two), 2)
        self.assertEqual(first_two[0].levelname, "INFO")
        self.assertIn("  .  .\n  1  F", first_two[0].text)
        self.assertEqual(first_two[1].levelname, "WARNING")

        rest = handler.drain(10)
        self.assertEqual(len(rest), 1)
        self.assertEqual(rest[0].levelname, "ERROR")
        self.assertIn("Boom", rest[0].text)

    def test_overflow_drops_oldest_without_blocking(self) -> None:
        handler = QueueLogHandler(maxsize=2)
        test_logger = logging.getLogger("mv_solver.test_gui_overflow")
        test_logger.setLevel(logging.INFO)
        test_logger.propagate = False
        test_logger.addHandler(handler)
        try:
            test_logger.info("msg-1")
            test_logger.info("msg-2")
            test_logger.info("msg-3")
        finally:
            test_logger.removeHandler(handler)

        entries = handler.drain(10)
        self.assertEqual(len(entries), 2)
        self.assertIn("msg-2", entries[0].text)
        self.assertIn("msg-3", entries[1].text)


class TestSolverWorker(unittest.TestCase):
    def test_worker_disables_backend_hotkey_and_closes_on_success(self) -> None:
        events: queue.Queue[WorkerEvent] = queue.Queue()
        seen_kwargs: dict[str, object] = {}
        closed = threading.Event()

        class _FakeBackend:
            def close(self) -> None:
                closed.set()

        class _FakeController:
            def __init__(self, backend) -> None:
                self.backend = backend

            def run(self, **_kwargs) -> RunResult:
                return RunResult(outcome="PERFECT_CLEAR", steps=4, puzzles_cleared=1, message="ok")

        def backend_factory(**kwargs):
            seen_kwargs.update(kwargs)
            return _FakeBackend()

        worker = SolverWorker(
            events,
            backend_factory=backend_factory,
            controller_factory=_FakeController,
        )
        worker.start(RunConfig(game=GameTarget.MV2, run_mode=RunMode.SINGLE))
        worker.wait(timeout=2.0)

        self.assertEqual(seen_kwargs["game"], 2)
        self.assertIsNone(seen_kwargs["abort_hotkey"])
        self.assertTrue(isinstance(seen_kwargs["stop_event"], threading.Event))
        self.assertTrue(closed.is_set())

        ev_list = _drain_events(events)
        self.assertEqual([e.kind for e in ev_list], ["STARTED", "FINISHED"])
        assert ev_list[1].result is not None
        self.assertEqual(ev_list[1].result.outcome, "PERFECT_CLEAR")

    def test_worker_reports_win32_error_cleanly(self) -> None:
        events: queue.Queue[WorkerEvent] = queue.Queue()

        def failing_factory(**_kwargs):
            raise Win32Error("Multiple Minesweeper Variants windows found")

        worker = SolverWorker(events, backend_factory=failing_factory)
        with self.assertLogs("mv_solver.gui", level="ERROR"):
            worker.start(RunConfig(game=GameTarget.AUTO))
            worker.wait(timeout=2.0)

        ev_list = _drain_events(events)
        self.assertEqual([e.kind for e in ev_list], ["STARTED", "ERROR"])
        self.assertIn("Multiple Minesweeper Variants", ev_list[1].error)

    def test_worker_request_stop_aborts_and_propagates_reason(self) -> None:
        events: queue.Queue[WorkerEvent] = queue.Queue()
        entered_run = threading.Event()
        closed = threading.Event()

        class _FakeBackend:
            def __init__(self, stop_event: threading.Event) -> None:
                self.stop_event = stop_event
                self.reason: str | None = None

            def request_stop(self, reason: str = "stop requested") -> None:
                if self.reason is None:
                    self.reason = reason
                self.stop_event.set()

            def close(self) -> None:
                closed.set()

        class _BlockingController:
            def __init__(self, backend: _FakeBackend) -> None:
                self.backend = backend

            def run(self, **_kwargs) -> RunResult:
                entered_run.set()
                self.backend.stop_event.wait(2.0)
                return RunResult(
                    outcome="ABORTED",
                    message=f"Aborted by user ({self.backend.reason}).",
                )

        def backend_factory(**kwargs):
            return _FakeBackend(stop_event=kwargs["stop_event"])

        worker = SolverWorker(
            events,
            backend_factory=backend_factory,
            controller_factory=_BlockingController,
        )
        worker.start(RunConfig(run_mode=RunMode.SINGLE))
        self.assertTrue(entered_run.wait(1.0))

        # Starting a second run while active must fail.
        with self.assertRaises(RuntimeError):
            worker.start(RunConfig(run_mode=RunMode.SINGLE))

        self.assertTrue(worker.request_stop("hotkey Ctrl+Alt+Shift+Q pressed"))
        worker.wait(timeout=2.0)
        self.assertTrue(closed.is_set())

        ev_list = _drain_events(events)
        self.assertEqual([e.kind for e in ev_list], ["STARTED", "STOP_REQUESTED", "FINISHED"])
        assert ev_list[2].result is not None
        self.assertEqual(ev_list[2].result.outcome, "ABORTED")
        self.assertIn("hotkey Ctrl+Alt+Shift+Q pressed", ev_list[2].result.message)

    def test_worker_closes_backend_on_unexpected_exception(self) -> None:
        events: queue.Queue[WorkerEvent] = queue.Queue()
        closed = threading.Event()

        class _FakeBackend:
            def close(self) -> None:
                closed.set()

        class _BoomController:
            def __init__(self, backend) -> None:
                self.backend = backend

            def run(self, **_kwargs) -> RunResult:
                raise RuntimeError("kaboom")

        worker = SolverWorker(
            events,
            backend_factory=lambda **_kw: _FakeBackend(),
            controller_factory=_BoomController,
        )
        with self.assertLogs("mv_solver.gui", level="ERROR"):
            worker.start(RunConfig())
            worker.wait(timeout=2.0)

        self.assertTrue(closed.is_set())
        ev_list = _drain_events(events)
        self.assertEqual([e.kind for e in ev_list], ["STARTED", "ERROR"])
        self.assertIn("kaboom", ev_list[1].error)


class TestWin32BackendRequestStop(unittest.TestCase):
    def test_request_stop_sets_event_and_preserves_first_reason(self) -> None:
        fake_win = WindowInfo(
            hwnd=1, class_name="Engine", caption="Minesweeper Variants 2", client_rect=Rect(0, 0, 800, 600)
        )
        with (
            mock.patch("mv_solver.win32.window.enable_dpi_awareness"),
            mock.patch("mv_solver.win32.window.find_game_window", return_value=fake_win),
            mock.patch("mv_solver.win32.window.bring_to_foreground"),
            mock.patch("mv_solver.controller.time.sleep"),
            mock.patch("mv_solver.win32.input_driver.is_escape_pressed", return_value=False),
        ):
            backend = Win32Backend(abort_hotkey=None)
            self.assertFalse(backend.should_abort())
            backend.request_stop("Stop button clicked")
            backend.request_stop("window closed")
            self.assertTrue(backend.stop_event.is_set())
            self.assertTrue(backend.should_abort())
            self.assertEqual(backend.abort_reason(), "Stop button clicked")


class TestCliGuiSubcommand(unittest.TestCase):
    def test_gui_subcommand_delegates_to_gui_main(self) -> None:
        args = build_parser().parse_args(["gui"])
        self.assertEqual(args.command, "gui")
        with mock.patch("mv_solver.gui.main", return_value=0) as mock_gui_main:
            rc = main(["gui"])
        self.assertEqual(rc, 0)
        mock_gui_main.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
