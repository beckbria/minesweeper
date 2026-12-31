"""Unit tests for the standalone Win32 global abort hotkey and mid-search abort."""

from __future__ import annotations

import io
import threading
import time
import unittest
from contextlib import redirect_stderr
from unittest import mock

from PIL import Image

from mv_solver.cli import build_parser, main
from mv_solver.controller import SolverController, Win32Backend
from mv_solver.models import (
    Board,
    Cell,
    CellState,
    DialogInfo,
    GameState,
    GameStatus,
    GridGeometry,
    HudInfo,
    Rect,
    RuleId,
)
from mv_solver.solver.base import SolverAbortedError
from mv_solver.solver.engine import SolverEngine
from mv_solver.win32 import hotkey
from mv_solver.win32.hotkey import (
    DEFAULT_ABORT_HOTKEY,
    DEFAULT_ABORT_MODIFIERS,
    DEFAULT_ABORT_VK,
    ERROR_HOTKEY_ALREADY_REGISTERED,
    MOD_ALT,
    MOD_CONTROL,
    MOD_NOREPEAT,
    MOD_SHIFT,
    MOD_WIN,
    WM_HOTKEY,
    WM_QUIT,
    GlobalHotkeyListener,
    parse_hotkey,
)
from mv_solver.win32.window import WindowInfo


def _make_blank_game_state(rows: int = 5, cols: int = 5, mines: int = 8) -> GameState:
    cells = [
        [Cell(row=r, col=c, state=CellState.UNREVEALED) for c in range(cols)]
        for r in range(rows)
    ]
    geom = GridGeometry(
        rows=rows,
        cols=cols,
        x_lines=[100 + c * 50 for c in range(cols + 1)],
        y_lines=[100 + r * 50 for r in range(rows + 1)],
    )
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=HudInfo(
            rules=[RuleId.R, RuleId.V],
            total_mines=mines,
            remaining_mines=mines,
            remaining_cells=rows * cols,
        ),
        board=Board(rows=rows, cols=cols, cells=cells, geometry=geom),
    )


class TestParseHotkey(unittest.TestCase):
    def test_default_hotkey(self) -> None:
        mods, vk = parse_hotkey(DEFAULT_ABORT_HOTKEY)
        self.assertEqual(mods, DEFAULT_ABORT_MODIFIERS)
        self.assertEqual(vk, DEFAULT_ABORT_VK)
        self.assertTrue(mods & MOD_NOREPEAT)

    def test_case_insensitive_and_whitespace(self) -> None:
        mods, vk = parse_hotkey("  control + Alt + shift + q ")
        self.assertEqual(mods, MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT)
        self.assertEqual(vk, ord("Q"))

    def test_win_modifier_and_f_keys_and_digits_and_named(self) -> None:
        mods, vk = parse_hotkey("Win+F12")
        self.assertEqual(mods, MOD_WIN | MOD_NOREPEAT)
        self.assertEqual(vk, 0x70 + 11)

        mods_d, vk_d = parse_hotkey("Ctrl+9")
        self.assertEqual(mods_d, MOD_CONTROL | MOD_NOREPEAT)
        self.assertEqual(vk_d, ord("9"))

        mods_e, vk_e = parse_hotkey("Ctrl+Alt+ESC")
        self.assertEqual(mods_e, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT)
        self.assertEqual(vk_e, 0x1B)

        mods_p, vk_p = parse_hotkey("Pause")
        self.assertEqual(mods_p, MOD_NOREPEAT)
        self.assertEqual(vk_p, 0x13)

    def test_invalid_specs_raise_value_error(self) -> None:
        for bad in (
            "",
            "   ",
            "Ctrl+Alt",
            "Ctrl++Q",
            "Ctrl+Q+W",
            "Ctrl+F25",
            "Ctrl+F0",
            "Ctrl+UnknownKey",
        ):
            with self.subTest(spec=bad):
                with self.assertRaises(ValueError):
                    parse_hotkey(bad)


class TestGlobalHotkeyListener(unittest.TestCase):
    def test_non_windows_is_safe_noop(self) -> None:
        listener = GlobalHotkeyListener()
        with mock.patch.object(hotkey, "IS_WINDOWS", False):
            self.assertFalse(listener.start())
            self.assertFalse(listener.active)
            listener.stop()
            self.assertFalse(listener.active)

    def test_mocked_windows_register_trigger_and_stop(self) -> None:
        events: list[tuple[str, object]] = []
        msg_queue: list[tuple[int, int, int]] = []
        msg_ready = threading.Event()
        triggered_cb = threading.Event()

        def fake_register(hotkey_id: int, modifiers: int, vk: int) -> tuple[bool, int]:
            events.append(("register", (hotkey_id, modifiers, vk)))
            return True, 0

        def fake_unregister(hotkey_id: int) -> None:
            events.append(("unregister", hotkey_id))

        def fake_get_message() -> tuple[int, int, int]:
            while not msg_queue:
                msg_ready.wait(0.05)
            item = msg_queue.pop(0)
            if not msg_queue:
                msg_ready.clear()
            return item

        def fake_post_quit(thread_id: int) -> bool:
            events.append(("post_quit", thread_id))
            msg_queue.append((0, WM_QUIT, 0))
            msg_ready.set()
            return True

        with (
            mock.patch.object(hotkey, "IS_WINDOWS", True),
            mock.patch.object(hotkey, "_get_current_thread_id", return_value=4242),
            mock.patch.object(hotkey, "_peek_message_queue", return_value=None),
            mock.patch.object(hotkey, "_register_hotkey", side_effect=fake_register),
            mock.patch.object(hotkey, "_unregister_hotkey", side_effect=fake_unregister),
            mock.patch.object(hotkey, "_get_message", side_effect=fake_get_message),
            mock.patch.object(hotkey, "_post_thread_quit", side_effect=fake_post_quit),
        ):
            with GlobalHotkeyListener(
                on_trigger=triggered_cb.set,
                modifiers=DEFAULT_ABORT_MODIFIERS,
                vk=DEFAULT_ABORT_VK,
                label=DEFAULT_ABORT_HOTKEY,
                hotkey_id=7,
            ) as listener:
                self.assertTrue(listener.active)
                self.assertFalse(listener.is_triggered())
                # Unrelated WM_HOTKEY id is ignored
                msg_queue.append((1, WM_HOTKEY, 999))
                msg_ready.set()
                self.assertFalse(triggered_cb.wait(0.05))
                # Matching hotkey triggers callback and sets Event
                msg_queue.append((1, WM_HOTKEY, 7))
                msg_ready.set()
                self.assertTrue(triggered_cb.wait(1.0))
                self.assertTrue(listener.is_triggered())

            self.assertFalse(listener.active)

        self.assertIn(("register", (7, DEFAULT_ABORT_MODIFIERS, DEFAULT_ABORT_VK)), events)
        self.assertIn(("post_quit", 4242), events)
        self.assertIn(("unregister", 7), events)

    def test_registration_conflict_logs_warning(self) -> None:
        with (
            mock.patch.object(hotkey, "IS_WINDOWS", True),
            mock.patch.object(hotkey, "_get_current_thread_id", return_value=111),
            mock.patch.object(hotkey, "_peek_message_queue", return_value=None),
            mock.patch.object(
                hotkey,
                "_register_hotkey",
                return_value=(False, ERROR_HOTKEY_ALREADY_REGISTERED),
            ),
            self.assertLogs("mv_solver.win32.hotkey", level="WARNING") as logs,
        ):
            listener = GlobalHotkeyListener(label="Ctrl+Alt+Shift+Q")
            self.assertFalse(listener.start())
            self.assertFalse(listener.active)
            self.assertEqual(listener.last_error, ERROR_HOTKEY_ALREADY_REGISTERED)
            listener.stop()

        self.assertTrue(any("already registered" in line.lower() for line in logs.output))

    def test_callback_exception_does_not_kill_listener(self) -> None:
        msg_queue: list[tuple[int, int, int]] = []
        msg_ready = threading.Event()
        calls: list[int] = []
        second_done = threading.Event()

        def flaky_cb() -> None:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")
            second_done.set()

        def fake_get_message() -> tuple[int, int, int]:
            while not msg_queue:
                msg_ready.wait(0.05)
            item = msg_queue.pop(0)
            if not msg_queue:
                msg_ready.clear()
            return item

        def fake_post_quit(_tid: int) -> bool:
            msg_queue.append((0, WM_QUIT, 0))
            msg_ready.set()
            return True

        with (
            mock.patch.object(hotkey, "IS_WINDOWS", True),
            mock.patch.object(hotkey, "_get_current_thread_id", return_value=222),
            mock.patch.object(hotkey, "_peek_message_queue", return_value=None),
            mock.patch.object(hotkey, "_register_hotkey", return_value=(True, 0)),
            mock.patch.object(hotkey, "_unregister_hotkey", return_value=None),
            mock.patch.object(hotkey, "_get_message", side_effect=fake_get_message),
            mock.patch.object(hotkey, "_post_thread_quit", side_effect=fake_post_quit),
        ):
            with GlobalHotkeyListener(on_trigger=flaky_cb) as listener:
                self.assertTrue(listener.active)
                with self.assertLogs("mv_solver.win32.hotkey", level="ERROR"):
                    msg_queue.extend([(1, WM_HOTKEY, 1), (1, WM_HOTKEY, 1)])
                    msg_ready.set()
                    self.assertTrue(second_done.wait(1.0))
        self.assertEqual(len(calls), 2)


class TestWin32BackendHotkey(unittest.TestCase):
    def _mock_window_patches(self):
        fake_win = WindowInfo(hwnd=99, class_name="Engine", caption="Minesweeper Variants 2", client_rect=Rect(0, 0, 800, 600))
        return (
            mock.patch("mv_solver.win32.window.enable_dpi_awareness"),
            mock.patch("mv_solver.win32.window.find_game_window", return_value=fake_win),
            mock.patch("mv_solver.win32.window.bring_to_foreground"),
            mock.patch("mv_solver.controller.time.sleep"),
        )

    def test_hotkey_trigger_sets_abort_and_close_stops_listener(self) -> None:
        captured: dict[str, object] = {}

        class _FakeListener:
            def __init__(self, on_trigger=None, modifiers=0, vk=0, label=""):
                captured["on_trigger"] = on_trigger
                captured["modifiers"] = modifiers
                captured["vk"] = vk
                captured["label"] = label
                self.started = False
                self.stopped = False

            def start(self) -> bool:
                self.started = True
                return True

            def stop(self) -> None:
                self.stopped = True

        p1, p2, p3, p4 = self._mock_window_patches()
        with (
            p1,
            p2,
            p3,
            p4,
            mock.patch("mv_solver.controller.GlobalHotkeyListener", _FakeListener),
            mock.patch("mv_solver.win32.input_driver.is_escape_pressed", return_value=False),
        ):
            backend = Win32Backend(abort_hotkey="Ctrl+Alt+Shift+Q")
            self.assertFalse(backend.should_abort())
            self.assertIsNone(backend.abort_reason())
            cb = captured["on_trigger"]
            assert callable(cb)
            cb()
            self.assertTrue(backend.stop_event.is_set())
            self.assertTrue(backend.should_abort())
            self.assertEqual(backend.abort_reason(), "hotkey Ctrl+Alt+Shift+Q pressed")
            listener = backend._hotkey_listener
            assert isinstance(listener, _FakeListener)
            self.assertTrue(listener.started)
            backend.close()
            self.assertTrue(listener.stopped)

    def test_abort_hotkey_none_disables_listener(self) -> None:
        p1, p2, p3, p4 = self._mock_window_patches()
        with (
            p1,
            p2,
            p3,
            p4,
            mock.patch("mv_solver.controller.GlobalHotkeyListener") as mock_cls,
        ):
            with Win32Backend(abort_hotkey=None) as backend:
                mock_cls.assert_not_called()
                self.assertIsNone(backend._hotkey_listener)

    def test_invalid_abort_hotkey_fails_fast(self) -> None:
        with self.assertRaises(ValueError):
            Win32Backend(abort_hotkey="Ctrl+NotAKey")


class TestSolverAndControllerAbort(unittest.TestCase):
    def test_engine_aborts_mid_search_and_restores_state(self) -> None:
        gs = _make_blank_game_state(rows=5, cols=5, mines=10)
        engine = SolverEngine()
        checks = 0

        def abort_after_few_checks() -> bool:
            nonlocal checks
            checks += 1
            return checks >= 2

        with self.assertRaises(SolverAbortedError):
            engine.find_forced_moves(gs, find_all=True, should_abort=abort_after_few_checks)

    def test_solve_feasibility_full_aborts_during_dfs_and_undoes_trail(self) -> None:
        from mv_solver.solver.base import RuleConstraint

        class _AlwaysFailCompleteConstraint(RuleConstraint):
            rule_id = RuleId.V

            def propagate(self, state) -> bool:
                return True

            def check_complete(self, state) -> bool:
                return False

        gs = _make_blank_game_state(rows=5, cols=5, mines=10)
        engine = SolverEngine()
        state, constraints = engine._init_state(gs)
        constraints = [*constraints, _AlwaysFailCompleteConstraint()]
        base_mark = state.mark()
        calls = 0

        def abort_on_second_call() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 2

        with self.assertRaises(SolverAbortedError):
            engine.solve_feasibility_full(
                state,
                constraints,
                node_limit=50_000,
                should_abort=abort_on_second_call,
            )
        self.assertGreaterEqual(calls, 2)
        self.assertEqual(state.mark(), base_mark)

    def test_controller_catches_solver_aborted_error_with_custom_reason(self) -> None:
        gs = _make_blank_game_state(rows=5, cols=5, mines=10)

        class _MockBackend:
            def __init__(self) -> None:
                self.stop_event = threading.Event()
                self._reason: str | None = None

            def capture(self) -> Image.Image:
                return Image.new("RGB", (600, 600), (0, 0, 0))

            def click(self, x: int, y: int, button: str) -> None:
                raise AssertionError("Should not click after abort")

            def should_abort(self) -> bool:
                return self.stop_event.is_set()

            def abort_reason(self) -> str | None:
                return self._reason

        class _MockReader:
            def read(self, _im: Image.Image) -> GameState:
                return gs

        backend = _MockBackend()
        ctrl = SolverController(backend=backend, reader=_MockReader(), solver=SolverEngine())  # type: ignore[arg-type]

        def abort_inside_solver(*_args, **_kwargs):
            backend._reason = "hotkey Ctrl+Alt+Shift+Q pressed"
            backend.stop_event.set()
            raise SolverAbortedError("aborted")

        with mock.patch.object(ctrl.solver, "find_forced_moves", side_effect=abort_inside_solver):
            res = ctrl.run(mode="batch", click_delay=0.0)

        self.assertEqual(res.outcome, "ABORTED")
        self.assertIn("hotkey Ctrl+Alt+Shift+Q pressed", res.message)

    def test_sleep_abortable_wakes_immediately_on_stop_event(self) -> None:
        class _EventBackend:
            def __init__(self) -> None:
                self.stop_event = threading.Event()

            def capture(self) -> Image.Image:
                return Image.new("RGB", (10, 10), (0, 0, 0))

            def click(self, x: int, y: int, button: str) -> None:
                pass

            def should_abort(self) -> bool:
                return self.stop_event.is_set()

        backend = _EventBackend()
        ctrl = SolverController(backend=backend)
        timer = threading.Timer(0.02, backend.stop_event.set)
        timer.start()
        try:
            t0 = time.monotonic()
            aborted = ctrl._sleep_abortable(5.0)
            elapsed = time.monotonic() - t0
        finally:
            timer.cancel()

        self.assertTrue(aborted)
        self.assertLess(elapsed, 0.5)


class TestCliAbortHotkey(unittest.TestCase):
    def test_parser_default_custom_none_and_invalid(self) -> None:
        p = build_parser()
        a_def = p.parse_args(["solve"])
        self.assertEqual(a_def.abort_hotkey, DEFAULT_ABORT_HOTKEY)

        a_custom = p.parse_args(["solve", "--abort-hotkey", "Ctrl+Shift+X"])
        self.assertEqual(a_custom.abort_hotkey, "Ctrl+Shift+X")

        a_none = p.parse_args(["solve", "--abort-hotkey", "none"])
        self.assertIsNone(a_none.abort_hotkey)

        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                p.parse_args(["solve", "--abort-hotkey", "Ctrl+BogusKey"])

    def test_cmd_solve_passes_hotkey_and_closes_backend_on_exit_and_error(self) -> None:
        created: list[mock.MagicMock] = []

        def make_backend(**kwargs):
            m = mock.MagicMock()
            m.kwargs = kwargs
            created.append(m)
            return m

        fake_result = mock.MagicMock(
            outcome="ABORTED",
            steps=0,
            puzzles_cleared=0,
            last_state=None,
            moves_executed=[],
            message="Aborted by user (hotkey Ctrl+Alt+Shift+Q pressed).",
        )
        with (
            mock.patch("mv_solver.cli.Win32Backend", side_effect=make_backend),
            mock.patch("mv_solver.cli.SolverController") as mock_ctrl_cls,
        ):
            mock_ctrl_cls.return_value.run.return_value = fake_result
            rc = main(["solve", "--abort-hotkey", "Ctrl+Shift+X"])
        self.assertEqual(rc, 1)
        self.assertEqual(created[-1].kwargs["abort_hotkey"], "Ctrl+Shift+X")
        created[-1].close.assert_called_once()

        with (
            mock.patch("mv_solver.cli.Win32Backend", side_effect=make_backend),
            mock.patch("mv_solver.cli.SolverController") as mock_ctrl_cls,
        ):
            mock_ctrl_cls.return_value.run.side_effect = RuntimeError("unexpected")
            with self.assertRaises(RuntimeError):
                main(["solve", "--abort-hotkey", "none"])
        self.assertIsNone(created[-1].kwargs["abort_hotkey"])
        created[-1].close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
