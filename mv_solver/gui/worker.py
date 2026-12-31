"""Background worker thread running `SolverController` for the GUI."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Any, Callable

from mv_solver.controller import RunResult, SolverController, Win32Backend
from mv_solver.gui.state import (
    RUN_MODE_LABELS,
    SUCCESS_OUTCOMES,
    RunConfig,
    dispatch_run,
    format_run_summary,
    validate_config,
)
from mv_solver.win32.window import Win32Error

logger = logging.getLogger("mv_solver.gui")


@dataclass(frozen=True)
class WorkerEvent:
    kind: str  # "STARTED", "STOP_REQUESTED", "FINISHED", "ERROR"
    result: RunResult | None = None
    summary: str = ""
    error: str = ""


class SolverWorker:
    """Manages a single background solver execution thread with cooperative stop."""

    def __init__(
        self,
        event_queue: queue.Queue[WorkerEvent],
        *,
        backend_factory: Callable[..., Any] = Win32Backend,
        controller_factory: Callable[..., SolverController] = SolverController,
    ) -> None:
        self._event_queue = event_queue
        self._backend_factory = backend_factory
        self._controller_factory = controller_factory
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._backend: Any = None
        self._stop_reason: str | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self, config: RunConfig) -> None:
        """Validate `config` and launch the background solver thread."""
        validate_config(config)
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Solver is already running.")
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._stop_reason = None
            self._backend = None
            thread = threading.Thread(
                target=self._run,
                args=(config, stop_event),
                name="mv-solver-gui-worker",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def request_stop(self, reason: str = "Stop button clicked") -> bool:
        """Request that the active run stop cleanly. Safe to call from any thread."""
        with self._lock:
            running = self._thread is not None and self._thread.is_alive()
            if not running:
                return False
            if self._stop_reason is None:
                self._stop_reason = reason
            stop_event = self._stop_event
            backend = self._backend
            effective_reason = self._stop_reason

        req_stop = getattr(backend, "request_stop", None)
        if callable(req_stop):
            req_stop(effective_reason)
        stop_event.set()
        self._event_queue.put(WorkerEvent(kind="STOP_REQUESTED", summary=effective_reason))
        return True

    def wait(self, timeout: float | None = None) -> None:
        """Wait for the worker thread to exit."""
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _run(self, config: RunConfig, stop_event: threading.Event) -> None:
        mode_label = RUN_MODE_LABELS.get(config.run_mode, config.run_mode.value)
        game_label = f"game={config.game.value}"
        self._event_queue.put(WorkerEvent(kind="STARTED", summary=f"Running: {mode_label} ({game_label})"))
        logger.info("Starting %s (%s, click_mode=%s, dry_run=%s).", mode_label, game_label, config.click_mode, config.dry_run)

        backend: Any = None
        try:
            # Always disable backend-owned hotkey: the GUI owns the single global hotkey listener.
            backend = self._backend_factory(
                class_name=config.window_class,
                game=config.game.to_game_arg(),
                stop_event=stop_event,
                abort_hotkey=None,
            )
            with self._lock:
                self._backend = backend
                pending_reason = self._stop_reason
            if pending_reason is not None:
                req_stop = getattr(backend, "request_stop", None)
                if callable(req_stop):
                    req_stop(pending_reason)
                stop_event.set()

            ctrl = self._controller_factory(backend=backend)
            result = dispatch_run(ctrl, config)
            summary = format_run_summary(config, result)
            if result.outcome in SUCCESS_OUTCOMES:
                logger.info("%s", summary)
            elif result.outcome == "ABORTED":
                logger.warning("%s", summary)
            else:
                logger.error("%s", summary)
            self._event_queue.put(WorkerEvent(kind="FINISHED", result=result, summary=summary))
        except Win32Error as exc:
            msg = str(exc)
            logger.error("Win32 error: %s", msg)
            self._event_queue.put(WorkerEvent(kind="ERROR", error=msg, summary=f"Error: {msg}"))
        except Exception as exc:
            msg = str(exc)
            logger.exception("Unexpected error during solver run: %s", msg)
            self._event_queue.put(WorkerEvent(kind="ERROR", error=msg, summary=f"Error: {msg}"))
        finally:
            if backend is not None:
                close_fn = getattr(backend, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        logger.exception("Error while closing backend.")
            with self._lock:
                if self._backend is backend:
                    self._backend = None
                if self._thread is threading.current_thread():
                    self._thread = None
