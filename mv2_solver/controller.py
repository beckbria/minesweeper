"""Main automation controller coordinating capture, vision, solver, and clicks."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageChops

from mv2_solver.models import Action, Board, Cell, CellState, GameState, GameStatus, Move
from mv2_solver.solver.base import SolverError
from mv2_solver.solver.engine import SolverEngine
from mv2_solver.vision.reader import ScreenReader

logger = logging.getLogger(__name__)


class GameBackend(Protocol):
    """Abstraction over Win32 capture/input for easy offline testing."""

    def capture(self) -> Image.Image: ...
    def click(self, x: int, y: int, button: str) -> None: ...
    def should_abort(self) -> bool: ...


class Win32Backend:
    """Live Windows backend targeting `Minesweeper Variants 2` (class `Engine`)."""

    def __init__(self, class_name: str = "Engine", caption: str = "Minesweeper Variants 2") -> None:
        from mv2_solver.win32.window import (
            bring_to_foreground,
            enable_dpi_awareness,
            find_game_window,
        )

        enable_dpi_awareness()
        self.window = find_game_window(class_name=class_name, caption=caption)
        bring_to_foreground(self.window.hwnd)
        time.sleep(0.1)

    def capture(self) -> Image.Image:
        from mv2_solver.win32.capture import capture_client_area

        return capture_client_area(self.window.hwnd)

    def click(self, x: int, y: int, button: str) -> None:
        from mv2_solver.win32.input_driver import click_client

        click_client(self.window.hwnd, x, y, button=button)

    def should_abort(self) -> bool:
        from mv2_solver.win32.input_driver import is_escape_pressed

        return is_escape_pressed()


@dataclass
class RunResult:
    outcome: str  # PERFECT_CLEAR, SOLVED, FAILURE, DRY_RUN, STUCK, ABORTED, ERROR, MAX_STEPS
    steps: int = 0
    moves_executed: list[Move] = field(default_factory=list)
    last_state: GameState | None = None
    message: str = ""


def _images_differ(a: Image.Image, b: Image.Image) -> bool:
    if a.size != b.size:
        return True
    diff = ImageChops.difference(a.convert("RGB"), b.convert("RGB"))
    return diff.getbbox() is not None


def _cell_symbol(cell: Cell) -> str:
    if cell.state == CellState.UNREVEALED:
        return "."
    if cell.state == CellState.FLAG:
        return "F"
    if cell.state == CellState.HIDDEN_CLUE:
        return "?"
    if cell.state == CellState.CLUE:
        if cell.clue_value is not None:
            return str(cell.clue_value)
        return cell.raw_text or "C"
    return f"UNKNOWN({cell.raw_text!r})"


def _diff_boards(prev: Board, curr: Board) -> list[str]:
    if (prev.rows, prev.cols) != (curr.rows, curr.cols):
        return [f"board size changed {prev.rows}x{prev.cols} -> {curr.rows}x{curr.cols}"]
    changes: list[str] = []
    for r in range(curr.rows):
        for c in range(curr.cols):
            old = prev.cell(r, c)
            new = curr.cell(r, c)
            if (
                old.state != new.state
                or old.clue_value != new.clue_value
                or old.clue_pair != new.clue_pair
                or old.product_sq != new.product_sq
                or old.raw_text != new.raw_text
            ):
                new_sym = _cell_symbol(new)
                if old.state == CellState.UNREVEALED:
                    changes.append(f"({r}, {c})={new_sym}")
                else:
                    changes.append(f"({r}, {c}): {_cell_symbol(old)}->{new_sym}")
    return changes


def _is_hud_consistent(state: GameState) -> bool:
    if state.board is None:
        return True
    hud = state.hud
    board = state.board
    if board.count_state(CellState.UNKNOWN) > 0:
        return False
    if hud.remaining_cells is not None:
        unrev = board.count_state(CellState.UNREVEALED)
        if unrev != hud.remaining_cells:
            return False
    if hud.total_mines is not None and hud.remaining_mines is not None:
        flags = board.count_state(CellState.FLAG)
        if hud.remaining_mines + flags != hud.total_mines:
            return False
    return True


def _button_for_action(action: Action) -> str:
    if action in (Action.FLAG, Action.SECONDARY_LOCK):
        return "right"
    return "left"


class SolverController:
    """Runs the capture -> parse -> solve -> click -> verify loop."""

    def __init__(
        self,
        backend: GameBackend,
        reader: ScreenReader | None = None,
        solver: SolverEngine | None = None,
    ) -> None:
        self.backend = backend
        self.reader = reader if reader is not None else ScreenReader()
        self.solver = solver if solver is not None else SolverEngine()

    def _capture_consistent_state(
        self, retries: int = 3, retry_delay: float = 0.15
    ) -> tuple[Image.Image, GameState]:
        im = self.backend.capture()
        state = self.reader.read(im)
        for _ in range(retries):
            if state.status != GameStatus.PLAYING or _is_hud_consistent(state):
                break
            time.sleep(retry_delay)
            im = self.backend.capture()
            state = self.reader.read(im)
        if state.status == GameStatus.PLAYING and state.board is not None and not _is_hud_consistent(state):
            logger.warning(
                "HUD/board mismatch after %d retries: unrev=%d (hud=%s), flags=%d, rem_mines=%s, total=%s, unknown=%d",
                retries,
                state.board.count_state(CellState.UNREVEALED),
                state.hud.remaining_cells,
                state.board.count_state(CellState.FLAG),
                state.hud.remaining_mines,
                state.hud.total_mines,
                state.board.count_state(CellState.UNKNOWN),
            )
        return im, state

    def _save_debug(self, debug_dir: Path | None, im: Image.Image, label: str) -> None:
        if debug_dir is None:
            return
        debug_dir.mkdir(parents=True, exist_ok=True)
        out = debug_dir / f"{int(time.time() * 1000)}_{label}.png"
        im.save(out)
        logger.info("Saved debug screenshot to %s", out)

    def run(
        self,
        mode: str = "single",
        dry_run: bool = False,
        click_delay: float = 0.15,
        max_steps: int = 200,
        debug_dir: Path | None = None,
        frame_wait_timeout: float = 1.0,
    ) -> RunResult:
        if mode not in ("single", "batch"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        executed: list[Move] = []
        last_state: GameState | None = None
        prev_board: Board | None = None

        for step in range(1, max_steps + 1):
            if self.backend.should_abort():
                return RunResult(
                    outcome="ABORTED",
                    steps=step - 1,
                    moves_executed=executed,
                    last_state=last_state,
                    message="Aborted by user (ESC pressed).",
                )

            im, state = self._capture_consistent_state()
            last_state = state

            if state.status == GameStatus.PERFECT_CLEAR:
                return RunResult(
                    outcome="PERFECT_CLEAR",
                    steps=step - 1,
                    moves_executed=executed,
                    last_state=state,
                    message="Perfect clear detected!",
                )
            if state.status == GameStatus.SOLVED:
                if not dry_run and prev_board is not None and state.board is not None:
                    changes = _diff_boards(prev_board, state.board)
                    if changes:
                        logger.info(
                            "Board update (rem mines=%s, cells=%s): %s",
                            state.hud.remaining_mines,
                            state.hud.remaining_cells,
                            ", ".join(changes),
                        )
                return RunResult(
                    outcome="SOLVED",
                    steps=step - 1,
                    moves_executed=executed,
                    last_state=state,
                    message="Level solved (0/0 remaining, Next button highlighted).",
                )
            if state.status == GameStatus.FAILURE:
                if prev_board is not None:
                    logger.info("Last board before failure:\n%s", prev_board.to_ascii())
                self._save_debug(debug_dir, im, "failure")
                return RunResult(
                    outcome="FAILURE",
                    steps=step - 1,
                    moves_executed=executed,
                    last_state=state,
                    message="Failure dialog detected (clicked a mine).",
                )

            if state.board is None or state.board.geometry is None:
                self._save_debug(debug_dir, im, "no_board")
                return RunResult(
                    outcome="ERROR",
                    steps=step - 1,
                    moves_executed=executed,
                    last_state=state,
                    message="Could not detect game board in screenshot.",
                )

            if not dry_run:
                if prev_board is None:
                    logger.info(
                        "Initial board: %s rules=%s mines=%s/%s cells=%s (%dx%d)\n%s",
                        state.hud.puzzle_id or "<unknown>",
                        [r.value for r in state.hud.rules],
                        state.hud.remaining_mines,
                        state.hud.total_mines,
                        state.hud.remaining_cells,
                        state.board.rows,
                        state.board.cols,
                        state.board.to_ascii(),
                    )
                else:
                    changes = _diff_boards(prev_board, state.board)
                    if changes:
                        logger.info(
                            "Board update (rem mines=%s, cells=%s): %s",
                            state.hud.remaining_mines,
                            state.hud.remaining_cells,
                            ", ".join(changes),
                        )
                    else:
                        logger.warning(
                            "No board cell changes detected after previous step (rem mines=%s, cells=%s)",
                            state.hud.remaining_mines,
                            state.hud.remaining_cells,
                        )
            prev_board = state.board

            try:
                moves = self.solver.find_forced_moves(state, find_all=True)
            except SolverError as exc:
                self._save_debug(debug_dir, im, "solver_error")
                return RunResult(
                    outcome="ERROR",
                    steps=step - 1,
                    moves_executed=executed,
                    last_state=state,
                    message=str(exc),
                )

            if not moves:
                self._save_debug(debug_dir, im, "stuck")
                return RunResult(
                    outcome="STUCK",
                    steps=step - 1,
                    moves_executed=executed,
                    last_state=state,
                    message="No deterministically forced moves found (refusing to guess).",
                )

            if dry_run:
                return RunResult(
                    outcome="DRY_RUN",
                    steps=step,
                    moves_executed=moves,
                    last_state=state,
                    message=f"Dry-run found {len(moves)} forced move(s).",
                )

            to_run = moves[:1] if mode == "single" else moves
            prev_im = im
            for mv in to_run:
                if self.backend.should_abort():
                    return RunResult(
                        outcome="ABORTED",
                        steps=step,
                        moves_executed=executed,
                        last_state=state,
                        message="Aborted by user (ESC pressed).",
                    )
                target_board = (
                    state.secondary_board
                    if mv.board_target == "secondary"
                    else state.board
                )
                if target_board is None or target_board.geometry is None:
                    return RunResult(
                        outcome="ERROR",
                        steps=step,
                        moves_executed=executed,
                        last_state=state,
                        message=f"Missing geometry for target board {mv.board_target!r}.",
                    )
                cx, cy = target_board.geometry.cell_center(mv.row, mv.col)
                btn = _button_for_action(mv.action)
                logger.info(
                    "Step %d: %s (%d, %d) via %s click at (%d, %d) [%s]",
                    step,
                    mv.action.value,
                    mv.row,
                    mv.col,
                    btn,
                    cx,
                    cy,
                    mv.reason,
                )
                self.backend.click(cx, cy, btn)
                executed.append(mv)
                if click_delay > 0:
                    time.sleep(click_delay)

            # Wait briefly for visual frame update before re-reading
            deadline = time.monotonic() + frame_wait_timeout
            while time.monotonic() < deadline:
                next_im = self.backend.capture()
                if _images_differ(prev_im, next_im):
                    break
                time.sleep(0.05)

        return RunResult(
            outcome="MAX_STEPS",
            steps=max_steps,
            moves_executed=executed,
            last_state=last_state,
            message=f"Reached max_steps={max_steps}.",
        )
