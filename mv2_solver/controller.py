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
    """Live Windows backend targeting `Minesweeper Variants` (MV1) or `Minesweeper Variants 2` (MV2)."""

    def __init__(
        self,
        class_name: str = "Engine",
        caption: str | None = None,
        game: int | None = None,
    ) -> None:
        from mv2_solver.win32.window import (
            bring_to_foreground,
            enable_dpi_awareness,
            find_game_window,
        )

        enable_dpi_awareness()
        self.window = find_game_window(class_name=class_name, caption=caption, game=game)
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
    puzzles_cleared: int = 0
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
    if cell.state == CellState.SECONDARY_UNDECIDED:
        return "."
    if cell.state == CellState.SECONDARY_REJECTED:
        return "X"
    if cell.state == CellState.SECONDARY_LOCKED:
        return "O"
    if cell.state == CellState.CLUE:
        if cell.wall_lengths is not None:
            base = "/".join(str(x) for x in cell.wall_lengths)
        elif cell.clue_dir == "V" and cell.clue_value is not None:
            base = f"↕{cell.clue_value}"
        elif cell.clue_dir == "H" and cell.clue_value is not None:
            base = f"↔{cell.clue_value}"
        elif cell.liar_marked and cell.clue_value is not None:
            base = f"{cell.clue_value}±"
        elif cell.clue_letter:
            base = cell.clue_letter
        elif cell.clue_value is not None:
            base = str(cell.clue_value)
        else:
            base = cell.raw_text or "C"
        return f"{base}_{cell.cell_rule.value}" if cell.cell_rule is not None else base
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
                or old.clue_letter != new.clue_letter
                or old.liar_marked != new.liar_marked
                or old.wall_lengths != new.wall_lengths
                or old.clue_dir != new.clue_dir
                or old.cell_rule != new.cell_rule
                or old.raw_text != new.raw_text
            ):
                new_sym = _cell_symbol(new)
                if old.state in (CellState.UNREVEALED, CellState.SECONDARY_UNDECIDED):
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
    if state.secondary_board is not None and state.secondary_board.count_state(CellState.UNKNOWN) > 0:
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

    def _sleep_abortable(self, seconds: float) -> bool:
        """Sleep for `seconds` in small slices; return True if aborted via ESC."""
        if seconds <= 0:
            return self.backend.should_abort()
        deadline = time.monotonic() + seconds
        while True:
            if self.backend.should_abort():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(0.1, remaining))

    def _capture_consistent_state(
        self,
        retries: int = 3,
        retry_delay: float = 0.15,
        require_perfect_counter: bool = False,
    ) -> tuple[Image.Image, GameState]:
        im = self.backend.capture()
        state = self.reader.read(im)
        for _ in range(retries):
            board_ready = (state.status != GameStatus.PLAYING) or (
                state.board is not None and _is_hud_consistent(state)
            )
            counter_ok = (
                (not require_perfect_counter)
                or (state.status == GameStatus.RULES_START)
                or (state.hud.perfect_clears is not None)
            )
            if board_ready and counter_ok:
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
        solve_count: int | None = None,
        solve_to: int | None = None,
        next_level_delay: float = 2.0,
        rules_start_delay: float = 2.0,
        modal_wait_timeout: float = 1.5,
    ) -> RunResult:
        if mode not in ("single", "batch"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if solve_count is not None and solve_to is not None:
            raise ValueError("solve_count and solve_to are mutually exclusive.")
        for name, val in (("solve_count", solve_count), ("solve_to", solve_to)):
            if val is not None:
                if isinstance(val, bool) or not isinstance(val, int) or not (1 <= val <= 20):
                    raise ValueError(f"{name} must be an integer between 1 and 20, got {val!r}.")

        multi_mode = (solve_count is not None) or (solve_to is not None)
        executed: list[Move] = []
        last_state: GameState | None = None
        total_steps = 0
        puzzles_cleared = 0
        stalled_clears = 0
        consecutive_next_clicks = 0
        consecutive_start_clicks = 0

        while True:
            prev_board: Board | None = None
            prev_sec_board: Board | None = None
            puzzle_steps = 0
            puzzle_start_perfect_clears: int | None = None

            for _ in range(1, max_steps + 1):
                if self.backend.should_abort():
                    return RunResult(
                        outcome="ABORTED",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=last_state,
                        message="Aborted by user (ESC pressed).",
                    )

                im, state = self._capture_consistent_state(
                    require_perfect_counter=(solve_to is not None)
                )
                last_state = state

                while state.status == GameStatus.RULES_START:
                    if dry_run:
                        return RunResult(
                            outcome="DRY_RUN",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Dry-run stopped on intro rules dialog (would click Start).",
                        )

                    consecutive_start_clicks += 1
                    if consecutive_start_clicks > 2:
                        self._save_debug(debug_dir, im, "rules_start_stuck")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Failed to dismiss intro rules dialog after clicking Start.",
                        )

                    start_btn = state.dialog.buttons.get("Start")
                    if start_btn is None:
                        self._save_debug(debug_dir, im, "no_start_button")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Could not locate 'Start' button on intro rules dialog.",
                        )

                    if self.backend.should_abort():
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Aborted by user (ESC pressed).",
                        )

                    sx, sy = start_btn.center
                    logger.info(
                        "Intro rules dialog detected; clicking 'Start' at (%d, %d) and waiting %.1fs.",
                        sx,
                        sy,
                        rules_start_delay,
                    )
                    self.backend.click(sx, sy, "left")
                    if self._sleep_abortable(rules_start_delay):
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Aborted by user (ESC pressed).",
                        )

                    im, state = self._capture_consistent_state(
                        require_perfect_counter=(solve_to is not None)
                    )
                    last_state = state

                consecutive_start_clicks = 0

                if state.status == GameStatus.SOLVED and not dry_run and puzzle_steps > 0 and modal_wait_timeout > 0:
                    deadline = time.monotonic() + modal_wait_timeout
                    while state.status == GameStatus.SOLVED and time.monotonic() < deadline:
                        if self.backend.should_abort():
                            return RunResult(
                                outcome="ABORTED",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message="Aborted by user (ESC pressed).",
                            )
                        time.sleep(0.1)
                        im, state = self._capture_consistent_state(
                            require_perfect_counter=(solve_to is not None)
                        )
                        last_state = state

                if state.status == GameStatus.PERFECT_CLEAR:
                    if not multi_mode:
                        return RunResult(
                            outcome="PERFECT_CLEAR",
                            steps=total_steps,
                            puzzles_cleared=1 if puzzle_steps > 0 else 0,
                            moves_executed=executed,
                            last_state=state,
                            message="Perfect clear detected!",
                        )

                    if puzzle_steps > 0:
                        puzzles_cleared += 1

                    if solve_count is not None:
                        logger.info(
                            "Perfect clear %d/%d completed.", puzzles_cleared, solve_count
                        )
                        if puzzles_cleared >= solve_count:
                            return RunResult(
                                outcome="PERFECT_CLEAR",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message=f"Perfect-cleared {puzzles_cleared}/{solve_count} puzzle(s)!",
                            )

                    if solve_to is not None:
                        curr_pc = state.hud.perfect_clears
                        if curr_pc is None:
                            self._save_debug(debug_dir, im, "missing_counter")
                            return RunResult(
                                outcome="ERROR",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message="Could not read lower-right perfect-solve counter.",
                            )
                        if puzzle_steps > 0:
                            if puzzle_start_perfect_clears is not None and curr_pc <= puzzle_start_perfect_clears:
                                stalled_clears += 1
                            else:
                                stalled_clears = 0
                        logger.info(
                            "Perfect clear counter at %d (target: %d, cleared this run: %d).",
                            curr_pc,
                            solve_to,
                            puzzles_cleared,
                        )
                        if curr_pc >= solve_to:
                            return RunResult(
                                outcome="PERFECT_CLEAR",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message=(
                                    f"Reached perfect-solve counter {curr_pc} "
                                    f"(target: {solve_to}) after clearing {puzzles_cleared} puzzle(s)."
                                ),
                            )
                        if stalled_clears >= 2:
                            self._save_debug(debug_dir, im, "counter_stalled")
                            return RunResult(
                                outcome="ERROR",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message=(
                                    f"Perfect-solve counter stalled at {curr_pc} after "
                                    f"{stalled_clears} consecutive clears."
                                ),
                            )

                    if dry_run:
                        return RunResult(
                            outcome="DRY_RUN",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Dry-run stopped on Perfect clear dialog (would click Next Level).",
                        )

                    consecutive_next_clicks += 1
                    if consecutive_next_clicks > 2:
                        self._save_debug(debug_dir, im, "next_level_stuck")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Failed to advance past Perfect clear dialog after clicking Next Level.",
                        )

                    next_btn = state.dialog.buttons.get("Next Level")
                    if next_btn is None:
                        self._save_debug(debug_dir, im, "no_next_level_button")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Could not locate 'Next Level' button on Perfect clear dialog.",
                        )

                    if self.backend.should_abort():
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Aborted by user (ESC pressed).",
                        )

                    nx, ny = next_btn.center
                    logger.info(
                        "Clicking 'Next Level' at (%d, %d) and waiting %.1fs before next puzzle.",
                        nx,
                        ny,
                        next_level_delay,
                    )
                    self.backend.click(nx, ny, "left")
                    if self._sleep_abortable(next_level_delay):
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Aborted by user (ESC pressed).",
                        )
                    break

                if state.status == GameStatus.SOLVED:
                    if multi_mode and puzzle_steps == 0:
                        if solve_to is not None:
                            curr_pc = state.hud.perfect_clears
                            if curr_pc is None:
                                self._save_debug(debug_dir, im, "missing_counter")
                                return RunResult(
                                    outcome="ERROR",
                                    steps=total_steps,
                                    puzzles_cleared=puzzles_cleared,
                                    moves_executed=executed,
                                    last_state=state,
                                    message="Could not read lower-right perfect-solve counter.",
                                )
                            if curr_pc >= solve_to:
                                return RunResult(
                                    outcome="PERFECT_CLEAR",
                                    steps=total_steps,
                                    puzzles_cleared=puzzles_cleared,
                                    moves_executed=executed,
                                    last_state=state,
                                    message=(
                                        f"Perfect-solve counter already at {curr_pc} "
                                        f"(target: {solve_to})."
                                    ),
                                )
                        if dry_run:
                            return RunResult(
                                outcome="DRY_RUN",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message="Dry-run stopped on already-solved puzzle (would click top-right Next button).",
                            )
                        consecutive_next_clicks += 1
                        if consecutive_next_clicks > 2:
                            self._save_debug(debug_dir, im, "next_level_stuck")
                            return RunResult(
                                outcome="ERROR",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message="Failed to advance past already-solved puzzle after clicking top-right Next button.",
                            )
                        next_btn = state.next_button
                        if next_btn is None:
                            self._save_debug(debug_dir, im, "no_next_button")
                            return RunResult(
                                outcome="ERROR",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message="Could not locate top-right Next button on solved puzzle.",
                            )
                        if self.backend.should_abort():
                            return RunResult(
                                outcome="ABORTED",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message="Aborted by user (ESC pressed).",
                            )
                        nx, ny = next_btn.center
                        logger.info(
                            "Already-solved puzzle detected; clicking top-right Next button at (%d, %d) and waiting %.1fs.",
                            nx,
                            ny,
                            next_level_delay,
                        )
                        self.backend.click(nx, ny, "left")
                        if self._sleep_abortable(next_level_delay):
                            return RunResult(
                                outcome="ABORTED",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message="Aborted by user (ESC pressed).",
                            )
                        break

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
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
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
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message="Failure dialog detected (clicked a mine).",
                    )

                if state.board is None or state.board.geometry is None:
                    self._save_debug(debug_dir, im, "no_board")
                    return RunResult(
                        outcome="ERROR",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message="Could not detect game board in screenshot.",
                    )

                consecutive_next_clicks = 0

                if solve_to is not None and puzzle_steps == 0:
                    curr_pc = state.hud.perfect_clears
                    if curr_pc is None:
                        self._save_debug(debug_dir, im, "missing_counter")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Could not read lower-right perfect-solve counter.",
                        )
                    puzzle_start_perfect_clears = curr_pc
                    if curr_pc >= solve_to:
                        return RunResult(
                            outcome="PERFECT_CLEAR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=(
                                f"Perfect-solve counter already at {curr_pc} "
                                f"(target: {solve_to})."
                            ),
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
                        if state.secondary_board is not None:
                            logger.info(
                                "Initial secondary board (%dx%d):\n%s",
                                state.secondary_board.rows,
                                state.secondary_board.cols,
                                state.secondary_board.to_ascii(),
                            )
                    else:
                        changes = _diff_boards(prev_board, state.board)
                        sec_changes: list[str] = []
                        if prev_sec_board is not None and state.secondary_board is not None:
                            sec_changes = _diff_boards(prev_sec_board, state.secondary_board)
                        if changes:
                            logger.info(
                                "Board update (rem mines=%s, cells=%s): %s",
                                state.hud.remaining_mines,
                                state.hud.remaining_cells,
                                ", ".join(changes),
                            )
                        if sec_changes:
                            logger.info(
                                "Secondary board update: %s",
                                ", ".join(sec_changes),
                            )
                        if not changes and not sec_changes:
                            logger.warning(
                                "No board cell changes detected after previous step (rem mines=%s, cells=%s)",
                                state.hud.remaining_mines,
                                state.hud.remaining_cells,
                            )
                prev_board = state.board
                prev_sec_board = state.secondary_board

                try:
                    moves = self.solver.find_forced_moves(state, find_all=True)
                except SolverError as exc:
                    self._save_debug(debug_dir, im, "solver_error")
                    return RunResult(
                        outcome="ERROR",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message=str(exc),
                    )

                if not moves:
                    self._save_debug(debug_dir, im, "stuck")
                    return RunResult(
                        outcome="STUCK",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message="No deterministically forced moves found (refusing to guess).",
                    )

                total_steps += 1
                puzzle_steps += 1

                if dry_run:
                    return RunResult(
                        outcome="DRY_RUN",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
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
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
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
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=f"Missing geometry for target board {mv.board_target!r}.",
                        )
                    cx, cy = target_board.geometry.cell_center(mv.row, mv.col)
                    btn = _button_for_action(mv.action)
                    logger.info(
                        "Step %d: %s (%d, %d) via %s click at (%d, %d) [%s]",
                        total_steps,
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
            else:
                return RunResult(
                    outcome="MAX_STEPS",
                    steps=total_steps,
                    puzzles_cleared=puzzles_cleared,
                    moves_executed=executed,
                    last_state=last_state,
                    message=f"Reached max_steps={max_steps}.",
                )
