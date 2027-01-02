"""Main automation controller coordinating capture, vision, solver, and clicks."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from PIL import Image, ImageChops

from mv_solver.models import (
    Action,
    Board,
    Cell,
    CellState,
    DialogInfo,
    GameState,
    GameStatus,
    GridGeometry,
    MenuEntry,
    MenuEntryStatus,
    MenuScreenKind,
    MenuState,
    Move,
    Rect,
    RuleId,
)
from mv_solver.solver.base import SolverAbortedError, SolverError, UnsatisfiableBoardError
from mv_solver.solver.engine import SolverEngine
from mv_solver.vision.board_detector import normalize_canvas
from mv_solver.vision.cell_classifier import classify_secondary_cell, tracking_board_rules
from mv_solver.vision.dialog import has_modal_dialog, is_finish_button_yellow
from mv_solver.vision.menu import (
    detect_exit_button,
    detect_menu,
    entries_match,
    order_entries_column_major,
)
from mv_solver.vision.reader import ScreenReader
from mv_solver.win32.hotkey import DEFAULT_ABORT_HOTKEY, GlobalHotkeyListener, parse_hotkey

logger = logging.getLogger(__name__)

FAILURE_REPORT_START = ">" * 60
FAILURE_REPORT_END = "<" * 60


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
        stop_event: threading.Event | None = None,
        abort_hotkey: str | None = DEFAULT_ABORT_HOTKEY,
    ) -> None:
        from mv_solver.win32.window import (
            bring_to_foreground,
            enable_dpi_awareness,
            find_game_window,
        )

        hotkey_parsed: tuple[int, int] | None = None
        if abort_hotkey:
            hotkey_parsed = parse_hotkey(abort_hotkey)

        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self._abort_reason: str | None = None
        self._abort_hotkey = abort_hotkey
        self._hotkey_listener: GlobalHotkeyListener | None = None

        enable_dpi_awareness()
        self.window = find_game_window(class_name=class_name, caption=caption, game=game)
        bring_to_foreground(self.window.hwnd)
        time.sleep(0.1)

        if abort_hotkey and hotkey_parsed is not None:
            mods, vk = hotkey_parsed
            self._hotkey_listener = GlobalHotkeyListener(
                on_trigger=self._on_hotkey_abort,
                modifiers=mods,
                vk=vk,
                label=abort_hotkey,
            )
            self._hotkey_listener.start()

    def request_stop(self, reason: str = "stop requested") -> None:
        if self._abort_reason is None:
            self._abort_reason = reason
        self.stop_event.set()

    def _on_hotkey_abort(self) -> None:
        self.request_stop(f"hotkey {self._abort_hotkey} pressed")

    def capture(self) -> Image.Image:
        from mv_solver.win32.capture import capture_client_area

        return capture_client_area(self.window.hwnd)

    def click(self, x: int, y: int, button: str) -> None:
        from mv_solver.win32.input_driver import click_client

        click_client(self.window.hwnd, x, y, button=button)

    def should_abort(self) -> bool:
        from mv_solver.win32.input_driver import is_escape_pressed

        if self.stop_event.is_set():
            if self._abort_reason is None:
                self._abort_reason = "stop requested"
            return True
        if is_escape_pressed():
            if self._abort_reason is None:
                self._abort_reason = "ESC pressed"
            return True
        return False

    def abort_reason(self) -> str | None:
        return self._abort_reason

    def close(self) -> None:
        listener = self._hotkey_listener
        self._hotkey_listener = None
        if listener is not None:
            listener.stop()

    def __enter__(self) -> Win32Backend:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


@dataclass
class RunResult:
    outcome: str  # PERFECT_CLEAR, SOLVED, FAILURE, DRY_RUN, STUCK, ABORTED, ERROR, MAX_STEPS, AUTOCOMPLETE_DONE, FULLAUTO_DONE
    steps: int = 0
    puzzles_cleared: int = 0
    sections_attempted: int = 0
    sections_completed: int = 0
    sections_failed: int = 0
    nav_sections_visited: int = 0
    moves_executed: list[Move] = field(default_factory=list)
    last_state: GameState | None = None
    message: str = ""
    failure_report: str | None = None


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
        elif cell.clue_pair_tokens is not None:
            pair_str = "".join(cell.clue_pair_tokens)
            if cell.liar_marked:
                base = f"{pair_str}±"
            elif cell.raw_text.endswith("?"):
                base = f"{pair_str}?"
            else:
                base = pair_str
        elif cell.product_tokens is not None:
            a_tok, b_tok = cell.product_tokens
            if b_tok == "1":
                pstr = a_tok
            elif a_tok == "1":
                pstr = f"√{b_tok}"
            else:
                pstr = f"{a_tok}√{b_tok}"
            if cell.liar_marked:
                base = f"{pstr}±"
            elif cell.raw_text.endswith("?"):
                base = f"{pstr}?"
            else:
                base = pstr
        elif cell.clue_pair is not None:
            pair_str = f"{cell.clue_pair[0]}{cell.clue_pair[1]}"
            if cell.liar_marked:
                base = f"{pair_str}±"
            elif cell.raw_text.endswith("?"):
                base = f"{pair_str}?"
            else:
                base = pair_str
        elif cell.clue_options is not None:
            opt_str = "|".join(cell.clue_options)
            if cell.liar_marked:
                base = f"{opt_str}±"
            elif cell.raw_text.endswith("?"):
                base = f"{opt_str}?"
            else:
                base = opt_str
        elif cell.liar_marked and cell.clue_value is not None:
            base = f"{cell.clue_value}±"
        elif cell.clue_letter:
            if cell.liar_marked:
                base = f"{cell.clue_letter}±"
            elif cell.raw_text.endswith("?"):
                base = f"{cell.clue_letter}?"
            else:
                base = cell.clue_letter
        elif cell.clue_value is not None:
            base = (
                f"{cell.clue_value}?"
                if cell.raw_text.endswith("?")
                else str(cell.clue_value)
            )
        else:
            base = cell.raw_text or "C"
        eff_rules = cell.effective_cell_rules
        if eff_rules:
            suffix = "".join(r.value for r in eff_rules)
            if base.endswith(f"_{suffix}"):
                return base
            return f"{base}_{suffix}"
        return base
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
                or old.clue_pair_tokens != new.clue_pair_tokens
                or old.product_sq != new.product_sq
                or old.product_tokens != new.product_tokens
                or old.clue_letter != new.clue_letter
                or old.clue_options != new.clue_options
                or old.liar_marked != new.liar_marked
                or old.wall_lengths != new.wall_lengths
                or old.clue_dir != new.clue_dir
                or old.cell_rule != new.cell_rule
                or old.cell_rules != new.cell_rules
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
    if state.tertiary_board is not None and state.tertiary_board.count_state(CellState.UNKNOWN) > 0:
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


def _prune_redundant_batch_moves(moves: list[Move], state: GameState) -> list[Move]:
    """Drop secondary/tertiary moves that the game auto-marks from earlier moves in the same batch.

    - In 1-lock tracking boards (`[2E]`, `[2L]`, `[2L']`, `[2U]`), locking a cell `(r, c)`
      auto-marks all other cells in row `r` and column `c` as rejected (`'X'`).
    - In 2-lock `[2E^]`, locking the 2nd cell in row `r` or column `c` auto-marks the rest
      of that row/column as rejected (`'X'`).
    - In `[2L]` / `[2L']`, flagging a primary mine at `(r, c)` also auto-marks `(r, c)` on
      the liar tracking board (`"tertiary"` on 3-grid `[2EL&]`, else `"secondary"`) as `'X'`.
    - In `[2I]`, rejecting the single excluded offset (`'X'`) on the 3x3 direction board
      auto-completes the 7 included `'O'` offsets, so batch `SECONDARY_LOCK` moves are pruned
      whenever the batch already includes a `SECONDARY_REJECT` on that target.
    """
    rules = state.hud.rules
    has_tert = state.tertiary_board is not None or any(
        m.board_target == "tertiary" for m in moves
    )
    flagged_pri = {
        (mv.row, mv.col)
        for mv in moves
        if mv.board_target == "primary" and mv.action == Action.FLAG
    }

    full_rows_by_target: dict[str, set[int]] = {}
    full_cols_by_target: dict[str, set[int]] = {}
    liar_targets: set[str] = set()
    prune_2i_locks_targets: set[str] = set()

    targets = ("secondary", "tertiary") if has_tert else ("secondary",)
    for target in targets:
        trules = set(tracking_board_rules(rules, target, has_tertiary=has_tert))
        if not trules:
            continue
        if RuleId.R2L in trules or RuleId.R2L_PRIME in trules:
            liar_targets.add(target)

        tboard = state.tertiary_board if target == "tertiary" else state.secondary_board
        if RuleId.R2I in trules:
            if any(
                mv.board_target == target and mv.action == Action.SECONDARY_REJECT
                for mv in moves
            ):
                prune_2i_locks_targets.add(target)
        elif RuleId.R2E_CARET in trules:
            row_locks: dict[int, int] = {}
            col_locks: dict[int, int] = {}
            if tboard is not None:
                for r in range(tboard.rows):
                    for c in range(tboard.cols):
                        if tboard.cell(r, c).state == CellState.SECONDARY_LOCKED:
                            row_locks[r] = row_locks.get(r, 0) + 1
                            col_locks[c] = col_locks.get(c, 0) + 1
            batch_rows: set[int] = set()
            batch_cols: set[int] = set()
            for mv in moves:
                if mv.board_target == target and mv.action == Action.SECONDARY_LOCK:
                    row_locks[mv.row] = row_locks.get(mv.row, 0) + 1
                    col_locks[mv.col] = col_locks.get(mv.col, 0) + 1
                    batch_rows.add(mv.row)
                    batch_cols.add(mv.col)
            full_rows_by_target[target] = {r for r in batch_rows if row_locks.get(r, 0) >= 2}
            full_cols_by_target[target] = {c for c in batch_cols if col_locks.get(c, 0) >= 2}
        elif trules & {RuleId.R2E, RuleId.R2L, RuleId.R2L_PRIME, RuleId.R2U, RuleId.R2U_PRIME}:
            f_rows: set[int] = set()
            f_cols: set[int] = set()
            for mv in moves:
                if mv.board_target == target and mv.action == Action.SECONDARY_LOCK:
                    f_rows.add(mv.row)
                    f_cols.add(mv.col)
            full_rows_by_target[target] = f_rows
            full_cols_by_target[target] = f_cols

    if (
        not any(full_rows_by_target.values())
        and not any(full_cols_by_target.values())
        and not (liar_targets and flagged_pri)
        and not prune_2i_locks_targets
    ):
        return moves

    pruned: list[Move] = []
    for mv in moves:
        if mv.board_target in ("secondary", "tertiary"):
            tgt = mv.board_target
            if mv.action == Action.SECONDARY_LOCK and tgt in prune_2i_locks_targets:
                continue
            if mv.action == Action.SECONDARY_REJECT:
                if (
                    mv.row in full_rows_by_target.get(tgt, ())
                    or mv.col in full_cols_by_target.get(tgt, ())
                ):
                    continue
                if tgt in liar_targets and (mv.row, mv.col) in flagged_pri:
                    continue
        pruned.append(mv)
    return pruned


def _has_finish_button(
    reader: object,
    im: Image.Image,
    norm_canvas: Image.Image | None = None,
) -> bool:
    """Fast check for whether the yellow checkmark auto-finish button is visible."""
    if isinstance(reader, ScreenReader):
        canvas = norm_canvas if norm_canvas is not None else normalize_canvas(im)[0]
        return is_finish_button_yellow(canvas)
    hook = getattr(reader, "has_finish_button", None)
    if callable(hook):
        return bool(hook(im))
    canvas = norm_canvas if norm_canvas is not None else normalize_canvas(im)[0]
    return is_finish_button_yellow(canvas)


def _is_secondary_cell_marked(
    reader: object,
    live_im: Image.Image,
    geom: GridGeometry,
    row: int,
    col: int,
    rules: list[RuleId],
    *,
    board_target: str = "secondary",
    has_tertiary: bool = False,
) -> tuple[bool, bool]:
    """Check whether secondary/tertiary cell (row, col) is already marked in `live_im`.

    Returns `(already_marked, stop_batch)`.
    """
    board_rules = tracking_board_rules(rules, board_target, has_tertiary=has_tertiary)
    if isinstance(reader, ScreenReader):
        rect = geom.cell_rect(row, col)
        if (
            rect.x < 0
            or rect.y < 0
            or rect.x + rect.w > live_im.width
            or rect.y + rect.h > live_im.height
        ):
            return False, False
        cell = classify_secondary_cell(live_im, geom, row, col, rules=board_rules)
        marked = cell.state in (
            CellState.SECONDARY_LOCKED,
            CellState.SECONDARY_REJECTED,
            CellState.CLUE,
        )
        return marked, False

    read_fn = getattr(reader, "read", None)
    if callable(read_fn):
        live_state = read_fn(live_im)
        if live_state.status != GameStatus.PLAYING:
            return True, True
        sb = (
            live_state.tertiary_board
            if board_target == "tertiary"
            else live_state.secondary_board
        )
        if sb is not None and 0 <= row < sb.rows and 0 <= col < sb.cols:
            cell = sb.cell(row, col)
            marked = cell.state in (
                CellState.SECONDARY_LOCKED,
                CellState.SECONDARY_REJECTED,
                CellState.CLUE,
            )
            return marked, False
    return False, False


def _move_belief(action: Action) -> str:
    if action == Action.REVEAL:
        return "EMPTY (safe)"
    if action == Action.FLAG:
        return "MINE"
    if action == Action.SECONDARY_LOCK:
        return "SECONDARY LOCK (match)"
    if action == Action.SECONDARY_REJECT:
        return "SECONDARY REJECT (non-match)"
    return action.value


_TRACKING_RULE_IDS: frozenset[RuleId] = frozenset(
    {
        RuleId.R2E,
        RuleId.R2E_CARET,
        RuleId.R2L,
        RuleId.R2L_PRIME,
        RuleId.R2I,
        RuleId.R2U,
        RuleId.R2U_PRIME,
    }
)


def board_target_qualifier(board_target: str, state: GameState | None) -> str:
    """Return a concise qualifier like `'[2L], left'` for secondary/tertiary tracking boards."""
    if state is None or board_target not in ("secondary", "tertiary"):
        return ""
    parts: list[str] = []
    has_tert = state.tertiary_board is not None
    if state.hud.rules:
        raw_trules = tracking_board_rules(
            state.hud.rules, board_target, has_tertiary=has_tert
        )
        trules = [r for r in raw_trules if r in _TRACKING_RULE_IDS]
        # In 3-grid [2U][2E][2L], [2U] shares the secondary board with [2E]
        if (
            board_target == "secondary"
            and has_tert
            and RuleId.R2U in state.hud.rules
            and RuleId.R2E in trules
            and RuleId.R2U not in trules
        ):
            trules.append(RuleId.R2U)
        if trules:
            parts.append("/".join(f"[{r.value}]" for r in trules))
    tboard = state.tertiary_board if board_target == "tertiary" else state.secondary_board
    if (
        state.board is not None
        and state.board.geometry is not None
        and tboard is not None
        and tboard.geometry is not None
    ):
        if tboard.geometry.x_lines[0] < state.board.geometry.x_lines[0]:
            parts.append("left")
        elif tboard.geometry.x_lines[0] > state.board.geometry.x_lines[0]:
            parts.append("right")
    return ", ".join(parts)


def describe_board_target(board_target: str, state: GameState | None = None) -> str:
    """Return a human-readable board label such as `'secondary board ([2L], left)'`."""
    qual = board_target_qualifier(board_target, state)
    if qual:
        return f"{board_target} board ({qual})"
    return f"{board_target} board"


def _format_move_detail(mv: Move, state: GameState | None = None) -> str:
    board_desc = describe_board_target(mv.board_target, state)
    return (
        f"({mv.row}, {mv.col}) on {board_desc} — "
        f"believed {_move_belief(mv.action)} "
        f"[action={mv.action.value}, button={_button_for_action(mv.action)}, reason={mv.reason!r}]"
    )


def _format_coloring(board: Board) -> list[str]:
    if not any(cell.colored for row in board.cells for cell in row):
        return []
    for p in (0, 1):
        if all(
            cell.colored == ((r + c) % 2 == p)
            for r, row in enumerate(board.cells)
            for c, cell in enumerate(row)
        ):
            parity_label = "colored" if p == 0 else "uncolored"
            return [f"Coloring: checkerboard ((0, 0) is {parity_label})"]
    lines = ["Coloring ('#'=colored, '.'=uncolored):"]
    for row in board.cells:
        lines.append("".join("#" if cell.colored else "." for cell in row))
    return lines


def _format_board_section(label: str, state: GameState | None) -> list[str]:
    if state is None or state.board is None:
        return [f"{label}: <unavailable>"]
    b = state.board
    hud = state.hud
    lines = [
        f"{label} ({b.rows}x{b.cols}, rem_mines={hud.remaining_mines}/{hud.total_mines}, rem_cells={hud.remaining_cells}):",
        b.to_ascii(),
    ]
    lines.extend(_format_coloring(b))
    if state.secondary_board is not None:
        sb = state.secondary_board
        sec_qual = board_target_qualifier("secondary", state)
        sec_suffix = f" {sec_qual}" if sec_qual else ""
        lines.append(f"{label} secondary ({sb.rows}x{sb.cols}):{sec_suffix}")
        lines.append(sb.to_ascii())
    if state.tertiary_board is not None:
        tb = state.tertiary_board
        tert_qual = board_target_qualifier("tertiary", state)
        tert_suffix = f" {tert_qual}" if tert_qual else ""
        lines.append(f"{label} tertiary ({tb.rows}x{tb.cols}):{tert_suffix}")
        lines.append(tb.to_ascii())
    return lines


def format_failure_report(
    *,
    outcome: str,
    message: str,
    mode: str,
    puzzle_steps: int,
    current_state: GameState | None,
    initial_state: GameState | None,
    final_board_state: GameState | None,
    clicked_moves: list[Move],
    puzzle_moves: list[tuple[int, Move]],
) -> str:
    """Format a delimited diagnostic report for puzzle failures or stalls."""
    puzzle_id = "<unknown>"
    for st in (current_state, final_board_state, initial_state):
        if st is not None and st.hud.puzzle_id:
            puzzle_id = st.hud.puzzle_id
            break

    hud = None
    for st in (final_board_state, current_state, initial_state):
        if st is not None and st.hud.rules:
            hud = st.hud
            break
    if hud is None:
        for st in (current_state, final_board_state, initial_state):
            if st is not None:
                hud = st.hud
                break

    lines = [
        FAILURE_REPORT_START,
        f"FAILURE REPORT ({outcome})",
        f"Message:    {message}",
    ]
    if current_state is not None and current_state.dialog.header_text:
        lines.append(f"Dialog:     {current_state.dialog.header_text}")
    lines.append(f"Puzzle ID:  {puzzle_id}")
    if hud is not None:
        lines.append(
            f"Rules:      {[r.value for r in hud.rules]} (coloring={hud.has_coloring})"
        )
        lines.append(
            f"Mines/Grid: total={hud.total_mines} grid_spec={hud.grid_spec} "
            f"mode={mode} puzzle_steps={puzzle_steps}"
        )
    else:
        lines.append(f"Mines/Grid: total=None grid_spec=None mode={mode} puzzle_steps={puzzle_steps}")

    move_ctx_state = final_board_state or initial_state or current_state
    if len(clicked_moves) == 1:
        lines.append("Clicked space:")
        lines.append(f"  {_format_move_detail(clicked_moves[0], move_ctx_state)}")
    elif len(clicked_moves) > 1:
        lines.append("Clicked spaces (batch step — one of these triggered the error):")
        for idx, mv in enumerate(clicked_moves, start=1):
            lines.append(f"  {idx}. {_format_move_detail(mv, move_ctx_state)}")
    else:
        lines.append("Clicked space: <none>")

    lines.extend(_format_board_section("Initial board", initial_state))
    final_label = (
        "Final board (last observed before failure)"
        if current_state is not None and current_state.board is None and final_board_state is not None
        else "Final board"
    )
    lines.extend(_format_board_section(final_label, final_board_state))

    if puzzle_moves:
        lines.append(f"Puzzle move history ({len(puzzle_moves)} move(s)):")
        for step_no, mv in puzzle_moves:
            lines.append(f"  Step {step_no}: {_format_move_detail(mv, move_ctx_state)}")

    lines.append(FAILURE_REPORT_END)
    return "\n".join(lines)


class SolverController:
    """Runs the capture -> parse -> solve -> click -> verify loop."""

    def __init__(
        self,
        backend: GameBackend,
        reader: ScreenReader | None = None,
        solver: SolverEngine | None = None,
        menu_reader: Callable[[Image.Image], MenuState] | None = None,
        exit_button_detector: Callable[[Image.Image], Rect | None] | None = None,
    ) -> None:
        self.backend = backend
        self.reader = reader if reader is not None else ScreenReader()
        self.solver = solver if solver is not None else SolverEngine()
        self.menu_reader = menu_reader if menu_reader is not None else detect_menu
        self.exit_button_detector = (
            exit_button_detector if exit_button_detector is not None else detect_exit_button
        )

    def _abort_message(self) -> str:
        reason_fn = getattr(self.backend, "abort_reason", None)
        if callable(reason_fn):
            reason = reason_fn()
            if isinstance(reason, str) and reason:
                return f"Aborted by user ({reason})."
        return "Aborted by user (ESC pressed)."

    def _sleep_abortable(self, seconds: float) -> bool:
        """Sleep for `seconds` in small slices; return True if aborted."""
        if seconds <= 0:
            return self.backend.should_abort()
        stop_ev = getattr(self.backend, "stop_event", None)
        has_stop_event = isinstance(stop_ev, threading.Event)
        deadline = time.monotonic() + seconds
        while True:
            if self.backend.should_abort():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            delay = min(0.1, remaining)
            if has_stop_event:
                stop_ev.wait(delay)
            else:
                time.sleep(delay)

    def _capture_consistent_state(
        self,
        retries: int = 3,
        retry_delay: float = 0.15,
        require_perfect_counter: bool = False,
    ) -> tuple[Image.Image, GameState]:
        im = self.backend.capture()
        state = self.reader.read(im)
        for _ in range(retries):
            board_ready = (
                (state.status != GameStatus.PLAYING)
                or (state.finish_button is not None)
                or (state.board is not None and _is_hud_consistent(state))
            )
            counter_ok = (
                (not require_perfect_counter)
                or (state.status in (GameStatus.RULES_START, GameStatus.RULE_COMBO))
                or (state.hud.perfect_clears is not None)
            )
            if board_ready and counter_ok:
                break
            time.sleep(retry_delay)
            im = self.backend.capture()
            state = self.reader.read(im)
        if (
            state.status == GameStatus.PLAYING
            and state.finish_button is None
            and state.board is not None
            and not _is_hud_consistent(state)
        ):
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

    def _wait_for_perfect_counter(
        self,
        im: Image.Image,
        state: GameState,
        *,
        delay: float = 5.0,
        retries: int = 2,
    ) -> tuple[Image.Image, GameState, bool]:
        """Wait and re-capture when the lower-right perfect-solve counter is obstructed (e.g. Steam toast).

        Returns `(im, state, aborted)`.
        """
        if state.hud.perfect_clears is not None or retries <= 0:
            return im, state, False
        for attempt in range(1, retries + 1):
            logger.warning(
                "Lower-right perfect-solve counter obstructed or unreadable; "
                "waiting %.1fs before retry %d/%d.",
                delay,
                attempt,
                retries,
            )
            if self._sleep_abortable(delay):
                return im, state, True
            im, state = self._capture_consistent_state(require_perfect_counter=True)
            if state.hud.perfect_clears is not None:
                return im, state, False
        return im, state, False

    def _save_debug(self, debug_dir: Path | None, im: Image.Image, label: str) -> None:
        if debug_dir is None:
            return
        debug_dir.mkdir(parents=True, exist_ok=True)
        out = debug_dir / f"{int(time.time() * 1000)}_{label}.png"
        im.save(out)
        logger.info("Saved debug screenshot to %s", out)

    def _emit_failure_report(
        self,
        *,
        outcome: str,
        message: str,
        mode: str,
        puzzle_steps: int,
        current_state: GameState | None,
        initial_state: GameState | None,
        final_board_state: GameState | None,
        clicked_moves: list[Move],
        puzzle_moves: list[tuple[int, Move]],
    ) -> str:
        report = format_failure_report(
            outcome=outcome,
            message=message,
            mode=mode,
            puzzle_steps=puzzle_steps,
            current_state=current_state,
            initial_state=initial_state,
            final_board_state=final_board_state,
            clicked_moves=clicked_moves,
            puzzle_moves=puzzle_moves,
        )
        logger.error("\n%s", report)
        return report

    def run(
        self,
        mode: str = "batch",
        dry_run: bool = False,
        click_delay: float = 0.15,
        max_steps: int = 200,
        debug_dir: Path | None = None,
        frame_wait_timeout: float = 1.0,
        solve_count: int | None = None,
        solve_to: int | None = None,
        next_level_delay: float = 2.0,
        rules_start_delay: float = 2.0,
        rule_combo_delay: float = 1.0,
        modal_wait_timeout: float = 1.5,
        counter_retry_delay: float = 5.0,
        counter_retries: int = 2,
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
            prev_tert_board: Board | None = None
            initial_state: GameState | None = None
            prev_board_state: GameState | None = None
            puzzle_moves: list[tuple[int, Move]] = []
            last_step_moves: list[Move] = []
            puzzle_steps = 0
            puzzle_start_perfect_clears: int | None = None
            unsat_retries = 0
            consecutive_finish_clicks = 0

            for _ in range(1, max_steps + 1):
                if self.backend.should_abort():
                    return RunResult(
                        outcome="ABORTED",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=last_state,
                        message=self._abort_message(),
                    )

                im, state = self._capture_consistent_state(
                    require_perfect_counter=(solve_to is not None)
                )
                last_state = state

                unchanged_ok_clicks = 0
                total_ok_clicks = 0
                max_rule_combo_dialogs = 20
                while state.status in (GameStatus.RULES_START, GameStatus.RULE_COMBO):
                    if state.status == GameStatus.RULES_START:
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
                                message=self._abort_message(),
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
                                message=self._abort_message(),
                            )

                        im, state = self._capture_consistent_state(
                            require_perfect_counter=(solve_to is not None)
                        )
                        last_state = state
                        continue

                    # GameStatus.RULE_COMBO — click "OK" repeatedly until all rule combo dialogs clear
                    if dry_run:
                        return RunResult(
                            outcome="DRY_RUN",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Dry-run stopped on rule combo dialog (would click OK).",
                        )

                    if unchanged_ok_clicks >= 2:
                        self._save_debug(debug_dir, im, "rule_combo_stuck")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Failed to dismiss rule combo dialog after clicking OK.",
                        )

                    if total_ok_clicks >= max_rule_combo_dialogs:
                        self._save_debug(debug_dir, im, "rule_combo_limit")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=(
                                f"Exceeded maximum consecutive rule combo dialogs "
                                f"({max_rule_combo_dialogs}) after clicking OK."
                            ),
                        )

                    ok_btn = state.dialog.buttons.get("OK")
                    if ok_btn is None:
                        self._save_debug(debug_dir, im, "no_ok_button")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message="Could not locate 'OK' button on rule combo dialog.",
                        )

                    if self.backend.should_abort():
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=self._abort_message(),
                        )

                    prev_dialog_im = im
                    prev_dialog_header = state.dialog.header_text
                    ox, oy = ok_btn.center
                    total_ok_clicks += 1
                    logger.info(
                        "Rule combo dialog #%d detected (%s); clicking 'OK' at (%d, %d) and waiting %.1fs.",
                        total_ok_clicks,
                        prev_dialog_header or "rule illustration",
                        ox,
                        oy,
                        rule_combo_delay,
                    )
                    self.backend.click(ox, oy, "left")
                    if self._sleep_abortable(rule_combo_delay):
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=self._abort_message(),
                        )

                    im, state = self._capture_consistent_state(
                        require_perfect_counter=(solve_to is not None)
                    )
                    last_state = state
                    if state.status == GameStatus.RULE_COMBO:
                        if (
                            _images_differ(prev_dialog_im, im)
                            or state.dialog.header_text != prev_dialog_header
                        ):
                            unchanged_ok_clicks = 0
                        else:
                            unchanged_ok_clicks += 1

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
                                message=self._abort_message(),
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
                        if state.hud.perfect_clears is None:
                            im, state, aborted = self._wait_for_perfect_counter(
                                im, state, delay=counter_retry_delay, retries=counter_retries
                            )
                            last_state = state
                            if aborted:
                                return RunResult(
                                    outcome="ABORTED",
                                    steps=total_steps,
                                    puzzles_cleared=puzzles_cleared,
                                    moves_executed=executed,
                                    last_state=state,
                                    message=self._abort_message(),
                                )
                            if state.status != GameStatus.PERFECT_CLEAR:
                                continue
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
                            message=self._abort_message(),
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
                            message=self._abort_message(),
                        )
                    break

                if state.status == GameStatus.SOLVED:
                    if multi_mode and puzzle_steps == 0:
                        if solve_to is not None:
                            if state.hud.perfect_clears is None:
                                im, state, aborted = self._wait_for_perfect_counter(
                                    im, state, delay=counter_retry_delay, retries=counter_retries
                                )
                                last_state = state
                                if aborted:
                                    return RunResult(
                                        outcome="ABORTED",
                                        steps=total_steps,
                                        puzzles_cleared=puzzles_cleared,
                                        moves_executed=executed,
                                        last_state=state,
                                        message=self._abort_message(),
                                    )
                                if state.status != GameStatus.SOLVED:
                                    continue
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
                                message=self._abort_message(),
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
                                message=self._abort_message(),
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
                    msg = (
                        f"Failure dialog detected ({state.dialog.header_text})."
                        if state.dialog.header_text
                        else "Failure dialog detected (clicked a mine)."
                    )
                    report = self._emit_failure_report(
                        outcome="FAILURE",
                        message=msg,
                        mode=mode,
                        puzzle_steps=puzzle_steps,
                        current_state=state,
                        initial_state=initial_state,
                        final_board_state=prev_board_state,
                        clicked_moves=last_step_moves,
                        puzzle_moves=puzzle_moves,
                    )
                    self._save_debug(debug_dir, im, "failure")
                    return RunResult(
                        outcome="FAILURE",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message=msg,
                        failure_report=report,
                    )

                if state.finish_button is None and (state.board is None or state.board.geometry is None):
                    msg = "Could not detect game board in screenshot."
                    report = self._emit_failure_report(
                        outcome="ERROR",
                        message=msg,
                        mode=mode,
                        puzzle_steps=puzzle_steps,
                        current_state=state,
                        initial_state=initial_state,
                        final_board_state=prev_board_state,
                        clicked_moves=[],
                        puzzle_moves=puzzle_moves,
                    )
                    self._save_debug(debug_dir, im, "no_board")
                    return RunResult(
                        outcome="ERROR",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message=msg,
                        failure_report=report,
                    )

                consecutive_next_clicks = 0

                if solve_to is not None and puzzle_steps == 0:
                    if state.hud.perfect_clears is None:
                        im, state, aborted = self._wait_for_perfect_counter(
                            im, state, delay=counter_retry_delay, retries=counter_retries
                        )
                        last_state = state
                        if aborted:
                            return RunResult(
                                outcome="ABORTED",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message=self._abort_message(),
                            )
                        if state.status != GameStatus.PLAYING or (
                            state.finish_button is None
                            and (state.board is None or state.board.geometry is None)
                        ):
                            continue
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

                if state.finish_button is not None and consecutive_finish_clicks < 2:
                    if dry_run:
                        return RunResult(
                            outcome="DRY_RUN",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=(
                                "Dry-run detected yellow checkmark auto-finish button "
                                "(would click to finish puzzle)."
                            ),
                        )
                    if self.backend.should_abort():
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=self._abort_message(),
                        )
                    if state.board is not None:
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
                        if initial_state is None:
                            initial_state = state
                        prev_board = state.board
                        prev_sec_board = state.secondary_board
                        prev_tert_board = state.tertiary_board
                        prev_board_state = state

                    total_steps += 1
                    puzzle_steps += 1
                    consecutive_finish_clicks += 1
                    last_step_moves = []
                    fx, fy = state.finish_button.center
                    logger.info(
                        "Step %d: Yellow checkmark auto-finish button detected; "
                        "clicking at (%d, %d) to finish puzzle.",
                        total_steps,
                        fx,
                        fy,
                    )
                    self.backend.click(fx, fy, "left")

                    if frame_wait_timeout > 0:
                        deadline = time.monotonic() + frame_wait_timeout
                        while time.monotonic() < deadline:
                            if self.backend.should_abort():
                                return RunResult(
                                    outcome="ABORTED",
                                    steps=total_steps,
                                    puzzles_cleared=puzzles_cleared,
                                    moves_executed=executed,
                                    last_state=state,
                                    message=self._abort_message(),
                                )
                            next_im = self.backend.capture()
                            if _images_differ(im, next_im):
                                break
                            time.sleep(0.03)
                    if click_delay > 0:
                        time.sleep(click_delay)
                    continue

                if state.finish_button is not None:
                    logger.warning(
                        "Yellow checkmark auto-finish button still visible after %d click(s); "
                        "falling back to normal cell moves.",
                        consecutive_finish_clicks,
                    )
                    if state.board is None or state.board.geometry is None:
                        msg = "Could not detect game board in screenshot."
                        report = self._emit_failure_report(
                            outcome="ERROR",
                            message=msg,
                            mode=mode,
                            puzzle_steps=puzzle_steps,
                            current_state=state,
                            initial_state=initial_state,
                            final_board_state=prev_board_state,
                            clicked_moves=[],
                            puzzle_moves=puzzle_moves,
                        )
                        self._save_debug(debug_dir, im, "no_board")
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=msg,
                            failure_report=report,
                        )
                else:
                    consecutive_finish_clicks = 0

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
                                "Initial %s (%dx%d):\n%s",
                                describe_board_target("secondary", state),
                                state.secondary_board.rows,
                                state.secondary_board.cols,
                                state.secondary_board.to_ascii(),
                            )
                        if state.tertiary_board is not None:
                            logger.info(
                                "Initial %s (%dx%d):\n%s",
                                describe_board_target("tertiary", state),
                                state.tertiary_board.rows,
                                state.tertiary_board.cols,
                                state.tertiary_board.to_ascii(),
                            )
                    else:
                        changes = _diff_boards(prev_board, state.board)
                        sec_changes: list[str] = []
                        if prev_sec_board is not None and state.secondary_board is not None:
                            sec_changes = _diff_boards(prev_sec_board, state.secondary_board)
                        tert_changes: list[str] = []
                        if prev_tert_board is not None and state.tertiary_board is not None:
                            tert_changes = _diff_boards(prev_tert_board, state.tertiary_board)
                        if changes:
                            logger.info(
                                "Board update (rem mines=%s, cells=%s): %s",
                                state.hud.remaining_mines,
                                state.hud.remaining_cells,
                                ", ".join(changes),
                            )
                        if sec_changes:
                            logger.info(
                                "%s update: %s",
                                describe_board_target("secondary", state).capitalize(),
                                ", ".join(sec_changes),
                            )
                        if tert_changes:
                            logger.info(
                                "%s update: %s",
                                describe_board_target("tertiary", state).capitalize(),
                                ", ".join(tert_changes),
                            )
                        if not changes and not sec_changes and not tert_changes:
                            logger.warning(
                                "No board cell changes detected after previous step (rem mines=%s, cells=%s)",
                                state.hud.remaining_mines,
                                state.hud.remaining_cells,
                            )
                if initial_state is None:
                    initial_state = state
                prev_board = state.board
                prev_sec_board = state.secondary_board
                prev_tert_board = state.tertiary_board
                prev_board_state = state

                try:
                    if isinstance(self.solver, SolverEngine):
                        moves = self.solver.find_forced_moves(
                            state, find_all=True, should_abort=self.backend.should_abort
                        )
                    else:
                        moves = self.solver.find_forced_moves(state, find_all=True)
                except SolverAbortedError:
                    return RunResult(
                        outcome="ABORTED",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message=self._abort_message(),
                    )
                except SolverError as exc:
                    if (
                        isinstance(exc, UnsatisfiableBoardError)
                        and not dry_run
                        and puzzle_steps > 0
                        and unsat_retries < 3
                    ):
                        unsat_retries += 1
                        logger.warning(
                            "Transient board contradiction after step %d (%s); "
                            "re-capturing (attempt %d/3) to allow animations/modals to settle.",
                            puzzle_steps,
                            exc,
                            unsat_retries,
                        )
                        retry_wait = 0.2 if (click_delay > 0 or frame_wait_timeout > 0) else 0.0
                        if self._sleep_abortable(retry_wait):
                            return RunResult(
                                outcome="ABORTED",
                                steps=total_steps,
                                puzzles_cleared=puzzles_cleared,
                                moves_executed=executed,
                                last_state=state,
                                message=self._abort_message(),
                            )
                        continue
                    msg = str(exc)
                    report = self._emit_failure_report(
                        outcome="ERROR",
                        message=msg,
                        mode=mode,
                        puzzle_steps=puzzle_steps,
                        current_state=state,
                        initial_state=initial_state,
                        final_board_state=state,
                        clicked_moves=[],
                        puzzle_moves=puzzle_moves,
                    )
                    self._save_debug(debug_dir, im, "solver_error")
                    return RunResult(
                        outcome="ERROR",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message=msg,
                        failure_report=report,
                    )

                unsat_retries = 0
                if not moves:
                    msg = "No deterministically forced moves found (refusing to guess)."
                    report = self._emit_failure_report(
                        outcome="STUCK",
                        message=msg,
                        mode=mode,
                        puzzle_steps=puzzle_steps,
                        current_state=state,
                        initial_state=initial_state,
                        final_board_state=state,
                        clicked_moves=[],
                        puzzle_moves=puzzle_moves,
                    )
                    self._save_debug(debug_dir, im, "stuck")
                    return RunResult(
                        outcome="STUCK",
                        steps=total_steps,
                        puzzles_cleared=puzzles_cleared,
                        moves_executed=executed,
                        last_state=state,
                        message=msg,
                        failure_report=report,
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

                to_run = (
                    moves[:1]
                    if mode == "single"
                    else _prune_redundant_batch_moves(moves, state)
                )
                last_step_moves = []
                prev_im = im
                clicks_in_batch = 0
                live_im_settled = False
                est_rem_cells = state.board.count_state(CellState.UNREVEALED)
                est_rem_mines = state.hud.remaining_mines
                if est_rem_mines is None and state.hud.total_mines is not None:
                    est_rem_mines = state.hud.total_mines - state.board.count_state(CellState.FLAG)
                for move_idx, mv in enumerate(to_run):
                    auto_finish_eligible = (
                        est_rem_cells > 0
                        and est_rem_mines is not None
                        and (est_rem_mines == 0 or est_rem_mines == est_rem_cells)
                    )
                    if self.backend.should_abort():
                        return RunResult(
                            outcome="ABORTED",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=self._abort_message(),
                        )
                    if mv.board_target == "tertiary":
                        target_board = state.tertiary_board
                    elif mv.board_target == "secondary":
                        target_board = state.secondary_board
                    else:
                        target_board = state.board
                    if target_board is None or target_board.geometry is None:
                        msg = f"Missing geometry for target board {mv.board_target!r}."
                        report = self._emit_failure_report(
                            outcome="ERROR",
                            message=msg,
                            mode=mode,
                            puzzle_steps=puzzle_steps,
                            current_state=state,
                            initial_state=initial_state,
                            final_board_state=state,
                            clicked_moves=[mv],
                            puzzle_moves=puzzle_moves,
                        )
                        return RunResult(
                            outcome="ERROR",
                            steps=total_steps,
                            puzzles_cleared=puzzles_cleared,
                            moves_executed=executed,
                            last_state=state,
                            message=msg,
                            failure_report=report,
                        )
                    board_desc = describe_board_target(mv.board_target, state)
                    board_suffix = f" on {board_desc}" if mv.board_target != "primary" else ""
                    if mv.board_target in ("secondary", "tertiary") and clicks_in_batch > 0:
                        if not live_im_settled and (click_delay > 0 or frame_wait_timeout <= 0):
                            live_im = self.backend.capture()
                            norm_live = normalize_canvas(live_im)[0]
                            if has_modal_dialog(norm_live):
                                logger.info(
                                    "Modal dialog detected mid-batch before %s (%d, %d)%s; "
                                    "stopping batch early.",
                                    mv.action.value,
                                    mv.row,
                                    mv.col,
                                    board_suffix,
                                )
                                break
                            if auto_finish_eligible and _has_finish_button(
                                self.reader, live_im, norm_canvas=norm_live
                            ):
                                logger.info(
                                    "Yellow checkmark auto-finish button detected mid-batch before %s (%d, %d)%s; "
                                    "stopping batch early.",
                                    mv.action.value,
                                    mv.row,
                                    mv.col,
                                    board_suffix,
                                )
                                break
                            prev_im = live_im
                            live_im_settled = True
                        else:
                            live_im = prev_im
                        already_marked, stop_batch = _is_secondary_cell_marked(
                            self.reader,
                            live_im,
                            target_board.geometry,
                            mv.row,
                            mv.col,
                            state.hud.rules,
                            board_target=mv.board_target,
                            has_tertiary=state.tertiary_board is not None,
                        )
                        if stop_batch:
                            logger.info(
                                "Game state changed mid-batch before %s (%d, %d)%s; "
                                "stopping batch early.",
                                mv.action.value,
                                mv.row,
                                mv.col,
                                board_suffix,
                            )
                            break
                        if already_marked:
                            logger.info(
                                "Step %d: skipping %s (%d, %d) — already marked on %s.",
                                total_steps,
                                mv.action.value,
                                mv.row,
                                mv.col,
                                board_desc,
                            )
                            continue

                    cx, cy = target_board.geometry.cell_center(mv.row, mv.col)
                    btn = _button_for_action(mv.action)
                    logger.info(
                        "Step %d: %s (%d, %d)%s via %s click at (%d, %d) [%s]",
                        total_steps,
                        mv.action.value,
                        mv.row,
                        mv.col,
                        board_suffix,
                        btn,
                        cx,
                        cy,
                        mv.reason,
                    )
                    self.backend.click(cx, cy, btn)
                    executed.append(mv)
                    last_step_moves.append(mv)
                    puzzle_moves.append((puzzle_steps, mv))
                    clicks_in_batch += 1
                    live_im_settled = False
                    if mv.board_target == "primary":
                        if mv.action == Action.FLAG:
                            est_rem_cells = max(0, est_rem_cells - 1)
                            if est_rem_mines is not None:
                                est_rem_mines = max(0, est_rem_mines - 1)
                        elif mv.action == Action.REVEAL:
                            est_rem_cells = max(0, est_rem_cells - 1)
                    auto_finish_eligible = (
                        est_rem_cells > 0
                        and est_rem_mines is not None
                        and (est_rem_mines == 0 or est_rem_mines == est_rem_cells)
                    )

                    # Wait briefly for visual frame update after each click
                    if frame_wait_timeout > 0:
                        deadline = time.monotonic() + frame_wait_timeout
                        frame_changed = False
                        while time.monotonic() < deadline:
                            if self.backend.should_abort():
                                return RunResult(
                                    outcome="ABORTED",
                                    steps=total_steps,
                                    puzzles_cleared=puzzles_cleared,
                                    moves_executed=executed,
                                    last_state=state,
                                    message=self._abort_message(),
                                )
                            next_im = self.backend.capture()
                            if _images_differ(prev_im, next_im):
                                prev_im = next_im
                                frame_changed = True
                                break
                            time.sleep(0.03)
                        if move_idx + 1 < len(to_run):
                            if not frame_changed:
                                logger.warning(
                                    "No visual change detected after %s (%d, %d)%s; "
                                    "stopping batch early to re-sync board state.",
                                    mv.action.value,
                                    mv.row,
                                    mv.col,
                                    board_suffix,
                                )
                                break
                            norm_prev = normalize_canvas(prev_im)[0]
                            if has_modal_dialog(norm_prev):
                                logger.info(
                                    "Modal dialog detected mid-batch after %s (%d, %d)%s; "
                                    "stopping batch early.",
                                    mv.action.value,
                                    mv.row,
                                    mv.col,
                                    board_suffix,
                                )
                                break
                            if auto_finish_eligible and _has_finish_button(
                                self.reader, prev_im, norm_canvas=norm_prev
                            ):
                                logger.info(
                                    "Yellow checkmark auto-finish button detected mid-batch after %s (%d, %d)%s; "
                                    "stopping batch early.",
                                    mv.action.value,
                                    mv.row,
                                    mv.col,
                                    board_suffix,
                                )
                                break

                    if click_delay > 0:
                        time.sleep(click_delay)
                        if move_idx + 1 < len(to_run) and auto_finish_eligible:
                            post_im = self.backend.capture()
                            norm_post = normalize_canvas(post_im)[0]
                            if has_modal_dialog(norm_post):
                                logger.info(
                                    "Modal dialog detected mid-batch after %s (%d, %d)%s; "
                                    "stopping batch early.",
                                    mv.action.value,
                                    mv.row,
                                    mv.col,
                                    board_suffix,
                                )
                                break
                            if _has_finish_button(self.reader, post_im, norm_canvas=norm_post):
                                logger.info(
                                    "Yellow checkmark auto-finish button detected mid-batch after %s (%d, %d)%s; "
                                    "stopping batch early.",
                                    mv.action.value,
                                    mv.row,
                                    mv.col,
                                    board_suffix,
                                )
                                break
                            prev_im = post_im
                            live_im_settled = True
                    elif (
                        frame_wait_timeout <= 0
                        and move_idx + 1 < len(to_run)
                        and auto_finish_eligible
                    ):
                        post_im = self.backend.capture()
                        norm_post = normalize_canvas(post_im)[0]
                        if _has_finish_button(self.reader, post_im, norm_canvas=norm_post):
                            logger.info(
                                "Yellow checkmark auto-finish button detected mid-batch after %s (%d, %d)%s; "
                                "stopping batch early.",
                                mv.action.value,
                                mv.row,
                                mv.col,
                                board_suffix,
                            )
                            break
                        prev_im = post_im
                        live_im_settled = True
            else:
                msg = f"Reached max_steps={max_steps}."
                report = self._emit_failure_report(
                    outcome="MAX_STEPS",
                    message=msg,
                    mode=mode,
                    puzzle_steps=puzzle_steps,
                    current_state=last_state,
                    initial_state=initial_state,
                    final_board_state=prev_board_state,
                    clicked_moves=[],
                    puzzle_moves=puzzle_moves,
                )
                return RunResult(
                    outcome="MAX_STEPS",
                    steps=total_steps,
                    puzzles_cleared=puzzles_cleared,
                    moves_executed=executed,
                    last_state=last_state,
                    message=msg,
                    failure_report=report,
                )

    def _capture_menu_state(
        self,
        expected_kind: MenuScreenKind | None = None,
        retries: int = 4,
        retry_delay: float = 0.25,
    ) -> tuple[Image.Image, MenuState, bool]:
        """Capture and classify menu screen, retrying briefly while transitions settle.

        Returns `(image, menu_state, aborted)`.
        """
        im = self.backend.capture()
        menu = self.menu_reader(im)
        for _ in range(retries):
            if self.backend.should_abort():
                return im, menu, True
            if expected_kind is None and menu.kind != MenuScreenKind.UNKNOWN:
                break
            if expected_kind is not None and menu.kind == expected_kind:
                break
            if self._sleep_abortable(retry_delay):
                return im, menu, True
            im = self.backend.capture()
            menu = self.menu_reader(im)
        return im, menu, False

    @staticmethod
    def _dialog_close_point(dialog: DialogInfo) -> tuple[int, int] | None:
        """Return click coordinates for a modal dialog's upper-right `'x'` close button."""
        if dialog.close_button is not None:
            return dialog.close_button.center
        if dialog.modal_rect is not None:
            modal = dialog.modal_rect
            return int(modal.x + modal.w * 0.963), int(modal.y + modal.h * 0.084)
        return None

    def _exit_to_menu(
        self,
        expected_kind: MenuScreenKind,
        menu_transition_delay: float = 1.5,
        debug_dir: Path | None = None,
    ) -> str:
        """Navigate back from a puzzle or dialog screen to the expected menu screen.

        Returns `"OK"`, `"ABORTED"`, or `"ERROR"`.
        """
        for _ in range(12):
            if self.backend.should_abort():
                return "ABORTED"
            im = self.backend.capture()
            if self.menu_reader(im).kind == expected_kind:
                return "OK"
            state = self.reader.read(im)
            if state.status == GameStatus.PERFECT_CLEAR:
                back_btn = state.dialog.buttons.get("Back")
                if back_btn is not None:
                    bx, by = back_btn.center
                    logger.info("Clicking 'Back' on Perfect clear dialog at (%d, %d).", bx, by)
                    self.backend.click(bx, by, "left")
                else:
                    close_pt = self._dialog_close_point(state.dialog)
                    if close_pt is None:
                        self._save_debug(debug_dir, im, "autocomplete_no_back_or_close")
                        return "ERROR"
                    cx, cy = close_pt
                    logger.info(
                        "No 'Back' button on Perfect clear dialog; clicking dialog close 'x' at (%d, %d).",
                        cx,
                        cy,
                    )
                    self.backend.click(cx, cy, "left")
            elif state.status == GameStatus.FAILURE:
                restart_btn = state.dialog.buttons.get("Restart")
                if restart_btn is not None:
                    rx, ry = restart_btn.center
                    logger.info(
                        "Failure dialog detected; clicking 'Restart' at (%d, %d) before exiting.",
                        rx,
                        ry,
                    )
                    self.backend.click(rx, ry, "left")
                else:
                    close_pt = self._dialog_close_point(state.dialog)
                    if close_pt is None:
                        self._save_debug(debug_dir, im, "autocomplete_no_restart_button")
                        return "ERROR"
                    cx, cy = close_pt
                    logger.info(
                        "Failure dialog detected without 'Restart'; clicking dialog close 'x' at (%d, %d).",
                        cx,
                        cy,
                    )
                    self.backend.click(cx, cy, "left")
            elif state.status == GameStatus.RULES_START:
                close_pt = self._dialog_close_point(state.dialog)
                if close_pt is None:
                    self._save_debug(debug_dir, im, "autocomplete_no_rules_modal")
                    return "ERROR"
                cx, cy = close_pt
                logger.info(
                    "Intro rules dialog detected while exiting; clicking close 'x' at (%d, %d).",
                    cx,
                    cy,
                )
                self.backend.click(cx, cy, "left")
            elif state.status == GameStatus.RULE_COMBO:
                ok_btn = state.dialog.buttons.get("OK")
                if ok_btn is None:
                    self._save_debug(debug_dir, im, "autocomplete_no_ok_button")
                    return "ERROR"
                ox, oy = ok_btn.center
                logger.info(
                    "Rule combo dialog detected while exiting; clicking 'OK' at (%d, %d).",
                    ox,
                    oy,
                )
                self.backend.click(ox, oy, "left")
            else:
                exit_btn = self.exit_button_detector(im)
                if exit_btn is None:
                    self._save_debug(debug_dir, im, "autocomplete_no_exit_button")
                    return "ERROR"
                ex, ey = exit_btn.center
                logger.info("Clicking top-right X exit button at (%d, %d).", ex, ey)
                self.backend.click(ex, ey, "left")

            if self._sleep_abortable(menu_transition_delay):
                return "ABORTED"

        im = self.backend.capture()
        if self.menu_reader(im).kind == expected_kind:
            return "OK"
        self._save_debug(debug_dir, im, "autocomplete_exit_failed")
        return "ERROR"

    def run_autocomplete(
        self,
        mode: str = "batch",
        dry_run: bool = False,
        click_delay: float = 0.15,
        max_steps: int = 200,
        debug_dir: Path | None = None,
        frame_wait_timeout: float = 1.0,
        next_level_delay: float = 2.0,
        rules_start_delay: float = 2.0,
        rule_combo_delay: float = 1.0,
        modal_wait_timeout: float = 1.5,
        menu_transition_delay: float = 1.5,
        level_list_target: int = 10,
    ) -> RunResult:
        """Autocomplete all eligible sections/squares from a Level List or Grid menu screen."""
        if mode not in ("single", "batch"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        if self.backend.should_abort():
            return RunResult(
                outcome="ABORTED",
                message=self._abort_message(),
            )

        im, menu, aborted = self._capture_menu_state(expected_kind=None, retries=1, retry_delay=0.15)
        if aborted:
            return RunResult(
                outcome="ABORTED",
                message=self._abort_message(),
            )
        if menu.kind == MenuScreenKind.UNKNOWN:
            self._save_debug(debug_dir, im, "autocomplete_unknown_screen")
            return RunResult(
                outcome="ERROR",
                message="Could not identify current screen as Level List or Grid.",
            )

        expected_kind = menu.kind
        initial_eligible = sum(1 for e in menu.entries if e.status == MenuEntryStatus.ELIGIBLE)
        if dry_run:
            return RunResult(
                outcome="DRY_RUN",
                message=(
                    f"Dry-run detected {expected_kind.value} menu with "
                    f"{initial_eligible} eligible section(s)."
                ),
            )

        visited: list[MenuEntry] = []
        sections_attempted = 0
        sections_completed = 0
        sections_failed = 0
        total_steps = 0
        total_puzzles_cleared = 0
        last_state: GameState | None = None

        while True:
            if self.backend.should_abort():
                return RunResult(
                    outcome="ABORTED",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=self._abort_message(),
                )

            im, menu, aborted = self._capture_menu_state(expected_kind=expected_kind)
            if aborted:
                return RunResult(
                    outcome="ABORTED",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=self._abort_message(),
                )
            if menu.kind != expected_kind:
                self._save_debug(debug_dir, im, "autocomplete_lost_menu")
                return RunResult(
                    outcome="ERROR",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=(
                        f"Expected {expected_kind.value} menu screen, "
                        f"but detected {menu.kind.value}."
                    ),
                )

            eligible = [
                e
                for e in menu.entries
                if e.status == MenuEntryStatus.ELIGIBLE
                and not any(entries_match(e, v) for v in visited)
            ]
            if not eligible:
                return RunResult(
                    outcome="AUTOCOMPLETE_DONE",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=(
                        f"Autocomplete finished on {expected_kind.value}: "
                        f"{sections_attempted} attempted, {sections_completed} completed, "
                        f"{sections_failed} failed ({total_puzzles_cleared} puzzle(s) cleared)."
                    ),
                )

            target = eligible[0]
            visited.append(target)
            sections_attempted += 1
            tx, ty = target.rect.center
            logger.info(
                "Autocomplete [%s] section #%d: clicking (%d, %d) (grid_pos=%s, remaining_unvisited=%d).",
                expected_kind.value,
                sections_attempted,
                tx,
                ty,
                target.grid_pos,
                len(eligible),
            )
            self.backend.click(tx, ty, "left")
            if self._sleep_abortable(menu_transition_delay):
                return RunResult(
                    outcome="ABORTED",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=self._abort_message(),
                )

            # Verify we actually left the menu before invoking the puzzle solver
            chk_im = self.backend.capture()
            if self.menu_reader(chk_im).kind == expected_kind:
                if self._sleep_abortable(0.5):
                    return RunResult(
                        outcome="ABORTED",
                        steps=total_steps,
                        puzzles_cleared=total_puzzles_cleared,
                        sections_attempted=sections_attempted,
                        sections_completed=sections_completed,
                        sections_failed=sections_failed,
                        last_state=last_state,
                        message=self._abort_message(),
                    )
                chk_im = self.backend.capture()
                if self.menu_reader(chk_im).kind == expected_kind:
                    logger.warning(
                        "Section #%d at (%d, %d) did not open after clicking; skipping without retry.",
                        sections_attempted,
                        tx,
                        ty,
                    )
                    sections_failed += 1
                    continue

            is_single_solve_page = any(
                s.selected and s.is_double_bang_nav for s in menu.nav_sections
            )
            if target.solve_to_target is not None:
                solve_kwargs: dict[str, object] = {
                    "solve_to": target.solve_to_target,
                    "solve_count": None,
                }
            elif expected_kind == MenuScreenKind.LEVEL_LIST and not is_single_solve_page:
                solve_kwargs = {"solve_to": level_list_target, "solve_count": None}
            else:
                solve_kwargs = {"solve_count": 1, "solve_to": None}
            res = self.run(
                mode=mode,
                dry_run=False,
                click_delay=click_delay,
                max_steps=max_steps,
                debug_dir=debug_dir,
                frame_wait_timeout=frame_wait_timeout,
                next_level_delay=next_level_delay,
                rules_start_delay=rules_start_delay,
                rule_combo_delay=rule_combo_delay,
                modal_wait_timeout=modal_wait_timeout,
                **solve_kwargs,  # type: ignore[arg-type]
            )
            total_steps += res.steps
            total_puzzles_cleared += res.puzzles_cleared
            last_state = res.last_state

            if res.outcome == "ABORTED":
                return RunResult(
                    outcome="ABORTED",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=self._abort_message(),
                )

            if res.outcome == "PERFECT_CLEAR":
                sections_completed += 1
                logger.info(
                    "Section #%d completed (%s): %s",
                    sections_attempted,
                    res.outcome,
                    res.message,
                )
            else:
                sections_failed += 1
                logger.warning(
                    "Section #%d failed (%s): %s",
                    sections_attempted,
                    res.outcome,
                    res.message,
                )

            exit_status = self._exit_to_menu(
                expected_kind,
                menu_transition_delay=menu_transition_delay,
                debug_dir=debug_dir,
            )
            if exit_status == "ABORTED":
                return RunResult(
                    outcome="ABORTED",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=self._abort_message(),
                )
            if exit_status != "OK":
                return RunResult(
                    outcome="ERROR",
                    steps=total_steps,
                    puzzles_cleared=total_puzzles_cleared,
                    sections_attempted=sections_attempted,
                    sections_completed=sections_completed,
                    sections_failed=sections_failed,
                    last_state=last_state,
                    message=f"Failed to return to {expected_kind.value} menu after section #{sections_attempted}.",
                )

    def run_fullauto(
        self,
        mode: str = "batch",
        dry_run: bool = False,
        click_delay: float = 0.15,
        max_steps: int = 200,
        debug_dir: Path | None = None,
        frame_wait_timeout: float = 1.0,
        next_level_delay: float = 2.0,
        rules_start_delay: float = 2.0,
        rule_combo_delay: float = 1.0,
        modal_wait_timeout: float = 1.5,
        menu_transition_delay: float = 1.5,
        level_list_target: int = 10,
    ) -> RunResult:
        """Autocomplete the current section, then navigate to each remaining unsolved section."""
        if mode not in ("single", "batch"):
            raise ValueError(f"Unsupported mode: {mode!r}")

        if self.backend.should_abort():
            return RunResult(
                outcome="ABORTED",
                message=self._abort_message(),
            )

        im, menu, aborted = self._capture_menu_state(expected_kind=None, retries=1, retry_delay=0.15)
        if aborted:
            return RunResult(
                outcome="ABORTED",
                message=self._abort_message(),
            )
        if menu.kind == MenuScreenKind.UNKNOWN:
            self._save_debug(debug_dir, im, "fullauto_unknown_screen")
            return RunResult(
                outcome="ERROR",
                message="Could not identify current screen as Level List or Grid.",
            )

        if dry_run:
            initial_eligible = sum(1 for e in menu.entries if e.status == MenuEntryStatus.ELIGIBLE)
            unsolved_nav = sum(1 for s in menu.nav_sections if s.status == MenuEntryStatus.ELIGIBLE)
            grid_verify_nav = sum(
                1
                for s in menu.nav_sections
                if (s.is_grid_nav or s.has_optional_levels)
                and s.status == MenuEntryStatus.COMPLETED
                and not s.selected
            )
            extra = (
                f" and {grid_verify_nav} completed grid section(s) to verify"
                if grid_verify_nav
                else ""
            )
            return RunResult(
                outcome="DRY_RUN",
                message=(
                    f"Dry-run detected {menu.kind.value} menu with "
                    f"{initial_eligible} eligible item(s) and {unsolved_nav} unsolved navigation section(s){extra}."
                ),
            )

        visited_nav: list[MenuEntry] = []
        initial_selected = next((s for s in menu.nav_sections if s.selected), None)
        if initial_selected is not None:
            visited_nav.append(initial_selected)

        nav_sections_visited = 0
        total_steps = 0
        total_puzzles_cleared = 0
        total_sections_attempted = 0
        total_sections_completed = 0
        total_sections_failed = 0
        last_state: GameState | None = None

        def _make_result(outcome: str, message: str, failure_report: str | None = None) -> RunResult:
            return RunResult(
                outcome=outcome,
                steps=total_steps,
                puzzles_cleared=total_puzzles_cleared,
                sections_attempted=total_sections_attempted,
                sections_completed=total_sections_completed,
                sections_failed=total_sections_failed,
                nav_sections_visited=nav_sections_visited,
                last_state=last_state,
                message=message,
                failure_report=failure_report,
            )

        while True:
            if self.backend.should_abort():
                return _make_result("ABORTED", self._abort_message())

            nav_sections_visited += 1
            logger.info(
                "Fullauto starting autocomplete on navigation section #%d (%s).",
                nav_sections_visited,
                menu.kind.value,
            )
            res = self.run_autocomplete(
                mode=mode,
                dry_run=False,
                click_delay=click_delay,
                max_steps=max_steps,
                debug_dir=debug_dir,
                frame_wait_timeout=frame_wait_timeout,
                next_level_delay=next_level_delay,
                rules_start_delay=rules_start_delay,
                rule_combo_delay=rule_combo_delay,
                modal_wait_timeout=modal_wait_timeout,
                menu_transition_delay=menu_transition_delay,
                level_list_target=level_list_target,
            )
            total_steps += res.steps
            total_puzzles_cleared += res.puzzles_cleared
            total_sections_attempted += res.sections_attempted
            total_sections_completed += res.sections_completed
            total_sections_failed += res.sections_failed
            if res.last_state is not None:
                last_state = res.last_state

            if res.outcome == "ABORTED":
                return _make_result("ABORTED", self._abort_message())
            if res.outcome != "AUTOCOMPLETE_DONE":
                return _make_result(res.outcome, res.message, failure_report=res.failure_report)

            if self.backend.should_abort():
                return _make_result("ABORTED", self._abort_message())

            im, menu, aborted = self._capture_menu_state(expected_kind=None)
            if aborted:
                return _make_result("ABORTED", self._abort_message())
            if menu.kind == MenuScreenKind.UNKNOWN:
                self._save_debug(debug_dir, im, "fullauto_lost_menu")
                return _make_result(
                    "ERROR",
                    "Lost menu screen while scanning section navigation.",
                )

            curr_selected = next((s for s in menu.nav_sections if s.selected), None)
            if curr_selected is not None and not any(entries_match(curr_selected, v) for v in visited_nav):
                visited_nav.append(curr_selected)

            while True:
                if self.backend.should_abort():
                    return _make_result("ABORTED", self._abort_message())

                ordered_nav = order_entries_column_major(menu.nav_sections)
                sel_idx = next((i for i, s in enumerate(ordered_nav) if s.selected), None)
                if sel_idx is not None:
                    ordered_nav = ordered_nav[sel_idx + 1 :] + ordered_nav[: sel_idx + 1]
                next_nav_candidates = [
                    s
                    for s in ordered_nav
                    if s.status == MenuEntryStatus.ELIGIBLE
                    and not s.selected
                    and not any(entries_match(s, v) for v in visited_nav)
                ]
                verifying_completed_grid = False
                if not next_nav_candidates:
                    next_nav_candidates = [
                        s
                        for s in ordered_nav
                        if (s.is_grid_nav or s.has_optional_levels)
                        and s.status == MenuEntryStatus.COMPLETED
                        and not s.selected
                        and not any(entries_match(s, v) for v in visited_nav)
                    ]
                    verifying_completed_grid = bool(next_nav_candidates)
                if not next_nav_candidates:
                    return _make_result(
                        "FULLAUTO_DONE",
                        (
                            f"Fullauto finished after {nav_sections_visited} navigation section(s): "
                            f"{total_sections_attempted} attempted, {total_sections_completed} completed, "
                            f"{total_sections_failed} failed ({total_puzzles_cleared} puzzle(s) cleared)."
                        ),
                    )

                nav_target = next_nav_candidates[0]
                visited_nav.append(nav_target)
                prev_selected = next((s for s in menu.nav_sections if s.selected), None)
                nx, ny = nav_target.rect.center
                if verifying_completed_grid:
                    logger.info(
                        "Fullauto verifying completed grid section at (%d, %d) (remaining_to_verify=%d).",
                        nx,
                        ny,
                        len(next_nav_candidates),
                    )
                else:
                    logger.info(
                        "Fullauto navigating to next unsolved section at (%d, %d) (remaining_unvisited=%d).",
                        nx,
                        ny,
                        len(next_nav_candidates),
                    )
                self.backend.click(nx, ny, "left")
                if self._sleep_abortable(menu_transition_delay):
                    return _make_result("ABORTED", self._abort_message())

                im, new_menu, aborted = self._capture_menu_state(expected_kind=None)
                if aborted:
                    return _make_result("ABORTED", self._abort_message())
                if new_menu.kind == MenuScreenKind.UNKNOWN:
                    self._save_debug(debug_dir, im, "fullauto_nav_unknown_screen")
                    return _make_result(
                        "ERROR",
                        "Could not identify menu screen after clicking section navigation icon.",
                    )

                new_selected = next((s for s in new_menu.nav_sections if s.selected), None)
                if (
                    prev_selected is not None
                    and new_selected is not None
                    and entries_match(new_selected, prev_selected)
                    and not entries_match(new_selected, nav_target)
                ):
                    if self._sleep_abortable(0.5):
                        return _make_result("ABORTED", self._abort_message())
                    im, new_menu, aborted = self._capture_menu_state(expected_kind=None)
                    if aborted:
                        return _make_result("ABORTED", self._abort_message())
                    if new_menu.kind == MenuScreenKind.UNKNOWN:
                        self._save_debug(debug_dir, im, "fullauto_nav_unknown_screen")
                        return _make_result(
                            "ERROR",
                            "Could not identify menu screen after clicking section navigation icon.",
                        )
                    new_selected = next((s for s in new_menu.nav_sections if s.selected), None)
                    if (
                        new_selected is not None
                        and entries_match(new_selected, prev_selected)
                        and not entries_match(new_selected, nav_target)
                    ):
                        logger.warning(
                            "Navigation section at (%d, %d) did not switch after clicking; skipping.",
                            nx,
                            ny,
                        )
                        menu = new_menu
                        continue

                menu = new_menu
                if new_selected is not None and not any(entries_match(new_selected, v) for v in visited_nav):
                    visited_nav.append(new_selected)
                break
