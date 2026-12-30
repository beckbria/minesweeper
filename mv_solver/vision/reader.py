"""Top-level ScreenReader composing canvas normalization, dialog, HUD, and board vision."""

from __future__ import annotations

from PIL import Image

from mv_solver.models import CellState, DialogKind, GameState, GameStatus, RuleId
from mv_solver.vision.board_detector import detect_grids, normalize_canvas
from mv_solver.vision.cell_classifier import classify_board, classify_secondary_board
from mv_solver.vision.dialog import detect_dialog, detect_yellow_slot3_button
from mv_solver.vision.hud import parse_hud


class ScreenReader:
    """Converts a client-area screenshot into a structured GameState."""

    def read(self, im: Image.Image) -> GameState:
        orig_size = im.size
        canvas, off_x, off_y = normalize_canvas(im)
        dialog, yellow_next = detect_dialog(canvas)
        next_button, finish_button = detect_yellow_slot3_button(canvas)
        hud = parse_hud(canvas)

        if off_x or off_y:
            dialog_buttons = {k: r.offset(off_x, off_y) for k, r in dialog.buttons.items()}
            dialog.buttons = dialog_buttons
            if dialog.modal_rect is not None:
                dialog.modal_rect = dialog.modal_rect.offset(off_x, off_y)
            if dialog.close_button is not None:
                dialog.close_button = dialog.close_button.offset(off_x, off_y)
            if next_button is not None:
                next_button = next_button.offset(off_x, off_y)
            if finish_button is not None:
                finish_button = finish_button.offset(off_x, off_y)

        if dialog.kind == DialogKind.PERFECT_CLEAR:
            return GameState(
                status=GameStatus.PERFECT_CLEAR,
                dialog=dialog,
                hud=hud,
                board=None,
                secondary_board=None,
                next_button=next_button,
                image_size=orig_size,
                canvas_offset=(off_x, off_y),
            )
        if dialog.kind == DialogKind.FAILURE:
            return GameState(
                status=GameStatus.FAILURE,
                dialog=dialog,
                hud=hud,
                board=None,
                secondary_board=None,
                next_button=next_button,
                image_size=orig_size,
                canvas_offset=(off_x, off_y),
            )
        if dialog.kind == DialogKind.RULES_START:
            return GameState(
                status=GameStatus.RULES_START,
                dialog=dialog,
                hud=hud,
                board=None,
                secondary_board=None,
                next_button=next_button,
                image_size=orig_size,
                canvas_offset=(off_x, off_y),
            )
        if dialog.kind == DialogKind.RULE_COMBO:
            return GameState(
                status=GameStatus.RULE_COMBO,
                dialog=dialog,
                hud=hud,
                board=None,
                secondary_board=None,
                next_button=next_button,
                image_size=orig_size,
                canvas_offset=(off_x, off_y),
            )

        primary_grid, secondary_grid = detect_grids(canvas)
        primary_board = None
        secondary_board = None

        if primary_grid is not None:
            if RuleId.R2E_PRIME in hud.rules:
                max_letters = primary_grid.cols
            elif secondary_grid is not None:
                max_letters = secondary_grid.cols
            elif RuleId.R2M in hud.rules:
                max_letters = 3
            elif RuleId.R2X in hud.rules:
                max_letters = 5
            else:
                max_letters = primary_grid.rows
            primary_board = classify_board(
                canvas,
                primary_grid,
                has_coloring=hud.has_coloring,
                rules=hud.rules,
                max_letters=max_letters,
            )
            if off_x or off_y:
                primary_board.geometry = primary_grid.offset(off_x, off_y)

        if secondary_grid is not None:
            secondary_board = classify_secondary_board(
                canvas,
                secondary_grid,
                rules=hud.rules,
            )
            if off_x or off_y:
                secondary_board.geometry = secondary_grid.offset(off_x, off_y)

        board_all_resolved = (
            primary_board is not None
            and primary_board.count_state(CellState.UNREVEALED) == 0
            and primary_board.count_state(CellState.UNKNOWN) == 0
            and hud.remaining_mines in (0, None)
            and hud.remaining_cells in (0, None)
        )
        if yellow_next and (
            (hud.remaining_mines == 0 and hud.remaining_cells == 0)
            or board_all_resolved
        ):
            status = GameStatus.SOLVED
        else:
            status = GameStatus.PLAYING

        return GameState(
            status=status,
            dialog=dialog,
            hud=hud,
            board=primary_board,
            secondary_board=secondary_board,
            next_button=next_button,
            finish_button=finish_button if status == GameStatus.PLAYING else None,
            image_size=orig_size,
            canvas_offset=(off_x, off_y),
        )
