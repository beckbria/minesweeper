"""Top-level ScreenReader composing canvas normalization, dialog, HUD, and board vision."""

from __future__ import annotations

from PIL import Image

from mv_solver.models import CellState, DialogKind, GameState, GameStatus, GridGeometry, RuleId
from mv_solver.vision.board_detector import detect_all_grids, detect_grids, normalize_canvas
from mv_solver.vision.cell_classifier import (
    classify_board,
    classify_secondary_board,
    has_dim_secondary_labels,
    tracking_board_rules,
)
from mv_solver.vision.dialog import detect_dialog, detect_yellow_slot3_button
from mv_solver.vision.hud import parse_hud


def _orient_three_grids(
    canvas: Image.Image,
    sec_grid: GridGeometry,
    tert_grid: GridGeometry,
    rules: list[RuleId],
) -> tuple[GridGeometry, GridGeometry]:
    """Ensure `(sec_grid, tert_grid)` matches the solver's `(secondary, tertiary)` convention."""
    has_2i = RuleId.R2I in rules
    if has_2i:
        if (tert_grid.rows, tert_grid.cols) == (3, 3) and (sec_grid.rows, sec_grid.cols) != (3, 3):
            return tert_grid, sec_grid
        return sec_grid, tert_grid

    has_enc = any(r in (RuleId.R2E, RuleId.R2E_CARET) for r in rules)
    has_liar = any(r in (RuleId.R2L, RuleId.R2L_PRIME) for r in rules)
    has_2u = RuleId.R2U in rules
    has_2u_prime = RuleId.R2U_PRIME in rules
    has_unbal = has_2u or has_2u_prime

    if has_enc and has_liar:
        # secondary = [2E]/[2E^] (X=N labels), tertiary = [2L]/[2L'] (no X=N labels)
        sec_dim = has_dim_secondary_labels(canvas, sec_grid)
        tert_dim = has_dim_secondary_labels(canvas, tert_grid)
        if tert_dim and not sec_dim:
            return tert_grid, sec_grid
        if sec_dim and not tert_dim:
            return sec_grid, tert_grid
        if RuleId.R2M in rules:
            if (tert_grid.rows, tert_grid.cols) == (3, 3) and (sec_grid.rows, sec_grid.cols) != (3, 3):
                return tert_grid, sec_grid
            if (sec_grid.rows, sec_grid.cols) == (3, 3) and (tert_grid.rows, tert_grid.cols) != (3, 3):
                return sec_grid, tert_grid
        elif RuleId.R2X in rules:
            if (tert_grid.rows, tert_grid.cols) == (5, 5) and (sec_grid.rows, sec_grid.cols) != (5, 5):
                return tert_grid, sec_grid
            if (sec_grid.rows, sec_grid.cols) == (5, 5) and (tert_grid.rows, tert_grid.cols) != (5, 5):
                return sec_grid, tert_grid
        # MV2 canonical layout: right grid is [2E]/[2E^], left grid is [2L]/[2L']
        if tert_grid.x_lines[0] > sec_grid.x_lines[0]:
            return tert_grid, sec_grid
        return sec_grid, tert_grid

    if has_2u and has_2u_prime:
        # 2W ([2U][2U'], optionally sharing secondary with [2E]):
        # secondary = [2U] (right, column counts: rows >= cols),
        # tertiary = [2U'] (left, row counts: cols >= rows).
        if sec_grid.cols > sec_grid.rows and tert_grid.rows > tert_grid.cols:
            return tert_grid, sec_grid
        if tert_grid.cols > tert_grid.rows and sec_grid.rows > sec_grid.cols:
            return sec_grid, tert_grid
        if tert_grid.x_lines[0] > sec_grid.x_lines[0]:
            return tert_grid, sec_grid
        return sec_grid, tert_grid

    if has_unbal and has_liar:
        # secondary = [2L]/[2L'] (no X=N labels), tertiary = [2U]/[2U'] (X=N labels)
        sec_dim = has_dim_secondary_labels(canvas, sec_grid)
        tert_dim = has_dim_secondary_labels(canvas, tert_grid)
        if sec_dim and not tert_dim:
            return tert_grid, sec_grid
        if tert_dim and not sec_dim:
            return sec_grid, tert_grid
        # Non-square [2U]/[2U'] vs square [2L]/[2L']
        if sec_grid.rows != sec_grid.cols and tert_grid.rows == tert_grid.cols:
            return tert_grid, sec_grid
        if tert_grid.rows != tert_grid.cols and sec_grid.rows == sec_grid.cols:
            return sec_grid, tert_grid
        # MV2 canonical layout: [2U] is right of primary (left = [2L], right = [2U]);
        # [2U'] is left of primary (left = [2U'], right = [2L]).
        if has_2u_prime and not has_2u:
            if sec_grid.x_lines[0] < tert_grid.x_lines[0]:
                return tert_grid, sec_grid
        else:
            if sec_grid.x_lines[0] > tert_grid.x_lines[0]:
                return tert_grid, sec_grid
        return sec_grid, tert_grid

    if has_unbal and has_enc:
        # Non-shared 3-grid [2E][2U]/[2E][2U'] (e.g. 3x3 [2E][2M] or 5x5 [2E][2X] next to [2U]/[2U'])
        if RuleId.R2M in rules:
            if (tert_grid.rows, tert_grid.cols) == (3, 3) and (sec_grid.rows, sec_grid.cols) != (3, 3):
                return tert_grid, sec_grid
            if (sec_grid.rows, sec_grid.cols) == (3, 3) and (tert_grid.rows, tert_grid.cols) != (3, 3):
                return sec_grid, tert_grid
        elif RuleId.R2X in rules:
            if (tert_grid.rows, tert_grid.cols) == (5, 5) and (sec_grid.rows, sec_grid.cols) != (5, 5):
                return tert_grid, sec_grid
            if (sec_grid.rows, sec_grid.cols) == (5, 5) and (tert_grid.rows, tert_grid.cols) != (5, 5):
                return sec_grid, tert_grid
        if has_2u_prime and not has_2u and tert_grid.x_lines[0] > sec_grid.x_lines[0]:
            return tert_grid, sec_grid
        return sec_grid, tert_grid

    return sec_grid, tert_grid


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

        primary_grid, secondary_grid, tertiary_grid = detect_all_grids(canvas)
        if secondary_grid is not None and tertiary_grid is not None:
            secondary_grid, tertiary_grid = _orient_three_grids(
                canvas, secondary_grid, tertiary_grid, hud.rules
            )
        elif (
            primary_grid is not None
            and secondary_grid is not None
            and RuleId.R2U_PRIME in hud.rules
            and RuleId.R2U not in hud.rules
            and not any(
                r in hud.rules
                for r in (
                    RuleId.R2E,
                    RuleId.R2E_CARET,
                    RuleId.R2E_PRIME,
                    RuleId.R2L,
                    RuleId.R2L_PRIME,
                    RuleId.R2I,
                )
            )
            and has_dim_secondary_labels(canvas, primary_grid)
            and not has_dim_secondary_labels(canvas, secondary_grid)
        ):
            primary_grid, secondary_grid = secondary_grid, primary_grid
        primary_board = None
        secondary_board = None
        tertiary_board = None
        has_tertiary = tertiary_grid is not None

        if primary_grid is not None:
            if RuleId.R2E_PRIME in hud.rules:
                max_letters = primary_grid.cols
            elif secondary_grid is not None and any(
                r in hud.rules for r in (RuleId.R2E, RuleId.R2E_CARET)
            ):
                max_letters = secondary_grid.cols
            elif secondary_grid is not None and not has_tertiary:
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
            sec_rules = tracking_board_rules(hud.rules, "secondary", has_tertiary=has_tertiary)
            secondary_board = classify_secondary_board(
                canvas,
                secondary_grid,
                rules=sec_rules,
            )
            if off_x or off_y:
                secondary_board.geometry = secondary_grid.offset(off_x, off_y)

        if tertiary_grid is not None:
            tert_rules = tracking_board_rules(hud.rules, "tertiary", has_tertiary=True)
            tertiary_board = classify_secondary_board(
                canvas,
                tertiary_grid,
                rules=tert_rules,
            )
            if off_x or off_y:
                tertiary_board.geometry = tertiary_grid.offset(off_x, off_y)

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
            tertiary_board=tertiary_board,
            next_button=next_button,
            finish_button=finish_button if status == GameStatus.PLAYING else None,
            image_size=orig_size,
            canvas_offset=(off_x, off_y),
        )
