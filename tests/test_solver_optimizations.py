"""Unit and regression tests for codebase-wide solver audit optimizations."""

from __future__ import annotations

import unittest

from mv_solver.models import (
    Action,
    Board,
    Cell,
    CellState,
    DialogInfo,
    GameState,
    GameStatus,
    HudInfo,
    RuleId,
)
from mv_solver.solver.base import MINE, SAFE, UNKNOWN
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules.bijection import choose_liar_clue_branch


def _make_sec_board(
    rows: int,
    cols: int,
    locks: set[tuple[int, int]] | None = None,
    rejects: set[tuple[int, int]] | None = None,
) -> Board:
    locks = locks or set()
    rejects = rejects or set()
    cells: list[list[Cell]] = []
    for r in range(rows):
        row: list[Cell] = []
        for c in range(cols):
            if (r, c) in locks:
                row.append(Cell(r, c, CellState.SECONDARY_LOCKED))
            elif (r, c) in rejects:
                row.append(Cell(r, c, CellState.SECONDARY_REJECTED))
            else:
                row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED))
        cells.append(row)
    return Board(rows, cols, cells)


def _make_game_state(
    rows: int,
    cols: int,
    rules: list[RuleId],
    total_mines: int | None = None,
    clues: dict[tuple[int, int], int] | None = None,
    clue_pairs: dict[tuple[int, int], tuple[int, int]] | None = None,
    flags: set[tuple[int, int]] | None = None,
    checkerboard: bool = False,
    secondary_board: Board | None = None,
    tertiary_board: Board | None = None,
) -> GameState:
    clues = clues or {}
    clue_pairs = clue_pairs or {}
    flags = flags or set()
    cells: list[list[Cell]] = []
    for r in range(rows):
        row: list[Cell] = []
        for c in range(cols):
            col = checkerboard and ((r + c) % 2 == 1)
            if (r, c) in flags:
                row.append(Cell(r, c, CellState.FLAG, colored=col))
            elif (r, c) in clue_pairs:
                row.append(
                    Cell(r, c, CellState.CLUE, clue_pair=clue_pairs[(r, c)], colored=col)
                )
            elif (r, c) in clues:
                row.append(
                    Cell(r, c, CellState.CLUE, clue_value=clues[(r, c)], colored=col)
                )
            else:
                row.append(Cell(r, c, CellState.UNREVEALED, colored=col))
        cells.append(row)
    n_revealed = len(clues) + len(clue_pairs) + len(flags)
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=HudInfo(
            rules=list(rules),
            has_coloring=checkerboard,
            total_mines=total_mines,
            remaining_mines=(total_mines - len(flags)) if total_mines is not None else None,
            remaining_cells=rows * cols - n_revealed,
        ),
        board=Board(rows, cols, cells, is_checkerboard=checkerboard),
        secondary_board=secondary_board,
        tertiary_board=tertiary_board,
    )


class TestFinding1LiarBranchingAndMRV(unittest.TestCase):
    def test_choose_liar_clue_branch_defers_non_clue_rows_while_primary_unknown(self) -> None:
        """Non-clue liar rows/columns must not be branched while primary cells are unknown."""
        solver = SolverEngine()
        sec = _make_sec_board(8, 8, rejects={(0, 0), (3, 3)})
        gs = _make_game_state(
            8,
            8,
            [RuleId.R2L],
            total_mines=16,
            clues={(0, 0): 1, (3, 3): 2},
            secondary_board=sec,
        )
        state, constraints = solver._init_state(gs)
        self.assertGreater(state.unknown_count, 0)
        # Both revealed clues are already resolved as truth-tellers on sec -> no sec branch!
        liar_cons = [c for c in constraints if c.rule_id == RuleId.R2L][0]
        self.assertEqual(liar_cons.priority_sec_branch_candidates(state), [])
        kind, _var = solver._choose_branch_var(state, constraints)
        self.assertEqual(kind, "pri")

    def test_choose_liar_clue_branch_picks_clue_cell_first_and_compares_mrv(self) -> None:
        """Undecided clue coordinates are prioritized first; tighter primary clues beat 8-way sec rows."""
        solver = SolverEngine()
        sec = _make_sec_board(8, 8)
        # Clue (0, 0) has only 3 neighbors (2 unknowns after flagging (0, 1)), while sec row 0 has 7 unknowns
        gs = _make_game_state(
            8,
            8,
            [RuleId.R2L],
            total_mines=16,
            clues={(0, 0): 1, (4, 4): 2},
            flags={(0, 1)},
            secondary_board=sec,
        )
        state, constraints = solver._init_state(gs)
        liar_cons = [c for c in constraints if c.rule_id == RuleId.R2L][0]
        sec_cands = liar_cons.priority_sec_branch_candidates(state)
        self.assertGreater(len(sec_cands), 0)
        # First candidate must be an actual revealed clue coordinate (0 or 36), not a non-clue cell
        self.assertIn(sec_cands[0], {0, 4 * 8 + 4})
        # Primary clue (0, 0) has 2 unknown neighbors < len(sec_cands) (7), so MRV picks primary first!
        kind, var = solver._choose_branch_var(state, constraints)
        self.assertEqual(kind, "pri")
        self.assertIn(var, {8, 9})

    def test_choose_liar_clue_branch_finishes_sec_once_primary_assigned(self) -> None:
        """Once all primary cells are assigned, remaining secondary liar cells are branched."""
        solver = SolverEngine()
        sec = _make_sec_board(4, 4)
        gs = _make_game_state(
            4,
            4,
            [RuleId.R2L],
            total_mines=4,
            clues={(0, 0): 1},
            secondary_board=sec,
        )
        state, constraints = solver._init_state(gs)
        # Assign all remaining primary cells deterministically so unknown_count == 0
        mines = {(0, 1), (1, 0), (2, 2), (3, 3)}
        for r in range(4):
            for c in range(4):
                idx = r * 4 + c
                if state.vals[idx] == UNKNOWN:
                    state.assign(idx, MINE if (r, c) in mines else SAFE)
        self.assertEqual(state.unknown_count, 0)
        cands = choose_liar_clue_branch(state, 4, [0], priority_cols=[0], priority_rows=[0])
        self.assertGreater(len(cands), 0)

    def test_sparse_8x8_2l_2x_and_2l_2a_solve_fast(self) -> None:
        """Sparse 8x8 [2L], [2L][2X], and [2L'][2A] boards find witnesses without k! blowup."""
        solver = SolverEngine()
        # 1. Sparse 8x8 [2L]
        gs_2l = _make_game_state(
            8,
            8,
            [RuleId.R2L],
            total_mines=16,
            clues={(0, 0): 0, (4, 4): 2, (7, 7): 0},
            secondary_board=_make_sec_board(8, 8),
        )
        st, cons = solver._init_state(gs_2l)
        w, to = solver.solve_feasibility_full(st, cons, node_limit=2_000)
        self.assertFalse(to)
        self.assertIsNotNone(w)

        # 2. Sparse 8x8 [2L][2X]
        gs_2lx = _make_game_state(
            8,
            8,
            [RuleId.R2L, RuleId.R2X],
            total_mines=16,
            clue_pairs={(0, 0): (0, 0), (3, 3): (1, 1)},
            checkerboard=True,
            secondary_board=_make_sec_board(8, 8),
        )
        st, cons = solver._init_state(gs_2lx)
        w, to = solver.solve_feasibility_full(st, cons, node_limit=2_000)
        self.assertFalse(to)
        self.assertIsNotNone(w)

        # 3. Sparse 6x6 [2L'][2A] (also verifies Pass-2 liar_prime truth_val/liar_val fix)
        gs_2la = _make_game_state(
            6,
            6,
            [RuleId.R2L_PRIME, RuleId.R2A],
            total_mines=8,
            clues={(0, 0): 0, (2, 2): 2, (5, 5): 0},
            secondary_board=_make_sec_board(6, 6),
        )
        st, cons = solver._init_state(gs_2la)
        w, to = solver.solve_feasibility_full(st, cons, node_limit=2_000)
        self.assertFalse(to)
        self.assertIsNotNone(w)
        # Verify forced moves soundness on a small [2L'][2A] board
        gs_small = _make_game_state(
            4,
            4,
            [RuleId.R2L_PRIME, RuleId.R2A],
            total_mines=4,
            clues={(0, 0): 0, (0, 1): 0, (1, 0): 2},
            secondary_board=_make_sec_board(4, 4),
        )
        moves = solver.find_forced_moves(gs_small, find_all=True)
        st_s, cons_s = solver._init_state(gs_small)
        for mv in moves:
            if mv.board_target == "primary":
                alt = MINE if mv.action == Action.REVEAL else SAFE
                w2, to2 = solver.solve_feasibility_full(
                    st_s, cons_s, assumptions=[(mv.row * 4 + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w2, to2 = solver.solve_feasibility_full(
                    st_s, cons_s, sec_assumptions=[(mv.row * 4 + mv.col, alt)]
                )
            self.assertFalse(to2)
            self.assertIsNone(w2, f"Move {mv} was not actually forced!")


if __name__ == "__main__":
    unittest.main()
