"""Unit tests for board symmetry reduction, diverse seeding, frontier ordering, and bitmask [T]."""

from __future__ import annotations

import random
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
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, SolverState
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules import build_constraints
from mv_solver.solver.rules.mv1_local_global import TripletTConstraint
from mv_solver.solver.symmetry import compute_board_symmetries


def _make_board(
    rows: int,
    cols: int,
    rules: list[RuleId],
    total_mines: int | None = None,
    clues: dict[tuple[int, int], int] | None = None,
    flags: set[tuple[int, int]] | None = None,
    checkerboard: bool = False,
    secondary_board: Board | None = None,
) -> GameState:
    clues = clues or {}
    flags = flags or set()
    cells: list[list[Cell]] = []
    for r in range(rows):
        row: list[Cell] = []
        for c in range(cols):
            col = checkerboard and ((r + c) % 2 == 1)
            if (r, c) in flags:
                row.append(Cell(r, c, CellState.FLAG, colored=col))
            elif (r, c) in clues:
                row.append(Cell(r, c, CellState.CLUE, clue_value=clues[(r, c)], colored=col))
            else:
                row.append(Cell(r, c, CellState.UNREVEALED, colored=col))
        cells.append(row)
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=HudInfo(
            rules=list(rules),
            has_coloring=checkerboard,
            total_mines=total_mines,
            remaining_mines=(total_mines - len(flags)) if total_mines is not None else None,
            remaining_cells=rows * cols - len(clues) - len(flags),
        ),
        board=Board(rows, cols, cells, is_checkerboard=checkerboard),
        secondary_board=secondary_board,
    )


class TestSymmetryComputation(unittest.TestCase):
    def test_empty_board_rule_subgroups(self) -> None:
        # Full D4 (8) on square empty boards (including [E'] and coupled [2L]/[2L']/[2I])
        for rules in (
            [RuleId.O, RuleId.T],
            [RuleId.O, RuleId.Q],
            [RuleId.R2G],
            [RuleId.R2C],
            [RuleId.A, RuleId.B],
            [RuleId.S],
            [RuleId.R2T],
            [RuleId.E_PRIME],
            [RuleId.R2L],
            [RuleId.R2L_PRIME],
            [RuleId.R2I],
        ):
            gs = _make_board(8, 8, rules, total_mines=24)
            perms = compute_board_symmetries(gs)
            self.assertEqual(len(perms), 8, f"Expected D4 (8) for {rules}")
            self.assertEqual(perms[0], list(range(64)))

        # Rectangular board -> at most D2 (4)
        gs_rect = _make_board(6, 8, [RuleId.O, RuleId.T], total_mines=16)
        self.assertEqual(len(compute_board_symmetries(gs_rect)), 4)

        # Horizontal/vertical axis-preserving rules -> D2 (4) even on square board
        for rules in ([RuleId.R2B], [RuleId.R2B_PRIME], [RuleId.R2S], [RuleId.R2S_PRIME], [RuleId.R2H], [RuleId.H]):
            gs = _make_board(8, 8, rules, total_mines=16)
            self.assertEqual(len(compute_board_symmetries(gs)), 4, f"Expected D2 (4) for {rules}")

        # Deviation [2D] / [2D'] -> horizontal mirror only (2)
        for rules in ([RuleId.R2D], [RuleId.R2D_PRIME], [RuleId.R2D, RuleId.R2M]):
            gs = _make_board(6, 6, rules, total_mines=10)
            self.assertEqual(len(compute_board_symmetries(gs)), 2, f"Expected flip_h (2) for {rules}")

        # Fixed-label coordinate/tracking-board rules -> identity only (1)
        for rules in ([RuleId.R2E_PRIME], [RuleId.R2E], [RuleId.R2E_CARET], [RuleId.R2U], [RuleId.R2U_PRIME]):
            gs = _make_board(6, 6, rules, total_mines=10)
            self.assertEqual(len(compute_board_symmetries(gs)), 1, f"Expected id (1) for {rules}")

    def test_checkerboard_parity_symmetry(self) -> None:
        # Even 8x8 checkerboard: flip_h/flip_v/rot90/rot270 invert coloring,
        # leaving {id, rot180, transpose, anti_transpose} (4)
        gs_even = _make_board(8, 8, [RuleId.R2F], total_mines=16, checkerboard=True)
        self.assertEqual(len(compute_board_symmetries(gs_even)), 4)

        # Odd 7x7 checkerboard: all 8 D4 transforms preserve (r+c)%2
        gs_odd = _make_board(7, 7, [RuleId.R2F], total_mines=14, checkerboard=True)
        self.assertEqual(len(compute_board_symmetries(gs_odd)), 8)

        # Even 8x8 [2Z] (D2_HV intersected with checkerboard parity) -> {id, rot180} (2)
        gs_2z = _make_board(8, 8, [RuleId.R2Z], total_mines=16, checkerboard=True)
        self.assertEqual(len(compute_board_symmetries(gs_2z)), 2)

    def test_partial_board_stabilizer(self) -> None:
        # Single clue on main diagonal (3,3) -> {id, transpose} (2)
        gs_diag = _make_board(8, 8, [RuleId.O, RuleId.T], total_mines=24, clues={(3, 3): 0})
        self.assertEqual(len(compute_board_symmetries(gs_diag)), 2)

        # Two equal clues at (2,2) and (5,5) -> {id, rot180, transpose, anti_transpose} (4)
        gs_pair = _make_board(8, 8, [RuleId.R2G], total_mines=24, clues={(2, 2): 2, (5, 5): 2})
        self.assertEqual(len(compute_board_symmetries(gs_pair)), 4)

        # Different clue values at (2,2) vs (5,5) -> only {id, transpose} (2)
        gs_diff = _make_board(8, 8, [RuleId.R2G], total_mines=24, clues={(2, 2): 3, (5, 5): 2})
        self.assertEqual(len(compute_board_symmetries(gs_diff)), 2)

        # Off-diagonal asymmetric clue -> {id} (1)
        gs_asym = _make_board(8, 8, [RuleId.O, RuleId.T], total_mines=24, clues={(2, 3): 1})
        self.assertEqual(len(compute_board_symmetries(gs_asym)), 1)

    def test_symmetries_preserve_valid_solutions_across_rules(self) -> None:
        """Verify mathematically that every computed symmetry maps valid solutions to valid solutions."""
        solver = SolverEngine()
        rule_sets = [
            ([RuleId.O, RuleId.T], 5, 5, 10, False),
            ([RuleId.O, RuleId.Q], 5, 5, 11, False),
            ([RuleId.C, RuleId.D], 5, 5, 8, False),
            ([RuleId.A, RuleId.B], 5, 5, 5, False),
            ([RuleId.H], 5, 5, 10, False),
            ([RuleId.S], 5, 5, 10, False),
            ([RuleId.T_PRIME], 5, 5, 9, False),
            ([RuleId.U], 5, 5, 8, False),
            ([RuleId.D_PRIME], 5, 5, 8, False),
            ([RuleId.R2B], 5, 5, 10, False),
            ([RuleId.R2B_PRIME], 5, 5, 10, False),
            ([RuleId.R2C], 5, 5, 9, False),
            ([RuleId.R2F], 6, 6, 12, True),
            ([RuleId.R2G], 5, 5, 8, False),
            ([RuleId.R2G_PRIME], 5, 5, 9, False),
            ([RuleId.R2H], 5, 5, 10, False),
            ([RuleId.R2S], 5, 5, 10, False),
            ([RuleId.R2S_PRIME], 5, 5, 10, False),
            ([RuleId.R2T], 5, 5, 12, False),
            ([RuleId.R2Z], 6, 6, 12, True),
        ]
        for rules, rows, cols, total_mines, cb in rule_sets:
            with self.subTest(rules=[r.value for r in rules]):
                gs = _make_board(rows, cols, rules, total_mines=total_mines, checkerboard=cb)
                perms = compute_board_symmetries(gs)
                self.assertGreater(len(perms), 1)
                st, cons = solver._init_state(gs)
                w, to = solver.solve_feasibility_full(st, cons, node_limit=20_000)
                self.assertFalse(to)
                self.assertIsNotNone(w)
                assert w is not None
                w_pri = w[0]
                for perm in perms:
                    st_t = SolverState(rows, cols, total_mines=total_mines)
                    for i, val in enumerate(w_pri):
                        st_t.assign(perm[i], val)
                    self.assertTrue(
                        all(c.check_complete(st_t) for c in cons),
                        f"Symmetry failed check_complete for {[r.value for r in rules]}",
                    )


class TestBitmaskTripletAndOT8x8(unittest.TestCase):
    def test_triplet_bitmask_matches_bruteforce_no_wraparound(self) -> None:
        rng = random.Random(42)
        for rows, cols in ((2, 2), (3, 3), (4, 5), (8, 8)):
            cons = TripletTConstraint(rows, cols)
            n = rows * cols
            for _ in range(40):
                st = SolverState(rows, cols)
                for idx in range(n):
                    v = rng.choice((UNKNOWN, SAFE, MINE))
                    if v != UNKNOWN:
                        st.assign(idx, v)
                # Reference check over cons.triples
                ref_unsat = any(
                    st.vals[a] == MINE and st.vals[b] == MINE and st.vals[c] == MINE
                    for a, b, c in cons.triples
                )
                ref_forced: set[int] = set()
                if not ref_unsat:
                    for a, b, c in cons.triples:
                        vals3 = (st.vals[a], st.vals[b], st.vals[c])
                        if vals3.count(MINE) == 2 and vals3.count(UNKNOWN) == 1:
                            for idx in (a, b, c):
                                if st.vals[idx] == UNKNOWN:
                                    ref_forced.add(idx)
                before = list(st.vals)
                ok = cons.propagate(st)
                if ref_unsat:
                    self.assertFalse(ok)
                else:
                    self.assertTrue(ok)
                    got_forced = {
                        i for i in range(n) if before[i] == UNKNOWN and st.vals[i] == SAFE
                    }
                    self.assertEqual(got_forced, ref_forced)

    def test_ot_8x8_empty_starting_grid(self) -> None:
        """Empty [O][T] 8x8 starting grid forces the 4 center cells to be SAFE."""
        solver = SolverEngine()
        expected = {
            (3, 3, Action.REVEAL),
            (3, 4, Action.REVEAL),
            (4, 3, Action.REVEAL),
            (4, 4, Action.REVEAL),
        }
        for total_mines in (24, 28):
            with self.subTest(total_mines=total_mines):
                gs = _make_board(8, 8, [RuleId.O, RuleId.T], total_mines=total_mines)
                moves = solver.find_forced_moves(gs, find_all=True)
                got = {(m.row, m.col, m.action) for m in moves}
                self.assertEqual(got, expected)

    def test_ot_8x8_sparse_soundness(self) -> None:
        """Verify forced moves on sparse 8x8 [O][T] boards are mathematically provable."""
        solver = SolverEngine()
        for clues, total_mines in (
            ({(3, 3): 0}, 26),
            ({(3, 3): 1, (4, 3): 1}, 24),
            ({(3, 3): 1, (3, 4): 2, (4, 3): 1, (4, 4): 1}, 26),
        ):
            gs = _make_board(8, 8, [RuleId.O, RuleId.T], total_mines=total_mines, clues=clues)
            moves = solver.find_forced_moves(gs, find_all=True)
            self.assertGreater(len(moves), 0)
            st, cons = solver._init_state(gs)
            for mv in moves:
                alt = MINE if mv.action == Action.REVEAL else SAFE
                w, to = solver.solve_feasibility(
                    st, cons, assumptions=[(mv.row * 8 + mv.col, alt)]
                )
                self.assertFalse(to)
                self.assertIsNone(w, f"Move {mv} was not actually forced!")


if __name__ == "__main__":
    unittest.main()
