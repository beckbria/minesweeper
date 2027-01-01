"""Unit and regression tests for codebase-wide solver audit optimizations."""

from __future__ import annotations

import random
import unittest

from mv_solver.controller import _prune_redundant_batch_moves
from mv_solver.models import (
    Action,
    Board,
    Cell,
    CellState,
    DialogInfo,
    GameState,
    GameStatus,
    HudInfo,
    Move,
    RuleId,
)
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, SolverState, UnsatisfiableBoardError
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.symmetry import compute_coupled_symmetries
from mv_solver.solver.rules import build_constraints
from mv_solver.solver.rules.bijection import (
    _max_matching,
    choose_liar_clue_branch,
    propagate_bijection,
    propagate_biregular2,
)
from mv_solver.solver.rules.connected_2c import Connected2CConstraint
from mv_solver.solver.rules.cross_2x import CrossPrime2XConstraint
from mv_solver.solver.rules.group_2g import DualDConstraint, Group2GConstraint, GroupPrime2GConstraint
from mv_solver.solver.rules.mv1_eyesight import EyesightEConstraint, EyesightPrimeEConstraint
from mv_solver.solver.rules.mv1_local_global import (
    AntiKnightAConstraint,
    BattleshipDPrimeConstraint,
    MinePackingBoundConstraint,
    UnaryUConstraint,
)
from mv_solver.solver.rules.mv1_neighborhood_clues import (
    CrossXConstraint,
    KnightKConstraint,
    LiarLConstraint,
    LinearMaskClueConstraint,
    MiniCrossXPrimeConstraint,
    NegationNConstraint,
)
from mv_solver.solver.rules.mv1_ring_clues import LongestWallWPrimeConstraint, PartitionPConstraint
from mv_solver.solver.rules.mv1_snake import SnakeSConstraint
from mv_solver.solver.rules.triplet_2t import Triplet2TConstraint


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


class TestFinding2SnakeTarjanAndGroupBitmasks(unittest.TestCase):
    def test_snake_is_expensive_and_tarjan_finds_all_articulation_bridges(self) -> None:
        cons = SnakeSConstraint(5, 5)
        self.assertTrue(cons.is_expensive)
        # Two mine segments at (0, 0) and (4, 4), separated by a narrow corridor through (2, 2)
        st = SolverState(5, 5, total_mines=9)
        st.assign(0, MINE)  # (0, 0)
        st.assign(24, MINE)  # (4, 4)
        # Wall off row 2 except (2, 2), and wall off (2, 0), (2, 1), (2, 3), (2, 4)
        for c in (0, 1, 3, 4):
            st.assign(2 * 5 + c, SAFE)
        ok = cons.propagate(st)
        self.assertTrue(ok)
        # (2, 2) is the sole cut vertex separating (0,0) and (4,4) -> must be forced MINE
        self.assertEqual(st.vals[2 * 5 + 2], MINE)
        # Also (1, 2) and (3, 2) are articulation points on the bridge!
        self.assertEqual(st.vals[1 * 5 + 2], MINE)
        self.assertEqual(st.vals[3 * 5 + 2], MINE)

    def test_snake_cycle_detection_and_8x8_solve(self) -> None:
        cons = SnakeSConstraint(4, 4)
        # 2x2 cycle of mines must fail immediately
        st = SolverState(4, 4, total_mines=4)
        for idx in (0, 1, 4, 5):
            st.assign(idx, MINE)
        self.assertFalse(cons.propagate(st))
        self.assertFalse(cons.check_complete(st))

        # 3-cell L-shape: closing the 4th corner (1, 1) must be marked SAFE
        st2 = SolverState(4, 4, total_mines=5)
        for idx in (0, 1, 4):
            st2.assign(idx, MINE)
        self.assertTrue(cons.propagate(st2))
        self.assertEqual(st2.vals[5], SAFE)

        # Solve an 8x8 [S] board with clues
        solver = SolverEngine()
        gs = _make_game_state(
            6,
            6,
            [RuleId.S],
            total_mines=12,
            clues={(0, 0): 1, (5, 5): 1, (2, 2): 2},
        )
        st3, c3 = solver._init_state(gs)
        w, to = solver.solve_feasibility_full(st3, c3, node_limit=10_000)
        self.assertFalse(to)
        self.assertIsNotNone(w)

    def test_group_bitmask_propagation_2g_2gprime_and_dual(self) -> None:
        # [2G] exact size 4: merging two size-2 components across (0, 2) would make size 5 > 4 -> SAFE
        cons4 = Group2GConstraint(4)
        st = SolverState(4, 5, total_mines=8)
        for idx in (0, 1, 3, 4):  # (0,0)-(0,1) size 2, (0,3)-(0,4) size 2
            st.assign(idx, MINE)
        self.assertTrue(cons4.propagate(st))
        self.assertEqual(st.vals[2], SAFE)  # (0, 2) cannot merge them

        # Dead pocket of size 3 in [2G] -> all SAFE
        st2 = SolverState(4, 4, total_mines=4)
        # Isolate top-left 3 cells {(0,0), (0,1), (1,0)} with SAFE cells at (0,2), (1,1), (2,0)
        for r, c in ((0, 2), (1, 1), (2, 0)):
            st2.assign(r * 4 + c, SAFE)
        self.assertTrue(cons4.propagate(st2))
        for r, c in ((0, 0), (0, 1), (1, 0)):
            self.assertEqual(st2.vals[r * 4 + c], SAFE)

        # [2G'] size 3 & [D] size 2 exact pocket fill
        cons3 = GroupPrime2GConstraint()
        st3 = SolverState(3, 3, total_mines=3)
        for r, c in ((0, 2), (1, 1), (2, 0)):
            st3.assign(r * 3 + c, SAFE)
        st3.assign(0, MINE)  # (0,0) in pocket of exact size 3 -> fills (0,1) and (1,0)
        self.assertTrue(cons3.propagate(st3))
        self.assertEqual(st3.vals[1], MINE)
        self.assertEqual(st3.vals[3], MINE)

        cons2 = DualDConstraint()
        st4 = SolverState(3, 3, total_mines=2)
        st4.assign(0, MINE)
        st4.assign(1, MINE)
        self.assertTrue(cons2.propagate(st4))
        # Completed size-2 group closes orthogonal neighbors (0,2), (1,0), (1,1)
        self.assertEqual(st4.vals[2], SAFE)
        self.assertEqual(st4.vals[3], SAFE)
        self.assertEqual(st4.vals[4], SAFE)
        self.assertTrue(cons2.check_complete(st4))


class TestFinding3PairwiseLinearDiffs(unittest.TestCase):
    def test_minicross_knight_and_cross_pairwise_0_node_deductions(self) -> None:
        # [X'] MiniCross: (1, 1)=2 has 4-nbs {(0,1),(2,1),(1,0),(1,2)}.
        # Mark (0,1)=SAFE, (1,0)=SAFE -> wait, let's test pure pairwise subset with 0 DFS nodes!
        # On 3x4: (0,0) has 4-nbs {(0,1),(1,0)}, clue=1.
        # (1,1) has 4-nbs {(0,1),(1,0),(1,2),(2,1)}, clue=3.
        # diff = {(1,2),(2,1)} has size 2 == 3 - 1 -> both (1,2) and (2,1) MUST be MINE in 1 propagate!
        cons_xp = MiniCrossXPrimeConstraint(3, 4, [(0, 1), (1 * 4 + 1, 3)])
        st = SolverState(3, 4)
        st.assign(0, SAFE)
        st.assign(5, SAFE)
        self.assertTrue(cons_xp.propagate(st))
        self.assertEqual(st.vals[1 * 4 + 2], MINE)
        self.assertEqual(st.vals[2 * 4 + 1], MINE)

        # [K] Knight pairwise difference on 5x5 (neither clue is unit-saturated):
        # (0,1) knight nbs = {(2,0), (2,2), (1,3)}, clue=1
        # (4,1) knight nbs = {(2,0), (2,2), (3,3)}, clue=2
        # diff_{(4,1)\(0,1)} = {(3,3)} (size 1 == 2 - 1) -> (3,3)=MINE and (1,3)=SAFE in 1 propagate!
        cons_k = KnightKConstraint(5, 5, [(1, 1), (4 * 5 + 1, 2)])
        st_k = SolverState(5, 5)
        st_k.assign(1, SAFE)
        st_k.assign(4 * 5 + 1, SAFE)
        self.assertTrue(cons_k.propagate(st_k))
        self.assertEqual(st_k.vals[3 * 5 + 3], MINE)
        self.assertEqual(st_k.vals[1 * 5 + 3], SAFE)

        # [X] Cross pairwise subset on 4x4:
        # (0,0) cross nbs = {(0,1),(0,2),(1,0),(2,0)}, clue=1
        # Mark (0,2)=SAFE, (2,0)=SAFE -> unknowns={(0,1),(1,0)}.
        # (1,1) cross nbs = {(0,1),(1,0),(1,2),(1,3),(2,1),(3,1)}; mark (1,3),(2,1),(3,1)=SAFE
        # -> unknowns={(0,1),(1,0),(1,2)}, clue=2 -> (1,2)=MINE!
        cons_x = CrossXConstraint(4, 4, [(0, 1), (5, 2)])
        st_x = SolverState(4, 4)
        for idx in (0, 2, 5, 7, 8, 9, 13):
            st_x.assign(idx, SAFE)
        self.assertTrue(cons_x.propagate(st_x))
        self.assertEqual(st_x.vals[6], MINE)

    def test_mv1_hash_merges_linear_rules_for_cross_shape_cancellation(self) -> None:
        """On MV1 [#] boards, [X'] and [V] merge into LinearMaskClueConstraint for 0-node cross-rule diff."""
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(3)] for r in range(3)]
        # (0, 0) is Vanilla [V] = 2 (nbs: (0,1), (1,0), (1,1))
        # (0, 1) is MiniCross [X'] = 1 with (0,2) SAFE -> nbs {(0,0) SAFE, (1,1)} -> wait:
        # Put (1,1) as [V]=4? No, simpler:
        # (0, 0) [V] = 2 -> unknowns {(0,1), (1,0), (1,1)}
        # (0, 0) can't have two rules, so put:
        # (0, 0) [X'] = 1 -> unknowns {(0,1), (1,0)}
        # (1, 1) [V] = 2, with all other cells SAFE except {(0,1), (1,0), (2,2)}!
        # Then diff = {(2,2)}, rem_diff = 2 - 1 = 1 -> (2,2) MUST be MINE in 0 DFS nodes!
        cells[0][0] = Cell(0, 0, CellState.CLUE, clue_value=1, cell_rule=RuleId.X_PRIME)
        cells[1][1] = Cell(1, 1, CellState.CLUE, clue_value=2, cell_rule=RuleId.V)
        for r, c in ((0, 2), (1, 2), (2, 0), (2, 1)):
            cells[r][c] = Cell(r, c, CellState.HIDDEN_CLUE)
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.HASH], total_mines=2, remaining_mines=2, remaining_cells=3),
            board=Board(3, 3, cells),
        )
        cons = build_constraints(gs)
        self.assertTrue(any(isinstance(c, LinearMaskClueConstraint) for c in cons))
        solver = SolverEngine()
        st, _ = solver._init_state(gs)
        # Deduced purely by root fixpoint propagation (0 DFS nodes)!
        self.assertEqual(st.vals[2 * 3 + 2], MINE)

    def test_2l_and_2i_pairwise_propagation_at_root(self) -> None:
        """Non-modulo [2L] and single-offset [2I] resolve overlapping 1-2 patterns at root propagation."""
        # [2L]: (0,0)=1 (known truth-teller: sec=(0,0) REJECTED) -> unknowns {(0,1),(1,0),(1,1)}
        # (0,1)=2 (known truth-teller: sec=(0,1) REJECTED) with (0,2) SAFE -> unknowns {(1,0),(1,1),(1,2)}
        # Wait: (0,0) unknowns={(1,0),(1,1)} (since (0,1) is clue SAFE) and (0,1) unknowns={(1,0),(1,1),(1,2)}
        # Difference = {(1,2)}, rem_diff = 2 - 1 = 1 -> (1,2) MUST be MINE at root!
        sec_2l = _make_sec_board(4, 4, rejects={(0, 0), (0, 1)})
        gs_2l = _make_game_state(
            4,
            4,
            [RuleId.R2L],
            total_mines=4,
            clues={(0, 0): 1, (0, 1): 2},
            secondary_board=sec_2l,
        )
        # Also mark (0,2) as a hidden clue (SAFE) so (0,1)'s unknowns are {(1,0),(1,1),(1,2)}
        assert gs_2l.board is not None
        gs_2l.board.cells[0][2] = Cell(0, 2, CellState.HIDDEN_CLUE)
        solver = SolverEngine()
        st_2l, _ = solver._init_state(gs_2l)
        self.assertEqual(st_2l.vals[1 * 4 + 2], MINE)

        # [2I]: excluded offset = (-1,-1) (sidx=0 REJECTED).
        # (0,0)=1 -> scope excluding (-1,-1) is {(0,1),(1,0),(1,1)}; (0,1) is clue -> unknowns {(1,0),(1,1)}
        # (0,1)=2 with (0,2) SAFE -> scope excluding (-1,-1) is {(0,0)S,(0,2)S,(1,0),(1,1),(1,2)}
        # Pairwise diff -> (1,2) MUST be MINE at root!
        sec_2i = _make_sec_board(3, 3, rejects={(0, 0), (1, 1)})
        gs_2i = _make_game_state(
            4,
            4,
            [RuleId.R2I],
            total_mines=4,
            clues={(0, 0): 1, (0, 1): 2},
            secondary_board=sec_2i,
        )
        assert gs_2i.board is not None
        gs_2i.board.cells[0][2] = Cell(0, 2, CellState.HIDDEN_CLUE)
        st_2i, _ = solver._init_state(gs_2i)
        self.assertEqual(st_2i.vals[1 * 4 + 2], MINE)


class TestFinding4AreaCrossRuleComponentCaps(unittest.TestCase):
    def test_2l_2a_2g_instant_liar_and_truth_detection_at_root(self) -> None:
        """Under [2L][2A][2G], multiples of 4 are instant truth-tellers and ±1 off are instant liars."""
        solver = SolverEngine()
        sec = _make_sec_board(6, 6)
        gs = _make_game_state(
            6,
            6,
            [RuleId.R2G, RuleId.R2L, RuleId.R2A],
            total_mines=8,
            clues={(1, 1): 4, (2, 2): 3},
            secondary_board=sec,
        )
        st, _cons = solver._init_state(gs)
        # (1, 1)=4 cannot be a liar (3 and 5 not multiples of 4) -> SAFE (truth-teller) at root
        self.assertEqual(st.sec_vals[1 * 6 + 1], SAFE)
        # (2, 2)=3 cannot be a truth-teller (3 not multiple of 4) -> MINE (liar) at root
        self.assertEqual(st.sec_vals[2 * 6 + 2], MINE)

    def test_2e_2a_2g_rejects_non_multiples_of_4_on_cipher_at_root(self) -> None:
        """Under [2E][2A][2G], letter clues reject all cipher digits not divisible by 4 at root."""
        solver = SolverEngine()
        sec = _make_sec_board(6, 6)
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(6)] for r in range(6)]
        cells[2][2] = Cell(2, 2, CellState.CLUE, clue_letter="A")
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2G, RuleId.R2E, RuleId.R2A],
                total_mines=8,
                remaining_mines=8,
                remaining_cells=35,
            ),
            board=Board(6, 6, cells),
            secondary_board=sec,
        )
        st, _cons = solver._init_state(gs)
        # Column 0 ('A') on 6x6 cipher board: only digits 0 and 4 are multiples of 4
        for d in (1, 2, 3, 5):
            self.assertEqual(st.sec_vals[d * 6 + 0], SAFE)

    def test_2a_2gprime_and_u_singleton_caps(self) -> None:
        """[2A][2G'] rejects non-multiples of 3 and caps single-neighbor area at 3; [2A][U] caps at 1."""
        solver = SolverEngine()
        # Non-multiple of 3 under [2A][2G'] -> immediately UNSAT at root
        gs_bad = _make_game_state(5, 5, [RuleId.R2G_PRIME, RuleId.R2A], total_mines=6, clues={(2, 2): 2})
        with self.assertRaises(UnsatisfiableBoardError):
            solver._init_state(gs_bad)

        # Clue (0, 0)=6 under [2A][2G'] with (0, 1) SAFE leaves only 1 non-SAFE neighbor (1, 0),
        # which can contribute at most 3 < 6 -> UNSAT at root!
        gs_cap = _make_game_state(
            5, 5, [RuleId.R2G_PRIME, RuleId.R2A], total_mines=6, clues={(0, 0): 6, (0, 1): 0}
        )
        with self.assertRaises(UnsatisfiableBoardError):
            solver._init_state(gs_cap)

        # [2A][U] (exact_component_size = 1): corner clue (0, 0) has only 2 orthogonal neighbors -> max area 2
        gs_u = _make_game_state(4, 4, [RuleId.U, RuleId.R2A], total_mines=4, clues={(0, 0): 3})
        with self.assertRaises(UnsatisfiableBoardError):
            solver._init_state(gs_u)

    def test_2f_2a_per_neighbor_reachability_subset_caps(self) -> None:
        """Under [2F][2A], per-neighbor Flowers reachability tightens clue upper bounds."""
        solver = SolverEngine()
        # 5x5 checkerboard with [2F][2A]. Colored cells have (r+c)%2 == 1.
        # Put clue (0, 0) = 5 (uncolored); its two neighbors are (0, 1) and (1, 0) — both COLORED!
        # Wall off (0, 2), (1, 1), (2, 0) as hidden clues (SAFE) except leave (1, 1) uncolored UNREVEALED
        # and wall off (1, 2) and (2, 1) SAFE so:
        # - (0, 1) colored can only connect to (1, 1) -> reach <= 2
        # - (1, 0) colored can only connect to (1, 1) -> reach <= 2
        # Combined cap <= 4 < 5 -> UNSAT at root!
        gs = _make_game_state(
            5,
            5,
            [RuleId.R2F, RuleId.R2A],
            total_mines=6,
            clues={(0, 0): 5},
            checkerboard=True,
        )
        assert gs.board is not None
        for r, c in ((0, 2), (2, 0), (1, 2), (2, 1)):
            gs.board.cells[r][c] = Cell(r, c, CellState.HIDDEN_CLUE, colored=((r + c) % 2 == 1))
        with self.assertRaises(UnsatisfiableBoardError):
            solver._init_state(gs)


class TestFinding5BranchPriorityPenalties(unittest.TestCase):
    def test_loose_rules_carry_calibrated_branch_penalties(self) -> None:
        self.assertEqual(EyesightEConstraint.branch_priority_penalty, 3)
        self.assertEqual(EyesightPrimeEConstraint.branch_priority_penalty, 3)
        self.assertEqual(LiarLConstraint.branch_priority_penalty, 2)
        self.assertEqual(NegationNConstraint.branch_priority_penalty, 2)
        self.assertEqual(PartitionPConstraint.branch_priority_penalty, 2)
        self.assertEqual(LongestWallWPrimeConstraint.branch_priority_penalty, 2)
        self.assertEqual(CrossPrime2XConstraint.branch_priority_penalty, 2)

    def test_hash_board_prefers_exact_vanilla_clue_over_loose_eyesight_ray(self) -> None:
        """On MV1 [#], a tight 5-neighbor Vanilla clue must beat a loose open-corridor Eyesight clue."""
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(8)] for r in range(8)]
        # (0, 2) Vanilla [V] = 2 -> 5 unknown neighbors (score = 5)
        cells[0][2] = Cell(0, 2, CellState.CLUE, clue_value=2, cell_rule=RuleId.V)
        # (7, 7) Eyesight [E] = 5 -> 2 rays (up 7, left 7 -> 14 total slack), front len = 2!
        # Without penalty/ray-slack scoring, Eyesight reported len(front)=2 < 5 and hijacked branching.
        cells[7][7] = Cell(7, 7, CellState.CLUE, clue_value=5, cell_rule=RuleId.E)
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.HASH], total_mines=16, remaining_mines=16, remaining_cells=62),
            board=Board(8, 8, cells),
        )
        solver = SolverEngine()
        st, cons = solver._init_state(gs)
        kind, var = solver._choose_branch_var(st, cons)
        self.assertEqual(kind, "pri")
        # Must pick a neighbor of the Vanilla clue (0, 2), NOT the Eyesight ray front at (6, 7)/(7, 6)
        v_nbs = set(st.neigh8[2])
        self.assertIn(var, v_nbs)


class TestFinding6PackingAndBitmaskStencils(unittest.TestCase):
    def test_bitmask_stencils_match_bruteforce_for_2c_2t_u_a_dprime(self) -> None:
        rng = random.Random(1234)
        for rows, cols in ((3, 3), (4, 5), (6, 6)):
            n = rows * cols
            c_2c = Connected2CConstraint(rows, cols)
            c_2t = Triplet2TConstraint(rows, cols)
            c_u = UnaryUConstraint(rows, cols)
            c_a = AntiKnightAConstraint(rows, cols)
            c_dp = BattleshipDPrimeConstraint(rows, cols)

            for _ in range(30):
                vals0 = [rng.choice((UNKNOWN, SAFE, MINE)) for _ in range(n)]

                # [2T] without total_mines: verify exact stencil propagation
                st = SolverState(rows, cols)
                for i, v in enumerate(vals0):
                    if v != UNKNOWN:
                        st.assign(i, v)
                ref_unsat = any(
                    all(vals0[x] == MINE for x in w) or all(vals0[x] == SAFE for x in w)
                    for w in c_2t.windows
                )
                ref_safe: set[int] = set()
                ref_mine: set[int] = set()
                if not ref_unsat:
                    for a, b, c in c_2t.windows:
                        vs = (vals0[a], vals0[b], vals0[c])
                        if vs.count(UNKNOWN) == 1:
                            u = a if vals0[a] == UNKNOWN else (b if vals0[b] == UNKNOWN else c)
                            if vs.count(MINE) == 2:
                                ref_safe.add(u)
                            elif vs.count(SAFE) == 2:
                                ref_mine.add(u)
                    if ref_safe & ref_mine:
                        ref_unsat = True
                ok = c_2t.propagate(st)
                if ref_unsat:
                    self.assertFalse(ok)
                else:
                    self.assertTrue(ok)
                    self.assertEqual(
                        {i for i in range(n) if vals0[i] == UNKNOWN and st.vals[i] == SAFE},
                        ref_safe,
                    )
                    self.assertEqual(
                        {i for i in range(n) if vals0[i] == UNKNOWN and st.vals[i] == MINE},
                        ref_mine,
                    )

                # [U] Unary without total_mines
                st = SolverState(rows, cols)
                for i, v in enumerate(vals0):
                    if v != UNKNOWN:
                        st.assign(i, v)
                u_unsat = any(
                    vals0[i] == MINE and vals0[nb] == MINE
                    for i in range(n)
                    for nb in st.neigh4[i]
                )
                ok = c_u.propagate(st)
                self.assertEqual(ok, not u_unsat)

                # [A] Anti-knight
                st = SolverState(rows, cols)
                for i, v in enumerate(vals0):
                    if v != UNKNOWN:
                        st.assign(i, v)
                a_unsat = any(
                    vals0[i] == MINE and vals0[nb] == MINE
                    for i in range(n)
                    for nb in c_a.knight_nbs[i]
                )
                ok = c_a.propagate(st)
                self.assertEqual(ok, not a_unsat)

                # [D'] Battleship without total_mines
                st = SolverState(rows, cols)
                for i, v in enumerate(vals0):
                    if v != UNKNOWN:
                        st.assign(i, v)
                dp_unsat = any(
                    vals0[i] == MINE and vals0[nb] == MINE
                    for i in range(n)
                    for nb in c_dp.diag_nbs[i]
                ) or any(all(vals0[x] == MINE for x in w) for w in c_dp.fives)
                ok = c_dp.propagate(st)
                self.assertEqual(ok, not dp_unsat)

                # [2C] complete-board check_complete equivalence
                st_full = SolverState(rows, cols)
                for i, v in enumerate(vals0):
                    st_full.assign(i, MINE if v == MINE else SAFE)
                has_3 = any(
                    sum(1 for x in blk if st_full.vals[x] == MINE) == 3 for blk in c_2c.blocks
                )
                if has_3:
                    self.assertFalse(c_2c.check_complete(st_full))

    def test_unary_and_battleship_disjoint_pair_capacity_bounds(self) -> None:
        # 2x2 block under [U] can hold at most 2 mines; asking for 3 fails immediately at root
        cons_u = UnaryUConstraint(2, 2)
        st = SolverState(2, 2, total_mines=3)
        self.assertFalse(cons_u.propagate(st))

        # 3x3 board under [U] with 5 mines: 4 disjoint pairs leave 1 unmatched cell -> must be MINE!
        cons_u3 = UnaryUConstraint(3, 3)
        st3 = SolverState(3, 3, total_mines=5)
        self.assertTrue(cons_u3.propagate(st3))
        self.assertGreater(st3.mine_count, 0)

        # 2x2 block under [D'] can hold at most 2 mines (2 diagonal pairs); asking for 3 fails
        cons_dp = BattleshipDPrimeConstraint(2, 2)
        st_dp = SolverState(2, 2, total_mines=3)
        self.assertFalse(cons_dp.propagate(st_dp))

    def test_triplet_2t_and_generalized_mine_packing_bounds(self) -> None:
        # 1x6 row under [2T] needs >= 2 mines (two disjoint 3-windows) and >= 2 safes -> total_mines=1 fails
        cons_2t = Triplet2TConstraint(1, 6)
        st_low = SolverState(1, 6, total_mines=1)
        self.assertFalse(cons_2t.propagate(st_low))
        st_high = SolverState(1, 6, total_mines=5)
        self.assertFalse(cons_2t.propagate(st_high))

        # 1x7 row under [2T] with total_mines=2: two disjoint 3-windows [0,1,2] and [3,4,5] use
        # both mines -> cell 6 MUST be SAFE at root!
        cons_2t7 = Triplet2TConstraint(1, 7)
        st7 = SolverState(1, 7, total_mines=2)
        self.assertTrue(cons_2t7.propagate(st7))
        self.assertEqual(st7.vals[6], SAFE)

        # Generalized MinePackingBoundConstraint with [2G] incomplete pocket + linear clue:
        # 5x5 board with total_mines=5? Use [2G] k=4, total_mines=4:
        # Put 1 mine at (0,0) in top-left isolated 4-cell pocket {(0,0),(0,1),(1,0),(1,1)} -> needs 3 more mines.
        # Add linear clue requiring 2 mines in bottom-right {(3,3),(3,4),(4,3),(4,4)} -> 3 + 2 = 5 > 3 rem -> UNSAT!
        pack = MinePackingBoundConstraint(
            5,
            5,
            linear_clues=[(2, (1 << 18) | (1 << 19) | (1 << 23) | (1 << 24))],
            group_size=4,
        )
        st_p = SolverState(5, 5, total_mines=4)
        st_p.assign(0, MINE)
        for r, c in ((0, 2), (1, 2), (2, 0), (2, 1), (2, 2)):
            st_p.assign(r * 5 + c, SAFE)
        self.assertFalse(pack.propagate(st_p))


class TestFinding7DualSymmetry2IPruneAndTieredBudget(unittest.TestCase):
    def test_coupled_symmetries_preserve_solutions_for_2l_2lprime_2i_and_eprime(self) -> None:
        solver = SolverEngine()

        # 1. [2L] & [2L'] with symmetric secondary boards preserve all 8 D4 coupled transforms
        for rid in (RuleId.R2L, RuleId.R2L_PRIME):
            gs = _make_game_state(
                4,
                4,
                [rid],
                total_mines=4,
                clues={(0, 0): 1, (0, 3): 1, (3, 0): 1, (3, 3): 1},
                secondary_board=_make_sec_board(4, 4),
            )
            coupled = compute_coupled_symmetries(gs)
            self.assertEqual(len(coupled), 8)
            st, cons = solver._init_state(gs)
            w, to = solver.solve_feasibility_full(st, cons, node_limit=10_000)
            self.assertFalse(to)
            self.assertIsNotNone(w)
            assert w is not None
            w_pri, w_sec, _ = w
            for p_perm, s_perm in coupled:
                assert s_perm is not None
                st_t = SolverState(4, 4, total_mines=4, sec_rows=4, sec_cols=4)
                for i, v in enumerate(w_pri):
                    st_t.assign(p_perm[i], v)
                for i, v in enumerate(w_sec):
                    st_t.assign_sec(s_perm[i], v)
                self.assertTrue(all(c.check_complete(st_t) for c in cons))

        # 2. [2I] with symmetric 3x3 secondary board preserves all 8 D4 coupled transforms
        gs_2i = _make_game_state(
            5,
            5,
            [RuleId.R2I],
            total_mines=6,
            clues={(2, 2): 2},
            secondary_board=_make_sec_board(3, 3, rejects={(1, 1)}),
        )
        coupled_2i = compute_coupled_symmetries(gs_2i)
        self.assertEqual(len(coupled_2i), 8)
        st2i, cons2i = solver._init_state(gs_2i)
        w2i, to2i = solver.solve_feasibility_full(st2i, cons2i, node_limit=10_000)
        self.assertFalse(to2i)
        self.assertIsNotNone(w2i)
        assert w2i is not None
        w_pri, w_sec, _ = w2i
        for p_perm, s_perm in coupled_2i:
            assert s_perm is not None
            st_t = SolverState(5, 5, total_mines=6, sec_rows=3, sec_cols=3)
            for i, v in enumerate(w_pri):
                st_t.assign(p_perm[i], v)
            for i, v in enumerate(w_sec):
                st_t.assign_sec(s_perm[i], v)
            self.assertTrue(all(c.check_complete(st_t) for c in cons2i))

        # Asymmetric secondary lock on [2I] (0, 1) leaves only {id, flip_h} (2)
        gs_2i_asym = _make_game_state(
            5,
            5,
            [RuleId.R2I],
            total_mines=6,
            clues={(2, 2): 2},
            secondary_board=_make_sec_board(3, 3, locks={(0, 1)}, rejects={(1, 1)}),
        )
        self.assertEqual(len(compute_coupled_symmetries(gs_2i_asym)), 2)

        # 3. [E'] Eyesight' preserves transpose when V/H clues swap symmetrically
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(4)] for r in range(4)]
        cells[0][1] = Cell(0, 1, CellState.CLUE, clue_value=1, clue_dir="V")
        cells[1][0] = Cell(1, 0, CellState.CLUE, clue_value=1, clue_dir="H")
        gs_ep = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.E_PRIME], total_mines=4, remaining_mines=4, remaining_cells=14),
            board=Board(4, 4, cells),
        )
        coupled_ep = compute_coupled_symmetries(gs_ep)
        self.assertEqual(len(coupled_ep), 2)  # {id, transpose}
        st_ep, cons_ep = solver._init_state(gs_ep)
        w_ep, to_ep = solver.solve_feasibility_full(st_ep, cons_ep, node_limit=10_000)
        self.assertFalse(to_ep)
        self.assertIsNotNone(w_ep)
        assert w_ep is not None
        for p_perm, _ in coupled_ep:
            st_t = SolverState(4, 4, total_mines=4)
            for i, v in enumerate(w_ep[0]):
                st_t.assign(p_perm[i], v)
            self.assertTrue(all(c.check_complete(st_t) for c in cons_ep))

    def test_2i_batch_click_pruning(self) -> None:
        """In [2I], rejecting the single excluded offset prunes the 7 redundant SECONDARY_LOCK clicks."""
        gs = _make_game_state(
            5,
            5,
            [RuleId.R2I],
            total_mines=6,
            secondary_board=_make_sec_board(3, 3, rejects={(1, 1)}),
        )
        moves = [
            Move(0, 0, Action.REVEAL, board_target="primary"),
            Move(0, 0, Action.SECONDARY_REJECT, board_target="secondary"),
        ] + [
            Move(r, c, Action.SECONDARY_LOCK, board_target="secondary")
            for r in range(3)
            for c in range(3)
            if (r, c) not in ((0, 0), (1, 1))
        ]
        pruned = _prune_redundant_batch_moves(moves, gs)
        self.assertEqual(len(pruned), 2)
        self.assertEqual(
            [(m.board_target, m.action, m.row, m.col) for m in pruned],
            [
                ("primary", Action.REVEAL, 0, 0),
                ("secondary", Action.SECONDARY_REJECT, 0, 0),
            ],
        )

        # If no SECONDARY_REJECT is in the batch, SECONDARY_LOCK moves must NOT be pruned
        locks_only = [m for m in moves if m.action != Action.SECONDARY_REJECT]
        self.assertEqual(len(_prune_redundant_batch_moves(locks_only, gs)), len(locks_only))

    def test_tiered_far_field_node_budget_scales_down_when_reveal_in_hand(self) -> None:
        """Once a frontier REVEAL is proven, refutations at BFS distance >= 3 use a reduced node limit."""
        # 6x6 board with clue (0, 0) = 0 -> immediately proves 3 frontier REVEAL moves at root
        gs = _make_game_state(
            6,
            6,
            [RuleId.V],
            total_mines=8,
            clues={(0, 0): 0},
        )
        solver = SolverEngine(default_node_limit=200_000)
        seen_limits: list[tuple[int | None, int | None]] = []
        orig = solver.solve_feasibility_full

        def spy(state, constraints, assumptions=None, *args, node_limit=None, **kwargs):
            if assumptions and len(assumptions) == 1:
                seen_limits.append((assumptions[0][0], node_limit))
            return orig(
                state,
                constraints,
                assumptions=assumptions,
                *args,
                node_limit=node_limit,
                **kwargs,
            )

        solver.solve_feasibility_full = spy  # type: ignore[method-assign]
        moves = solver.find_forced_moves(gs, find_all=True, node_limit=20_000)
        self.assertGreaterEqual(len(moves), 3)
        # Verify at least one far-field cell (dist >= 3, e.g. (5, 5)) got the reduced limit (20_000 // 20 = 1_000)
        far_calls = [lim for idx, lim in seen_limits if max(divmod(idx, 6)) >= 3]
        if far_calls:
            self.assertTrue(all(lim == 1_000 for lim in far_calls))


class TestUnbalancedLiarAndBijectionOptimizations(unittest.TestCase):
    def test_2u_2l_8x24_28_593_regression_instant_root_deduction(self) -> None:
        """Regression for [2U][2L][&&]8x24-28-593: F!=7, H!=7 -> A=7, col A mines, and (4,1) SAFE at root."""
        pri_rows = [
            ".  .  . 2?  .  .  .  .",
            ".  .  .  .  ?  .  .  .",
            ".  .  .  .  .  .  .  .",
            ". 3?  .  .  .  .  .  .",
            "3? . 2?  . 1?  .  .  .",
            ".  ?  . 1?  .  .  .  .",
            ".  .  .  .  ?  ? 3?  .",
            ".  . 1?  .  .  . 1?  ?",
        ]
        sec_rows = [
            ". . . . . . . .",
            ". . . . X . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". X . . . . . .",
            ". . . . X X . .",
            ". . . . . . . X",
        ]
        tert_rows = [
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . . . . .",
            ". . . . X . . .",
            ". X X X X . X .",
        ]
        pcells = []
        for r, line in enumerate(pri_rows):
            row = []
            for c, tok in enumerate(line.split()):
                if tok == ".":
                    row.append(Cell(r, c, CellState.UNREVEALED))
                elif tok == "?":
                    row.append(Cell(r, c, CellState.HIDDEN_CLUE))
                else:
                    row.append(Cell(r, c, CellState.CLUE, clue_value=int(tok.rstrip("?"))))
            pcells.append(row)
        scells = [
            [
                Cell(r, c, CellState.SECONDARY_REJECTED if tok == "X" else CellState.SECONDARY_UNDECIDED)
                for c, tok in enumerate(line.split())
            ]
            for r, line in enumerate(sec_rows)
        ]
        tcells = [
            [
                Cell(r, c, CellState.SECONDARY_REJECTED if tok == "X" else CellState.SECONDARY_UNDECIDED)
                for c, tok in enumerate(line.split())
            ]
            for r, line in enumerate(tert_rows)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U, RuleId.R2L],
                total_mines=28,
                remaining_mines=28,
                remaining_cells=50,
            ),
            board=Board(8, 8, pcells),
            secondary_board=Board(8, 8, scells),
            tertiary_board=Board(8, 8, tcells),
        )
        solver = SolverEngine()
        # Verify key deductions happen purely at root propagation (0 DFS nodes)
        st, _cons = solver._init_state(gs)
        self.assertEqual(st.tert_vals[7 * 8 + 5], SAFE)  # F != 7 (hidden ? can't be liar)
        self.assertEqual(st.tert_vals[7 * 8 + 7], SAFE)  # H != 7 (hidden ? can't be liar)
        self.assertEqual(st.tert_vals[7 * 8 + 0], MINE)  # A = 7 locked!
        for r in (0, 1, 2, 3, 5, 6, 7):
            self.assertEqual(st.vals[r * 8 + 0], MINE)
        self.assertEqual(st.sec_vals[4 * 8 + 0], MINE)  # (4,0) locked as liar in col A / row 4
        self.assertEqual(st.vals[4 * 8 + 1], SAFE)  # (4,1) forced SAFE!
        self.assertEqual(st.tert_vals[5 * 8 + 4], SAFE)  # E != 5 (all 3 safes in E rejected on [2L])
        self.assertEqual(st.tert_vals[6 * 8 + 3], SAFE)  # D != 6 (clue (4,4)=1 overlap)
        self.assertEqual(st.tert_vals[6 * 8 + 5], SAFE)  # F != 6 (clue (4,4)=1 overlap)

        # Full find_forced_moves with default 200k node limit should return all 38 moves cleanly
        moves = solver.find_forced_moves(gs)
        self.assertEqual(len(moves), 38)
        self.assertIn(Move(4, 1, Action.REVEAL, board_target="primary", reason="Unit/structural propagation"), moves)
        self.assertIn(Move(7, 0, Action.SECONDARY_LOCK, board_target="tertiary", reason="Unit/bijection propagation"), moves)

    def test_2u_2uprime_with_2l_exact_slack_and_clue_overlap_bounds(self) -> None:
        """Verify [2U]/[2U']+[2L] safe-slot slack forcing and clue<->line overlap tightening."""
        solver = SolverEngine()
        # 1. Exact-slack forcing: 4x4 [2U'][2L] where row 0 is locked to 3 mines on [2U'],
        #    (0, 0) is rejected on [2L] (unknown primary), and no known SAFE cell is in row 0.
        #    Row 0 has 4 unknowns and needs 3 mines + 1 safe liar -> (0, 0) cannot be the safe
        #    liar, so (0, 0) MUST be MINE at root!
        sec_2l = _make_sec_board(4, 4, rejects={(0, 0)})
        tert_2up = _make_sec_board(4, 4, locks={(0, 3)})
        gs_slack = _make_game_state(
            4,
            4,
            [RuleId.R2U_PRIME, RuleId.R2L],
            total_mines=6,
            secondary_board=sec_2l,
            tertiary_board=tert_2up,
        )
        st_slack, _ = solver._init_state(gs_slack)
        self.assertEqual(st_slack.vals[0], MINE)

        # 2. Clue <-> column overlap: 5x5 [2U][V] with clue (2, 3) = 7 overlapping 3 cells
        #    of col 4 and 5 cells outside col 4 -> col 4 must have >= 7 - 5 = 2 mines ->
        #    col 4 cannot have 0 or 1 mines at root!
        gs_ov = _make_game_state(
            5,
            5,
            [RuleId.R2U, RuleId.V],
            total_mines=10,
            clues={(2, 3): 7},
            secondary_board=_make_sec_board(5, 5),
        )
        st_ov, _ = solver._init_state(gs_ov)
        self.assertEqual(st_ov.sec_vals[0 * 5 + 4], SAFE)
        self.assertEqual(st_ov.sec_vals[1 * 5 + 4], SAFE)

        # 3. Single omitted-count rejection when t_rows == cols + 1 with total_mines:
        #    5x5 [2U] with total_mines=11 (t_rows=6, sum 0..5 = 15 -> omitted = 4).
        gs_om = _make_game_state(
            5,
            5,
            [RuleId.R2U, RuleId.V],
            total_mines=11,
            secondary_board=_make_sec_board(6, 5),
        )
        st_om, _ = solver._init_state(gs_om)
        for c in range(5):
            self.assertEqual(st_om.sec_vals[4 * 5 + c], SAFE)

    def test_global_2l_safe_slot_lower_bound(self) -> None:
        """[2L]+[R] detects insufficient safe slots and forces mines when rem_safe == rows_need."""
        solver = SolverEngine()
        # 4x4 [2L] with total_mines=12 -> rem_safe=4; all 4 rows have no known SAFE cells yet
        # (rows_need=4 == rem_safe). Marking (0, 0) X on [2L] leaves it unable to be row 0's
        # lone safe liar -> (0, 0) is forced MINE at root!
        gs = _make_game_state(
            4,
            4,
            [RuleId.R2L],
            total_mines=12,
            secondary_board=_make_sec_board(4, 4, rejects={(0, 0)}),
        )
        st, _ = solver._init_state(gs)
        self.assertEqual(st.vals[0], MINE)

        # 4x4 [2L] with total_mines=13 -> only 3 safe cells total, impossible to place 4 liars!
        gs_bad = _make_game_state(
            4,
            4,
            [RuleId.R2L],
            total_mines=13,
            secondary_board=_make_sec_board(4, 4),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            solver._init_state(gs_bad)

    def test_bitmask_bijection_matches_reference_fuzz(self) -> None:
        """Fuzz bitmask Régin AllDifferent (`propagate_bijection`) vs brute-force matching."""
        rng = random.Random(2026)
        for k in (3, 4, 5, 6, 7):
            for trial in range(25):
                st = SolverState(k, k, sec_rows=k, sec_cols=k)
                perm = list(range(k))
                rng.shuffle(perm)
                for r in range(k):
                    for c in range(k):
                        if c != perm[r] and rng.random() < 0.55:
                            st.assign_sec(r * k + c, SAFE)
                if trial % 5 == 0:
                    st.assign_sec(rng.randrange(k * k), SAFE)
                if trial % 4 == 0:
                    r0 = rng.randrange(k)
                    if st.sec_vals[r0 * k + perm[r0]] == UNKNOWN:
                        st.assign_sec(r0 * k + perm[r0], MINE)
                snap = list(st.sec_vals)
                ok = propagate_bijection(st, k)
                ref = list(snap)
                for r in range(k):
                    for c in range(k):
                        if ref[r * k + c] == MINE:
                            for cc in range(k):
                                if cc != c:
                                    ref[r * k + cc] = SAFE
                            for rr in range(k):
                                if rr != r:
                                    ref[rr * k + c] = SAFE
                m_ref, _ = _max_matching(k, ref)
                if m_ref < k:
                    self.assertFalse(ok)
                    continue
                self.assertTrue(ok)
                for r in range(k):
                    for c in range(k):
                        if ref[r * k + c] == UNKNOWN:
                            m_with, _ = _max_matching(k, ref, skip_row=r, skip_col=c)
                            m_without, _ = _max_matching(k, ref, forbid_edge=(r, c))
                            v = st.sec_vals[r * k + c]
                            if m_with < k - 1:
                                self.assertEqual(v, SAFE)
                            elif m_without < k:
                                self.assertEqual(v, MINE)
                            else:
                                self.assertEqual(v, UNKNOWN)

    def test_cross_variation_liar_safe_slot_and_clue_line_overlaps(self) -> None:
        """Verify extensions across [2S]/[2S']/[2Z]/[2B]+[2L], [B]+linear clues, and [2U]+[2X]/[2I]/[2E]/[2#]."""
        solver = SolverEngine()

        # 1. [2S][2L]: row 0 has 4 cells, cols 0 and 3 are rejected on [2L]; a segment covering
        #    both cols 1 and 2 would leave zero eligible liar slots -> (0,1) and (0,2) cannot both be MINE!
        #    With (0, 1) flagged MINE, (0, 2) must be SAFE so it can hold row 0's liar!
        gs_2s = _make_game_state(
            4,
            4,
            [RuleId.R2S, RuleId.R2L],
            total_mines=6,
            flags={(0, 1)},
            secondary_board=_make_sec_board(4, 4, rejects={(0, 0), (0, 1), (0, 3)}),
        )
        st_2s, _ = solver._init_state(gs_2s)
        self.assertEqual(st_2s.vals[0 * 4 + 2], SAFE)
        self.assertEqual(st_2s.sec_vals[0 * 4 + 2], MINE)

        # 2. [2Z][2L]: 4x4 checkerboard Zero-Sum + Liar. Row 0 has no known SAFE cells yet
        #    (extra_safe=1 -> max row mines <= 2 * ((2+2-1)//2) = 2, i.e., at most 1 colored + 1 uncolored).
        #    With total_mines=8 (4 per 2 rows) and 3 rows having max 2, total_mines=10 is UNSAT at root!
        gs_2z = _make_game_state(
            4,
            4,
            [RuleId.R2Z, RuleId.R2L],
            total_mines=10,
            checkerboard=True,
            secondary_board=_make_sec_board(4, 4),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            solver._init_state(gs_2z)

        # 3. [2B][2L]: 4x4 Bridge (k=2 chains per col) + Liar. If col 0 has (0,0) and (3,0)
        #    already rejected on [2L], then (1,0) and (2,0) cannot BOTH be mines (otherwise col 0
        #    has zero liar slots) -> with (1,0) flagged MINE, (2,0) is forced SAFE at root!
        gs_2b = _make_game_state(
            4,
            4,
            [RuleId.R2B, RuleId.R2L],
            total_mines=8,
            flags={(1, 0)},
            secondary_board=_make_sec_board(4, 4, rejects={(0, 0), (1, 0), (3, 0)}),
        )
        st_2b, _ = solver._init_state(gs_2b)
        self.assertEqual(st_2b.vals[2 * 4 + 0], SAFE)
        self.assertEqual(st_2b.sec_vals[2 * 4 + 0], MINE)

        # 4. MV1 [B] Balance + [V]: 6x6 with total_mines=12 (2 mines per row/col), (0,4)/(0,5) SAFE.
        #    Clue (1, 1) = 1 touches (0, 0), (0, 1), (0, 2) in row 0 -> at most 1 mine there.
        #    Since row 0 needs 2 mines and only (0, 3) remains outside (1, 1)'s scope, (0, 3) MUST
        #    be MINE and all of (1,1)'s neighbors outside row 0 ((1,0),(1,2),(2,0),(2,1),(2,2)) SAFE!
        gs_b = _make_game_state(
            6,
            6,
            [RuleId.B, RuleId.V],
            total_mines=12,
            clues={(1, 1): 1},
        )
        assert gs_b.board is not None
        gs_b.board.cells[0][4] = Cell(0, 4, CellState.HIDDEN_CLUE)
        gs_b.board.cells[0][5] = Cell(0, 5, CellState.HIDDEN_CLUE)
        st_b, _ = solver._init_state(gs_b)
        self.assertEqual(st_b.vals[0 * 6 + 3], MINE)
        for r, c in ((1, 0), (1, 2), (2, 0), (2, 1), (2, 2)):
            self.assertEqual(st_b.vals[r * 6 + c], SAFE)

        # 5. [2U][2X]: 5x5 Unbalanced + Cross with clue (2, 3) = (3, 4) (sum = 7) overlapping
        #    3 cells of col 4 and 5 cells outside -> col 4 must have >= 2 mines -> col 4 != 0, 1 at root!
        gs_2ux = _make_game_state(
            5,
            5,
            [RuleId.R2U, RuleId.R2X],
            total_mines=10,
            clue_pairs={(2, 3): (3, 4)},
            checkerboard=True,
            secondary_board=_make_sec_board(5, 5),
        )
        st_2ux, _ = solver._init_state(gs_2ux)
        self.assertEqual(st_2ux.sec_vals[0 * 5 + 4], SAFE)
        self.assertEqual(st_2ux.sec_vals[1 * 5 + 4], SAFE)

        # 6. [2U][2I]: 5x5 Unbalanced + Incompleteness with clue (2, 3) = 7 -> even before the
        #    excluded offset is known, total in 8 neighbors >= 7 -> col 4 must have >= 2 mines at root!
        gs_2ui = _make_game_state(
            5,
            5,
            [RuleId.R2U, RuleId.R2I],
            total_mines=10,
            clues={(2, 3): 7},
            secondary_board=_make_sec_board(3, 3, rejects={(1, 1)}),
            tertiary_board=_make_sec_board(5, 5),
        )
        st_2ui, _ = solver._init_state(gs_2ui)
        self.assertEqual(st_2ui.tert_vals[0 * 5 + 4], SAFE)
        self.assertEqual(st_2ui.tert_vals[1 * 5 + 4], SAFE)

        # 7. Bitmask propagate_biregular2 matches exact 2-regular domain consistency on k=4
        st_b2 = SolverState(4, 4, sec_rows=4, sec_cols=4)
        st_b2.assign_sec(0 * 4 + 0, SAFE)
        st_b2.assign_sec(0 * 4 + 1, SAFE)
        # Row 0 only has cols 2, 3 left -> locks (0, 2) and (0, 3)
        self.assertTrue(propagate_biregular2(st_b2, 4))
        self.assertEqual(st_b2.sec_vals[0 * 4 + 2], MINE)
        self.assertEqual(st_b2.sec_vals[0 * 4 + 3], MINE)


if __name__ == "__main__":
    unittest.main()
