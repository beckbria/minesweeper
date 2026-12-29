"""End-to-end solver tests for Rule [2G] (Group) and Rule [V] (Vanilla)."""

from __future__ import annotations

import random
import time
import unittest
from pathlib import Path

from PIL import Image

from mv2_solver.models import (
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
from mv2_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    SolverState,
    UnsatisfiableBoardError,
    UnsupportedRuleError,
)
from mv2_solver.solver.engine import SolverEngine
from mv2_solver.solver.rules.group_2g import Group2GConstraint
from mv2_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


def _make_game_state(
    rules: list[RuleId],
    rows: int,
    cols: int,
    total_mines: int,
    mine_set: set[tuple[int, int]],
    revealed: set[tuple[int, int]],
    flagged: set[tuple[int, int]],
) -> GameState:
    cells: list[list[Cell]] = []
    for r in range(rows):
        row_cells: list[Cell] = []
        for c in range(cols):
            if (r, c) in flagged:
                row_cells.append(Cell(r, c, CellState.FLAG))
            elif (r, c) in revealed:
                cnt = sum(
                    1
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if (dr or dc) and (r + dr, c + dc) in mine_set
                )
                row_cells.append(Cell(r, c, CellState.CLUE, clue_value=cnt))
            else:
                row_cells.append(Cell(r, c, CellState.UNREVEALED))
        cells.append(row_cells)
    unrev = rows * cols - len(revealed) - len(flagged)
    hud = HudInfo(
        rules=rules,
        total_mines=total_mines,
        remaining_mines=total_mines - len(flagged),
        remaining_cells=unrev,
    )
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=hud,
        board=Board(rows=rows, cols=cols, cells=cells),
    )


def _check_2g_layout(rows: int, cols: int, mines: set[tuple[int, int]]) -> bool:
    st = SolverState(rows, cols, total_mines=len(mines))
    for r in range(rows):
        for c in range(cols):
            st.assign(r * cols + c, MINE if (r, c) in mines else SAFE)
    return Group2GConstraint().check_complete(st)


def _play_to_completion(
    rules: list[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    initial_revealed: set[tuple[int, int]],
    node_limit: int = 200_000,
) -> tuple[bool, float]:
    solver = SolverEngine(default_node_limit=node_limit)
    revealed = set(initial_revealed)
    flagged: set[tuple[int, int]] = set()
    t0 = time.monotonic()

    while len(revealed) + len(flagged) < rows * cols:
        gs = _make_game_state(rules, rows, cols, len(mines), mines, revealed, flagged)
        moves = solver.find_forced_moves(gs, find_all=True)
        if not moves:
            return False, time.monotonic() - t0
        for mv in moves:
            pos = (mv.row, mv.col)
            if mv.action == Action.REVEAL:
                if pos in mines:
                    raise AssertionError(f"SOUNDNESS BUG: solver revealed mine at {pos}!")
                revealed.add(pos)
            elif mv.action == Action.FLAG:
                if pos not in mines:
                    raise AssertionError(f"SOUNDNESS BUG: solver flagged safe cell at {pos}!")
                flagged.add(pos)
    return True, time.monotonic() - t0


class TestSolver2G(unittest.TestCase):
    def test_2g_board_screenshot_exact_forced_move(self) -> None:
        st = ScreenReader().read(Image.open(RULES2 / "2g-board.png"))
        moves = SolverEngine().find_forced_moves(st, find_all=True)
        self.assertEqual(
            [(m.row, m.col, m.action) for m in moves],
            [(4, 3, Action.REVEAL)],
        )

    def test_2g_rule_png_valid_and_invalid_examples(self) -> None:
        # Left example in 2g-rule.png: valid 4-mine groups + red X 2-mine group = INVALID
        invalid_left = {
            (0, 0), (1, 0), (2, 0), (2, 1),  # L size 4
            (1, 2), (1, 3),                   # size 2 (invalid!)
            (3, 3), (3, 4), (4, 2), (4, 3),  # Z size 4
        }
        self.assertFalse(_check_2g_layout(5, 5, invalid_left))

        # Center example in 2g-rule.png: size-8 merged region = INVALID
        invalid_mid = {
            (1, 2), (1, 3), (1, 4),
            (2, 0), (2, 1), (2, 2),
            (3, 0), (3, 1),
        }
        self.assertFalse(_check_2g_layout(5, 5, invalid_mid))

        # Right example in 2g-rule.png: T-tetromino (size 4) + O-tetromino (size 4)
        # touching diagonally at (2,1)-(3,2) = VALID!
        valid_right = {
            (0, 1), (1, 0), (1, 1), (2, 1),
            (3, 2), (3, 3), (4, 2), (4, 3),
        }
        self.assertTrue(_check_2g_layout(5, 5, valid_right))

    def test_unsupported_rule_raises(self) -> None:
        st = ScreenReader().read(Image.open(RULES2 / "2p-board.png"))
        with self.assertRaises(UnsupportedRuleError):
            SolverEngine().find_forced_moves(st)

    def test_vanilla_board_sound_moves(self) -> None:
        # Classic 5x5 Vanilla puzzle:
        mines = {
            (0, 0), (0, 1), (1, 1), (1, 3), (2, 3),
            (3, 2), (3, 4), (4, 4),
        }
        revealed = {(0, 2), (0, 3), (2, 0), (2, 1), (4, 0), (4, 1), (4, 2)}
        gs = _make_game_state([RuleId.V], 5, 5, len(mines), mines, revealed, set())
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        self.assertGreater(len(moves), 0)
        for mv in moves:
            if mv.action == Action.FLAG:
                self.assertIn((mv.row, mv.col), mines)
            else:
                self.assertNotIn((mv.row, mv.col), mines)

    def test_2g_shared_exit_merge_propagation_soundness(self) -> None:
        # Regression: {(0,4)} (size 1) and {(1,5),(1,6)} (size 2) share exit (0,5).
        # Growing {(0,4)} into (0,5) completes the size-4 group and MUST mark (0,6) SAFE,
        # never MINE (which previously happened due to stale component lists in step 4).
        st = SolverState(3, 7, total_mines=4)
        st.assign(0 * 7 + 3, SAFE)
        st.assign(1 * 7 + 4, SAFE)
        st.assign(2 * 7 + 5, SAFE)
        st.assign(2 * 7 + 6, SAFE)
        st.assign(0 * 7 + 4, MINE)
        st.assign(1 * 7 + 5, MINE)
        st.assign(1 * 7 + 6, MINE)

        cons = Group2GConstraint()
        while True:
            st.changed = False
            self.assertTrue(cons.propagate(st))
            if not st.changed:
                break

        self.assertEqual(st.vals[0 * 7 + 5], MINE)
        self.assertEqual(st.vals[0 * 7 + 6], SAFE)

    def test_2g_7x7_398_regression_does_not_falsely_reveal_mine(self) -> None:
        # Exact mid-game state from puzzle [2G]7x7-16-398 where (0,1) is a valid mine
        # in the S-tetromino branch {(0,4),(0,5),(1,5),(1,6)} + {(0,1),(0,2),(1,2),(2,2)}.
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(7)] for r in range(7)]
        cells[1][3] = Cell(1, 3, CellState.CLUE, clue_value=4)
        cells[1][4] = Cell(1, 4, CellState.HIDDEN_CLUE, raw_text="?")
        cells[2][4] = Cell(2, 4, CellState.CLUE, clue_value=1)
        cells[2][5] = Cell(2, 5, CellState.CLUE, clue_value=2)
        cells[2][6] = Cell(2, 6, CellState.CLUE, clue_value=2)
        cells[3][6] = Cell(3, 6, CellState.CLUE, clue_value=0)
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2G],
                total_mines=16,
                remaining_mines=16,
                remaining_cells=43,
            ),
            board=Board(rows=7, cols=7, cells=cells),
        )
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        move_map = {(m.row, m.col): m.action for m in moves}
        # (0, 1) can be either MINE or SAFE, so it must NOT be forced!
        self.assertNotIn((0, 1), move_map)
        self.assertNotIn((0, 3), move_map)
        self.assertNotIn((0, 4), move_map)
        # Exact forced moves on this position:
        self.assertEqual(
            move_map,
            {
                (2, 3): Action.REVEAL,
                (3, 3): Action.REVEAL,
                (3, 4): Action.REVEAL,
                (3, 5): Action.REVEAL,
                (4, 5): Action.REVEAL,
                (4, 6): Action.REVEAL,
                (0, 2): Action.FLAG,
                (0, 5): Action.FLAG,
                (1, 2): Action.FLAG,
                (1, 5): Action.FLAG,
                (1, 6): Action.FLAG,
                (2, 2): Action.FLAG,
            },
        )

    def test_2g_propagation_fuzz_soundness(self) -> None:
        rng = random.Random(12345)
        cons = Group2GConstraint()

        def gen_board(rows: int, cols: int, num_groups: int) -> set[tuple[int, int]] | None:
            for _ in range(100):
                mines: set[tuple[int, int]] = set()
                ok = True
                for _g in range(num_groups):
                    starts = [
                        (r, c)
                        for r in range(rows)
                        for c in range(cols)
                        if (r, c) not in mines
                        and all(
                            (r + dr, c + dc) not in mines
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        )
                    ]
                    if not starts:
                        ok = False
                        break
                    grp = {rng.choice(starts)}
                    while len(grp) < 4:
                        nbrs = [
                            (r + dr, c + dc)
                            for r, c in grp
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            if 0 <= r + dr < rows
                            and 0 <= c + dc < cols
                            and (r + dr, c + dc) not in grp
                            and (r + dr, c + dc) not in mines
                            and all(
                                (r + dr + ar, c + dc + ac) not in mines
                                for ar, ac in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            )
                        ]
                        if not nbrs:
                            ok = False
                            break
                        grp.add(rng.choice(nbrs))
                    if not ok:
                        break
                    mines |= grp
                if ok:
                    return mines
            return None

        for rows, cols, ng in [(5, 5, 2), (6, 6, 3), (7, 7, 4)]:
            for _ in range(25):
                mines = gen_board(rows, cols, ng)
                if mines is None:
                    continue
                target = [
                    MINE if (r, c) in mines else SAFE
                    for r in range(rows)
                    for c in range(cols)
                ]
                for _t in range(20):
                    st = SolverState(rows, cols, total_mines=len(mines))
                    frac = rng.uniform(0.15, 0.75)
                    for i in range(rows * cols):
                        if rng.random() < frac:
                            st.assign(i, target[i])
                    while True:
                        st.changed = False
                        self.assertTrue(cons.propagate(st))
                        if not st.changed:
                            break
                    for i in range(rows * cols):
                        if st.vals[i] != UNKNOWN:
                            self.assertEqual(st.vals[i], target[i])

    def test_unknown_cell_state_raises_error(self) -> None:
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        cells[2][2] = Cell(2, 2, CellState.UNKNOWN, raw_text="?")
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2G], total_mines=8, remaining_mines=8, remaining_cells=24),
            board=Board(rows=5, cols=5, cells=cells),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            SolverEngine().find_forced_moves(gs)

    def test_full_2g_playthrough_5x5_to_8x8(self) -> None:
        cases = [
            (
                "5x5-8",
                5,
                5,
                {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)},
                {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)},
            ),
            (
                "6x6-12",
                6,
                6,
                {
                    (0, 0), (0, 1), (1, 0), (1, 1),
                    (0, 4), (0, 5), (1, 4), (2, 4),
                    (4, 1), (4, 2), (5, 2), (5, 3),
                },
                {(0, 2), (2, 1), (2, 2), (3, 4), (3, 5), (5, 0), (5, 5)},
            ),
            (
                "7x7-16",
                7,
                7,
                {
                    (0, 0), (0, 1), (0, 2), (1, 1),
                    (0, 5), (1, 5), (2, 5), (2, 6),
                    (3, 0), (4, 0), (4, 1), (5, 1),
                    (4, 4), (4, 5), (5, 4), (5, 5),
                },
                {(0, 3), (1, 3), (2, 1), (2, 3), (3, 3), (3, 5), (6, 0), (6, 2), (6, 4), (6, 6)},
            ),
            (
                "8x8-20",
                8,
                8,
                {
                    (0, 0), (0, 1), (1, 0), (1, 1),
                    (0, 5), (0, 6), (1, 6), (1, 7),
                    (3, 2), (3, 3), (4, 2), (4, 3),
                    (4, 6), (5, 6), (6, 6), (6, 7),
                    (6, 0), (6, 1), (7, 1), (7, 2),
                },
                {
                    (0, 3), (1, 3), (2, 1), (2, 4), (2, 6),
                    (3, 0), (3, 5), (4, 0), (4, 4),
                    (5, 2), (5, 4), (6, 3), (6, 4), (7, 5), (7, 7),
                },
            ),
        ]
        for label, r, c, mines, init_rev in cases:
            with self.subTest(board=label):
                self.assertTrue(_check_2g_layout(r, c, mines))
                solved, elapsed = _play_to_completion(
                    [RuleId.R2G], r, c, mines, init_rev, node_limit=100_000
                )
                self.assertTrue(solved, f"{label} got stuck before completion")
                self.assertLess(elapsed, 2.0, f"{label} took {elapsed:.2f}s")

    def test_2g_8x8_single_move_performance(self) -> None:
        # Realistic sparse 8x8 with 20 mines: verify no unsafe guesses & bounded runtime
        mines = {
            (0, 0), (0, 1), (1, 0), (1, 1),
            (0, 5), (0, 6), (1, 6), (1, 7),
            (3, 2), (3, 3), (4, 2), (4, 3),
            (4, 6), (5, 6), (6, 6), (6, 7),
            (6, 0), (6, 1), (7, 1), (7, 2),
        }
        init_rev = {(2, 2), (2, 5), (5, 3), (5, 5)}
        gs = _make_game_state([RuleId.R2G], 8, 8, len(mines), mines, init_rev, set())
        t0 = time.monotonic()
        moves = SolverEngine(default_node_limit=20_000).find_forced_moves(gs, find_all=True)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 3.0)
        for mv in moves:
            if mv.action == Action.FLAG:
                self.assertIn((mv.row, mv.col), mines)
            else:
                self.assertNotIn((mv.row, mv.col), mines)

    def test_2g_shared_exit_merge_propagation_soundness(self) -> None:
        # Regression: {(0,4)} (size 1) and {(1,5),(1,6)} (size 2) share exit (0,5).
        # Growing {(0,4)} into (0,5) completes the size-4 group and MUST mark (0,6) SAFE,
        # never MINE (which previously happened due to stale component lists in step 4).
        st = SolverState(3, 7, total_mines=4)
        st.assign(0 * 7 + 3, SAFE)
        st.assign(1 * 7 + 4, SAFE)
        st.assign(2 * 7 + 5, SAFE)
        st.assign(2 * 7 + 6, SAFE)
        st.assign(0 * 7 + 4, MINE)
        st.assign(1 * 7 + 5, MINE)
        st.assign(1 * 7 + 6, MINE)

        cons = Group2GConstraint()
        while True:
            st.changed = False
            self.assertTrue(cons.propagate(st))
            if not st.changed:
                break

        self.assertEqual(st.vals[0 * 7 + 5], MINE)
        self.assertEqual(st.vals[0 * 7 + 6], SAFE)

    def test_2g_7x7_398_regression_does_not_falsely_reveal_mine(self) -> None:
        # Exact mid-game state from puzzle [2G]7x7-16-398 where (0,1) is a valid mine
        # in the S-tetromino branch {(0,4),(0,5),(1,5),(1,6)} + {(0,1),(0,2),(1,2),(2,2)}.
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(7)] for r in range(7)]
        cells[1][3] = Cell(1, 3, CellState.CLUE, clue_value=4)
        cells[1][4] = Cell(1, 4, CellState.HIDDEN_CLUE, raw_text="?")
        cells[2][4] = Cell(2, 4, CellState.CLUE, clue_value=1)
        cells[2][5] = Cell(2, 5, CellState.CLUE, clue_value=2)
        cells[2][6] = Cell(2, 6, CellState.CLUE, clue_value=2)
        cells[3][6] = Cell(3, 6, CellState.CLUE, clue_value=0)
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2G],
                total_mines=16,
                remaining_mines=16,
                remaining_cells=43,
            ),
            board=Board(rows=7, cols=7, cells=cells),
        )
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        move_map = {(m.row, m.col): m.action for m in moves}
        # (0, 1) can be either MINE or SAFE, so it must NOT be forced!
        self.assertNotIn((0, 1), move_map)
        self.assertNotIn((0, 3), move_map)
        self.assertNotIn((0, 4), move_map)
        # Exact forced moves on this position:
        self.assertEqual(
            move_map,
            {
                (2, 3): Action.REVEAL,
                (3, 3): Action.REVEAL,
                (3, 4): Action.REVEAL,
                (3, 5): Action.REVEAL,
                (4, 5): Action.REVEAL,
                (4, 6): Action.REVEAL,
                (0, 2): Action.FLAG,
                (0, 5): Action.FLAG,
                (1, 2): Action.FLAG,
                (1, 5): Action.FLAG,
                (1, 6): Action.FLAG,
                (2, 2): Action.FLAG,
            },
        )

    def test_2g_propagation_fuzz_soundness(self) -> None:
        rng = random.Random(12345)
        cons = Group2GConstraint()

        def gen_board(rows: int, cols: int, num_groups: int) -> set[tuple[int, int]] | None:
            for _ in range(100):
                mines: set[tuple[int, int]] = set()
                ok = True
                for _g in range(num_groups):
                    starts = [
                        (r, c)
                        for r in range(rows)
                        for c in range(cols)
                        if (r, c) not in mines
                        and all(
                            (r + dr, c + dc) not in mines
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        )
                    ]
                    if not starts:
                        ok = False
                        break
                    grp = {rng.choice(starts)}
                    while len(grp) < 4:
                        nbrs = [
                            (r + dr, c + dc)
                            for r, c in grp
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            if 0 <= r + dr < rows
                            and 0 <= c + dc < cols
                            and (r + dr, c + dc) not in grp
                            and (r + dr, c + dc) not in mines
                            and all(
                                (r + dr + ar, c + dc + ac) not in mines
                                for ar, ac in ((-1, 0), (1, 0), (0, -1), (0, 1))
                            )
                        ]
                        if not nbrs:
                            ok = False
                            break
                        grp.add(rng.choice(nbrs))
                    if not ok:
                        break
                    mines |= grp
                if ok:
                    return mines
            return None

        for rows, cols, ng in [(5, 5, 2), (6, 6, 3), (7, 7, 4)]:
            for _ in range(25):
                mines = gen_board(rows, cols, ng)
                if mines is None:
                    continue
                target = [
                    MINE if (r, c) in mines else SAFE
                    for r in range(rows)
                    for c in range(cols)
                ]
                for _t in range(20):
                    st = SolverState(rows, cols, total_mines=len(mines))
                    frac = rng.uniform(0.15, 0.75)
                    for i in range(rows * cols):
                        if rng.random() < frac:
                            st.assign(i, target[i])
                    while True:
                        st.changed = False
                        self.assertTrue(cons.propagate(st))
                        if not st.changed:
                            break
                    for i in range(rows * cols):
                        if st.vals[i] != UNKNOWN:
                            self.assertEqual(st.vals[i], target[i])

    def test_unknown_cell_state_raises_error(self) -> None:
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        cells[2][2] = Cell(2, 2, CellState.UNKNOWN, raw_text="?")
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2G], total_mines=8, remaining_mines=8, remaining_cells=24),
            board=Board(rows=5, cols=5, cells=cells),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            SolverEngine().find_forced_moves(gs)


if __name__ == "__main__":
    unittest.main()
