"""Comprehensive tests, rule-illustration checks, and propagation fuzzing for Phase 2 rules."""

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
    RuleId,
)
from mv2_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
    UnsupportedRuleError,
)
from mv2_solver.solver.engine import SolverEngine
from mv2_solver.solver.rules import build_constraints
from mv2_solver.solver.rules.cross_2x import Cross2XConstraint
from mv2_solver.solver.rules.deviation_2d import Deviation2DConstraint
from mv2_solver.solver.rules.flowers_2f import Flowers2FConstraint
from mv2_solver.solver.rules.group_2g import Group2GConstraint
from mv2_solver.solver.rules.horizontal_2h import Horizontal2HConstraint
from mv2_solver.solver.rules.modulo_2m import Modulo2MConstraint
from mv2_solver.solver.rules.segment_2s import Segment2SConstraint
from mv2_solver.solver.rules.triplet_2t import Triplet2TConstraint
from mv2_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


def _make_state_from_mines(
    rules: list[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    revealed: set[tuple[int, int]],
    flagged: set[tuple[int, int]] | None = None,
    colored_parity: int | None = None,
) -> GameState:
    flagged_set = flagged or set()
    has_coloring = (
        colored_parity is not None
        or RuleId.R2F in rules
        or RuleId.R2X in rules
    )
    parity = 1 if colored_parity is None else colored_parity

    def is_colored(r: int, c: int) -> bool:
        return has_coloring and ((r + c) % 2 == parity)

    cells: list[list[Cell]] = []
    for r in range(rows):
        row_cells: list[Cell] = []
        for c in range(cols):
            col_flag = is_colored(r, c)
            if (r, c) in flagged_set:
                row_cells.append(Cell(r, c, CellState.FLAG, colored=col_flag))
            elif (r, c) in revealed:
                if RuleId.R2D in rules:
                    val = sum(
                        1
                        for rr in range(r - 2, r + 1)
                        for cc in range(c - 1, c + 2)
                        if 0 <= rr < rows and 0 <= cc < cols and (rr, cc) in mines
                    )
                    row_cells.append(Cell(r, c, CellState.CLUE, clue_value=val, colored=col_flag))
                elif RuleId.R2M in rules:
                    cnt = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and (r + dr, c + dc) in mines
                    )
                    row_cells.append(Cell(r, c, CellState.CLUE, clue_value=cnt % 3, colored=col_flag))
                elif RuleId.R2X in rules:
                    cm = 0
                    um = 0
                    for dr in (-1, 0, 1):
                        for dc in (-1, 0, 1):
                            if dr == 0 and dc == 0:
                                continue
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) in mines:
                                if is_colored(nr, nc):
                                    cm += 1
                                else:
                                    um += 1
                    pair = (min(cm, um), max(cm, um))
                    row_cells.append(
                        Cell(r, c, CellState.CLUE, clue_pair=pair, raw_text=f"{pair[0]}{pair[1]}", colored=col_flag)
                    )
                else:
                    cnt = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and (r + dr, c + dc) in mines
                    )
                    row_cells.append(Cell(r, c, CellState.CLUE, clue_value=cnt, colored=col_flag))
            else:
                row_cells.append(Cell(r, c, CellState.UNREVEALED, colored=col_flag))
        cells.append(row_cells)

    unrev = rows * cols - len(revealed) - len(flagged_set)
    hud = HudInfo(
        rules=rules,
        has_coloring=has_coloring,
        total_mines=len(mines),
        remaining_mines=len(mines) - len(flagged_set),
        remaining_cells=unrev,
    )
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=hud,
        board=Board(rows=rows, cols=cols, cells=cells, is_checkerboard=has_coloring),
    )


def _full_state(rows: int, cols: int, mines: set[tuple[int, int]]) -> SolverState:
    st = SolverState(rows, cols, total_mines=len(mines))
    for r in range(rows):
        for c in range(cols):
            st.assign(r * cols + c, MINE if (r, c) in mines else SAFE)
    return st


def _fuzz_constraint_soundness(
    tc: unittest.TestCase,
    cons: RuleConstraint,
    rows: int,
    cols: int,
    valid_mines_list: list[set[tuple[int, int]]],
    rng: random.Random,
    trials_per_board: int = 20,
) -> None:
    for mines in valid_mines_list:
        full = _full_state(rows, cols, mines)
        tc.assertTrue(cons.check_complete(full), f"{cons.__class__.__name__} rejected valid board {mines}")
        target = [MINE if (r, c) in mines else SAFE for r in range(rows) for c in range(cols)]
        for _ in range(trials_per_board):
            st = SolverState(rows, cols, total_mines=len(mines))
            frac = rng.uniform(0.15, 0.75)
            for i in range(rows * cols):
                if rng.random() < frac:
                    st.assign(i, target[i])
            while True:
                st.changed = False
                tc.assertTrue(
                    cons.propagate(st),
                    f"{cons.__class__.__name__} falsely returned False on valid partial state",
                )
                if not st.changed:
                    break
            for i in range(rows * cols):
                if st.vals[i] != UNKNOWN:
                    tc.assertEqual(
                        st.vals[i],
                        target[i],
                        f"{cons.__class__.__name__} deduced wrong value at idx={i} (got {st.vals[i]}, expected {target[i]})",
                    )


def _play_to_completion(
    rules: list[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    initial_revealed: set[tuple[int, int]],
    node_limit: int = 100_000,
) -> tuple[bool, float]:
    solver = SolverEngine(default_node_limit=node_limit)
    revealed = set(initial_revealed)
    flagged: set[tuple[int, int]] = set()
    t0 = time.monotonic()

    while len(revealed) + len(flagged) < rows * cols:
        gs = _make_state_from_mines(rules, rows, cols, mines, revealed, flagged)
        moves = solver.find_forced_moves(gs, find_all=True)
        if not moves:
            return False, time.monotonic() - t0
        for mv in moves:
            pos = (mv.row, mv.col)
            if mv.action == Action.REVEAL:
                if pos in mines:
                    raise AssertionError(f"SOUNDNESS BUG ({rules}): revealed mine at {pos}!")
                revealed.add(pos)
            elif mv.action == Action.FLAG:
                if pos not in mines:
                    raise AssertionError(f"SOUNDNESS BUG ({rules}): flagged safe cell at {pos}!")
                flagged.add(pos)
    return True, time.monotonic() - t0


class TestPhase2RuleIllustrations(unittest.TestCase):
    def test_2h_rule_png(self) -> None:
        cons = Horizontal2HConstraint(5, 5)
        invalid_left = {(0, 1), (0, 4), (1, 3), (1, 4), (2, 0), (2, 1), (2, 2), (3, 2), (4, 3), (4, 4)}
        valid_right = {(1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)}
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_left)))
        self.assertTrue(cons.check_complete(_full_state(5, 5, valid_right)))

    def test_2t_rule_png(self) -> None:
        cons = Triplet2TConstraint(5, 5)
        # Left example: 3 non-mines vertically in col 3 rows 0,1,2 -> invalid
        invalid_left = {(0, 2), (1, 1), (1, 2), (2, 0), (2, 1), (2, 4), (3, 0), (3, 3), (4, 2), (4, 4)}
        # Center example: 3 mines horizontally in row 1 cols 1,2,3 -> invalid
        invalid_mid = {(0, 2), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (2, 4), (3, 0), (3, 3), (4, 2), (4, 4)}
        # Right example: valid
        valid_right = {(0, 2), (1, 2), (1, 3), (2, 0), (2, 1), (2, 4), (3, 0), (3, 3), (4, 2), (4, 4)}
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_left)))
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_mid)))
        self.assertTrue(cons.check_complete(_full_state(5, 5, valid_right)))

    def test_2s_rule_png(self) -> None:
        cons = Segment2SConstraint(5, 5)
        # Left: row 0 and row 3 split -> invalid
        invalid_left = {(0, 0), (0, 3), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0), (3, 2), (3, 4), (4, 4)}
        # Center: row 0 empty -> invalid
        invalid_mid = {(1, 0), (1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (3, 4), (4, 0), (4, 2), (4, 3)}
        # Right: valid
        valid_right = {(0, 3), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (3, 4), (4, 1), (4, 2), (4, 3)}
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_left)))
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_mid)))
        self.assertTrue(cons.check_complete(_full_state(5, 5, valid_right)))

    def test_2f_rule_png(self) -> None:
        colored = [r * 5 + c for r in range(5) for c in range(5) if (r + c) % 2 == 1]
        cons = Flowers2FConstraint(colored)
        # Left example in 2f-rule.png: valid
        valid_left = {(0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 3), (2, 4), (3, 4), (4, 1), (4, 2)}
        # Center example: colored mine (3,0) has 2 ortho neighbors (2,0) & (4,0) -> invalid
        invalid_mid = {(0, 2), (1, 2), (1, 4), (2, 0), (2, 2), (2, 4), (3, 0), (3, 1), (3, 4), (4, 0)}
        # Right example: colored mine (0,3) has 0 ortho neighbors -> invalid
        invalid_right = {(0, 0), (0, 3), (1, 2), (2, 1), (2, 2), (3, 0), (3, 3), (4, 0), (4, 2), (4, 3)}
        self.assertTrue(cons.check_complete(_full_state(5, 5, valid_left)))
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_mid)))
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_right)))

    def test_2d_rule_png(self) -> None:
        # Right 5x5 example in 2d-rule.png
        mines = {(0, 0), (0, 2), (1, 2), (1, 4), (2, 3), (3, 1), (3, 3), (4, 0), (4, 2), (4, 4)}
        gs = _make_state_from_mines([RuleId.R2D], 5, 5, mines, {(0, 4), (2, 2), (4, 1), (4, 3)})
        # Spot-check values from 2d-rule.png
        self.assertEqual(gs.board.cell(0, 4).clue_value, 0)
        self.assertEqual(gs.board.cell(2, 2).clue_value, 3)
        self.assertEqual(gs.board.cell(4, 1).clue_value, 3)
        self.assertEqual(gs.board.cell(4, 3).clue_value, 4)
        cons = Deviation2DConstraint(5, 5, [(r * 5 + c, gs.board.cell(r, c).clue_value) for r, c in [(0, 4), (2, 2), (4, 1), (4, 3)]])
        self.assertTrue(cons.check_complete(_full_state(5, 5, mines)))

    def test_2m_rule_png(self) -> None:
        # Right 5x5 example in 2m-rule.png
        mines = {(0, 3), (1, 2), (1, 3), (2, 2), (2, 4), (3, 0), (3, 1), (3, 2), (3, 4), (4, 1)}
        clues = [(0, 0, 0), (0, 1, 1), (0, 2, 0), (0, 4, 2), (2, 0, 2), (2, 1, 2), (2, 3, 0), (4, 4, 1)]
        cons = Modulo2MConstraint([(r * 5 + c, v) for r, c, v in clues])
        self.assertTrue(cons.check_complete(_full_state(5, 5, mines)))

    def test_2x_rule_png(self) -> None:
        # Right 5x5 example in 2x-rule.png: (0,0) is colored!
        mines = {(0, 3), (1, 2), (1, 3), (2, 4), (3, 0), (3, 1), (3, 2), (3, 4), (4, 1), (4, 2)}
        gs = _make_state_from_mines([RuleId.R2X], 5, 5, mines, {(0, 0), (0, 2), (2, 1), (2, 2), (4, 4)}, colored_parity=0)
        self.assertEqual(gs.board.cell(0, 0).clue_pair, (0, 0))
        self.assertEqual(gs.board.cell(0, 2).clue_pair, (1, 2))
        self.assertEqual(gs.board.cell(2, 1).clue_pair, (1, 3))
        self.assertEqual(gs.board.cell(2, 2).clue_pair, (2, 2))
        self.assertEqual(gs.board.cell(4, 4).clue_pair, (0, 1))
        cons = Cross2XConstraint(gs)
        self.assertTrue(cons.check_complete(_full_state(5, 5, mines)))


class TestPhase2Screenshots(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = ScreenReader()
        self.solver = SolverEngine(default_node_limit=100_000)

    def test_active_phase2_screenshots_satisfiable_and_sound(self) -> None:
        for fname in ["2h-board.png", "2s-board.png", "2f-board.png", "2d-board.png", "2m-board.png", "2x-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertIsNotNone(st.board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                moves = self.solver.find_forced_moves(st, find_all=True)
                # Verify every returned move is actually UNSAT under opposite assumption
                state, cons = self.solver._init_state(st)
                for mv in moves:
                    alt = SAFE if mv.action == Action.FLAG else MINE
                    w, to = self.solver.solve_feasibility(
                        state, cons, assumptions=[(mv.row * st.board.cols + mv.col, alt)]
                    )
                    self.assertFalse(to)
                    self.assertIsNone(w, f"{fname}: move {mv} had counterexample witness!")

    def test_solved_2t_and_plus_board2_satisfy_all_constraints_and_resolve(self) -> None:
        for fname in ["2t-board.png", "plus-board2.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertIsNotNone(st.board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                # 0/0 remaining -> no forced moves
                self.assertEqual(self.solver.find_forced_moves(st, find_all=True), [])
                # Verify complete solution satisfies every active constraint
                state, cons = self.solver._init_state(st)
                self.assertTrue(all(c.check_complete(state) for c in cons))

                # Hide 8 cells from the solved board and verify solver re-solves cleanly!
                rng = random.Random(77)
                hidden_mines: set[tuple[int, int]] = set()
                hidden_safes: set[tuple[int, int]] = set()
                cells_clone = [
                    [
                        Cell(
                            c.row, c.col, c.state,
                            clue_value=c.clue_value,
                            raw_text=c.raw_text,
                            colored=c.colored,
                            dimmed=c.dimmed,
                            clue_pair=c.clue_pair,
                        )
                        for c in row
                    ]
                    for row in st.board.cells
                ]
                coords = [(r, c) for r in range(st.board.rows) for c in range(st.board.cols)]
                rng.shuffle(coords)
                for r, c in coords[:8]:
                    if cells_clone[r][c].state == CellState.FLAG:
                        hidden_mines.add((r, c))
                    else:
                        hidden_safes.add((r, c))
                    cells_clone[r][c] = Cell(r, c, CellState.UNREVEALED, colored=cells_clone[r][c].colored)
                partial = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=st.hud.rules,
                        has_coloring=st.hud.has_coloring,
                        total_mines=st.hud.total_mines,
                        remaining_mines=len(hidden_mines),
                        remaining_cells=8,
                    ),
                    board=Board(
                        rows=st.board.rows,
                        cols=st.board.cols,
                        cells=cells_clone,
                        is_checkerboard=st.board.is_checkerboard,
                    ),
                )
                moves = self.solver.find_forced_moves(partial, find_all=True)
                for mv in moves:
                    if mv.action == Action.FLAG:
                        self.assertIn((mv.row, mv.col), hidden_mines)
                    else:
                        self.assertIn((mv.row, mv.col), hidden_safes)


class TestPhase2FuzzSoundness(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = random.Random(2026)

    def test_fuzz_2h_soundness(self) -> None:
        for rows, cols in [(5, 5), (6, 6), (7, 7)]:
            boards: list[set[tuple[int, int]]] = []
            for _ in range(25):
                mines: set[tuple[int, int]] = set()
                for _p in range((rows * cols) // 6):
                    r = self.rng.randrange(rows)
                    c = self.rng.randrange(cols - 1)
                    mines.add((r, c))
                    mines.add((r, c + 1))
                boards.append(mines)
            _fuzz_constraint_soundness(self, Horizontal2HConstraint(rows, cols), rows, cols, boards, self.rng)

    def test_fuzz_2t_soundness(self) -> None:
        # Use valid 2T patterns derived from rule example + random reflections/shifts
        base = {(0, 2), (1, 2), (1, 3), (2, 0), (2, 1), (2, 4), (3, 0), (3, 3), (4, 2), (4, 4)}
        boards = [
            base,
            {(r, 4 - c) for r, c in base},
            {(4 - r, c) for r, c in base},
            {(c, r) for r, c in base},
            {(r, c) for r in range(5) for c in range(5) if (r, c) not in base},
        ]
        # Also generate random 6x6 valid 2T boards via solver
        solver = SolverEngine(default_node_limit=50_000)
        for _ in range(6):
            gs = _make_state_from_mines([RuleId.R2T], 6, 6, set(), set())
            gs.hud.total_mines = 18
            st, cons = solver._init_state(gs)
            # seed 2 random cells to diversify
            for _s in range(2):
                st.assign(self.rng.randrange(36), self.rng.choice([MINE, SAFE]))
            w, to = solver.solve_feasibility(st, cons)
            if w and not to:
                boards6 = [{divmod(i, 6) for i, v in enumerate(w) if v == MINE}]
                _fuzz_constraint_soundness(self, Triplet2TConstraint(6, 6), 6, 6, boards6, self.rng)
        _fuzz_constraint_soundness(self, Triplet2TConstraint(5, 5), 5, 5, boards, self.rng)

    def test_fuzz_2s_soundness(self) -> None:
        for rows, cols in [(5, 5), (6, 6), (7, 7)]:
            boards: list[set[tuple[int, int]]] = []
            for _ in range(25):
                mines: set[tuple[int, int]] = set()
                for r in range(rows):
                    lo = self.rng.randrange(cols)
                    hi = self.rng.randrange(lo, cols)
                    for c in range(lo, hi + 1):
                        mines.add((r, c))
                boards.append(mines)
            _fuzz_constraint_soundness(self, Segment2SConstraint(rows, cols), rows, cols, boards, self.rng)

    def test_fuzz_2f_soundness(self) -> None:
        for rows, cols in [(5, 5), (6, 6), (7, 7)]:
            colored = [r * cols + c for r in range(rows) for c in range(cols) if (r + c) % 2 == 1]
            boards: list[set[tuple[int, int]]] = []
            for _ in range(25):
                mines: set[tuple[int, int]] = set()
                c_coords = [(r, c) for r in range(rows) for c in range(cols) if (r + c) % 2 == 1]
                self.rng.shuffle(c_coords)
                for r, c in c_coords[: rows]:
                    nbs = [
                        (r + dr, c + dc)
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < rows and 0 <= c + dc < cols
                    ]
                    pick = self.rng.choice(nbs)
                    # Add only if it keeps all existing colored mines at count <= 1
                    test = mines | {(r, c), pick}
                    if Flowers2FConstraint(colored).check_complete(_full_state(rows, cols, test)):
                        mines = test
                boards.append(mines)
            _fuzz_constraint_soundness(self, Flowers2FConstraint(colored), rows, cols, boards, self.rng)

    def test_fuzz_2d_2m_2x_soundness(self) -> None:
        for rows, cols in [(5, 5), (6, 6), (7, 7)]:
            for _ in range(15):
                mines = {
                    (r, c)
                    for r in range(rows)
                    for c in range(cols)
                    if self.rng.random() < 0.35
                }
                rev = {
                    (r, c)
                    for r in range(rows)
                    for c in range(cols)
                    if (r, c) not in mines and self.rng.random() < 0.45
                }
                # 2D
                gs_d = _make_state_from_mines([RuleId.R2D], rows, cols, mines, rev)
                c_d = Deviation2DConstraint(
                    rows,
                    cols,
                    [(r * cols + c, gs_d.board.cell(r, c).clue_value) for r, c in rev],
                )
                _fuzz_constraint_soundness(self, c_d, rows, cols, [mines], self.rng, trials_per_board=10)
                # 2M
                gs_m = _make_state_from_mines([RuleId.R2M], rows, cols, mines, rev)
                c_m = Modulo2MConstraint(
                    [(r * cols + c, gs_m.board.cell(r, c).clue_value) for r, c in rev]
                )
                _fuzz_constraint_soundness(self, c_m, rows, cols, [mines], self.rng, trials_per_board=10)
                # 2X
                gs_x = _make_state_from_mines([RuleId.R2X], rows, cols, mines, rev)
                c_x = Cross2XConstraint(gs_x)
                _fuzz_constraint_soundness(self, c_x, rows, cols, [mines], self.rng, trials_per_board=10)


class TestPhase2PlaythroughsAndGuards(unittest.TestCase):
    def test_playthroughs_single_and_multi_rule(self) -> None:
        cases = [
            (
                "2H-5x5",
                [RuleId.R2H],
                5, 5,
                {(1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)},
                {(0, 0), (0, 2), (0, 4), (3, 0), (3, 2), (3, 4)},
            ),
            (
                "2T-5x5",
                [RuleId.R2T],
                5, 5,
                {(0, 2), (1, 2), (1, 3), (2, 0), (2, 1), (2, 4), (3, 0), (3, 3), (4, 2), (4, 4)},
                {(0, 0), (0, 3), (1, 0), (1, 4), (2, 2), (2, 3), (3, 1), (3, 4), (4, 0), (4, 3)},
            ),
            (
                "2S-5x5",
                [RuleId.R2S],
                5, 5,
                {(0, 3), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (3, 4), (4, 1), (4, 2), (4, 3)},
                {(0, 1), (0, 2), (0, 4), (2, 3), (3, 1), (3, 3), (4, 0), (4, 4)},
            ),
            (
                "2F-5x5",
                [RuleId.R2F],
                5, 5,
                {(0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 3), (2, 4), (3, 4), (4, 1), (4, 2)},
                {(0, 3), (2, 0), (2, 2), (3, 1), (3, 2), (4, 0), (4, 4)},
            ),
            (
                "2D-5x5",
                [RuleId.R2D],
                5, 5,
                {(0, 0), (0, 2), (1, 2), (1, 4), (2, 3), (3, 1), (3, 3), (4, 0), (4, 2), (4, 4)},
                {(0, 4), (1, 0), (1, 3), (2, 0), (2, 2), (2, 4), (3, 0), (3, 2), (3, 4), (4, 1), (4, 3)},
            ),
            (
                "2M-5x5",
                [RuleId.R2M],
                5, 5,
                {(0, 3), (1, 2), (1, 3), (2, 2), (2, 4), (3, 0), (3, 1), (3, 2), (3, 4), (4, 1)},
                {(0, 0), (0, 1), (0, 2), (0, 4), (1, 0), (1, 1), (1, 4), (2, 0), (2, 1), (2, 3), (4, 0), (4, 2), (4, 3), (4, 4)},
            ),
            (
                "2G+2X-6x6",
                [RuleId.R2G, RuleId.R2X],
                6, 6,
                {
                    (0, 1), (1, 1), (2, 1), (2, 2),
                    (0, 5), (1, 4), (1, 5), (2, 4),
                    (5, 0), (5, 1), (5, 2), (5, 3),
                },
                {(0, 0), (0, 3), (1, 2), (1, 3), (2, 0), (2, 3), (3, 0), (3, 1), (3, 2), (3, 3), (3, 5), (4, 1), (4, 3), (4, 5), (5, 4), (5, 5)},
            ),
            (
                "2H+2M-5x5",
                [RuleId.R2H, RuleId.R2M],
                5, 5,
                {(1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)},
                {(0, 0), (0, 2), (0, 4), (1, 0), (2, 4), (3, 0), (3, 2), (3, 4)},
            ),
            (
                "2F+2X-5x5",
                [RuleId.R2F, RuleId.R2X],
                5, 5,
                {(0, 1), (1, 0), (1, 1), (1, 2), (2, 1), (2, 3), (2, 4), (3, 4), (4, 1), (4, 2)},
                {(0, 0), (0, 2), (0, 3), (2, 0), (2, 2), (3, 0), (3, 2), (4, 0), (4, 3), (4, 4)},
            ),
            (
                "2S+2D-5x5",
                [RuleId.R2S, RuleId.R2D],
                5, 5,
                {(0, 3), (1, 1), (1, 2), (1, 3), (2, 0), (2, 1), (3, 4), (4, 1), (4, 2), (4, 3)},
                {(0, 0), (0, 2), (1, 4), (2, 2), (2, 4), (3, 1), (3, 2), (4, 0), (4, 4)},
            ),
            (
                "2T+2H-5x5",
                [RuleId.R2T, RuleId.R2H],
                5, 5,
                {(0, 1), (0, 2), (1, 2), (1, 3), (2, 0), (2, 1), (2, 3), (2, 4), (3, 1), (3, 2), (4, 2), (4, 3)},
                {(0, 0), (0, 3), (0, 4), (1, 0), (2, 2), (3, 4), (4, 0)},
            ),
        ]
        for label, rules, r, c, mines, init_rev in cases:
            with self.subTest(case=label):
                solved, elapsed = _play_to_completion(rules, r, c, mines, init_rev)
                self.assertTrue(solved, f"{label} got stuck before completion")
                self.assertLess(elapsed, 2.0, f"{label} took {elapsed:.2f}s")

    def test_guards_and_error_handling(self) -> None:
        # Genuinely conflicting dual clue rules (e.g. [2A][2X]) must raise UnsupportedRuleError
        gs_dual = _make_state_from_mines([RuleId.R2A, RuleId.R2X], 5, 5, set(), set())
        with self.assertRaises(UnsupportedRuleError):
            build_constraints(gs_dual)

        # Malformed 2X clue missing clue_pair must raise UnsatisfiableBoardError
        cells_x = [[Cell(r, c, CellState.UNREVEALED, colored=(r + c) % 2 == 1) for c in range(5)] for r in range(5)]
        cells_x[2][2] = Cell(2, 2, CellState.CLUE, clue_value=3, clue_pair=None)
        gs_x = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2X], has_coloring=True, total_mines=10),
            board=Board(5, 5, cells_x, is_checkerboard=True),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            build_constraints(gs_x)

        # Out-of-range 2M clue must raise UnsatisfiableBoardError
        cells_m = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        cells_m[2][2] = Cell(2, 2, CellState.CLUE, clue_value=5)
        gs_m = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2M], total_mines=10),
            board=Board(5, 5, cells_m),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            build_constraints(gs_m)


if __name__ == "__main__":
    unittest.main()
