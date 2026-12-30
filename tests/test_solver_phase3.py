"""Comprehensive tests, rule-illustration checks, and fuzzing for Phase 3 rules (2A, 2B, 2C, 2P)."""

from __future__ import annotations

import random
import time
import unittest
from pathlib import Path

from PIL import Image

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
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
    UnsupportedRuleError,
)
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules import build_constraints
from mv_solver.solver.rules.area_2a import Area2AConstraint
from mv_solver.solver.rules.bridge_2b import Bridge2BConstraint
from mv_solver.solver.rules.connected_2c import Connected2CConstraint
from mv_solver.solver.rules.product_2p import Product2PConstraint
from mv_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


def _full_state(rows: int, cols: int, mines: set[tuple[int, int]]) -> SolverState:
    st = SolverState(rows, cols, total_mines=len(mines))
    for r in range(rows):
        for c in range(cols):
            st.assign(r * cols + c, MINE if (r, c) in mines else SAFE)
    return st


def _compute_area_clue(rows: int, cols: int, mines: set[tuple[int, int]], r: int, c: int) -> int:
    # Build 4-connected mine components
    vis: set[tuple[int, int]] = set()
    comps: dict[tuple[int, int], int] = {}
    sizes: list[int] = []
    for mr, mc in mines:
        if (mr, mc) in vis:
            continue
        cid = len(sizes)
        stack = [(mr, mc)]
        vis.add((mr, mc))
        sz = 0
        while stack:
            cr, cc = stack.pop()
            comps[(cr, cc)] = cid
            sz += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = cr + dr, cc + dc
                if (nr, nc) in mines and (nr, nc) not in vis:
                    vis.add((nr, nc))
                    stack.append((nr, nc))
        sizes.append(sz)
    adj = set()
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if (nr, nc) in comps:
            adj.add(comps[(nr, nc)])
    return sum(sizes[cid] for cid in adj)


def _compute_product_sq(mines: set[tuple[int, int]], r: int, c: int) -> int:
    dists = sorted((mr - r) ** 2 + (mc - c) ** 2 for mr, mc in mines)
    return dists[0] * dists[1]


def _make_state(
    rules: list[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    revealed: set[tuple[int, int]],
    flagged: set[tuple[int, int]] | None = None,
) -> GameState:
    flg = flagged or set()
    has_coloring = RuleId.R2F in rules or RuleId.R2X in rules
    cells: list[list[Cell]] = []
    for r in range(rows):
        row_cells: list[Cell] = []
        for c in range(cols):
            col_flag = has_coloring and ((r + c) % 2 == 1)
            if (r, c) in flg:
                row_cells.append(Cell(r, c, CellState.FLAG, colored=col_flag))
            elif (r, c) in revealed:
                if RuleId.R2A in rules:
                    val = _compute_area_clue(rows, cols, mines, r, c)
                    row_cells.append(Cell(r, c, CellState.CLUE, clue_value=val, colored=col_flag))
                elif RuleId.R2P in rules:
                    psq = _compute_product_sq(mines, r, c)
                    row_cells.append(Cell(r, c, CellState.CLUE, product_sq=psq, raw_text=str(psq), colored=col_flag))
                elif RuleId.R2D in rules:
                    val = sum(
                        1
                        for rr in range(r - 2, r + 1)
                        for cc in range(c - 1, c + 2)
                        if 0 <= rr < rows and 0 <= cc < cols and (rr, cc) in mines
                    )
                    row_cells.append(Cell(r, c, CellState.CLUE, clue_value=val, colored=col_flag))
                elif RuleId.R2X in rules:
                    cm = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols and (r + dr, c + dc) in mines and ((r + dr + c + dc) % 2 == 1)
                    )
                    um = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols and (r + dr, c + dc) in mines and ((r + dr + c + dc) % 2 == 0)
                    )
                    pair = (min(cm, um), max(cm, um))
                    row_cells.append(Cell(r, c, CellState.CLUE, clue_pair=pair, raw_text=f"{pair[0]}{pair[1]}", colored=col_flag))
                else:
                    val = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and (r + dr, c + dc) in mines
                    )
                    row_cells.append(Cell(r, c, CellState.CLUE, clue_value=val, colored=col_flag))
            else:
                row_cells.append(Cell(r, c, CellState.UNREVEALED, colored=col_flag))
        cells.append(row_cells)
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=HudInfo(
            rules=rules,
            has_coloring=has_coloring,
            total_mines=len(mines),
            remaining_mines=len(mines) - len(flg),
            remaining_cells=rows * cols - len(revealed) - len(flg),
        ),
        board=Board(rows, cols, cells, is_checkerboard=has_coloring),
    )


def _fuzz_soundness(
    tc: unittest.TestCase,
    cons: RuleConstraint,
    rows: int,
    cols: int,
    boards: list[set[tuple[int, int]]],
    rng: random.Random,
    trials: int = 20,
) -> None:
    for mines in boards:
        tc.assertTrue(cons.check_complete(_full_state(rows, cols, mines)))
        target = [MINE if (r, c) in mines else SAFE for r in range(rows) for c in range(cols)]
        for _ in range(trials):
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
                        f"{cons.__class__.__name__} wrong value at idx={i} (got {st.vals[i]}, expected {target[i]})",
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
        gs = _make_state(rules, rows, cols, mines, revealed, flagged)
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


class TestPhase3RuleIllustrations(unittest.TestCase):
    def test_2a_rule_png(self) -> None:
        # Right 5x5 grid in 2a-rule.png
        mines = {(0, 0), (0, 1), (0, 4), (1, 2), (2, 3), (3, 1), (3, 3), (4, 1), (4, 2), (4, 4)}
        expected = {
            (0, 2): 3, (0, 3): 1,
            (1, 0): 2, (1, 1): 3, (1, 3): 3, (1, 4): 1,
            (2, 0): 0, (2, 1): 3, (2, 2): 3, (2, 4): 2,
            (3, 0): 3, (3, 2): 5, (3, 4): 3,
            (4, 0): 3, (4, 3): 6,
        }
        for (r, c), v in expected.items():
            self.assertEqual(_compute_area_clue(5, 5, mines, r, c), v, f"at ({r},{c})")
        cons = Area2AConstraint([(r * 5 + c, v) for (r, c), v in expected.items()])
        self.assertTrue(cons.check_complete(_full_state(5, 5, mines)))

    def test_2b_rule_png(self) -> None:
        cons = Bridge2BConstraint(5, 5, total_mines=10)
        # Left valid example in 2b-rule.png
        valid_left = {(0, 0), (1, 1), (1, 2), (1, 4), (2, 3), (3, 0), (4, 1), (4, 2), (4, 3), (4, 4)}
        # Center valid example in 2b-rule.png
        valid_mid = {(0, 0), (1, 1), (2, 2), (2, 3), (2, 4), (3, 2), (3, 3), (4, 0), (4, 1), (4, 4)}
        # Right invalid example in 2b-rule.png (chains merge/cross improperly at col 2)
        invalid_right = {(0, 4), (1, 0), (1, 1), (1, 3), (2, 2), (3, 1), (3, 3), (3, 4), (4, 0)}
        self.assertTrue(cons.check_complete(_full_state(5, 5, valid_left)))
        self.assertTrue(cons.check_complete(_full_state(5, 5, valid_mid)))
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_right)))

    def test_2c_rule_png(self) -> None:
        cons = Connected2CConstraint(5, 5)
        # Left: disconnected top-right region -> invalid
        invalid_left = {(0, 3), (0, 4), (1, 0), (1, 1), (2, 0), (2, 1), (3, 0), (3, 1), (3, 3), (4, 2)}
        # Center: non-rectangular orthogonal region -> invalid
        invalid_mid = {(0, 2), (1, 2), (2, 0), (2, 2), (2, 4), (3, 0), (3, 1), (3, 3), (3, 4), (4, 3)}
        # Right: rectangles all diagonally connected -> valid
        valid_right = {(0, 0), (0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (3, 0), (3, 3), (3, 4), (4, 0)}
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_left)))
        self.assertFalse(cons.check_complete(_full_state(5, 5, invalid_mid)))
        self.assertTrue(cons.check_complete(_full_state(5, 5, valid_right)))

    def test_2p_rule2_png(self) -> None:
        # Right 5x5 grid in 2p-rule2.png
        mines = {(0, 3), (0, 4), (1, 0), (1, 3), (1, 4), (2, 0), (2, 1), (2, 4), (4, 2), (4, 4)}
        expected = {
            (0, 0): 4, (0, 1): 8, (0, 2): 2,
            (1, 1): 1, (1, 2): 2,
            (2, 2): 2, (2, 3): 1,
            (3, 0): 2, (3, 1): 2, (3, 2): 2, (3, 3): 4, (3, 4): 1,
            (4, 0): 16, (4, 1): 4, (4, 3): 1,
        }
        for (r, c), psq in expected.items():
            self.assertEqual(_compute_product_sq(mines, r, c), psq, f"at ({r},{c})")
        gs = _make_state([RuleId.R2P], 5, 5, mines, set(expected.keys()))
        cons = Product2PConstraint(gs)
        self.assertTrue(cons.check_complete(_full_state(5, 5, mines)))


class TestPhase3Screenshots(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = ScreenReader()
        self.solver = SolverEngine(default_node_limit=100_000)

    def test_active_phase3_screenshots_satisfiable_and_sound(self) -> None:
        for fname in ["2a-board.png", "2c-board.png", "2p-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertIsNotNone(st.board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                moves = self.solver.find_forced_moves(st, find_all=True)
                state, cons = self.solver._init_state(st)
                for mv in moves:
                    alt = SAFE if mv.action == Action.FLAG else MINE
                    w, to = self.solver.solve_feasibility(
                        state, cons, assumptions=[(mv.row * st.board.cols + mv.col, alt)]
                    )
                    self.assertFalse(to)
                    self.assertIsNone(w, f"{fname}: move {mv} had counterexample witness!")

    def test_solved_2b_and_plus_board_satisfy_and_resolve(self) -> None:
        for fname in ["2b-board.png", "plus-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertIsNotNone(st.board)
                self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
                self.assertEqual(self.solver.find_forced_moves(st, find_all=True), [])
                state, cons = self.solver._init_state(st)
                self.assertTrue(all(c.check_complete(state) for c in cons))

                # Hide 8 cells from solved board and verify sound re-solving
                rng = random.Random(101)
                hidden_mines: set[tuple[int, int]] = set()
                hidden_safes: set[tuple[int, int]] = set()
                clone = [
                    [
                        Cell(
                            c.row, c.col, c.state,
                            clue_value=c.clue_value,
                            raw_text=c.raw_text,
                            colored=c.colored,
                            dimmed=c.dimmed,
                            product_sq=c.product_sq,
                        )
                        for c in row
                    ]
                    for row in st.board.cells
                ]
                coords = [(r, c) for r in range(st.board.rows) for c in range(st.board.cols)]
                rng.shuffle(coords)
                for r, c in coords[:8]:
                    if clone[r][c].state == CellState.FLAG:
                        hidden_mines.add((r, c))
                    else:
                        hidden_safes.add((r, c))
                    clone[r][c] = Cell(r, c, CellState.UNREVEALED)
                partial = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=st.hud.rules,
                        total_mines=st.hud.total_mines,
                        remaining_mines=len(hidden_mines),
                        remaining_cells=8,
                    ),
                    board=Board(st.board.rows, st.board.cols, clone),
                )
                moves = self.solver.find_forced_moves(partial, find_all=True)
                for mv in moves:
                    if mv.action == Action.FLAG:
                        self.assertIn((mv.row, mv.col), hidden_mines)
                    else:
                        self.assertIn((mv.row, mv.col), hidden_safes)


class TestPhase3FuzzSoundness(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = random.Random(3033)

    def test_fuzz_2a_soundness(self) -> None:
        for rows, cols in [(5, 5), (6, 6), (7, 7)]:
            for _ in range(15):
                mines = {(r, c) for r in range(rows) for c in range(cols) if self.rng.random() < 0.38}
                rev = {(r, c) for r in range(rows) for c in range(cols) if (r, c) not in mines and self.rng.random() < 0.45}
                clues = [(r * cols + c, _compute_area_clue(rows, cols, mines, r, c)) for r, c in rev]
                _fuzz_soundness(self, Area2AConstraint(clues), rows, cols, [mines], self.rng, trials=10)

    def test_fuzz_2b_soundness(self) -> None:
        for rows, cols in [(5, 5), (6, 6), (7, 7)]:
            k = 3 if (rows >= 7 or cols >= 7) else 2
            boards: list[set[tuple[int, int]]] = []
            for _ in range(25):
                cur = sorted(self.rng.sample(range(rows), k))
                mines = {(r, 0) for r in cur}
                for c in range(1, cols):
                    # Random valid transition
                    for _try in range(20):
                        nxt = sorted(
                            max(0, min(rows - 1, r + self.rng.choice((-1, 0, 1))))
                            for r in cur
                        )
                        if len(set(nxt)) == k:
                            cur = nxt
                            break
                    for r in cur:
                        mines.add((r, c))
                boards.append(mines)
            _fuzz_soundness(self, Bridge2BConstraint(rows, cols, total_mines=k * cols), rows, cols, boards, self.rng)

    def test_fuzz_2c_soundness(self) -> None:
        # Base valid 2C patterns + random growing of valid rectangles diagonally
        base5 = {(0, 0), (0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (3, 0), (3, 3), (3, 4), (4, 0)}
        boards5 = [
            base5,
            {(r, 4 - c) for r, c in base5},
            {(4 - r, c) for r, c in base5},
            {(c, r) for r, c in base5},
        ]
        _fuzz_soundness(self, Connected2CConstraint(5, 5), 5, 5, boards5, self.rng, trials=25)
        for rows, cols in [(6, 6), (7, 7)]:
            boards: list[set[tuple[int, int]]] = []
            for _ in range(15):
                # Start from a single rectangle and attach a corner-touching 1x1 or 2x1
                mines: set[tuple[int, int]] = set()
                r0 = self.rng.randrange(1, rows - 2)
                c0 = self.rng.randrange(1, cols - 2)
                for rr in range(r0, r0 + 2):
                    for cc in range(c0, c0 + 2):
                        mines.add((rr, cc))
                # Attach diagonal corners safely
                for dr, dc in [(-1, -1), (2, 2), (-1, 2), (2, -1)]:
                    nr, nc = r0 + dr, c0 + dc
                    if 0 <= nr < rows and 0 <= nc < cols and self.rng.random() < 0.7:
                        cand = mines | {(nr, nc)}
                        if Connected2CConstraint(rows, cols).check_complete(_full_state(rows, cols, cand)):
                            mines = cand
                boards.append(mines)
            _fuzz_soundness(self, Connected2CConstraint(rows, cols), rows, cols, boards, self.rng, trials=15)

    def test_fuzz_2p_soundness(self) -> None:
        for rows, cols in [(5, 5), (6, 6), (7, 7)]:
            for _ in range(15):
                mines = {(r, c) for r in range(rows) for c in range(cols) if self.rng.random() < 0.35}
                if len(mines) < 2:
                    continue
                rev = {(r, c) for r in range(rows) for c in range(cols) if (r, c) not in mines and self.rng.random() < 0.45}
                gs = _make_state([RuleId.R2P], rows, cols, mines, rev)
                _fuzz_soundness(self, Product2PConstraint(gs), rows, cols, [mines], self.rng, trials=10)


class TestPhase3PlaythroughsAndGuards(unittest.TestCase):
    def test_playthroughs_single_and_multi_rule(self) -> None:
        cases = [
            (
                "2A-5x5",
                [RuleId.R2A],
                5, 5,
                {(0, 0), (0, 1), (0, 4), (1, 2), (2, 3), (3, 1), (3, 3), (4, 1), (4, 2), (4, 4)},
                {(0, 2), (0, 3), (1, 0), (1, 3), (2, 0), (2, 2), (3, 0), (3, 2), (4, 3)},
            ),
            (
                "2B-5x5",
                [RuleId.R2B],
                5, 5,
                {(0, 0), (1, 1), (1, 2), (1, 4), (2, 3), (3, 0), (4, 1), (4, 2), (4, 3), (4, 4)},
                {(0, 1), (0, 3), (1, 0), (2, 1), (2, 4), (3, 2), (3, 4), (4, 0)},
            ),
            (
                "2C-5x5",
                [RuleId.R2C],
                5, 5,
                {(0, 0), (0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (3, 0), (3, 3), (3, 4), (4, 0)},
                {(0, 1), (0, 4), (1, 0), (1, 4), (2, 3), (3, 2), (4, 2), (4, 4)},
            ),
            (
                "2P-5x5",
                [RuleId.R2P],
                5, 5,
                {(0, 3), (0, 4), (1, 0), (1, 3), (1, 4), (2, 0), (2, 1), (2, 4), (4, 2), (4, 4)},
                {(0, 0), (0, 2), (1, 1), (2, 2), (2, 3), (3, 0), (3, 3), (4, 1), (4, 3)},
            ),
            (
                "2H+2P-5x5",
                [RuleId.R2H, RuleId.R2P],
                5, 5,
                {(0, 1), (0, 2), (1, 0), (1, 1), (2, 2), (2, 3), (3, 3), (3, 4), (4, 1), (4, 2)},
                {(0, 0), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 0), (2, 4), (3, 0), (3, 1), (3, 2), (4, 0), (4, 3), (4, 4)},
            ),
            (
                "2C+2D-5x5",
                [RuleId.R2C, RuleId.R2D],
                5, 5,
                {(0, 0), (0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (3, 0), (3, 3), (3, 4), (4, 0)},
                {(0, 1), (0, 4), (1, 3), (2, 0), (2, 3), (3, 2), (4, 2), (4, 3), (4, 4)},
            ),
            (
                "2G+2A-6x6",
                [RuleId.R2G, RuleId.R2A],
                6, 6,
                {
                    (0, 0), (0, 1), (1, 0), (1, 1),
                    (0, 4), (0, 5), (1, 4), (2, 4),
                    (4, 1), (4, 2), (5, 2), (5, 3),
                },
                {(0, 2), (1, 2), (2, 1), (2, 2), (3, 4), (3, 5), (4, 0), (5, 0), (5, 5), (1, 5)},
            ),
        ]
        for label, rules, r, c, mines, init_rev in cases:
            with self.subTest(case=label):
                solved, elapsed = _play_to_completion(rules, r, c, mines, init_rev)
                self.assertTrue(solved, f"{label} got stuck before completion")
                self.assertLess(elapsed, 2.0, f"{label} took {elapsed:.2f}s")

    def test_guards_and_error_handling(self) -> None:
        # Conflicting [2A][2P] clue rules -> UnsupportedRuleError
        gs_dual = _make_state([RuleId.R2A, RuleId.R2P], 5, 5, set(), set())
        with self.assertRaises(UnsupportedRuleError):
            build_constraints(gs_dual)

        # Missing product_sq on 2P clue -> UnsatisfiableBoardError
        cells_p = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        cells_p[2][2] = Cell(2, 2, CellState.CLUE, clue_value=2, product_sq=None)
        gs_p = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2P], total_mines=10),
            board=Board(5, 5, cells_p),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            build_constraints(gs_p)

        # Impossible 2B mine counts
        with self.assertRaises(UnsatisfiableBoardError):
            Bridge2BConstraint(5, 5, total_mines=8)
        with self.assertRaises(UnsupportedRuleError):
            Bridge2BConstraint(5, 5, total_mines=12)

    def test_2a_6x6_14_644_regression(self) -> None:
        def parse_board(grid_str: str, total_mines: int, rem_mines: int, rem_cells: int) -> GameState:
            lines = [line.strip().split() for line in grid_str.strip().splitlines()]
            rows, cols = len(lines), len(lines[0])
            cells: list[list[Cell]] = []
            for r in range(rows):
                row: list[Cell] = []
                for c in range(cols):
                    s = lines[r][c]
                    if s == ".":
                        row.append(Cell(r, c, CellState.UNREVEALED))
                    elif s == "F":
                        row.append(Cell(r, c, CellState.FLAG))
                    elif s == "?":
                        row.append(Cell(r, c, CellState.HIDDEN_CLUE))
                    else:
                        row.append(Cell(r, c, CellState.CLUE, clue_value=int(s)))
                cells.append(row)
            return GameState(
                status=GameStatus.PLAYING,
                dialog=DialogInfo(),
                hud=HudInfo(
                    rules=[RuleId.R2A],
                    total_mines=total_mines,
                    remaining_mines=rem_mines,
                    remaining_cells=rem_cells,
                ),
                board=Board(rows, cols, cells),
            )

        solver = SolverEngine(default_node_limit=100_000)

        gs_pre_step3 = parse_board(
            """
            . . . . . ?
            . . . . . .
            . . 2 . . .
            . ? 4 . ? .
            . F F 6 2 .
            . . 5 F F 2
            """,
            total_mines=14,
            rem_mines=10,
            rem_cells=23,
        )
        moves_pre = {(m.action, m.row, m.col) for m in solver.find_forced_moves(gs_pre_step3, find_all=True)}
        self.assertEqual(
            moves_pre,
            {
                (Action.REVEAL, 2, 3),
                (Action.REVEAL, 4, 5),
                (Action.REVEAL, 5, 0),
                (Action.FLAG, 3, 3),
            },
        )

        gs_post_partial = parse_board(
            """
            . . . . . ?
            . . . . . .
            . . 2 5 . .
            . ? 4 . ? .
            . F F 6 2 4
            . . 5 F F 2
            """,
            total_mines=14,
            rem_mines=10,
            rem_cells=21,
        )
        moves_post = {(m.action, m.row, m.col) for m in solver.find_forced_moves(gs_post_partial, find_all=True)}
        self.assertEqual(
            moves_post,
            {
                (Action.REVEAL, 1, 3),
                (Action.REVEAL, 5, 0),
                (Action.FLAG, 2, 4),
                (Action.FLAG, 2, 5),
                (Action.FLAG, 3, 3),
                (Action.FLAG, 3, 5),
            },
        )

    def test_2f_2a_8x8_26_771_regression(self) -> None:
        """Regression for [2F][2A][@c]8x8-26-771: (0,2) and (0,6) are forced SAFE."""
        rows, cols = 8, 8
        cells: list[list[Cell]] = []
        for r in range(rows):
            row: list[Cell] = []
            for c in range(cols):
                colored = (r + c) % 2 == 1
                if (r, c) == (1, 0):
                    row.append(Cell(r, c, CellState.CLUE, clue_value=2, colored=colored))
                elif (r, c) == (1, 4):
                    row.append(Cell(r, c, CellState.CLUE, clue_value=7, colored=colored))
                elif (r, c) == (3, 0):
                    row.append(Cell(r, c, CellState.HIDDEN_CLUE, colored=colored))
                else:
                    row.append(Cell(r, c, CellState.UNREVEALED, colored=colored))
            cells.append(row)

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2F, RuleId.R2A],
                total_mines=26,
                remaining_mines=26,
                remaining_cells=61,
                has_coloring=True,
            ),
            board=Board(rows, cols, cells),
        )
        solver = SolverEngine(default_node_limit=50_000)
        moves = {(m.action, m.row, m.col) for m in solver.find_forced_moves(gs, find_all=True)}
        self.assertEqual(moves, {(Action.REVEAL, 0, 2), (Action.REVEAL, 0, 6)})

    def test_2f_2a_reachability_soundness_fuzz(self) -> None:
        """Fuzz [2F]-aware Area reachability across checkerboard and arbitrary colorings."""
        from mv_solver.solver.rules.area_2a import (
            _build_mine_components,
            _reachability_upper_bound,
        )
        from mv_solver.solver.rules.flowers_2f import Flowers2FConstraint

        rng = random.Random(202602)
        checked = 0
        for trial in range(120):
            rows, cols = rng.choice([(4, 4), (5, 5), (6, 6)])
            n = rows * cols
            if trial < 60:
                parity = rng.choice([0, 1])
                colored = [i for i in range(n) if ((i // cols + i % cols) % 2 == parity)]
            else:
                colored = [i for i in range(n) if rng.random() < 0.5]
            cmask = 0
            for i in colored:
                cmask |= 1 << i

            # Build a valid [2F] mine layout (including colored-colored dominoes on random coloring)
            st_full = SolverState(rows, cols)
            mines: set[int] = set()
            for i in range(n):
                if not ((cmask >> i) & 1) and rng.random() < 0.35:
                    mines.add(i)
            order = list(colored)
            rng.shuffle(order)
            for c_idx in order:
                if c_idx in mines or rng.random() >= 0.55:
                    continue
                nbs = st_full.neigh4[c_idx]
                mine_nbs = [nb for nb in nbs if nb in mines]
                if len(mine_nbs) == 1:
                    if all(
                        not ((cmask >> nb) & 1)
                        or sum(1 for x in st_full.neigh4[nb] if x in mines) == 0
                        for nb in mine_nbs
                    ):
                        mines.add(c_idx)
                elif len(mine_nbs) == 0:
                    # Try placing a colored-colored domino if an adjacent colored cell has 0 mine neighbors
                    domino_cands = [
                        nb
                        for nb in nbs
                        if ((cmask >> nb) & 1)
                        and nb not in mines
                        and all(x not in mines for x in st_full.neigh4[nb])
                    ]
                    if domino_cands:
                        mines.add(c_idx)
                        mines.add(rng.choice(domino_cands))
            for i in range(n):
                st_full.assign(i, MINE if i in mines else SAFE)
            if not Flowers2FConstraint(colored).check_complete(st_full):
                continue

            comp_id, _comp_sizes, comp_cells = _build_mine_components(st_full)
            st_part = SolverState(rows, cols, total_mines=len(mines))
            for i in range(n):
                if rng.random() < 0.4:
                    st_part.assign(i, MINE if i in mines else SAFE)
            for idx in range(n):
                if idx not in mines and st_part.vals[idx] == SAFE:
                    actual_cids = {
                        comp_id[nb] for nb in st_full.neigh4[idx] if comp_id[nb] != -1
                    }
                    actual_cells = {c_idx for cid in actual_cids for c_idx in comp_cells[cid]}
                    reach, max_p = _reachability_upper_bound(st_part, idx, cmask)
                    self.assertTrue(actual_cells.issubset(set(reach)))
                    self.assertLessEqual(len(actual_cells), max_p)
                    checked += 1
        self.assertGreater(checked, 200)


if __name__ == "__main__":
    unittest.main()
