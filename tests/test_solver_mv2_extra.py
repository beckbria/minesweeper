"""Comprehensive solver and end-to-end tests for the 8 new MV2 rules:
[2X'], [2I], [2D'], [2E'], [2Z], [2G'], [2S'], [2B'].
"""

from __future__ import annotations

import random
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from mv_solver.models import (
    Action,
    Board,
    Cell,
    CellState,
    DialogInfo,
    GameState,
    GameStatus,
    GridGeometry,
    HudInfo,
    RuleId,
)
from mv_solver.solver.base import MINE, SAFE, SolverState
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules import build_constraints
from mv_solver.solver.rules.bridge_2b import BridgePrime2BConstraint
from mv_solver.solver.rules.group_2g import GroupPrime2GConstraint
from mv_solver.solver.rules.incompleteness_2i import CENTER_SEC_IDX, OUTER_OFFSETS
from mv_solver.solver.rules.segment_2s import SegmentPrime2SConstraint
from mv_solver.solver.rules.zerosum_2z import ZeroSum2ZConstraint
from mv_solver.vision.cell_classifier import classify_secondary_board
from mv_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


def _n8(rows: int, cols: int, r: int, c: int) -> list[tuple[int, int]]:
    return [
        (r + dr, c + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols
    ]


def _dprime_scope(rows: int, cols: int, r: int, c: int) -> list[tuple[int, int]]:
    return [
        (rr, cc)
        for rr in (r - 1, r)
        for cc in (c - 1, c, c + 1)
        if (rr, cc) != (r, c) and 0 <= rr < rows and 0 <= cc < cols
    ]


def _make_state(
    rules: list[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    revealed: set[tuple[int, int]],
    *,
    flagged: set[tuple[int, int]] | None = None,
    coloring_parity: int = 1,
    has_coloring: bool = False,
    excl_offset: tuple[int, int] | None = None,
    sec_locked: set[tuple[int, int]] | None = None,
    sec_rejected: set[tuple[int, int]] | None = None,
    rng: random.Random | None = None,
) -> GameState:
    rset = set(rules)
    flg = flagged or set()
    use_color = has_coloring or bool(
        rset & {RuleId.R2X_PRIME, RuleId.R2Z, RuleId.R2B_PRIME, RuleId.R2X, RuleId.R2F}
    )
    use_2d = RuleId.R2D in rset
    use_2dp = RuleId.R2D_PRIME in rset
    use_2m = RuleId.R2M in rset
    use_2xp = RuleId.R2X_PRIME in rset
    use_2i = RuleId.R2I in rset
    use_2ep = RuleId.R2E_PRIME in rset

    def _is_col(r: int, c: int) -> bool:
        return (r + c) % 2 == coloring_parity

    def _scope(r: int, c: int) -> list[tuple[int, int]]:
        if use_2i:
            assert excl_offset is not None
            return [
                (r + dr, c + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if (dr or dc)
                and (dr, dc) != excl_offset
                and 0 <= r + dr < rows
                and 0 <= c + dc < cols
            ]
        if use_2dp:
            return _dprime_scope(rows, cols, r, c)
        if use_2d:
            return [
                (rr, cc)
                for rr in range(r - 2, r + 1)
                for cc in range(c - 1, c + 2)
                if 0 <= rr < rows and 0 <= cc < cols
            ]
        return _n8(rows, cols, r, c)

    cells: list[list[Cell]] = []
    for r in range(rows):
        row_cells: list[Cell] = []
        for c in range(cols):
            colored = use_color and _is_col(r, c)
            if (r, c) in flg:
                row_cells.append(Cell(r, c, CellState.FLAG, colored=colored))
            elif (r, c) in revealed:
                assert (r, c) not in mines
                sc = _scope(r, c)
                if use_2ep:
                    cnt = sum(1 for nb in sc if nb in mines)
                    if use_2m:
                        cnt %= 3
                    valid_cols = [lc for lc in range(cols) if (cnt, lc) in mines]
                    if valid_cols:
                        chosen_col = rng.choice(valid_cols) if rng is not None else valid_cols[0]
                        lt = chr(ord("A") + chosen_col)
                        row_cells.append(
                            Cell(r, c, CellState.CLUE, clue_letter=lt, raw_text=lt, colored=colored)
                        )
                    else:
                        row_cells.append(
                            Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?", colored=colored)
                        )
                elif use_2xp:
                    cm = sum(1 for nr, nc in sc if (nr, nc) in mines and _is_col(nr, nc))
                    um = sum(1 for nr, nc in sc if (nr, nc) in mines and not _is_col(nr, nc))
                    if use_2m:
                        cm %= 3
                        um %= 3
                    val = (rng.choice([cm, um]) if rng is not None else cm)
                    row_cells.append(
                        Cell(r, c, CellState.CLUE, clue_value=val, raw_text=str(val), colored=colored)
                    )
                else:
                    cnt = sum(1 for nb in sc if nb in mines)
                    if use_2m:
                        cnt %= 3
                    row_cells.append(
                        Cell(r, c, CellState.CLUE, clue_value=cnt, raw_text=str(cnt), colored=colored)
                    )
            else:
                row_cells.append(Cell(r, c, CellState.UNREVEALED, colored=colored))
        cells.append(row_cells)

    board = Board(rows=rows, cols=cols, cells=cells, is_checkerboard=use_color)
    sec_board = None
    if use_2i:
        sl = sec_locked or set()
        sr = sec_rejected or set()
        scells: list[list[Cell]] = []
        for r in range(3):
            srow: list[Cell] = []
            for c in range(3):
                if (r, c) == (1, 1):
                    srow.append(Cell(r, c, CellState.CLUE, clue_value=7, raw_text="7"))
                elif (r, c) in sl:
                    srow.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
                elif (r, c) in sr:
                    srow.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
                else:
                    srow.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
            scells.append(srow)
        sec_board = Board(rows=3, cols=3, cells=scells)

    hud = HudInfo(
        rules=list(rules),
        has_coloring=use_color,
        total_mines=len(mines),
        remaining_mines=len(mines) - len(flg),
        remaining_cells=rows * cols - len(revealed) - len(flg),
    )
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=hud,
        board=board,
        secondary_board=sec_board,
    )


def _state_from_grid(rows: int, cols: int, mines: set[tuple[int, int]]) -> SolverState:
    st = SolverState(rows, cols, total_mines=len(mines))
    for r in range(rows):
        for c in range(cols):
            st.assign(r * cols + c, MINE if (r, c) in mines else SAFE)
    return st


class TestRuleDiagramsAndUnitSemantics(unittest.TestCase):
    """Exact verification against every valid/invalid board shown in rules2/*-rule*.png."""

    def test_2gprime_rule_diagrams(self) -> None:
        cons = GroupPrime2GConstraint()
        # Left (invalid): sizes 3, 2, 4
        invalid1 = {(0, 0), (1, 0), (2, 0), (1, 2), (1, 3), (3, 3), (4, 1), (4, 2), (4, 3)}
        self.assertFalse(cons.check_complete(_state_from_grid(5, 5, invalid1)))
        # Middle (invalid): sizes 3, 6
        invalid2 = {(0, 1), (1, 0), (1, 1), (1, 3), (1, 4), (2, 2), (2, 3), (3, 2), (4, 2)}
        self.assertFalse(cons.check_complete(_state_from_grid(5, 5, invalid2)))
        # Right (valid): three size-3 regions, two touching diagonally
        valid = {(0, 1), (1, 0), (1, 1), (1, 4), (2, 4), (3, 4), (3, 2), (4, 2), (4, 3)}
        self.assertTrue(cons.check_complete(_state_from_grid(5, 5, valid)))

    def test_2sprime_rule_diagrams(self) -> None:
        cons = SegmentPrime2SConstraint(5, 5)
        # Left (invalid): row 0 has [1,1], row 3 has [2,2]
        invalid1 = {(0, 0), (0, 2), (1, 1), (1, 2), (1, 4), (3, 0), (3, 1), (3, 3), (3, 4), (4, 2)}
        self.assertFalse(cons.check_complete(_state_from_grid(5, 5, invalid1)))
        # Middle (invalid): row 0 has [1,1], row 4 has [1,1,1]
        invalid2 = {(0, 1), (0, 3), (1, 2), (3, 0), (3, 1), (3, 2), (3, 4), (4, 0), (4, 2), (4, 4)}
        self.assertFalse(cons.check_complete(_state_from_grid(5, 5, invalid2)))
        # Right (valid): [1,2], [1], [], [3,1], [2]
        valid = {(0, 0), (0, 2), (0, 3), (1, 2), (3, 0), (3, 1), (3, 2), (3, 4), (4, 1), (4, 2)}
        self.assertTrue(cons.check_complete(_state_from_grid(5, 5, valid)))
        # Width 6 circularly consecutive equal lengths [1, 2, 1] is INVALID (wraps first==last)
        cons6 = SegmentPrime2SConstraint(1, 6)
        self.assertFalse(cons6.check_complete(_state_from_grid(1, 6, {(0, 0), (0, 2), (0, 3), (0, 5)})))
        # Width 8 distinct [1, 2, 3] is VALID
        cons8 = SegmentPrime2SConstraint(1, 8)
        self.assertTrue(
            cons8.check_complete(
                _state_from_grid(1, 8, {(0, 0), (0, 2), (0, 3), (0, 5), (0, 6), (0, 7)})
            )
        )
        # Width 9 alternating [1, 2, 1, 2] is VALID (circularly consecutive pairs all differ)
        cons9 = SegmentPrime2SConstraint(1, 9)
        self.assertTrue(
            cons9.check_complete(
                _state_from_grid(1, 9, {(0, 0), (0, 2), (0, 3), (0, 5), (0, 7), (0, 8)})
            )
        )
        # Width 10 [1, 2, 3, 1] is INVALID (first and last both have length 1)
        cons10 = SegmentPrime2SConstraint(1, 10)
        self.assertFalse(
            cons10.check_complete(
                _state_from_grid(1, 10, {(0, 0), (0, 2), (0, 3), (0, 5), (0, 6), (0, 7), (0, 9)})
            )
        )

    def test_2sprime_7x7_20_905_regression(self) -> None:
        """Regression for [2S']7x7-20-905: circular wrap-around forbids row 5 [1, 2, 1], forcing (5, 6) safe and (6, 3) mine."""
        board_str = [
            "?  0  ?  F  F  F  1",
            "0  ?  2  F  ?  ?  2",
            "0  ?  2  3  3  3  F",
            "2  2  2  F  F  ?  F",
            "F  F  3  5  F  .  .",
            "F  5  ?  F  F  ?  .",
            "?  F  F  .  .  .  .",
        ]
        grid = [row.split() for row in board_str]
        cells: list[list[Cell]] = []
        for r, row in enumerate(grid):
            cell_row: list[Cell] = []
            for c, tok in enumerate(row):
                if tok == ".":
                    cell_row.append(Cell(r, c, CellState.UNREVEALED))
                elif tok == "F":
                    cell_row.append(Cell(r, c, CellState.FLAG))
                elif tok == "?":
                    cell_row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                else:
                    cell_row.append(Cell(r, c, CellState.CLUE, clue_value=int(tok), raw_text=tok))
            cells.append(cell_row)
        board = Board(rows=7, cols=7, cells=cells)
        hud = HudInfo(
            rules=[RuleId.R2S_PRIME],
            total_mines=20,
            remaining_mines=4,
            remaining_cells=7,
        )
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=hud,
            board=board,
        )
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        moves_by_pos = {(m.row, m.col): m.action for m in moves}
        self.assertEqual(moves_by_pos.get((5, 6)), Action.REVEAL)
        self.assertEqual(moves_by_pos.get((6, 3)), Action.FLAG)

    def test_2z_rule_diagrams(self) -> None:
        cmask = [(r + c) % 2 == 1 for r in range(5) for c in range(5)]
        cons = ZeroSum2ZConstraint(5, 5, cmask)
        # Left (invalid): row 1 has 1B/0G, row 4 has 2B/1G
        invalid1 = {(0, 0), (0, 3), (1, 1), (2, 1), (2, 2), (2, 3), (2, 4), (4, 0), (4, 2), (4, 3)}
        self.assertFalse(cons.check_complete(_state_from_grid(5, 5, invalid1)))
        # Middle (invalid): row 0 has 2B/0G, row 2 has 3B/1G
        invalid2 = {(0, 0), (0, 2), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2), (2, 4), (4, 1), (4, 4)}
        self.assertFalse(cons.check_complete(_state_from_grid(5, 5, invalid2)))
        # Right (valid): every row balanced
        valid = {(0, 0), (0, 3), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (2, 4), (4, 1), (4, 4)}
        self.assertTrue(cons.check_complete(_state_from_grid(5, 5, valid)))

    def test_2bprime_rule_diagrams(self) -> None:
        cons = BridgePrime2BConstraint(5, 5, total_mines=10)
        # 2bprime-rule.png: 3 valid examples (including crossing chains and same-color chains)
        valid1 = {(1, 0), (2, 0), (0, 1), (3, 1), (1, 2), (4, 2), (0, 3), (3, 3), (1, 4), (2, 4)}
        valid2 = {(0, 0), (3, 0), (1, 1), (2, 1), (1, 2), (2, 2), (0, 3), (3, 3), (1, 4), (4, 4)}
        valid3 = {(0, 0), (2, 0), (1, 1), (3, 1), (0, 2), (4, 2), (1, 3), (3, 3), (2, 4), (4, 4)}
        for mines in (valid1, valid2, valid3):
            self.assertTrue(cons.check_complete(_state_from_grid(5, 5, mines)))
        # 2bprime-rule2.png: 3 invalid examples (horizontal steps)
        invalid1 = {(1, 0), (2, 0), (0, 1), (3, 1), (0, 2), (4, 2), (0, 3), (3, 3), (1, 4), (2, 4)}
        invalid2 = {(0, 0), (3, 0), (1, 1), (2, 1), (1, 2), (2, 2), (0, 3), (3, 3), (1, 4), (3, 4)}
        invalid3 = {(0, 0), (2, 0), (1, 1), (3, 1), (0, 2), (4, 2), (0, 3), (3, 3), (1, 4), (4, 4)}
        for mines in (invalid1, invalid2, invalid3):
            self.assertFalse(cons.check_complete(_state_from_grid(5, 5, mines)))

    def test_2dprime_rule_solved_board(self) -> None:
        # 2dprime-rule.png right 5x5 solved board
        mines = {
            (0, 0), (0, 2),
            (1, 2), (1, 4),
            (2, 3),
            (3, 1), (3, 3),
            (4, 0), (4, 2), (4, 4),
        }
        revealed = {(r, c) for r in range(5) for c in range(5) if (r, c) not in mines}
        gs = _make_state([RuleId.R2D_PRIME], 5, 5, mines, revealed, flagged=mines)
        # Verify exact clues against 2dprime-rule.png
        expected_clues = {
            (0, 1): 2, (0, 3): 1, (0, 4): 0,
            (1, 0): 1, (1, 1): 3, (1, 3): 3,
            (2, 0): 0, (2, 1): 1, (2, 2): 2, (2, 4): 2,
            (3, 0): 1, (3, 2): 3, (3, 4): 2,
            (4, 1): 3, (4, 3): 3,
        }
        for (r, c), val in expected_clues.items():
            self.assertEqual(gs.board.cell(r, c).clue_value, val, f"at ({r},{c})")
        engine = SolverEngine()
        self.assertEqual(engine.find_forced_moves(gs), [])

    def test_2xprime_rule_solved_board(self) -> None:
        # 2xprime-rule.png right 5x5 solved board (checkerboard: (0,0) black, (0,1) gray)
        mines = {
            (0, 3),
            (1, 2), (1, 3),
            (2, 4),
            (3, 0), (3, 1), (3, 2), (3, 4),
            (4, 1), (4, 2),
        }
        clue_vals = {
            (0, 0): 0, (0, 1): 1, (0, 2): 2, (0, 4): 1,
            (1, 0): 0, (1, 1): 0, (1, 4): 2,
            (2, 0): 1, (2, 1): 3, (2, 2): 2, (2, 3): 3,
            (3, 3): 2,
            (4, 0): 2, (4, 3): 1, (4, 4): 0,
        }
        cells = []
        for r in range(5):
            row = []
            for c in range(5):
                col = (r + c) % 2 == 1
                if (r, c) in mines:
                    row.append(Cell(r, c, CellState.FLAG, colored=col))
                else:
                    v = clue_vals[(r, c)]
                    row.append(Cell(r, c, CellState.CLUE, clue_value=v, raw_text=str(v), colored=col))
            cells.append(row)
        gs = GameState(
            GameStatus.PLAYING,
            DialogInfo(),
            HudInfo(rules=[RuleId.R2X_PRIME], has_coloring=True, total_mines=len(mines)),
            board=Board(5, 5, cells, is_checkerboard=True),
        )
        cons = build_constraints(gs)
        st = _state_from_grid(5, 5, mines)
        self.assertTrue(all(c.check_complete(st) for c in cons))

    def test_2i_rule_solved_board(self) -> None:
        # 2i-rule.png: 5x5 board with (dr=+1, dc=0) excluded (secondary (2,1) = X)
        mines = {
            (0, 2),
            (1, 0), (1, 2), (1, 3),
            (2, 3),
            (3, 1), (3, 2),
            (4, 0), (4, 2), (4, 4),
        }
        revealed = {(r, c) for r in range(5) for c in range(5) if (r, c) not in mines}
        gs = _make_state(
            [RuleId.R2I],
            5,
            5,
            mines,
            revealed,
            flagged=mines,
            excl_offset=(1, 0),
        )
        # Verify exact clues against 2i-rule.png
        expected = {
            (0, 0): 0, (0, 1): 3, (0, 3): 2, (0, 4): 1,
            (1, 1): 3, (1, 4): 2,
            (2, 0): 2, (2, 1): 3, (2, 2): 4, (2, 4): 2,
            (3, 0): 1, (3, 3): 4, (3, 4): 1,
            (4, 1): 4, (4, 3): 3,
        }
        for (r, c), v in expected.items():
            self.assertEqual(gs.board.cell(r, c).clue_value, v, f"at ({r},{c})")
        # Solver should deduce all 8 secondary cells uniquely!
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        sec_moves = {(m.row, m.col): m.action for m in moves if m.board_target == "secondary"}
        self.assertEqual(len(sec_moves), 8)
        self.assertEqual(sec_moves[(2, 1)], Action.SECONDARY_REJECT)
        for r in range(3):
            for c in range(3):
                if (r, c) not in ((1, 1), (2, 1)):
                    self.assertEqual(sec_moves[(r, c)], Action.SECONDARY_LOCK)

    def test_2eprime_rule5_solved_board_and_overflow_rejection(self) -> None:
        # 2eprime-rule5.png full solved 5x5 board
        mines = {
            (0, 0), (0, 1), (0, 2), (0, 4),
            (1, 1), (1, 2), (1, 4),
            (2, 1),
            (3, 4),
            (4, 2),
        }
        clue_letters = {
            (0, 3): "C",
            (1, 0): "C", (1, 3): "C",
            (2, 0): "B", (2, 2): "E", (2, 3): "E", (2, 4): "B",
            (3, 0): "B", (3, 1): "B", (3, 2): "B", (3, 3): "B",
            (4, 0): "E", (4, 1): "C", (4, 3): "B", (4, 4): "C",
        }
        cells = []
        for r in range(5):
            row = []
            for c in range(5):
                if (r, c) in mines:
                    row.append(Cell(r, c, CellState.FLAG))
                else:
                    lt = clue_letters[(r, c)]
                    row.append(Cell(r, c, CellState.CLUE, clue_letter=lt, raw_text=lt))
            cells.append(row)
        gs = GameState(
            GameStatus.PLAYING,
            DialogInfo(),
            HudInfo(rules=[RuleId.R2E_PRIME], total_mines=len(mines)),
            board=Board(5, 5, cells),
        )
        cons = build_constraints(gs)
        st = _state_from_grid(5, 5, mines)
        self.assertTrue(all(c.check_complete(st) for c in cons))

        # 2eprime-rule4.png: letter clue seeing 5 mines on 5x5 is INVALID (no X=5 cell)
        mines_5 = {(0, 0), (0, 1), (0, 2), (1, 0), (2, 2)}
        cells_bad = [[Cell(r, c, CellState.FLAG if (r, c) in mines_5 else CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        cells_bad[1][1] = Cell(1, 1, CellState.CLUE, clue_letter="A", raw_text="A")
        gs_bad = GameState(
            GameStatus.PLAYING,
            DialogInfo(),
            HudInfo(rules=[RuleId.R2E_PRIME], total_mines=len(mines_5)),
            board=Board(5, 5, cells_bad),
        )
        cons_bad = build_constraints(gs_bad)
        self.assertFalse(all(c.check_complete(_state_from_grid(5, 5, mines_5)) for c in cons_bad))


class TestRealScreenshotsEndToEnd(unittest.TestCase):
    """End-to-end ScreenReader + SolverEngine verification on all 8 new rules2/ boards."""

    def setUp(self) -> None:
        self.reader = ScreenReader()
        self.engine = SolverEngine()

    def test_all_eight_real_boards_exact_forced_moves(self) -> None:
        expected_moves: dict[str, set[tuple[str, int, int, Action]]] = {
            "2xprime-board.png": {
                ("primary", 1, 1, Action.REVEAL),
                ("primary", 1, 3, Action.REVEAL),
                ("primary", 3, 4, Action.REVEAL),
                ("primary", 0, 1, Action.FLAG),
                ("primary", 0, 3, Action.FLAG),
                ("primary", 1, 2, Action.FLAG),
                ("primary", 3, 3, Action.FLAG),
                ("primary", 4, 2, Action.FLAG),
            },
            "2i-board.png": {
                ("primary", 0, 2, Action.REVEAL),
                ("primary", 1, 2, Action.REVEAL),
                ("primary", 2, 2, Action.REVEAL),
                ("primary", 3, 3, Action.REVEAL),
                ("primary", 4, 4, Action.REVEAL),
                ("primary", 0, 3, Action.FLAG),
                ("primary", 0, 4, Action.FLAG),
                ("primary", 2, 4, Action.FLAG),
                ("primary", 3, 2, Action.FLAG),
                ("primary", 4, 2, Action.FLAG),
                ("secondary", 0, 0, Action.SECONDARY_LOCK),
                ("secondary", 0, 1, Action.SECONDARY_LOCK),
                ("secondary", 0, 2, Action.SECONDARY_LOCK),
                ("secondary", 1, 0, Action.SECONDARY_LOCK),
                ("secondary", 2, 1, Action.SECONDARY_LOCK),
                ("secondary", 2, 2, Action.SECONDARY_LOCK),
            },
            "2dprime-board.png": {
                ("primary", 3, 2, Action.REVEAL),
                ("primary", 4, 2, Action.REVEAL),
                ("primary", 0, 0, Action.FLAG),
                ("primary", 0, 2, Action.FLAG),
            },
            "2eprime-board.png": {
                ("primary", 2, 1, Action.REVEAL),
                ("primary", 2, 2, Action.REVEAL),
                ("primary", 4, 1, Action.REVEAL),
                ("primary", 0, 0, Action.FLAG),
                ("primary", 1, 1, Action.FLAG),
                ("primary", 2, 3, Action.FLAG),
                ("primary", 2, 4, Action.FLAG),
                ("primary", 3, 1, Action.FLAG),
                ("primary", 4, 0, Action.FLAG),
                ("primary", 4, 4, Action.FLAG),
            },
            "2z-board.png": {
                ("primary", 1, 2, Action.REVEAL),
                ("primary", 1, 4, Action.REVEAL),
            },
            "2gprime-board.png": {
                ("primary", 0, 2, Action.REVEAL),
                ("primary", 3, 3, Action.REVEAL),
                ("primary", 4, 2, Action.REVEAL),
                ("primary", 4, 3, Action.REVEAL),
                ("primary", 4, 4, Action.REVEAL),
                ("primary", 1, 0, Action.FLAG),
                ("primary", 3, 0, Action.FLAG),
            },
            "2sprime-board.png": {
                ("primary", 3, 0, Action.REVEAL),
                ("primary", 3, 1, Action.REVEAL),
                ("primary", 4, 1, Action.REVEAL),
            },
            "2bprime-board.png": {
                ("primary", 4, 1, Action.REVEAL),
                ("primary", 4, 3, Action.REVEAL),
            },
        }
        for fname, exp in expected_moves.items():
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                moves = self.engine.find_forced_moves(st, find_all=True)
                got = {(m.board_target, m.row, m.col, m.action) for m in moves}
                self.assertEqual(got, exp)

    def test_2i_secondary_board_locked_rejected_and_center_classification(self) -> None:
        # Synthetic 3x3 secondary grid mimicking 2i-rule.png: yellow O, white X, white 7 in center
        cell_sz = 90
        w = cell_sz * 3 + 20
        h = cell_sz * 3 + 20
        img = Image.new("RGB", (w, h), (0, 0, 0))
        draw = ImageDraw.Draw(img)
        xs = [10 + i * cell_sz for i in range(4)]
        ys = [10 + i * cell_sz for i in range(4)]
        for x in xs:
            draw.line((x, ys[0], x, ys[-1]), fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line((xs[0], y, xs[-1], y), fill=(255, 255, 255), width=2)
        grid = GridGeometry(3, 3, xs, ys)

        # (0,0) and (0,1) = yellow O (LOCKED), (2,1) = white X (REJECTED), (1,1) = white 7 (CLUE)
        for r, c in ((0, 0), (0, 1)):
            rect = grid.cell_rect(r, c)
            draw.ellipse(
                (rect.x + 18, rect.y + 18, rect.x + rect.w - 18, rect.y + rect.h - 18),
                outline=(235, 225, 20),
                width=5,
            )
        rx = grid.cell_rect(2, 1)
        draw.line((rx.x + 20, rx.y + 20, rx.x + rx.w - 20, rx.y + rx.h - 20), fill=(255, 255, 255), width=5)
        draw.line((rx.x + rx.w - 20, rx.y + 20, rx.x + 20, rx.y + rx.h - 20), fill=(255, 255, 255), width=5)
        rc = grid.cell_rect(1, 1)
        draw.line((rc.x + 24, rc.y + 20, rc.x + rc.w - 24, rc.y + 20), fill=(255, 255, 255), width=5)
        draw.line((rc.x + rc.w - 24, rc.y + 20, rc.x + 34, rc.y + rc.h - 20), fill=(255, 255, 255), width=5)

        sb = classify_secondary_board(img, grid, rules=[RuleId.R2I])
        self.assertEqual(sb.cell(0, 0).state, CellState.SECONDARY_LOCKED)
        self.assertEqual(sb.cell(0, 1).state, CellState.SECONDARY_LOCKED)
        self.assertEqual(sb.cell(2, 1).state, CellState.SECONDARY_REJECTED)
        self.assertEqual(sb.cell(1, 1).state, CellState.CLUE)
        self.assertEqual(sb.cell(1, 1).clue_value, 7)
        for r in range(3):
            for c in range(3):
                if (r, c) not in ((0, 0), (0, 1), (2, 1), (1, 1)):
                    self.assertEqual(sb.cell(r, c).state, CellState.SECONDARY_UNDECIDED)


class TestFuzzSoundnessAndComposition(unittest.TestCase):
    """Randomized soundness fuzzing for all 8 new rules and multi-rule compositions."""

    def setUp(self) -> None:
        self.engine = SolverEngine()

    def _assert_sound_forced_moves(
        self,
        gs: GameState,
        mines: set[tuple[int, int]],
        excl_offset: tuple[int, int] | None = None,
    ) -> list:
        moves = self.engine.find_forced_moves(gs, find_all=True)
        for mv in moves:
            if mv.board_target == "primary":
                if mv.action == Action.FLAG:
                    self.assertIn((mv.row, mv.col), mines, f"Wrong FLAG at {mv}")
                elif mv.action == Action.REVEAL:
                    self.assertNotIn((mv.row, mv.col), mines, f"Wrong REVEAL at {mv}")
            else:
                assert excl_offset is not None
                er, ec = excl_offset[0] + 1, excl_offset[1] + 1
                if mv.action == Action.SECONDARY_REJECT:
                    self.assertEqual((mv.row, mv.col), (er, ec), f"Wrong SEC_REJECT at {mv}")
                elif mv.action == Action.SECONDARY_LOCK:
                    self.assertNotEqual((mv.row, mv.col), (er, ec), f"Wrong SEC_LOCK at {mv}")
        return moves

    def _gen_2gprime_mines(self, rng: random.Random, rows: int, cols: int, groups: int) -> set[tuple[int, int]] | None:
        mines: set[tuple[int, int]] = set()
        for _ in range(groups):
            placed = False
            for _attempt in range(120):
                sr, sc = rng.randrange(rows), rng.randrange(cols)
                if (sr, sc) in mines:
                    continue
                if any((sr + dr, sc + dc) in mines for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))):
                    continue
                comp = {(sr, sc)}
                while len(comp) < 3:
                    cands = [
                        (r + dr, c + dc)
                        for (r, c) in comp
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < rows
                        and 0 <= c + dc < cols
                        and (r + dr, c + dc) not in comp
                        and (r + dr, c + dc) not in mines
                        and not any(
                            (r + dr + ar, c + dc + ac) in mines
                            for ar, ac in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        )
                    ]
                    if not cands:
                        break
                    comp.add(rng.choice(cands))
                if len(comp) == 3:
                    mines |= comp
                    placed = True
                    break
            if not placed:
                return None
        return mines

    def _gen_2bprime_mines(self, rng: random.Random, rows: int, cols: int, k: int) -> set[tuple[int, int]] | None:
        for _ in range(80):
            chains = [[r] for r in rng.sample(range(rows), k)]
            ok = True
            for _c in range(1, cols):
                used: set[int] = set()
                nxt = []
                for ch in chains:
                    opts = [ch[-1] + d for d in (-1, 1) if 0 <= ch[-1] + d < rows and (ch[-1] + d) not in used]
                    if not opts:
                        ok = False
                        break
                    r_next = rng.choice(opts)
                    used.add(r_next)
                    nxt.append(r_next)
                if not ok:
                    break
                for ch, r_next in zip(chains, nxt):
                    ch.append(r_next)
            if ok:
                return {(r, c) for ch in chains for c, r in enumerate(ch)}
        return None

    def _gen_2sprime_mines(self, rng: random.Random, rows: int, cols: int) -> set[tuple[int, int]]:
        cons = SegmentPrime2SConstraint(rows, cols)
        mines: set[tuple[int, int]] = set()
        for r in range(rows):
            mask, _ = rng.choice(cons.valid_masks)
            for c in range(cols):
                if (mask >> c) & 1:
                    mines.add((r, c))
        return mines

    def _gen_2z_mines(self, rng: random.Random, rows: int, cols: int, parity: int = 1) -> set[tuple[int, int]]:
        mines: set[tuple[int, int]] = set()
        for r in range(rows):
            c_cols = [c for c in range(cols) if (r + c) % 2 == parity]
            u_cols = [c for c in range(cols) if (r + c) % 2 != parity]
            k = rng.randint(0, min(len(c_cols), len(u_cols)))
            for c in rng.sample(c_cols, k) + rng.sample(u_cols, k):
                mines.add((r, c))
        return mines

    def test_fuzz_all_eight_rules_and_combinations(self) -> None:
        rng = random.Random(20261229)

        # 1. [2G'] Group' (size 3)
        for _ in range(12):
            mines = self._gen_2gprime_mines(rng, 5, 5, 3)
            self.assertIsNotNone(mines)
            safe_cells = [(r, c) for r in range(5) for c in range(5) if (r, c) not in mines]
            rev = set(rng.sample(safe_cells, rng.randint(5, 10)))
            gs = _make_state([RuleId.R2G_PRIME], 5, 5, mines, rev, rng=rng)
            self._assert_sound_forced_moves(gs, mines)

        # 2. [2B'] Bridge' (diagonal chains, 5x5 k=2 and 7x7 k=3)
        for rows, cols, k in ((5, 5, 2), (6, 6, 2), (7, 7, 3)):
            for _ in range(5):
                mines = self._gen_2bprime_mines(rng, rows, cols, k)
                self.assertIsNotNone(mines)
                safe_cells = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in mines]
                rev = set(rng.sample(safe_cells, max(4, len(safe_cells) // 3)))
                gs = _make_state([RuleId.R2B_PRIME], rows, cols, mines, rev, rng=rng)
                self._assert_sound_forced_moves(gs, mines)

        # 3. [2S'] Segment'
        for _ in range(12):
            mines = self._gen_2sprime_mines(rng, 5, 5)
            safe_cells = [(r, c) for r in range(5) for c in range(5) if (r, c) not in mines]
            rev = set(rng.sample(safe_cells, min(len(safe_cells), rng.randint(5, 10))))
            gs = _make_state([RuleId.R2S_PRIME], 5, 5, mines, rev, rng=rng)
            self._assert_sound_forced_moves(gs, mines)

        # 4. [2Z] Zero-sum
        for parity in (0, 1):
            for _ in range(6):
                mines = self._gen_2z_mines(rng, 5, 5, parity=parity)
                safe_cells = [(r, c) for r in range(5) for c in range(5) if (r, c) not in mines]
                rev = set(rng.sample(safe_cells, min(len(safe_cells), rng.randint(5, 10))))
                gs = _make_state([RuleId.R2Z], 5, 5, mines, rev, coloring_parity=parity, rng=rng)
                self._assert_sound_forced_moves(gs, mines)

        # 5. [2D'] Deviation' + combined [2D'][2M], [2D'][2X'], [2D'][2E']
        for combo in (
            [RuleId.R2D_PRIME],
            [RuleId.R2D_PRIME, RuleId.R2M],
            [RuleId.R2D_PRIME, RuleId.R2X_PRIME],
            [RuleId.R2D_PRIME, RuleId.R2E_PRIME],
        ):
            for _ in range(6):
                all_cells = [(r, c) for r in range(5) for c in range(5)]
                mines = set(rng.sample(all_cells, 9))
                safe_cells = [p for p in all_cells if p not in mines]
                rev = set(rng.sample(safe_cells, rng.randint(8, 12)))
                gs = _make_state(combo, 5, 5, mines, rev, rng=rng)
                self._assert_sound_forced_moves(gs, mines)

        # 6. [2X'] Cross' + [2G'][2X']
        for _ in range(10):
            mines = self._gen_2gprime_mines(rng, 5, 5, 3)
            self.assertIsNotNone(mines)
            safe_cells = [(r, c) for r in range(5) for c in range(5) if (r, c) not in mines]
            rev = set(rng.sample(safe_cells, rng.randint(7, 11)))
            gs = _make_state([RuleId.R2G_PRIME, RuleId.R2X_PRIME], 5, 5, mines, rev, rng=rng)
            self._assert_sound_forced_moves(gs, mines)

        # 7. [2I] Incompleteness + [2I][2M]
        all_offsets = [(dr, dc) for _s, dr, dc in OUTER_OFFSETS]
        for combo in ([RuleId.R2I], [RuleId.R2I, RuleId.R2M]):
            for _ in range(6):
                all_cells = [(r, c) for r in range(5) for c in range(5)]
                mines = set(rng.sample(all_cells, 9))
                safe_cells = [p for p in all_cells if p not in mines]
                rev = set(rng.sample(safe_cells, rng.randint(7, 11)))
                excl = rng.choice(all_offsets)
                gs = _make_state(combo, 5, 5, mines, rev, excl_offset=excl, rng=rng)
                self._assert_sound_forced_moves(gs, mines, excl_offset=excl)

        # 8. [2E'] Self-Referential + [2E'][2M]
        for combo in ([RuleId.R2E_PRIME], [RuleId.R2E_PRIME, RuleId.R2M]):
            for _ in range(8):
                all_cells = [(r, c) for r in range(5) for c in range(5)]
                mines = set(rng.sample(all_cells, 10))
                safe_cells = [p for p in all_cells if p not in mines]
                rev = set(rng.sample(safe_cells, rng.randint(7, 11)))
                gs = _make_state(combo, 5, 5, mines, rev, rng=rng)
                self._assert_sound_forced_moves(gs, mines)


if __name__ == "__main__":
    unittest.main()
