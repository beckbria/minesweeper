"""Comprehensive tests for MV2 multi-rule (+, &, +&) solver and vision composition."""

from __future__ import annotations

import math
import random
import time
import unittest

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
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    SolverState,
    UnsupportedRuleError,
)
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules import build_constraints
from mv_solver.vision.board_detector import detect_grids
from mv_solver.vision.cell_classifier import classify_board
from mv_solver.vision.glyphs import get_glyph_bank


def _neigh8(rows: int, cols: int, r: int, c: int) -> list[tuple[int, int]]:
    return [
        (r + dr, c + dc)
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr or dc) and 0 <= r + dr < rows and 0 <= c + dc < cols
    ]


def _dev_scope(rows: int, cols: int, r: int, c: int) -> list[tuple[int, int]]:
    return [
        (rr, cc)
        for rr in range(r - 2, r + 1)
        for cc in range(c - 1, c + 2)
        if 0 <= rr < rows and 0 <= cc < cols
    ]


def _area_sum(rows: int, cols: int, mines: set[tuple[int, int]], r: int, c: int) -> int:
    # Build 4-connected mine components
    comp_id: dict[tuple[int, int], int] = {}
    comp_sizes: list[int] = []
    for cell in mines:
        if cell in comp_id:
            continue
        cid = len(comp_sizes)
        stack = [cell]
        comp_id[cell] = cid
        sz = 0
        while stack:
            cr, cc = stack.pop()
            sz += 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nb = (cr + dr, cc + dc)
                if nb in mines and nb not in comp_id:
                    comp_id[nb] = cid
                    stack.append(nb)
        comp_sizes.append(sz)
    seen = {
        comp_id[(r + dr, c + dc)]
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if (r + dr, c + dc) in comp_id
    }
    return sum(comp_sizes[cid] for cid in seen)


def _is_colored(r: int, c: int) -> bool:
    return (r + c) % 2 == 1


def _compute_base_value(
    rules: set[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    r: int,
    c: int,
) -> int | tuple[int, int]:
    has_2a = RuleId.R2A in rules
    has_2x = RuleId.R2X in rules
    has_2d = RuleId.R2D in rules
    has_2m = RuleId.R2M in rules

    if has_2a:
        v = _area_sum(rows, cols, mines, r, c)
        return v % 3 if has_2m else v

    scope = _dev_scope(rows, cols, r, c) if has_2d else _neigh8(rows, cols, r, c)
    if has_2x:
        cm = sum(1 for nr, nc in scope if (nr, nc) in mines and _is_colored(nr, nc))
        um = sum(1 for nr, nc in scope if (nr, nc) in mines and not _is_colored(nr, nc))
        if has_2m:
            cm %= 3
            um %= 3
        return (min(cm, um), max(cm, um))

    cnt = sum(1 for nb in scope if nb in mines)
    return cnt % 3 if has_2m else cnt


def _make_combined_state(
    rules: list[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    revealed: set[tuple[int, int]],
    *,
    flagged: set[tuple[int, int]] | None = None,
    cipher: list[int] | None = None,
    liars: set[tuple[int, int]] | None = None,
    liar_deltas: dict[tuple[int, int], int] | None = None,
    sec_rej: set[tuple[int, int]] | None = None,
    sec_lock: set[tuple[int, int]] | None = None,
    decode_locked: bool = False,
) -> GameState:
    rule_set = set(rules)
    has_2e = RuleId.R2E in rule_set
    has_2l = RuleId.R2L in rule_set
    has_2x = RuleId.R2X in rule_set
    has_2m = RuleId.R2M in rule_set
    has_coloring = RuleId.R2X in rule_set or RuleId.R2F in rule_set
    flg = flagged or set()
    srej = sec_rej or set()
    slock = sec_lock or set()
    liar_set = liars or set()
    deltas = liar_deltas or {}

    d2l: dict[int, str] = {}
    k = 0
    if has_2e:
        assert cipher is not None
        k = len(cipher)
        d2l = {d: chr(ord("A") + l) for l, d in enumerate(cipher)}
    elif has_2l:
        k = rows

    pcells: list[list[Cell]] = []
    for r in range(rows):
        row: list[Cell] = []
        for c in range(cols):
            col_flag = has_coloring and _is_colored(r, c)
            if (r, c) in flg:
                row.append(Cell(r, c, CellState.FLAG, colored=col_flag))
                continue
            if (r, c) not in revealed:
                row.append(Cell(r, c, CellState.UNREVEALED, colored=col_flag))
                continue
            base = _compute_base_value(rule_set, rows, cols, mines, r, c)
            if has_2x:
                assert isinstance(base, tuple)
                a, b = base
                if has_2e:
                    toks: list[str] = []
                    for dv in (a, b):
                        lt = d2l[dv]
                        li = ord(lt) - ord("A")
                        if decode_locked and (dv, li) in slock:
                            toks.append(str(dv))
                        else:
                            toks.append(lt)
                    pair_ints = (
                        (int(toks[0]), int(toks[1]))
                        if toks[0].isdigit() and toks[1].isdigit()
                        else None
                    )
                    row.append(
                        Cell(
                            r,
                            c,
                            CellState.CLUE,
                            clue_pair=pair_ints,
                            clue_pair_tokens=(toks[0], toks[1]),
                            raw_text=f"{toks[0]}{toks[1]}",
                            colored=col_flag,
                        )
                    )
                elif has_2l:
                    is_liar = (r, c) in liar_set
                    if is_liar:
                        d = deltas.get((r, c), 1)
                        max_d = 2 if has_2m else 4
                        if 0 <= a + d <= max_d:
                            la, lb = a + d, b
                        elif 0 <= a - d <= max_d:
                            la, lb = a - d, b
                        elif 0 <= b + d <= max_d:
                            la, lb = a, b + d
                        else:
                            la, lb = a, b - d
                        pair_val = (min(la, lb), max(la, lb))
                    else:
                        pair_val = (a, b)
                    marked = (r, c) in slock
                    row.append(
                        Cell(
                            r,
                            c,
                            CellState.CLUE,
                            clue_pair=pair_val,
                            raw_text=f"{pair_val[0]}{pair_val[1]}±" if marked else f"{pair_val[0]}{pair_val[1]}",
                            colored=col_flag,
                            liar_marked=marked,
                        )
                    )
                else:
                    row.append(
                        Cell(
                            r,
                            c,
                            CellState.CLUE,
                            clue_pair=(a, b),
                            raw_text=f"{a}{b}",
                            colored=col_flag,
                        )
                    )
            else:
                assert isinstance(base, int)
                if has_2e:
                    lt = d2l[base]
                    li = ord(lt) - ord("A")
                    if decode_locked and (base, li) in slock:
                        row.append(
                            Cell(
                                r,
                                c,
                                CellState.CLUE,
                                clue_value=base,
                                raw_text=str(base),
                                colored=col_flag,
                            )
                        )
                    else:
                        row.append(
                            Cell(
                                r,
                                c,
                                CellState.CLUE,
                                clue_letter=lt,
                                raw_text=lt,
                                colored=col_flag,
                            )
                        )
                elif has_2l:
                    is_liar = (r, c) in liar_set
                    if is_liar:
                        d = deltas.get((r, c), 1)
                        max_d = 2 if has_2m else 64
                        if 0 <= base + d <= max_d:
                            val = base + d
                        else:
                            val = base - d
                    else:
                        val = base
                    marked = (r, c) in slock
                    row.append(
                        Cell(
                            r,
                            c,
                            CellState.CLUE,
                            clue_value=val,
                            raw_text=f"{val}±" if marked else str(val),
                            colored=col_flag,
                            liar_marked=marked,
                        )
                    )
                else:
                    row.append(
                        Cell(
                            r,
                            c,
                            CellState.CLUE,
                            clue_value=base,
                            raw_text=str(base),
                            colored=col_flag,
                        )
                    )
        pcells.append(row)

    sec_board = None
    if has_2e or has_2l:
        scells: list[list[Cell]] = []
        for r in range(k):
            srow: list[Cell] = []
            for c in range(k):
                if (r, c) in slock:
                    srow.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
                elif (r, c) in srej:
                    srow.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
                else:
                    srow.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
            scells.append(srow)
        sec_board = Board(k, k, scells)

    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=HudInfo(
            rules=list(rules),
            has_coloring=has_coloring,
            total_mines=len(mines),
            remaining_mines=len(mines) - len(flg),
            remaining_cells=rows * cols - len(revealed) - len(flg),
        ),
        board=Board(rows, cols, pcells, is_checkerboard=has_coloring),
        secondary_board=sec_board,
    )


class TestCombinedMV2RegressionAndGuards(unittest.TestCase):
    def test_2e_2x_5x10_10_740_regression(self) -> None:
        """Exact initial board from user failure report [2E][2X][@c]5x10-10-740."""
        pcells: list[list[Cell]] = []
        for r in range(5):
            row: list[Cell] = []
            for c in range(5):
                row.append(Cell(r, c, CellState.UNREVEALED, colored=_is_colored(r, c)))
            pcells.append(row)
        pcells[0][3] = Cell(
            0, 3, CellState.CLUE, clue_pair_tokens=("A", "D"), raw_text="AD", colored=True
        )
        pcells[0][4] = Cell(
            0, 4, CellState.CLUE, clue_pair_tokens=("A", "D"), raw_text="AD", colored=False
        )
        pcells[3][0] = Cell(
            3, 0, CellState.CLUE, clue_pair_tokens=("E", "E"), raw_text="EE", colored=True
        )
        scells = [
            [Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".") for c in range(5)]
            for r in range(5)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2X, RuleId.R2E],
                has_coloring=True,
                total_mines=10,
                remaining_mines=10,
                remaining_cells=22,
                puzzle_id="[2E][2X][@c]5x10-10-740",
            ),
            board=Board(5, 5, pcells, is_checkerboard=True),
            secondary_board=Board(5, 5, scells),
        )
        ascii_board = gs.board.to_ascii()
        self.assertIn("AD", ascii_board)
        self.assertIn("EE", ascii_board)

        solver = SolverEngine(default_node_limit=100_000)
        moves = solver.find_forced_moves(gs, find_all=True)
        pri_moves = {(m.row, m.col): m.action for m in moves if m.board_target == "primary"}
        sec_locks = {(m.row, m.col) for m in moves if m.action == Action.SECONDARY_LOCK}
        sec_rejs = {(m.row, m.col) for m in moves if m.action == Action.SECONDARY_REJECT}

        self.assertEqual(pri_moves[(0, 2)], Action.REVEAL)
        self.assertEqual(pri_moves[(1, 2)], Action.REVEAL)
        self.assertEqual(pri_moves[(2, 1)], Action.FLAG)
        self.assertEqual(pri_moves[(4, 1)], Action.FLAG)
        self.assertEqual(sec_locks, {(2, 4)})  # E = 2
        self.assertGreaterEqual(len(sec_rejs), 14)

        # Verify every single move is proven UNSAT under the opposite assumption
        sstate, cons = solver._init_state(gs)
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, assumptions=[(mv.row * 5 + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, sec_assumptions=[(mv.row * 5 + mv.col, alt)]
                )
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_2l_2p_8x16_26_682_regression(self) -> None:
        """Exact initial board from user failure report [2L][2P]8x16-26-682."""
        pcells = [[Cell(r, c, CellState.UNREVEALED) for c in range(8)] for r in range(8)]
        clues = {
            (0, 0): (1, "1?"),
            (0, 7): (8, "2√2?"),
            (1, 2): (4, "2?"),
            (1, 5): (4, "2?"),
            (2, 5): (1, "1?"),
            (3, 5): (1, "1?"),
            (4, 0): (4, "2?"),
            (4, 6): (2, "√2?"),
            (7, 2): (16, "4?"),
        }
        for (r, c), (psq, txt) in clues.items():
            pcells[r][c] = Cell(r, c, CellState.CLUE, product_sq=psq, raw_text=txt)
        scells = [
            [Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".") for c in range(8)]
            for r in range(8)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2P, RuleId.R2L],
                has_coloring=False,
                total_mines=26,
                remaining_mines=26,
                remaining_cells=55,
                puzzle_id="[2L][2P]8x16-26-682",
            ),
            board=Board(8, 8, pcells),
            secondary_board=Board(8, 8, scells),
        )
        solver = SolverEngine(default_node_limit=100_000)
        moves = solver.find_forced_moves(gs, find_all=True)
        pri_moves = {(m.row, m.col): m.action for m in moves if m.board_target == "primary"}
        sec_rejs = {(m.row, m.col) for m in moves if m.action == Action.SECONDARY_REJECT}

        self.assertEqual(pri_moves[(0, 6)], Action.REVEAL)
        self.assertEqual(pri_moves[(1, 7)], Action.REVEAL)
        self.assertEqual(pri_moves[(1, 6)], Action.FLAG)
        self.assertEqual(pri_moves[(3, 4)], Action.FLAG)
        self.assertEqual(pri_moves[(4, 7)], Action.REVEAL)
        self.assertEqual(pri_moves[(5, 6)], Action.REVEAL)
        # Pure radicals (0,7) and (4,6), forced mine (1,6), and truth-teller (3,5) cannot be liars
        self.assertTrue({(0, 7), (4, 6), (1, 6), (3, 5)}.issubset(sec_rejs))

        # Verify every returned move is mathematically proven UNSAT under its opposite
        sstate, cons = solver._init_state(gs)
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, assumptions=[(mv.row * 8 + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, sec_assumptions=[(mv.row * 8 + mv.col, alt)]
                )
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_2f_2l_2p_8x8_fast_forced_moves_regression(self) -> None:
        """Regression for [2F][2L][2P][@c]8x16-26-19: must solve quickly without stalling."""
        pcells = [
            [Cell(r, c, CellState.UNREVEALED, colored=((r + c) % 2 == 1)) for c in range(8)]
            for r in range(8)
        ]
        clues: dict[tuple[int, int], tuple[int, str]] = {
            (0, 3): (4, "2?"),
            (0, 4): (8, "2√2"),
            (0, 5): (10, "√10?"),
            (1, 4): (4, "2?"),
            (4, 1): (4, "2?"),
            (5, 1): (1, "1?"),
            (6, 5): (1, "1?"),
            (7, 6): (4, "2?"),
        }
        for (r, c), (psq, txt) in clues.items():
            pcells[r][c] = Cell(
                r, c, CellState.CLUE, product_sq=psq, raw_text=txt, colored=((r + c) % 2 == 1)
            )
        for r, c in ((3, 6), (4, 3), (6, 1)):
            pcells[r][c] = Cell(
                r, c, CellState.HIDDEN_CLUE, raw_text="?", colored=((r + c) % 2 == 1)
            )
        scells = [
            [Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".") for c in range(8)]
            for r in range(8)
        ]
        for r, c in ((0, 4), (3, 6), (4, 3), (5, 0), (5, 2), (6, 1)):
            scells[r][c] = Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X")

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2F, RuleId.R2P, RuleId.R2L],
                has_coloring=True,
                total_mines=26,
                remaining_mines=26,
                remaining_cells=53,
                puzzle_id="[2F][2L][2P][@c]8x16-26-19",
            ),
            board=Board(8, 8, pcells, is_checkerboard=True),
            secondary_board=Board(8, 8, scells),
        )
        solver = SolverEngine(default_node_limit=200_000)
        t0 = time.monotonic()
        moves = solver.find_forced_moves(gs, find_all=True)
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 5.0, f"[2F][2L][2P] regression took too long: {elapsed:.2f}s")

        pri_moves = {(m.row, m.col): m.action for m in moves if m.board_target == "primary"}
        sec_rejs = {(m.row, m.col) for m in moves if m.action == Action.SECONDARY_REJECT}
        self.assertEqual(pri_moves[(0, 7)], Action.REVEAL)
        self.assertEqual(pri_moves[(2, 5)], Action.REVEAL)
        self.assertEqual(pri_moves[(0, 6)], Action.REVEAL)
        self.assertEqual(pri_moves[(1, 3)], Action.FLAG)
        self.assertEqual(pri_moves[(1, 6)], Action.FLAG)
        self.assertTrue({(0, 5), (0, 1), (1, 3), (1, 6)}.issubset(sec_rejs))

        # Verify every returned move is mathematically proven UNSAT under its opposite
        sstate, cons = solver._init_state(gs)
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, assumptions=[(mv.row * 8 + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, sec_assumptions=[(mv.row * 8 + mv.col, alt)]
                )
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_2e_2hash_5x10_10_153_regression(self) -> None:
        """Exact initial board from user report [2E][2#][@c]5x10-10-153."""
        pcells = [
            [Cell(r, c, CellState.UNREVEALED, colored=((r + c) % 2 == 1)) for c in range(5)]
            for r in range(5)
        ]
        pcells[0][0] = Cell(0, 0, CellState.HIDDEN_CLUE, raw_text="?", colored=False)
        pcells[0][4] = Cell(
            0, 4, CellState.CLUE, clue_pair_tokens=("C", "D"), cell_rule=RuleId.R2X,
            cell_rules=(RuleId.R2X,), raw_text="CD_2X", colored=False,
        )
        pcells[1][0] = Cell(
            1, 0, CellState.CLUE, clue_value=1, cell_rule=RuleId.R2M,
            cell_rules=(RuleId.R2M,), raw_text="1_2M", colored=True,
        )
        pcells[1][1] = Cell(
            1, 1, CellState.CLUE, clue_letter="A", cell_rule=RuleId.V,
            cell_rules=(RuleId.V,), raw_text="A_V", colored=False,
        )
        pcells[1][2] = Cell(
            1, 2, CellState.CLUE, clue_value=2, cell_rule=RuleId.R2M,
            cell_rules=(RuleId.R2M,), raw_text="2_2M", colored=True,
        )
        pcells[3][2] = Cell(
            3, 2, CellState.CLUE, clue_letter="B", cell_rule=RuleId.R2D,
            cell_rules=(RuleId.R2D,), raw_text="B_2D", colored=True,
        )
        pcells[4][0] = Cell(
            4, 0, CellState.CLUE, clue_pair_tokens=("C", "E"), cell_rule=RuleId.R2X,
            cell_rules=(RuleId.R2X,), raw_text="CE_2X", colored=False,
        )
        pcells[4][2] = Cell(
            4, 2, CellState.CLUE, clue_letter="A", cell_rule=RuleId.R2D,
            cell_rules=(RuleId.R2D,), raw_text="A_2D", colored=False,
        )
        scells = [
            [Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".") for c in range(5)]
            for r in range(5)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2E, RuleId.R2HASH],
                has_coloring=True,
                total_mines=10,
                remaining_mines=10,
                remaining_cells=17,
                puzzle_id="[2E][2#][@c]5x10-10-153",
            ),
            board=Board(5, 5, pcells, is_checkerboard=True),
            secondary_board=Board(5, 5, scells),
        )
        solver = SolverEngine()
        moves = solver.find_forced_moves(gs, find_all=True)
        sec_rejs = {(m.row, m.col) for m in moves if m.action == Action.SECONDARY_REJECT}
        sec_locks = {(m.row, m.col) for m in moves if m.action == Action.SECONDARY_LOCK}
        pri_moves = {(m.row, m.col): m.action for m in moves if m.board_target == "primary"}

        # C, D, E must each be <= 2 (so rows 3 and 4 are rejected for cols 2, 3, 4)
        for col in (2, 3, 4):
            self.assertIn((3, col), sec_rejs)
            self.assertIn((4, col), sec_rejs)
        # Full cipher deduced: E=0, C=1, D=2, A=3, B=4
        self.assertEqual(sec_locks, {(0, 4), (1, 2), (2, 3), (3, 0), (4, 1)})
        self.assertEqual(pri_moves[(4, 1)], Action.REVEAL)
        self.assertEqual(pri_moves[(4, 3)], Action.REVEAL)
        self.assertEqual(pri_moves[(0, 3)], Action.FLAG)
        self.assertEqual(pri_moves[(1, 3)], Action.FLAG)
        self.assertEqual(pri_moves[(1, 4)], Action.FLAG)

        # Verify every returned move is mathematically proven UNSAT under its opposite
        sstate, cons = solver._init_state(gs)
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, assumptions=[(mv.row * 5 + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, sec_assumptions=[(mv.row * 5 + mv.col, alt)]
                )
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_standalone_2hash_mixed_mv2_rules(self) -> None:
        """Verify standalone [2#] solver supports mixed V, 2M, 2D, 2X, 2A, 2P per-cell clues."""
        rows, cols = 4, 4
        mines = {(0, 1), (0, 2), (2, 0), (3, 3)}
        pcells = [
            [Cell(r, c, CellState.UNREVEALED, colored=((r + c) % 2 == 1)) for c in range(cols)]
            for r in range(rows)
        ]
        # (0, 0): V -> 1 mine ((0, 1))
        pcells[0][0] = Cell(0, 0, CellState.CLUE, clue_value=1, cell_rule=RuleId.V, cell_rules=(RuleId.V,), colored=False)
        # (1, 1): 2D (3x3 centered at (0, 1)) -> 2 mines ((0, 1), (0, 2))
        pcells[1][1] = Cell(1, 1, CellState.CLUE, clue_value=2, cell_rule=RuleId.R2D, cell_rules=(RuleId.R2D,), colored=False)
        # (1, 2): 2X -> colored mines {(0,1),(2,0)}? No, 8-nbs of (1,2): (0,1)=c,(0,2)=u -> (1, 1)
        pcells[1][2] = Cell(1, 2, CellState.CLUE, clue_pair=(1, 1), cell_rule=RuleId.R2X, cell_rules=(RuleId.R2X,), colored=True)
        # (2, 1): 2M -> 8-nbs of (2,1) has (2,0) -> 1 mod 3
        pcells[2][1] = Cell(2, 1, CellState.CLUE, clue_value=1, cell_rule=RuleId.R2M, cell_rules=(RuleId.R2M,), colored=True)
        # (2, 2): 2P -> nearest mines from (2,2): (3,3) d^2=2, (0,2) d^2=4 & (2,0) d^2=4 -> prod_sq=8
        pcells[2][2] = Cell(2, 2, CellState.CLUE, product_sq=8, cell_rule=RuleId.R2P, cell_rules=(RuleId.R2P,), colored=False)
        # (1, 0): 2A -> orthogonally adjacent mine region is {(2, 0)} (size 1)
        pcells[1][0] = Cell(1, 0, CellState.CLUE, clue_value=1, cell_rule=RuleId.R2A, cell_rules=(RuleId.R2A,), colored=True)

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2HASH], has_coloring=True, total_mines=len(mines)),
            board=Board(rows, cols, pcells, is_checkerboard=True),
        )
        solver = SolverEngine()
        cons = build_constraints(gs)
        st = SolverState(rows, cols, total_mines=len(mines))
        for r in range(rows):
            for c in range(cols):
                st.assign(r * cols + c, MINE if (r, c) in mines else SAFE)
        for co in cons:
            self.assertTrue(co.check_complete(st), f"{type(co).__name__} rejected valid ground truth")
        moves = solver.find_forced_moves(gs, find_all=True)
        self.assertTrue(moves)
        for mv in moves:
            pos = (mv.row, mv.col)
            if mv.action == Action.FLAG:
                self.assertIn(pos, mines)
            elif mv.action == Action.REVEAL:
                self.assertNotIn(pos, mines)

    def test_2e_2hash_with_encrypted_2p_radical_regression(self) -> None:
        """Regression for [2E][2#][@c]7x14-20-567 with encrypted √G [2P] and unencrypted 1 [2P]."""
        rows, cols = 7, 7
        cells = [
            [Cell(r, c, CellState.UNREVEALED, colored=((r + c) % 2 == 1)) for c in range(cols)]
            for r in range(rows)
        ]

        def put(r: int, c: int, **kw) -> None:
            kw["colored"] = (r + c) % 2 == 1
            cells[r][c] = Cell(r, c, **kw)

        put(0, 2, state=CellState.CLUE, clue_pair_tokens=("B", "B"), cell_rule=RuleId.R2X, cell_rules=(RuleId.R2X,), raw_text="BB_2X")
        put(1, 2, state=CellState.CLUE, product_sq=1, product_tokens=("1", "1"), cell_rule=RuleId.R2P, cell_rules=(RuleId.R2P,), raw_text="1_2P")
        put(2, 3, state=CellState.CLUE, clue_letter="F", cell_rule=RuleId.R2D, cell_rules=(RuleId.R2D,), raw_text="F_2D")
        put(3, 2, state=CellState.CLUE, clue_pair_tokens=("G", "G"), cell_rule=RuleId.R2X, cell_rules=(RuleId.R2X,), raw_text="GG_2X")
        put(4, 5, state=CellState.CLUE, clue_letter="D", cell_rule=RuleId.R2A, cell_rules=(RuleId.R2A,), raw_text="D_2A")
        put(5, 2, state=CellState.HIDDEN_CLUE, raw_text="?")
        put(5, 6, state=CellState.CLUE, clue_pair_tokens=("B", "F"), cell_rule=RuleId.R2X, cell_rules=(RuleId.R2X,), raw_text="BF_2X")
        put(6, 0, state=CellState.CLUE, clue_letter="E", cell_rule=RuleId.R2D, cell_rules=(RuleId.R2D,), raw_text="E_2D")
        put(6, 2, state=CellState.CLUE, clue_letter="E", cell_rule=RuleId.R2D, cell_rules=(RuleId.R2D,), raw_text="E_2D")
        put(6, 3, state=CellState.CLUE, product_tokens=("1", "G"), cell_rule=RuleId.R2P, cell_rules=(RuleId.R2P,), raw_text="√G_2P")

        scells = [
            [Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".") for c in range(7)]
            for r in range(7)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2E, RuleId.R2HASH],
                has_coloring=True,
                total_mines=20,
                puzzle_id="[2E][2#][@c]7x14-20-567",
            ),
            board=Board(rows, cols, cells, is_checkerboard=True),
            secondary_board=Board(7, 7, scells),
        )
        solver = SolverEngine()
        moves = solver.find_forced_moves(gs, find_all=True)
        # √G [2P] restricts G to {2, 5} and GG [2X] restricts G <= 4 => G=2 (sec row=2, col=6)
        self.assertIn(
            (2, 6, Action.SECONDARY_LOCK, "secondary"),
            {(m.row, m.col, m.action, m.board_target) for m in moves},
        )
        # With G=2 (√2 at (6,3)) and (5,2)='?' safe, diagonal (5,4) must be a mine
        self.assertIn(
            (5, 4, Action.FLAG, "primary"),
            {(m.row, m.col, m.action, m.board_target) for m in moves},
        )
        # Every forced move must have no counterexample witness
        st, cons = solver._init_state(gs)
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(st, cons, assumptions=[(mv.row * cols + mv.col, alt)])
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(st, cons, sec_assumptions=[(mv.row * 7 + mv.col, alt)])
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_2e_2p_5x10_10_896_unsimplified_radical_regression(self) -> None:
        """Regression for [2E][2P]5x10-10-896 where √D has unsimplified radicand D=4 (√4 = 2)."""
        smap = {
            ".": CellState.SECONDARY_UNDECIDED,
            "X": CellState.SECONDARY_REJECTED,
            "O": CellState.SECONDARY_LOCKED,
        }

        def make_sec(rows_s: list[str]) -> Board:
            return Board(5, 5, [[Cell(r, c, smap[rows_s[r][c]]) for c in range(5)] for r in range(5)])

        # Step 1 (initial board): C is forced to 2, (1,4) safe, (3,1) mine
        c1 = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        c1[0][3] = Cell(0, 3, CellState.CLUE, product_tokens=("C", "1"), raw_text="C")
        c1[1][2] = Cell(1, 2, CellState.CLUE, product_tokens=("1", "C"), raw_text="√C")
        c1[2][0] = Cell(2, 0, CellState.CLUE, product_tokens=("1", "C"), raw_text="√C")
        c1[2][4] = Cell(2, 4, CellState.HIDDEN_CLUE)
        c1[4][0] = Cell(4, 0, CellState.HIDDEN_CLUE)
        c1[4][1] = Cell(4, 1, CellState.CLUE, product_tokens=("1", "C"), raw_text="√C")
        c1[4][2] = Cell(4, 2, CellState.HIDDEN_CLUE)
        c1[4][4] = Cell(4, 4, CellState.HIDDEN_CLUE)
        gs1 = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2P, RuleId.R2E],
                total_mines=10,
                remaining_mines=10,
                remaining_cells=17,
                puzzle_id="[2E][2P]5x10-10-896",
            ),
            board=Board(5, 5, c1),
            secondary_board=make_sec(["OXXXX", "X....", "X....", "X....", "X...."]),
        )
        solver = SolverEngine()
        m1 = {(m.row, m.col, m.action, m.board_target) for m in solver.find_forced_moves(gs1, find_all=True)}
        self.assertIn((2, 2, Action.SECONDARY_LOCK, "secondary"), m1)
        self.assertIn((1, 4, Action.REVEAL, "primary"), m1)
        self.assertIn((3, 1, Action.FLAG, "primary"), m1)

        # Step 2 (after revealing (0,2)=√D with A=0 and C=2 locked): D must be 4 (√4 = 2)
        c2 = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        c2[0][2] = Cell(0, 2, CellState.CLUE, product_tokens=("1", "D"), raw_text="√D")
        c2[0][3] = Cell(0, 3, CellState.CLUE, product_sq=4, product_tokens=("2", "1"), raw_text="2")
        c2[1][2] = Cell(1, 2, CellState.CLUE, product_sq=2, product_tokens=("1", "2"), raw_text="√2")
        c2[1][4] = Cell(1, 4, CellState.CLUE, product_sq=2, product_tokens=("1", "2"), raw_text="√2")
        c2[2][0] = Cell(2, 0, CellState.CLUE, product_sq=2, product_tokens=("1", "2"), raw_text="√2")
        c2[2][3] = Cell(2, 3, CellState.FLAG)
        c2[2][4] = Cell(2, 4, CellState.HIDDEN_CLUE)
        c2[3][1] = Cell(3, 1, CellState.FLAG)
        c2[4][0] = Cell(4, 0, CellState.HIDDEN_CLUE)
        c2[4][1] = Cell(4, 1, CellState.CLUE, product_sq=2, product_tokens=("1", "2"), raw_text="√2")
        c2[4][2] = Cell(4, 2, CellState.HIDDEN_CLUE)
        c2[4][4] = Cell(4, 4, CellState.HIDDEN_CLUE)
        gs2 = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2P, RuleId.R2E],
                total_mines=10,
                remaining_mines=8,
                remaining_cells=13,
                puzzle_id="[2E][2P]5x10-10-896",
            ),
            board=Board(5, 5, c2),
            secondary_board=make_sec(["OXXXX", "X.X..", "XXOXX", "X.X..", "X.X.."]),
        )
        moves2 = solver.find_forced_moves(gs2, find_all=True)
        m2 = {(m.row, m.col, m.action, m.board_target) for m in moves2}
        self.assertIn((4, 3, Action.SECONDARY_LOCK, "secondary"), m2)  # D = 4
        self.assertIn((0, 1, Action.FLAG, "primary"), m2)
        self.assertIn((0, 4, Action.FLAG, "primary"), m2)
        self.assertIn((2, 2, Action.FLAG, "primary"), m2)
        self.assertIn((1, 1, Action.REVEAL, "primary"), m2)
        self.assertIn((1, 3, Action.REVEAL, "primary"), m2)

        st2, cons2 = solver._init_state(gs2)
        for mv in moves2:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(st2, cons2, assumptions=[(mv.row * 5 + mv.col, alt)])
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(st2, cons2, sec_assumptions=[(mv.row * 5 + mv.col, alt)])
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

        # Decoded unsimplified √4 (after locking D=4) must also solve identically
        c2_dec = [row[:] for row in c2]
        c2_dec[0][2] = Cell(0, 2, CellState.CLUE, product_sq=4, product_tokens=("1", "4"), raw_text="√4")
        gs2_dec = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=gs2.hud,
            board=Board(5, 5, c2_dec),
            secondary_board=make_sec(["OXXXX", "X.XX.", "XXOXX", "X.XX.", "XXXOX"]),
        )
        m2_dec = {(m.row, m.col, m.action, m.board_target) for m in solver.find_forced_moves(gs2_dec, find_all=True)}
        self.assertEqual(
            m2_dec,
            {
                (0, 1, Action.FLAG, "primary"),
                (0, 4, Action.FLAG, "primary"),
                (2, 2, Action.FLAG, "primary"),
                (1, 1, Action.REVEAL, "primary"),
                (1, 3, Action.REVEAL, "primary"),
            },
        )

    def test_2e_2hash_8x16_26_436_perf_regression(self) -> None:
        """Performance & soundness regression for [2E][2#][@c]8x16-26-436 (initial & step 23)."""
        def make_board(specs: dict[tuple[int, int], object]) -> Board:
            cells: list[list[Cell]] = []
            for r in range(8):
                row: list[Cell] = []
                for c in range(8):
                    colored = (r + c) % 2 == 1
                    tok = specs.get((r, c), ".")
                    if tok == ".":
                        row.append(Cell(r, c, CellState.UNREVEALED, colored=colored))
                    elif tok == "F":
                        row.append(Cell(r, c, CellState.FLAG, colored=colored))
                    elif tok == "?":
                        row.append(Cell(r, c, CellState.HIDDEN_CLUE, colored=colored, raw_text="?"))
                    else:
                        assert isinstance(tok, dict)
                        row.append(Cell(r, c, CellState.CLUE, colored=colored, **tok))
                cells.append(row)
            return Board(8, 8, cells, is_checkerboard=True)

        def make_sec(grid_str: str) -> Board:
            lines = [ln.split() for ln in grid_str.strip().splitlines()]
            mapping = {
                ".": CellState.SECONDARY_UNDECIDED,
                "X": CellState.SECONDARY_REJECTED,
                "O": CellState.SECONDARY_LOCKED,
            }
            return Board(8, 8, [[Cell(r, c, mapping[lines[r][c]]) for c in range(8)] for r in range(8)])

        specs1: dict[tuple[int, int], object] = {
            (0, 0): dict(clue_letter="G", cell_rule=RuleId.R2D, raw_text="G_2D"),
            (0, 5): dict(clue_letter="B", cell_rule=RuleId.R2A, raw_text="B_2A"),
            (1, 0): "?",
            (1, 6): "?",
            (2, 2): dict(clue_letter="A", cell_rule=RuleId.R2A, raw_text="A_2A"),
            (2, 7): dict(clue_letter="H", cell_rule=RuleId.V, raw_text="H_V"),
            (3, 1): "?",
            (3, 4): "?",
            (4, 4): dict(clue_value=0, cell_rule=RuleId.R2M, raw_text="0_2M"),
            (5, 0): "?",
            (5, 4): dict(clue_letter="G", cell_rule=RuleId.V, raw_text="G_V"),
            (5, 5): dict(clue_letter="H", cell_rule=RuleId.R2D, raw_text="H_2D"),
            (5, 6): dict(clue_letter="B", cell_rule=RuleId.R2D, raw_text="B_2D"),
            (6, 2): dict(clue_letter="C", cell_rule=RuleId.V, raw_text="C_V"),
            (6, 6): dict(clue_pair_tokens=("C", "G"), cell_rule=RuleId.R2X, raw_text="CG_2X"),
            (6, 7): dict(product_sq=2, cell_rule=RuleId.R2P, raw_text="√2_2P"),
            (7, 0): "?",
        }
        sec1_str = "\n".join([" ".join(["."] * 8)] * 8)

        specs2 = dict(specs1)
        specs2[(0, 0)] = dict(clue_value=1, cell_rule=RuleId.R2D, raw_text="1_2D")
        specs2[(0, 1)] = "F"
        specs2[(3, 5)] = "F"
        specs2[(5, 4)] = dict(clue_value=1, cell_rule=RuleId.V, raw_text="1_V")
        specs2[(6, 2)] = dict(clue_value=2, cell_rule=RuleId.V, raw_text="2_V")
        specs2[(6, 3)] = dict(clue_letter="H", cell_rule=RuleId.V, raw_text="H_V")
        specs2[(6, 4)] = "?"
        specs2[(6, 5)] = "?"
        specs2[(6, 6)] = dict(
            clue_pair=(1, 2), clue_pair_tokens=("1", "2"), cell_rule=RuleId.R2X, raw_text="12_2X"
        )
        specs2[(7, 5)] = "F"
        specs2[(7, 6)] = "F"
        sec2_str = """
        . X X . . . X X
        X X X X X X O X
        X X O X X X X X
        . X X . . . X .
        . . X . . . X .
        . . X . . . X X
        . . X . . . X X
        . . X . . . X X
        """

        solver = SolverEngine(default_node_limit=200_000)

        gs1 = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2E, RuleId.R2HASH],
                has_coloring=True,
                total_mines=26,
                puzzle_id="[2E][2#][@c]8x16-26-436",
            ),
            board=make_board(specs1),
            secondary_board=make_sec(sec1_str),
        )
        t0 = time.monotonic()
        moves1 = solver.find_forced_moves(gs1, find_all=True)
        elapsed1 = time.monotonic() - t0
        self.assertLess(elapsed1, 2.0, f"State 1 took too long: {elapsed1:.2f}s")

        pri1 = {(m.row, m.col): m.action for m in moves1 if m.board_target == "primary"}
        sec_locks1 = {(m.row, m.col) for m in moves1 if m.action == Action.SECONDARY_LOCK}
        for rc in ((6, 3), (6, 4), (6, 5)):
            self.assertEqual(pri1[rc], Action.REVEAL)
        for rc in ((0, 1), (3, 3), (3, 5), (7, 5), (7, 6)):
            self.assertEqual(pri1[rc], Action.FLAG)
        self.assertEqual(sec_locks1, {(1, 6), (2, 2)})

        gs2 = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2E, RuleId.R2HASH],
                has_coloring=True,
                total_mines=26,
                puzzle_id="[2E][2#][@c]8x16-26-436",
            ),
            board=make_board(specs2),
            secondary_board=make_sec(sec2_str),
        )
        t0 = time.monotonic()
        moves2 = solver.find_forced_moves(gs2, find_all=True)
        elapsed2 = time.monotonic() - t0
        self.assertLess(elapsed2, 2.0, f"State 2 took too long: {elapsed2:.2f}s")

        pri2 = {(m.row, m.col): m.action for m in moves2 if m.board_target == "primary"}
        sec_locks2 = {(m.row, m.col) for m in moves2 if m.action == Action.SECONDARY_LOCK}
        for rc in ((5, 1), (6, 1), (7, 1)):
            self.assertEqual(pri2[rc], Action.REVEAL)
        for rc in ((3, 3), (7, 4)):
            self.assertEqual(pri2[rc], Action.FLAG)
        self.assertEqual(sec_locks2, {(3, 7)})

        for gs, moves in ((gs1, moves1), (gs2, moves2)):
            st, cons = solver._init_state(gs)
            for mv in moves:
                if mv.board_target == "primary":
                    alt = SAFE if mv.action == Action.FLAG else MINE
                    w, to = solver.solve_feasibility_full(
                        st, cons, assumptions=[(mv.row * 8 + mv.col, alt)]
                    )
                else:
                    alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                    w, to = solver.solve_feasibility_full(
                        st, cons, sec_assumptions=[(mv.row * 8 + mv.col, alt)]
                    )
                self.assertFalse(to)
                self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_propagate_bijection_tarjan_and_cache(self) -> None:
        """Verify Tarjan SCC bijection propagator matches exact matching and invalidates cache on undo."""
        from mv_solver.solver.rules.bijection import _max_matching, propagate_bijection

        # Cache invalidation across assign_sec and undo_to
        st = SolverState(1, 1, sec_rows=4, sec_cols=4)
        self.assertTrue(propagate_bijection(st, 4))
        self.assertEqual(st._sec_bij_clean_seq, st.sec_change_seq)
        m = st.mark()
        self.assertTrue(st.assign_sec(0, SAFE))
        self.assertNotEqual(st._sec_bij_clean_seq, st.sec_change_seq)
        self.assertTrue(propagate_bijection(st, 4))
        self.assertEqual(st._sec_bij_clean_seq, st.sec_change_seq)
        # Backtrack and immediately assign a conflicting row -> must NOT hit stale cache
        st.undo_to(m)
        self.assertNotEqual(st._sec_bij_clean_seq, st.sec_change_seq)
        for c in range(4):
            self.assertTrue(st.assign_sec(c, SAFE))
        self.assertFalse(propagate_bijection(st, 4))

        # Exact equivalence with edge-deletion reference on random 6x6 matrices
        rng = random.Random(202612)
        for _ in range(150):
            k = 6
            st_ref = SolverState(1, 1, sec_rows=k, sec_cols=k)
            st_new = SolverState(1, 1, sec_rows=k, sec_cols=k)
            p_rej = rng.uniform(0.35, 0.85)
            for s in range(k * k):
                if rng.random() < p_rej:
                    st_ref.assign_sec(s, SAFE)
                    st_new.assign_sec(s, SAFE)
            # Reference fixpoint using _max_matching directly
            ok_ref = True
            matched, _ = _max_matching(k, st_ref.sec_vals)
            if matched < k:
                ok_ref = False
            else:
                for r in range(k):
                    for c in range(k):
                        sidx = r * k + c
                        if st_ref.sec_vals[sidx] != UNKNOWN:
                            continue
                        m_in, _ = _max_matching(k, st_ref.sec_vals, skip_row=r, skip_col=c)
                        m_out, _ = _max_matching(k, st_ref.sec_vals, forbid_edge=(r, c))
                        if m_in < k - 1:
                            st_ref.assign_sec(sidx, SAFE)
                        elif m_out < k:
                            st_ref.assign_sec(sidx, MINE)
            ok_new = propagate_bijection(st_new, k)
            self.assertEqual(ok_new, ok_ref)
            if ok_ref:
                self.assertEqual(st_new.sec_vals, st_ref.sec_vals)

    def test_incompatible_combinations_raise_unsupported(self) -> None:
        bad_combos = [
            [RuleId.R2E, RuleId.R2I],
            [RuleId.R2L, RuleId.R2I],
            [RuleId.R2E, RuleId.R2E_CARET],
            [RuleId.R2L, RuleId.R2L_PRIME],
            [RuleId.R2E_CARET, RuleId.R2L, RuleId.R2U],
            [RuleId.R2I, RuleId.R2L, RuleId.R2U],
            [RuleId.R2A, RuleId.R2P],
            [RuleId.R2L, RuleId.R2P, RuleId.R2M],
            [RuleId.R2X, RuleId.R2P],
            [RuleId.R2D, RuleId.R2P],
            [RuleId.R2M, RuleId.R2P],
            [RuleId.R2A, RuleId.R2X],
            [RuleId.R2A, RuleId.R2D],
            [RuleId.K, RuleId.X],
            [RuleId.E, RuleId.R2X],
        ]
        for combo in bad_combos:
            with self.subTest(combo=[r.value for r in combo]):
                cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(rules=combo, total_mines=8),
                    board=Board(5, 5, cells),
                )
                with self.assertRaises(UnsupportedRuleError):
                    build_constraints(gs)


class TestCombinedMV2FuzzSoundness(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = random.Random(2026)

    def _fuzz_combo(
        self,
        rules: list[RuleId],
        rows: int,
        cols: int,
        trials: int = 8,
    ) -> None:
        rule_set = set(rules)
        has_2e = RuleId.R2E in rule_set
        has_2l = RuleId.R2L in rule_set
        has_2m = RuleId.R2M in rule_set
        has_2x = RuleId.R2X in rule_set

        for _ in range(trials):
            if has_2l:
                perm = list(range(rows))
                self.rng.shuffle(perm)
                liars = {(r, perm[r]) for r in range(rows)}
                mines = {
                    (r, c)
                    for r in range(rows)
                    for c in range(cols)
                    if (r, c) not in liars and self.rng.random() < 0.30
                }
            else:
                liars = set()
                mines = {
                    (r, c)
                    for r in range(rows)
                    for c in range(cols)
                    if self.rng.random() < 0.28
                }

            k = 0
            cipher: list[int] | None = None
            if has_2e:
                if has_2m:
                    k = 3
                elif has_2x:
                    k = 5
                else:
                    k = rows
                cipher = list(range(k))
                self.rng.shuffle(cipher)
            elif has_2l:
                k = rows

            rev: set[tuple[int, int]] = set()
            for r in range(rows):
                for c in range(cols):
                    if (r, c) in mines:
                        continue
                    if self.rng.random() >= 0.45:
                        continue
                    base = _compute_base_value(rule_set, rows, cols, mines, r, c)
                    if has_2e:
                        if isinstance(base, tuple):
                            if base[0] >= k or base[1] >= k:
                                continue
                        elif base >= k:
                            continue
                    rev.add((r, c))

            gs = _make_combined_state(
                rules,
                rows,
                cols,
                mines,
                rev,
                cipher=cipher,
                liars=liars,
            )
            cons = build_constraints(gs)
            t_pri = [
                MINE if (r, c) in mines else SAFE
                for r in range(rows)
                for c in range(cols)
            ]
            t_sec: list[int] = []
            if has_2e:
                assert cipher is not None
                t_sec = [
                    MINE if cipher[c] == r else SAFE
                    for r in range(k)
                    for c in range(k)
                ]
            elif has_2l:
                t_sec = [
                    MINE if (r, c) in liars else SAFE
                    for r in range(k)
                    for c in range(k)
                ]

            # Complete board must satisfy check_complete
            full_st = SolverState(rows, cols, total_mines=len(mines), sec_rows=k, sec_cols=k)
            for i, v in enumerate(t_pri):
                full_st.assign(i, v)
            for i, v in enumerate(t_sec):
                full_st.assign_sec(i, v)
            for co in cons:
                self.assertTrue(co.check_complete(full_st))

            # Partial states must propagate soundly (never contradict or disagree with ground truth)
            for _t in range(6):
                st = SolverState(rows, cols, total_mines=len(mines), sec_rows=k, sec_cols=k)
                frac = self.rng.uniform(0.15, 0.70)
                for r, c in rev:
                    st.assign(r * cols + c, SAFE)
                for i, v in enumerate(t_pri):
                    if self.rng.random() < frac:
                        st.assign(i, v)
                for i, v in enumerate(t_sec):
                    if self.rng.random() < frac:
                        st.assign_sec(i, v)
                while True:
                    st.changed = False
                    for co in cons:
                        self.assertTrue(co.propagate(st))
                    if not st.changed:
                        break
                for i, v in enumerate(t_pri):
                    if st.vals[i] != UNKNOWN:
                        self.assertEqual(st.vals[i], v)
                for i, v in enumerate(t_sec):
                    if st.sec_vals[i] != UNKNOWN:
                        self.assertEqual(st.sec_vals[i], v)

    def test_fuzz_all_combined_mv2_clue_families(self) -> None:
        combos = [
            ([RuleId.R2E, RuleId.R2X], 5, 5),
            ([RuleId.R2E, RuleId.R2X], 6, 6),  # 6x6 primary + 5x5 secondary!
            ([RuleId.R2E, RuleId.R2D], 5, 5),
            ([RuleId.R2E, RuleId.R2M], 5, 5),  # 5x5 primary + 3x3 secondary!
            ([RuleId.R2E, RuleId.R2A], 5, 5),
            ([RuleId.R2E, RuleId.R2D, RuleId.R2X], 5, 5),
            ([RuleId.R2E, RuleId.R2X, RuleId.R2M], 5, 5),
            ([RuleId.R2E, RuleId.R2A, RuleId.R2M], 5, 5),
            ([RuleId.R2L, RuleId.R2X], 5, 5),
            ([RuleId.R2L, RuleId.R2D], 5, 5),
            ([RuleId.R2L, RuleId.R2M], 5, 5),
            ([RuleId.R2L, RuleId.R2A], 5, 5),
            ([RuleId.R2L, RuleId.R2D, RuleId.R2X], 5, 5),
            ([RuleId.R2L, RuleId.R2X, RuleId.R2M], 5, 5),
            ([RuleId.R2L, RuleId.R2A, RuleId.R2M], 5, 5),
            ([RuleId.R2D, RuleId.R2M], 5, 5),
            ([RuleId.R2D, RuleId.R2X], 5, 5),
            ([RuleId.R2X, RuleId.R2M], 5, 5),
            ([RuleId.R2A, RuleId.R2M], 5, 5),
            ([RuleId.R2D, RuleId.R2X, RuleId.R2M], 5, 5),
        ]
        for rules, rows, cols in combos:
            with self.subTest(rules=[r.value for r in rules], size=(rows, cols)):
                self._fuzz_combo(rules, rows, cols, trials=6)

    def test_fuzz_2e_2p_soundness(self) -> None:
        """Fuzz [2E][2P] covering encrypted integers, √L, L√L, L1√L2, L√b, a√L, and unencrypted clues."""
        from mv_solver.solver.rules.product_2p import _simplify_product_sq

        for size in (5, 6):
            for _trial in range(12):
                mines = {
                    (r, c)
                    for r in range(size)
                    for c in range(size)
                    if self.rng.random() < 0.30
                }
                if len(mines) < 3:
                    continue
                k = size
                cipher = list(range(k))
                self.rng.shuffle(cipher)
                digit_to_letter = {d: chr(ord("A") + l) for l, d in enumerate(cipher)}

                pcells: list[list[Cell]] = []
                rev: set[tuple[int, int]] = set()
                for r in range(size):
                    row: list[Cell] = []
                    for c in range(size):
                        if (r, c) in mines or self.rng.random() >= 0.50:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                            continue
                        rev.add((r, c))
                        ds = sorted((mr - r) ** 2 + (mc - c) ** 2 for mr, mc in mines)
                        psq = ds[0] * ds[1]
                        a, b = _simplify_product_sq(psq)
                        # Mix encrypted letters (when value < k), unsimplified radicals (e.g. √4=2), and digits
                        if b == 1 and psq < k and self.rng.random() < 0.35:
                            a_tok = "1"
                            if self.rng.random() < 0.75:
                                b_tok = digit_to_letter[psq]
                                cell_psq = None
                            else:
                                b_tok = str(psq)
                                cell_psq = psq
                        elif b == 1:
                            if a < k and self.rng.random() < 0.70:
                                a_tok = digit_to_letter[a]
                                cell_psq = None
                            else:
                                a_tok = str(a)
                                cell_psq = psq
                            b_tok = "1"
                        else:
                            if a == 1:
                                a_tok = "1"
                            elif a < k and self.rng.random() < 0.75:
                                a_tok = digit_to_letter[a]
                            else:
                                a_tok = str(a)
                            if b < k and self.rng.random() < 0.80:
                                b_tok = digit_to_letter[b]
                            else:
                                b_tok = str(b)
                            cell_psq = psq if (a_tok.isdigit() and b_tok.isdigit()) else None
                        row.append(
                            Cell(
                                r,
                                c,
                                CellState.CLUE,
                                product_sq=cell_psq,
                                product_tokens=(a_tok, b_tok),
                            )
                        )
                    pcells.append(row)

                scells = [
                    [Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".") for c in range(k)]
                    for r in range(k)
                ]
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(rules=[RuleId.R2E, RuleId.R2P], total_mines=len(mines)),
                    board=Board(size, size, pcells),
                    secondary_board=Board(k, k, scells),
                )
                cons = build_constraints(gs)
                t_pri = [MINE if (r, c) in mines else SAFE for r in range(size) for c in range(size)]
                t_sec = [MINE if cipher[c] == r else SAFE for r in range(k) for c in range(k)]

                full_st = SolverState(size, size, total_mines=len(mines), sec_rows=k, sec_cols=k)
                for i, v in enumerate(t_pri):
                    full_st.assign(i, v)
                for i, v in enumerate(t_sec):
                    full_st.assign_sec(i, v)
                for co in cons:
                    self.assertTrue(co.check_complete(full_st))

                for _t in range(6):
                    st = SolverState(size, size, total_mines=len(mines), sec_rows=k, sec_cols=k)
                    frac = self.rng.uniform(0.15, 0.70)
                    for r, c in rev:
                        st.assign(r * size + c, SAFE)
                    for i, v in enumerate(t_pri):
                        if self.rng.random() < frac:
                            st.assign(i, v)
                    for i, v in enumerate(t_sec):
                        if self.rng.random() < frac:
                            st.assign_sec(i, v)
                    while True:
                        st.changed = False
                        for co in cons:
                            self.assertTrue(co.propagate(st))
                        if not st.changed:
                            break
                    for i, v in enumerate(t_pri):
                        if st.vals[i] != UNKNOWN:
                            self.assertEqual(st.vals[i], v)
                    for i, v in enumerate(t_sec):
                        if st.sec_vals[i] != UNKNOWN:
                            self.assertEqual(st.sec_vals[i], v)

    def test_fuzz_2l_2p_soundness(self) -> None:
        """Fuzz [2L][2P] covering integer, pure-radical, zero-liar, and offset-radical clues."""
        for size in (5, 6):
            for _trial in range(10):
                perm = list(range(size))
                self.rng.shuffle(perm)
                liars = {(r, perm[r]) for r in range(size)}
                mines = {
                    (r, c)
                    for r in range(size)
                    for c in range(size)
                    if (r, c) not in liars and self.rng.random() < 0.30
                }
                if len(mines) < 3:
                    continue

                pcells: list[list[Cell]] = []
                rev: set[tuple[int, int]] = set()
                for r in range(size):
                    row: list[Cell] = []
                    for c in range(size):
                        if (r, c) in mines or self.rng.random() >= 0.55:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                            continue
                        rev.add((r, c))
                        ds = sorted((mr - r) ** 2 + (mc - c) ** 2 for mr, mc in mines)
                        actual_sq = ds[0] * ds[1]
                        root = math.isqrt(actual_sq)
                        is_int = root * root == actual_sq
                        if (r, c) in liars:
                            delta = self.rng.choice([-1, 1])
                            if is_int:
                                disp_val = root + delta  # includes 0 when root==1, delta==-1
                                psq, poff = disp_val * disp_val, 0
                                raw = f"{disp_val}?"
                            else:
                                psq, poff = actual_sq, delta
                                raw = f"1+√{actual_sq}?" if delta == 1 else f"√{actual_sq}-1?"
                        else:
                            psq, poff = actual_sq, 0
                            raw = f"{root}?" if is_int else f"√{actual_sq}?"
                        row.append(
                            Cell(r, c, CellState.CLUE, product_sq=psq, product_offset=poff, raw_text=raw)
                        )
                    pcells.append(row)

                scells = [
                    [Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".") for c in range(size)]
                    for r in range(size)
                ]
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[RuleId.R2L, RuleId.R2P],
                        total_mines=len(mines),
                        remaining_mines=len(mines),
                        remaining_cells=size * size - len(rev),
                    ),
                    board=Board(size, size, pcells),
                    secondary_board=Board(size, size, scells),
                )
                cons = build_constraints(gs)
                t_pri = [MINE if (r, c) in mines else SAFE for r in range(size) for c in range(size)]
                t_sec = [MINE if (r, c) in liars else SAFE for r in range(size) for c in range(size)]

                full_st = SolverState(size, size, total_mines=len(mines), sec_rows=size, sec_cols=size)
                for i, v in enumerate(t_pri):
                    full_st.assign(i, v)
                for i, v in enumerate(t_sec):
                    full_st.assign_sec(i, v)
                for co in cons:
                    self.assertTrue(co.check_complete(full_st))

                for _t in range(6):
                    st = SolverState(size, size, total_mines=len(mines), sec_rows=size, sec_cols=size)
                    frac = self.rng.uniform(0.15, 0.70)
                    for r, c in rev:
                        st.assign(r * size + c, SAFE)
                    for i, v in enumerate(t_pri):
                        if self.rng.random() < frac:
                            st.assign(i, v)
                    for i, v in enumerate(t_sec):
                        if self.rng.random() < frac:
                            st.assign_sec(i, v)
                    while True:
                        st.changed = False
                        for co in cons:
                            self.assertTrue(co.propagate(st))
                        if not st.changed:
                            break
                    for i, v in enumerate(t_pri):
                        if st.vals[i] != UNKNOWN:
                            self.assertEqual(st.vals[i], v)
                    for i, v in enumerate(t_sec):
                        if st.sec_vals[i] != UNKNOWN:
                            self.assertEqual(st.sec_vals[i], v)


class TestCombinedMV2Playthroughs(unittest.TestCase):
    def _play(
        self,
        rules: list[RuleId],
        rows: int,
        cols: int,
        mines: set[tuple[int, int]],
        init_rev: set[tuple[int, int]],
        *,
        cipher: list[int] | None = None,
        liars: set[tuple[int, int]] | None = None,
        deltas: dict[tuple[int, int], int] | None = None,
        init_rej: set[tuple[int, int]] | None = None,
        init_lock: set[tuple[int, int]] | None = None,
        decode_locked: bool = False,
    ) -> tuple[bool, float]:
        rev = set(init_rev)
        flg: set[tuple[int, int]] = set()
        srej = set(init_rej or set())
        slock = set(init_lock or set())
        solver = SolverEngine(default_node_limit=100_000)
        t0 = time.monotonic()
        while len(rev) + len(flg) < rows * cols:
            gs = _make_combined_state(
                rules,
                rows,
                cols,
                mines,
                rev,
                flagged=flg,
                cipher=cipher,
                liars=liars,
                liar_deltas=deltas,
                sec_rej=srej,
                sec_lock=slock,
                decode_locked=decode_locked,
            )
            moves = solver.find_forced_moves(gs, find_all=True)
            if not moves:
                return False, time.monotonic() - t0
            for mv in moves:
                pos = (mv.row, mv.col)
                if mv.action == Action.REVEAL:
                    self.assertNotIn(pos, mines)
                    rev.add(pos)
                elif mv.action == Action.FLAG:
                    self.assertIn(pos, mines)
                    flg.add(pos)
                elif mv.action == Action.SECONDARY_REJECT:
                    if cipher is not None:
                        self.assertNotEqual(cipher[pos[1]], pos[0])
                    if liars is not None:
                        self.assertNotIn(pos, liars)
                    srej.add(pos)
                elif mv.action == Action.SECONDARY_LOCK:
                    if cipher is not None:
                        self.assertEqual(cipher[pos[1]], pos[0])
                    if liars is not None:
                        self.assertIn(pos, liars)
                    slock.add(pos)
        return True, time.monotonic() - t0

    def test_plus_and_ampersand_playthroughs(self) -> None:
        # 1. [2E][2X] with MV2 mid-game decoding of locked letters
        m_ex = {(0, 0), (0, 1), (1, 1), (1, 3), (2, 1), (2, 4), (3, 2), (4, 1), (4, 3), (4, 4)}
        c_ex = [3, 0, 4, 1, 2]
        r_ex = {(0, 2), (0, 4), (1, 0), (1, 2), (2, 0), (2, 2), (3, 0), (3, 4), (4, 0), (4, 2)}
        ok, dt = self._play(
            [RuleId.R2E, RuleId.R2X],
            5,
            5,
            m_ex,
            r_ex,
            cipher=c_ex,
            init_rej={(0, 0), (1, 0)},
            decode_locked=True,
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 2. [2H][2E][2X] (+& = Global + Encrypted + Cross)
        m_hex = {(0, 0), (0, 1), (1, 3), (1, 4), (2, 0), (2, 1), (3, 2), (3, 3), (4, 3), (4, 4)}
        c_hex = [2, 4, 0, 3, 1]
        r_hex = {(0, 3), (1, 1), (2, 3), (3, 0), (4, 1)}
        ok, dt = self._play(
            [RuleId.R2H, RuleId.R2E, RuleId.R2X],
            5,
            5,
            m_hex,
            r_hex,
            cipher=c_hex,
            decode_locked=True,
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 3. [2H][2E][2M] (3x3 secondary board + Global + Modulo)
        m_hem = {(0, 0), (0, 1), (1, 3), (1, 4), (2, 1), (2, 2), (4, 0), (4, 1), (4, 2)}
        c_hem = [2, 0, 1]
        r_hem = {(0, 2), (0, 4), (1, 0), (1, 2), (2, 4), (3, 0), (3, 2), (3, 4), (4, 4)}
        ok, dt = self._play(
            [RuleId.R2H, RuleId.R2E, RuleId.R2M],
            5,
            5,
            m_hem,
            r_hem,
            cipher=c_hem,
            init_lock={(2, 0)},
            decode_locked=True,
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 4. [2H][2E][2D] (Global + Encrypted + Deviation)
        m_hed = {(0, 0), (0, 1), (1, 3), (1, 4), (3, 0), (3, 1), (4, 2), (4, 3)}
        c_hed = [1, 4, 2, 0, 3]
        r_hed = {(0, 3), (1, 0), (1, 2), (2, 1), (2, 3), (3, 3), (4, 0), (4, 4)}
        ok, dt = self._play(
            [RuleId.R2H, RuleId.R2E, RuleId.R2D],
            5,
            5,
            m_hed,
            r_hed,
            cipher=c_hed,
            decode_locked=True,
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 5. [2H][2L][2X] (Global + Liar + Cross)
        m_hlx = {(0, 0), (0, 1), (1, 3), (1, 4), (3, 0), (3, 1), (4, 2), (4, 3)}
        liars_hlx = {(0, 2), (1, 0), (2, 3), (3, 4), (4, 1)}
        r_hlx = {(0, 2), (0, 4), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 0), (4, 1)}
        ok, dt = self._play(
            [RuleId.R2H, RuleId.R2L, RuleId.R2X],
            5,
            5,
            m_hlx,
            r_hlx,
            liars=liars_hlx,
            init_lock={(0, 2), (2, 3)},
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 6. [2H][2L][2D] (Global + Liar + Deviation)
        ok, dt = self._play(
            [RuleId.R2H, RuleId.R2L, RuleId.R2D],
            5,
            5,
            m_hlx,
            r_hlx,
            liars=liars_hlx,
            init_lock={(0, 2), (2, 3)},
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 7. [2H][2L][2A] (Global + Liar + Area)
        ok, dt = self._play(
            [RuleId.R2H, RuleId.R2L, RuleId.R2A],
            5,
            5,
            m_hlx,
            r_hlx,
            liars=liars_hlx,
            init_lock={(0, 2), (2, 3)},
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 8. [2H][2D][2X] (Global + Deviation + Cross)
        r_hdx = {(0, 2), (0, 4), (1, 1), (2, 0), (2, 3), (3, 3), (4, 0), (4, 4)}
        ok, dt = self._play([RuleId.R2H, RuleId.R2D, RuleId.R2X], 5, 5, m_hlx, r_hdx)
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 9. [2H][2D][2M] (Global + Deviation + Modulo)
        r_hdm = {
            (0, 2), (0, 3), (0, 4), (1, 0), (1, 2),
            (2, 0), (2, 2), (2, 4), (3, 2), (3, 4), (4, 0), (4, 4),
        }
        ok, dt = self._play([RuleId.R2H, RuleId.R2D, RuleId.R2M], 5, 5, m_hlx, r_hdm)
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 10. [2L][2M] specific check: lying 0 -> actual 1, lying 2 -> actual 1
        m_lm = {(0, 0), (0, 1), (1, 3), (1, 4), (3, 0), (3, 1), (4, 2), (4, 3)}
        liars_lm = {(0, 2), (1, 0), (2, 3), (3, 4), (4, 1)}
        # On (0,2): neigh8 mines = (0,1),(1,3) -> 2 -> mod 3 = 2 -> liar displays 1
        # On (1,0): neigh8 mines = (0,0),(0,1) -> 2 -> mod 3 = 2 -> liar displays 1
        # On (2,3): neigh8 mines = (1,3),(1,4) -> 2 -> mod 3 = 2 -> liar displays 1
        # On (3,4): neigh8 mines = (4,3) -> 1 -> mod 3 = 1 -> liar displays 0 (delta=-1)
        # On (4,1): neigh8 mines = (3,0),(3,1),(4,2) -> 3 -> mod 3 = 0 -> liar displays 1
        deltas_lm = {(3, 4): -1}
        r_lm = {
            (0, 2), (0, 3), (0, 4), (1, 0), (1, 1), (1, 2),
            (2, 0), (2, 1), (2, 3), (2, 4), (3, 2), (3, 3), (3, 4), (4, 0), (4, 1), (4, 4),
        }
        ok, dt = self._play(
            [RuleId.R2H, RuleId.R2L, RuleId.R2M],
            5,
            5,
            m_lm,
            r_lm,
            liars=liars_lm,
            deltas=deltas_lm,
            init_lock={(3, 4)},
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

    def test_2l_2p_and_global_playthroughs(self) -> None:
        """Full deterministic playthroughs for [2L][2P] and [2H][2L][2P] including 0 and offset-radical liars."""
        # Valid [2H] mine layout (every mine has a horizontal neighbor), disjoint from liars
        mines = {(0, 0), (0, 1), (1, 3), (1, 4), (3, 0), (3, 1), (4, 2), (4, 3)}
        liars = {(0, 2), (1, 0), (2, 3), (3, 4), (4, 1)}
        # Include both delta=-1 (creates 0 liar on actual=1 and √b-1 on irrational) and delta=+1
        deltas = {(0, 2): 1, (1, 0): -1, (2, 3): 1, (3, 4): -1, (4, 1): -1}
        init_rev = {(0, 2), (0, 4), (1, 0), (1, 2), (2, 0), (2, 3), (3, 2), (3, 4), (4, 1), (4, 4)}

        def make_2l_2p_state(
            rules: list[RuleId],
            rev: set[tuple[int, int]],
            flg: set[tuple[int, int]],
            srej: set[tuple[int, int]],
            slock: set[tuple[int, int]],
        ) -> GameState:
            pcells: list[list[Cell]] = []
            for r in range(5):
                row: list[Cell] = []
                for c in range(5):
                    if (r, c) in flg:
                        row.append(Cell(r, c, CellState.FLAG))
                    elif (r, c) not in rev:
                        row.append(Cell(r, c, CellState.UNREVEALED))
                    else:
                        ds = sorted((mr - r) ** 2 + (mc - c) ** 2 for mr, mc in mines)
                        actual_sq = ds[0] * ds[1]
                        root = math.isqrt(actual_sq)
                        is_int = root * root == actual_sq
                        marked = (r, c) in slock
                        sup = "±" if marked else ("" if (r, c) in srej else "?")
                        if (r, c) in liars:
                            d = deltas[(r, c)]
                            if is_int:
                                dv = root + d
                                psq, poff = dv * dv, 0
                                raw = f"{dv}{sup}"
                            else:
                                psq, poff = actual_sq, d
                                raw = f"{'1+' if d == 1 else ''}√{actual_sq}{'-1' if d == -1 else ''}{sup}"
                        else:
                            psq, poff = actual_sq, 0
                            raw = f"{root if is_int else f'√{actual_sq}'}{sup}"
                        row.append(
                            Cell(
                                r,
                                c,
                                CellState.CLUE,
                                product_sq=psq,
                                product_offset=poff,
                                raw_text=raw,
                                liar_marked=marked,
                            )
                        )
                pcells.append(row)
            scells = [
                [
                    Cell(
                        r,
                        c,
                        CellState.SECONDARY_LOCKED
                        if (r, c) in slock
                        else (
                            CellState.SECONDARY_REJECTED
                            if (r, c) in srej
                            else CellState.SECONDARY_UNDECIDED
                        ),
                    )
                    for c in range(5)
                ]
                for r in range(5)
            ]
            return GameState(
                status=GameStatus.PLAYING,
                dialog=DialogInfo(),
                hud=HudInfo(
                    rules=list(rules),
                    total_mines=len(mines),
                    remaining_mines=len(mines) - len(flg),
                    remaining_cells=25 - len(rev) - len(flg),
                ),
                board=Board(5, 5, pcells),
                secondary_board=Board(5, 5, scells),
            )

        for rules in ([RuleId.R2L, RuleId.R2P], [RuleId.R2H, RuleId.R2L, RuleId.R2P]):
            with self.subTest(rules=[r.value for r in rules]):
                rev = set(init_rev)
                flg: set[tuple[int, int]] = set()
                srej: set[tuple[int, int]] = set()
                slock: set[tuple[int, int]] = set()
                solver = SolverEngine(default_node_limit=100_000)
                t0 = time.monotonic()
                while len(rev) + len(flg) < 25:
                    gs = make_2l_2p_state(rules, rev, flg, srej, slock)
                    moves = solver.find_forced_moves(gs, find_all=True)
                    self.assertTrue(moves, "Solver got stuck on solvable [2L][2P] board")
                    for mv in moves:
                        pos = (mv.row, mv.col)
                        if mv.action == Action.REVEAL:
                            self.assertNotIn(pos, mines)
                            rev.add(pos)
                        elif mv.action == Action.FLAG:
                            self.assertIn(pos, mines)
                            flg.add(pos)
                        elif mv.action == Action.SECONDARY_REJECT:
                            self.assertNotIn(pos, liars)
                            srej.add(pos)
                        elif mv.action == Action.SECONDARY_LOCK:
                            self.assertIn(pos, liars)
                            slock.add(pos)
                self.assertEqual(flg, mines)
                self.assertLess(time.monotonic() - t0, 2.0)


class TestCombinedMV2Vision(unittest.TestCase):
    @staticmethod
    def _render_template(char: str, bank_kind: str, w: int, h: int) -> Image.Image:
        bank = get_glyph_bank()
        src = bank.board_letters if bank_kind == "letter" else bank.board
        tmpl = next(t for t in src if t.char == char)
        raw = bytes(min(255, max(0, int(round(v * 255)))) for v in tmpl.norm_vec)
        im = Image.frombytes("L", (bank.size, bank.size), raw)
        return im.resize((w, h), Image.Resampling.BILINEAR)

    def test_detect_differently_sized_secondary_grids(self) -> None:
        """Primary 6x6 + Secondary 3x3 ([2E][2M]) and Primary 6x6 + Secondary 5x5 ([2E][2X])."""
        for sec_n in (3, 5):
            with self.subTest(sec_n=sec_n):
                w, h = 1920, 1080
                im = Image.new("RGB", (w, h), (0, 0, 0))
                draw = ImageDraw.Draw(im)
                cell = 96
                px0, py0 = 360, 260
                for i in range(7):
                    draw.line([(px0, py0 + i * cell), (px0 + 6 * cell, py0 + i * cell)], fill=(255, 255, 255), width=2)
                    draw.line([(px0 + i * cell, py0), (px0 + i * cell, py0 + 6 * cell)], fill=(255, 255, 255), width=2)

                sx0 = px0 + 6 * cell + 90
                sy0 = py0 + (6 - sec_n) * cell // 2
                for i in range(sec_n + 1):
                    draw.line([(sx0, sy0 + i * cell), (sx0 + sec_n * cell, sy0 + i * cell)], fill=(255, 255, 255), width=2)
                    draw.line([(sx0 + i * cell, sy0), (sx0 + i * cell, sy0 + sec_n * cell)], fill=(255, 255, 255), width=2)

                g1, g2 = detect_grids(im)
                self.assertIsNotNone(g1)
                self.assertIsNotNone(g2)
                assert g1 is not None and g2 is not None
                self.assertEqual((g1.rows, g1.cols), (6, 6))
                self.assertEqual((g2.rows, g2.cols), (sec_n, sec_n))

    def test_classify_2e_2x_letters_and_decoded_digits(self) -> None:
        """Verify [2E][2X] cell classifier handles 'AD', 'EE', mixed '1D', and decoded '22'."""
        cell_sz = 100
        rows, cols = 5, 5
        im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        ox, oy = 20, 20
        xs = [ox + c * cell_sz for c in range(cols + 1)]
        ys = [oy + r * cell_sz for r in range(rows + 1)]
        for r in range(rows):
            for c in range(cols):
                if _is_colored(r, c):
                    draw.rectangle([xs[c], ys[r], xs[c + 1], ys[r + 1]], fill=(76, 76, 76))
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        samples = {
            (0, 3): (("A", "letter"), ("D", "letter")),
            (3, 0): (("E", "letter"), ("E", "letter")),
            (1, 2): (("1", "digit"), ("D", "letter")),
            (2, 2): (("2", "digit"), ("2", "digit")),
        }
        for (r, c), ((c1, k1), (c2, k2)) in samples.items():
            g1 = self._render_template(c1, k1, 30, 44)
            g2 = self._render_template(c2, k2, 30, 44)
            x0, y0 = xs[c], ys[r]
            # Paste white glyphs onto cell background
            for gx, glyph in ((x0 + 14, g1), (x0 + 54, g2)):
                for py in range(glyph.size[1]):
                    for px in range(glyph.size[0]):
                        v = glyph.getpixel((px, py))
                        if v > 40:
                            im.putpixel((gx + px, y0 + 28 + py), (v, v, v))

        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(
            im,
            grid,
            has_coloring=True,
            rules=[RuleId.R2E, RuleId.R2X],
            max_letters=5,
        )
        self.assertEqual(board.cell(0, 3).clue_pair_tokens, ("A", "D"))
        self.assertIsNone(board.cell(0, 3).clue_pair)
        self.assertEqual(board.cell(3, 0).clue_pair_tokens, ("E", "E"))
        self.assertEqual(board.cell(1, 2).clue_pair_tokens, ("1", "D"))
        self.assertIsNone(board.cell(1, 2).clue_pair)
        self.assertEqual(board.cell(2, 2).clue_pair_tokens, ("2", "2"))
        self.assertEqual(board.cell(2, 2).clue_pair, (2, 2))
        self.assertEqual(board.count_state(CellState.UNKNOWN), 0)

    def test_classify_2l_2x_with_superscripts(self) -> None:
        """Verify [2L][2X] parses plain '12', undecided '12?', and confirmed liar '12±'."""
        cell_sz = 100
        rows, cols = 5, 5
        im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        ox, oy = 20, 20
        xs = [ox + c * cell_sz for c in range(cols + 1)]
        ys = [oy + r * cell_sz for r in range(rows + 1)]
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        def paste_digits(r: int, c: int, d1: str, d2: str, sup: str = "") -> None:
            x0, y0 = xs[c], ys[r]
            g1 = self._render_template(d1, "digit", 26, 44)
            g2 = self._render_template(d2, "digit", 26, 44)
            for gx, glyph in ((x0 + 12, g1), (x0 + 44, g2)):
                for py in range(glyph.size[1]):
                    for px in range(glyph.size[0]):
                        v = glyph.getpixel((px, py))
                        if v > 40:
                            im.putpixel((gx + px, y0 + 28 + py), (v, v, v))
            if sup == "±":
                # Draw clear '±' in upper-right corner (x0+74..x0+90, y0+14..y0+32)
                draw.line([(x0 + 75, y0 + 20), (x0 + 89, y0 + 20)], fill=(255, 255, 255), width=2)
                draw.line([(x0 + 82, y0 + 14), (x0 + 82, y0 + 26)], fill=(255, 255, 255), width=2)
                draw.line([(x0 + 75, y0 + 30), (x0 + 89, y0 + 30)], fill=(255, 255, 255), width=2)
            elif sup == "?":
                gq = self._render_template("?", "digit", 12, 18)
                for py in range(gq.size[1]):
                    for px in range(gq.size[0]):
                        v = gq.getpixel((px, py))
                        if v > 40:
                            im.putpixel((x0 + 76 + px, y0 + 14 + py), (v, v, v))

        paste_digits(0, 0, "1", "2", "")
        paste_digits(0, 1, "1", "2", "±")
        paste_digits(0, 2, "1", "2", "?")

        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(im, grid, has_coloring=True, rules=[RuleId.R2L, RuleId.R2X])
        self.assertEqual(board.cell(0, 0).clue_pair, (1, 2))
        self.assertFalse(board.cell(0, 0).liar_marked)
        self.assertEqual(board.cell(0, 1).clue_pair, (1, 2))
        self.assertTrue(board.cell(0, 1).liar_marked)
        self.assertEqual(board.cell(0, 1).raw_text, "12±")
        self.assertEqual(board.cell(0, 2).clue_pair, (1, 2))
        self.assertFalse(board.cell(0, 2).liar_marked)
        self.assertEqual(board.cell(0, 2).raw_text, "12?")

    def test_classify_2l_2a_multi_digit_with_superscripts(self) -> None:
        """Verify [2L][2A] parses 2-digit '12', undecided '12?', and confirmed liar '12±'."""
        cell_sz = 100
        rows, cols = 5, 5
        im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        ox, oy = 20, 20
        xs = [ox + c * cell_sz for c in range(cols + 1)]
        ys = [oy + r * cell_sz for r in range(rows + 1)]
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        def paste_num(r: int, c: int, d1: str, d2: str, sup: str = "") -> None:
            x0, y0 = xs[c], ys[r]
            g1 = self._render_template(d1, "digit", 26, 44)
            g2 = self._render_template(d2, "digit", 26, 44)
            for gx, glyph in ((x0 + 12, g1), (x0 + 44, g2)):
                for py in range(glyph.size[1]):
                    for px in range(glyph.size[0]):
                        v = glyph.getpixel((px, py))
                        if v > 40:
                            im.putpixel((gx + px, y0 + 28 + py), (v, v, v))
            if sup == "±":
                draw.line([(x0 + 75, y0 + 20), (x0 + 89, y0 + 20)], fill=(255, 255, 255), width=2)
                draw.line([(x0 + 82, y0 + 14), (x0 + 82, y0 + 26)], fill=(255, 255, 255), width=2)
                draw.line([(x0 + 75, y0 + 30), (x0 + 89, y0 + 30)], fill=(255, 255, 255), width=2)
            elif sup == "?":
                gq = self._render_template("?", "digit", 12, 18)
                for py in range(gq.size[1]):
                    for px in range(gq.size[0]):
                        v = gq.getpixel((px, py))
                        if v > 40:
                            im.putpixel((x0 + 76 + px, y0 + 14 + py), (v, v, v))

        paste_num(0, 0, "1", "2", "")
        paste_num(0, 1, "1", "2", "±")
        paste_num(0, 2, "1", "2", "?")

        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(im, grid, has_coloring=False, rules=[RuleId.R2L, RuleId.R2A])
        self.assertEqual(board.cell(0, 0).clue_value, 12)
        self.assertFalse(board.cell(0, 0).liar_marked)
        self.assertEqual(board.cell(0, 1).clue_value, 12)
        self.assertTrue(board.cell(0, 1).liar_marked)
        self.assertEqual(board.cell(0, 1).raw_text, "12±")
        self.assertEqual(board.cell(0, 2).clue_value, 12)
        self.assertFalse(board.cell(0, 2).liar_marked)
        self.assertEqual(board.cell(0, 2).raw_text, "12?")

    def test_classify_2l_2p_clues_and_superscripts(self) -> None:
        """Verify [2L][2P] parses integers, 0±, pure radicals, offset radicals (1/2-line), and '?'."""
        cell_sz = 100
        rows, cols = 6, 6
        im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        ox, oy = 20, 20
        xs = [ox + c * cell_sz for c in range(cols + 1)]
        ys = [oy + r * cell_sz for r in range(rows + 1)]
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        def paste_glyph(im_dst: Image.Image, gx: int, gy: int, g: Image.Image) -> None:
            for py in range(g.size[1]):
                for px in range(g.size[0]):
                    v = g.getpixel((px, py))
                    if v > 40:
                        im_dst.putpixel((gx + px, gy + py), (v, v, v))

        def draw_sup(r: int, c: int, sup: str) -> None:
            x0, y0 = xs[c], ys[r]
            if sup == "±":
                draw.line([(x0 + 78, y0 + 18), (x0 + 92, y0 + 18)], fill=(255, 255, 255), width=2)
                draw.line([(x0 + 85, y0 + 12), (x0 + 85, y0 + 24)], fill=(255, 255, 255), width=2)
                draw.line([(x0 + 78, y0 + 28), (x0 + 92, y0 + 28)], fill=(255, 255, 255), width=2)
            elif sup == "?":
                gq = self._render_template("?", "digit", 12, 18)
                paste_glyph(im, x0 + 80, y0 + 10, gq)

        # (0,0): '1?' (must NOT be misread as '17')
        paste_glyph(im, xs[0] + 40, ys[0] + 30, self._render_template("1", "digit", 18, 42))
        draw_sup(0, 0, "?")

        # (0,1): '0±' (liar when actual=1)
        paste_glyph(im, xs[1] + 34, ys[0] + 30, self._render_template("0", "digit", 28, 42))
        draw_sup(0, 1, "±")

        # (0,2): '2√2?' (wide radical with overlapping upper-right '?')
        paste_glyph(im, xs[2] + 10, ys[0] + 36, self._render_template("2", "digit", 24, 34))
        paste_glyph(im, xs[2] + 38, ys[0] + 34, self._render_template("√", "digit", 24, 36))
        paste_glyph(im, xs[2] + 66, ys[0] + 36, self._render_template("2", "digit", 24, 34))
        draw_sup(0, 2, "?")

        # (0,3): '√2' (confirmed truth-teller, no superscript)
        paste_glyph(im, xs[3] + 20, ys[0] + 30, self._render_template("√", "digit", 26, 40))
        paste_glyph(im, xs[3] + 52, ys[0] + 30, self._render_template("2", "digit", 26, 40))

        # (0,4): '1+√2±' (single-line offset radical liar)
        paste_glyph(im, xs[4] + 8, ys[0] + 38, self._render_template("1", "digit", 12, 30))
        draw.line([(xs[4] + 24, ys[0] + 53), (xs[4] + 40, ys[0] + 53)], fill=(255, 255, 255), width=3)
        draw.line([(xs[4] + 32, ys[0] + 45), (xs[4] + 32, ys[0] + 61)], fill=(255, 255, 255), width=3)
        paste_glyph(im, xs[4] + 45, ys[0] + 38, self._render_template("√", "digit", 20, 30))
        paste_glyph(im, xs[4] + 69, ys[0] + 38, self._render_template("2", "digit", 20, 30))
        draw_sup(0, 4, "±")

        # (0,5): '√2-1?' (single-line negative offset radical)
        paste_glyph(im, xs[5] + 8, ys[0] + 38, self._render_template("√", "digit", 20, 30))
        paste_glyph(im, xs[5] + 32, ys[0] + 38, self._render_template("2", "digit", 20, 30))
        draw.line([(xs[5] + 56, ys[0] + 53), (xs[5] + 70, ys[0] + 53)], fill=(255, 255, 255), width=3)
        paste_glyph(im, xs[5] + 75, ys[0] + 38, self._render_template("1", "digit", 14, 30))
        draw_sup(0, 5, "?")

        # (1,0): two-line '1+' / '√2' with '±'
        paste_glyph(im, xs[0] + 24, ys[1] + 22, self._render_template("1", "digit", 14, 24))
        draw.line([(xs[0] + 44, ys[1] + 34), (xs[0] + 58, ys[1] + 34)], fill=(255, 255, 255), width=3)
        draw.line([(xs[0] + 51, ys[1] + 27), (xs[0] + 51, ys[1] + 41)], fill=(255, 255, 255), width=3)
        paste_glyph(im, xs[0] + 22, ys[1] + 56, self._render_template("√", "digit", 22, 26))
        paste_glyph(im, xs[0] + 48, ys[1] + 56, self._render_template("2", "digit", 22, 26))
        draw_sup(1, 0, "±")

        # (1,1): hidden clue '?'
        paste_glyph(im, xs[1] + 34, ys[1] + 26, self._render_template("?", "digit", 30, 48))

        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(im, grid, has_coloring=False, rules=[RuleId.R2L, RuleId.R2P])
        self.assertEqual(board.count_state(CellState.UNKNOWN), 0)

        self.assertEqual((board.cell(0, 0).product_sq, board.cell(0, 0).product_offset), (1, 0))
        self.assertEqual(board.cell(0, 0).raw_text, "1?")
        self.assertFalse(board.cell(0, 0).liar_marked)

        self.assertEqual((board.cell(0, 1).product_sq, board.cell(0, 1).product_offset), (0, 0))
        self.assertEqual(board.cell(0, 1).raw_text, "0±")
        self.assertTrue(board.cell(0, 1).liar_marked)

        self.assertEqual((board.cell(0, 2).product_sq, board.cell(0, 2).product_offset), (8, 0))
        self.assertEqual(board.cell(0, 2).raw_text, "2√2?")
        self.assertFalse(board.cell(0, 2).liar_marked)

        self.assertEqual((board.cell(0, 3).product_sq, board.cell(0, 3).product_offset), (2, 0))
        self.assertEqual(board.cell(0, 3).raw_text, "√2")
        self.assertFalse(board.cell(0, 3).liar_marked)

        self.assertEqual((board.cell(0, 4).product_sq, board.cell(0, 4).product_offset), (2, 1))
        self.assertEqual(board.cell(0, 4).raw_text, "1+√2±")
        self.assertTrue(board.cell(0, 4).liar_marked)

        self.assertEqual((board.cell(0, 5).product_sq, board.cell(0, 5).product_offset), (2, -1))
        self.assertEqual(board.cell(0, 5).raw_text, "√2-1?")
        self.assertFalse(board.cell(0, 5).liar_marked)

        self.assertEqual((board.cell(1, 0).product_sq, board.cell(1, 0).product_offset), (2, 1))
        self.assertEqual(board.cell(1, 0).raw_text, "1+√2±")
        self.assertTrue(board.cell(1, 0).liar_marked)

        self.assertEqual(board.cell(1, 1).state, CellState.HIDDEN_CLUE)

    def test_hud_merges_mv2_rules_from_bottom_left_tag(self) -> None:
        """Verify 3-rule +& bottom-left tags merge missing 2* MV2 rules cleanly."""
        from unittest.mock import patch
        from mv_solver.vision.hud import parse_hud

        im = Image.new("RGB", (1920, 1080), (0, 0, 0))
        with patch("mv_solver.vision.hud._read_region_lines") as mock_read, patch(
            "mv_solver.vision.hud._read_perfect_clear_counter", return_value=(0, 10, [])
        ):
            # Simulate upper-left HUD clipping the 3rd rule ([2E]) while bottom-left tag has all 3
            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/22)",
                    "[2G] Group: each continuous mine region is of size 4",
                    "[2X] Cross: clues represent the number of mines",
                ],
                ["[2G][2E][2X][@c]5x10-10-740 (Expert Mode)"],
            ]
            hud = parse_hud(im)
        self.assertEqual(hud.rules, [RuleId.R2G, RuleId.R2X, RuleId.R2E])
        self.assertTrue(hud.has_coloring)
        self.assertEqual(hud.total_mines, 10)
        self.assertEqual(hud.grid_spec, (5, 10))

    def test_classify_2e_2hash_and_hud_parsing(self) -> None:
        """Verify [2#] / [2E][2#] HUD parsing and per-cell subscript classification (V, M, D, X, A, P)."""
        from unittest.mock import patch
        from mv_solver.vision.glyphs import get_glyph_bank
        from mv_solver.vision.hud import _normalize_rule_token, parse_hud

        self.assertEqual(_normalize_rule_token("2#"), "2#")
        self.assertEqual(_normalize_rule_token("2#'"), "2#")

        hud_im = Image.new("RGB", (1920, 1080), (0, 0, 0))
        with patch("mv_solver.vision.hud._read_region_lines") as mock_read, patch(
            "mv_solver.vision.hud._read_perfect_clear_counter", return_value=(2, 10, [])
        ):
            mock_read.side_effect = [
                [
                    "[R] Mine Count: 10 (Remaining mines/cells: 10/17)",
                    "[2E] Encrypted: clues are encoded by letters.",
                    "[2#] Hashtag: clues may have different rules; the rule of each clue is annotated individually",
                ],
                ["[2E][2#][@c]5x10-10-153 (Expert Mode)"],
            ]
            hud = parse_hud(hud_im)
        self.assertEqual(hud.rules, [RuleId.R2E, RuleId.R2HASH])
        self.assertTrue(hud.has_coloring)

        bank = get_glyph_bank()
        sub_map = {t.char: t for t in bank.hash_subscripts}
        for t in bank.board_letters:
            if t.char in ("A", "D"):
                sub_map[t.char] = t

        def render_sub(ch: str, h: int) -> Image.Image:
            t = sub_map[ch]
            w = max(12, int(round(h * t.aspect)))
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in t.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        rows, cols = 2, 4
        cell_sz = 100
        ox, oy = 20, 20
        im = Image.new("RGB", (cols * cell_sz + 40, rows * cell_sz + 40), (0, 0, 0))
        draw = ImageDraw.Draw(im)
        xs = [ox + c * cell_sz for c in range(cols + 1)]
        ys = [oy + r * cell_sz for r in range(rows + 1)]
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 1:
                    draw.rectangle([xs[c], ys[r], xs[c + 1], ys[r + 1]], fill=(76, 76, 76))
        for x in xs:
            draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
        for y in ys:
            draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)

        def paste_gray(gx: int, gy: int, g: Image.Image) -> None:
            for py in range(g.size[1]):
                for px in range(g.size[0]):
                    v = g.getpixel((px, py))
                    if v > 35:
                        im.putpixel((gx + px, gy + py), (v, v, v))

        def draw_sub(r: int, c: int, ch: str) -> None:
            sg = render_sub(ch, 19)
            paste_gray(xs[c] + cell_sz - 4 - sg.size[0], ys[r] + cell_sz - 4 - sg.size[1], sg)

        # (0,0): CD_X
        paste_gray(xs[0] + 14, ys[0] + 24, self._render_template("C", "letter", 32, 40))
        paste_gray(xs[0] + 50, ys[0] + 24, self._render_template("D", "letter", 32, 40))
        draw_sub(0, 0, "X")
        # (0,1): 1_M
        paste_gray(xs[1] + 38, ys[0] + 22, self._render_template("1", "digit", 20, 44))
        draw_sub(0, 1, "M")
        # (0,2): A_V
        paste_gray(xs[2] + 28, ys[0] + 22, self._render_template("A", "letter", 38, 44))
        draw_sub(0, 2, "V")
        # (0,3): B_D
        paste_gray(xs[3] + 28, ys[0] + 22, self._render_template("B", "letter", 36, 44))
        draw_sub(0, 3, "D")
        # (1,0): CE_X
        paste_gray(xs[0] + 14, ys[1] + 24, self._render_template("C", "letter", 32, 40))
        paste_gray(xs[0] + 50, ys[1] + 24, self._render_template("E", "letter", 32, 40))
        draw_sub(1, 0, "X")
        # (1,1): 2_M
        paste_gray(xs[1] + 30, ys[1] + 22, self._render_template("2", "digit", 34, 44))
        draw_sub(1, 1, "M")
        # (1,2): E_A
        paste_gray(xs[2] + 28, ys[1] + 22, self._render_template("E", "letter", 34, 44))
        draw_sub(1, 2, "A")
        # (1,3): ? (hidden clue)
        paste_gray(xs[3] + 34, ys[1] + 26, self._render_template("?", "digit", 30, 48))

        grid = GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)
        board = classify_board(
            im, grid, has_coloring=True, rules=[RuleId.R2E, RuleId.R2HASH], max_letters=5
        )
        self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
        self.assertEqual((board.cell(0, 0).clue_pair_tokens, board.cell(0, 0).cell_rule), (("C", "D"), RuleId.R2X))
        self.assertEqual((board.cell(0, 1).clue_value, board.cell(0, 1).cell_rule), (1, RuleId.R2M))
        self.assertEqual((board.cell(0, 2).clue_letter, board.cell(0, 2).cell_rule), ("A", RuleId.V))
        self.assertEqual((board.cell(0, 3).clue_letter, board.cell(0, 3).cell_rule), ("B", RuleId.R2D))
        self.assertEqual((board.cell(1, 0).clue_pair_tokens, board.cell(1, 0).cell_rule), (("C", "E"), RuleId.R2X))
        self.assertEqual((board.cell(1, 1).clue_value, board.cell(1, 1).cell_rule), (2, RuleId.R2M))
        self.assertEqual((board.cell(1, 2).clue_letter, board.cell(1, 2).cell_rule), ("E", RuleId.R2A))
        self.assertEqual(board.cell(1, 3).state, CellState.HIDDEN_CLUE)


if __name__ == "__main__":
    unittest.main()
