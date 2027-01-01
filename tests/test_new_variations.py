"""Comprehensive tests for [2E^], [2L'], [2U], and 3-grid [2EL&] variations."""

from __future__ import annotations

import io
import random
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from PIL import Image

from mv_solver.cli import main as cli_main
from mv_solver.controller import (
    SolverController,
    _prune_redundant_batch_moves,
    format_failure_report,
)
from mv_solver.models import (
    Action,
    Board,
    Cell,
    CellState,
    DialogInfo,
    DialogKind,
    GameState,
    GameStatus,
    GridGeometry,
    HudInfo,
    Move,
    RuleId,
)
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, SolverState
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules import build_constraints
from mv_solver.solver.rules.bijection import (
    check_biregular2_complete,
    propagate_biregular2,
)
from mv_solver.solver.rules.encrypted_2e import EncryptedCaret2ECaretConstraint
from mv_solver.solver.rules.encrypted_liar_2el import EncryptedLiar2E2LConstraint
from mv_solver.solver.rules.liar_2l import Liar2LConstraint
from mv_solver.solver.rules.unbalanced_2u import Unbalanced2UConstraint
from mv_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


def _count8(mines: set[tuple[int, int]], rows: int, cols: int, r: int, c: int) -> int:
    return sum(
        1
        for dr in (-1, 0, 1)
        for dc in (-1, 0, 1)
        if (dr or dc)
        and 0 <= r + dr < rows
        and 0 <= c + dc < cols
        and (r + dr, c + dc) in mines
    )


def _make_sec_board(
    rows: int,
    cols: int,
    locked: set[tuple[int, int]] | None = None,
    rejected: set[tuple[int, int]] | None = None,
    geom: GridGeometry | None = None,
) -> Board:
    lset = locked or set()
    rset = rejected or set()
    cells: list[list[Cell]] = []
    for r in range(rows):
        row: list[Cell] = []
        for c in range(cols):
            if (r, c) in lset:
                row.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
            elif (r, c) in rset:
                row.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
            else:
                row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
        cells.append(row)
    return Board(rows, cols, cells, geometry=geom)


class TestNewRuleIllustrations(unittest.TestCase):
    """Verify exact rule-spreadsheet diagrams from commit 10a2245."""

    def test_2ecaret_rule_png(self) -> None:
        # 2ecaret-rule.png: 5x5, A->{2,4}, B->{0,4}, C->{1,3}, D->{0,2}, E->{1,3}
        # Note (0,0)=A has actual count 2 while (1,3)=A has actual count 4!
        mines = {
            (0, 1),
            (0, 3),
            (0, 4),
            (1, 0),
            (1, 2),
            (2, 0),
            (2, 4),
            (3, 2),
            (4, 0),
            (4, 2),
        }
        letters = {
            (0, 0): "A",
            (0, 2): "E",
            (1, 1): "B",
            (1, 3): "A",
            (1, 4): "C",
            (2, 1): "B",
            (2, 2): "D",
            (2, 3): "E",
            (3, 0): "A",
            (3, 1): "B",
            (3, 3): "E",
            (3, 4): "C",
            (4, 1): "E",
            (4, 3): "D",
            (4, 4): "B",
        }
        cipher_pairs = {
            0: {2, 4},  # A
            1: {0, 4},  # B
            2: {1, 3},  # C
            3: {0, 2},  # D
            4: {1, 3},  # E
        }
        pcells = [
            [
                Cell(r, c, CellState.FLAG)
                if (r, c) in mines
                else Cell(
                    r,
                    c,
                    CellState.CLUE,
                    clue_letter=letters[(r, c)],
                    raw_text=letters[(r, c)],
                )
                for c in range(5)
            ]
            for r in range(5)
        ]
        locked = {(d, l) for l, ds in cipher_pairs.items() for d in ds}
        rejected = {(d, l) for d in range(5) for l in range(5) if (d, l) not in locked}
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E_CARET], total_mines=len(mines)),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5, locked=locked, rejected=rejected),
        )
        cons = EncryptedCaret2ECaretConstraint(gs)
        st = SolverState(5, 5, total_mines=len(mines), sec_rows=5, sec_cols=5)
        for r in range(5):
            for c in range(5):
                st.assign(r * 5 + c, MINE if (r, c) in mines else SAFE)
                st.assign_sec(r * 5 + c, MINE if (r, c) in locked else SAFE)
        self.assertTrue(cons.check_complete(st))

    def test_2lprime_rule_png(self) -> None:
        # 2lprime-rule.png: 5x5, O marks exact 1 NON-LIAR per row and column
        mines = {
            (0, 0),
            (0, 1),
            (0, 3),
            (1, 4),
            (2, 2),
            (3, 0),
            (3, 1),
            (4, 0),
            (4, 2),
            (4, 3),
        }
        non_liars = {(0, 2), (1, 3), (2, 0), (3, 4), (4, 1)}
        clues = {
            (0, 2): (2, False),
            (0, 4): (3, True),
            (1, 0): (3, True),
            (1, 1): (2, True),
            (1, 2): (4, True),
            (1, 3): (3, False),
            (2, 0): (2, False),
            (2, 1): (2, True),
            (2, 3): (1, True),
            (2, 4): (2, True),
            (3, 2): (5, True),
            (3, 3): (2, True),
            (3, 4): (1, False),
            (4, 1): (4, False),
            (4, 4): (0, True),
        }
        pcells = [
            [
                Cell(r, c, CellState.FLAG)
                if (r, c) in mines
                else Cell(
                    r,
                    c,
                    CellState.CLUE,
                    clue_value=clues[(r, c)][0],
                    liar_marked=clues[(r, c)][1],
                    raw_text=f"{clues[(r, c)][0]}±"
                    if clues[(r, c)][1]
                    else str(clues[(r, c)][0]),
                )
                for c in range(5)
            ]
            for r in range(5)
        ]
        rejected = {(r, c) for r in range(5) for c in range(5) if (r, c) not in non_liars}
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2L_PRIME], total_mines=len(mines)),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5, locked=non_liars, rejected=rejected),
        )
        cons = Liar2LConstraint(gs, liar_prime=True)
        st = SolverState(5, 5, total_mines=len(mines), sec_rows=5, sec_cols=5)
        for r in range(5):
            for c in range(5):
                st.assign(r * 5 + c, MINE if (r, c) in mines else SAFE)
                st.assign_sec(r * 5 + c, MINE if (r, c) in non_liars else SAFE)
        self.assertTrue(cons.check_complete(st))

    def test_2u_rule_png(self) -> None:
        # 2u-rule.png: 5x5, column mine counts [A=2, B=0, C=4, D=1, E=3]
        mines = {
            (0, 0),
            (3, 0),
            (0, 2),
            (1, 2),
            (2, 2),
            (3, 2),
            (2, 3),
            (0, 4),
            (2, 4),
            (3, 4),
        }
        locked = {(2, 0), (0, 1), (4, 2), (1, 3), (3, 4)}
        rejected = {(r, c) for r in range(5) for c in range(5) if (r, c) not in locked}
        pcells = [
            [
                Cell(r, c, CellState.FLAG if (r, c) in mines else CellState.HIDDEN_CLUE)
                for c in range(5)
            ]
            for r in range(5)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2U], total_mines=len(mines)),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5, locked=locked, rejected=rejected),
        )
        cons = Unbalanced2UConstraint(gs)
        st = SolverState(5, 5, total_mines=len(mines), sec_rows=5, sec_cols=5)
        for r in range(5):
            for c in range(5):
                st.assign(r * 5 + c, MINE if (r, c) in mines else SAFE)
                st.assign_sec(r * 5 + c, MINE if (r, c) in locked else SAFE)
        self.assertTrue(cons.check_complete(st))

    def test_2u_2e_shared_secondary_regression_5x10_10_23(self) -> None:
        """Regression for reported [2U][2E]5x10-10-23: [2U] and [2E] share one 5x5 secondary board."""
        def _parse_pri(lines: list[str]) -> Board:
            cells = []
            for r, line in enumerate(lines):
                row = []
                for c, tok in enumerate(line.split()):
                    if tok == ".":
                        row.append(Cell(r, c, CellState.UNREVEALED))
                    elif tok == "F":
                        row.append(Cell(r, c, CellState.FLAG))
                    elif tok == "?":
                        row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                    elif tok.isdigit():
                        row.append(Cell(r, c, CellState.CLUE, clue_value=int(tok), raw_text=tok))
                    else:
                        row.append(Cell(r, c, CellState.CLUE, clue_letter=tok, raw_text=tok))
                cells.append(row)
            return Board(5, 5, cells)

        def _parse_sec(lines: list[str]) -> Board:
            cells = []
            for r, line in enumerate(lines):
                row = []
                for c, tok in enumerate(line.split()):
                    if tok == ".":
                        row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED))
                    elif tok == "O":
                        row.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
                    else:
                        row.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
                cells.append(row)
            return Board(5, 5, cells)

        engine = SolverEngine()

        # Exact stuck state from report: all 5 letters locked (A=0, B=3, C=2, D=1, E=4)
        final_gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U, RuleId.R2E],
                total_mines=10,
                remaining_mines=3,
                remaining_cells=6,
            ),
            board=_parse_pri(
                [
                    ".  F  .  .  F",
                    "?  F  ?  ?  F",
                    "2  .  2  ?  F",
                    "?  .  2  ?  F",
                    ".  2  F  2  1",
                ]
            ),
            secondary_board=_parse_sec(
                [
                    "O  X  X  X  X",
                    "X  X  X  O  X",
                    "X  X  O  X  X",
                    "X  O  X  X  X",
                    "X  X  X  X  O",
                ]
            ),
        )
        self.assertEqual(engine._tracking_layout(final_gs), (RuleId.R2E, None))
        final_moves = engine.find_forced_moves(final_gs, find_all=True)
        pri_rev = {
            (m.row, m.col)
            for m in final_moves
            if m.board_target == "primary" and m.action == Action.REVEAL
        }
        pri_flg = {
            (m.row, m.col)
            for m in final_moves
            if m.board_target == "primary" and m.action == Action.FLAG
        }
        self.assertEqual(pri_rev, {(0, 0), (2, 1), (4, 0)})
        self.assertEqual(pri_flg, {(0, 2), (0, 3), (3, 1)})

        # Initial board from report: shared secondary immediately proves the full cipher and 14 primary cells
        init_gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U, RuleId.R2E],
                total_mines=10,
                remaining_mines=10,
                remaining_cells=18,
            ),
            board=_parse_pri(
                [
                    ".  .  .  .  .",
                    "?  .  ?  .  .",
                    "C  .  .  .  .",
                    "?  .  C  .  .",
                    ".  .  .  C  D",
                ]
            ),
            secondary_board=_parse_sec(
                [
                    ".  .  .  .  .",
                    ".  .  .  .  .",
                    ".  .  .  .  .",
                    "X  .  .  .  .",
                    "X  .  X  .  .",
                ]
            ),
        )
        init_moves = engine.find_forced_moves(init_gs, find_all=True)
        true_mines = {
            (0, 1), (1, 1), (3, 1),
            (0, 2), (4, 2),
            (0, 3),
            (0, 4), (1, 4), (2, 4), (3, 4),
        }
        true_locks = {(0, 0), (3, 1), (2, 2), (1, 3), (4, 4)}
        sec_locks = {
            (m.row, m.col)
            for m in init_moves
            if m.board_target == "secondary" and m.action == Action.SECONDARY_LOCK
        }
        self.assertEqual(sec_locks, true_locks)
        for mv in init_moves:
            if mv.board_target == "primary":
                if mv.action == Action.FLAG:
                    self.assertIn((mv.row, mv.col), true_mines)
                else:
                    self.assertNotIn((mv.row, mv.col), true_mines)
            else:
                self.assertEqual(mv.board_target, "secondary")
                if mv.action == Action.SECONDARY_LOCK:
                    self.assertIn((mv.row, mv.col), true_locks)
                else:
                    self.assertNotIn((mv.row, mv.col), true_locks)


class TestNewVariationScreenshots(unittest.TestCase):
    """Verify exact forced moves and refutation soundness on all 4 real board screenshots."""

    def setUp(self) -> None:
        self.reader = ScreenReader()
        self.solver = SolverEngine()

    def _assert_all_moves_refuted(self, st: GameState, moves: list[Move]) -> None:
        sstate, cons = self.solver._init_state(st)
        assert st.board is not None
        pcols = st.board.cols
        scols = st.secondary_board.cols if st.secondary_board is not None else 0
        tcols = st.tertiary_board.cols if st.tertiary_board is not None else 0
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = self.solver.solve_feasibility_full(
                    sstate, cons, assumptions=[(mv.row * pcols + mv.col, alt)]
                )
            elif mv.board_target == "secondary":
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = self.solver.solve_feasibility_full(
                    sstate, cons, sec_assumptions=[(mv.row * scols + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = self.solver.solve_feasibility_full(
                    sstate, cons, tert_assumptions=[(mv.row * tcols + mv.col, alt)]
                )
            self.assertFalse(to, f"Timeout refuting {mv}")
            self.assertIsNone(w, f"Counterexample witness found for {mv}!")

    def test_2ecaret_board_png_exact_forced_moves(self) -> None:
        st = self.reader.read(Image.open(RULES2 / "2ecaret-board.png"))
        moves = self.solver.find_forced_moves(st, find_all=True)
        self._assert_all_moves_refuted(st, moves)

        pri_rev = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.REVEAL}
        pri_flg = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.FLAG}
        sec_lck = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_LOCK}
        sec_rej = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_REJECT}

        self.assertEqual(pri_rev, {(1, 1), (3, 1), (4, 1)})
        self.assertEqual(pri_flg, {(0, 1), (2, 1), (3, 2), (4, 3)})
        self.assertEqual(
            sec_lck,
            {(0, 2), (0, 4), (1, 2), (1, 3), (2, 1), (2, 4), (3, 0), (4, 0)},
        )
        self.assertEqual(
            sec_rej,
            {(0, 0), (0, 3), (1, 0), (2, 0), (2, 2), (3, 2), (4, 2)},
        )

    def test_2lprime_board_png_exact_forced_moves(self) -> None:
        st = self.reader.read(Image.open(RULES2 / "2lprime-board.png"))
        moves = self.solver.find_forced_moves(st, find_all=True)
        self._assert_all_moves_refuted(st, moves)

        pri_rev = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.REVEAL}
        pri_flg = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.FLAG}
        sec_lck = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_LOCK}
        sec_rej = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_REJECT}

        self.assertEqual(pri_rev, {(3, 2), (4, 2)})
        self.assertEqual(pri_flg, set())
        self.assertEqual(sec_lck, set())
        self.assertEqual(sec_rej, {(4, 0), (4, 1)})

    def test_2u_board_png_exact_forced_moves(self) -> None:
        st = self.reader.read(Image.open(RULES2 / "2u-board.png"))
        moves = self.solver.find_forced_moves(st, find_all=True)
        self._assert_all_moves_refuted(st, moves)

        pri_rev = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.REVEAL}
        pri_flg = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.FLAG}
        sec_lck = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_LOCK}
        sec_rej = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_REJECT}

        self.assertEqual(pri_rev, {(0, 4), (3, 2), (4, 3), (4, 4)})
        self.assertEqual(pri_flg, {(0, 2), (1, 2), (2, 2), (4, 2)})
        self.assertEqual(sec_lck, {(0, 4), (4, 2)})
        self.assertEqual(
            sec_rej,
            {
                (0, 0),
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 4),
                (2, 2),
                (2, 4),
                (3, 2),
                (3, 3),
                (4, 0),
                (4, 1),
                (4, 3),
            },
        )

    def test_2el_board_png_exact_forced_moves_and_cli_inspect(self) -> None:
        img_path = RULES2 / "2el-board.png"
        st = self.reader.read(Image.open(img_path))
        moves = self.solver.find_forced_moves(st, find_all=True)
        self._assert_all_moves_refuted(st, moves)

        pri_rev = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.REVEAL}
        pri_flg = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.FLAG}
        sec_lck = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_LOCK}
        tert_lck = {(m.row, m.col) for m in moves if m.board_target == "tertiary" and m.action == Action.SECONDARY_LOCK}
        sec_rej = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_REJECT}
        tert_rej = {(m.row, m.col) for m in moves if m.board_target == "tertiary" and m.action == Action.SECONDARY_REJECT}

        self.assertEqual(pri_rev, {(2, 4), (3, 4), (4, 4)})
        self.assertEqual(
            pri_flg,
            {(0, 0), (0, 1), (1, 0), (1, 2), (2, 3), (3, 1), (3, 3), (4, 2), (4, 3)},
        )
        self.assertEqual(sec_lck, {(0, 4), (1, 3), (2, 1), (3, 0), (4, 2)})
        self.assertEqual(tert_lck, {(0, 3), (1, 1), (2, 0), (3, 2), (4, 4)})
        self.assertEqual(len(sec_rej), 17)
        self.assertEqual(len(tert_rej), 16)

        # Verify CLI inspect renders all 3 grids and [sec]/[tert] tags cleanly
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["inspect", str(img_path)])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Tertiary: 5x5", out)
        self.assertIn("[sec]", out)
        self.assertIn("[tert]", out)


class TestBiregular2AndNewRulesFuzzSoundness(unittest.TestCase):
    """Exact domain-consistency and soundness fuzzing for [2E^], [2L'], [2U], and [2EL&]."""

    def setUp(self) -> None:
        self.rng = random.Random(102245)
        self.solver = SolverEngine()

    def test_propagate_biregular2_exact_domain_consistency(self) -> None:
        # Compare propagate_biregular2 against brute-force enumeration of all 2-regular 4x4 matrices
        k = 4
        all_2reg: list[list[int]] = []
        row_pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
        for r0 in row_pairs:
            for r1 in row_pairs:
                for r2 in row_pairs:
                    for r3 in row_pairs:
                        col_cnt = [0] * k
                        mat = [SAFE] * (k * k)
                        for r, (c1, c2) in enumerate((r0, r1, r2, r3)):
                            mat[r * k + c1] = MINE
                            mat[r * k + c2] = MINE
                            col_cnt[c1] += 1
                            col_cnt[c2] += 1
                        if all(x == 2 for x in col_cnt):
                            all_2reg.append(mat)
        self.assertEqual(len(all_2reg), 90)

        for _ in range(80):
            partial = [UNKNOWN] * (k * k)
            for idx in range(k * k):
                p = self.rng.random()
                if p < 0.18:
                    partial[idx] = SAFE
                elif p < 0.28:
                    partial[idx] = MINE

            compatible = [
                mat
                for mat in all_2reg
                if all(partial[i] in (UNKNOWN, mat[i]) for i in range(k * k))
            ]
            st = SolverState(k, k, sec_rows=k, sec_cols=k)
            for i, v in enumerate(partial):
                if v != UNKNOWN:
                    st.assign_sec(i, v)
            ok = propagate_biregular2(st, k)
            self.assertEqual(ok, bool(compatible))
            if compatible:
                for i in range(k * k):
                    vals_i = {mat[i] for mat in compatible}
                    if len(vals_i) == 1:
                        self.assertEqual(st.sec_vals[i], next(iter(vals_i)))
                    else:
                        self.assertEqual(st.sec_vals[i], UNKNOWN)
                for mat in compatible[:3]:
                    st_c = SolverState(k, k, sec_rows=k, sec_cols=k)
                    for i, v in enumerate(mat):
                        st_c.assign_sec(i, v)
                    self.assertTrue(check_biregular2_complete(st_c, k))

    def _random_biregular2(self, k: int) -> list[set[int]]:
        # Construct a valid 2-regular bipartite graph via union of two disjoint permutations
        while True:
            p1 = list(range(k))
            p2 = list(range(k))
            self.rng.shuffle(p1)
            self.rng.shuffle(p2)
            if all(p1[l] != p2[l] for l in range(k)):
                return [{p1[l], p2[l]} for l in range(k)]

    def test_fuzz_2ecaret_and_combinations_soundness(self) -> None:
        k = 5
        for extra in ([], [RuleId.R2D], [RuleId.R2M], [RuleId.R2X], [RuleId.R2A]):
            use_mod = RuleId.R2M in extra
            ck = 3 if use_mod else k
            for _ in range(8):
                mines = set(
                    self.rng.sample(
                        [(r, c) for r in range(k) for c in range(k)],
                        self.rng.randint(5, 11),
                    )
                )
                cipher = self._random_biregular2(ck)
                digit_to_letters: dict[int, list[int]] = {d: [] for d in range(ck)}
                for l_idx, ds in enumerate(cipher):
                    for d in ds:
                        digit_to_letters[d].append(l_idx)

                safe_cells = [(r, c) for r in range(k) for c in range(k) if (r, c) not in mines]
                pcells: list[list[Cell]] = []
                valid_board = True
                rev_set = set(self.rng.sample(safe_cells, min(len(safe_cells), self.rng.randint(5, 10))))

                # Precompute area components if [2A]
                comp_area: dict[tuple[int, int], int] = {}
                comp_id_map: dict[tuple[int, int], int] = {}
                if RuleId.R2A in extra:
                    cid = 0
                    rem_m = set(mines)
                    while rem_m:
                        seed = next(iter(rem_m))
                        stack = [seed]
                        rem_m.remove(seed)
                        comp = [seed]
                        while stack:
                            cr, cc = stack.pop()
                            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                                nb = (cr + dr, cc + dc)
                                if nb in rem_m:
                                    rem_m.remove(nb)
                                    stack.append(nb)
                                    comp.append(nb)
                        for cell_xy in comp:
                            comp_id_map[cell_xy] = cid
                            comp_area[cell_xy] = len(comp)
                        cid += 1

                for r in range(k):
                    row: list[Cell] = []
                    for c in range(k):
                        colored = (r + c) % 2 == 1
                        if (r, c) not in rev_set:
                            row.append(Cell(r, c, CellState.UNREVEALED, colored=colored))
                            continue
                        if RuleId.R2X in extra:
                            cm = sum(
                                1
                                for dr in (-1, 0, 1)
                                for dc in (-1, 0, 1)
                                if (dr or dc)
                                and 0 <= r + dr < k
                                and 0 <= c + dc < k
                                and (r + dr, c + dc) in mines
                                and ((r + dr + c + dc) % 2 == 1)
                            )
                            um = _count8(mines, k, k, r, c) - cm
                            if cm >= ck or um >= ck:
                                valid_board = False
                                break
                            t1 = chr(ord("A") + self.rng.choice(digit_to_letters[cm]))
                            t2 = chr(ord("A") + self.rng.choice(digit_to_letters[um]))
                            if self.rng.random() < 0.5:
                                t1, t2 = t2, t1
                            row.append(
                                Cell(
                                    r,
                                    c,
                                    CellState.CLUE,
                                    colored=colored,
                                    clue_pair_tokens=(t1, t2),
                                    raw_text=f"{t1}{t2}",
                                )
                            )
                        else:
                            if RuleId.R2A in extra:
                                seen_cids = {
                                    comp_id_map[(r + dr, c + dc)]
                                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                                    if (r + dr, c + dc) in comp_id_map
                                }
                                cnt = sum(
                                    next(
                                        comp_area[xy]
                                        for xy, id_v in comp_id_map.items()
                                        if id_v == scid
                                    )
                                    for scid in seen_cids
                                )
                            elif RuleId.R2D in extra:
                                cnt = sum(
                                    1
                                    for rr in range(r - 2, r + 1)
                                    for cc in range(c - 1, c + 2)
                                    if 0 <= rr < k and 0 <= cc < k and (rr, cc) in mines
                                )
                            else:
                                cnt = _count8(mines, k, k, r, c)
                            if use_mod:
                                cnt %= 3
                            if cnt >= ck:
                                valid_board = False
                                break
                            let = chr(ord("A") + self.rng.choice(digit_to_letters[cnt]))
                            row.append(
                                Cell(
                                    r,
                                    c,
                                    CellState.CLUE,
                                    colored=colored,
                                    clue_letter=let,
                                    raw_text=let,
                                )
                            )
                    if not valid_board:
                        break
                    pcells.append(row)
                if not valid_board:
                    continue

                true_sec = {(d, l) for l, ds in enumerate(cipher) for d in ds}
                false_sec = [(d, l) for d in range(ck) for l in range(ck) if (d, l) not in true_sec]
                pre_rej = set(self.rng.sample(false_sec, min(len(false_sec), 3)))
                rules = [RuleId.R2E_CARET, *extra]
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=rules,
                        has_coloring=RuleId.R2X in extra,
                        total_mines=len(mines),
                        remaining_mines=len(mines),
                        remaining_cells=k * k - len(rev_set),
                    ),
                    board=Board(k, k, pcells),
                    secondary_board=_make_sec_board(ck, ck, rejected=pre_rej),
                )
                moves = self.solver.find_forced_moves(gs, find_all=True, node_limit=20_000)
                for mv in moves:
                    if mv.board_target == "primary":
                        if mv.action == Action.FLAG:
                            self.assertIn((mv.row, mv.col), mines)
                        else:
                            self.assertNotIn((mv.row, mv.col), mines)
                    else:
                        if mv.action == Action.SECONDARY_LOCK:
                            self.assertIn((mv.row, mv.col), true_sec)
                        else:
                            self.assertNotIn((mv.row, mv.col), true_sec)

    def test_fuzz_2lprime_and_2u_and_2el_soundness(self) -> None:
        k = 5
        # 1. [2L'] + optional [2D] / [2M]
        for extra in ([], [RuleId.R2D], [RuleId.R2M]):
            use_mod = RuleId.R2M in extra
            for _ in range(10):
                perm = list(range(k))
                self.rng.shuffle(perm)
                non_liars = {(r, perm[r]) for r in range(k)}
                rem_pool = [(r, c) for r in range(k) for c in range(k) if (r, c) not in non_liars]
                mines = set(self.rng.sample(rem_pool, self.rng.randint(6, 10)))
                safe_pool = [xy for xy in [(r, c) for r in range(k) for c in range(k)] if xy not in mines]
                rev = set(self.rng.sample(safe_pool, min(len(safe_pool), self.rng.randint(6, 11))))

                pcells: list[list[Cell]] = []
                for r in range(k):
                    row: list[Cell] = []
                    for c in range(k):
                        if (r, c) not in rev:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                            continue
                        if RuleId.R2D in extra:
                            actual = sum(
                                1
                                for rr in range(r - 2, r + 1)
                                for cc in range(c - 1, c + 2)
                                if 0 <= rr < k and 0 <= cc < k and (rr, cc) in mines
                            )
                        else:
                            actual = _count8(mines, k, k, r, c)
                        if use_mod:
                            actual %= 3
                        if (r, c) in non_liars:
                            val = actual
                        else:
                            max_v = 3 if use_mod else 8
                            opts = [v for v in (actual - 1, actual + 1) if 0 <= v <= max_v]
                            val = self.rng.choice(opts)
                        row.append(Cell(r, c, CellState.CLUE, clue_value=val, raw_text=f"{val}?"))
                    pcells.append(row)

                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[RuleId.R2L_PRIME, *extra],
                        total_mines=len(mines),
                        remaining_mines=len(mines),
                        remaining_cells=k * k - len(rev),
                    ),
                    board=Board(k, k, pcells),
                    secondary_board=_make_sec_board(k, k),
                )
                moves = self.solver.find_forced_moves(gs, find_all=True, node_limit=20_000)
                for mv in moves:
                    if mv.board_target == "primary":
                        if mv.action == Action.FLAG:
                            self.assertIn((mv.row, mv.col), mines)
                        else:
                            self.assertNotIn((mv.row, mv.col), mines)
                    else:
                        if mv.action == Action.SECONDARY_LOCK:
                            self.assertIn((mv.row, mv.col), non_liars)
                        else:
                            self.assertNotIn((mv.row, mv.col), non_liars)

        # 2. [2U] (5x5 and 5x4 rectangular), 2-grid shared-secondary [2U][2E],
        #    3-grid [2U][2L], and 3-grid shared-secondary [2U][2E][2L]
        for rows, cols, mode in (
            (5, 5, "2u"),
            (5, 4, "2u"),
            (5, 5, "2u2e"),
            (5, 5, "2u2l"),
            (5, 5, "2u2e2l"),
        ):
            for _ in range(8):
                col_counts = self.rng.sample(
                    list(range(cols if rows == cols else rows + 1)), cols
                )
                mines: set[tuple[int, int]] = set()
                for c, cnt in enumerate(col_counts):
                    for r in self.rng.sample(list(range(rows)), cnt):
                        mines.add((r, c))
                # In MV2 [2U][2E], the cipher letters A.. equal the column mine counts
                cipher = list(col_counts)
                d2l = {d: chr(ord("A") + l) for l, d in enumerate(cipher)}
                has_2e = "2e" in mode
                has_2l = "2l" in mode
                liar_perm = list(range(cols))
                self.rng.shuffle(liar_perm)
                liars = {(r, liar_perm[r]) for r in range(rows)} if has_2l else set()
                if has_2l and (liars & mines):
                    continue
                safe_pool = [
                    (r, c) for r in range(rows) for c in range(cols) if (r, c) not in mines
                ]
                if has_2e and not has_2l and any(
                    _count8(mines, rows, cols, r, c) >= rows for r, c in safe_pool
                ):
                    continue
                rev = set(self.rng.sample(safe_pool, min(len(safe_pool), self.rng.randint(5, 10))))
                pcells = []
                bad_clue = False
                for r in range(rows):
                    row = []
                    for c in range(cols):
                        if (r, c) not in rev:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                        else:
                            cnt = _count8(mines, rows, cols, r, c)
                            if (r, c) in liars:
                                opts = [v for v in (cnt - 1, cnt + 1) if 0 <= v < (rows if has_2e else 9)]
                                if not opts:
                                    bad_clue = True
                                    break
                                disp = self.rng.choice(opts)
                            else:
                                disp = cnt
                            if has_2e:
                                if disp >= rows:
                                    bad_clue = True
                                    break
                                let = d2l[disp]
                                row.append(Cell(r, c, CellState.CLUE, clue_letter=let, raw_text=let))
                            else:
                                row.append(Cell(r, c, CellState.CLUE, clue_value=disp, raw_text=str(disp)))
                    if bad_clue:
                        break
                    pcells.append(row)
                if bad_clue:
                    continue
                u_rows = cols if rows == cols else rows + 1
                u_board = _make_sec_board(u_rows, cols)
                if mode == "2u":
                    rules = [RuleId.R2U]
                    sec_b = u_board
                    tert_b: Board | None = None
                elif mode == "2u2e":
                    rules = [RuleId.R2E, RuleId.R2U]
                    sec_b = u_board
                    tert_b = None
                elif mode == "2u2l":
                    rules = [RuleId.R2L, RuleId.R2U]
                    sec_b = _make_sec_board(rows, cols)
                    tert_b = u_board
                else:  # 2u2e2l
                    rules = [RuleId.R2E, RuleId.R2L, RuleId.R2U]
                    sec_b = u_board
                    tert_b = _make_sec_board(rows, cols)
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=rules,
                        total_mines=len(mines),
                        remaining_mines=len(mines),
                        remaining_cells=rows * cols - len(rev),
                    ),
                    board=Board(rows, cols, pcells),
                    secondary_board=sec_b,
                    tertiary_board=tert_b,
                )
                moves = self.solver.find_forced_moves(gs, find_all=True, node_limit=20_000)
                true_u = {(col_counts[c], c) for c in range(cols)}
                for mv in moves:
                    if mv.board_target == "primary":
                        if mv.action == Action.FLAG:
                            self.assertIn((mv.row, mv.col), mines)
                        else:
                            self.assertNotIn((mv.row, mv.col), mines)
                    elif mv.board_target == "secondary":
                        truth = liars if mode == "2u2l" else true_u
                        if mv.action == Action.SECONDARY_LOCK:
                            self.assertIn((mv.row, mv.col), truth)
                        else:
                            self.assertNotIn((mv.row, mv.col), truth)
                    else:
                        truth = true_u if mode == "2u2l" else liars
                        if mv.action == Action.SECONDARY_LOCK:
                            self.assertIn((mv.row, mv.col), truth)
                        else:
                            self.assertNotIn((mv.row, mv.col), truth)

        # 3. 3-grid [2EL&] variants ([2E][2L], [2E^][2L], [2E][2L'], [2E][2L][2D])
        for e_rule, l_rule, extra in (
            (RuleId.R2E, RuleId.R2L, []),
            (RuleId.R2E_CARET, RuleId.R2L, []),
            (RuleId.R2E, RuleId.R2L_PRIME, []),
            (RuleId.R2E, RuleId.R2L, [RuleId.R2D]),
        ):
            is_caret = e_rule == RuleId.R2E_CARET
            is_lprime = l_rule == RuleId.R2L_PRIME
            for _ in range(8):
                perm = list(range(k))
                self.rng.shuffle(perm)
                tert_ones = {(r, perm[r]) for r in range(k)}
                non_ones = [(r, c) for r in range(k) for c in range(k) if (r, c) not in tert_ones]
                mines = set(self.rng.sample(non_ones, self.rng.randint(6, 10)))

                if is_caret:
                    ciph_sets = self._random_biregular2(k)
                else:
                    cp = list(range(k))
                    self.rng.shuffle(cp)
                    ciph_sets = [{cp[l]} for l in range(k)]
                true_sec = {(d, l) for l, ds in enumerate(ciph_sets) for d in ds}

                safe_pool = [(r, c) for r in range(k) for c in range(k) if (r, c) not in mines]
                pcells = []
                rev = set(self.rng.sample(safe_pool, min(len(safe_pool), self.rng.randint(7, 12))))
                ok_puzzle = True
                for r in range(k):
                    row = []
                    for c in range(k):
                        if (r, c) not in rev:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                            continue
                        if RuleId.R2D in extra:
                            actual = sum(
                                1
                                for rr in range(r - 2, r + 1)
                                for cc in range(c - 1, c + 2)
                                if 0 <= rr < k and 0 <= cc < k and (rr, cc) in mines
                            )
                        else:
                            actual = _count8(mines, k, k, r, c)
                        is_truth = ((r, c) in tert_ones) if is_lprime else ((r, c) not in tert_ones)
                        cand_letters = [
                            l_idx
                            for l_idx, ds in enumerate(ciph_sets)
                            if (actual in ds if is_truth else any(abs(actual - d) == 1 for d in ds))
                        ]
                        if not cand_letters:
                            ok_puzzle = False
                            break
                        let = chr(ord("A") + self.rng.choice(cand_letters))
                        row.append(Cell(r, c, CellState.CLUE, clue_letter=let, raw_text=f"{let}?"))
                    if not ok_puzzle:
                        break
                    pcells.append(row)
                if not ok_puzzle:
                    continue

                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[e_rule, l_rule, *extra],
                        total_mines=len(mines),
                        remaining_mines=len(mines),
                        remaining_cells=k * k - len(rev),
                    ),
                    board=Board(k, k, pcells),
                    secondary_board=_make_sec_board(k, k),
                    tertiary_board=_make_sec_board(k, k),
                )
                cons = build_constraints(gs)
                self.assertTrue(any(isinstance(c, EncryptedLiar2E2LConstraint) for c in cons))
                moves = self.solver.find_forced_moves(gs, find_all=True, node_limit=20_000)
                for mv in moves:
                    if mv.board_target == "primary":
                        if mv.action == Action.FLAG:
                            self.assertIn((mv.row, mv.col), mines)
                        else:
                            self.assertNotIn((mv.row, mv.col), mines)
                    elif mv.board_target == "secondary":
                        if mv.action == Action.SECONDARY_LOCK:
                            self.assertIn((mv.row, mv.col), true_sec)
                        else:
                            self.assertNotIn((mv.row, mv.col), true_sec)
                    else:
                        if mv.action == Action.SECONDARY_LOCK:
                            self.assertIn((mv.row, mv.col), tert_ones)
                        else:
                            self.assertNotIn((mv.row, mv.col), tert_ones)


class TestControllerThreeGridAndBatchPruning(unittest.TestCase):
    """Verify batch pruning and end-to-end 3-grid controller execution."""

    def test_prune_redundant_batch_moves_2ecaret_2lprime_2u_and_3grid_2el(self) -> None:
        empty5 = Board(5, 5, [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)])

        # 1. [2E^]: 1 lock in row 0 does NOT prune row 0; 1 pre-locked + 1 batch lock in row 1 DOES prune row 1
        sec_caret = _make_sec_board(5, 5, locked={(1, 4)})
        gs_caret = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E_CARET]),
            board=empty5,
            secondary_board=sec_caret,
        )
        moves_caret = [
            Move(0, 1, Action.SECONDARY_LOCK, "secondary"),
            Move(1, 2, Action.SECONDARY_LOCK, "secondary"),
            Move(0, 3, Action.SECONDARY_REJECT, "secondary"),  # kept (only 1 lock in row 0 / col 3)
            Move(1, 0, Action.SECONDARY_REJECT, "secondary"),  # pruned (row 1 now has 2 locks)
        ]
        self.assertEqual(
            _prune_redundant_batch_moves(moves_caret, gs_caret),
            [
                Move(0, 1, Action.SECONDARY_LOCK, "secondary"),
                Move(1, 2, Action.SECONDARY_LOCK, "secondary"),
                Move(0, 3, Action.SECONDARY_REJECT, "secondary"),
            ],
        )

        # 2. [2L']: lock prunes row/col AND primary FLAG prunes matching secondary (r, c)
        gs_lp = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2L_PRIME]),
            board=empty5,
            secondary_board=_make_sec_board(5, 5),
        )
        moves_lp = [
            Move(2, 2, Action.FLAG, "primary"),
            Move(0, 4, Action.SECONDARY_LOCK, "secondary"),
            Move(0, 1, Action.SECONDARY_REJECT, "secondary"),  # pruned by row 0 lock
            Move(2, 2, Action.SECONDARY_REJECT, "secondary"),  # pruned by primary FLAG
            Move(3, 1, Action.SECONDARY_REJECT, "secondary"),  # kept
        ]
        self.assertEqual(
            _prune_redundant_batch_moves(moves_lp, gs_lp),
            [
                Move(2, 2, Action.FLAG, "primary"),
                Move(0, 4, Action.SECONDARY_LOCK, "secondary"),
                Move(3, 1, Action.SECONDARY_REJECT, "secondary"),
            ],
        )

        # 3. 3-grid [2E][2L]: secondary lock prunes secondary only; tertiary lock + primary FLAG prune tertiary only
        gs_2el = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E, RuleId.R2L]),
            board=empty5,
            secondary_board=_make_sec_board(5, 5),
            tertiary_board=_make_sec_board(5, 5),
        )
        moves_2el = [
            Move(1, 2, Action.FLAG, "primary"),
            Move(3, 0, Action.SECONDARY_LOCK, "secondary"),
            Move(0, 3, Action.SECONDARY_LOCK, "tertiary"),
            Move(3, 4, Action.SECONDARY_REJECT, "secondary"),  # pruned (sec row 3)
            Move(1, 2, Action.SECONDARY_REJECT, "secondary"),  # KEPT (cipher board unaffected by primary flag)
            Move(0, 3, Action.SECONDARY_REJECT, "secondary"),  # KEPT (tert lock doesn't affect sec)
            Move(1, 2, Action.SECONDARY_REJECT, "tertiary"),   # pruned (primary flag -> tert liar board)
            Move(2, 3, Action.SECONDARY_REJECT, "tertiary"),   # pruned (tert col 3)
            Move(4, 1, Action.SECONDARY_REJECT, "tertiary"),   # KEPT
        ]
        self.assertEqual(
            _prune_redundant_batch_moves(moves_2el, gs_2el),
            [
                Move(1, 2, Action.FLAG, "primary"),
                Move(3, 0, Action.SECONDARY_LOCK, "secondary"),
                Move(0, 3, Action.SECONDARY_LOCK, "tertiary"),
                Move(1, 2, Action.SECONDARY_REJECT, "secondary"),
                Move(0, 3, Action.SECONDARY_REJECT, "secondary"),
                Move(4, 1, Action.SECONDARY_REJECT, "tertiary"),
            ],
        )

    def test_controller_3grid_2el_full_playthrough_and_failure_report(self) -> None:
        # Use the exact 2el-board.png ground truth (selecting the unique mine layout after revealing col 4)
        mines = {
            (0, 0),
            (0, 1),
            (0, 4),
            (1, 0),
            (1, 2),
            (2, 3),
            (3, 1),
            (3, 3),
            (4, 2),
            (4, 3),
        }
        liars = {(0, 3), (1, 1), (2, 0), (3, 2), (4, 4)}
        cipher = {3: "A", 2: "B", 4: "C", 1: "D", 0: "E"}
        liar_vals = {(0, 3): 3, (1, 1): 3, (2, 0): 3, (3, 2): 4, (4, 4): 3}
        hidden = {(2, 1), (3, 0)}

        tert_geom = GridGeometry(5, 5, [100 + c * 80 for c in range(6)], [100 + r * 80 for r in range(6)])
        pri_geom = GridGeometry(5, 5, [600 + c * 80 for c in range(6)], [100 + r * 80 for r in range(6)])
        sec_geom = GridGeometry(5, 5, [1100 + c * 80 for c in range(6)], [100 + r * 80 for r in range(6)])

        class _ThreeGridBackend:
            def __init__(self) -> None:
                self.rev = {
                    (0, 2),
                    (0, 3),
                    (1, 1),
                    (1, 3),
                    (2, 0),
                    (2, 1),
                    (2, 2),
                    (3, 0),
                    (3, 2),
                    (4, 0),
                    (4, 1),
                }
                self.flg: set[tuple[int, int]] = set()
                self.sec_lck: set[tuple[int, int]] = set()
                self.sec_rej: set[tuple[int, int]] = {(0, 1), (0, 3), (4, 4)}
                self.tert_lck: set[tuple[int, int]] = set()
                self.tert_rej: set[tuple[int, int]] = {(0, 2), (1, 3), (2, 1), (3, 0)}
                self.redundant_clicks = 0
                self.tert_clicks = 0
                self.sec_clicks = 0

            def should_abort(self) -> bool:
                return False

            def capture(self) -> Image.Image:
                h = hash(
                    (
                        frozenset(self.rev),
                        frozenset(self.flg),
                        frozenset(self.sec_lck),
                        frozenset(self.sec_rej),
                        frozenset(self.tert_lck),
                        frozenset(self.tert_rej),
                    )
                ) & 0xFFFFFF
                return Image.new("RGB", (1600, 700), (h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF))

            def read(self, _im: Image.Image) -> GameState:
                if len(self.rev) + len(self.flg) == 25:
                    return GameState(
                        status=GameStatus.PERFECT_CLEAR,
                        dialog=DialogInfo(kind=DialogKind.PERFECT_CLEAR),
                        hud=HudInfo(
                            rules=[RuleId.R2E, RuleId.R2L],
                            total_mines=10,
                            remaining_mines=0,
                            remaining_cells=0,
                        ),
                    )
                pcells: list[list[Cell]] = []
                for r in range(5):
                    row: list[Cell] = []
                    for c in range(5):
                        if (r, c) in self.flg:
                            row.append(Cell(r, c, CellState.FLAG))
                        elif (r, c) in self.rev:
                            if (r, c) in hidden:
                                row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                            else:
                                cnt = _count8(mines, 5, 5, r, c)
                                dv = liar_vals[(r, c)] if (r, c) in liars else cnt
                                let = cipher[dv]
                                marked = (r, c) in self.tert_lck
                                decided = marked or ((r, c) in self.tert_rej)
                                sup = "±" if marked else ("" if decided else "?")
                                row.append(
                                    Cell(
                                        r,
                                        c,
                                        CellState.CLUE,
                                        clue_letter=let,
                                        liar_marked=marked,
                                        raw_text=f"{let}{sup}",
                                    )
                                )
                        else:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                    pcells.append(row)
                return GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[RuleId.R2E, RuleId.R2L],
                        total_mines=10,
                        remaining_mines=10 - len(self.flg),
                        remaining_cells=25 - len(self.rev) - len(self.flg),
                        puzzle_id="[2E][2L][&&]5x15-10-576",
                    ),
                    board=Board(5, 5, pcells, geometry=pri_geom),
                    secondary_board=_make_sec_board(5, 5, self.sec_lck, self.sec_rej, geom=sec_geom),
                    tertiary_board=_make_sec_board(5, 5, self.tert_lck, self.tert_rej, geom=tert_geom),
                )

            def click(self, x: int, y: int, button: str) -> None:
                r = (y - 100) // 80
                if x < 550:
                    c = (x - 100) // 80
                    self.tert_clicks += 1
                    if (r, c) in self.tert_lck or (r, c) in self.tert_rej:
                        self.redundant_clicks += 1
                        return
                    if button == "right":
                        self.tert_lck.add((r, c))
                        for k_idx in range(5):
                            if k_idx != c:
                                self.tert_rej.add((r, k_idx))
                            if k_idx != r:
                                self.tert_rej.add((k_idx, c))
                    else:
                        self.tert_rej.add((r, c))
                elif x < 1050:
                    c = (x - 600) // 80
                    if button == "right":
                        self.flg.add((r, c))
                        if (r, c) not in self.tert_lck:
                            self.tert_rej.add((r, c))
                    else:
                        self.rev.add((r, c))
                        if (r, c) in hidden:
                            self.tert_rej.add((r, c))
                else:
                    c = (x - 1100) // 80
                    self.sec_clicks += 1
                    if (r, c) in self.sec_lck or (r, c) in self.sec_rej:
                        self.redundant_clicks += 1
                        return
                    if button == "right":
                        self.sec_lck.add((r, c))
                        for k_idx in range(5):
                            if k_idx != c:
                                self.sec_rej.add((r, k_idx))
                            if k_idx != r:
                                self.sec_rej.add((k_idx, c))
                    else:
                        self.sec_rej.add((r, c))

        backend = _ThreeGridBackend()
        init_gs = backend.read(backend.capture())
        report = format_failure_report(
            outcome="STUCK",
            message="diag",
            mode="batch",
            puzzle_steps=1,
            current_state=init_gs,
            initial_state=init_gs,
            final_board_state=init_gs,
            clicked_moves=[Move(0, 3, Action.SECONDARY_LOCK, "tertiary", "test")],
            puzzle_moves=[(1, Move(0, 3, Action.SECONDARY_LOCK, "tertiary", "test"))],
        )
        self.assertIn("Initial board tertiary (5x5):", report)
        self.assertIn("on tertiary board", report)

        ctrl = SolverController(backend=backend, reader=backend)  # type: ignore[arg-type]
        res = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.0)
        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        self.assertEqual(backend.redundant_clicks, 0)
        self.assertEqual(backend.sec_clicks, 5)
        self.assertEqual(backend.tert_clicks, 5)


class TestEncryptedCaretPipeClues(unittest.TestCase):
    """Tests for [2E^] half-decoded (`1|D`, `2|B`) and fully-decoded (`0|1`, `3|4`) pipe clues."""

    def test_vision_2ecaret_pipe_clues_bright_dimmed_and_multiresolution(self) -> None:
        from PIL import ImageDraw

        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        bsz = bank.size
        digit_map = {t.char: t for t in bank.board}
        letter_map = {t.char: t for t in bank.board_letters}

        def _render_tpl(t, w: int, h: int, peak: int = 255) -> Image.Image:
            raw = bytes(max(0, min(255, int(round(v * peak)))) for v in t.norm_vec)
            return Image.frombytes("L", (bsz, bsz), raw).resize((w, h), Image.Resampling.BILINEAR)

        def _paste_gray(im: Image.Image, gx: int, gy: int, g: Image.Image) -> None:
            for py in range(g.size[1]):
                for px in range(g.size[0]):
                    v = g.getpixel((px, py))
                    if v > 35:
                        cur = im.getpixel((gx + px, gy + py))[0]
                        nv = max(cur, v)
                        im.putpixel((gx + px, gy + py), (nv, nv, nv))

        # Build a 5x5 [2E^] board matching the mid-game screenshot of [2E^]5x10-10-536
        rows, cols = 5, 5
        cell_sz = 90
        ox, oy = 30, 30
        base_im = Image.new("RGB", (cols * cell_sz + 60, rows * cell_sz + 60), (0, 0, 0))
        draw = ImageDraw.Draw(base_im)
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

        def _draw_pipe_cell(r: int, c: int, t1: str, t2: str, *, dimmed: bool = False) -> None:
            is_gray = (r + c) % 2 == 1
            peak = (165 if is_gray else 128) if dimmed else 255
            x0, y0 = xs[c], ys[r]
            gh = 34
            pipe_h = 48
            pipe_w = 5
            g1_tpl = digit_map[t1] if t1.isdigit() else letter_map[t1]
            g2_tpl = digit_map[t2] if t2.isdigit() else letter_map[t2]
            w1 = max(10, int(round(gh * g1_tpl.aspect)))
            w2 = max(10, int(round(gh * g2_tpl.aspect)))
            gap = 6
            total_w = w1 + gap + pipe_w + gap + w2
            sx = x0 + (cell_sz - total_w) // 2
            cy = y0 + cell_sz // 2
            _paste_gray(base_im, sx, cy - gh // 2, _render_tpl(g1_tpl, w1, gh, peak=peak))
            px0 = sx + w1 + gap
            draw.rectangle(
                [px0, cy - pipe_h // 2, px0 + pipe_w - 1, cy + pipe_h // 2],
                fill=(peak, peak, peak),
            )
            _paste_gray(
                base_im, px0 + pipe_w + gap, cy - gh // 2, _render_tpl(g2_tpl, w2, gh, peak=peak)
            )

        def _draw_question(r: int, c: int) -> None:
            x0, y0 = xs[c], ys[r]
            q_tpl = digit_map["?"]
            qh = 46
            qw = max(14, int(round(qh * q_tpl.aspect)))
            _paste_gray(
                base_im,
                x0 + (cell_sz - qw) // 2,
                y0 + (cell_sz - qh) // 2,
                _render_tpl(q_tpl, qw, qh, peak=140),
            )

        def _draw_flag(r: int, c: int) -> None:
            x0, y0 = xs[c], ys[r]
            draw.rectangle([x0 + 30, y0 + 20, x0 + 58, y0 + 44], fill=(230, 230, 0))
            draw.rectangle([x0 + 30, y0 + 20, x0 + 36, y0 + 68], fill=(230, 230, 0))

        pipe_specs = {
            (0, 0): ("1", "D", True),
            (0, 2): ("1", "D", False),
            (1, 0): ("2", "B", True),
            (1, 1): ("2", "B", False),
            (2, 0): ("0", "1", True),
            (2, 4): ("3", "4", False),
            (3, 0): ("1", "D", True),
            (3, 1): ("1", "D", False),
            (3, 3): ("3", "4", False),
            (4, 0): ("0", "1", True),
            (4, 2): ("2", "B", True),
        }
        for (r, c), (t1, t2, is_dim) in pipe_specs.items():
            _draw_pipe_cell(r, c, t1, t2, dimmed=is_dim)
        _draw_question(4, 1)
        for r, c in ((0, 1), (2, 1), (3, 2), (4, 3)):
            _draw_flag(r, c)

        # Verify at native scale, downscaled (44px/cell like 1024x584), and upscaled
        for scale in (0.50, 1.0, 1.5):
            sw = int(round(base_im.width * scale))
            sh = int(round(base_im.height * scale))
            scaled = base_im.resize((sw, sh), Image.Resampling.LANCZOS) if scale != 1.0 else base_im
            sgrid = GridGeometry(
                rows=5,
                cols=5,
                x_lines=[int(round(x * scale)) for x in xs],
                y_lines=[int(round(y * scale)) for y in ys],
            )
            with self.subTest(scale=scale):
                board = classify_board(
                    scaled, sgrid, has_coloring=False, rules=[RuleId.R2E_CARET], max_letters=5
                )
                self.assertEqual(board.count_state(CellState.UNKNOWN), 0)
                for (r, c), (t1, t2, _dim) in pipe_specs.items():
                    cell = board.cell(r, c)
                    self.assertEqual(cell.state, CellState.CLUE)
                    self.assertEqual(cell.clue_options, (t1, t2))
                    self.assertEqual(cell.raw_text, f"{t1}|{t2}")
                self.assertEqual(board.cell(4, 1).state, CellState.HIDDEN_CLUE)
                for r, c in ((0, 1), (2, 1), (3, 2), (4, 3)):
                    self.assertEqual(board.cell(r, c).state, CellState.FLAG)
                ascii_out = board.to_ascii()
                self.assertIn("1|D", ascii_out)
                self.assertIn("0|1", ascii_out)
                self.assertIn("3|4", ascii_out)

    def test_solver_2ecaret_midgame_536_exact_forced_moves(self) -> None:
        # Exact state from [2E^]5x10-10-536 after Step 1
        flags = {(0, 1), (2, 1), (3, 2), (4, 3)}
        pipes = {
            (0, 0): ("1", "D"),
            (0, 2): ("1", "D"),
            (1, 0): ("2", "B"),
            (1, 1): ("2", "B"),
            (2, 0): ("0", "1"),
            (2, 4): ("3", "4"),
            (3, 0): ("1", "D"),
            (3, 1): ("1", "D"),
            (3, 3): ("3", "4"),
            (4, 0): ("0", "1"),
            (4, 2): ("2", "B"),
        }
        pcells: list[list[Cell]] = []
        for r in range(5):
            row: list[Cell] = []
            for c in range(5):
                if (r, c) in flags:
                    row.append(Cell(r, c, CellState.FLAG))
                elif (r, c) == (4, 1):
                    row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                elif (r, c) in pipes:
                    t1, t2 = pipes[(r, c)]
                    row.append(
                        Cell(r, c, CellState.CLUE, clue_options=(t1, t2), raw_text=f"{t1}|{t2}")
                    )
                else:
                    row.append(Cell(r, c, CellState.UNREVEALED))
            pcells.append(row)

        sec_locked = {(0, 2), (0, 4), (1, 2), (1, 3), (2, 1), (2, 4), (3, 0), (4, 0)}
        sec_rej = {
            (0, 0),
            (0, 1),
            (0, 3),
            (1, 0),
            (1, 1),
            (1, 4),
            (2, 0),
            (2, 2),
            (2, 3),
            (3, 2),
            (3, 4),
            (4, 2),
            (4, 4),
        }
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2E_CARET],
                total_mines=10,
                remaining_mines=6,
                remaining_cells=9,
                puzzle_id="[2E^]5x10-10-536",
            ),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5, locked=sec_locked, rejected=sec_rej),
        )
        solver = SolverEngine()
        moves = solver.find_forced_moves(gs, find_all=True)

        pri_rev = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.REVEAL}
        pri_flg = {(m.row, m.col) for m in moves if m.board_target == "primary" and m.action == Action.FLAG}
        sec_lck = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_LOCK}
        sec_r = {(m.row, m.col) for m in moves if m.board_target == "secondary" and m.action == Action.SECONDARY_REJECT}

        self.assertEqual(pri_rev, {(0, 3), (4, 4)})
        self.assertEqual(pri_flg, {(0, 4), (1, 2), (1, 3), (1, 4), (2, 2)})
        self.assertEqual(sec_lck, {(3, 3), (4, 1)})
        self.assertEqual(sec_r, {(3, 1), (4, 3)})

        # Verify every returned move is strictly refuted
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
            self.assertIsNone(w)

    def test_solver_2ecaret_pipe_clues_with_2l_2a_and_2hash(self) -> None:
        # 1. [2E^] locked_hints: `1|D` implies sec[1, D] == MINE even if secondary board starts blank
        pcells = [[Cell(r, c, CellState.UNREVEALED) for c in range(4)] for r in range(4)]
        pcells[0][0] = Cell(0, 0, CellState.CLUE, clue_options=("1", "D"), raw_text="1|D")
        pcells[3][3] = Cell(3, 3, CellState.CLUE, clue_options=("0", "2"), raw_text="0|2")
        gs_hint = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E_CARET], total_mines=4),
            board=Board(4, 4, pcells),
            secondary_board=_make_sec_board(4, 4),
        )
        solver = SolverEngine()
        moves = solver.find_forced_moves(gs_hint, find_all=True)
        self.assertIn(Move(1, 3, Action.SECONDARY_LOCK, "secondary", "Unit/bijection propagation"), moves)

        # 2. 3-grid [2E^][2L] with pipe clues (`1|D?`, `0|1`)
        gs_2el_caret = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E_CARET, RuleId.R2L], total_mines=4),
            board=Board(4, 4, pcells),
            secondary_board=_make_sec_board(4, 4),
            tertiary_board=_make_sec_board(4, 4),
        )
        moves_3g = solver.find_forced_moves(gs_2el_caret, find_all=True)
        self.assertTrue(
            any(
                m.board_target == "secondary"
                and m.action == Action.SECONDARY_LOCK
                and (m.row, m.col) == (1, 3)
                for m in moves_3g
            )
        )

        # 3. [2E^][2A] with pipe clues (`0|1`, `1|D`)
        pcells_a = [[Cell(r, c, CellState.UNREVEALED) for c in range(4)] for r in range(4)]
        pcells_a[0][0] = Cell(0, 0, CellState.CLUE, clue_options=("0", "1"), raw_text="0|1")
        pcells_a[2][2] = Cell(2, 2, CellState.CLUE, clue_options=("1", "D"), raw_text="1|D")
        gs_2a = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E_CARET, RuleId.R2A], total_mines=3),
            board=Board(4, 4, pcells_a),
            secondary_board=_make_sec_board(4, 4),
        )
        moves_2a = solver.find_forced_moves(gs_2a, find_all=True)
        self.assertTrue(
            any(
                m.board_target == "secondary"
                and m.action == Action.SECONDARY_LOCK
                and (m.row, m.col) == (1, 3)
                for m in moves_2a
            )
        )

        # 4. [2E^][2#] Hashtag preserves pipe clues inside EncryptedCaret2ECaretConstraint
        pcells_h = [[Cell(r, c, CellState.UNREVEALED) for c in range(4)] for r in range(4)]
        pcells_h[0][0] = Cell(
            0, 0, CellState.CLUE, clue_options=("0", "1"), cell_rule=RuleId.V, raw_text="0|1_V"
        )
        pcells_h[2][2] = Cell(
            2, 2, CellState.CLUE, clue_options=("1", "D"), cell_rule=RuleId.R2D, raw_text="1|D_D"
        )
        gs_h = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E_CARET, RuleId.R2HASH], total_mines=3),
            board=Board(4, 4, pcells_h),
            secondary_board=_make_sec_board(4, 4),
        )
        cons_h = build_constraints(gs_h)
        self.assertTrue(any(isinstance(c, EncryptedCaret2ECaretConstraint) for c in cons_h))
        moves_h = solver.find_forced_moves(gs_h, find_all=True)
        self.assertTrue(
            any(
                m.board_target == "secondary"
                and m.action == Action.SECONDARY_LOCK
                and (m.row, m.col) == (1, 3)
                for m in moves_h
            )
        )


class TestThreeGrid2ULAndLogging(unittest.TestCase):
    """Regression tests for 3-grid [2U][2L] orientation when [2U] is solved and board-specific logging."""

    def test_has_dim_labels_and_orient_three_grids_when_2u_fully_solved(self) -> None:
        from PIL import Image, ImageDraw

        from mv_solver.vision.cell_classifier import has_dim_secondary_labels
        from mv_solver.vision.reader import _orient_three_grids

        # Build a canvas with left 5x5 ([2L] liar) and right 5x5 (fully solved [2U])
        cell = 44
        im = Image.new("RGB", (960, 420), (0, 0, 0))
        draw = ImageDraw.Draw(im)

        def _make_grid(ox: int, oy: int, rows: int = 5, cols: int = 5) -> GridGeometry:
            xs = [ox + c * cell for c in range(cols + 1)]
            ys = [oy + r * cell for r in range(rows + 1)]
            for x in xs:
                draw.line([(x, ys[0]), (x, ys[-1])], fill=(255, 255, 255), width=2)
            for y in ys:
                draw.line([(xs[0], y), (xs[-1], y)], fill=(255, 255, 255), width=2)
            return GridGeometry(rows=rows, cols=cols, x_lines=xs, y_lines=ys)

        def _draw_x(g: GridGeometry, r: int, c: int) -> None:
            rect = g.cell_rect(r, c)
            p = 10
            draw.line(
                [(rect.x + p, rect.y + p), (rect.x + rect.w - p, rect.y + rect.h - p)],
                fill=(255, 255, 255),
                width=2,
            )
            draw.line(
                [(rect.x + rect.w - p, rect.y + p), (rect.x + p, rect.y + rect.h - p)],
                fill=(255, 255, 255),
                width=2,
            )

        def _draw_o(g: GridGeometry, r: int, c: int, *, with_inner_label: bool) -> None:
            rect = g.cell_rect(r, c)
            p = 6
            draw.ellipse(
                [rect.x + p, rect.y + p, rect.x + rect.w - p, rect.y + rect.h - p],
                outline=(235, 225, 25),
                width=3,
            )
            if with_inner_label:
                # Simulate dim gray `C=0` horizontal text bars centered inside the yellow circle
                cx = rect.x + rect.w // 2
                cy = rect.y + rect.h // 2
                draw.rectangle([cx - 10, cy - 3, cx + 10, cy + 3], fill=(95, 95, 95))

        left_g = _make_grid(80, 100)
        right_g = _make_grid(640, 100)

        # Left grid ([2L]): hollow yellow O at (1, 4), X on several cells, undecided elsewhere
        _draw_o(left_g, 1, 4, with_inner_label=False)
        for r, c in ((0, 0), (0, 3), (0, 4), (1, 0), (1, 1), (1, 2), (1, 3)):
            _draw_x(left_g, r, c)

        # Right grid ([2U]): 100% solved — 5 yellow O's with X=N labels inside, 20 X's, 0 undecided
        locks = {(0, 2), (1, 0), (2, 4), (3, 3), (4, 1)}
        for r in range(5):
            for c in range(5):
                if (r, c) in locks:
                    _draw_o(right_g, r, c, with_inner_label=True)
                else:
                    _draw_x(right_g, r, c)

        self.assertTrue(has_dim_secondary_labels(im, right_g))
        self.assertFalse(has_dim_secondary_labels(im, left_g))

        # detect_all_grids passes (right_g, left_g); [2U][2L] must orient to (left=[2L], right=[2U])
        sec, tert = _orient_three_grids(im, right_g, left_g, [RuleId.R2U, RuleId.R2L])
        self.assertIs(sec, left_g)
        self.assertIs(tert, right_g)
        # Reversed input order must also orient identically
        sec2, tert2 = _orient_three_grids(im, left_g, right_g, [RuleId.R2U, RuleId.R2L])
        self.assertIs(sec2, left_g)
        self.assertIs(tert2, right_g)

        # [2E][2L] with fully solved labeled right grid must orient to (right=[2E], left=[2L])
        sec_e, tert_e = _orient_three_grids(im, right_g, left_g, [RuleId.R2E, RuleId.R2L])
        self.assertIs(sec_e, right_g)
        self.assertIs(tert_e, left_g)

        # Tie-breaker on blank grids defaults to MV2 canonical sides (left=[2L], right=[2U])
        blank = Image.new("RGB", (960, 420), (0, 0, 0))
        sec_b, tert_b = _orient_three_grids(blank, right_g, left_g, [RuleId.R2U, RuleId.R2L])
        self.assertIs(sec_b, left_g)
        self.assertIs(tert_b, right_g)

        # Shape tie-breaker: non-square 6x5 [2U] vs 5x5 [2L] even if [2U] is on the left
        nonsq_left = GridGeometry(
            rows=6,
            cols=5,
            x_lines=[80 + i * cell for i in range(6)],
            y_lines=[60 + i * cell for i in range(7)],
        )
        sq_right = GridGeometry(
            rows=5,
            cols=5,
            x_lines=[640 + i * cell for i in range(6)],
            y_lines=[100 + i * cell for i in range(6)],
        )
        sec_ns, tert_ns = _orient_three_grids(blank, nonsq_left, sq_right, [RuleId.R2U, RuleId.R2L])
        self.assertIs(sec_ns, sq_right)
        self.assertIs(tert_ns, nonsq_left)

    def test_2ul_693_regression_proves_lower_left_liar(self) -> None:
        """Exact board from [2U][2L][&&]5x15-10-693 failure report proves (4, 0) liar lock."""
        pcells = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        # Primary board:
        #   .  . 2?  F  ?
        #   3  F  4  3 4±
        #   .  .  ?  F  F
        #   ?  F 4?  .  4
        #  3?  F  ?  .  F
        for r, c in ((0, 3), (1, 1), (2, 3), (2, 4), (3, 1), (4, 1), (4, 4)):
            pcells[r][c] = Cell(r, c, CellState.FLAG)
        for r, c in ((0, 4), (2, 2), (3, 0), (4, 2)):
            pcells[r][c] = Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?")
        clues = [
            (0, 2, 2, False, "2?"),
            (1, 0, 3, False, "3"),
            (1, 2, 4, False, "4"),
            (1, 3, 3, False, "3"),
            (1, 4, 4, True, "4±"),
            (3, 2, 4, False, "4?"),
            (3, 4, 4, False, "4"),
            (4, 0, 3, False, "3?"),
        ]
        for r, c, val, liar_marked, raw in clues:
            pcells[r][c] = Cell(
                r, c, CellState.CLUE, clue_value=val, liar_marked=liar_marked, raw_text=raw
            )

        # Secondary = left [2L] liar grid
        liar_locks = {(1, 4)}
        liar_undecided = {(0, 1), (0, 2), (2, 0), (2, 1), (3, 2), (3, 3), (4, 0), (4, 3)}
        liar_rejs = {
            (r, c)
            for r in range(5)
            for c in range(5)
            if (r, c) not in liar_locks and (r, c) not in liar_undecided
        }
        # Tertiary = right [2U] unbalanced grid (fully solved: C=0, A=1, E=2, D=3, B=4)
        unbal_locks = {(0, 2), (1, 0), (2, 4), (3, 3), (4, 1)}
        unbal_rejs = {(r, c) for r in range(5) for c in range(5) if (r, c) not in unbal_locks}

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U, RuleId.R2L],
                total_mines=10,
                remaining_mines=3,
                remaining_cells=6,
                puzzle_id="[2U][2L][&&]5x15-10-693",
            ),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5, liar_locks, liar_rejs),
            tertiary_board=_make_sec_board(5, 5, unbal_locks, unbal_rejs),
        )
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        self.assertTrue(
            any(
                m.board_target == "secondary"
                and m.action == Action.SECONDARY_LOCK
                and (m.row, m.col) == (4, 0)
                for m in moves
            ),
            f"Expected (4, 0) SECONDARY_LOCK on secondary [2L] board, got: {moves}",
        )
        primary_actions = {(m.row, m.col): m.action for m in moves if m.board_target == "primary"}
        self.assertEqual(primary_actions.get((2, 1)), Action.REVEAL)
        self.assertEqual(primary_actions.get((3, 3)), Action.REVEAL)
        self.assertEqual(primary_actions.get((0, 1)), Action.FLAG)
        self.assertEqual(primary_actions.get((4, 3)), Action.FLAG)

    def test_logging_and_conflict_specify_secondary_board(self) -> None:
        import logging

        from PIL import Image

        from mv_solver.controller import SolverController, format_failure_report
        from mv_solver.solver.base import UnsatisfiableBoardError

        left_geom = GridGeometry(
            rows=5,
            cols=5,
            x_lines=[100 + i * 50 for i in range(6)],
            y_lines=[100 + i * 50 for i in range(6)],
        )
        pri_geom = GridGeometry(
            rows=5,
            cols=5,
            x_lines=[400 + i * 50 for i in range(6)],
            y_lines=[100 + i * 50 for i in range(6)],
        )
        right_geom = GridGeometry(
            rows=5,
            cols=5,
            x_lines=[700 + i * 50 for i in range(6)],
            y_lines=[100 + i * 50 for i in range(6)],
        )

        # 1. Conflict error specifies which secondary board conflicted (rule + side)
        pcells = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        pcells[1][4] = Cell(1, 4, CellState.CLUE, clue_value=4, liar_marked=True, raw_text="4±")
        gs_conflict = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2U, RuleId.R2L], total_mines=10),
            board=Board(5, 5, pcells, geometry=pri_geom),
            secondary_board=_make_sec_board(5, 5, set(), {(1, 4)}, geom=left_geom),
            tertiary_board=_make_sec_board(5, 5, geom=right_geom),
        )
        with self.assertRaises(UnsatisfiableBoardError) as ctx:
            SolverEngine().find_forced_moves(gs_conflict, find_all=True)
        self.assertIn("secondary ([2L], left)", str(ctx.exception))

        # 2. Failure report and controller step logs specify secondary/tertiary board rule + side
        gs_ok = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U, RuleId.R2L],
                total_mines=10,
                remaining_mines=10,
                remaining_cells=24,
                puzzle_id="[2U][2L][&&]5x15-10-693",
            ),
            board=Board(5, 5, pcells, geometry=pri_geom),
            secondary_board=_make_sec_board(5, 5, {(1, 4)}, set(), geom=left_geom),
            tertiary_board=_make_sec_board(5, 5, {(0, 2)}, set(), geom=right_geom),
        )
        sec_mv = Move(4, 0, Action.SECONDARY_LOCK, "secondary", "Proven by refutation")
        tert_mv = Move(2, 4, Action.SECONDARY_LOCK, "tertiary", "Proven by refutation")
        report = format_failure_report(
            outcome="ERROR",
            message="diag",
            mode="batch",
            puzzle_steps=1,
            current_state=gs_ok,
            initial_state=gs_ok,
            final_board_state=gs_ok,
            clicked_moves=[sec_mv, tert_mv],
            puzzle_moves=[(1, sec_mv), (1, tert_mv)],
        )
        self.assertIn("Initial board secondary (5x5): [2L], left", report)
        self.assertIn("Initial board tertiary (5x5): [2U], right", report)
        self.assertIn("on secondary board ([2L], left)", report)
        self.assertIn("on tertiary board ([2U], right)", report)

        class _StubBackend:
            def __init__(self) -> None:
                self.clicks: list[tuple[int, int, str]] = []
                self.step = 0

            def capture(self) -> Image.Image:
                return Image.new("RGB", (1024, 576), (self.step, 0, 0))

            def read(self, _im: Image.Image) -> GameState:
                if self.step >= 2:
                    return GameState(
                        status=GameStatus.PERFECT_CLEAR,
                        dialog=DialogInfo(),
                        hud=gs_ok.hud,
                    )
                return gs_ok

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                self.step += 1

            def should_abort(self) -> bool:
                return False

        class _StubSolver:
            def find_forced_moves(self, _st: GameState, find_all: bool = True) -> list[Move]:
                return [sec_mv, tert_mv]

        backend = _StubBackend()
        ctrl = SolverController(
            backend=backend,  # type: ignore[arg-type]
            reader=backend,  # type: ignore[arg-type]
            solver=_StubSolver(),  # type: ignore[arg-type]
        )
        with self.assertLogs("mv_solver.controller", level=logging.INFO) as cm:
            res = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.0)
        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        log_text = "\n".join(cm.output)
        self.assertIn("Initial secondary board ([2L], left) (5x5):", log_text)
        self.assertIn("Initial tertiary board ([2U], right) (5x5):", log_text)
        self.assertIn(
            "Step 1: SECONDARY_LOCK (4, 0) on secondary board ([2L], left) via right click",
            log_text,
        )
        self.assertIn(
            "Step 1: SECONDARY_LOCK (2, 4) on tertiary board ([2U], right) via right click",
            log_text,
        )


class TestUnbalancedPrimeAnd2W(unittest.TestCase):
    """Comprehensive tests for [2U'] Unbalanced' (rows) and 2W ([2U][2U'][&&]) 3-grid variant."""

    def test_2w_board_png_vision_multires_and_exact_forced_moves(self) -> None:
        from PIL import Image

        from mv_solver.cli import _format_state
        from mv_solver.vision.reader import ScreenReader

        reader = ScreenReader()
        engine = SolverEngine()
        im = Image.open(RULES2 / "2w-board.png")

        expected_forced = {
            ("primary", 3, 1, Action.REVEAL),
            ("primary", 3, 2, Action.REVEAL),
            ("primary", 4, 1, Action.REVEAL),
            ("primary", 1, 1, Action.FLAG),
            ("primary", 1, 3, Action.FLAG),
            ("primary", 2, 3, Action.FLAG),
            ("secondary", 0, 1, Action.SECONDARY_REJECT),
            ("secondary", 0, 3, Action.SECONDARY_REJECT),
            ("secondary", 1, 3, Action.SECONDARY_REJECT),
            ("secondary", 2, 3, Action.SECONDARY_REJECT),
            ("secondary", 4, 1, Action.SECONDARY_REJECT),
            ("secondary", 4, 2, Action.SECONDARY_REJECT),
            ("tertiary", 1, 0, Action.SECONDARY_REJECT),
            ("tertiary", 1, 1, Action.SECONDARY_REJECT),
            ("tertiary", 2, 0, Action.SECONDARY_REJECT),
            ("tertiary", 2, 1, Action.SECONDARY_REJECT),
            ("tertiary", 3, 3, Action.SECONDARY_REJECT),
            ("tertiary", 3, 4, Action.SECONDARY_REJECT),
            ("tertiary", 4, 3, Action.SECONDARY_REJECT),
        }

        for sz in (im.size, (1920, 1080), (1600, 900), (1280, 720)):
            with self.subTest(size=sz):
                test_im = im if sz == im.size else im.resize(sz, Image.Resampling.LANCZOS)
                st = reader.read(test_im)
                self.assertEqual(st.hud.rules, [RuleId.R2U_PRIME, RuleId.R2U])
                self.assertEqual(st.hud.total_mines, 10)
                self.assertIsNotNone(st.board)
                self.assertIsNotNone(st.secondary_board)
                self.assertIsNotNone(st.tertiary_board)
                assert st.board is not None
                assert st.secondary_board is not None
                assert st.tertiary_board is not None
                self.assertEqual((st.board.rows, st.board.cols), (5, 5))
                self.assertEqual((st.secondary_board.rows, st.secondary_board.cols), (5, 5))
                self.assertEqual((st.tertiary_board.rows, st.tertiary_board.cols), (5, 5))
                # Right grid = [2U] (secondary), left grid = [2U'] (tertiary)
                assert st.board.geometry is not None
                assert st.secondary_board.geometry is not None
                assert st.tertiary_board.geometry is not None
                self.assertGreater(
                    st.secondary_board.geometry.x_lines[0], st.board.geometry.x_lines[0]
                )
                self.assertLess(
                    st.tertiary_board.geometry.x_lines[0], st.board.geometry.x_lines[0]
                )
                self.assertEqual(
                    st.secondary_board.cell(4, 4).state, CellState.SECONDARY_REJECTED
                )
                self.assertEqual(
                    st.tertiary_board.cell(4, 4).state, CellState.SECONDARY_REJECTED
                )
                moves = engine.find_forced_moves(st, find_all=True)
                got = {(m.board_target, m.row, m.col, m.action) for m in moves}
                self.assertEqual(got, expected_forced)
                if sz == im.size:
                    fmt = _format_state(st)
                    self.assertIn("Secondary:5x5 ([2U], right)", fmt)
                    self.assertIn("Tertiary: 5x5 ([2U'], left)", fmt)

    def test_2w_684_midgame_failure_report_regression_and_batch_pruning(self) -> None:
        """Exact mid-game stuck board from [2U][2U'][&&]5x15-10-684 failure report."""
        from mv_solver.controller import _prune_redundant_batch_moves

        pri_grid = [
            ["2", ".", ".", ".", "."],
            [".", ".", ".", ".", "."],
            [".", ".", ".", ".", "."],
            ["F", "4", "?", ".", "?"],
            ["F", "2", "1", ".", "1"],
        ]
        sec_grid = [
            ["X", "X", ".", "X", "."],
            ["X", ".", ".", ".", "."],
            [".", ".", ".", ".", "X"],
            [".", ".", ".", ".", "."],
            [".", "X", "X", ".", "X"],
        ]
        tert_grid = [
            [".", ".", ".", ".", "."],
            [".", ".", ".", ".", "."],
            [".", ".", ".", ".", "."],
            ["X", ".", ".", "X", "X"],
            ["X", ".", ".", "X", "X"],
        ]

        pcells = [
            [
                Cell(r, c, CellState.UNREVEALED)
                if ch == "."
                else (
                    Cell(r, c, CellState.FLAG)
                    if ch == "F"
                    else (
                        Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?")
                        if ch == "?"
                        else Cell(r, c, CellState.CLUE, clue_value=int(ch), raw_text=ch)
                    )
                )
                for c, ch in enumerate(row)
            ]
            for r, row in enumerate(pri_grid)
        ]
        sec_rejs = {(r, c) for r in range(5) for c in range(5) if sec_grid[r][c] == "X"}
        tert_rejs = {(r, c) for r in range(5) for c in range(5) if tert_grid[r][c] == "X"}

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U_PRIME, RuleId.R2U],
                total_mines=10,
                remaining_mines=8,
                remaining_cells=16,
                puzzle_id="[2U][2U'][&&]5x15-10-684",
            ),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5, set(), sec_rejs),
            tertiary_board=_make_sec_board(5, 5, set(), tert_rejs),
        )
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        self.assertEqual(len(moves), 30)

        pri_actions = {(m.row, m.col): m.action for m in moves if m.board_target == "primary"}
        for c in (1, 2, 3, 4):
            self.assertEqual(pri_actions.get((0, c)), Action.REVEAL)
        for coord in ((1, 0), (1, 1), (1, 3), (2, 0), (2, 3)):
            self.assertEqual(pri_actions.get(coord), Action.FLAG)

        sec_locks = {
            (m.row, m.col)
            for m in moves
            if m.board_target == "secondary" and m.action == Action.SECONDARY_LOCK
        }
        tert_locks = {
            (m.row, m.col)
            for m in moves
            if m.board_target == "tertiary" and m.action == Action.SECONDARY_LOCK
        }
        self.assertEqual(sec_locks, {(3, 3), (4, 0)})
        self.assertEqual(tert_locks, {(0, 0)})

        # Batch pruning drops secondary/tertiary rejects auto-crossed by locks in the same batch
        pruned = _prune_redundant_batch_moves(moves, gs)
        pruned_sec_rejs = {
            (m.row, m.col)
            for m in pruned
            if m.board_target == "secondary" and m.action == Action.SECONDARY_REJECT
        }
        pruned_tert_rejs = {
            (m.row, m.col)
            for m in pruned
            if m.board_target == "tertiary" and m.action == Action.SECONDARY_REJECT
        }
        self.assertEqual(pruned_sec_rejs, set())
        self.assertEqual(pruned_tert_rejs, {(1, 1), (1, 2), (2, 1), (2, 2)})

    def test_orient_three_grids_for_2w_and_2u_prime_combos(self) -> None:
        from PIL import Image

        from mv_solver.vision.reader import _orient_three_grids

        blank = Image.new("RGB", (960, 420), (0, 0, 0))
        cell = 44
        left_sq = GridGeometry(
            rows=5,
            cols=5,
            x_lines=[80 + i * cell for i in range(6)],
            y_lines=[100 + i * cell for i in range(6)],
        )
        right_sq = GridGeometry(
            rows=5,
            cols=5,
            x_lines=[640 + i * cell for i in range(6)],
            y_lines=[100 + i * cell for i in range(6)],
        )
        # Canonical 2W: right = [2U] (secondary), left = [2U'] (tertiary)
        sec, tert = _orient_three_grids(blank, right_sq, left_sq, [RuleId.R2U_PRIME, RuleId.R2U])
        self.assertIs(sec, right_sq)
        self.assertIs(tert, left_sq)
        sec2, tert2 = _orient_three_grids(blank, left_sq, right_sq, [RuleId.R2U_PRIME, RuleId.R2U])
        self.assertIs(sec2, right_sq)
        self.assertIs(tert2, left_sq)

        # Rectangular shape tie-breaker: taller 6x5 [2U] vs wider 5x6 [2U']
        tall = GridGeometry(
            rows=6,
            cols=5,
            x_lines=[80 + i * cell for i in range(6)],
            y_lines=[60 + i * cell for i in range(7)],
        )
        wide = GridGeometry(
            rows=5,
            cols=6,
            x_lines=[640 + i * cell for i in range(7)],
            y_lines=[100 + i * cell for i in range(6)],
        )
        sec_r, tert_r = _orient_three_grids(blank, wide, tall, [RuleId.R2U_PRIME, RuleId.R2U])
        self.assertIs(sec_r, tall)
        self.assertIs(tert_r, wide)

        # [2U'][2L] fallback: left = [2U'] (tertiary), right = [2L] (secondary)
        sec_l, tert_l = _orient_three_grids(blank, left_sq, right_sq, [RuleId.R2U_PRIME, RuleId.R2L])
        self.assertIs(sec_l, right_sq)
        self.assertIs(tert_l, left_sq)

    def test_2u_prime_4grid_unsupported_and_3grid_shared_2e_2u_2uprime(self) -> None:
        from mv_solver.solver.base import UnsupportedRuleError
        from mv_solver.solver.rules import build_constraints

        board = Board(5, 5, [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)])
        # 4-grid [2U][2U'][2L] must raise UnsupportedRuleError
        gs_4grid = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2U, RuleId.R2U_PRIME, RuleId.R2L], total_mines=10),
            board=board,
            secondary_board=_make_sec_board(5, 5),
            tertiary_board=_make_sec_board(5, 5),
        )
        with self.assertRaises(UnsupportedRuleError):
            build_constraints(gs_4grid)

        # 3-grid [2U][2U'][2E] (shared secondary for [2E]+[2U], tertiary for [2U']) builds cleanly
        gs_3grid = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E, RuleId.R2U, RuleId.R2U_PRIME], total_mines=10),
            board=board,
            secondary_board=_make_sec_board(5, 5),
            tertiary_board=_make_sec_board(5, 5),
        )
        cons = build_constraints(gs_3grid)
        self.assertTrue(any(c.rule_id == RuleId.R2U for c in cons))
        self.assertTrue(any(c.rule_id == RuleId.R2U_PRIME for c in cons))
        self.assertEqual(
            SolverEngine._tracking_layout(gs_3grid), (RuleId.R2E, RuleId.R2U_PRIME)
        )

    def test_fuzz_2u_prime_and_2w_soundness(self) -> None:
        """Exhaustive ground-truth soundness and completeness fuzz for [2U'] and 2W ([2U][2U'])."""
        import itertools

        rng = random.Random(20260209)
        engine = SolverEngine()

        def _enum_solutions_2uprime_or_2w(
            rows: int,
            cols: int,
            mines_fixed: set[tuple[int, int]],
            safes_fixed: set[tuple[int, int]],
            clues: dict[tuple[int, int], int],
            total_mines: int,
            *,
            has_2u: bool,
            has_2u_prime: bool,
            sec_shape: tuple[int, int] | None,
            tert_shape: tuple[int, int] | None,
            sec_locks: set[tuple[int, int]],
            sec_rejs: set[tuple[int, int]],
            tert_locks: set[tuple[int, int]],
            tert_rejs: set[tuple[int, int]],
        ) -> list[tuple[frozenset[tuple[int, int]], tuple[int, ...], tuple[int, ...]]]:
            unks = [
                (r, c)
                for r in range(rows)
                for c in range(cols)
                if (r, c) not in mines_fixed and (r, c) not in safes_fixed
            ]
            need = total_mines - len(mines_fixed)
            if need < 0 or need > len(unks):
                return []
            sols: list[tuple[frozenset[tuple[int, int]], tuple[int, ...], tuple[int, ...]]] = []
            for comb in itertools.combinations(unks, need):
                ms = frozenset(mines_fixed | set(comb))
                ok = True
                for (cr, cc), val in clues.items():
                    cnt = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and (cr + dr, cc + dc) in ms
                    )
                    if cnt != val:
                        ok = False
                        break
                if not ok:
                    continue
                col_cnts = tuple(sum(1 for r in range(rows) if (r, c) in ms) for c in range(cols))
                row_cnts = tuple(sum(1 for c in range(cols) if (r, c) in ms) for r in range(rows))
                if has_2u and len(set(col_cnts)) != cols:
                    continue
                if has_2u_prime and len(set(row_cnts)) != rows:
                    continue
                if has_2u and sec_shape is not None:
                    sr, _sc = sec_shape
                    if any(d >= sr for d in col_cnts):
                        continue
                    if any(col_cnts[c] != d for d, c in sec_locks):
                        continue
                    if any(col_cnts[c] == d for d, c in sec_rejs):
                        continue
                elif has_2u_prime and not has_2u and sec_shape is not None:
                    _sr, sc = sec_shape
                    if any(d >= sc for d in row_cnts):
                        continue
                    if any(row_cnts[r] != d for r, d in sec_locks):
                        continue
                    if any(row_cnts[r] == d for r, d in sec_rejs):
                        continue
                if has_2u and has_2u_prime and tert_shape is not None:
                    _tr, tc = tert_shape
                    if any(d >= tc for d in row_cnts):
                        continue
                    if any(row_cnts[r] != d for r, d in tert_locks):
                        continue
                    if any(row_cnts[r] == d for r, d in tert_rejs):
                        continue
                sols.append((ms, col_cnts, row_cnts))
            return sols

        configs = [
            # (rows, cols, has_2u, has_2u_prime, trials)
            (4, 4, False, True, 8),   # standalone square [2U']
            (4, 5, False, True, 6),   # standalone rectangular [2U'] (4x6 tracking)
            (4, 4, True, True, 10),   # 2W ([2U][2U']) 4x4
        ]
        for rows, cols, has_2u, has_2u_prime, trials in configs:
            for trial in range(trials):
                # Construct a guaranteed-valid mine layout satisfying active rules
                for _ in range(500):
                    if rows == cols:
                        row_targets = list(range(rows))
                        rng.shuffle(row_targets)
                    else:
                        row_targets = rng.sample(range(cols + 1), rows)
                    mines: set[tuple[int, int]] = set()
                    for r, cnt in enumerate(row_targets):
                        for c in rng.sample(range(cols), cnt):
                            mines.add((r, c))
                    col_cnts = [sum(1 for r in range(rows) if (r, c) in mines) for c in range(cols)]
                    if has_2u and len(set(col_cnts)) != cols:
                        continue
                    break
                else:
                    self.fail("Failed to sample valid [2U']/[2U] instance")

                total_mines = len(mines)
                safes_all = [(r, c) for r in range(rows) for c in range(cols) if (r, c) not in mines]
                rev_cnt = rng.randint(max(2, len(safes_all) // 3), max(3, (2 * len(safes_all)) // 3))
                revealed = set(rng.sample(safes_all, min(rev_cnt, len(safes_all))))
                flags = set(rng.sample(list(mines), rng.randint(0, min(2, len(mines)))))

                pcells = [[Cell(r, c, CellState.UNREVEALED) for c in range(cols)] for r in range(rows)]
                clues: dict[tuple[int, int], int] = {}
                for r, c in flags:
                    pcells[r][c] = Cell(r, c, CellState.FLAG)
                for r, c in revealed:
                    val = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and (r + dr, c + dc) in mines
                    )
                    clues[(r, c)] = val
                    pcells[r][c] = Cell(r, c, CellState.CLUE, clue_value=val, raw_text=str(val))

                true_cols = [sum(1 for r in range(rows) if (r, c) in mines) for c in range(cols)]
                true_rows = [sum(1 for c in range(cols) if (r, c) in mines) for r in range(rows)]

                rules: list[RuleId] = []
                if has_2u:
                    rules.append(RuleId.R2U)
                if has_2u_prime:
                    rules.append(RuleId.R2U_PRIME)

                sec_locks: set[tuple[int, int]] = set()
                sec_rejs: set[tuple[int, int]] = set()
                tert_locks: set[tuple[int, int]] = set()
                tert_rejs: set[tuple[int, int]] = set()

                if has_2u and has_2u_prime:
                    sec_shape = (cols, cols)
                    tert_shape = (rows, rows)
                    # Add a couple valid rejections on each tracking board
                    bad_sec = [(d, c) for d in range(cols) for c in range(cols) if true_cols[c] != d]
                    bad_tert = [(r, d) for r in range(rows) for d in range(rows) if true_rows[r] != d]
                    sec_rejs = set(rng.sample(bad_sec, 2))
                    tert_rejs = set(rng.sample(bad_tert, 2))
                    sec_board = _make_sec_board(*sec_shape, sec_locks, sec_rejs)
                    tert_board = _make_sec_board(*tert_shape, tert_locks, tert_rejs)
                else:
                    sec_shape = (rows, rows if rows == cols and total_mines == rows * (rows - 1) // 2 else cols + 1)
                    tert_shape = None
                    bad_sec = [
                        (r, d)
                        for r in range(sec_shape[0])
                        for d in range(sec_shape[1])
                        if true_rows[r] != d
                    ]
                    sec_rejs = set(rng.sample(bad_sec, min(2, len(bad_sec))))
                    sec_board = _make_sec_board(*sec_shape, sec_locks, sec_rejs)
                    tert_board = None

                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(rules=rules, total_mines=total_mines),
                    board=Board(rows, cols, pcells),
                    secondary_board=sec_board,
                    tertiary_board=tert_board,
                )
                sols = _enum_solutions_2uprime_or_2w(
                    rows,
                    cols,
                    flags,
                    revealed,
                    clues,
                    total_mines,
                    has_2u=has_2u,
                    has_2u_prime=has_2u_prime,
                    sec_shape=sec_shape,
                    tert_shape=tert_shape,
                    sec_locks=sec_locks,
                    sec_rejs=sec_rejs,
                    tert_locks=tert_locks,
                    tert_rejs=tert_rejs,
                )
                self.assertGreater(len(sols), 0)

                expected: set[tuple[str, int, int, Action]] = set()
                for r in range(rows):
                    for c in range(cols):
                        if pcells[r][c].state == CellState.UNREVEALED:
                            if all((r, c) in ms for ms, _, _ in sols):
                                expected.add(("primary", r, c, Action.FLAG))
                            elif all((r, c) not in ms for ms, _, _ in sols):
                                expected.add(("primary", r, c, Action.REVEAL))
                for r in range(sec_shape[0]):
                    for c in range(sec_shape[1]):
                        if sec_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED:
                            if has_2u:
                                if all(cc[c] == r for _, cc, _ in sols):
                                    expected.add(("secondary", r, c, Action.SECONDARY_LOCK))
                                elif all(cc[c] != r for _, cc, _ in sols):
                                    expected.add(("secondary", r, c, Action.SECONDARY_REJECT))
                            else:
                                if all(rc[r] == c for _, _, rc in sols):
                                    expected.add(("secondary", r, c, Action.SECONDARY_LOCK))
                                elif all(rc[r] != c for _, _, rc in sols):
                                    expected.add(("secondary", r, c, Action.SECONDARY_REJECT))
                if tert_board is not None and tert_shape is not None:
                    for r in range(tert_shape[0]):
                        for c in range(tert_shape[1]):
                            if tert_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED:
                                if all(rc[r] == c for _, _, rc in sols):
                                    expected.add(("tertiary", r, c, Action.SECONDARY_LOCK))
                                elif all(rc[r] != c for _, _, rc in sols):
                                    expected.add(("tertiary", r, c, Action.SECONDARY_REJECT))

                moves = engine.find_forced_moves(gs, find_all=True)
                got = {(m.board_target, m.row, m.col, m.action) for m in moves}
                self.assertEqual(
                    got,
                    expected,
                    f"Mismatch for rules={[r.value for r in rules]} {rows}x{cols} trial {trial}",
                )


class TestSharedTwoGridLiarVariants(unittest.TestCase):
    """Comprehensive tests for 2-grid (no [&&]) shared [2E][2L] and [2U][2L]/[2U'][2L] variations."""

    def test_2el_5x10_10_681_regression_and_full_playthrough(self) -> None:
        """Exact failure report & solved ground truth for 2-grid [2E][2L]5x10-10-681."""
        from mv_solver.solver.base import UnsatisfiableBoardError
        from mv_solver.solver.rules.encrypted_liar_2el import encrypted_liar_uses_shared_secondary

        # Solved ground truth from user's screenshot of [2E][2L]5x10-10-681:
        # Mines (10): (0,0), (0,4), (1,0), (1,1), (2,1), (3,0), (3,1), (4,0), (4,2), (4,4)
        # Shared secondary 'O' (cipher & liars):
        #   (0, 2) C=0, (1, 3) D=1, (2, 0) A=2, (3, 4) E=3, (4, 1) B=4
        mines = {
            (0, 0),
            (0, 4),
            (1, 0),
            (1, 1),
            (2, 1),
            (3, 0),
            (3, 1),
            (4, 0),
            (4, 2),
            (4, 4),
        }
        shared_locks = {(0, 2), (1, 3), (2, 0), (3, 4), (4, 1)}
        digit_to_letter = {0: "C", 1: "D", 2: "A", 3: "E", 4: "B"}
        # Liar displayed values from the solved screenshot
        liar_disp = {(0, 2): 0, (1, 3): 0, (2, 0): 4, (3, 4): 2, (4, 1): 3}
        hidden = {(0, 1), (2, 4), (4, 3)}

        # Initial clues from failure report
        pcells = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        for (r, c), let in {
            (0, 2): "C",
            (0, 3): "D",
            (1, 2): "A",
            (1, 3): "C",
            (1, 4): "D",
        }.items():
            pcells[r][c] = Cell(r, c, CellState.CLUE, clue_letter=let, raw_text=f"{let}?")

        # Mid-game stuck state (after the 6 rejections reported in failure log)
        stuck_rejs = {(0, 0), (1, 0), (2, 3), (3, 3), (4, 2), (4, 3)}
        gs_stuck = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2E, RuleId.R2L],
                total_mines=10,
                remaining_mines=10,
                remaining_cells=20,
                puzzle_id="[2E][2L]5x10-10-681",
                grid_spec=(5, 10),
            ),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5, rejected=stuck_rejs),
        )

        # Verify shared layout detection (2-grid vs 3-grid)
        self.assertTrue(encrypted_liar_uses_shared_secondary(gs_stuck))
        self.assertEqual(SolverEngine._tracking_layout(gs_stuck), (RuleId.R2E, None))
        cons = build_constraints(gs_stuck)
        el_cons = [c for c in cons if isinstance(c, EncryptedLiar2E2LConstraint)]
        self.assertEqual(len(el_cons), 1)
        self.assertTrue(el_cons[0].shared_secondary)

        # Adding a tertiary board switches back to 3-grid [&&] layout
        gs_3grid = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E, RuleId.R2L], total_mines=10),
            board=Board(5, 5, pcells),
            secondary_board=_make_sec_board(5, 5),
            tertiary_board=_make_sec_board(5, 5),
        )
        self.assertFalse(encrypted_liar_uses_shared_secondary(gs_3grid))
        self.assertEqual(SolverEngine._tracking_layout(gs_3grid), (RuleId.R2E, RuleId.R2L))

        solver = SolverEngine()
        moves = solver.find_forced_moves(gs_stuck, find_all=True)

        # MV2's exact hint: C cannot be 3 -> (3, 2) SECONDARY_REJECT proven at root propagation!
        self.assertIn(
            Move(3, 2, Action.SECONDARY_REJECT, "secondary", "Unit/bijection propagation"),
            moves,
        )
        # Every forced move must be 100% consistent with the solved screenshot AND strictly refuted
        sstate, scons = solver._init_state(gs_stuck)
        for mv in moves:
            self.assertIn(mv.board_target, ("primary", "secondary"))
            if mv.board_target == "primary":
                if mv.action == Action.FLAG:
                    self.assertIn((mv.row, mv.col), mines)
                else:
                    self.assertNotIn((mv.row, mv.col), mines)
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, scons, assumptions=[(mv.row * 5 + mv.col, alt)]
                )
            else:
                if mv.action == Action.SECONDARY_LOCK:
                    self.assertIn((mv.row, mv.col), shared_locks)
                else:
                    self.assertNotIn((mv.row, mv.col), shared_locks)
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, scons, sec_assumptions=[(mv.row * 5 + mv.col, alt)]
                )
            self.assertFalse(to)
            self.assertIsNone(w)

        # Verify liar_marked ('0±') and HIDDEN_CLUE ('?') initialize onto the shared secondary board
        pcells_mark = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        pcells_mark[0][2] = Cell(
            0, 2, CellState.CLUE, clue_value=0, liar_marked=True, raw_text="0±"
        )
        pcells_mark[0][1] = Cell(0, 1, CellState.HIDDEN_CLUE, raw_text="?")
        gs_mark_conflict = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E, RuleId.R2L], total_mines=10),
            board=Board(5, 5, pcells_mark),
            secondary_board=_make_sec_board(5, 5, rejected={(0, 2)}),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            solver.find_forced_moves(gs_mark_conflict, find_all=True)

        # Full end-to-end SolverController playthrough from initial state to PERFECT_CLEAR
        pri_geom = GridGeometry(5, 5, [100 + c * 80 for c in range(6)], [100 + r * 80 for r in range(6)])
        sec_geom = GridGeometry(5, 5, [600 + c * 80 for c in range(6)], [100 + r * 80 for r in range(6)])

        class _Shared2ELBackend:
            def __init__(self) -> None:
                self.rev = {(0, 2), (0, 3), (1, 2), (1, 3), (1, 4)}
                self.flg: set[tuple[int, int]] = set()
                self.sec_lck: set[tuple[int, int]] = set()
                self.sec_rej: set[tuple[int, int]] = set()
                self.wrong_clicks = 0
                self.redundant_clicks = 0

            def should_abort(self) -> bool:
                return False

            def capture(self) -> Image.Image:
                h = hash(
                    (
                        frozenset(self.rev),
                        frozenset(self.flg),
                        frozenset(self.sec_lck),
                        frozenset(self.sec_rej),
                    )
                ) & 0xFFFFFF
                return Image.new("RGB", (1100, 600), (h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF))

            def read(self, _im: Image.Image) -> GameState:
                if len(self.rev) + len(self.flg) == 25 and len(self.sec_lck) == 5:
                    return GameState(
                        status=GameStatus.PERFECT_CLEAR,
                        dialog=DialogInfo(kind=DialogKind.PERFECT_CLEAR),
                        hud=HudInfo(
                            rules=[RuleId.R2E, RuleId.R2L],
                            total_mines=10,
                            remaining_mines=0,
                            remaining_cells=0,
                        ),
                    )
                locked_digits = {r for r, _c in self.sec_lck}
                cells: list[list[Cell]] = []
                for r in range(5):
                    row: list[Cell] = []
                    for c in range(5):
                        if (r, c) in self.flg:
                            row.append(Cell(r, c, CellState.FLAG))
                        elif (r, c) in self.rev:
                            if (r, c) in hidden:
                                row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                            else:
                                actual = _count8(mines, 5, 5, r, c)
                                dv = liar_disp[(r, c)] if (r, c) in shared_locks else actual
                                marked = (r, c) in self.sec_lck
                                decided = marked or ((r, c) in self.sec_rej)
                                sup = "±" if marked else ("" if decided else "?")
                                if dv in locked_digits:
                                    row.append(
                                        Cell(
                                            r,
                                            c,
                                            CellState.CLUE,
                                            clue_value=dv,
                                            liar_marked=marked,
                                            raw_text=f"{dv}{sup}",
                                        )
                                    )
                                else:
                                    let = digit_to_letter[dv]
                                    row.append(
                                        Cell(
                                            r,
                                            c,
                                            CellState.CLUE,
                                            clue_letter=let,
                                            liar_marked=marked,
                                            raw_text=f"{let}{sup}",
                                        )
                                    )
                        else:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                    cells.append(row)
                return GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[RuleId.R2E, RuleId.R2L],
                        total_mines=10,
                        remaining_mines=10 - len(self.flg),
                        remaining_cells=25 - len(self.rev) - len(self.flg),
                        puzzle_id="[2E][2L]5x10-10-681",
                        grid_spec=(5, 10),
                    ),
                    board=Board(5, 5, cells, geometry=pri_geom),
                    secondary_board=_make_sec_board(5, 5, self.sec_lck, self.sec_rej, geom=sec_geom),
                )

            def click(self, x: int, y: int, button: str) -> None:
                r = (y - 100) // 80
                if x < 550:
                    c = (x - 100) // 80
                    if button == "right":
                        if (r, c) not in mines:
                            self.wrong_clicks += 1
                        self.flg.add((r, c))
                        if (r, c) not in self.sec_lck:
                            self.sec_rej.add((r, c))
                    else:
                        if (r, c) in mines:
                            self.wrong_clicks += 1
                        self.rev.add((r, c))
                        if (r, c) in hidden:
                            self.sec_rej.add((r, c))
                else:
                    c = (x - 600) // 80
                    if (r, c) in self.sec_lck or (r, c) in self.sec_rej:
                        self.redundant_clicks += 1
                        return
                    if button == "right":
                        if (r, c) not in shared_locks:
                            self.wrong_clicks += 1
                        self.sec_lck.add((r, c))
                        for k_i in range(5):
                            if k_i != c:
                                self.sec_rej.add((r, k_i))
                            if k_i != r:
                                self.sec_rej.add((k_i, c))
                    else:
                        if (r, c) in shared_locks:
                            self.wrong_clicks += 1
                        self.sec_rej.add((r, c))

        backend = _Shared2ELBackend()
        ctrl = SolverController(backend=backend, reader=backend)  # type: ignore[arg-type]
        res = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.0)
        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        self.assertEqual(backend.wrong_clicks, 0)
        self.assertEqual(backend.redundant_clicks, 0)

    def test_shared_2u_2l_and_2uprime_2l_direct_deductions(self) -> None:
        """Verify shared 2-grid [2U][2L] and [2U'][2L] deductions impossible in 3-grid [&&] mode."""
        from mv_solver.solver.rules.unbalanced_2u import (
            UnbalancedPrime2UConstraint,
            unbalanced_prime_uses_shared_secondary,
            unbalanced_uses_shared_secondary,
        )

        # 1. Shared 2-grid [2U][2L] (4x4, total_mines=6):
        #    Column 0 has 1 FLAG at (2, 0) and 2 UNREVEALED at (0, 0), (3, 0), and 1 SAFE at (1, 0).
        #    - Flag at (2, 0) rejects sec[2, 0] (liar exclusivity -> col 0 CANNOT have 2 mines!).
        #    - Max mines in col 0 is m + u = 1 + 2 = 3, and (3, 0) is UNKNOWN -> if col 0 had 3 mines,
        #      sec[3, 0] = O would force primary (3, 0) SAFE, leaving max 2 mines < 3 -> sec[3, 0] REJECTED!
        #    - Row 0 col 0 has m=1 already -> sec[0, 0] REJECTED!
        #    - Therefore sec[1, 0] MUST BE LOCKED ('O') in 0 DFS nodes!
        #      Which immediately forces: col 0 has exact 1 mine -> (0, 0) and (3, 0) are SAFE,
        #      AND (1, 0) is the liar!
        pcells = [[Cell(r, c, CellState.UNREVEALED) for c in range(4)] for r in range(4)]
        pcells[2][0] = Cell(2, 0, CellState.FLAG)
        pcells[1][0] = Cell(1, 0, CellState.CLUE, clue_value=1, raw_text="1?")

        gs_2ul = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U, RuleId.R2L],
                total_mines=6,
                puzzle_id="[2U][2L]4x8-6-1",
            ),
            board=Board(4, 4, pcells),
            secondary_board=_make_sec_board(4, 4),
        )
        self.assertTrue(unbalanced_uses_shared_secondary(gs_2ul))
        self.assertEqual(SolverEngine._tracking_layout(gs_2ul), (RuleId.R2L, None))
        cons = build_constraints(gs_2ul)
        u_cons = [c for c in cons if isinstance(c, Unbalanced2UConstraint)]
        self.assertEqual(len(u_cons), 1)
        self.assertFalse(u_cons[0].use_tertiary)
        self.assertTrue(u_cons[0].shared_with_liar)

        solver = SolverEngine()
        # Verify root propagation alone (0 DFS nodes) proves sec[1, 0] = MINE and (0, 0), (3, 0) = SAFE!
        st, scons = solver._init_state(gs_2ul)
        self.assertEqual(st.sec_vals[1 * 4 + 0], MINE)
        self.assertEqual(st.sec_vals[2 * 4 + 0], SAFE)
        self.assertEqual(st.sec_vals[3 * 4 + 0], SAFE)
        self.assertEqual(st.vals[0 * 4 + 0], SAFE)
        self.assertEqual(st.vals[3 * 4 + 0], SAFE)

        # Compare with 3-grid [2U][2L][&&]: col 0 CAN still have 2 or 3 mines when boards are separate!
        gs_3grid = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U, RuleId.R2L],
                total_mines=6,
                puzzle_id="[2U][2L][&&]4x12-6-1",
            ),
            board=Board(4, 4, pcells),
            secondary_board=_make_sec_board(4, 4),
            tertiary_board=_make_sec_board(4, 4),
        )
        self.assertFalse(unbalanced_uses_shared_secondary(gs_3grid))
        self.assertEqual(SolverEngine._tracking_layout(gs_3grid), (RuleId.R2L, RuleId.R2U))
        st3, _ = solver._init_state(gs_3grid)
        self.assertEqual(st3.tert_vals[1 * 4 + 0], UNKNOWN)
        self.assertEqual(st3.tert_vals[2 * 4 + 0], UNKNOWN)

        # 2. Symmetric shared 2-grid [2U'][2L] (4x4, row counts + liars):
        pcells_p = [[Cell(r, c, CellState.UNREVEALED) for c in range(4)] for r in range(4)]
        pcells_p[0][2] = Cell(0, 2, CellState.FLAG)
        pcells_p[0][1] = Cell(0, 1, CellState.CLUE, clue_value=1, raw_text="1?")
        gs_2upl = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2U_PRIME, RuleId.R2L],
                total_mines=6,
                puzzle_id="[2U'][2L]4x8-6-1",
            ),
            board=Board(4, 4, pcells_p),
            secondary_board=_make_sec_board(4, 4),
        )
        self.assertTrue(unbalanced_prime_uses_shared_secondary(gs_2upl))
        self.assertEqual(SolverEngine._tracking_layout(gs_2upl), (RuleId.R2L, None))
        cons_p = build_constraints(gs_2upl)
        up_cons = [c for c in cons_p if isinstance(c, UnbalancedPrime2UConstraint)]
        self.assertEqual(len(up_cons), 1)
        self.assertFalse(up_cons[0].use_tertiary)
        self.assertTrue(up_cons[0].shared_with_liar)
        stp, _ = solver._init_state(gs_2upl)
        self.assertEqual(stp.sec_vals[0 * 4 + 1], MINE)
        self.assertEqual(stp.sec_vals[0 * 4 + 2], SAFE)
        self.assertEqual(stp.sec_vals[0 * 4 + 3], SAFE)
        self.assertEqual(stp.vals[0 * 4 + 0], SAFE)
        self.assertEqual(stp.vals[0 * 4 + 3], SAFE)

    def test_fuzz_shared_2grid_2el_and_2ul_exact_soundness_and_completeness(self) -> None:
        """Exhaustive ground-truth soundness + 4x4 brute-force completeness for shared [2E][2L] & [2U][2L]."""
        import itertools

        rng = random.Random(20261231)
        solver = SolverEngine()

        # Part A: Exact brute-force soundness & completeness on 4x4 boards
        k = 4
        all_perms = list(itertools.permutations(range(k)))

        def _enum_shared_2el(
            pcells: list[list[Cell]],
            total_mines: int,
            liar_prime: bool,
            sec_locks: set[tuple[int, int]],
            sec_rejs: set[tuple[int, int]],
        ) -> list[tuple[set[tuple[int, int]], tuple[int, ...]]]:
            # perm[r] = c means sec[r, c] == MINE (letter c = r AND (r, c) is liar/non-liar)
            sols: list[tuple[set[tuple[int, int]], tuple[int, ...]]] = []
            fixed_mines = {
                (r, c) for r in range(k) for c in range(k) if pcells[r][c].state == CellState.FLAG
            }
            fixed_safes = {
                (r, c)
                for r in range(k)
                for c in range(k)
                if pcells[r][c].state in (CellState.CLUE, CellState.HIDDEN_CLUE)
            }
            hidden_cells = {
                (r, c)
                for r in range(k)
                for c in range(k)
                if pcells[r][c].state == CellState.HIDDEN_CLUE
            }
            clues = [
                (r, c, ord(pcells[r][c].clue_letter) - ord("A"))
                for r in range(k)
                for c in range(k)
                if pcells[r][c].state == CellState.CLUE and pcells[r][c].clue_letter
            ]
            unks = [
                (r, c)
                for r in range(k)
                for c in range(k)
                if pcells[r][c].state == CellState.UNREVEALED
            ]
            need = total_mines - len(fixed_mines)
            valid_perms = []
            for p in all_perms:
                ones = {(r, p[r]) for r in range(k)}
                if not sec_locks.issubset(ones) or (ones & sec_rejs):
                    continue
                if ones & fixed_mines or ones & hidden_cells:
                    continue
                valid_perms.append((p, ones))
            for comb in itertools.combinations(unks, need):
                mset = fixed_mines | set(comb)
                for p, ones in valid_perms:
                    if mset & ones:
                        continue
                    # letter col -> digit row
                    col_to_digit = {p[r]: r for r in range(k)}
                    ok = True
                    for r, c, l_col in clues:
                        actual = _count8(mset, k, k, r, c)
                        d = col_to_digit[l_col]
                        is_truth = ((r, c) in ones) if liar_prime else ((r, c) not in ones)
                        if is_truth:
                            if actual != d:
                                ok = False
                                break
                        else:
                            if abs(actual - d) != 1:
                                ok = False
                                break
                    if ok:
                        sols.append((mset, p))
            return sols

        def _enum_shared_2ul(
            pcells: list[list[Cell]],
            total_mines: int,
            liar_prime: bool,
            row_mode: bool,
            sec_locks: set[tuple[int, int]],
            sec_rejs: set[tuple[int, int]],
        ) -> list[tuple[set[tuple[int, int]], set[tuple[int, int]]]]:
            sols: list[tuple[set[tuple[int, int]], set[tuple[int, int]]]] = []
            fixed_mines = {
                (r, c) for r in range(k) for c in range(k) if pcells[r][c].state == CellState.FLAG
            }
            hidden_cells = {
                (r, c)
                for r in range(k)
                for c in range(k)
                if pcells[r][c].state == CellState.HIDDEN_CLUE
            }
            clues = [
                (r, c, pcells[r][c].clue_value)
                for r in range(k)
                for c in range(k)
                if pcells[r][c].state == CellState.CLUE and pcells[r][c].clue_value is not None
            ]
            unks = [
                (r, c)
                for r in range(k)
                for c in range(k)
                if pcells[r][c].state == CellState.UNREVEALED
            ]
            need = total_mines - len(fixed_mines)
            for comb in itertools.combinations(unks, need):
                mset = fixed_mines | set(comb)
                if row_mode:
                    counts = [sum(1 for c in range(k) if (r, c) in mset) for r in range(k)]
                    if len(set(counts)) != k or max(counts) >= k:
                        continue
                    ones = {(r, counts[r]) for r in range(k)}
                else:
                    counts = [sum(1 for r in range(k) if (r, c) in mset) for c in range(k)]
                    if len(set(counts)) != k or max(counts) >= k:
                        continue
                    ones = {(counts[c], c) for c in range(k)}
                if not sec_locks.issubset(ones) or (ones & sec_rejs):
                    continue
                if (ones & mset) or (ones & hidden_cells):
                    continue
                ok = True
                for r, c, tv in clues:
                    actual = _count8(mset, k, k, r, c)
                    is_truth = ((r, c) in ones) if liar_prime else ((r, c) not in ones)
                    if is_truth:
                        if actual != tv:
                            ok = False
                            break
                    else:
                        if abs(actual - tv) != 1:
                            ok = False
                            break
                if ok:
                    sols.append((mset, ones))
            return sols

        # 1. Brute-force 4x4 exactness for shared [2E][2L] and [2E][2L']
        for l_rule in (RuleId.R2L, RuleId.R2L_PRIME):
            is_lp = l_rule == RuleId.R2L_PRIME
            for trial in range(10):
                perm = list(range(k))
                rng.shuffle(perm)
                ones = {(r, perm[r]) for r in range(k)}
                col_to_d = {perm[r]: r for r in range(k)}
                non_ones = [(r, c) for r in range(k) for c in range(k) if (r, c) not in ones]
                mines = set(rng.sample(non_ones, 6))
                safes = [(r, c) for r in range(k) for c in range(k) if (r, c) not in mines]
                rev = set(rng.sample(safes, rng.randint(5, 8)))
                pcells = []
                bad = False
                for r in range(k):
                    row = []
                    for c in range(k):
                        if (r, c) not in rev:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                            continue
                        actual = _count8(mines, k, k, r, c)
                        is_truth = ((r, c) in ones) if is_lp else ((r, c) not in ones)
                        if is_truth:
                            dv = actual
                        else:
                            cands = [x for x in (actual - 1, actual + 1) if 0 <= x < k]
                            if not cands:
                                bad = True
                                break
                            dv = rng.choice(cands)
                        if dv >= k:
                            bad = True
                            break
                        l_col = perm[dv]
                        let = chr(ord("A") + l_col)
                        row.append(Cell(r, c, CellState.CLUE, clue_letter=let, raw_text=f"{let}?"))
                    if bad:
                        break
                    pcells.append(row)
                if bad:
                    continue
                sec_rejs = set(rng.sample(list(non_ones), rng.randint(0, 3)))
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(rules=[RuleId.R2E, l_rule], total_mines=len(mines)),
                    board=Board(k, k, pcells),
                    secondary_board=_make_sec_board(k, k, rejected=sec_rejs),
                )
                sols = _enum_shared_2el(pcells, len(mines), is_lp, set(), sec_rejs)
                self.assertGreater(len(sols), 0)
                expected: set[tuple[str, int, int, Action]] = set()
                for r in range(k):
                    for c in range(k):
                        if pcells[r][c].state == CellState.UNREVEALED:
                            if all((r, c) in ms for ms, _ in sols):
                                expected.add(("primary", r, c, Action.FLAG))
                            elif all((r, c) not in ms for ms, _ in sols):
                                expected.add(("primary", r, c, Action.REVEAL))
                        if (r, c) not in sec_rejs:
                            if all(p[r] == c for _, p in sols):
                                expected.add(("secondary", r, c, Action.SECONDARY_LOCK))
                            elif all(p[r] != c for _, p in sols):
                                expected.add(("secondary", r, c, Action.SECONDARY_REJECT))
                moves = solver.find_forced_moves(gs, find_all=True)
                got = {(m.board_target, m.row, m.col, m.action) for m in moves}
                self.assertEqual(got, expected, f"2EL shared mismatch l_rule={l_rule} trial={trial}")

        # 2. Brute-force 4x4 exactness for shared [2U][2L], [2U][2L'], [2U'][2L], [2U'][2L']
        for u_rule, l_rule in (
            (RuleId.R2U, RuleId.R2L),
            (RuleId.R2U, RuleId.R2L_PRIME),
            (RuleId.R2U_PRIME, RuleId.R2L),
            (RuleId.R2U_PRIME, RuleId.R2L_PRIME),
        ):
            is_lp = l_rule == RuleId.R2L_PRIME
            row_mode = u_rule == RuleId.R2U_PRIME
            for trial in range(10):
                # Construct a valid 4x4 shared [2U][2L] or [2U'][2L] ground truth
                counts = list(range(k))
                rng.shuffle(counts)
                ones = (
                    {(r, counts[r]) for r in range(k)}
                    if row_mode
                    else {(counts[c], c) for c in range(k)}
                )
                mines: set[tuple[int, int]] = set()
                if row_mode:
                    for r in range(k):
                        avail = [(r, c) for c in range(k) if (r, c) not in ones]
                        mines.update(rng.sample(avail, counts[r]))
                else:
                    for c in range(k):
                        avail = [(r, c) for r in range(k) if (r, c) not in ones]
                        mines.update(rng.sample(avail, counts[c]))
                safes = [(r, c) for r in range(k) for c in range(k) if (r, c) not in mines]
                rev = set(rng.sample(safes, rng.randint(4, 7)))
                flg = set(rng.sample(list(mines), rng.randint(0, 2)))
                pcells = []
                for r in range(k):
                    row = []
                    for c in range(k):
                        if (r, c) in flg:
                            row.append(Cell(r, c, CellState.FLAG))
                        elif (r, c) in rev:
                            actual = _count8(mines, k, k, r, c)
                            is_truth = ((r, c) in ones) if is_lp else ((r, c) not in ones)
                            if is_truth:
                                dv = actual
                            else:
                                cands = [x for x in (actual - 1, actual + 1) if 0 <= x <= 8]
                                dv = rng.choice(cands)
                            row.append(Cell(r, c, CellState.CLUE, clue_value=dv, raw_text=f"{dv}?"))
                        else:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                    pcells.append(row)
                non_ones = [(r, c) for r in range(k) for c in range(k) if (r, c) not in ones]
                sec_rejs = set(rng.sample(non_ones, rng.randint(0, 3)))
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(rules=[u_rule, l_rule], total_mines=len(mines)),
                    board=Board(k, k, pcells),
                    secondary_board=_make_sec_board(k, k, rejected=sec_rejs),
                )
                sols = _enum_shared_2ul(pcells, len(mines), is_lp, row_mode, set(), sec_rejs)
                self.assertGreater(len(sols), 0)
                expected = set()
                for r in range(k):
                    for c in range(k):
                        if pcells[r][c].state == CellState.UNREVEALED:
                            if all((r, c) in ms for ms, _ in sols):
                                expected.add(("primary", r, c, Action.FLAG))
                            elif all((r, c) not in ms for ms, _ in sols):
                                expected.add(("primary", r, c, Action.REVEAL))
                        if (r, c) not in sec_rejs:
                            if all((r, c) in os for _, os in sols):
                                expected.add(("secondary", r, c, Action.SECONDARY_LOCK))
                            elif all((r, c) not in os for _, os in sols):
                                expected.add(("secondary", r, c, Action.SECONDARY_REJECT))
                moves = solver.find_forced_moves(gs, find_all=True)
                got = {(m.board_target, m.row, m.col, m.action) for m in moves}
                self.assertEqual(
                    got,
                    expected,
                    f"Shared {u_rule.value}+{l_rule.value} mismatch trial={trial}",
                )

        # Part B: 5x5 ground-truth soundness fuzzing for shared [2E][2L][2D] and [2U][2E][2L]
        k5 = 5
        for mode in ("2e2l2d", "2u2e2l_shared"):
            for _ in range(6):
                counts = list(range(k5))
                rng.shuffle(counts)
                ones = {(counts[c], c) for c in range(k5)}
                d2l = {counts[c]: chr(ord("A") + c) for c in range(k5)}
                mines = set()
                for c in range(k5):
                    avail = [(r, c) for r in range(k5) if (r, c) not in ones]
                    mines.update(rng.sample(avail, counts[c]))
                safes = [(r, c) for r in range(k5) for c in range(k5) if (r, c) not in mines]
                rev = set(rng.sample(safes, rng.randint(7, 10)))
                pcells = []
                bad = False
                for r in range(k5):
                    row = []
                    for c in range(k5):
                        if (r, c) not in rev:
                            row.append(Cell(r, c, CellState.UNREVEALED))
                            continue
                        if mode == "2e2l2d":
                            actual = sum(
                                1
                                for rr in range(r - 2, r + 1)
                                for cc in range(c - 1, c + 2)
                                if 0 <= rr < k5 and 0 <= cc < k5 and (rr, cc) in mines
                            )
                        else:
                            actual = _count8(mines, k5, k5, r, c)
                        if (r, c) in ones:
                            cands = [x for x in (actual - 1, actual + 1) if 0 <= x < k5]
                            if not cands:
                                bad = True
                                break
                            dv = rng.choice(cands)
                        else:
                            dv = actual
                        if dv >= k5:
                            bad = True
                            break
                        let = d2l[dv]
                        row.append(Cell(r, c, CellState.CLUE, clue_letter=let, raw_text=f"{let}?"))
                    if bad:
                        break
                    pcells.append(row)
                if bad:
                    continue
                rules = (
                    [RuleId.R2E, RuleId.R2L, RuleId.R2D]
                    if mode == "2e2l2d"
                    else [RuleId.R2U, RuleId.R2E, RuleId.R2L]
                )
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(rules=rules, total_mines=len(mines)),
                    board=Board(k5, k5, pcells),
                    secondary_board=_make_sec_board(k5, k5),
                )
                moves = solver.find_forced_moves(gs, find_all=True, node_limit=20_000)
                for mv in moves:
                    self.assertIn(mv.board_target, ("primary", "secondary"))
                    if mv.board_target == "primary":
                        if mv.action == Action.FLAG:
                            self.assertIn((mv.row, mv.col), mines)
                        else:
                            self.assertNotIn((mv.row, mv.col), mines)
                    else:
                        if mv.action == Action.SECONDARY_LOCK:
                            self.assertIn((mv.row, mv.col), ones)
                        else:
                            self.assertNotIn((mv.row, mv.col), ones)


if __name__ == "__main__":
    unittest.main()
