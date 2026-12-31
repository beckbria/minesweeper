"""Comprehensive tests, rule-illustration checks, and fuzzing for Phase 4 rules (2E, 2L)."""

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
    SolverState,
    UnsatisfiableBoardError,
    UnsupportedRuleError,
)
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules import build_constraints
from mv_solver.solver.rules.bijection import (
    check_bijection_complete,
    propagate_bijection,
)
from mv_solver.solver.rules.encrypted_2e import Encrypted2EConstraint
from mv_solver.solver.rules.liar_2l import Liar2LConstraint
from mv_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


def _make_2e_state(
    extra_rules: list[RuleId],
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    revealed: set[tuple[int, int]],
    cipher: list[int],
    flagged: set[tuple[int, int]] | None = None,
    sec_rej: set[tuple[int, int]] | None = None,
    sec_lock: set[tuple[int, int]] | None = None,
    decode_locked: bool = False,
) -> GameState:
    k = len(cipher)
    d2l = {d: chr(ord("A") + l) for l, d in enumerate(cipher)}
    flg = flagged or set()
    srej = sec_rej or set()
    slock = sec_lock or set()
    pcells: list[list[Cell]] = []
    for r in range(rows):
        row = []
        for c in range(cols):
            if (r, c) in flg:
                row.append(Cell(r, c, CellState.FLAG))
            elif (r, c) in revealed:
                cnt = sum(
                    1
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if (dr or dc) and (r + dr, c + dc) in mines
                )
                lt = d2l[cnt]
                li = ord(lt) - ord("A")
                if decode_locked and (cnt, li) in slock:
                    row.append(Cell(r, c, CellState.CLUE, clue_value=cnt, raw_text=str(cnt)))
                else:
                    row.append(Cell(r, c, CellState.CLUE, clue_letter=lt, raw_text=lt))
            else:
                row.append(Cell(r, c, CellState.UNREVEALED))
        pcells.append(row)
    scells: list[list[Cell]] = []
    for r in range(k):
        row = []
        for c in range(k):
            if (r, c) in slock:
                row.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
            elif (r, c) in srej:
                row.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
            else:
                row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
        scells.append(row)
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=HudInfo(
            rules=list(extra_rules) + [RuleId.R2E],
            total_mines=len(mines),
            remaining_mines=len(mines) - len(flg),
            remaining_cells=rows * cols - len(revealed) - len(flg),
        ),
        board=Board(rows, cols, pcells),
        secondary_board=Board(k, k, scells),
    )


def _make_2l_state(
    extra_rules: list[RuleId],
    k: int,
    mines: set[tuple[int, int]],
    revealed: set[tuple[int, int]],
    liars: set[tuple[int, int]],
    flagged: set[tuple[int, int]] | None = None,
    liar_deltas: dict[tuple[int, int], int] | None = None,
    sec_rej: set[tuple[int, int]] | None = None,
    sec_lock: set[tuple[int, int]] | None = None,
) -> GameState:
    flg = flagged or set()
    srej = sec_rej or set()
    slock = sec_lock or set()
    deltas = liar_deltas or {}
    pcells: list[list[Cell]] = []
    for r in range(k):
        row = []
        for c in range(k):
            if (r, c) in flg:
                row.append(Cell(r, c, CellState.FLAG))
            elif (r, c) in revealed:
                cnt = sum(
                    1
                    for dr in (-1, 0, 1)
                    for dc in (-1, 0, 1)
                    if (dr or dc) and (r + dr, c + dc) in mines
                )
                is_liar = (r, c) in liars
                if is_liar:
                    d = deltas.get((r, c), 1 if cnt < 8 else -1)
                    if not (0 <= cnt + d <= 8):
                        d = -d
                    val = cnt + d
                else:
                    val = cnt
                marked = (r, c) in slock
                row.append(
                    Cell(
                        r,
                        c,
                        CellState.CLUE,
                        clue_value=val,
                        raw_text=f"{val}±" if marked else str(val),
                        liar_marked=marked,
                    )
                )
            else:
                row.append(Cell(r, c, CellState.UNREVEALED))
        pcells.append(row)
    scells: list[list[Cell]] = []
    for r in range(k):
        row = []
        for c in range(k):
            if (r, c) in slock:
                row.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
            elif (r, c) in srej:
                row.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
            else:
                row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
        scells.append(row)
    return GameState(
        status=GameStatus.PLAYING,
        dialog=DialogInfo(),
        hud=HudInfo(
            rules=list(extra_rules) + [RuleId.R2L],
            total_mines=len(mines),
            remaining_mines=len(mines) - len(flg),
            remaining_cells=k * k - len(revealed) - len(flg),
        ),
        board=Board(k, k, pcells),
        secondary_board=Board(k, k, scells),
    )


class TestPhase4RuleIllustrations(unittest.TestCase):
    def test_2e_rule_png(self) -> None:
        # 2e-rule.png: 5x5, C=0, E=1, B=2, D=3, A=4
        mines = {(0, 0), (0, 1), (0, 4), (1, 2), (2, 3), (3, 3), (4, 0), (4, 1), (4, 2), (4, 4)}
        cipher = [4, 2, 0, 3, 1]  # A=4, B=2, C=0, D=3, E=1
        revealed = {(r, c) for r in range(5) for c in range(5) if (r, c) not in mines}
        gs = _make_2e_state([], 5, 5, mines, revealed, cipher)
        cons = Encrypted2EConstraint(gs)
        st = SolverState(5, 5, total_mines=len(mines), sec_rows=5, sec_cols=5)
        for r in range(5):
            for c in range(5):
                st.assign(r * 5 + c, MINE if (r, c) in mines else SAFE)
        for l, d in enumerate(cipher):
            for dd in range(5):
                st.assign_sec(dd * 5 + l, MINE if dd == d else SAFE)
        self.assertTrue(cons.check_complete(st))

    def test_2l_rule_png(self) -> None:
        # 2l-rule.png: 5x5 with liars at (0,2),(1,3),(2,0),(3,4),(4,1)
        mines = {(0, 0), (0, 1), (0, 3), (1, 4), (2, 2), (3, 0), (3, 1), (4, 0), (4, 2), (4, 3)}
        liars = {(0, 2), (1, 3), (2, 0), (3, 4), (4, 1)}
        # From 2l-rule.png:
        # (0,2)=3± (actual 2, +1), (1,3)=2± (actual 3, -1), (2,0)=3± (actual 2, +1),
        # (3,4)=0± (actual 1, -1), (4,1)=5± (actual 4, +1)
        deltas = {(0, 2): 1, (1, 3): -1, (2, 0): 1, (3, 4): -1, (4, 1): 1}
        revealed = {(r, c) for r in range(5) for c in range(5) if (r, c) not in mines and (r, c) != (1, 2)}
        gs = _make_2l_state([], 5, mines, revealed, liars, liar_deltas=deltas, sec_lock=liars)
        cons = Liar2LConstraint(gs)
        st = SolverState(5, 5, total_mines=len(mines), sec_rows=5, sec_cols=5)
        for r in range(5):
            for c in range(5):
                st.assign(r * 5 + c, MINE if (r, c) in mines else SAFE)
                st.assign_sec(r * 5 + c, MINE if (r, c) in liars else SAFE)
        self.assertTrue(cons.check_complete(st))


class TestPhase4Screenshots(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = ScreenReader()
        self.solver = SolverEngine(default_node_limit=100_000)

    def test_2e_board_screenshot_sound_primary_and_secondary_moves(self) -> None:
        st = self.reader.read(Image.open(RULES2 / "2e-board.png"))
        self.assertIsNotNone(st.board)
        self.assertIsNotNone(st.secondary_board)
        self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
        self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)

        moves = self.solver.find_forced_moves(st, find_all=True)
        self.assertGreater(len(moves), 0)

        pri_moves = {(m.row, m.col): m.action for m in moves if m.board_target == "primary"}
        sec_moves = {(m.row, m.col): m.action for m in moves if m.board_target == "secondary"}
        self.assertGreater(len(sec_moves), 0)

        # Verify every single deduced primary AND secondary move is proven UNSAT under opposite assumption
        sstate, cons = self.solver._init_state(st)
        for (r, c), act in pri_moves.items():
            alt = SAFE if act == Action.FLAG else MINE
            w, to = self.solver.solve_feasibility_full(
                sstate, cons, assumptions=[(r * 6 + c, alt)]
            )
            self.assertFalse(to)
            self.assertIsNone(w, f"2e primary ({r},{c})={act} had counterexample witness!")
        for (r, c), act in sec_moves.items():
            alt = SAFE if act == Action.SECONDARY_LOCK else MINE
            w, to = self.solver.solve_feasibility_full(
                sstate, cons, sec_assumptions=[(r * 6 + c, alt)]
            )
            self.assertFalse(to)
            self.assertIsNone(w, f"2e secondary ({r},{c})={act} had counterexample witness!")

    def test_2l_board_solved_satisfies_and_resolves(self) -> None:
        st = self.reader.read(Image.open(RULES2 / "2l-board.png"))
        self.assertIsNotNone(st.board)
        self.assertIsNotNone(st.secondary_board)
        self.assertEqual(st.board.count_state(CellState.UNKNOWN), 0)
        self.assertEqual(st.secondary_board.count_state(CellState.UNKNOWN), 0)
        self.assertEqual(self.solver.find_forced_moves(st, find_all=True), [])

        sstate, cons = self.solver._init_state(st)
        self.assertTrue(all(c.check_complete(sstate) for c in cons))

        # Hide 6 primary cells and 10 secondary cells and verify sound re-solving
        rng = random.Random(404)
        pclone = [
            [
                Cell(c.row, c.col, c.state, clue_value=c.clue_value, raw_text=c.raw_text, liar_marked=c.liar_marked)
                for c in row
            ]
            for row in st.board.cells
        ]
        sclone = [
            [Cell(c.row, c.col, c.state, raw_text=c.raw_text) for c in row]
            for row in st.secondary_board.cells
        ]
        coords = [(r, c) for r in range(6) for c in range(6)]
        rng.shuffle(coords)
        hid_m, hid_s = set(), set()
        for r, c in coords[:6]:
            if pclone[r][c].state == CellState.FLAG:
                hid_m.add((r, c))
            else:
                hid_s.add((r, c))
            pclone[r][c] = Cell(r, c, CellState.UNREVEALED)
        rng.shuffle(coords)
        sec_true_lock, sec_true_rej = set(), set()
        for r, c in coords[:10]:
            if sclone[r][c].state == CellState.SECONDARY_LOCKED:
                sec_true_lock.add((r, c))
                pclone[r][c].liar_marked = False
            else:
                sec_true_rej.add((r, c))
            sclone[r][c] = Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text=".")

        partial = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2L],
                total_mines=st.hud.total_mines,
                remaining_mines=len(hid_m),
                remaining_cells=6,
            ),
            board=Board(6, 6, pclone),
            secondary_board=Board(6, 6, sclone),
        )
        moves = self.solver.find_forced_moves(partial, find_all=True)
        for mv in moves:
            if mv.board_target == "primary":
                if mv.action == Action.FLAG:
                    self.assertIn((mv.row, mv.col), hid_m)
                else:
                    self.assertIn((mv.row, mv.col), hid_s)
            else:
                if mv.action == Action.SECONDARY_LOCK:
                    self.assertIn((mv.row, mv.col), sec_true_lock)
                else:
                    self.assertIn((mv.row, mv.col), sec_true_rej)


class TestPhase4FuzzSoundness(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = random.Random(4044)

    def test_fuzz_bijection_soundness(self) -> None:
        for k in (5, 6, 7):
            for _ in range(30):
                perm = list(range(k))
                self.rng.shuffle(perm)
                target = [
                    MINE if c == perm[r] else SAFE
                    for r in range(k)
                    for c in range(k)
                ]
                for _t in range(15):
                    st = SolverState(k, k, sec_rows=k, sec_cols=k)
                    frac = self.rng.uniform(0.15, 0.75)
                    for i in range(k * k):
                        if self.rng.random() < frac:
                            st.assign_sec(i, target[i])
                    while True:
                        st.changed = False
                        self.assertTrue(propagate_bijection(st, k))
                        if not st.changed:
                            break
                    for i in range(k * k):
                        if st.sec_vals[i] != UNKNOWN:
                            self.assertEqual(st.sec_vals[i], target[i])

    def test_fuzz_2e_soundness(self) -> None:
        for k in (5, 6, 7):
            for _ in range(15):
                # Keep mine count modest so every safe cell has <= k-1 adjacent mines
                mines = {(r, c) for r in range(k) for c in range(k) if self.rng.random() < 0.25}
                rev = {
                    (r, c)
                    for r in range(k)
                    for c in range(k)
                    if (r, c) not in mines
                    and sum(1 for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr or dc) and (r + dr, c + dc) in mines) < k
                    and self.rng.random() < 0.45
                }
                cipher = list(range(k))
                self.rng.shuffle(cipher)
                gs = _make_2e_state([], k, k, mines, rev, cipher)
                cons = Encrypted2EConstraint(gs)
                t_pri = [MINE if (r, c) in mines else SAFE for r in range(k) for c in range(k)]
                t_sec = [MINE if cipher[c] == r else SAFE for r in range(k) for c in range(k)]
                for _t in range(10):
                    st = SolverState(k, k, total_mines=len(mines), sec_rows=k, sec_cols=k)
                    frac = self.rng.uniform(0.15, 0.70)
                    for r, c in rev:
                        st.assign(r * k + c, SAFE)
                    for i in range(k * k):
                        if self.rng.random() < frac:
                            st.assign(i, t_pri[i])
                        if self.rng.random() < frac:
                            st.assign_sec(i, t_sec[i])
                    while True:
                        st.changed = False
                        self.assertTrue(cons.propagate(st))
                        if not st.changed:
                            break
                    for i in range(k * k):
                        if st.vals[i] != UNKNOWN:
                            self.assertEqual(st.vals[i], t_pri[i])
                        if st.sec_vals[i] != UNKNOWN:
                            self.assertEqual(st.sec_vals[i], t_sec[i])

    def test_fuzz_2l_soundness(self) -> None:
        for k in (5, 6, 7):
            for _ in range(15):
                # Pick a liar permutation first, then place mines only on non-liar cells
                perm = list(range(k))
                self.rng.shuffle(perm)
                liars = {(r, perm[r]) for r in range(k)}
                mines = {
                    (r, c)
                    for r in range(k)
                    for c in range(k)
                    if (r, c) not in liars and self.rng.random() < 0.35
                }
                rev = {(r, c) for r in range(k) for c in range(k) if (r, c) not in mines and self.rng.random() < 0.50}
                gs = _make_2l_state([], k, mines, rev, liars)
                cons = Liar2LConstraint(gs)
                t_pri = [MINE if (r, c) in mines else SAFE for r in range(k) for c in range(k)]
                t_sec = [MINE if (r, c) in liars else SAFE for r in range(k) for c in range(k)]
                for _t in range(10):
                    st = SolverState(k, k, total_mines=len(mines), sec_rows=k, sec_cols=k)
                    frac = self.rng.uniform(0.15, 0.70)
                    for r, c in rev:
                        st.assign(r * k + c, SAFE)
                    for i in range(k * k):
                        if self.rng.random() < frac:
                            st.assign(i, t_pri[i])
                        if self.rng.random() < frac:
                            st.assign_sec(i, t_sec[i])
                    while True:
                        st.changed = False
                        self.assertTrue(cons.propagate(st))
                        if not st.changed:
                            break
                    for i in range(k * k):
                        if st.vals[i] != UNKNOWN:
                            self.assertEqual(st.vals[i], t_pri[i])
                        if st.sec_vals[i] != UNKNOWN:
                            self.assertEqual(st.sec_vals[i], t_sec[i])


class TestPhase4PlaythroughsAndGuards(unittest.TestCase):
    def _play_2e(
        self,
        extra_rules: list[RuleId],
        rows: int,
        cols: int,
        mines: set[tuple[int, int]],
        cipher: list[int],
        init_rev: set[tuple[int, int]],
        init_rej: set[tuple[int, int]] | None = None,
        decode_locked: bool = False,
    ) -> tuple[bool, float]:
        rev = set(init_rev)
        flg: set[tuple[int, int]] = set()
        srej = set(init_rej or set())
        slock: set[tuple[int, int]] = set()
        solver = SolverEngine(default_node_limit=100_000)
        t0 = time.monotonic()
        while len(rev) + len(flg) < rows * cols:
            gs = _make_2e_state(
                extra_rules,
                rows,
                cols,
                mines,
                rev,
                cipher,
                flg,
                srej,
                slock,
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
                    self.assertNotEqual(cipher[pos[1]], pos[0])
                    srej.add(pos)
                elif mv.action == Action.SECONDARY_LOCK:
                    self.assertEqual(cipher[pos[1]], pos[0])
                    slock.add(pos)
        return True, time.monotonic() - t0

    def _play_2l(
        self,
        extra_rules: list[RuleId],
        k: int,
        mines: set[tuple[int, int]],
        liars: set[tuple[int, int]],
        init_rev: set[tuple[int, int]],
        deltas: dict[tuple[int, int], int] | None = None,
        init_lock: set[tuple[int, int]] | None = None,
    ) -> tuple[bool, float]:
        rev = set(init_rev)
        flg: set[tuple[int, int]] = set()
        srej: set[tuple[int, int]] = set()
        slock = set(init_lock or set())
        solver = SolverEngine(default_node_limit=100_000)
        t0 = time.monotonic()
        while len(rev) + len(flg) < k * k:
            gs = _make_2l_state(extra_rules, k, mines, rev, liars, flg, deltas, srej, slock)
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
                    self.assertNotIn(pos, liars)
                    srej.add(pos)
                elif mv.action == Action.SECONDARY_LOCK:
                    self.assertIn(pos, liars)
                    slock.add(pos)
        return True, time.monotonic() - t0

    def test_2e_and_2l_single_and_multi_rule_playthroughs(self) -> None:
        # 2E single (exact layout from 2e-rule.png: C=0, E=1, B=2, D=3, A=4)
        m_e = {(0, 0), (0, 1), (0, 4), (1, 2), (2, 3), (3, 3), (4, 0), (4, 1), (4, 2), (4, 4)}
        c_e = [4, 2, 0, 3, 1]
        r_e = {(0, 2), (0, 3), (1, 0), (1, 3), (2, 0), (2, 2), (3, 0), (3, 2), (4, 3)}
        ok, dt = self._play_2e([], 5, 5, m_e, c_e, r_e, init_rej={(0, 0), (1, 0), (2, 0)})
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 2E single with MV2-style decoding of locked letters to digits mid-game
        ok, dt = self._play_2e(
            [],
            5,
            5,
            m_e,
            c_e,
            r_e,
            init_rej={(0, 0), (1, 0), (2, 0)},
            decode_locked=True,
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 2E + 2H (6x6 cipher A..F because cell (3,2) has 5 adjacent mines)
        m_eh = {(1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)}
        r_eh = {(0, 0), (0, 2), (0, 4), (1, 0), (2, 4), (3, 0), (3, 2), (3, 4)}
        ok, dt = self._play_2e(
            [RuleId.R2H],
            5,
            5,
            m_eh,
            [0, 3, 2, 1, 4, 5],
            r_eh,
            init_rej={(0, 1), (0, 3)},
            decode_locked=True,
        )
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 2L single
        m_l = {(0, 0), (0, 1), (0, 3), (1, 4), (2, 2), (3, 0), (3, 1), (4, 0), (4, 2), (4, 3)}
        liars_l = {(0, 2), (1, 3), (2, 0), (3, 4), (4, 1)}
        deltas_l = {(0, 2): 1, (1, 3): -1, (2, 0): 1, (3, 4): -1, (4, 1): 1}
        r_l = {(0, 2), (1, 0), (1, 2), (1, 3), (2, 0), (2, 1), (2, 4), (3, 3), (3, 4), (4, 1), (4, 4)}
        ok, dt = self._play_2l([], 5, m_l, liars_l, r_l, deltas_l, init_lock={(0, 2), (4, 1)})
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

        # 2L + 2H
        m_lh = {(0, 0), (0, 1), (1, 3), (1, 4), (3, 0), (3, 1), (4, 2), (4, 3)}
        liars_lh = {(0, 2), (1, 0), (2, 3), (3, 4), (4, 1)}
        r_lh = {(0, 2), (0, 4), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 0), (4, 1)}
        ok, dt = self._play_2l([RuleId.R2H], 5, m_lh, liars_lh, r_lh, init_lock={(0, 2), (2, 3)})
        self.assertTrue(ok)
        self.assertLess(dt, 2.0)

    def test_2e_partial_decoded_board_6x6(self) -> None:
        # Exact mid-solve [2E]6x12-14-544 state after locking D=1, F=2, C=3
        layout = [
            "22212.",
            "FF2F3.",
            ".3?13F",
            "..323F",
            "....F3",
            "...EF?",
        ]
        sec_layout = [
            "..XXXX",
            "XXXOXX",
            "XXXXXO",
            "XXOXXX",
            "..XX.X",
            "X.XX.X",
        ]
        pcells: list[list[Cell]] = []
        for r, row_str in enumerate(layout):
            row: list[Cell] = []
            for c, ch in enumerate(row_str):
                if ch == ".":
                    row.append(Cell(r, c, CellState.UNREVEALED))
                elif ch == "F":
                    row.append(Cell(r, c, CellState.FLAG))
                elif ch == "?":
                    row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                elif ch.isdigit():
                    row.append(Cell(r, c, CellState.CLUE, clue_value=int(ch), raw_text=ch))
                else:
                    row.append(Cell(r, c, CellState.CLUE, clue_letter=ch, raw_text=ch))
            pcells.append(row)
        scells: list[list[Cell]] = []
        for r, row_str in enumerate(sec_layout):
            row = []
            for c, ch in enumerate(row_str):
                if ch == ".":
                    row.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
                elif ch == "X":
                    row.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
                else:
                    row.append(Cell(r, c, CellState.SECONDARY_LOCKED, raw_text="O"))
            scells.append(row)
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2E],
                total_mines=14,
                remaining_mines=7,
                remaining_cells=12,
            ),
            board=Board(6, 6, pcells),
            secondary_board=Board(6, 6, scells),
        )
        solver = SolverEngine(default_node_limit=100_000)
        moves = solver.find_forced_moves(gs, find_all=True)
        self.assertEqual(len(moves), 16)
        sstate, cons = solver._init_state(gs)
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, assumptions=[(mv.row * 6 + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, sec_assumptions=[(mv.row * 6 + mv.col, alt)]
                )
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_2l_initial_undecided_board_6x6(self) -> None:
        # Exact initial [2L]6x12-14-266 state: all 8 clues have '?' (undecided) superscripts
        clues = {
            (0, 0): 1,
            (1, 0): 1, (1, 3): 3, (1, 4): 6,
            (2, 0): 2,
            (3, 1): 3, (3, 2): 1,
            (5, 1): 2,
        }
        hidden = {(0, 1), (3, 4), (4, 0), (4, 1), (5, 0), (5, 2)}
        pcells: list[list[Cell]] = []
        scells: list[list[Cell]] = []
        for r in range(6):
            prow: list[Cell] = []
            srow: list[Cell] = []
            for c in range(6):
                if (r, c) in clues:
                    v = clues[(r, c)]
                    prow.append(
                        Cell(r, c, CellState.CLUE, clue_value=v, raw_text=f"{v}?", liar_marked=False)
                    )
                elif (r, c) in hidden:
                    prow.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?"))
                else:
                    prow.append(Cell(r, c, CellState.UNREVEALED))
                if (r, c) in hidden:
                    srow.append(Cell(r, c, CellState.SECONDARY_REJECTED, raw_text="X"))
                else:
                    srow.append(Cell(r, c, CellState.SECONDARY_UNDECIDED, raw_text="."))
            pcells.append(prow)
            scells.append(srow)
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2L],
                total_mines=14,
                remaining_mines=14,
                remaining_cells=22,
            ),
            board=Board(6, 6, pcells),
            secondary_board=Board(6, 6, scells),
        )
        ascii_board = gs.board.to_ascii()
        self.assertIn("1?", ascii_board)
        self.assertIn("6?", ascii_board)
        self.assertNotIn("±", ascii_board)

        solver = SolverEngine(default_node_limit=100_000)
        moves = solver.find_forced_moves(gs, find_all=True)
        self.assertEqual(len(moves), 41)
        sec_locks = {(m.row, m.col) for m in moves if m.action == Action.SECONDARY_LOCK}
        self.assertEqual(sec_locks, {(0, 0), (1, 4), (3, 2), (5, 1)})

        sstate, cons = solver._init_state(gs)
        for mv in moves:
            if mv.board_target == "primary":
                alt = SAFE if mv.action == Action.FLAG else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, assumptions=[(mv.row * 6 + mv.col, alt)]
                )
            else:
                alt = SAFE if mv.action == Action.SECONDARY_LOCK else MINE
                w, to = solver.solve_feasibility_full(
                    sstate, cons, sec_assumptions=[(mv.row * 6 + mv.col, alt)]
                )
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")

    def test_guards_and_error_handling(self) -> None:
        # Conflicting [2E][2I] and [2E][2E^]
        gs_dual = _make_2e_state([RuleId.R2I], 5, 5, set(), set(), [0, 1, 2, 3, 4])
        with self.assertRaises(UnsupportedRuleError):
            build_constraints(gs_dual)
        gs_dual_caret = _make_2e_state([RuleId.R2E_CARET], 5, 5, set(), set(), [0, 1, 2, 3, 4])
        with self.assertRaises(UnsupportedRuleError):
            build_constraints(gs_dual_caret)

        # Missing clue_letter and clue_value on 2E clue
        p = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        p[0][0] = Cell(0, 0, CellState.CLUE, clue_letter=None)
        gs_bad_e = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E], total_mines=8),
            board=Board(5, 5, p),
            secondary_board=Board(5, 5, [[Cell(r, c, CellState.SECONDARY_UNDECIDED) for c in range(5)] for r in range(5)]),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            build_constraints(gs_bad_e)

        # Out-of-range clue_letter 'Z'
        p[0][0] = Cell(0, 0, CellState.CLUE, clue_letter="Z")
        with self.assertRaises(UnsatisfiableBoardError):
            build_constraints(gs_bad_e)

        # Out-of-range numeric clue_value on 2E clue
        for bad_val in (-1, 9):
            p[0][0] = Cell(0, 0, CellState.CLUE, clue_value=bad_val, raw_text=str(bad_val))
            with self.assertRaises(UnsatisfiableBoardError):
                build_constraints(gs_bad_e)

        # UNKNOWN secondary cell must raise UnsatisfiableBoardError
        p_ok = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        s_bad = [[Cell(r, c, CellState.SECONDARY_UNDECIDED) for c in range(5)] for r in range(5)]
        s_bad[1][2] = Cell(1, 2, CellState.UNKNOWN)
        gs_sec_unk = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E], total_mines=8),
            board=Board(5, 5, p_ok),
            secondary_board=Board(5, 5, s_bad),
        )
        with self.assertRaises(UnsatisfiableBoardError):
            SolverEngine().find_forced_moves(gs_sec_unk)


if __name__ == "__main__":
    unittest.main()
