"""Solver unit, rule-illustration, screenshot-unreveal, fuzz, and playthrough tests for MV1."""

from __future__ import annotations

import copy
import random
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
from mv_solver.solver.base import MINE, SAFE, SolverState
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules.group_2g import DualDConstraint
from mv_solver.solver.rules.mv1_connectivity import ConnectedCConstraint, OutsideOConstraint
from mv_solver.solver.rules.mv1_eyesight import EyesightEConstraint, EyesightPrimeEConstraint
from mv_solver.solver.rules.mv1_local_global import (
    AntiKnightAConstraint,
    BalanceBConstraint,
    BattleshipDPrimeConstraint,
    HorizontalHConstraint,
    QuadQConstraint,
    TripletPrimeTConstraint,
    TripletTConstraint,
    UnaryUConstraint,
)
from mv_solver.solver.rules.mv1_neighborhood_clues import (
    CrossXConstraint,
    KnightKConstraint,
    LiarLConstraint,
    MiniCrossXPrimeConstraint,
    MultipleMConstraint,
    NegationNConstraint,
)
from mv_solver.solver.rules.mv1_ring_clues import (
    LongestWallWPrimeConstraint,
    PartitionPConstraint,
    WallWConstraint,
)
from mv_solver.solver.rules.mv1_snake import SnakeSConstraint
from mv_solver.vision.reader import ScreenReader

RULES1 = Path(__file__).resolve().parent.parent / "rules1"


def _state_from_pattern(pattern: list[str]) -> SolverState:
    rows = len(pattern)
    cols = len(pattern[0])
    mines = sum(ch == "F" for row in pattern for ch in row)
    st = SolverState(rows, cols, total_mines=mines)
    for r, row in enumerate(pattern):
        for c, ch in enumerate(row):
            st.assign(r * cols + c, MINE if ch == "F" else SAFE)
    return st


def _game_state_from_mines(
    rows: int,
    cols: int,
    mines: set[tuple[int, int]],
    rules: list[RuleId],
    revealed: set[tuple[int, int]] | None = None,
    flagged: set[tuple[int, int]] | None = None,
    checkerboard: bool = False,
    cell_rules: dict[tuple[int, int], RuleId] | None = None,
) -> GameState:
    """Build a synthetic GameState matching MV1 rule semantics for fuzz/playthrough tests."""
    rev = set() if revealed is None else set(revealed)
    flg = set() if flagged is None else set(flagged)

    def is_colored(r: int, c: int) -> bool:
        return checkerboard and ((r + c) % 2 == 1)

    def compute_clue(r: int, c: int, rid: RuleId) -> Cell:
        col = is_colored(r, c)
        if rid == RuleId.V:
            v = sum(
                1 for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (r + dr, c + dc) in mines
            )
            return Cell(r, c, CellState.CLUE, clue_value=v, colored=col)
        if rid == RuleId.K:
            offs = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
            v = sum(1 for dr, dc in offs if (r + dr, c + dc) in mines)
            return Cell(r, c, CellState.CLUE, clue_value=v, colored=col)
        if rid == RuleId.X:
            offs = ((-2, 0), (-1, 0), (1, 0), (2, 0), (0, -2), (0, -1), (0, 1), (0, 2))
            v = sum(1 for dr, dc in offs if (r + dr, c + dc) in mines)
            return Cell(r, c, CellState.CLUE, clue_value=v, colored=col)
        if rid == RuleId.X_PRIME:
            offs = ((-1, 0), (1, 0), (0, -1), (0, 1))
            v = sum(1 for dr, dc in offs if (r + dr, c + dc) in mines)
            return Cell(r, c, CellState.CLUE, clue_value=v, colored=col)
        if rid == RuleId.L:
            actual = sum(
                1 for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and (r + dr, c + dc) in mines
            )
            v = actual + 1 if (r * 3 + c * 5) % 2 == 0 else actual - 1
            if v < 0:
                v = 1
            return Cell(r, c, CellState.CLUE, clue_value=v, colored=col)
        if rid == RuleId.M:
            v = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and (r + dr, c + dc) in mines:
                        v += 2 if is_colored(r + dr, c + dc) else 1
            return Cell(r, c, CellState.CLUE, clue_value=v, colored=col)
        if rid == RuleId.N:
            cm = um = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and (r + dr, c + dc) in mines:
                        if is_colored(r + dr, c + dc):
                            cm += 1
                        else:
                            um += 1
            return Cell(r, c, CellState.CLUE, clue_value=abs(cm - um), colored=col)
        if rid in (RuleId.P, RuleId.W, RuleId.W_PRIME):
            ring_offs = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
            bits = [1 if (r + dr, c + dc) in mines else 0 for dr, dc in ring_offs]
            if not any(bits):
                runs = (0,)
            elif all(bits):
                runs = (8,)
            else:
                start = bits.index(0)
                rl: list[int] = []
                cur = 0
                for k in range(8):
                    if bits[(start + k) & 7]:
                        cur += 1
                    elif cur:
                        rl.append(cur)
                        cur = 0
                if cur:
                    rl.append(cur)
                runs = tuple(sorted(rl))
            if rid == RuleId.W:
                return Cell(r, c, CellState.CLUE, wall_lengths=runs, colored=col)
            if rid == RuleId.P:
                return Cell(r, c, CellState.CLUE, clue_value=(0 if runs == (0,) else len(runs)), colored=col)
            return Cell(r, c, CellState.CLUE, clue_value=max(runs), colored=col)
        if rid == RuleId.E:
            s = 1
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                k = 1
                while 0 <= r + dr * k < rows and 0 <= c + dc * k < cols and (r + dr * k, c + dc * k) not in mines:
                    s += 1
                    k += 1
            return Cell(r, c, CellState.CLUE, clue_value=s, colored=col)
        if rid == RuleId.E_PRIME:
            sights = []
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                k = 1
                cnt = 0
                while 0 <= r + dr * k < rows and 0 <= c + dc * k < cols and (r + dr * k, c + dc * k) not in mines:
                    cnt += 1
                    k += 1
                sights.append(cnt)
            diff = (sights[0] + sights[1]) - (sights[2] + sights[3])
            cdir = "V" if diff > 0 else ("H" if diff < 0 else None)
            return Cell(r, c, CellState.CLUE, clue_value=abs(diff), clue_dir=cdir, colored=col)
        raise AssertionError(f"Unsupported synthetic clue rule {rid}")

    clue_rule = next(
        (
            r for r in rules
            if r in (
                RuleId.E, RuleId.E_PRIME, RuleId.K, RuleId.L, RuleId.M, RuleId.N,
                RuleId.P, RuleId.W, RuleId.W_PRIME, RuleId.X, RuleId.X_PRIME, RuleId.HASH,
            )
        ),
        RuleId.V,
    )

    cells: list[list[Cell]] = []
    for r in range(rows):
        row: list[Cell] = []
        for c in range(cols):
            if (r, c) in flg:
                row.append(Cell(r, c, CellState.FLAG, colored=is_colored(r, c)))
            elif (r, c) in rev:
                if clue_rule == RuleId.HASH:
                    assert cell_rules is not None
                    cr = cell_rules[(r, c)]
                    cell = compute_clue(r, c, cr)
                    cell.cell_rule = cr
                    row.append(cell)
                else:
                    row.append(compute_clue(r, c, clue_rule))
            else:
                row.append(Cell(r, c, CellState.UNREVEALED, colored=is_colored(r, c)))
        cells.append(row)

    board = Board(rows=rows, cols=cols, cells=cells, is_checkerboard=checkerboard)
    hud = HudInfo(
        rules=list(rules),
        has_coloring=checkerboard,
        total_mines=len(mines),
        remaining_mines=len(mines) - len(flg),
        remaining_cells=rows * cols - len(rev) - len(flg),
    )
    return GameState(status=GameStatus.PLAYING, dialog=DialogInfo(), hud=hud, board=board)


class TestMV1RuleIllustrations(unittest.TestCase):
    """Valid and invalid boards taken directly from `rules1/*-rule.png`."""

    def test_a_anti_knight(self) -> None:
        cons = AntiKnightAConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            ".FF..", "..F..", ".....", "F...F", ".F.FF",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            ".FF..", "...F.", ".....", "F...F", ".F.FF",
        ])))

    def test_b_balance(self) -> None:
        cons = BalanceBConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            ".F.F.", "..F.F", "F...F", ".FF..", "F..F.",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "...FF", "..F.F", "F...F", ".FF..", "F..F.",
        ])))

    def test_c_connected(self) -> None:
        cons = ConnectedCConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            "...F.", "F..F.", ".FF..", "F..FF", ".F..F",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "...F.", "F..F.", ".FF..", "F...F", ".F.FF",
        ])))

    def test_d_dual(self) -> None:
        cons = DualDConstraint()
        self.assertTrue(cons.check_complete(_state_from_pattern([
            ".F...", ".F...", "F.FF.", "F...F", "....F",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            ".F...", "...F.", ".F.F.", ".F..F", "...FF",
        ])))

    def test_dprime_battleship(self) -> None:
        cons = BattleshipDPrimeConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            ".FFFF", ".....", ".F...", ".F.F.", ".F...",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "F....", "..FF.", ".F...", ".F..F", "...FF",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "FFFFF", ".....", ".FF..", ".....", "..F..",
        ])))

    def test_h_horizontal(self) -> None:
        cons = HorizontalHConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            ".F...", "..F.F", "F.F.F", ".F..F", "F..F.",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            ".FF..", "....F", "F.F.F", ".F...", "..FFF",
        ])))

    def test_o_outside(self) -> None:
        cons = OutsideOConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            "FF...", ".FFF.", ".....", "FF..F", "F...F",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "F..F.", ".F.F.", ".....", "FFF..", "F..FF",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            ".....", ".FFF.", ".....", "FFF.F", ".FF.F",
        ])))

    def test_q_quad(self) -> None:
        cons = QuadQConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            "FF.F.", "F.F..", "...F.", "F.F.F", "....F",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "FF.F.", "F....", "...F.", "F.FFF", "....F",
        ])))

    def test_s_snake(self) -> None:
        cons = SnakeSConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            ".....", "FFF..", "F.FFF", "FF...", ".F...",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "..F..", "FFFFF", "F....", "FF...", "..F..",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            ".FFF.", ".F.F.", "FFFF.", "..F..", ".....",
        ])))

    def test_t_and_tprime(self) -> None:
        ct = TripletTConstraint(5, 5)
        self.assertTrue(ct.check_complete(_state_from_pattern([
            "FF.F.", "F....", "...F.", "F..FF", ".F..F",
        ])))
        self.assertFalse(ct.check_complete(_state_from_pattern([
            "FF.F.", "F....", "F....", "..FFF", ".F..F",
        ])))
        ctp = TripletPrimeTConstraint(5, 5)
        self.assertTrue(ctp.check_complete(_state_from_pattern([
            "F.F..", "F..F.", "F..FF", "...F.", "..FF.",
        ])))
        self.assertFalse(ctp.check_complete(_state_from_pattern([
            "F.F..", "FFF..", "F....", "..FFF", "...FF",
        ])))

    def test_u_unary(self) -> None:
        cons = UnaryUConstraint(5, 5)
        self.assertTrue(cons.check_complete(_state_from_pattern([
            ".F.F.", ".....", "..F.F", "F..F.", ".F..F",
        ])))
        self.assertFalse(cons.check_complete(_state_from_pattern([
            "..FF.", ".....", "..F.F", ".F.F.", ".F..F",
        ])))

    def test_clue_rule_illustrations(self) -> None:
        # [E] Eyesight right 5x5 from e-rule.png
        se = _state_from_pattern([".FF..", "...FF", "F.F.F", "F....", "F.F.F"])
        self.assertTrue(EyesightEConstraint(5, 5, [(0, 2), (3, 2), (6, 6), (13, 3), (16, 7)]).check_complete(se))

        # [E'] Eyesight' right 5x5 from eprime-rule.png
        sep = _state_from_pattern([".FF..", "...FF", "F.F.F", "F....", "F.F.F"])
        self.assertTrue(EyesightPrimeEConstraint(5, 5, [(0, 1, "V"), (3, 1, "H"), (6, 1, "V"), (16, 0, None)]).check_complete(sep))

        # [K] Knight right 5x5 from k-rule.png
        sk = _state_from_pattern(["FFF..", "...FF", "F...F", ".F...", "F.F.F"])
        self.assertTrue(KnightKConstraint(5, 5, [(3, 1), (4, 0), (5, 2), (11, 5), (17, 5)]).check_complete(sk))

        # [L] Liar right 5x5 from l-rule.png
        sl = _state_from_pattern(["...FF", ".F..F", "F...F", "FF...", "..FF."])
        self.assertTrue(LiarLConstraint([(0, 2), (1, 2), (2, 1), (8, 5), (24, 0)]).check_complete(sl))

        # [M] Multiple right 5x5 from m-rule.png (top-left uncolored)
        sm = _state_from_pattern(["F....", ".FFFF", "....F", "F..F.", "F.F.."])
        cmask = [((r + c) % 2 == 1) for r in range(5) for c in range(5)]
        self.assertTrue(MultipleMConstraint(5, 5, cmask, [(1, 4), (3, 5), (5, 2), (13, 7), (24, 1)]).check_complete(sm))

        # [N] Negation right 5x5 from n-rule.png
        sn = _state_from_pattern([".FF..", "...FF", "F.F.F", "F...F", "F.F.F"])
        # Wait: verify against n-rule.png (row 3 has only F at 0, row 4 has F at 0,2,4)
        sn = _state_from_pattern([".FF..", "...FF", "F.F.F", "F....", "F.F.F"])
        self.assertTrue(NegationNConstraint(5, 5, cmask, [(0, 1), (4, 0), (5, 0), (16, 3), (18, 4)]).check_complete(sn))

        # [P] Partition right 5x5 from p-rule.png
        sp = _state_from_pattern(["FFF..", "F.FFF", "F.F.F", ".....", "..F.F"])
        self.assertTrue(PartitionPConstraint(5, 5, [(3, 1), (6, 1), (11, 2), (16, 3), (20, 0)]).check_complete(sp))

        # [W] Wall right 5x5 from w-rule.png
        sw = _state_from_pattern(["..FF.", "..F.F", "..F..", "....F", "FFF.F"])
        self.assertTrue(WallWConstraint(5, 5, [(0, (0,)), (1, (2,)), (4, (1, 1)), (8, (1, 4)), (13, (1, 1, 2))]).check_complete(sw))

        # [W'] Longest Wall right 5x5 from wprime-rule.png
        swp = _state_from_pattern([".FF..", "...FF", "..F.F", "F....", "FFF.."])
        self.assertTrue(LongestWallWPrimeConstraint(5, 5, [(0, 1), (16, 4), (24, 0), (13, 3)]).check_complete(swp))

        # [X] Cross right 5x5 from x-rule.png
        sx = _state_from_pattern([".FF..", "...FF", "F.F.F", "F....", "F.F.F"])
        self.assertTrue(CrossXConstraint(5, 5, [(0, 3), (7, 4), (11, 3), (16, 1), (21, 2)]).check_complete(sx))

        # [X'] Mini Cross right 5x5 from xprime-rule.png
        sxp = _state_from_pattern([".FF..", "...FF", "F.F.F", "F....", "F.F.F"])
        self.assertTrue(MiniCrossXPrimeConstraint(5, 5, [(0, 1), (7, 3), (11, 2), (18, 0), (23, 2)]).check_complete(sxp))


class TestMV1ScreenshotsUnreveal(unittest.TestCase):
    """Verify every `rules1/*-board.png` is valid AND un-revealing yields sound forced moves."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.reader = ScreenReader()
        cls.solver = SolverEngine()

    def test_all_26_mv1_screenshots_sound_unreveal(self) -> None:
        for p in sorted(RULES1.glob("*-board.png")):
            with self.subTest(file=p.name):
                st = self.reader.read(Image.open(p))
                self.assertIsNotNone(st.board)
                assert st.board is not None
                # 1. Full solved board must satisfy all active constraints
                self.solver._init_state(st)

                # 2. Mask out a small deterministic set of cells and verify sound deductions
                truth: dict[tuple[int, int], bool] = {}
                masked = copy.deepcopy(st)
                masked.status = GameStatus.PLAYING
                assert masked.board is not None
                to_hide: list[tuple[int, int]] = []
                # Pick first 3 flags + first 3 revealed clues/hidden clues (keep board well-constrained)
                flags = [
                    (r, c)
                    for r in range(st.board.rows)
                    for c in range(st.board.cols)
                    if st.board.cell(r, c).state == CellState.FLAG
                ]
                safes = [
                    (r, c)
                    for r in range(st.board.rows)
                    for c in range(st.board.cols)
                    if st.board.cell(r, c).state in (CellState.CLUE, CellState.HIDDEN_CLUE)
                ]
                to_hide.extend(flags[:3])
                to_hide.extend(safes[:3])
                rem_mines = 0
                for r, c in to_hide:
                    was_flag = st.board.cell(r, c).state == CellState.FLAG
                    truth[(r, c)] = was_flag
                    if was_flag:
                        rem_mines += 1
                    cell = masked.board.cell(r, c)
                    cell.state = CellState.UNREVEALED
                    cell.clue_value = None
                    cell.wall_lengths = None
                    cell.clue_dir = None
                    cell.cell_rule = None
                masked.hud.remaining_mines = rem_mines
                masked.hud.remaining_cells = len(to_hide)

                moves = self.solver.find_forced_moves(masked, find_all=True)
                self.assertGreater(len(moves), 0, f"No forced moves found for {p.name}")
                for mv in moves:
                    is_mine = truth[(mv.row, mv.col)]
                    if mv.action == Action.FLAG:
                        self.assertTrue(is_mine, f"False FLAG at {(mv.row, mv.col)} on {p.name}")
                    else:
                        self.assertFalse(is_mine, f"False REVEAL at {(mv.row, mv.col)} on {p.name}")


class TestMV1FuzzSoundness(unittest.TestCase):
    """Brute-force soundness fuzzing for every MV1 global and clue rule."""

    def _fuzz_rule(
        self,
        rules: list[RuleId],
        rows: int,
        cols: int,
        trials: int = 8,
        seed: int = 0,
        checkerboard: bool = False,
        mine_range: tuple[int, int] | None = None,
    ) -> None:
        rng = random.Random(seed)
        solver = SolverEngine()
        n = rows * cols
        lo_m, hi_m = mine_range if mine_range is not None else (3, n // 2)
        all_cells = [(r, c) for r in range(rows) for c in range(cols)]
        found = 0
        attempts = 0
        while found < trials and attempts < trials * 200:
            attempts += 1
            k = rng.randint(lo_m, hi_m)
            mines = set(rng.sample(all_cells, k))
            full_gs = _game_state_from_mines(
                rows, cols, mines, rules,
                revealed=set(all_cells) - mines,
                flagged=mines,
                checkerboard=checkerboard,
                cell_rules=(
                    {(r, c): rng.choice([RuleId.V, RuleId.M, RuleId.L, RuleId.W, RuleId.N, RuleId.X, RuleId.P, RuleId.E]) for r, c in all_cells}
                    if RuleId.HASH in rules
                    else None
                ),
            )
            try:
                solver._init_state(full_gs)
            except Exception:
                continue
            found += 1

            # Mask out ~50% of cells and check every solver move against ground truth
            hide = set(rng.sample(all_cells, max(4, n // 2)))
            masked_rev = (set(all_cells) - mines) - hide
            masked_flg = mines - hide
            # Re-use same cell_rules if HASH
            cr_map = None
            if RuleId.HASH in rules:
                assert full_gs.board is not None
                cr_map = {
                    (r, c): full_gs.board.cell(r, c).cell_rule or RuleId.V
                    for r in range(rows)
                    for c in range(cols)
                }
            gs = _game_state_from_mines(
                rows, cols, mines, rules,
                revealed=masked_rev,
                flagged=masked_flg,
                checkerboard=checkerboard,
                cell_rules=cr_map,
            )
            moves = solver.find_forced_moves(gs, find_all=True)
            for mv in moves:
                if mv.action == Action.FLAG:
                    self.assertIn((mv.row, mv.col), mines, f"Soundness failure FLAG {rules} {(mv.row, mv.col)}")
                else:
                    self.assertNotIn((mv.row, mv.col), mines, f"Soundness failure REVEAL {rules} {(mv.row, mv.col)}")
        self.assertGreater(found, 0, f"Could not generate any valid sample for rules={rules}")

    def test_fuzz_all_mv1_rules(self) -> None:
        cases = [
            ([RuleId.A], 4, 4, 10, 1, False, (2, 6)),
            ([RuleId.B], 4, 4, 10, 2, False, (8, 8)),
            ([RuleId.C], 4, 4, 10, 3, False, (4, 8)),
            ([RuleId.D], 4, 4, 10, 4, False, (4, 6)),
            ([RuleId.D_PRIME], 4, 4, 10, 5, False, (3, 6)),
            ([RuleId.H], 4, 4, 10, 6, False, (3, 7)),
            ([RuleId.O], 4, 4, 10, 7, False, (4, 8)),
            ([RuleId.Q], 4, 4, 10, 8, False, (4, 9)),
            ([RuleId.S], 4, 4, 10, 9, False, (4, 8)),
            ([RuleId.T], 4, 4, 10, 10, False, (4, 8)),
            ([RuleId.T_PRIME], 4, 4, 10, 11, False, (3, 6)),
            ([RuleId.U], 4, 4, 10, 12, False, (3, 6)),
            ([RuleId.E], 4, 4, 10, 13, False, (4, 8)),
            ([RuleId.E_PRIME], 4, 4, 10, 14, False, (4, 8)),
            ([RuleId.K], 4, 4, 10, 15, False, (4, 8)),
            ([RuleId.L], 4, 4, 10, 16, False, (4, 8)),
            ([RuleId.M], 4, 4, 10, 17, True, (4, 8)),
            ([RuleId.N], 4, 4, 10, 18, True, (4, 8)),
            ([RuleId.P], 4, 4, 10, 19, False, (4, 8)),
            ([RuleId.W], 4, 4, 10, 20, False, (4, 8)),
            ([RuleId.W_PRIME], 4, 4, 10, 21, False, (4, 8)),
            ([RuleId.X], 4, 4, 10, 22, False, (4, 8)),
            ([RuleId.X_PRIME], 4, 4, 10, 23, False, (4, 8)),
            ([RuleId.HASH], 4, 4, 10, 24, True, (4, 8)),
            ([RuleId.D, RuleId.HASH], 4, 4, 8, 25, True, (4, 6)),
            ([RuleId.C, RuleId.M], 4, 4, 8, 26, True, (4, 8)),
        ]
        for rules, r, c, trials, seed, cb, mr in cases:
            with self.subTest(rules=[x.value for x in rules]):
                self._fuzz_rule(rules, r, c, trials=trials, seed=seed, checkerboard=cb, mine_range=mr)


class TestMV1MultiRulePlaythrough(unittest.TestCase):
    """Verify combined `+` and `+#` rule stacks solve cleanly without a single false move."""

    def test_plus_and_hash_plus_stack_soundness(self) -> None:
        solver = SolverEngine()
        # [C][M] 5x5
        mines_cm = {(0, 0), (0, 1), (1, 1), (2, 2), (3, 2), (3, 3), (4, 3)}
        all_cells = [(r, c) for r in range(5) for c in range(5)]
        gs_cm = _game_state_from_mines(
            5, 5, mines_cm, [RuleId.C, RuleId.M],
            revealed={(0, 2), (1, 0), (1, 3), (2, 0), (2, 3), (3, 1), (4, 1)},
            flagged={(0, 0)},
            checkerboard=True,
        )
        solver._init_state(gs_cm)
        for mv in solver.find_forced_moves(gs_cm, find_all=True):
            self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines_cm)

        # [A][B] 4x4 (1 mine per row/col, no knight pairs) -> e.g. (0,0),(1,3),(2,1)? wait (1,3)-(2,1) is knight!
        # Use diagonal: (0,0),(1,1),(2,2),(3,3)
        mines_ab = {(0, 0), (1, 1), (2, 2), (3, 3)}
        gs_ab = _game_state_from_mines(
            4, 4, mines_ab, [RuleId.A, RuleId.B],
            revealed={(0, 1), (2, 0)},
            flagged={(0, 0)},
        )
        moves_ab = solver.find_forced_moves(gs_ab, find_all=True)
        self.assertGreater(len(moves_ab), 0)
        for mv in moves_ab:
            self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines_ab)

        # [Q][U] 4x4
        mines_qu = {(0, 0), (1, 1), (0, 2), (1, 3), (2, 0), (3, 1), (2, 2), (3, 3)}
        gs_qu = _game_state_from_mines(
            4, 4, mines_qu, [RuleId.Q, RuleId.U],
            revealed={(0, 1)},
            flagged={(0, 0)},
        )
        moves_qu = solver.find_forced_moves(gs_qu, find_all=True)
        self.assertGreater(len(moves_qu), 0)
        for mv in moves_qu:
            self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines_qu)

        # [D][#] 4x4
        mines_dh = {(0, 0), (0, 1), (2, 2), (3, 2)}
        cr_map = {
            (0, 2): RuleId.V, (0, 3): RuleId.W, (1, 0): RuleId.E, (1, 1): RuleId.M,
            (1, 2): RuleId.N, (1, 3): RuleId.L, (2, 0): RuleId.P, (2, 1): RuleId.X,
            (2, 3): RuleId.V, (3, 0): RuleId.E, (3, 1): RuleId.W, (3, 3): RuleId.M,
            (0, 0): RuleId.V, (0, 1): RuleId.V, (2, 2): RuleId.V, (3, 2): RuleId.V,
        }
        gs_dh = _game_state_from_mines(
            4, 4, mines_dh, [RuleId.D, RuleId.HASH],
            revealed={(0, 2), (1, 0), (1, 1), (2, 1), (3, 1)},
            flagged={(0, 0)},
            checkerboard=True,
            cell_rules=cr_map,
        )
        moves_dh = solver.find_forced_moves(gs_dh, find_all=True)
        self.assertGreater(len(moves_dh), 0)
        for mv in moves_dh:
            self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines_dh)

    def test_hash_prime_multi_rule_cells_and_regression(self) -> None:
        """Verify `[#']` per-cell multi-rule constraints (`MX`, `MK`, `NX`, `LX`, `LM`, `LN`, `LP`, `LW'`, `LE`)."""
        # 1. Exact `[#'][@c]6x6-14-8246` initial board regression:
        #    (0,2)=0_N, (0,4)=1_W, (1,1)=4_MX, checkerboard with (0,0) uncolored
        cells: list[list[Cell]] = []
        for r in range(6):
            row = [Cell(r, c, CellState.UNREVEALED, colored=((r + c) % 2 == 1)) for c in range(6)]
            cells.append(row)
        cells[0][2] = Cell(0, 2, CellState.CLUE, clue_value=0, cell_rule=RuleId.N, cell_rules=(RuleId.N,), raw_text="0_N", colored=False)
        cells[0][4] = Cell(0, 4, CellState.CLUE, wall_lengths=(1,), cell_rule=RuleId.W, cell_rules=(RuleId.W,), raw_text="1_W", colored=False)
        cells[1][1] = Cell(1, 1, CellState.CLUE, clue_value=4, cell_rule=None, cell_rules=(RuleId.M, RuleId.X), raw_text="4_MX", colored=False)
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.HASH],
                has_coloring=True,
                total_mines=14,
                remaining_mines=14,
                remaining_cells=33,
            ),
            board=Board(6, 6, cells, is_checkerboard=True),
        )
        self.assertIn("4_MX", gs.board.to_ascii())
        solver = SolverEngine()
        moves = solver.find_forced_moves(gs, find_all=True)
        self.assertEqual(len(moves), 1)
        self.assertEqual((moves[0].row, moves[0].col, moves[0].action), (0, 3, Action.REVEAL))
        # Verify by refutation
        sstate, cons = solver._init_state(gs)
        w, to = solver.solve_feasibility(sstate, cons, assumptions=[(0 * 6 + 3, MINE)])
        self.assertFalse(to)
        self.assertIsNone(w)

        # 2. Soundness check across all `[#']` multi-rule cell combinations on a known 5x5 mine layout
        mines = {(0, 0), (0, 1), (1, 3), (2, 1), (2, 4), (3, 0), (3, 3), (4, 2)}
        rows, cols = 5, 5
        cmask = [(r + c) % 2 == 1 for r in range(rows) for c in range(cols)]
        from mv_solver.solver.rules import build_constraints
        from mv_solver.solver.rules.mv1_neighborhood_clues import (
            LiarLConstraint,
            MultipleMConstraint,
            NegationNConstraint,
            _mv1_scope,
        )
        from mv_solver.solver.rules.mv1_ring_clues import (
            LongestWallWPrimeConstraint,
            PartitionPConstraint,
            RING_LONGEST,
            RING_PARTITION,
            _RING_OFFSETS,
        )
        from mv_solver.solver.rules.mv1_eyesight import EyesightEConstraint, _build_rays, _ray_sight

        full = SolverState(rows, cols, total_mines=len(mines))
        for r in range(rows):
            for c in range(cols):
                full.assign(r * cols + c, MINE if (r, c) in mines else SAFE)

        # Build a `[#']` board where different revealed cells use different multi-rule combos
        multi_specs = [
            ((0, 2), (RuleId.M, RuleId.X)),
            ((0, 3), (RuleId.M, RuleId.K)),
            ((0, 4), (RuleId.M, RuleId.X_PRIME)),
            ((1, 0), (RuleId.N, RuleId.X)),
            ((1, 1), (RuleId.N, RuleId.K)),
            ((1, 2), (RuleId.N, RuleId.X_PRIME)),
            ((1, 4), (RuleId.L, RuleId.X)),
            ((2, 0), (RuleId.L, RuleId.K)),
            ((2, 2), (RuleId.L, RuleId.M)),
            ((2, 3), (RuleId.L, RuleId.N)),
            ((3, 1), (RuleId.L, RuleId.M, RuleId.X)),
            ((3, 2), (RuleId.L, RuleId.P)),
            ((3, 4), (RuleId.L, RuleId.W_PRIME)),
            ((4, 0), (RuleId.L, RuleId.E)),
            ((4, 1), (RuleId.M, RuleId.N)),
            ((4, 3), (RuleId.L, RuleId.M, RuleId.N)),
            ((4, 4), (RuleId.M, RuleId.N, RuleId.X)),
        ]
        mcells = [
            [Cell(r, c, CellState.UNREVEALED, colored=((r + c) % 2 == 1)) for c in range(cols)]
            for r in range(rows)
        ]
        for (r, c), rtuple in multi_specs:
            idx = r * cols + c
            rset = set(rtuple)
            has_l = RuleId.L in rset
            rem = rset - {RuleId.L}
            if rem == {RuleId.P}:
                mask = sum(
                    1 << bit
                    for bit, (dr, dc) in enumerate(_RING_OFFSETS)
                    if (r + dr, c + dc) in mines
                )
                val = RING_PARTITION[mask]
            elif rem == {RuleId.W_PRIME}:
                mask = sum(
                    1 << bit
                    for bit, (dr, dc) in enumerate(_RING_OFFSETS)
                    if (r + dr, c + dc) in mines
                )
                val = RING_LONGEST[mask]
            elif rem == {RuleId.E}:
                rays = _build_rays(rows, cols, idx)
                val = 1 + sum(_ray_sight(full.vals, ray) for ray in rays)
            else:
                shape = next((x for x in (RuleId.X, RuleId.X_PRIME, RuleId.K) if x in rem), None)
                scope = _mv1_scope(rows, cols, idx, shape)
                cm = sum(1 for nb in scope if full.vals[nb] == MINE and cmask[nb])
                um = sum(1 for nb in scope if full.vals[nb] == MINE and not cmask[nb])
                if RuleId.M in rem and RuleId.N in rem:
                    val = abs(2 * cm - um)
                elif RuleId.M in rem:
                    val = 2 * cm + um
                elif RuleId.N in rem:
                    val = abs(cm - um)
                else:
                    val = cm + um
            if has_l:
                val = val + 1
            mcells[r][c] = Cell(
                r,
                c,
                CellState.CLUE,
                clue_value=val,
                cell_rules=rtuple,
                raw_text=f"{val}_{''.join(x.value for x in rtuple)}",
                colored=((r + c) % 2 == 1),
            )

        gs_multi = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.HASH], has_coloring=True, total_mines=len(mines)),
            board=Board(rows, cols, mcells, is_checkerboard=True),
        )
        mcons = build_constraints(gs_multi)
        for co in mcons:
            self.assertTrue(co.check_complete(full))
        # Every forced move deduced from gs_multi must match ground truth `mines`
        for mv in solver.find_forced_moves(gs_multi, find_all=True):
            self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines)

    def test_hash_prime_mn_failure_report_regression(self) -> None:
        """Exact `[#'][@c]5x5-10-10025` regression board containing `2_MN` and `1_LM`."""
        clues = {
            (0, 0): (3, (RuleId.E,)),
            (1, 0): (1, (RuleId.N,)),
            (2, 1): (0, (RuleId.L,)),
            (2, 2): (0, (RuleId.L,)),
            (3, 1): (1, (RuleId.L, RuleId.M)),
            (4, 1): (2, (RuleId.M, RuleId.N)),
        }
        hidden = {(1, 1), (1, 2), (3, 2)}
        cells: list[list[Cell]] = []
        for r in range(5):
            row: list[Cell] = []
            for c in range(5):
                col = (r + c) % 2 == 1
                if (r, c) in clues:
                    v, rs = clues[(r, c)]
                    row.append(
                        Cell(
                            r,
                            c,
                            CellState.CLUE,
                            clue_value=v,
                            cell_rule=rs[0] if len(rs) == 1 else None,
                            cell_rules=rs,
                            raw_text=f"{v}_{''.join(x.value for x in rs)}",
                            colored=col,
                        )
                    )
                elif (r, c) in hidden:
                    row.append(Cell(r, c, CellState.HIDDEN_CLUE, raw_text="?", colored=col))
                else:
                    row.append(Cell(r, c, CellState.UNREVEALED, colored=col))
            cells.append(row)

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.HASH],
                has_coloring=True,
                total_mines=10,
                remaining_mines=10,
                remaining_cells=16,
            ),
            board=Board(5, 5, cells, is_checkerboard=True),
        )
        self.assertIn("2_MN", gs.board.to_ascii())
        moves = SolverEngine().find_forced_moves(gs, find_all=True)
        got = {(m.row, m.col, m.action) for m in moves}
        self.assertEqual(
            got,
            {
                (2, 0, Action.REVEAL),
                (4, 0, Action.REVEAL),
                (4, 2, Action.REVEAL),
                (0, 1, Action.FLAG),
                (3, 0, Action.FLAG),
            },
        )

    def test_all_eleven_mv1_combinations(self) -> None:
        """Verify board-level solving for all 11 MV1 combinations:
        CD, CQ, CT, OQ, OT, QT, LM, MX, MN, NX, UW.
        """
        from mv_solver.solver.rules import build_constraints
        from mv_solver.solver.rules.mv1_neighborhood_clues import _mv1_scope

        solver = SolverEngine()

        # 1. Global + Global combinations: CD, CQ, CT, OQ, OT, QT
        # CD (Connected + Dual): two 1x2 blocks touching diagonally
        mines_cd = {(0, 0), (0, 1), (1, 2), (2, 2), (3, 0), (3, 1)}
        # CQ (Connected + Quad): every 2x2 has >=1 mine, all 8-connected
        mines_cq = {(1, 1), (1, 2), (2, 1), (2, 2), (0, 3), (3, 0)}
        # CT (Connected + Triplet): all 8-connected, no 3-in-a-row
        mines_ct = {(0, 0), (0, 1), (1, 2), (1, 3), (2, 1), (3, 1)}
        # OQ (Outside + Quad): safe 4-connected, mines 4-connected to border, every 2x2 has >=1 mine
        mines_oq = {(0, 0), (1, 0), (0, 3), (1, 2), (1, 3), (2, 3), (3, 0), (3, 1)}
        # OT (Outside + Triplet): safe 4-connected, mines 4-connected to border, no 3-in-a-row
        mines_ot = {(0, 0), (0, 1), (0, 3), (1, 3), (3, 0), (3, 1), (3, 3)}
        # QT (Quad + Triplet): every 2x2 has >=1 mine, no 3-in-a-row (orth or diag)
        mines_qt = {(0, 0), (0, 2), (1, 3), (2, 0), (2, 2), (3, 2)}

        global_combos = [
            ("CD", [RuleId.C, RuleId.D], mines_cd),
            ("CQ", [RuleId.C, RuleId.Q], mines_cq),
            ("CT", [RuleId.C, RuleId.T], mines_ct),
            ("OQ", [RuleId.O, RuleId.Q], mines_oq),
            ("OT", [RuleId.O, RuleId.T], mines_ot),
            ("QT", [RuleId.Q, RuleId.T], mines_qt),
        ]
        for label, rules, mines in global_combos:
            with self.subTest(combo=label):
                safe = sorted((r, c) for r in range(4) for c in range(4) if (r, c) not in mines)
                gs_full = _game_state_from_mines(4, 4, mines, rules, revealed=set(safe), flagged=mines)
                cons = build_constraints(gs_full)
                st = SolverState(4, 4, total_mines=len(mines))
                for r in range(4):
                    for c in range(4):
                        st.assign(r * 4 + c, MINE if (r, c) in mines else SAFE)
                self.assertTrue(all(co.check_complete(st) for co in cons), f"{label} ground truth failed")

                gs_part = _game_state_from_mines(
                    4, 4, mines, rules, revealed=set(safe[:4]), flagged={next(iter(mines))}
                )
                moves = solver.find_forced_moves(gs_part, find_all=True)
                for mv in moves:
                    self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines, f"{label}: {mv}")

        # 2. Global + Clue combination: UW (Unary + Wall)
        with self.subTest(combo="UW"):
            mines_uw = {(0, 0), (1, 1), (0, 3), (2, 2), (3, 0), (3, 3)}
            safe_uw = sorted((r, c) for r in range(4) for c in range(4) if (r, c) not in mines_uw)
            gs_uw = _game_state_from_mines(
                4, 4, mines_uw, [RuleId.U, RuleId.W], revealed=set(safe_uw[:5]), flagged={(0, 0)}
            )
            moves_uw = solver.find_forced_moves(gs_uw, find_all=True)
            self.assertGreater(len(moves_uw), 0)
            for mv in moves_uw:
                self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines_uw)

        # 3. Clue + Clue combinations at board level: LM, MX, MN, NX
        rng = random.Random(10025)
        rows, cols = 5, 5
        cmask = [(r + c) % 2 == 1 for r in range(rows) for c in range(cols)]
        clue_combos = [
            ("LM", [RuleId.L, RuleId.M]),
            ("MX", [RuleId.M, RuleId.X]),
            ("MN", [RuleId.M, RuleId.N]),
            ("NX", [RuleId.N, RuleId.X]),
        ]
        all_cells = [(r, c) for r in range(rows) for c in range(cols)]
        for label, rules in clue_combos:
            rset = set(rules)
            shape = RuleId.X if RuleId.X in rset else None
            has_l = RuleId.L in rset
            for trial in range(4):
                with self.subTest(combo=label, trial=trial):
                    mines = set(rng.sample(all_cells, 9))
                    safe = [p for p in all_cells if p not in mines]
                    revealed = set(rng.sample(safe, 9))
                    cells: list[list[Cell]] = []
                    for r in range(rows):
                        row: list[Cell] = []
                        for c in range(cols):
                            colored = (r + c) % 2 == 1
                            if (r, c) in revealed:
                                scope = _mv1_scope(rows, cols, r * cols + c, shape)
                                cm = sum(1 for nb in scope if divmod(nb, cols) in mines and cmask[nb])
                                um = sum(1 for nb in scope if divmod(nb, cols) in mines and not cmask[nb])
                                if RuleId.M in rset and RuleId.N in rset:
                                    val = abs(2 * cm - um)
                                elif RuleId.M in rset:
                                    val = 2 * cm + um
                                else:
                                    val = abs(cm - um)
                                if has_l:
                                    val = val + 1 if (val == 0 or rng.random() < 0.5) else val - 1
                                row.append(
                                    Cell(r, c, CellState.CLUE, clue_value=val, raw_text=str(val), colored=colored)
                                )
                            else:
                                row.append(Cell(r, c, CellState.UNREVEALED, colored=colored))
                        cells.append(row)
                    gs_c = GameState(
                        status=GameStatus.PLAYING,
                        dialog=DialogInfo(),
                        hud=HudInfo(rules=rules, has_coloring=True, total_mines=len(mines)),
                        board=Board(rows, cols, cells, is_checkerboard=True),
                    )
                    moves = solver.find_forced_moves(gs_c, find_all=True)
                    for mv in moves:
                        self.assertEqual(mv.action == Action.FLAG, (mv.row, mv.col) in mines, f"{label}: {mv}")

    def test_oq_8x8_regression_and_components(self) -> None:
        """Regression test for [O][Q] 8x8-26-11510 and bitmask/Tarjan/packing propagators."""
        from mv_solver.solver.rules.mv1_local_global import MinePackingBoundConstraint
        from mv_solver.solver.rules.vanilla import VanillaClueConstraint

        # 1. Exact [O][Q] 8x8-26-11510 board from performance regression report
        rows, cols = 8, 8
        clues = {(3, 5): 7, (4, 1): 3, (4, 3): 4, (6, 4): 4, (7, 4): 2}
        cells = [
            [
                Cell(r, c, CellState.CLUE, clue_value=clues[(r, c)])
                if (r, c) in clues
                else Cell(r, c, CellState.UNREVEALED)
                for c in range(cols)
            ]
            for r in range(rows)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.Q, RuleId.O], total_mines=26, remaining_mines=26),
            board=Board(rows, cols, cells),
        )
        solver = SolverEngine()
        moves = solver.find_forced_moves(gs, find_all=True)
        got = {(m.row, m.col, m.action) for m in moves}
        expected = {
            (3, 3, Action.REVEAL),
            (3, 4, Action.REVEAL),
            (5, 0, Action.REVEAL),
            (2, 4, Action.FLAG),
            (2, 5, Action.FLAG),
            (2, 6, Action.FLAG),
            (3, 6, Action.FLAG),
            (4, 4, Action.FLAG),
            (4, 5, Action.FLAG),
            (4, 6, Action.FLAG),
            (5, 4, Action.FLAG),
        }
        self.assertEqual(got, expected)

        # 2. Outside [O] Tarjan cut-vertex on border cell: interior mine with single border exit
        st_o = SolverState(4, 4, total_mines=3)
        o_cons = OutsideOConstraint(4, 4)
        # Interior mine at (1, 1); block all paths to border except via (0, 1)
        st_o.assign(1 * 4 + 1, MINE)
        for r, c in ((1, 0), (1, 2), (2, 1), (0, 0), (0, 2)):
            st_o.assign(r * 4 + c, SAFE)
        self.assertTrue(o_cons.propagate(st_o))
        # (0, 1) is the unique cut vertex to the border -> forced MINE
        self.assertEqual(st_o.vals[0 * 4 + 1], MINE)

        # 3. MinePackingBoundConstraint: 4 disjoint 2x2 blocks on 4x4 require >= 4 mines
        q_cons = QuadQConstraint(4, 4)
        pack = MinePackingBoundConstraint(4, 4, valid_tl_mask=q_cons.valid_tl_mask)
        st_p3 = SolverState(4, 4, total_mines=3)
        self.assertFalse(pack.propagate(st_p3))

        # With 2 mines at (0,3) and (2,3), 2 disjoint unsatisfied 2x2 blocks remain in cols 0..1,
        # consuming all remaining mines -> col 4 (outside packed blocks) is forced SAFE.
        st_p = SolverState(4, 5, total_mines=4)
        qp = QuadQConstraint(4, 5)
        pack_p = MinePackingBoundConstraint(4, 5, valid_tl_mask=qp.valid_tl_mask)
        st_p.assign(0 * 5 + 3, MINE)
        st_p.assign(2 * 5 + 3, MINE)
        self.assertTrue(pack_p.propagate(st_p))
        for r in range(4):
            self.assertEqual(st_p.vals[r * 5 + 4], SAFE)

        # 4. VanillaClueConstraint pairwise difference propagation (1-2 subset rule)
        st_v = SolverState(3, 3)
        st_v.assign(0, SAFE)  # (0,0) = clue 1 -> neighbors (0,1),(1,0),(1,1)
        st_v.assign(1, SAFE)  # (0,1) = clue 2 -> neighbors (0,0)=S,(0,2),(1,0),(1,1),(1,2)
        v_cons = VanillaClueConstraint([(0, 1), (1, 2)])
        # Wait: (0,2)+(1,2) = 1 -> not forced yet; make (0,2) SAFE -> (1,2) must be MINE!
        st_v.assign(2, SAFE)
        self.assertTrue(v_cons.propagate(st_v))
        self.assertEqual(st_v.vals[1 * 3 + 2], MINE)

    def test_o_8x8_26_12362_regression_and_2x2_checkerboard(self) -> None:
        """Regression for [O]8x8-26-12362! and Jordan-curve 2x2 checkerboard propagation."""
        import time

        # 1. Unit tests for 2x2 checkerboard prohibition in Outside [O]
        o_cons = OutsideOConstraint(4, 4)
        st1 = SolverState(4, 4)
        st1.assign(1 * 4 + 1, SAFE)
        st1.assign(2 * 4 + 2, SAFE)
        st1.assign(1 * 4 + 2, MINE)
        self.assertTrue(o_cons.propagate(st1))
        self.assertEqual(st1.vals[2 * 4 + 1], SAFE)

        st2 = SolverState(4, 4)
        st2.assign(1 * 4 + 1, MINE)
        st2.assign(2 * 4 + 2, MINE)
        st2.assign(1 * 4 + 2, SAFE)
        self.assertTrue(o_cons.propagate(st2))
        self.assertEqual(st2.vals[2 * 4 + 1], MINE)

        st_bad = SolverState(4, 4)
        st_bad.assign(1 * 4 + 1, SAFE)
        st_bad.assign(2 * 4 + 2, SAFE)
        st_bad.assign(1 * 4 + 2, MINE)
        st_bad.assign(2 * 4 + 1, MINE)
        self.assertFalse(o_cons.propagate(st_bad))

        # 2. Exact [O]8x8-26-12362! board from stuck failure report
        rows, cols = 8, 8
        cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(cols)] for r in range(rows)]
        cells[0][0] = Cell(0, 0, CellState.HIDDEN_CLUE, raw_text="?")
        cells[2][0] = Cell(2, 0, CellState.CLUE, clue_value=1, raw_text="1")
        cells[6][3] = Cell(6, 3, CellState.CLUE, clue_value=4, raw_text="4")
        cells[6][4] = Cell(6, 4, CellState.CLUE, clue_value=4, raw_text="4")
        cells[7][3] = Cell(7, 3, CellState.CLUE, clue_value=2, raw_text="2")
        cells[7][5] = Cell(7, 5, CellState.HIDDEN_CLUE, raw_text="?")
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.O],
                total_mines=26,
                remaining_mines=26,
                remaining_cells=58,
                puzzle_id="[O]8x8-26-12362!",
            ),
            board=Board(rows, cols, cells),
        )
        solver = SolverEngine()
        t0 = time.monotonic()
        moves = solver.find_forced_moves(gs, find_all=True)
        dt = time.monotonic() - t0
        self.assertLess(dt, 1.0)
        got = {(m.row, m.col, m.action) for m in moves}
        expected = {
            (5, 3, Action.FLAG),
            (5, 4, Action.FLAG),
            (5, 5, Action.FLAG),
            (7, 2, Action.FLAG),
            (7, 4, Action.FLAG),
            (5, 2, Action.REVEAL),
            (6, 2, Action.REVEAL),
            (6, 5, Action.REVEAL),
        }
        self.assertEqual(got, expected)

        # Verify every move is mathematically proven UNSAT under its opposite
        sstate, cons = solver._init_state(gs)
        for mv in moves:
            alt = SAFE if mv.action == Action.FLAG else MINE
            w, to = solver.solve_feasibility_full(
                sstate, cons, assumptions=[(mv.row * cols + mv.col, alt)]
            )
            self.assertFalse(to)
            self.assertIsNone(w, f"Move {mv} had counterexample witness!")


if __name__ == "__main__":
    unittest.main()
