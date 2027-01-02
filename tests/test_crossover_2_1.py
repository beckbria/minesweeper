"""Unit, soundness/completeness fuzz, and vision tests for MV2 + MV1 '2+1&' crossover mode."""

from __future__ import annotations

import random
import unittest

from PIL import Image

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
from mv_solver.solver.base import UnsupportedRuleError
from mv_solver.solver.engine import SolverEngine
from mv_solver.solver.rules.incompleteness_2i import CENTER_SEC_IDX, OUTER_INDICES, OUTER_OFFSETS
from mv_solver.solver.rules.mv1_eyesight import _build_rays, _ray_sight
from mv_solver.solver.rules.mv1_neighborhood_clues import _mv1_scope
from mv_solver.solver.rules.mv1_ring_clues import (
    RING_LONGEST,
    RING_PARTITION,
    RING_WALL,
    _RING_OFFSETS,
)
from mv_solver.vision.cell_classifier import classify_board
from mv_solver.vision.glyphs import get_glyph_bank


def _checker_colored(r: int, c: int) -> bool:
    return (r + c) % 2 == 1


def _ring_mask(rows: int, cols: int, r: int, c: int, mines: list[int]) -> int:
    mask = 0
    for bit, (dr, dc) in enumerate(_RING_OFFSETS):
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols and mines[nr * cols + nc]:
            mask |= 1 << bit
    return mask


def _compute_mv1_value(
    rows: int,
    cols: int,
    idx: int,
    mv1_rule: RuleId,
    mines: list[int],
    colored: list[bool],
    excl_offset: int | None = None,
) -> int | tuple[int, ...] | tuple[int, str | None]:
    r, c = divmod(idx, cols)
    if excl_offset is not None:
        scope = [
            (r + dr) * cols + (c + dc)
            for sidx, dr, dc in OUTER_OFFSETS
            if sidx != excl_offset and 0 <= r + dr < rows and 0 <= c + dc < cols
        ]
    elif mv1_rule in (RuleId.K, RuleId.X, RuleId.X_PRIME):
        scope = _mv1_scope(rows, cols, idx, mv1_rule)
    else:
        scope = _mv1_scope(rows, cols, idx, None)

    if mv1_rule in (RuleId.V, RuleId.K, RuleId.X, RuleId.X_PRIME):
        return sum(mines[nb] for nb in scope)
    if mv1_rule == RuleId.M:
        return sum((2 if colored[nb] else 1) for nb in scope if mines[nb])
    if mv1_rule == RuleId.N:
        cm = sum(1 for nb in scope if mines[nb] and colored[nb])
        um = sum(1 for nb in scope if mines[nb] and not colored[nb])
        return abs(cm - um)
    if mv1_rule == RuleId.L:
        actual = sum(mines[nb] for nb in scope)
        deg = len(scope)
        if actual == 0:
            return 1
        if actual == deg:
            return deg - 1
        return actual + (1 if (idx % 2 == 0) else -1)
    if mv1_rule == RuleId.P:
        return RING_PARTITION[_ring_mask(rows, cols, r, c, mines)]
    if mv1_rule == RuleId.W_PRIME:
        return RING_LONGEST[_ring_mask(rows, cols, r, c, mines)]
    if mv1_rule == RuleId.W:
        return RING_WALL[_ring_mask(rows, cols, r, c, mines)]
    if mv1_rule == RuleId.E:
        rays = _build_rays(rows, cols, idx)
        return 1 + sum(_ray_sight(mines, ray) for ray in rays)
    if mv1_rule == RuleId.E_PRIME:
        rays = _build_rays(rows, cols, idx)
        v = _ray_sight(mines, rays[0]) + _ray_sight(mines, rays[1])
        h = _ray_sight(mines, rays[2]) + _ray_sight(mines, rays[3])
        if v > h:
            return (v - h, "V")
        if h > v:
            return (h - v, "H")
        return (0, None)
    raise ValueError(mv1_rule)


def _make_sec_board(
    rows: int,
    cols: int,
    gt: list[int],
    rng: random.Random,
    reveal_prob: float = 0.25,
    is_2i: bool = False,
) -> Board:
    cells: list[list[Cell]] = []
    for r in range(rows):
        row_cells: list[Cell] = []
        for c in range(cols):
            idx = r * cols + c
            if is_2i and idx == CENTER_SEC_IDX:
                st = CellState.SECONDARY_REJECTED
            elif rng.random() < reveal_prob:
                st = CellState.SECONDARY_LOCKED if gt[idx] else CellState.SECONDARY_REJECTED
            else:
                st = CellState.SECONDARY_UNDECIDED
            row_cells.append(Cell(row=r, col=c, state=st))
        cells.append(row_cells)
    return Board(rows=rows, cols=cols, cells=cells)


def _assert_moves_sound(
    tc: unittest.TestCase,
    moves: list,
    gt_mines: list[int],
    cols: int,
    gt_sec: list[int] | None = None,
    sec_cols: int = 0,
    gt_tert: list[int] | None = None,
    tert_cols: int = 0,
    label: str = "",
) -> None:
    for m in moves:
        if m.board_target == "primary":
            idx = m.row * cols + m.col
            if m.action == Action.FLAG:
                tc.assertEqual(gt_mines[idx], 1, f"{label}: false FLAG at ({m.row},{m.col})")
            elif m.action == Action.REVEAL:
                tc.assertEqual(gt_mines[idx], 0, f"{label}: false REVEAL at ({m.row},{m.col})")
        elif m.board_target == "secondary" and gt_sec is not None:
            sidx = m.row * sec_cols + m.col
            if m.action == Action.SECONDARY_LOCK:
                tc.assertEqual(gt_sec[sidx], 1, f"{label}: false SEC_LOCK at ({m.row},{m.col})")
            elif m.action == Action.SECONDARY_REJECT:
                tc.assertEqual(gt_sec[sidx], 0, f"{label}: false SEC_REJECT at ({m.row},{m.col})")
        elif m.board_target == "tertiary" and gt_tert is not None:
            tidx = m.row * tert_cols + m.col
            if m.action == Action.SECONDARY_LOCK:
                tc.assertEqual(gt_tert[tidx], 1, f"{label}: false TERT_LOCK at ({m.row},{m.col})")
            elif m.action == Action.SECONDARY_REJECT:
                tc.assertEqual(gt_tert[tidx], 0, f"{label}: false TERT_REJECT at ({m.row},{m.col})")


class TestCrossover2Plus1Ampersand(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = SolverEngine(default_node_limit=50_000)

    def test_2e_1m_5x10_10_332_failure_report_regression(self) -> None:
        """Exact regression for `[2E][1M][@c]5x10-10-332` from the user's failure report."""
        cells: list[list[Cell]] = []
        for r in range(5):
            row: list[Cell] = []
            for c in range(5):
                col_flag = _checker_colored(r, c)
                if (r, c) in ((0, 0), (1, 0)):
                    cell = Cell(row=r, col=c, state=CellState.CLUE, clue_letter="B", raw_text="B", colored=col_flag)
                elif (r, c) == (4, 0):
                    cell = Cell(row=r, col=c, state=CellState.CLUE, clue_letter="D", raw_text="D", colored=col_flag)
                elif (r, c) == (4, 4):
                    cell = Cell(row=r, col=c, state=CellState.HIDDEN_CLUE, raw_text="?", colored=col_flag)
                else:
                    cell = Cell(row=r, col=c, state=CellState.UNREVEALED, colored=col_flag)
                row.append(cell)
            cells.append(row)
        board = Board(rows=5, cols=5, cells=cells, is_checkerboard=True)

        sec_cells = [
            [
                Cell(
                    row=r,
                    col=c,
                    state=(
                        CellState.SECONDARY_REJECTED
                        if (r, c) == (0, 3)
                        else CellState.SECONDARY_UNDECIDED
                    ),
                )
                for c in range(5)
            ]
            for r in range(5)
        ]
        sec_board = Board(rows=5, cols=5, cells=sec_cells)

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.M, RuleId.R2E],
                has_coloring=True,
                total_mines=10,
                remaining_mines=10,
                remaining_cells=21,
                puzzle_id="[2E][1M][@c]5x10-10-332",
                grid_spec=(5, 10),
            ),
            board=board,
            secondary_board=sec_board,
        )

        moves = self.engine.find_forced_moves(gs)
        got = {(m.board_target, m.action, m.row, m.col) for m in moves}
        self.assertIn(("primary", Action.REVEAL, 2, 0), got)
        self.assertIn(("primary", Action.REVEAL, 2, 1), got)
        self.assertIn(("secondary", Action.SECONDARY_REJECT, 4, 1), got)
        # All 3 must be proven by root propagation (weighted same-letter cancellation + upper bound)
        for m in moves:
            if (m.board_target, m.row, m.col) in (("primary", 2, 0), ("primary", 2, 1), ("secondary", 4, 1)):
                self.assertIn("propagation", m.reason.lower())

    def test_fuzz_2e_and_2ecaret_with_all_mv1_clue_rules(self) -> None:
        """Soundness fuzz across `[2E]` and `[2E^]` paired with every MV1 clue rule."""
        rng = random.Random(20270101)
        mv1_rules = [
            RuleId.K,
            RuleId.X,
            RuleId.X_PRIME,
            RuleId.M,
            RuleId.N,
            RuleId.L,
            RuleId.P,
            RuleId.W_PRIME,
            RuleId.W,
            RuleId.E,
            RuleId.E_PRIME,
        ]
        for mv2_rule in (RuleId.R2E, RuleId.R2E_CARET):
            caret = mv2_rule == RuleId.R2E_CARET
            for mv1_rule in mv1_rules:
                for trial in range(4):
                    n_side = 5
                    total_m = rng.randint(6, 10)
                    gt_mines = [0] * (n_side * n_side)
                    for pos in rng.sample(range(n_side * n_side), total_m):
                        gt_mines[pos] = 1
                    colored = [_checker_colored(r, c) for r in range(n_side) for c in range(n_side)]

                    k = n_side
                    val_offset = 1 if mv1_rule == RuleId.E else 0
                    # Build ground-truth cipher matrix (1-to-1 permutation or 2-regular biregular)
                    gt_sec = [0] * (k * k)
                    digit_to_letters: dict[int, list[int]] = {
                        row_i + val_offset: [] for row_i in range(k)
                    }
                    if not caret:
                        perm = list(range(k))
                        rng.shuffle(perm)
                        for l_col, row_i in enumerate(perm):
                            gt_sec[row_i * k + l_col] = 1
                            digit_to_letters[row_i + val_offset].append(l_col)
                    else:
                        p1 = list(range(k))
                        rng.shuffle(p1)
                        p2 = [(row_i + 1) % k for row_i in p1]
                        for l_col in range(k):
                            for row_i in (p1[l_col], p2[l_col]):
                                gt_sec[row_i * k + l_col] = 1
                                digit_to_letters[row_i + val_offset].append(l_col)

                    cells: list[list[Cell]] = []
                    for r in range(n_side):
                        row_cells: list[Cell] = []
                        for c in range(n_side):
                            idx = r * n_side + c
                            col_flag = colored[idx]
                            if gt_mines[idx] == 1:
                                st = CellState.FLAG if rng.random() < 0.2 else CellState.UNREVEALED
                                row_cells.append(Cell(row=r, col=c, state=st, colored=col_flag))
                                continue
                            if rng.random() < 0.45:
                                row_cells.append(
                                    Cell(row=r, col=c, state=CellState.UNREVEALED, colored=col_flag)
                                )
                                continue
                            val = _compute_mv1_value(n_side, n_side, idx, mv1_rule, gt_mines, colored)
                            if mv1_rule == RuleId.W:
                                assert isinstance(val, tuple)
                                wtoks: list[str] = []
                                for d in val:
                                    if 0 <= d < k and rng.random() < 0.8:
                                        l_col = rng.choice(digit_to_letters[d])
                                        wtoks.append(chr(ord("A") + l_col))
                                    else:
                                        wtoks.append(str(d))
                                wlen = (
                                    tuple(sorted(int(t) for t in wtoks))
                                    if all(t.isdigit() for t in wtoks)
                                    else None
                                )
                                row_cells.append(
                                    Cell(
                                        row=r,
                                        col=c,
                                        state=CellState.CLUE,
                                        wall_lengths=wlen,
                                        wall_tokens=tuple(wtoks),
                                        colored=col_flag,
                                    )
                                )
                            elif mv1_rule == RuleId.E_PRIME:
                                assert isinstance(val, tuple)
                                mag, cdir = val
                                if 0 <= mag < k and rng.random() < 0.8:
                                    l_col = rng.choice(digit_to_letters[mag])
                                    row_cells.append(
                                        Cell(
                                            row=r,
                                            col=c,
                                            state=CellState.CLUE,
                                            clue_letter=chr(ord("A") + l_col),
                                            clue_dir=cdir,
                                            colored=col_flag,
                                        )
                                    )
                                else:
                                    row_cells.append(
                                        Cell(
                                            row=r,
                                            col=c,
                                            state=CellState.CLUE,
                                            clue_value=mag,
                                            clue_dir=cdir,
                                            colored=col_flag,
                                        )
                                    )
                            else:
                                assert isinstance(val, int)
                                if val_offset <= val < val_offset + k and rng.random() < 0.85:
                                    l_col = rng.choice(digit_to_letters[val])
                                    if caret and rng.random() < 0.25:
                                        # Pipe clue: e.g. `val|L` or `d1|d2`
                                        other_ds = [
                                            row_i + val_offset
                                            for row_i in range(k)
                                            if gt_sec[row_i * k + l_col] == 1
                                        ]
                                        if rng.random() < 0.5:
                                            opts = (str(other_ds[0]), chr(ord("A") + l_col))
                                        else:
                                            opts = (str(other_ds[0]), str(other_ds[1]))
                                        row_cells.append(
                                            Cell(
                                                row=r,
                                                col=c,
                                                state=CellState.CLUE,
                                                clue_options=opts,
                                                colored=col_flag,
                                            )
                                        )
                                    else:
                                        row_cells.append(
                                            Cell(
                                                row=r,
                                                col=c,
                                                state=CellState.CLUE,
                                                clue_letter=chr(ord("A") + l_col),
                                                colored=col_flag,
                                            )
                                        )
                                else:
                                    row_cells.append(
                                        Cell(
                                            row=r,
                                            col=c,
                                            state=CellState.CLUE,
                                            clue_value=val,
                                            colored=col_flag,
                                        )
                                    )
                        cells.append(row_cells)

                    board = Board(
                        rows=n_side,
                        cols=n_side,
                        cells=cells,
                        is_checkerboard=(mv1_rule in (RuleId.M, RuleId.N)),
                    )
                    sec_board = _make_sec_board(k, k, gt_sec, rng, reveal_prob=0.25)
                    gs = GameState(
                        status=GameStatus.PLAYING,
                        dialog=DialogInfo(),
                        hud=HudInfo(
                            rules=[mv2_rule, mv1_rule],
                            has_coloring=(mv1_rule in (RuleId.M, RuleId.N)),
                            total_mines=total_m,
                        ),
                        board=board,
                        secondary_board=sec_board,
                    )
                    moves = self.engine.find_forced_moves(gs)
                    _assert_moves_sound(
                        self,
                        moves,
                        gt_mines,
                        n_side,
                        gt_sec=gt_sec,
                        sec_cols=k,
                        label=f"[{mv2_rule.value}][1{mv1_rule.value}] trial={trial}",
                    )

    def test_fuzz_2l_and_2lprime_with_all_mv1_clue_rules(self) -> None:
        """Soundness fuzz across `[2L]` and `[2L']` paired with compatible MV1 clue rules."""
        rng = random.Random(20270102)
        mv1_rules = [
            RuleId.K,
            RuleId.X,
            RuleId.X_PRIME,
            RuleId.M,
            RuleId.N,
            RuleId.L,
            RuleId.P,
            RuleId.W_PRIME,
            RuleId.W,
            RuleId.E,
            RuleId.E_PRIME,
        ]
        for mv2_rule in (RuleId.R2L, RuleId.R2L_PRIME):
            liar_prime = mv2_rule == RuleId.R2L_PRIME
            for mv1_rule in mv1_rules:
                for trial in range(4):
                    n_side = 5
                    # Pick 1 special (liar or non-liar) per row & col; all special cells are SAFE
                    perm = list(range(n_side))
                    rng.shuffle(perm)
                    gt_sec = [0] * (n_side * n_side)
                    special_set: set[int] = set()
                    for r, c in enumerate(perm):
                        gt_sec[r * n_side + c] = 1
                        special_set.add(r * n_side + c)

                    non_special = [i for i in range(n_side * n_side) if i not in special_set]
                    total_m = rng.randint(6, 9)
                    gt_mines = [0] * (n_side * n_side)
                    for pos in rng.sample(non_special, total_m):
                        gt_mines[pos] = 1
                    colored = [_checker_colored(r, c) for r in range(n_side) for c in range(n_side)]

                    cells: list[list[Cell]] = []
                    for r in range(n_side):
                        row_cells: list[Cell] = []
                        for c in range(n_side):
                            idx = r * n_side + c
                            col_flag = colored[idx]
                            if gt_mines[idx] == 1:
                                st = CellState.FLAG if rng.random() < 0.2 else CellState.UNREVEALED
                                row_cells.append(Cell(row=r, col=c, state=st, colored=col_flag))
                                continue
                            if rng.random() < 0.45:
                                row_cells.append(
                                    Cell(row=r, col=c, state=CellState.UNREVEALED, colored=col_flag)
                                )
                                continue
                            is_liar = (idx not in special_set) if liar_prime else (idx in special_set)
                            val = _compute_mv1_value(n_side, n_side, idx, mv1_rule, gt_mines, colored)
                            if mv1_rule == RuleId.W:
                                assert isinstance(val, tuple)
                                wt = list(val)
                                if is_liar:
                                    pos_w = rng.randrange(len(wt))
                                    delta = 1 if wt[pos_w] == 0 else rng.choice([-1, 1])
                                    wt[pos_w] = max(0, wt[pos_w] + delta)
                                row_cells.append(
                                    Cell(
                                        row=r,
                                        col=c,
                                        state=CellState.CLUE,
                                        wall_lengths=tuple(sorted(wt)),
                                        colored=col_flag,
                                    )
                                )
                            elif mv1_rule == RuleId.E_PRIME:
                                assert isinstance(val, tuple)
                                mag, cdir = val
                                signed = mag if cdir == "V" else (-mag if cdir == "H" else 0)
                                if is_liar:
                                    signed += rng.choice([-1, 1])
                                new_dir = "V" if signed > 0 else ("H" if signed < 0 else None)
                                row_cells.append(
                                    Cell(
                                        row=r,
                                        col=c,
                                        state=CellState.CLUE,
                                        clue_value=abs(signed),
                                        clue_dir=new_dir,
                                        colored=col_flag,
                                    )
                                )
                            else:
                                assert isinstance(val, int)
                                disp = val
                                if is_liar:
                                    max_v = (
                                        16
                                        if mv1_rule == RuleId.M
                                        else (
                                            10
                                            if mv1_rule == RuleId.L
                                            else (8 if mv1_rule != RuleId.P else 4)
                                        )
                                    )
                                    if mv1_rule == RuleId.E:
                                        max_v = 2 * n_side - 1
                                    cands = [x for x in (val - 1, val + 1) if 0 <= x <= max_v]
                                    if mv1_rule == RuleId.E:
                                        cands = [x for x in (val - 1, val + 1) if 1 <= x <= max_v]
                                    disp = rng.choice(cands)
                                row_cells.append(
                                    Cell(
                                        row=r,
                                        col=c,
                                        state=CellState.CLUE,
                                        clue_value=disp,
                                        colored=col_flag,
                                    )
                                )
                        cells.append(row_cells)

                    board = Board(
                        rows=n_side,
                        cols=n_side,
                        cells=cells,
                        is_checkerboard=(mv1_rule in (RuleId.M, RuleId.N)),
                    )
                    sec_board = _make_sec_board(n_side, n_side, gt_sec, rng, reveal_prob=0.25)
                    gs = GameState(
                        status=GameStatus.PLAYING,
                        dialog=DialogInfo(),
                        hud=HudInfo(
                            rules=[mv2_rule, mv1_rule],
                            has_coloring=(mv1_rule in (RuleId.M, RuleId.N)),
                            total_mines=total_m,
                        ),
                        board=board,
                        secondary_board=sec_board,
                    )
                    moves = self.engine.find_forced_moves(gs)
                    _assert_moves_sound(
                        self,
                        moves,
                        gt_mines,
                        n_side,
                        gt_sec=gt_sec,
                        sec_cols=n_side,
                        label=f"[{mv2_rule.value}][1{mv1_rule.value}] trial={trial}",
                    )

    def test_fuzz_2i_with_mv1_m_n_l(self) -> None:
        """Soundness fuzz for `[2I]` Incompleteness paired with `[1M]`, `[1N]`, and `[1L]`."""
        rng = random.Random(20270103)
        for mv1_rule in (RuleId.M, RuleId.N, RuleId.L):
            for trial in range(5):
                n_side = 5
                total_m = rng.randint(6, 10)
                gt_mines = [0] * (n_side * n_side)
                for pos in rng.sample(range(n_side * n_side), total_m):
                    gt_mines[pos] = 1
                colored = [_checker_colored(r, c) for r in range(n_side) for c in range(n_side)]
                excl = rng.choice(OUTER_INDICES)
                gt_sec = [0 if i in (CENTER_SEC_IDX, excl) else 1 for i in range(9)]

                cells: list[list[Cell]] = []
                for r in range(n_side):
                    row_cells: list[Cell] = []
                    for c in range(n_side):
                        idx = r * n_side + c
                        col_flag = colored[idx]
                        if gt_mines[idx] == 1:
                            st = CellState.FLAG if rng.random() < 0.2 else CellState.UNREVEALED
                            row_cells.append(Cell(row=r, col=c, state=st, colored=col_flag))
                            continue
                        if rng.random() < 0.4:
                            row_cells.append(
                                Cell(row=r, col=c, state=CellState.UNREVEALED, colored=col_flag)
                            )
                            continue
                        val = _compute_mv1_value(
                            n_side, n_side, idx, mv1_rule, gt_mines, colored, excl_offset=excl
                        )
                        assert isinstance(val, int)
                        row_cells.append(
                            Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_value=val,
                                colored=col_flag,
                            )
                        )
                    cells.append(row_cells)

                board = Board(
                    rows=n_side,
                    cols=n_side,
                    cells=cells,
                    is_checkerboard=(mv1_rule in (RuleId.M, RuleId.N)),
                )
                sec_board = _make_sec_board(3, 3, gt_sec, rng, reveal_prob=0.25, is_2i=True)
                gs = GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[RuleId.R2I, mv1_rule],
                        has_coloring=(mv1_rule in (RuleId.M, RuleId.N)),
                        total_mines=total_m,
                    ),
                    board=board,
                    secondary_board=sec_board,
                )
                moves = self.engine.find_forced_moves(gs)
                _assert_moves_sound(
                    self,
                    moves,
                    gt_mines,
                    n_side,
                    gt_sec=gt_sec,
                    sec_cols=3,
                    label=f"[2I][1{mv1_rule.value}] trial={trial}",
                )

    def test_2e_and_2l_with_mv1_hashtag_and_unsupported_combos(self) -> None:
        """Verify `[2E][1#]` and `[2L][1#]` dispatch cleanly, and invalid combos raise UnsupportedRuleError."""
        # 4x4 [2E][1#] mixing V, M, X', P clues
        n_side = 4
        gt_mines = [
            1, 0, 0, 1,
            0, 1, 0, 0,
            0, 0, 1, 0,
            1, 0, 0, 0,
        ]
        colored = [_checker_colored(r, c) for r in range(n_side) for c in range(n_side)]
        perm = [2, 0, 3, 1]  # A=2, B=0, C=3, D=1
        d2l = {d: chr(ord("A") + l_col) for l_col, d in enumerate(perm)}
        gt_sec = [0] * 16
        for l_col, d in enumerate(perm):
            gt_sec[d * 4 + l_col] = 1

        cell_rule_map = {
            (0, 1): RuleId.M,
            (0, 2): RuleId.V,
            (1, 0): RuleId.X_PRIME,
            (1, 2): RuleId.P,
            (2, 1): RuleId.M,
            (3, 1): RuleId.V,
        }
        cells: list[list[Cell]] = []
        for r in range(n_side):
            row: list[Cell] = []
            for c in range(n_side):
                idx = r * n_side + c
                if (r, c) in cell_rule_map:
                    cr = cell_rule_map[(r, c)]
                    val = _compute_mv1_value(n_side, n_side, idx, cr, gt_mines, colored)
                    assert isinstance(val, int)
                    if val < 4:
                        row.append(
                            Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_letter=d2l[val],
                                cell_rule=cr,
                                cell_rules=(cr,),
                                colored=colored[idx],
                            )
                        )
                    else:
                        row.append(
                            Cell(
                                row=r,
                                col=c,
                                state=CellState.CLUE,
                                clue_value=val,
                                cell_rule=cr,
                                cell_rules=(cr,),
                                colored=colored[idx],
                            )
                        )
                else:
                    row.append(Cell(row=r, col=c, state=CellState.UNREVEALED, colored=colored[idx]))
            cells.append(row)

        board = Board(rows=4, cols=4, cells=cells, is_checkerboard=True)
        sec_board = Board(
            rows=4,
            cols=4,
            cells=[[Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED) for c in range(4)] for r in range(4)],
        )
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E, RuleId.HASH], has_coloring=True, total_mines=5),
            board=board,
            secondary_board=sec_board,
        )
        moves = self.engine.find_forced_moves(gs)
        _assert_moves_sound(self, moves, gt_mines, 4, gt_sec=gt_sec, sec_cols=4, label="[2E][1#]")

        # 4x4 [2L][1#] mixing V, 1M, 1L (including a [2L]-liar 1L cell), and 1P
        gt_sec_2l = [0] * 16
        liar_perm = [1, 3, 0, 2]  # liars at (0,1), (1,3), (2,0), (3,2) — all safe in gt_mines
        for rr, cc in enumerate(liar_perm):
            gt_sec_2l[rr * 4 + cc] = 1
        cell_rule_map_2l = {
            (0, 1): RuleId.L,  # [2L] liar + [1L]: double shift
            (0, 2): RuleId.V,
            (1, 0): RuleId.M,
            (1, 2): RuleId.L,  # [2L] truth + [1L]: single ±1 shift
            (2, 1): RuleId.P,
            (3, 1): RuleId.V,
        }
        cells_2l: list[list[Cell]] = []
        for r in range(n_side):
            row_2l: list[Cell] = []
            for c in range(n_side):
                idx = r * n_side + c
                if (r, c) in cell_rule_map_2l:
                    cr = cell_rule_map_2l[(r, c)]
                    val = _compute_mv1_value(n_side, n_side, idx, cr, gt_mines, colored)
                    assert isinstance(val, int)
                    if gt_sec_2l[idx]:
                        # Double shift on (0,1): +1 on top of [1L]
                        val = val + 1
                    row_2l.append(
                        Cell(
                            row=r,
                            col=c,
                            state=CellState.CLUE,
                            clue_value=val,
                            cell_rule=cr,
                            cell_rules=(cr,),
                            colored=colored[idx],
                        )
                    )
                else:
                    row_2l.append(Cell(row=r, col=c, state=CellState.UNREVEALED, colored=colored[idx]))
            cells_2l.append(row_2l)
        gs_2l_hash = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2L, RuleId.HASH], has_coloring=True, total_mines=5),
            board=Board(rows=4, cols=4, cells=cells_2l, is_checkerboard=True),
            secondary_board=sec_board,
        )
        moves_2l_hash = self.engine.find_forced_moves(gs_2l_hash)
        _assert_moves_sound(
            self, moves_2l_hash, gt_mines, 4, gt_sec=gt_sec_2l, sec_cols=4, label="[2L][1#] with 1L"
        )

        # Unsupported combination: [2I] + [1E] (incompatible 7-of-8 window + eyesight)
        bad_gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2I, RuleId.E], total_mines=5),
            board=board,
            secondary_board=Board(
                rows=3,
                cols=3,
                cells=[[Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED) for c in range(3)] for r in range(3)],
            ),
        )
        with self.assertRaises(UnsupportedRuleError):
            self.engine.find_forced_moves(bad_gs)

    def test_vision_2e_1m_out_of_cipher_digits_and_2e_1w_tokens(self) -> None:
        """Verify cell_classifier reads out-of-cipher `6`/`12` in `[2E][1M]` and `A B` in `[2E][1W]`."""
        bank = get_glyph_bank()
        by_char = {t.char: t for t in bank.board}
        by_let = {t.char: t for t in bank.board_letters}

        def _render_glyph(tmpl, w: int, h: int) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        # Build a 1x4 synthetic 80x80-cell board: 'B', '6', '12', '?'
        cell_sz = 80
        im = Image.new("RGB", (cell_sz * 4 + 2, cell_sz + 2), (0, 0, 0))

        def _paste_gray(g: Image.Image, x0: int, y0: int) -> None:
            gw, gh = g.size
            raw = g.tobytes()
            for yy in range(gh):
                for xx in range(gw):
                    v = raw[yy * gw + xx]
                    if v > 20:
                        im.putpixel((x0 + xx, y0 + yy), (v, v, v))

        # Cell 0: 'B'
        _paste_gray(_render_glyph(by_let["B"], 28, 42), 26, 19)
        # Cell 1: '6' (digit >= max_letters=5!)
        _paste_gray(_render_glyph(by_char["6"], 28, 42), cell_sz + 26, 19)
        # Cell 2: '12' (two-digit out-of-cipher value)
        _paste_gray(_render_glyph(by_char["1"], 18, 36), cell_sz * 2 + 18, 22)
        _paste_gray(_render_glyph(by_char["2"], 22, 36), cell_sz * 2 + 40, 22)
        # Cell 3: 'A B' (for [2E][1W])
        _paste_gray(_render_glyph(by_let["A"], 20, 32), cell_sz * 3 + 14, 24)
        _paste_gray(_render_glyph(by_let["B"], 20, 32), cell_sz * 3 + 46, 24)

        geom = GridGeometry(
            rows=1,
            cols=4,
            x_lines=[1, 1 + cell_sz, 1 + 2 * cell_sz, 1 + 3 * cell_sz, 1 + 4 * cell_sz],
            y_lines=[1, 1 + cell_sz],
        )

        # Classify cells 0..2 under [2E][1M] with max_letters=5
        b_em = classify_board(im, geom, has_coloring=True, rules=[RuleId.R2E, RuleId.M], max_letters=5)
        self.assertEqual(b_em.cell(0, 0).clue_letter, "B")
        self.assertEqual(b_em.cell(0, 1).clue_value, 6)
        self.assertEqual(b_em.cell(0, 2).clue_value, 12)

        # Classify cell 3 under [2E][1W] with max_letters=5
        b_ew = classify_board(im, geom, has_coloring=False, rules=[RuleId.R2E, RuleId.W], max_letters=5)
        self.assertEqual(b_ew.cell(0, 0).wall_tokens, ("B",))
        self.assertEqual(b_ew.cell(0, 1).wall_tokens, ("6",))
        self.assertEqual(b_ew.cell(0, 1).wall_lengths, (6,))
        self.assertEqual(b_ew.cell(0, 3).wall_tokens, ("A", "B"))
        self.assertIsNone(b_ew.cell(0, 3).wall_lengths)

    def test_vision_mixed_1_2_hash_subscripts_and_compact_cells(self) -> None:
        """Verify `[1#][2#]` cell classification across all MV1/MV2 subscripts including 45px flush `2M`."""
        bank = get_glyph_bank()
        board_map = {t.char: t for t in bank.board}
        let_map = {t.char: t for t in bank.board_letters}
        sub_map = {t.char: t for t in bank.hash_subscripts}

        def _render(tmpl, w: int, h: int) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def _sub_tmpl(ch: str):
            if ch in sub_map:
                return sub_map[ch]
            if ch in let_map:
                return let_map[ch]
            return board_map[ch]

        # Test all 13 tooltip rules from `[1#][2#]` + primes across both 45px (compact 1024x584) and 80px cells
        specs: list[tuple[str, str, RuleId, int | tuple[int, int] | tuple[int, ...]]] = [
            ("1", "V", RuleId.V, 1),
            ("1", "2M", RuleId.R2M, 1),
            ("3", "1M", RuleId.M, 3),
            ("2", "1L", RuleId.L, 2),
            ("1 2", "1W", RuleId.W, (1, 2)),
            ("1", "1N", RuleId.N, 1),
            ("4", "1X", RuleId.X, 4),
            ("2", "1P", RuleId.P, 2),
            ("5", "1E", RuleId.E, 5),
            ("12", "2X", RuleId.R2X, (1, 2)),
            ("3", "2D", RuleId.R2D, 3),
            ("10", "2A", RuleId.R2A, 10),
            ("2", "2P", RuleId.R2P, 4),
            ("2", "1X'", RuleId.X_PRIME, 2),
            ("2", "2D'", RuleId.R2D_PRIME, 2),
        ]

        for cell_sz in (45, 80):
            with self.subTest(cell_sz=cell_sz):
                ncols = len(specs)
                im = Image.new("RGB", (cell_sz * ncols + 2, cell_sz + 2), (0, 0, 0))
                # Draw 1px white grid lines (just like MV2 at 1024x584)
                for gx in range(ncols + 1):
                    x_line = 1 + gx * cell_sz
                    for yy in range(1, cell_sz + 2):
                        im.putpixel((x_line, yy), (255, 255, 255))
                for gy in (1, 1 + cell_sz):
                    for xx in range(1, cell_sz * ncols + 2):
                        im.putpixel((xx, gy), (255, 255, 255))

                def _paste(g: Image.Image, x0: int, y0: int) -> None:
                    gw, gh = g.size
                    raw = g.tobytes()
                    for yy in range(gh):
                        for xx in range(gw):
                            v = raw[yy * gw + xx]
                            if v > 20:
                                im.putpixel((x0 + xx, y0 + yy), (v, v, v))

                for ci, (main_txt, sub_txt, _exp_rule, _exp_val) in enumerate(specs):
                    ox = 1 + ci * cell_sz
                    oy = 1
                    # Checkerboard coloring on even columns
                    bg = 76 if (ci % 2 == 0) else 0
                    if bg:
                        for yy in range(oy + 1, oy + cell_sz):
                            for xx in range(ox + 1, ox + cell_sz):
                                im.putpixel((xx, yy), (bg, bg, bg))

                    # Draw main clue centered in upper ~70% of cell
                    mh = max(18, int(cell_sz * 0.48))
                    mw_single = max(8, int(cell_sz * 0.24))
                    my0 = oy + max(4, int(cell_sz * 0.14))
                    if " " in main_txt:
                        parts = main_txt.split(" ")
                        dw = max(7, int(cell_sz * 0.18))
                        dh = max(14, int(cell_sz * 0.36))
                        gap = max(4, int(cell_sz * 0.14))
                        tot_w = len(parts) * dw + (len(parts) - 1) * gap
                        mx = ox + (cell_sz - tot_w) // 2
                        for p in parts:
                            _paste(_render(board_map[p], dw, dh), mx, my0)
                            mx += dw + gap
                    elif len(main_txt) == 2:
                        dw = max(8, int(cell_sz * 0.21))
                        dh = max(16, int(cell_sz * 0.42))
                        gap = max(3, int(cell_sz * 0.08))
                        tot_w = 2 * dw + gap
                        mx = ox + (cell_sz - tot_w) // 2
                        for ch in main_txt:
                            _paste(_render(board_map[ch], dw, dh), mx, my0)
                            mx += dw + gap
                    else:
                        ch = main_txt
                        dw = max(8, int(cell_sz * (0.18 if ch == "1" else 0.25)))
                        _paste(_render(board_map[ch], dw, mh), ox + (cell_sz - dw) // 2, my0)

                    # Draw subscript flush against bottom-right border (1px gap at 45px, 2px at 80px)
                    sh = max(9, int(cell_sz * 0.22))
                    margin = 1 if cell_sz <= 50 else 2
                    has_prime = sub_txt.endswith("'")
                    base_sub = sub_txt[:-1] if has_prime else sub_txt
                    glyph_specs: list[tuple[str, int, int]] = []
                    for ch in base_sub:
                        gw = max(5, int(sh * (0.62 if ch == "1" else (1.05 if ch in ("M", "W") else 0.85))))
                        glyph_specs.append((ch, gw, sh))
                    prime_w = max(2, int(sh * 0.28)) if has_prime else 0
                    sgap = max(1, int(sh * 0.14))
                    total_sw = (
                        sum(g[1] for g in glyph_specs)
                        + max(0, len(glyph_specs) - 1) * sgap
                        + (sgap + prime_w if has_prime else 0)
                    )
                    sx = ox + cell_sz - margin - total_sw
                    sy = oy + cell_sz - margin - sh
                    for ch, gw, gh in glyph_specs:
                        _paste(_render(_sub_tmpl(ch), gw, gh), sx, sy)
                        sx += gw + sgap
                    if has_prime:
                        for yy in range(sy, sy + max(3, int(sh * 0.42))):
                            for xx in range(sx, sx + prime_w):
                                im.putpixel((xx, yy), (240, 240, 240))

                geom = GridGeometry(
                    rows=1,
                    cols=ncols,
                    x_lines=[1 + ci * cell_sz for ci in range(ncols + 1)],
                    y_lines=[1, 1 + cell_sz],
                )
                board = classify_board(
                    im,
                    geom,
                    has_coloring=True,
                    rules=[RuleId.HASH, RuleId.R2HASH],
                )
                for ci, (_m, sub_txt, exp_rule, exp_val) in enumerate(specs):
                    cell = board.cell(0, ci)
                    self.assertEqual(
                        cell.state,
                        CellState.CLUE,
                        f"cell_sz={cell_sz} col={ci} sub={sub_txt} raw={cell.raw_text!r}",
                    )
                    self.assertEqual(
                        cell.cell_rule,
                        exp_rule,
                        f"cell_sz={cell_sz} col={ci} sub={sub_txt} raw={cell.raw_text!r}",
                    )
                    if exp_rule == RuleId.R2X:
                        self.assertEqual(cell.clue_pair, exp_val)
                    elif exp_rule == RuleId.W:
                        self.assertEqual(cell.wall_lengths, exp_val)
                    elif exp_rule == RuleId.R2P:
                        self.assertEqual(cell.product_sq, exp_val)
                    else:
                        self.assertEqual(cell.clue_value, exp_val)

    def test_solver_mixed_1_2_hash_exact_user_board_and_combinations(self) -> None:
        """Verify `[1#][2#]` solving on the user's `5x5-10-208` board, mixed MV1+MV2 clues, and `[2E][1#][2#]`."""
        # 1. Exact initial board from user report `[1#][2#][@c]5x5-10-208`:
        #    (3,4) = 1_V, (4,4) = 1_2M -> {(3,3),(4,3)} has exactly 1 mine -> (2,3) and (2,4) are SAFE.
        cells_u: list[list[Cell]] = []
        for r in range(5):
            row: list[Cell] = []
            for c in range(5):
                colored = (r + c) % 2 == 1
                if (r, c) in {(0, 1), (0, 3), (4, 0)}:
                    row.append(Cell(row=r, col=c, state=CellState.HIDDEN_CLUE, raw_text="?", colored=colored))
                elif (r, c) == (3, 4):
                    row.append(
                        Cell(
                            row=r,
                            col=c,
                            state=CellState.CLUE,
                            clue_value=1,
                            cell_rule=RuleId.V,
                            cell_rules=(RuleId.V,),
                            raw_text="1_V",
                            colored=colored,
                        )
                    )
                elif (r, c) == (4, 4):
                    row.append(
                        Cell(
                            row=r,
                            col=c,
                            state=CellState.CLUE,
                            clue_value=1,
                            cell_rule=RuleId.R2M,
                            cell_rules=(RuleId.R2M,),
                            raw_text="1_2M",
                            colored=colored,
                        )
                    )
                else:
                    row.append(Cell(row=r, col=c, state=CellState.UNREVEALED, colored=colored))
            cells_u.append(row)
        gs_u = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.HASH, RuleId.R2HASH],
                has_coloring=True,
                total_mines=10,
                remaining_mines=10,
                remaining_cells=20,
                puzzle_id="[1#][2#][@c]5x5-10-208",
            ),
            board=Board(rows=5, cols=5, cells=cells_u, is_checkerboard=True),
        )
        moves_u = self.engine.find_forced_moves(gs_u)
        self.assertEqual(
            {(m.row, m.col, m.action) for m in moves_u},
            {(2, 3, Action.REVEAL), (2, 4, Action.REVEAL)},
        )

        # 2. Mixed MV1 + MV2 `[1#][2#]` 4x4 board combining V, 1M, 1W, 1X, 1P, 1E, 2D, 2M, 2X, 2A
        rows, cols = 4, 4
        mine_coords = {(0, 0), (0, 2), (1, 1), (2, 3), (3, 0)}
        gt_mines = [1 if (r, c) in mine_coords else 0 for r in range(rows) for c in range(cols)]
        colored = [_checker_colored(r, c) for r in range(rows) for c in range(cols)]
        rule_assign: dict[tuple[int, int], RuleId] = {
            (0, 1): RuleId.V,
            (0, 3): RuleId.R2M,
            (1, 0): RuleId.M,
            (1, 2): RuleId.R2D,
            (1, 3): RuleId.X,
            (2, 0): RuleId.W,
            (2, 1): RuleId.P,
            (2, 2): RuleId.R2X,
            (3, 1): RuleId.E,
            (3, 2): RuleId.R2A,
        }
        cells_m: list[list[Cell]] = []
        for r in range(rows):
            row_c: list[Cell] = []
            for c in range(cols):
                idx = r * cols + c
                rid = rule_assign.get((r, c))
                if rid is None:
                    row_c.append(Cell(row=r, col=c, state=CellState.UNREVEALED, colored=colored[idx]))
                    continue
                if rid in (RuleId.V, RuleId.M, RuleId.X, RuleId.P, RuleId.E):
                    val = int(_compute_mv1_value(rows, cols, idx, rid, gt_mines, colored))
                    row_c.append(Cell(row=r, col=c, state=CellState.CLUE, clue_value=val, cell_rule=rid, cell_rules=(rid,), colored=colored[idx]))
                elif rid == RuleId.W:
                    wlen = _compute_mv1_value(rows, cols, idx, rid, gt_mines, colored)
                    assert isinstance(wlen, tuple)
                    row_c.append(Cell(row=r, col=c, state=CellState.CLUE, wall_lengths=wlen, cell_rule=rid, cell_rules=(rid,), colored=colored[idx]))
                elif rid == RuleId.R2M:
                    val = int(_compute_mv1_value(rows, cols, idx, RuleId.V, gt_mines, colored)) % 3
                    row_c.append(Cell(row=r, col=c, state=CellState.CLUE, clue_value=val, cell_rule=rid, cell_rules=(rid,), colored=colored[idx]))
                elif rid == RuleId.R2D:
                    cr = r - 1
                    val = sum(
                        gt_mines[rr * cols + cc]
                        for rr in range(cr - 1, cr + 2)
                        for cc in range(c - 1, c + 2)
                        if 0 <= rr < rows and 0 <= cc < cols
                    )
                    row_c.append(Cell(row=r, col=c, state=CellState.CLUE, clue_value=val, cell_rule=rid, cell_rules=(rid,), colored=colored[idx]))
                elif rid == RuleId.R2X:
                    # MV2 [2X]: unordered (colored, uncolored) mine counts in 3x3 neighborhood
                    scope = _mv1_scope(rows, cols, idx, None)
                    cm = sum(1 for nb in scope if gt_mines[nb] and colored[nb])
                    um = sum(1 for nb in scope if gt_mines[nb] and not colored[nb])
                    pair = (min(cm, um), max(cm, um))
                    row_c.append(Cell(row=r, col=c, state=CellState.CLUE, clue_pair=pair, cell_rule=rid, cell_rules=(rid,), colored=colored[idx]))
                elif rid == RuleId.R2A:
                    # MV2 [2A] Area: sum of sizes of distinct 4-connected mine components adjacent orthogonally
                    seen_m: set[tuple[int, int]] = set()
                    q = [
                        (r + dr, c + dc)
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                        if 0 <= r + dr < rows and 0 <= c + dc < cols and gt_mines[(r + dr) * cols + (c + dc)]
                    ]
                    seen_m.update(q)
                    while q:
                        qr, qc = q.pop()
                        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            nr, nc = qr + dr, qc + dc
                            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in seen_m and gt_mines[nr * cols + nc]:
                                seen_m.add((nr, nc))
                                q.append((nr, nc))
                    row_c.append(Cell(row=r, col=c, state=CellState.CLUE, clue_value=len(seen_m), cell_rule=rid, cell_rules=(rid,), colored=colored[idx]))
            cells_m.append(row_c)

        gs_m = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.HASH, RuleId.R2HASH], has_coloring=True, total_mines=sum(gt_mines)),
            board=Board(rows=rows, cols=cols, cells=cells_m, is_checkerboard=True),
        )
        moves_m = self.engine.find_forced_moves(gs_m)
        self.assertTrue(len(moves_m) >= 1)
        _assert_moves_sound(self, moves_m, gt_mines, cols, label="[1#][2#] mixed")

        # 3. Cross-game linear clue merging: `[V]` + `[1X]` + `[2D]` merge into one `LinearMaskClueConstraint`
        from mv_solver.solver.rules import build_constraints
        from mv_solver.solver.rules.mv1_neighborhood_clues import LinearMaskClueConstraint

        cons_list = build_constraints(gs_m)
        self.assertTrue(
            any(isinstance(c, LinearMaskClueConstraint) for c in cons_list),
            f"Expected merged LinearMaskClueConstraint for V+1X+2D, got {[type(c).__name__ for c in cons_list]}",
        )

        # 4. `[2E][1#][2#]` combines MV2 secondary cipher with both MV1 and MV2 per-cell clues
        gt_perm = [2, 0, 3, 1]  # A->2, B->0, C->3, D->1
        val_to_let = {v: chr(ord("A") + li) for li, v in enumerate(gt_perm)}
        gt_sec = [1 if gt_perm[c] == r else 0 for r in range(4) for c in range(4)]
        e_rules: dict[tuple[int, int], RuleId] = {
            (0, 1): RuleId.V,
            (1, 2): RuleId.R2D,
            (1, 3): RuleId.X,
            (2, 1): RuleId.P,
            (0, 3): RuleId.R2M,
        }
        cells_e: list[list[Cell]] = []
        for r in range(rows):
            row_e: list[Cell] = []
            for c in range(cols):
                idx = r * cols + c
                rid = e_rules.get((r, c))
                if rid is None:
                    row_e.append(Cell(row=r, col=c, state=CellState.UNREVEALED, colored=colored[idx]))
                    continue
                if rid in (RuleId.V, RuleId.X, RuleId.P):
                    val = int(_compute_mv1_value(rows, cols, idx, rid, gt_mines, colored))
                elif rid == RuleId.R2D:
                    cr = r - 1
                    val = sum(
                        gt_mines[rr * cols + cc]
                        for rr in range(cr - 1, cr + 2)
                        for cc in range(c - 1, c + 2)
                        if 0 <= rr < rows and 0 <= cc < cols
                    )
                else:  # R2M
                    val = int(_compute_mv1_value(rows, cols, idx, RuleId.V, gt_mines, colored)) % 3
                if val in val_to_let:
                    row_e.append(
                        Cell(row=r, col=c, state=CellState.CLUE, clue_letter=val_to_let[val], cell_rule=rid, cell_rules=(rid,), colored=colored[idx])
                    )
                else:
                    row_e.append(
                        Cell(row=r, col=c, state=CellState.CLUE, clue_value=val, cell_rule=rid, cell_rules=(rid,), colored=colored[idx])
                    )
            cells_e.append(row_e)

        sec_b = Board(
            rows=4,
            cols=4,
            cells=[[Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED) for c in range(4)] for r in range(4)],
        )
        gs_em = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E, RuleId.HASH, RuleId.R2HASH], has_coloring=True, total_mines=sum(gt_mines)),
            board=Board(rows=rows, cols=cols, cells=cells_e, is_checkerboard=True),
            secondary_board=sec_b,
        )
        moves_em = self.engine.find_forced_moves(gs_em)
        _assert_moves_sound(self, moves_em, gt_mines, cols, gt_sec=gt_sec, sec_cols=4, label="[2E][1#][2#]")

    def test_2l_1l_user_board_191_and_double_shift_semantics(self) -> None:
        """Exact regression for `[2L][1#][2#][@c]6x12-14-191` and `[2L]`/`[2L']` + `[1L]` double-shift rules."""
        # 1. Exact board from user failure report `[2L][1#][2#][@c]6x12-14-191`:
        #    (0,2)=? (sec X), (0,5)=0_V, (1,3)=2_2M, (2,3)=4_1M, (2,4)=5_1L,
        #    (3,0)=2√2_2P (psq=8), (3,3)=3_V, (3,4)=4_V, (5,3)=4_V.
        #    (2,4) has only 4 unknown neighbors and (0,5)=0_V caps {(1,4),(1,5)} <= 1,
        #    so actual(2,4) <= 3 -> (2,4) MUST be a [2L] liar with actual=3 (5 - 2 = 3),
        #    forcing (2,5)=MINE, (3,5)=MINE, (0,5)=liar, (0,4)=SAFE, and (2,4)=liar!
        cells: list[list[Cell]] = []
        clue_specs: dict[tuple[int, int], Cell] = {
            (0, 2): Cell(row=0, col=2, state=CellState.HIDDEN_CLUE, raw_text="?", colored=_checker_colored(0, 2)),
            (0, 5): Cell(row=0, col=5, state=CellState.CLUE, clue_value=0, cell_rule=RuleId.V, cell_rules=(RuleId.V,), raw_text="0?_V", colored=_checker_colored(0, 5)),
            (1, 3): Cell(row=1, col=3, state=CellState.CLUE, clue_value=2, cell_rule=RuleId.R2M, cell_rules=(RuleId.R2M,), raw_text="2?_2M", colored=_checker_colored(1, 3)),
            (2, 3): Cell(row=2, col=3, state=CellState.CLUE, clue_value=4, cell_rule=RuleId.M, cell_rules=(RuleId.M,), raw_text="4?_M", colored=_checker_colored(2, 3)),
            (2, 4): Cell(row=2, col=4, state=CellState.CLUE, clue_value=5, cell_rule=RuleId.L, cell_rules=(RuleId.L,), raw_text="5?_L", colored=_checker_colored(2, 4)),
            (3, 0): Cell(row=3, col=0, state=CellState.CLUE, product_sq=8, cell_rule=RuleId.R2P, cell_rules=(RuleId.R2P,), raw_text="2√2?_2P", colored=_checker_colored(3, 0)),
            (3, 3): Cell(row=3, col=3, state=CellState.CLUE, clue_value=3, cell_rule=RuleId.V, cell_rules=(RuleId.V,), raw_text="3?_V", colored=_checker_colored(3, 3)),
            (3, 4): Cell(row=3, col=4, state=CellState.CLUE, clue_value=4, cell_rule=RuleId.V, cell_rules=(RuleId.V,), raw_text="4?_V", colored=_checker_colored(3, 4)),
            (5, 3): Cell(row=5, col=3, state=CellState.CLUE, clue_value=4, cell_rule=RuleId.V, cell_rules=(RuleId.V,), raw_text="4?_V", colored=_checker_colored(5, 3)),
        }
        for r in range(6):
            row_c: list[Cell] = []
            for c in range(6):
                row_c.append(
                    clue_specs.get(
                        (r, c),
                        Cell(row=r, col=c, state=CellState.UNREVEALED, colored=_checker_colored(r, c)),
                    )
                )
            cells.append(row_c)
        sec_cells = [
            [
                Cell(
                    row=r,
                    col=c,
                    state=(
                        CellState.SECONDARY_REJECTED
                        if (r, c) == (0, 2)
                        else CellState.SECONDARY_UNDECIDED
                    ),
                )
                for c in range(6)
            ]
            for r in range(6)
        ]
        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                rules=[RuleId.R2L, RuleId.R2HASH, RuleId.HASH],
                has_coloring=True,
                total_mines=14,
                remaining_mines=14,
                remaining_cells=27,
                puzzle_id="[2L][1#][2#][@c]6x12-14-191",
                grid_spec=(6, 12),
            ),
            board=Board(rows=6, cols=6, cells=cells, is_checkerboard=True),
            secondary_board=Board(rows=6, cols=6, cells=sec_cells),
        )
        moves = self.engine.find_forced_moves(gs)
        got = {(m.board_target, m.action, m.row, m.col) for m in moves}
        self.assertIn(("primary", Action.REVEAL, 0, 4), got)
        self.assertIn(("primary", Action.FLAG, 2, 5), got)
        self.assertIn(("primary", Action.FLAG, 3, 5), got)
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 0, 5), got)
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 2, 4), got)
        self.assertIn(("secondary", Action.SECONDARY_REJECT, 3, 0), got)

        # 2. Verify double-shift cancellation (actual == target when [2L] liar + [1L])
        #    and parity forcing when u == 1:
        #    3x3 board with 2 mines at (0,1) and (2,0); liar bijection at (0,0), (1,2), (2,1).
        #    Cell (0,0) has actual=1 mine ((0,1)), [1L] shifts +1 -> 2, [2L] liar shifts -1 -> 1 (== actual!).
        #    Cell (1,1) is [2L] truth with actual=2 mines, [1L] shifts +1 -> 3.
        gt_m3 = [
            0, 1, 0,
            0, 0, 0,
            1, 0, 0,
        ]
        gt_s3 = [
            1, 0, 0,
            0, 0, 1,
            0, 1, 0,
        ]
        b3_cells = [
            [
                Cell(row=0, col=0, state=CellState.CLUE, clue_value=1),
                Cell(row=0, col=1, state=CellState.UNREVEALED),
                Cell(row=0, col=2, state=CellState.CLUE, clue_value=0),  # actual=1, truth 1L -> 0
            ],
            [
                Cell(row=1, col=0, state=CellState.CLUE, clue_value=3),  # actual=2, truth 1L -> 3
                Cell(row=1, col=1, state=CellState.CLUE, clue_value=3),  # actual=2, truth 1L -> 3
                Cell(row=1, col=2, state=CellState.CLUE, clue_value=1),  # actual=1, liar 1L -> 1 (cancel)
            ],
            [
                Cell(row=2, col=0, state=CellState.UNREVEALED),
                Cell(row=2, col=1, state=CellState.CLUE, clue_value=3),  # actual=1, liar 1L -> 3 (+2)
                Cell(row=2, col=2, state=CellState.CLUE, clue_value=1),  # actual=0, truth 1L -> 1
            ],
        ]
        sec3 = Board(
            rows=3,
            cols=3,
            cells=[[Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED) for c in range(3)] for r in range(3)],
        )
        gs3 = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2L, RuleId.L], total_mines=2),
            board=Board(rows=3, cols=3, cells=b3_cells),
            secondary_board=sec3,
        )
        moves3 = self.engine.find_forced_moves(gs3)
        _assert_moves_sound(self, moves3, gt_m3, 3, gt_sec=gt_s3, sec_cols=3, label="[2L][1L] double-shift")
        got3 = {(m.board_target, m.action, m.row, m.col) for m in moves3}
        self.assertIn(("primary", Action.FLAG, 0, 1), got3)
        self.assertIn(("primary", Action.FLAG, 2, 0), got3)
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 0, 0), got3)
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 1, 2), got3)
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 2, 1), got3)

    def test_2e_1e_5x10_10_590_regression_and_ray_gap_propagation(self) -> None:
        """Regression for `[2E][1E]5x10-10-590`: 1-based cipher rows (`A=1..E=5`) and ray-gap forcing."""
        cells = [[Cell(row=r, col=c, state=CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        cells[1][3] = Cell(row=1, col=3, state=CellState.CLUE, clue_letter="B")
        cells[1][4] = Cell(row=1, col=4, state=CellState.CLUE, clue_letter="D")
        cells[2][0] = Cell(row=2, col=0, state=CellState.HIDDEN_CLUE)
        cells[2][2] = Cell(row=2, col=2, state=CellState.CLUE, clue_letter="E")
        cells[3][2] = Cell(row=3, col=2, state=CellState.CLUE, clue_letter="D")
        cells[3][3] = Cell(row=3, col=3, state=CellState.CLUE, clue_letter="D")
        cells[3][4] = Cell(row=3, col=4, state=CellState.HIDDEN_CLUE)
        cells[4][3] = Cell(row=4, col=3, state=CellState.HIDDEN_CLUE)

        for offset_val in (None, 1):
            sec = Board(
                rows=5,
                cols=5,
                cells=[
                    [Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED) for c in range(5)]
                    for r in range(5)
                ],
                cipher_row_offset=offset_val,
            )
            gs = GameState(
                status=GameStatus.PLAYING,
                dialog=DialogInfo(),
                hud=HudInfo(
                    rules=[RuleId.E, RuleId.R2E],
                    total_mines=10,
                    remaining_mines=10,
                    remaining_cells=17,
                    puzzle_id="[2E][1E]5x10-10-590",
                ),
                board=Board(rows=5, cols=5, cells=cells),
                secondary_board=sec,
            )
            moves = self.engine.find_forced_moves(gs, find_all=True)
            got = {(m.board_target, m.action, m.row, m.col) for m in moves}

            # Exact ground-truth forced primary moves (and (0, 3) must NOT be clicked!)
            self.assertEqual(
                {(a, r, c) for tgt, a, r, c in got if tgt == "primary"},
                {
                    (Action.REVEAL, 2, 4),
                    (Action.FLAG, 1, 2),
                    (Action.FLAG, 2, 3),
                    (Action.FLAG, 4, 2),
                },
            )
            # Exact ground-truth forced secondary moves (D in {4,5} -> rows 0,1,2 rejected; no locks yet)
            self.assertEqual(
                {(a, r, c) for tgt, a, r, c in got if tgt == "secondary"},
                {
                    (Action.SECONDARY_REJECT, 0, 1),
                    (Action.SECONDARY_REJECT, 0, 3),
                    (Action.SECONDARY_REJECT, 0, 4),
                    (Action.SECONDARY_REJECT, 1, 3),
                    (Action.SECONDARY_REJECT, 2, 3),
                    (Action.SECONDARY_REJECT, 2, 4),
                    (Action.SECONDARY_REJECT, 3, 1),
                    (Action.SECONDARY_REJECT, 4, 1),
                    (Action.SECONDARY_REJECT, 4, 4),
                },
            )
            # D at (3,3) must force (2,3)=MINE and D != 1,2,3 purely by unit propagation (0 DFS nodes)
            by_key = {(m.board_target, m.action, m.row, m.col): m.reason for m in moves}
            self.assertEqual(
                by_key[("primary", Action.FLAG, 2, 3)], "Unit/structural propagation"
            )
            for row_i in (0, 1, 2):
                self.assertEqual(
                    by_key[("secondary", Action.SECONDARY_REJECT, row_i, 3)],
                    "Unit/bijection propagation",
                )

        # `[2E^][1E]` pipe clue `5|D` locks row 4 (value 5 with val_offset=1) cleanly
        caret_cells = [[Cell(row=r, col=c, state=CellState.UNREVEALED) for c in range(5)] for r in range(5)]
        caret_cells[3][3] = Cell(row=3, col=3, state=CellState.CLUE, clue_options=("5", "D"))
        caret_cells[3][2] = Cell(row=3, col=2, state=CellState.HIDDEN_CLUE)
        caret_cells[3][4] = Cell(row=3, col=4, state=CellState.HIDDEN_CLUE)
        caret_cells[4][3] = Cell(row=4, col=3, state=CellState.HIDDEN_CLUE)
        caret_cells[1][3] = Cell(row=1, col=3, state=CellState.HIDDEN_CLUE)
        caret_sec = Board(
            rows=5,
            cols=5,
            cells=[
                [Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED) for c in range(5)]
                for r in range(5)
            ],
        )
        gs_caret = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.E, RuleId.R2E_CARET], total_mines=10),
            board=Board(rows=5, cols=5, cells=caret_cells),
            secondary_board=caret_sec,
        )
        caret_moves = self.engine.find_forced_moves(gs_caret, find_all=True)
        caret_got = {(m.board_target, m.action, m.row, m.col) for m in caret_moves}
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 4, 3), caret_got)
        self.assertIn(("primary", Action.FLAG, 2, 3), caret_got)

        # Mixed `[2E][1#]` containing both `[V]` (can be 0) and `[1E]` keeps 0-based rows by default
        hash_cells = [[Cell(row=r, col=c, state=CellState.UNREVEALED) for c in range(4)] for r in range(4)]
        # Mines at (0,0), (1,0), (2,0), (3,0), (3,1) -> 5 mines
        # (0,3) Vanilla = 0 -> A=0 (row 0); (1,2) Eyesight sees (1,2),(1,1),(1,3),(0,2),(2,2),(3,2) wait:
        # Put mines at (0,1),(1,0),(2,1),(2,2),(2,3) -> (0,3) V=0 (A=0), (0,2) 1E sees (0,2),(0,3),(1,2) = 3 (D=3)
        hash_cells[0][3] = Cell(row=0, col=3, state=CellState.CLUE, clue_letter="A", cell_rule=RuleId.V, cell_rules=(RuleId.V,))
        hash_cells[0][2] = Cell(row=0, col=2, state=CellState.CLUE, clue_letter="D", cell_rule=RuleId.E, cell_rules=(RuleId.E,))
        hash_sec = Board(
            rows=4,
            cols=4,
            cells=[
                [
                    Cell(
                        row=r,
                        col=c,
                        state=(
                            CellState.SECONDARY_LOCKED
                            if (r, c) in {(0, 0), (3, 3)}
                            else CellState.SECONDARY_UNDECIDED
                        ),
                    )
                    for c in range(4)
                ]
                for r in range(4)
            ],
        )
        gs_hash = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(rules=[RuleId.R2E, RuleId.HASH], total_mines=5),
            board=Board(rows=4, cols=4, cells=hash_cells),
            secondary_board=hash_sec,
        )
        hash_moves = self.engine.find_forced_moves(gs_hash, find_all=True)
        hash_got = {(m.board_target, m.action, m.row, m.col) for m in hash_moves}
        # A=0 at (0,3) forces (1,2) and (1,3) SAFE; D=3 at (0,2) already sees (0,2),(0,3),(1,2)=3 -> (0,1) & (2,2) MINE!
        self.assertIn(("primary", Action.REVEAL, 1, 2), hash_got)
        self.assertIn(("primary", Action.FLAG, 0, 1), hash_got)
        self.assertIn(("primary", Action.FLAG, 2, 2), hash_got)

    def test_vision_mixed_1_2_hash_unannotated_multi_row_wall_clues(self) -> None:
        """Regression for [1#][2#][@c]8x8-26-589: unannotated 3- and 4-segment [1W] clues."""
        from PIL import Image, ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        board_map = {t.char: t for t in bank.board}
        letter_map = {t.char: t for t in bank.board_letters}
        sub_map = {t.char: t for t in bank.hash_subscripts}

        def _sub_tmpl(ch: str):
            if ch in sub_map:
                return sub_map[ch]
            if ch in letter_map:
                return letter_map[ch]
            return board_map[ch]

        def _render(tmpl, w: int, h: int, scale: float = 1.0) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255 * scale)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def _paste(im: Image.Image, src: Image.Image, gx: int, gy: int) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        cur = im.getpixel((gx + px, gy + py))[0]
                        nv = max(cur, v)
                        im.putpixel((gx + px, gy + py), (nv, nv, nv))

        # Test both compact 45px cells (exact 8x8 screenshot scale) and large 96px cells.
        for cell_sz in (45, 96):
            with self.subTest(cell_sz=cell_sz):
                # Columns:
                # 0: unannotated `1 1 / 2` (bright, gray bg - matches (1,6) in [1#][2#][@c]8x8-26-589)
                # 1: unannotated `1 1 / 1` (bright, black bg)
                # 2: unannotated `1 1 / 3` (dimmed, gray bg)
                # 3: unannotated `1 2 / 2` (bright, black bg)
                # 4: unannotated `1 1 / 1 1` (bright, gray bg)
                # 5: control annotated `1 2_1W` (must remain 2-segment Wall (1, 2))
                # 6: control annotated `11_2A` (must remain Area 11, NOT unannotated Wall)
                # 7: control annotated `12_2X` (must remain Cross (1, 2), NOT unannotated Wall)
                # 8: control `?` hidden clue
                ncols = 9
                im = Image.new("RGB", (ncols * cell_sz + 2, cell_sz + 2), (0, 0, 0))
                draw = ImageDraw.Draw(im)
                for ci in range(ncols):
                    ox, oy = 1 + ci * cell_sz, 1
                    bg = (78, 78, 78) if ci % 2 == 0 else (0, 0, 0)
                    draw.rectangle([ox, oy, ox + cell_sz - 1, oy + cell_sz - 1], fill=bg)
                for ci in range(ncols + 1):
                    x = 1 + ci * cell_sz
                    draw.line([(x, 1), (x, 1 + cell_sz)], fill=(230, 230, 230), width=1)
                draw.line([(1, 1), (1 + ncols * cell_sz, 1)], fill=(230, 230, 230), width=1)
                draw.line(
                    [(1, 1 + cell_sz), (1 + ncols * cell_sz, 1 + cell_sz)],
                    fill=(230, 230, 230),
                    width=1,
                )

                def _draw_2row_wall(ci: int, top: tuple[str, str], bot: tuple[str, ...], bright: float = 1.0) -> None:
                    ox, oy = 1 + ci * cell_sz, 1
                    dh = max(14, int(round(cell_sz * 0.36)))
                    dw_1 = max(6, int(round(cell_sz * 0.14)))
                    dw_n = max(10, int(round(cell_sz * 0.28)))
                    w0 = dw_1 if top[0] == "1" else dw_n
                    w1 = dw_1 if top[1] == "1" else dw_n
                    gap = max(6, int(round(cell_sz * 0.22)))
                    tw = w0 + gap + w1
                    tx = ox + (cell_sz - tw) // 2
                    ty = oy + max(4, int(round(cell_sz * 0.09)))
                    _paste(im, _render(board_map[top[0]], w0, dh, scale=bright), tx, ty)
                    _paste(im, _render(board_map[top[1]], w1, dh, scale=bright), tx + w0 + gap, ty)

                    by = oy + int(round(cell_sz * 0.51))
                    if len(bot) == 1:
                        bw = dw_1 if bot[0] == "1" else dw_n
                        bx = ox + (cell_sz - bw) // 2
                        _paste(im, _render(board_map[bot[0]], bw, dh, scale=bright), bx, by)
                    else:
                        bw0 = dw_1 if bot[0] == "1" else dw_n
                        bw1 = dw_1 if bot[1] == "1" else dw_n
                        btw = bw0 + gap + bw1
                        bx = ox + (cell_sz - btw) // 2
                        _paste(im, _render(board_map[bot[0]], bw0, dh, scale=bright), bx, by)
                        _paste(im, _render(board_map[bot[1]], bw1, dh, scale=bright), bx + bw0 + gap, by)

                def _draw_annotated_2digit(ci: int, d0: str, d1: str, sub_txt: str) -> None:
                    ox, oy = 1 + ci * cell_sz, 1
                    dh = max(15, int(round(cell_sz * 0.38)))
                    dw_1 = max(6, int(round(cell_sz * 0.14)))
                    dw_n = max(10, int(round(cell_sz * 0.26)))
                    w0 = dw_1 if d0 == "1" else dw_n
                    w1 = dw_1 if d1 == "1" else dw_n
                    gap = max(4, int(round(cell_sz * 0.12)))
                    tx = ox + max(3, int(round(cell_sz * 0.12)))
                    ty = oy + max(5, int(round(cell_sz * 0.18)))
                    _paste(im, _render(board_map[d0], w0, dh), tx, ty)
                    _paste(im, _render(board_map[d1], w1, dh), tx + w0 + gap, ty)

                    sh = max(9, int(round(cell_sz * 0.22)))
                    margin = 1 if cell_sz <= 50 else 2
                    specs_s = [
                        (
                            ch,
                            max(5, int(sh * (0.60 if ch == "1" else (1.05 if ch in ("M", "W") else 0.85)))),
                        )
                        for ch in sub_txt
                    ]
                    sgap = max(1, int(sh * 0.14))
                    total_sw = sum(w for _, w in specs_s) + max(0, len(specs_s) - 1) * sgap
                    sx = ox + cell_sz - margin - total_sw
                    sy = oy + cell_sz - margin - sh
                    for ch, gw in specs_s:
                        _paste(im, _render(_sub_tmpl(ch), gw, sh), sx, sy)
                        sx += gw + sgap

                _draw_2row_wall(0, ("1", "1"), ("2",), bright=1.0)
                _draw_2row_wall(1, ("1", "1"), ("1",), bright=1.0)
                _draw_2row_wall(2, ("1", "1"), ("3",), bright=0.58)
                _draw_2row_wall(3, ("1", "2"), ("2",), bright=1.0)
                _draw_2row_wall(4, ("1", "1"), ("1", "1"), bright=1.0)
                _draw_annotated_2digit(5, "1", "2", "1W")
                _draw_annotated_2digit(6, "1", "1", "2A")
                _draw_annotated_2digit(7, "1", "2", "2X")

                # Col 8: '?' hidden clue
                ox8, oy8 = 1 + 8 * cell_sz, 1
                qh = max(18, int(round(cell_sz * 0.48)))
                qw = max(10, int(round(qh * board_map["?"].aspect)))
                _paste(
                    im,
                    _render(board_map["?"], qw, qh, scale=0.65),
                    ox8 + (cell_sz - qw) // 2,
                    oy8 + (cell_sz - qh) // 2,
                )

                geom = GridGeometry(
                    rows=1,
                    cols=ncols,
                    x_lines=[1 + ci * cell_sz for ci in range(ncols + 1)],
                    y_lines=[1, 1 + cell_sz],
                )
                board = classify_board(
                    im, geom, has_coloring=True, rules=[RuleId.HASH, RuleId.R2HASH]
                )

                expected_walls = [
                    (0, (1, 1, 2)),
                    (1, (1, 1, 1)),
                    (2, (1, 1, 3)),
                    (3, (1, 2, 2)),
                    (4, (1, 1, 1, 1)),
                    (5, (1, 2)),
                ]
                for ci, exp_wt in expected_walls:
                    cell = board.cell(0, ci)
                    self.assertEqual(cell.state, CellState.CLUE, f"cell_sz={cell_sz} col={ci} raw={cell.raw_text!r}")
                    self.assertEqual(cell.cell_rule, RuleId.W, f"cell_sz={cell_sz} col={ci} raw={cell.raw_text!r}")
                    self.assertEqual(cell.wall_lengths, exp_wt, f"cell_sz={cell_sz} col={ci}")

                c6 = board.cell(0, 6)
                self.assertEqual((c6.state, c6.cell_rule, c6.clue_value), (CellState.CLUE, RuleId.R2A, 11))
                c7 = board.cell(0, 7)
                self.assertEqual((c7.state, c7.cell_rule, c7.clue_pair), (CellState.CLUE, RuleId.R2X, (1, 2)))
                c8 = board.cell(0, 8)
                self.assertEqual(c8.state, CellState.HIDDEN_CLUE)

        # Also verify unannotated 3-segment encrypted Wall (`A A / B`) in `[2E][1#][2#]`.
        cell_sz = 64
        im_e = Image.new("RGB", (cell_sz + 2, cell_sz + 2), (0, 0, 0))
        draw_e = ImageDraw.Draw(im_e)
        draw_e.rectangle([1, 1, cell_sz, cell_sz], fill=(78, 78, 78))
        draw_e.rectangle([1, 1, cell_sz + 1, cell_sz + 1], outline=(230, 230, 230), width=1)
        dh = int(round(cell_sz * 0.36))
        dw = int(round(cell_sz * 0.25))
        gap = int(round(cell_sz * 0.16))
        tx = 1 + (cell_sz - (2 * dw + gap)) // 2
        ty = 1 + int(round(cell_sz * 0.09))
        _paste(im_e, _render(letter_map["A"], dw, dh), tx, ty)
        _paste(im_e, _render(letter_map["A"], dw, dh), tx + dw + gap, ty)
        _paste(
            im_e,
            _render(letter_map["B"], dw, dh),
            1 + (cell_sz - dw) // 2,
            1 + int(round(cell_sz * 0.51)),
        )
        geom_e = GridGeometry(rows=1, cols=1, x_lines=[1, 1 + cell_sz], y_lines=[1, 1 + cell_sz])
        board_e = classify_board(
            im_e, geom_e, has_coloring=True, rules=[RuleId.R2E, RuleId.HASH, RuleId.R2HASH], max_letters=8
        )
        ce = board_e.cell(0, 0)
        self.assertEqual(ce.state, CellState.CLUE)
        self.assertEqual(ce.cell_rule, RuleId.W)
        self.assertEqual(ce.wall_tokens, ("A", "A", "B"))

    def test_vision_2l_mixed_hash_unannotated_1_over_2_wall_clues(self) -> None:
        """Regression for [2L][1#][2#][@c]5x10-10-603: unannotated 1-over-2 `1 / 1 1` `[1W]` under `[2L]`."""
        from PIL import Image, ImageDraw
        from mv_solver.models import GridGeometry
        from mv_solver.vision.cell_classifier import classify_board
        from mv_solver.vision.glyphs import get_glyph_bank

        bank = get_glyph_bank()
        board_map = {t.char: t for t in bank.board}
        letter_map = {t.char: t for t in bank.board_letters}
        sub_map = {t.char: t for t in bank.hash_subscripts}

        def _sub_tmpl(ch: str):
            if ch in sub_map:
                return sub_map[ch]
            if ch in letter_map:
                return letter_map[ch]
            return board_map[ch]

        def _render(tmpl, w: int, h: int, scale: float = 1.0) -> Image.Image:
            raw = bytes(min(255, max(0, int(round(v * 255 * scale)))) for v in tmpl.norm_vec)
            return Image.frombytes("L", (bank.size, bank.size), raw).resize(
                (w, h), Image.Resampling.BILINEAR
            )

        def _paste(im: Image.Image, src: Image.Image, gx: int, gy: int) -> None:
            for py in range(src.size[1]):
                for px in range(src.size[0]):
                    v = src.getpixel((px, py))
                    if v > 35:
                        cur = im.getpixel((gx + px, gy + py))[0]
                        nv = max(cur, v)
                        im.putpixel((gx + px, gy + py), (nv, nv, nv))

        def _draw_sup(im: Image.Image, ox: int, oy: int, cell_sz: int, sup: str, bright: float = 1.0) -> None:
            sh = max(10, int(round(cell_sz * 0.28)))
            sw = max(7, int(round(cell_sz * 0.18)))
            sx = ox + cell_sz - sw - max(2, int(round(cell_sz * 0.05)))
            sy = oy + max(2, int(round(cell_sz * 0.05)))
            if sup == "?":
                _paste(im, _render(board_map["?"], sw, sh, scale=bright), sx, sy)
            else:
                # Draw a crisp `±` superscript
                draw = ImageDraw.Draw(im)
                col = int(round(255 * bright))
                cx = sx + sw // 2
                py_mid = sy + int(sh * 0.36)
                stroke = max(1, cell_sz // 36)
                draw.line([(sx + 1, py_mid), (sx + sw - 2, py_mid)], fill=(col, col, col), width=stroke)
                draw.line([(cx, sy + 1), (cx, sy + int(sh * 0.72))], fill=(col, col, col), width=stroke)
                my = sy + sh - max(2, stroke)
                draw.line([(sx + 1, my), (sx + sw - 2, my)], fill=(col, col, col), width=stroke)

        for cell_sz in (45, 96):
            with self.subTest(cell_sz=cell_sz):
                # Columns:
                # 0: unannotated `1 / 1 1` + `?` (exact layout of (1,2) in puzzle 603)
                # 1: unannotated `1 / 1 2` + `±` (confirmed liar)
                # 2: unannotated `1 / 2 3` + `±` (liar-shifted Wall tuple outside VALID_WALL_TUPLES)
                # 3: unannotated dimmed `1 / 1 1` + `?`
                # 4: unannotated `1 1 / 2` (2-over-1) + `?`
                # 5: unannotated `1 1 / 1 1` (4-segment) + `?` (surgical sup removal check)
                # 6: control `2?_2D`
                # 7: control `2?_1P`
                # 8: control `1 2?_1W`
                # 9: control `?` hidden clue
                ncols = 10
                im = Image.new("RGB", (ncols * cell_sz + 2, cell_sz + 2), (0, 0, 0))
                draw = ImageDraw.Draw(im)
                for ci in range(ncols):
                    ox, oy = 1 + ci * cell_sz, 1
                    bg = (78, 78, 78) if ci % 2 == 0 else (0, 0, 0)
                    draw.rectangle([ox, oy, ox + cell_sz - 1, oy + cell_sz - 1], fill=bg)
                for ci in range(ncols + 1):
                    x = 1 + ci * cell_sz
                    draw.line([(x, 1), (x, 1 + cell_sz)], fill=(230, 230, 230), width=1)
                draw.line([(1, 1), (1 + ncols * cell_sz, 1)], fill=(230, 230, 230), width=1)
                draw.line(
                    [(1, 1 + cell_sz), (1 + ncols * cell_sz, 1 + cell_sz)],
                    fill=(230, 230, 230),
                    width=1,
                )

                def _draw_2row_wall(
                    ci: int,
                    top: tuple[str, ...],
                    bot: tuple[str, ...],
                    sup: str,
                    bright: float = 1.0,
                ) -> None:
                    ox, oy = 1 + ci * cell_sz, 1
                    dh = max(14, int(round(cell_sz * 0.36)))
                    dw_1 = max(6, int(round(cell_sz * 0.14)))
                    dw_n = max(10, int(round(cell_sz * 0.25)))
                    gap = max(6, int(round(cell_sz * 0.20)))
                    ty = oy + max(4, int(round(cell_sz * 0.09)))
                    by = oy + int(round(cell_sz * 0.51))
                    # Align both rows around a shared horizontal center (slightly left of `?` when 2 digits sit on top)
                    row_cx = ox + (int(round(cell_sz * 0.42)) if len(top) == 2 else cell_sz // 2)
                    if len(top) == 1:
                        w0 = dw_1 if top[0] == "1" else dw_n
                        tx = row_cx - w0 // 2
                        _paste(im, _render(board_map[top[0]], w0, dh, scale=bright), tx, ty)
                    else:
                        w0 = dw_1 if top[0] == "1" else dw_n
                        w1 = dw_1 if top[1] == "1" else dw_n
                        tgap = max(4, int(round(cell_sz * 0.14)))
                        tw = w0 + tgap + w1
                        tx = row_cx - tw // 2
                        _paste(im, _render(board_map[top[0]], w0, dh, scale=bright), tx, ty)
                        _paste(im, _render(board_map[top[1]], w1, dh, scale=bright), tx + w0 + tgap, ty)
                    if len(bot) == 1:
                        bw = dw_1 if bot[0] == "1" else dw_n
                        bx = row_cx - bw // 2
                        _paste(im, _render(board_map[bot[0]], bw, dh, scale=bright), bx, by)
                    else:
                        bw0 = dw_1 if bot[0] == "1" else dw_n
                        bw1 = dw_1 if bot[1] == "1" else dw_n
                        btw = bw0 + gap + bw1
                        bx = row_cx - btw // 2
                        _paste(im, _render(board_map[bot[0]], bw0, dh, scale=bright), bx, by)
                        _paste(im, _render(board_map[bot[1]], bw1, dh, scale=bright), bx + bw0 + gap, by)
                    _draw_sup(im, ox, oy, cell_sz, sup, bright=bright)

                def _draw_annotated(ci: int, digits: tuple[str, ...], sub_txt: str, sup: str) -> None:
                    ox, oy = 1 + ci * cell_sz, 1
                    if len(digits) == 1:
                        dh = max(18, int(round(cell_sz * 0.48)))
                        dw = max(10, int(round(cell_sz * 0.30)))
                        _paste(
                            im,
                            _render(board_map[digits[0]], dw, dh),
                            ox + max(4, int(round(cell_sz * 0.22))),
                            oy + max(5, int(round(cell_sz * 0.20))),
                        )
                    else:
                        dh = max(15, int(round(cell_sz * 0.38)))
                        dw_1 = max(6, int(round(cell_sz * 0.14)))
                        dw_n = max(10, int(round(cell_sz * 0.24)))
                        w0 = dw_1 if digits[0] == "1" else dw_n
                        w1 = dw_1 if digits[1] == "1" else dw_n
                        gap = max(4, int(round(cell_sz * 0.10)))
                        tx = ox + max(3, int(round(cell_sz * 0.10)))
                        ty = oy + max(5, int(round(cell_sz * 0.20)))
                        _paste(im, _render(board_map[digits[0]], w0, dh), tx, ty)
                        _paste(im, _render(board_map[digits[1]], w1, dh), tx + w0 + gap, ty)
                    sh = max(9, int(round(cell_sz * 0.22)))
                    margin = 1 if cell_sz <= 50 else 2
                    specs_s = [
                        (
                            ch,
                            max(5, int(sh * (0.60 if ch == "1" else (1.05 if ch in ("M", "W") else 0.85)))),
                        )
                        for ch in sub_txt
                    ]
                    sgap = max(1, int(sh * 0.14))
                    total_sw = sum(w for _, w in specs_s) + max(0, len(specs_s) - 1) * sgap
                    sx = ox + cell_sz - margin - total_sw
                    sy = oy + cell_sz - margin - sh
                    for ch, gw in specs_s:
                        _paste(im, _render(_sub_tmpl(ch), gw, sh), sx, sy)
                        sx += gw + sgap
                    _draw_sup(im, ox, oy, cell_sz, sup)

                _draw_2row_wall(0, ("1",), ("1", "1"), "?", bright=1.0)
                _draw_2row_wall(1, ("1",), ("1", "2"), "±", bright=1.0)
                _draw_2row_wall(2, ("1",), ("2", "3"), "±", bright=1.0)
                _draw_2row_wall(3, ("1",), ("1", "1"), "?", bright=0.58)
                _draw_2row_wall(4, ("1", "1"), ("2",), "?", bright=1.0)
                _draw_2row_wall(5, ("1", "1"), ("1", "1"), "?", bright=1.0)
                _draw_annotated(6, ("2",), "2D", "?")
                _draw_annotated(7, ("2",), "1P", "?")
                _draw_annotated(8, ("1", "2"), "1W", "?")

                ox9, oy9 = 1 + 9 * cell_sz, 1
                qh = max(18, int(round(cell_sz * 0.48)))
                qw = max(10, int(round(qh * board_map["?"].aspect)))
                _paste(
                    im,
                    _render(board_map["?"], qw, qh, scale=0.65),
                    ox9 + (cell_sz - qw) // 2,
                    oy9 + (cell_sz - qh) // 2,
                )

                geom = GridGeometry(
                    rows=1,
                    cols=ncols,
                    x_lines=[1 + ci * cell_sz for ci in range(ncols + 1)],
                    y_lines=[1, 1 + cell_sz],
                )
                board = classify_board(
                    im,
                    geom,
                    has_coloring=True,
                    rules=[RuleId.R2L, RuleId.R2HASH, RuleId.HASH],
                )

                expected_walls = [
                    (0, (1, 1, 1), False),
                    (1, (1, 1, 2), True),
                    (2, (1, 2, 3), True),
                    (3, (1, 1, 1), False),
                    (4, (1, 1, 2), False),
                    (5, (1, 1, 1, 1), False),
                    (8, (1, 2), False),
                ]
                for ci, exp_wt, exp_lm in expected_walls:
                    cell = board.cell(0, ci)
                    self.assertEqual(cell.state, CellState.CLUE, f"cell_sz={cell_sz} col={ci} raw={cell.raw_text!r}")
                    self.assertEqual(cell.cell_rule, RuleId.W, f"cell_sz={cell_sz} col={ci} raw={cell.raw_text!r}")
                    self.assertEqual(cell.wall_lengths, exp_wt, f"cell_sz={cell_sz} col={ci}")
                    self.assertEqual(cell.liar_marked, exp_lm, f"cell_sz={cell_sz} col={ci}")

                c6 = board.cell(0, 6)
                self.assertEqual((c6.state, c6.cell_rule, c6.clue_value), (CellState.CLUE, RuleId.R2D, 2))
                c7 = board.cell(0, 7)
                self.assertEqual((c7.state, c7.cell_rule, c7.clue_value), (CellState.CLUE, RuleId.P, 2))
                c9 = board.cell(0, 9)
                self.assertEqual(c9.state, CellState.HIDDEN_CLUE)

        # Also verify unannotated 1-over-2 encrypted Wall (`A / B C`) in `[2E][1#][2#]`.
        cell_sz = 64
        im_e = Image.new("RGB", (cell_sz + 2, cell_sz + 2), (0, 0, 0))
        draw_e = ImageDraw.Draw(im_e)
        draw_e.rectangle([1, 1, cell_sz, cell_sz], fill=(78, 78, 78))
        draw_e.rectangle([1, 1, cell_sz + 1, cell_sz + 1], outline=(230, 230, 230), width=1)
        dh = int(round(cell_sz * 0.36))
        dw = int(round(cell_sz * 0.25))
        gap = int(round(cell_sz * 0.16))
        _paste(
            im_e,
            _render(letter_map["A"], dw, dh),
            1 + (cell_sz - dw) // 2,
            1 + int(round(cell_sz * 0.09)),
        )
        bx = 1 + (cell_sz - (2 * dw + gap)) // 2
        by = 1 + int(round(cell_sz * 0.51))
        _paste(im_e, _render(letter_map["B"], dw, dh), bx, by)
        _paste(im_e, _render(letter_map["C"], dw, dh), bx + dw + gap, by)
        geom_e = GridGeometry(rows=1, cols=1, x_lines=[1, 1 + cell_sz], y_lines=[1, 1 + cell_sz])
        board_e = classify_board(
            im_e, geom_e, has_coloring=True, rules=[RuleId.R2E, RuleId.HASH, RuleId.R2HASH], max_letters=8
        )
        ce = board_e.cell(0, 0)
        self.assertEqual(ce.state, CellState.CLUE)
        self.assertEqual(ce.cell_rule, RuleId.W)
        self.assertEqual(ce.wall_tokens, ("A", "B", "C"))

    def test_solver_2l_1hash_2hash_puzzle_603_regression(self) -> None:
        """Exact initial board regression for `[2L][1#][2#][@c]5x10-10-603` with `1 1 1_W` at (1, 2)."""
        cells = [
            [
                Cell(row=r, col=c, state=CellState.UNREVEALED, colored=((r + c) % 2 == 1))
                for c in range(5)
            ]
            for r in range(5)
        ]
        cells[0][3] = Cell(row=0, col=3, state=CellState.HIDDEN_CLUE, raw_text="?", colored=True)
        cells[0][4] = Cell(
            row=0, col=4, state=CellState.CLUE, clue_value=1, cell_rule=RuleId.R2M, cell_rules=(RuleId.R2M,), colored=False
        )
        cells[1][2] = Cell(
            row=1,
            col=2,
            state=CellState.CLUE,
            wall_lengths=(1, 1, 1),
            cell_rule=RuleId.W,
            cell_rules=(RuleId.W,),
            raw_text="1 1 1?_W",
            colored=True,
        )
        cells[1][3] = Cell(
            row=1, col=3, state=CellState.CLUE, clue_value=2, cell_rule=RuleId.R2D, cell_rules=(RuleId.R2D,), colored=False
        )
        cells[1][4] = Cell(
            row=1, col=4, state=CellState.CLUE, clue_value=2, cell_rule=RuleId.V, cell_rules=(RuleId.V,), colored=True
        )
        cells[3][0] = Cell(row=3, col=0, state=CellState.HIDDEN_CLUE, raw_text="?", colored=True)
        cells[3][3] = Cell(
            row=3, col=3, state=CellState.CLUE, clue_value=2, cell_rule=RuleId.P, cell_rules=(RuleId.P,), colored=False
        )
        cells[4][0] = Cell(
            row=4, col=0, state=CellState.CLUE, product_sq=9, cell_rule=RuleId.R2P, cell_rules=(RuleId.R2P,), colored=False
        )
        cells[4][4] = Cell(
            row=4, col=4, state=CellState.CLUE, clue_value=2, cell_rule=RuleId.R2M, cell_rules=(RuleId.R2M,), colored=False
        )
        sec_cells = [
            [Cell(row=r, col=c, state=CellState.SECONDARY_UNDECIDED) for c in range(5)]
            for r in range(5)
        ]
        sec_cells[0][3] = Cell(row=0, col=3, state=CellState.SECONDARY_REJECTED)
        sec_cells[3][0] = Cell(row=3, col=0, state=CellState.SECONDARY_REJECTED)

        gs = GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=HudInfo(
                total_mines=10,
                remaining_mines=10,
                remaining_cells=16,
                rules=[RuleId.R2L, RuleId.R2HASH, RuleId.HASH],
                puzzle_id="[2L][1#][2#][@c]5x10-10-603",
                has_coloring=True,
                grid_spec=(5, 10),
            ),
            board=Board(rows=5, cols=5, cells=cells, is_checkerboard=True),
            secondary_board=Board(rows=5, cols=5, cells=sec_cells),
        )
        moves = self.engine.find_forced_moves(gs)
        got = {(m.board_target, m.action, m.row, m.col) for m in moves}
        # Key forced deductions directly enabled by the 1 1 1_W clue at (1, 2)
        self.assertIn(("primary", Action.REVEAL, 0, 1), got)
        self.assertIn(("primary", Action.REVEAL, 2, 2), got)
        self.assertIn(("primary", Action.FLAG, 0, 2), got)
        self.assertIn(("primary", Action.FLAG, 2, 3), got)
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 0, 4), got)
        self.assertIn(("secondary", Action.SECONDARY_LOCK, 1, 3), got)
        self.assertIn(("secondary", Action.SECONDARY_REJECT, 1, 2), got)


if __name__ == "__main__":
    unittest.main()
