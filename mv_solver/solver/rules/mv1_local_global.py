"""MV1 local/pattern global rules: [A], [B], [D'], [H], [Q], [T], [T'], [U]."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class AntiKnightAConstraint(RuleConstraint):
    """MV1 `[A]` Anti-knight: no two mines may be a knight's move apart."""

    rule_id = RuleId.A
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        offsets = (
            (-2, -1), (-2, 1), (-1, -2), (-1, 2),
            (1, -2), (1, 2), (2, -1), (2, 1),
        )
        self.knight_nbs: list[list[int]] = [[] for _ in range(rows * cols)]
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                for dr, dc in offsets:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        self.knight_nbs[idx].append(nr * cols + nc)

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        nbs = self.knight_nbs
        for i in range(state.n):
            if vals[i] == MINE:
                for nb in nbs[i]:
                    v = vals[nb]
                    if v == MINE:
                        return False
                    if v == UNKNOWN:
                        if not state.assign(nb, SAFE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        nbs = self.knight_nbs
        for i in range(state.n):
            if vals[i] == MINE:
                for nb in nbs[i]:
                    if vals[nb] == MINE:
                        return False
        return True


class HorizontalHConstraint(RuleConstraint):
    """MV1 `[H]` Horizontal: no two mines may touch horizontally."""

    rule_id = RuleId.H
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        rows, cols = self.rows, self.cols
        for r in range(rows):
            base = r * cols
            for c in range(cols - 1):
                a = base + c
                b = a + 1
                va, vb = vals[a], vals[b]
                if va == MINE:
                    if vb == MINE:
                        return False
                    if vb == UNKNOWN and not state.assign(b, SAFE):
                        return False
                elif vb == MINE and va == UNKNOWN:
                    if not state.assign(a, SAFE):
                        return False

        # Row packing upper bound: each maximal non-SAFE run of length L holds at most (L+1)//2 mines.
        if state.total_mines is not None:
            max_pack = 0
            for r in range(rows):
                base = r * cols
                run = 0
                for c in range(cols):
                    if vals[base + c] != SAFE:
                        run += 1
                    elif run:
                        max_pack += (run + 1) // 2
                        run = 0
                if run:
                    max_pack += (run + 1) // 2
            if max_pack < state.total_mines:
                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        rows, cols = self.rows, self.cols
        for r in range(rows):
            base = r * cols
            for c in range(cols - 1):
                if vals[base + c] == MINE and vals[base + c + 1] == MINE:
                    return False
        return True


class UnaryUConstraint(RuleConstraint):
    """MV1 `[U]` Unary: no two mines may touch orthogonally (diagonal allowed)."""

    rule_id = RuleId.U
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        neigh4 = state.neigh4
        for i in range(state.n):
            if vals[i] == MINE:
                for nb in neigh4[i]:
                    v = vals[nb]
                    if v == MINE:
                        return False
                    if v == UNKNOWN and not state.assign(nb, SAFE):
                        return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh4 = state.neigh4
        for i in range(state.n):
            if vals[i] == MINE:
                for nb in neigh4[i]:
                    if vals[nb] == MINE:
                        return False
        return True


class QuadQConstraint(RuleConstraint):
    """MV1 `[Q]` Quad: every 2x2 area contains at least 1 mine."""

    rule_id = RuleId.Q
    is_clue_rule = False
    prefer_safe_branching = True

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.blocks: list[tuple[int, int, int, int]] = [
            (
                r * cols + c,
                r * cols + c + 1,
                (r + 1) * cols + c,
                (r + 1) * cols + c + 1,
            )
            for r in range(rows - 1)
            for c in range(cols - 1)
        ]
        valid_tl = 0
        for r in range(rows - 1):
            base = r * cols
            for c in range(cols - 1):
                valid_tl |= 1 << (base + c)
        self.valid_tl_mask: int = valid_tl

    def propagate(self, state: SolverState) -> bool:
        valid_tl = self.valid_tl_mask
        if valid_tl == 0:
            return True
        cols = self.cols
        sm = state.safe_mask
        s1 = sm >> 1
        sc = sm >> cols
        sc1 = sm >> (cols + 1)
        # Contradiction if any 2x2 block is all SAFE
        if sm & s1 & sc & sc1 & valid_tl:
            return False
        # Unit propagation: any 2x2 block with 3 SAFE + 1 UNKNOWN forces that cell to MINE
        um = state.all_mask ^ state.mine_mask ^ sm
        forced = (
            (um & s1 & sc & sc1 & valid_tl)
            | ((sm & (um >> 1) & sc & sc1 & valid_tl) << 1)
            | ((sm & s1 & (um >> cols) & sc1 & valid_tl) << cols)
            | ((sm & s1 & sc & (um >> (cols + 1)) & valid_tl) << (cols + 1))
        )
        while forced:
            lsb = forced & -forced
            if not state.assign(lsb.bit_length() - 1, MINE):
                return False
            forced ^= lsb
        return True

    def check_complete(self, state: SolverState) -> bool:
        valid_tl = self.valid_tl_mask
        if valid_tl == 0:
            return True
        cols = self.cols
        mm = state.mine_mask
        has_mine_tl = (mm | (mm >> 1) | (mm >> cols) | (mm >> (cols + 1))) & valid_tl
        return has_mine_tl == valid_tl

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        valid_tl = self.valid_tl_mask
        if valid_tl == 0:
            return []
        cols = self.cols
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        has_mine_tl = (mm | (mm >> 1) | (mm >> cols) | (mm >> (cols + 1))) & valid_tl
        unsat = valid_tl ^ has_mine_tl
        best_mask = 0
        best_len = 5
        while unsat:
            lsb = unsat & -unsat
            bm = (lsb | (lsb << 1) | (lsb << cols) | (lsb << (cols + 1))) & um
            cnt = bm.bit_count()
            if 0 < cnt < best_len:
                best_len = cnt
                best_mask = bm
                if best_len == 2:
                    break
            unsat ^= lsb
        if best_mask == 0:
            return []
        out: list[int] = []
        while best_mask:
            lsb = best_mask & -best_mask
            out.append(lsb.bit_length() - 1)
            best_mask ^= lsb
        return out


class MinePackingBoundConstraint(RuleConstraint):
    """Joint disjoint lower-bound packing across [Q] 2x2 blocks, [O] interior mines, and [V] clues.

    Finds pairwise-disjoint at-least-k unknown-cell sets; if their combined
    minimum exceeds `remaining_mines`, prunes immediately. If it equals
    `remaining_mines`, forces every unknown cell outside the packed sets to SAFE.
    """

    rule_id = RuleId.Q
    is_clue_rule = False
    is_expensive = True

    def __init__(
        self,
        rows: int,
        cols: int,
        valid_tl_mask: int,
        border_mask: int = 0,
        vanilla_clues: list[tuple[int, int]] | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.valid_tl_mask = valid_tl_mask
        self.border_mask = border_mask
        self._raw_clues = vanilla_clues or []
        self._clue_masks: list[tuple[int, int]] | None = None

    def propagate(self, state: SolverState) -> bool:
        if state.total_mines is None:
            return True
        rem_m = state.total_mines - state.mine_count
        if rem_m < 0:
            return False
        cols = self.cols
        mm = state.mine_mask
        sm = state.safe_mask
        um = state.all_mask ^ mm ^ sm
        if um == 0:
            return True

        clauses: list[tuple[int, int, int, int]] = []

        # 1. Unsatisfied [Q] 2x2 blocks (each requires >= 1 mine)
        valid_tl = self.valid_tl_mask
        if valid_tl:
            has_mine_tl = (mm | (mm >> 1) | (mm >> cols) | (mm >> (cols + 1))) & valid_tl
            unsat = valid_tl ^ has_mine_tl
            while unsat:
                lsb = unsat & -unsat
                bm = (lsb | (lsb << 1) | (lsb << cols) | (lsb << (cols + 1))) & um
                cnt = bm.bit_count()
                if cnt == 0:
                    return False
                clauses.append((cnt - 1, cnt, bm, 1))
                unsat ^= lsb

        # 2. Interior [O] MINE components not yet touching border (each exit set needs >= 1 mine)
        b_mask = self.border_mask
        if b_mask and mm:
            rem_int = mm & ~state.flood4(b_mask, mm)
            while rem_int:
                seed = rem_int & -rem_int
                comp = state.flood4(seed, rem_int)
                rem_int ^= comp
                exits = state.expand4(comp) & um
                ec = exits.bit_count()
                if ec == 0:
                    return False
                clauses.append((ec - 1, ec, exits, 1))

        # 3. Unfinished [V] clues (each requires `need` mines among its unknown 8-neighbors)
        if self._raw_clues:
            if self._clue_masks is None:
                neigh8 = state.neigh8
                self._clue_masks = [
                    (target, sum(1 << nb for nb in neigh8[idx]))
                    for idx, target in self._raw_clues
                ]
            for target, nb_mask in self._clue_masks:
                need = target - (nb_mask & mm).bit_count()
                if need > 0:
                    cm = nb_mask & um
                    cnt = cm.bit_count()
                    if cnt < need:
                        return False
                    clauses.append((cnt - need, cnt, cm, need))

        if not clauses:
            return True

        clauses.sort()
        used = 0
        lb = 0
        for _, _, mask, need in clauses:
            if (mask & used) == 0:
                used |= mask
                lb += need
                if lb > rem_m:
                    return False

        if lb == rem_m:
            rem_free = um & ~used
            while rem_free:
                lsb = rem_free & -rem_free
                if not state.assign(lsb.bit_length() - 1, SAFE):
                    return False
                rem_free ^= lsb
        return True

    def check_complete(self, state: SolverState) -> bool:
        return True


def _all_triples(rows: int, cols: int) -> list[tuple[int, int, int]]:
    triples: list[tuple[int, int, int]] = []
    dirs = ((0, 1), (1, 0), (1, 1), (1, -1))
    for r in range(rows):
        for c in range(cols):
            for dr, dc in dirs:
                r2, c2 = r + 2 * dr, c + 2 * dc
                if 0 <= r2 < rows and 0 <= c2 < cols:
                    triples.append(
                        (
                            r * cols + c,
                            (r + dr) * cols + (c + dc),
                            r2 * cols + c2,
                        )
                    )
    return triples


class TripletTConstraint(RuleConstraint):
    """MV1 `[T]` Triplet: mines may not form 3 in a row orthogonally or diagonally."""

    rule_id = RuleId.T
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.triples = _all_triples(rows, cols)
        # Precompute (step, valid_start_mask) for O(1) bitmask propagation across 4 directions
        dir_specs: list[tuple[int, int]] = []
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            step = dr * cols + dc
            if step <= 0:
                continue
            vmask = 0
            for r in range(rows):
                r2 = r + 2 * dr
                if not (0 <= r2 < rows):
                    continue
                base = r * cols
                for c in range(cols):
                    c2 = c + 2 * dc
                    if 0 <= c2 < cols:
                        vmask |= 1 << (base + c)
            if vmask:
                dir_specs.append((step, vmask))
        self._dir_specs: tuple[tuple[int, int], ...] = tuple(dir_specs)

    def propagate(self, state: SolverState) -> bool:
        mm = state.mine_mask
        if mm == 0:
            return True
        um = state.all_mask ^ mm ^ state.safe_mask
        forced = 0
        for step, vmask in self._dir_specs:
            step2 = step + step
            m1 = mm >> step
            m2 = mm >> step2
            if mm & m1 & m2 & vmask:
                return False
            if um:
                u1 = um >> step
                u2 = um >> step2
                forced |= (
                    (um & m1 & m2 & vmask)
                    | ((mm & u1 & m2 & vmask) << step)
                    | ((mm & m1 & u2 & vmask) << step2)
                )
        while forced:
            lsb = forced & -forced
            if not state.assign(lsb.bit_length() - 1, SAFE):
                return False
            forced ^= lsb
        return True

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        if mm == 0:
            return True
        for step, vmask in self._dir_specs:
            if mm & (mm >> step) & (mm >> (step + step)) & vmask:
                return False
        return True


class TripletPrimeTConstraint(RuleConstraint):
    """MV1 `[T']` Triplet': every mine must be part of a 3-in-a-row (orth. or diag.)."""

    rule_id = RuleId.T_PRIME
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        n = rows * cols
        self.triples = _all_triples(rows, cols)
        self.cell_triples: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
        for tri in self.triples:
            for idx in tri:
                self.cell_triples[idx].append(tri)

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        for i in range(state.n):
            v = vals[i]
            if v == SAFE:
                continue
            viable: list[tuple[int, int, int]] = []
            already_ok = False
            for a, b, c in self.cell_triples[i]:
                va, vb, vc = vals[a], vals[b], vals[c]
                if va != SAFE and vb != SAFE and vc != SAFE:
                    if va == MINE and vb == MINE and vc == MINE:
                        already_ok = True
                        break
                    viable.append((a, b, c))
            if already_ok:
                continue
            if not viable:
                if v == MINE:
                    return False
                if not state.assign(i, SAFE):
                    return False
                continue
            if v == MINE:
                # Every cell appearing in ALL viable triples containing `i` MUST be a mine.
                common = set(viable[0])
                for tri in viable[1:]:
                    common.intersection_update(tri)
                    if len(common) <= 1:
                        break
                for ci in common:
                    if vals[ci] == UNKNOWN:
                        if not state.assign(ci, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for i in range(state.n):
            if vals[i] == MINE:
                if not any(
                    vals[a] == MINE and vals[b] == MINE and vals[c] == MINE
                    for a, b, c in self.cell_triples[i]
                ):
                    return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_count = 1000
        best_unks: list[int] = []
        for i in range(state.n):
            if vals[i] != MINE:
                continue
            satisfied = False
            cnt = 0
            unks: set[int] = set()
            for a, b, c in self.cell_triples[i]:
                va, vb, vc = vals[a], vals[b], vals[c]
                if va == MINE and vb == MINE and vc == MINE:
                    satisfied = True
                    break
                if va != SAFE and vb != SAFE and vc != SAFE:
                    cnt += 1
                    for x in (a, b, c):
                        if vals[x] == UNKNOWN:
                            unks.add(x)
            if not satisfied and unks and cnt < best_count:
                best_count = cnt
                best_unks = sorted(unks)
        return best_unks


class BattleshipDPrimeConstraint(RuleConstraint):
    """MV1 `[D']` Battleship: 1x1..1x4 straight blocks, no diagonal touching.

    Equivalently: (1) no two mines touch diagonally; (2) no 5 consecutive mines
    horizontally or vertically.
    """

    rule_id = RuleId.D_PRIME
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        n = rows * cols
        self.diag_nbs: list[list[int]] = [[] for _ in range(n)]
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        self.diag_nbs[idx].append(nr * cols + nc)
        self.fives: list[tuple[int, int, int, int, int]] = []
        for r in range(rows):
            for c in range(cols - 4):
                self.fives.append(tuple(r * cols + c + k for k in range(5)))  # type: ignore[arg-type]
        for r in range(rows - 4):
            for c in range(cols):
                self.fives.append(tuple((r + k) * cols + c for k in range(5)))  # type: ignore[arg-type]

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        diag_nbs = self.diag_nbs
        for i in range(state.n):
            if vals[i] == MINE:
                for nb in diag_nbs[i]:
                    v = vals[nb]
                    if v == MINE:
                        return False
                    if v == UNKNOWN and not state.assign(nb, SAFE):
                        return False
        for w in self.fives:
            m = 0
            u_idx = -1
            u_cnt = 0
            for idx in w:
                v = vals[idx]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u_cnt += 1
                    u_idx = idx
            if m == 5:
                return False
            if m == 4 and u_cnt == 1:
                if not state.assign(u_idx, SAFE):
                    return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for i in range(state.n):
            if vals[i] == MINE:
                for nb in self.diag_nbs[i]:
                    if vals[nb] == MINE:
                        return False
        for w in self.fives:
            if all(vals[idx] == MINE for idx in w):
                return False
        return True


class BalanceBConstraint(RuleConstraint):
    """MV1 `[B]` Balance: equal number of mines in every row and every column."""

    rule_id = RuleId.B
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.lines: list[list[int]] = [
            [r * cols + c for c in range(cols)] for r in range(rows)
        ] + [
            [r * cols + c for r in range(rows)] for c in range(cols)
        ]

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        rows, cols = self.rows, self.cols
        target: int | None = None
        if state.total_mines is not None:
            if state.total_mines % rows != 0 or state.total_mines % cols != 0:
                return False
            tr = state.total_mines // rows
            tc = state.total_mines // cols
            if tr != tc:
                return False
            target = tr

        lo = 0 if target is None else target
        hi = max(rows, cols) if target is None else target
        line_stats: list[tuple[list[int], int, int]] = []
        for line in self.lines:
            m = 0
            u = 0
            for idx in line:
                v = vals[idx]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1
            if m > lo:
                lo = m
            if m + u < hi:
                hi = m + u
            line_stats.append((line, m, u))

        if lo > hi:
            return False
        if lo == hi:
            k = lo
            for line, m, u in line_stats:
                if u == 0:
                    continue
                if m == k:
                    for idx in line:
                        if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                            return False
                elif m + u == k:
                    for idx in line:
                        if vals[idx] == UNKNOWN and not state.assign(idx, MINE):
                            return False
        else:
            # Shared bounds across all feasible k in [lo, hi]
            for line, m, u in line_stats:
                if u == 0:
                    continue
                if m == hi:
                    for idx in line:
                        if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                            return False
                elif m + u == lo:
                    for idx in line:
                        if vals[idx] == UNKNOWN and not state.assign(idx, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        counts = [sum(1 for idx in line if vals[idx] == MINE) for line in self.lines]
        return len(set(counts)) <= 1

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best: list[int] = []
        for line in self.lines:
            unks = [idx for idx in line if vals[idx] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best = unks
        return best
