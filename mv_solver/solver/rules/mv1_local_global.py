"""MV1 local/pattern global rules: [A], [B], [D'], [H], [Q], [T], [T'], [U]."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import _assign_mask


def _propagate_disjoint_pair_capacity(
    state: SolverState,
    um: int,
    adj_masks: list[int],
) -> bool:
    """Enforce disjoint-edge safe-cell loss bound when no two adjacent cells may both be MINE.

    Each pairwise-disjoint adjacent pair `{u, v}` inside `um` forces at least 1 SAFE cell.
    Greedily matches degree-1 leaves first (exact on trees/paths), then remaining edges.
    """
    if state.total_mines is None or um == 0:
        return True
    rem_m = state.total_mines - state.mine_count
    u_cnt = um.bit_count()
    slack = u_cnt - rem_m
    if slack < 0:
        return False

    rem = um
    used = 0
    pairs = 0

    # Pass 1: match leaves (degree-1 vertices in the remaining unknown graph) iteratively
    changed = True
    while changed and rem:
        changed = False
        bits = rem
        while bits:
            lsb = bits & -bits
            u = lsb.bit_length() - 1
            bits ^= lsb
            if not (rem & lsb):
                continue
            nbs = adj_masks[u] & rem
            if nbs and (nbs & (nbs - 1)) == 0:
                pair_m = lsb | nbs
                rem ^= pair_m
                used |= pair_m
                pairs += 1
                if pairs > slack:
                    return False
                changed = True

    # Pass 2: greedily match remaining adjacent pairs in `rem`
    bits = rem
    while bits:
        lsb = bits & -bits
        u = lsb.bit_length() - 1
        bits ^= lsb
        if not (rem & lsb):
            continue
        nbs = adj_masks[u] & rem
        if nbs:
            v_bit = nbs & -nbs
            pair_m = lsb | v_bit
            rem ^= pair_m
            used |= pair_m
            pairs += 1
            if pairs > slack:
                return False

    if pairs == slack:
        must_mine = um & ~used
        if must_mine and not _assign_mask(state, must_mine, MINE):
            return False
    return True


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
        n = rows * cols
        self.knight_nbs: list[list[int]] = [[] for _ in range(n)]
        knight_masks = [0] * n
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                m = 0
                for dr, dc in offsets:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        nb = nr * cols + nc
                        self.knight_nbs[idx].append(nb)
                        m |= 1 << nb
                knight_masks[idx] = m
        self.knight_masks: list[int] = knight_masks

    def propagate(self, state: SolverState) -> bool:
        mm = state.mine_mask
        if mm == 0:
            return True
        km = self.knight_masks
        adj = 0
        bits = mm
        while bits:
            lsb = bits & -bits
            adj |= km[lsb.bit_length() - 1]
            bits ^= lsb
        if adj & mm:
            return False
        um = state.all_mask ^ mm ^ state.safe_mask
        force_safe = adj & um
        if force_safe and not _assign_mask(state, force_safe, SAFE):
            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        km = self.knight_masks
        bits = mm
        while bits:
            lsb = bits & -bits
            if km[lsb.bit_length() - 1] & mm:
                return False
            bits ^= lsb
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
        n = rows * cols
        orth_masks = [0] * n
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                m = 0
                if r > 0:
                    m |= 1 << (base - cols + c)
                if r + 1 < rows:
                    m |= 1 << (base + cols + c)
                if c > 0:
                    m |= 1 << (base + c - 1)
                if c + 1 < cols:
                    m |= 1 << (base + c + 1)
                orth_masks[base + c] = m
        self._orth_masks: list[int] = orth_masks

    def propagate(self, state: SolverState) -> bool:
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        if mm:
            adj = state.expand4(mm)
            if adj & mm:
                return False
            force_safe = adj & um
            if force_safe:
                if not _assign_mask(state, force_safe, SAFE):
                    return False
                um ^= force_safe
        if state.total_mines is not None and um:
            return _propagate_disjoint_pair_capacity(state, um, self._orth_masks)
        return True

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        return (state.expand4(mm) & mm) == 0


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
    """Joint disjoint lower-bound packing across [Q], [2T], [O], [2G]/[2G']/[D], and linear clues.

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
        valid_tl_mask: int = 0,
        border_mask: int = 0,
        vanilla_clues: list[tuple[int, int]] | None = None,
        linear_clues: list[tuple[int, int]] | None = None,
        triplet_2t_specs: tuple[tuple[int, int], ...] = (),
        group_size: int | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.valid_tl_mask = valid_tl_mask
        self.border_mask = border_mask
        self._raw_clues = vanilla_clues or []
        self._clue_masks: list[tuple[int, int]] | None = (
            list(linear_clues) if linear_clues is not None else None
        )
        self.triplet_2t_specs = triplet_2t_specs
        self.group_size = group_size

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

        # 2. Unsatisfied [2T] 3-windows (each 0-mine window requires >= 1 mine)
        for step, vmask in self.triplet_2t_specs:
            step2 = step + step
            unsat_t = vmask & ~(mm | (mm >> step) | (mm >> step2))
            while unsat_t:
                lsb = unsat_t & -unsat_t
                wm = (lsb | (lsb << step) | (lsb << step2)) & um
                cnt = wm.bit_count()
                if cnt == 0:
                    return False
                clauses.append((cnt - 1, cnt, wm, 1))
                unsat_t ^= lsb

        # 3. Interior [O] MINE components not yet touching border (each exit set needs >= 1 mine)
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

        # 4. Incomplete [2G]/[2G']/[D] mine pockets: any non-SAFE pocket containing an
        #    incomplete component (size < k) needs at least `k - (mines_in_pocket % k)` mines.
        gk = self.group_size
        if gk is not None and mm:
            non_safe = state.all_mask ^ sm
            inc_mm = 0
            rem_c = mm
            while rem_c:
                seed = rem_c & -rem_c
                comp = state.flood4(seed, rem_c)
                rem_c ^= comp
                sz = comp.bit_count()
                if sz > gk:
                    return False
                if sz < gk:
                    inc_mm |= comp
            while inc_mm:
                seed = inc_mm & -inc_mm
                pocket = state.flood4(seed, non_safe)
                inc_mm &= ~pocket
                m_in_p = (pocket & mm).bit_count()
                need = gk - (m_in_p % gk)
                pm_u = pocket & um
                cnt = pm_u.bit_count()
                if cnt < need:
                    return False
                clauses.append((cnt - need, cnt, pm_u, need))

        # 5. Unfinished exact linear clues ([V], [X], [X'], [K], [2D], [2D'], merged [#])
        if self._clue_masks is None and self._raw_clues:
            neigh8 = state.neigh8
            self._clue_masks = [
                (target, sum(1 << nb for nb in neigh8[idx]))
                for idx, target in self._raw_clues
            ]
        if self._clue_masks:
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
            if rem_free and not _assign_mask(state, rem_free, SAFE):
                return False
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
        diag_masks = [0] * n
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                m = 0
                for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        nb = nr * cols + nc
                        self.diag_nbs[idx].append(nb)
                        m |= 1 << nb
                diag_masks[idx] = m
        self._diag_masks: list[int] = diag_masks

        self.fives: list[tuple[int, int, int, int, int]] = []
        h5_mask = 0
        for r in range(rows):
            base = r * cols
            for c in range(cols - 4):
                self.fives.append(tuple(base + c + k for k in range(5)))  # type: ignore[arg-type]
                h5_mask |= 1 << (base + c)
        v5_mask = 0
        for r in range(rows - 4):
            base = r * cols
            for c in range(cols):
                self.fives.append(tuple((r + k) * cols + c for k in range(5)))  # type: ignore[arg-type]
                v5_mask |= 1 << (base + c)
        five_specs: list[tuple[int, int]] = []
        if h5_mask:
            five_specs.append((1, h5_mask))
        if v5_mask:
            five_specs.append((cols, v5_mask))
        self._five_specs: tuple[tuple[int, int], ...] = tuple(five_specs)

    def _diag_expand(self, state: SolverState, mask: int) -> int:
        cols = self.cols
        if cols < 2 or self.rows < 2 or mask == 0:
            return 0
        m_nc0 = mask & state.not_col0_mask
        m_ncl = mask & state.not_col_last_mask
        return (
            (((m_ncl << (cols + 1)) | (m_nc0 << (cols - 1))) & state.all_mask)
            | (m_ncl >> (cols - 1))
            | (m_nc0 >> (cols + 1))
        )

    def propagate(self, state: SolverState) -> bool:
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        force_safe = 0

        if mm:
            diag_adj = self._diag_expand(state, mm)
            if diag_adj & mm:
                return False
            force_safe |= diag_adj & um

            for step, vmask in self._five_specs:
                s2 = step + step
                s3 = s2 + step
                s4 = s2 + s2
                m1, m2, m3, m4 = mm >> step, mm >> s2, mm >> s3, mm >> s4
                if mm & m1 & m2 & m3 & m4 & vmask:
                    return False
                if um:
                    u1, u2, u3, u4 = um >> step, um >> s2, um >> s3, um >> s4
                    force_safe |= (
                        (um & m1 & m2 & m3 & m4 & vmask)
                        | ((mm & u1 & m2 & m3 & m4 & vmask) << step)
                        | ((mm & m1 & u2 & m3 & m4 & vmask) << s2)
                        | ((mm & m1 & m2 & u3 & m4 & vmask) << s3)
                        | ((mm & m1 & m2 & m3 & u4 & vmask) << s4)
                    )

        if force_safe:
            if not _assign_mask(state, force_safe, SAFE):
                return False
            um ^= force_safe

        if state.total_mines is not None and um and self.rows >= 2 and self.cols >= 2:
            return _propagate_disjoint_pair_capacity(state, um, self._diag_masks)
        return True

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        if mm == 0:
            return True
        if self._diag_expand(state, mm) & mm:
            return False
        for step, vmask in self._five_specs:
            s2 = step + step
            if mm & (mm >> step) & (mm >> s2) & (mm >> (s2 + step)) & (mm >> (s2 + s2)) & vmask:
                return False
        return True


class BalanceBConstraint(RuleConstraint):
    """MV1 `[B]` Balance: equal number of mines in every row and every column."""

    rule_id = RuleId.B
    is_clue_rule = False

    def __init__(
        self,
        rows: int,
        cols: int,
        *,
        linear_clues: list[tuple[int, int, int]] | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.lines: list[list[int]] = [
            [r * cols + c for c in range(cols)] for r in range(rows)
        ] + [
            [r * cols + c for r in range(rows)] for c in range(cols)
        ]
        self.line_masks: list[int] = [
            sum(1 << idx for idx in line) for line in self.lines
        ]
        # Each clue: (lo_target, hi_target, scope_mask)
        self._lin_clues: list[tuple[int, int, int]] = list(linear_clues) if linear_clues else []
        self._line_overlap_clues: list[list[int]] = [
            [
                ci
                for ci, (_lo, _hi, smask) in enumerate(self._lin_clues)
                if smask & lmask
            ]
            for lmask in self.line_masks
        ]

    def propagate(self, state: SolverState) -> bool:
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

        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        line_masks = self.line_masks
        n_lines = len(line_masks)

        lo = 0 if target is None else target
        hi = max(rows, cols) if target is None else target
        line_m = [0] * n_lines
        line_u = [0] * n_lines
        line_um = [0] * n_lines
        for i, lmask in enumerate(line_masks):
            m = (lmask & mm).bit_count()
            l_u_m = lmask & um
            u = l_u_m.bit_count()
            line_m[i] = m
            line_u[i] = u
            line_um[i] = l_u_m
            if m > lo:
                lo = m
            if m + u < hi:
                hi = m + u

        if lo > hi:
            return False

        # Cross-rule linear clue <-> row/column overlap tightening
        clue_u: list[int] | None = None
        clue_lo: list[int] | None = None
        clue_hi: list[int] | None = None
        if self._lin_clues:
            clue_u = []
            clue_lo = []
            clue_hi = []
            for c_lo_t, c_hi_t, smask in self._lin_clues:
                cm = (smask & mm).bit_count()
                cu_m = smask & um
                cu = cu_m.bit_count()
                r_lo = c_lo_t - cm
                if r_lo < 0:
                    r_lo = 0
                r_hi = c_hi_t - cm
                if r_hi > cu:
                    r_hi = cu
                if r_lo > r_hi:
                    return False
                clue_u.append(cu_m)
                clue_lo.append(r_lo)
                clue_hi.append(r_hi)

            for i in range(n_lines):
                l_u_m = line_um[i]
                if not l_u_m:
                    continue
                m_i = line_m[i]
                for ci in self._line_overlap_clues[i]:
                    cu_m = clue_u[ci]
                    if not (cu_m & l_u_m):
                        continue
                    min_l = m_i + clue_lo[ci] - (cu_m & ~l_u_m).bit_count()
                    if min_l > lo:
                        lo = min_l
                    max_l = m_i + clue_hi[ci] + (l_u_m & ~cu_m).bit_count()
                    if max_l < hi:
                        hi = max_l
            if lo > hi:
                return False

        for i in range(n_lines):
            u = line_u[i]
            if u == 0:
                continue
            m = line_m[i]
            l_u_m = line_um[i]
            if m == hi:
                if not _assign_mask(state, l_u_m, SAFE):
                    return False
            elif m + u == lo:
                if not _assign_mask(state, l_u_m, MINE):
                    return False
            elif clue_u is not None and clue_lo is not None and clue_hi is not None:
                l_lo_rem = lo - m
                l_hi_rem = hi - m
                for ci in self._line_overlap_clues[i]:
                    cu_m = clue_u[ci]
                    if not (cu_m & l_u_m):
                        continue
                    diff_c = cu_m & ~l_u_m
                    diff_l = l_u_m & ~cu_m
                    n_c = diff_c.bit_count()
                    n_l = diff_l.bit_count()
                    c_lo_r = clue_lo[ci]
                    c_hi_r = clue_hi[ci]
                    if c_lo_r - l_hi_rem > n_c or l_lo_rem - c_hi_r > n_l:
                        return False
                    if c_lo_r - l_hi_rem == n_c:
                        if diff_c and not _assign_mask(state, diff_c, MINE):
                            return False
                        if diff_l and not _assign_mask(state, diff_l, SAFE):
                            return False
                    elif l_lo_rem - c_hi_r == n_l:
                        if diff_l and not _assign_mask(state, diff_l, MINE):
                            return False
                        if diff_c and not _assign_mask(state, diff_c, SAFE):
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
