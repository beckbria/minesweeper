"""Rule [2Z] Zero-sum: each row has equal numbers of mines in colored and uncolored cells."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import _assign_mask


class ZeroSum2ZConstraint(RuleConstraint):
    """Enforces that every row contains the same number of colored and uncolored mines."""

    rule_id = RuleId.R2Z
    is_clue_rule = False

    def __init__(
        self,
        rows: int,
        cols: int,
        colored_mask: list[bool],
        *,
        liar_target: str | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.liar_target = liar_target
        self.row_colored: list[list[int]] = []
        self.row_uncolored: list[list[int]] = []
        self.row_c_masks: list[int] = []
        self.row_u_masks: list[int] = []
        self.row_masks: list[int] = []
        for r in range(rows):
            c_cells: list[int] = []
            u_cells: list[int] = []
            c_mask = 0
            u_mask = 0
            base = r * cols
            for c in range(cols):
                idx = base + c
                bit = 1 << idx
                if colored_mask[idx]:
                    c_cells.append(idx)
                    c_mask |= bit
                else:
                    u_cells.append(idx)
                    u_mask |= bit
            self.row_colored.append(c_cells)
            self.row_uncolored.append(u_cells)
            self.row_c_masks.append(c_mask)
            self.row_u_masks.append(u_mask)
            self.row_masks.append(c_mask | u_mask)

    @staticmethod
    def _apply_row_bounds_masked(
        state: SolverState,
        c_um: int,
        u_um: int,
        c_m: int,
        c_u: int,
        u_m: int,
        u_u: int,
        lo: int,
        hi: int,
        extra_safe: int,
        l_sm: int,
        unk_can_c: int,
        unk_can_u: int,
    ) -> bool:
        if lo > hi:
            return False
        if c_u > 0:
            if c_m == hi:
                if not _assign_mask(state, c_um, SAFE):
                    return False
            elif c_m + c_u == lo:
                if not _assign_mask(state, c_um, MINE):
                    return False
            elif extra_safe and not unk_can_u and c_m + c_u - 1 == lo:
                fm = c_um & l_sm
                if fm and not _assign_mask(state, fm, MINE):
                    return False
        if u_u > 0:
            if u_m == hi:
                if not _assign_mask(state, u_um, SAFE):
                    return False
            elif u_m + u_u == lo:
                if not _assign_mask(state, u_um, MINE):
                    return False
            elif extra_safe and not unk_can_c and u_m + u_u - 1 == lo:
                fm = u_um & l_sm
                if fm and not _assign_mask(state, fm, MINE):
                    return False
        return True

    def propagate(self, state: SolverState) -> bool:
        mm = state.mine_mask
        sm = state.safe_mask
        um = state.all_mask ^ mm ^ sm

        l_sm = -1
        if self.liar_target == "sec" and state.sec_n == state.n:
            l_sm = state.sec_safe_mask
        elif self.liar_target == "tert" and state.tert_n == state.n:
            l_sm = state.tert_safe_mask
        safe_can = (sm & ~l_sm) if l_sm >= 0 else 0
        unk_can = (um & ~l_sm) if l_sm >= 0 else 0

        row_lo: list[int] = []
        row_hi: list[int] = []
        row_stats: list[tuple[int, int, int, int, int, int, int, int, int]] = []

        for r in range(self.rows):
            rcm = self.row_c_masks[r]
            rum = self.row_u_masks[r]
            c_m = (rcm & mm).bit_count()
            c_um = rcm & um
            c_u = c_um.bit_count()
            u_m = (rum & mm).bit_count()
            u_um = rum & um
            u_u = u_um.bit_count()

            extra_safe = 0
            uc_c = 0
            uc_u = 0
            c_cap = c_m + c_u
            u_cap = u_m + u_u
            if l_sm >= 0:
                rmask = self.row_masks[r]
                if not (safe_can & rmask):
                    uc_c = unk_can & rcm
                    uc_u = unk_can & rum
                    if not (uc_c | uc_u):
                        return False
                    extra_safe = 1
                    if not uc_u:
                        c_cap -= 1
                    if not uc_c:
                        u_cap -= 1

            lo = c_m if c_m >= u_m else u_m
            hi = c_cap if c_cap <= u_cap else u_cap
            if extra_safe:
                even_cap = (c_m + c_u + u_m + u_u - 1) // 2
                if even_cap < hi:
                    hi = even_cap

            if not self._apply_row_bounds_masked(
                state, c_um, u_um, c_m, c_u, u_m, u_u, lo, hi, extra_safe, l_sm, uc_c, uc_u
            ):
                return False
            row_lo.append(lo)
            row_hi.append(hi)
            row_stats.append((c_um, u_um, c_m, c_u, u_m, u_u, extra_safe, uc_c, uc_u))

        total = state.total_mines
        if total is not None:
            if total % 2 != 0:
                return False
            half = total // 2
            sum_lo = sum(row_lo)
            sum_hi = sum(row_hi)
            if half < sum_lo or half > sum_hi:
                return False
            for r in range(self.rows):
                lo_r = max(row_lo[r], half - (sum_hi - row_hi[r]))
                hi_r = min(row_hi[r], half - (sum_lo - row_lo[r]))
                if lo_r > hi_r:
                    return False
                if lo_r > row_lo[r] or hi_r < row_hi[r]:
                    c_um, u_um, c_m, c_u, u_m, u_u, ex, uc_c, uc_u = row_stats[r]
                    prev_mark = state.mark()
                    if not self._apply_row_bounds_masked(
                        state, c_um, u_um, c_m, c_u, u_m, u_u, lo_r, hi_r, ex, l_sm, uc_c, uc_u
                    ):
                        return False
                    if state.mark() > prev_mark:
                        return True
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for r in range(self.rows):
            cm = sum(1 for idx in self.row_colored[r] if vals[idx] == MINE)
            um = sum(1 for idx in self.row_uncolored[r] if vals[idx] == MINE)
            if cm != um:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_key = (1000, 1000)
        best_unks: list[int] = []
        for r in range(self.rows):
            c_cells = self.row_colored[r]
            u_cells = self.row_uncolored[r]
            c_m = sum(1 for idx in c_cells if vals[idx] == MINE)
            c_unks = [idx for idx in c_cells if vals[idx] == UNKNOWN]
            u_m = sum(1 for idx in u_cells if vals[idx] == MINE)
            u_unks = [idx for idx in u_cells if vals[idx] == UNKNOWN]
            unks = c_unks + u_unks
            if not unks:
                continue
            lo = max(c_m, u_m)
            hi = min(c_m + len(c_unks), u_m + len(u_unks))
            key = (hi - lo, len(unks))
            if key < best_key:
                best_key = key
                best_unks = unks
        return best_unks
