"""Rule [2Z] Zero-sum: each row has equal numbers of mines in colored and uncolored cells."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class ZeroSum2ZConstraint(RuleConstraint):
    """Enforces that every row contains the same number of colored and uncolored mines."""

    rule_id = RuleId.R2Z
    is_clue_rule = False

    def __init__(self, rows: int, cols: int, colored_mask: list[bool]) -> None:
        self.rows = rows
        self.cols = cols
        self.row_colored: list[list[int]] = []
        self.row_uncolored: list[list[int]] = []
        for r in range(rows):
            c_cells: list[int] = []
            u_cells: list[int] = []
            base = r * cols
            for c in range(cols):
                idx = base + c
                if colored_mask[idx]:
                    c_cells.append(idx)
                else:
                    u_cells.append(idx)
            self.row_colored.append(c_cells)
            self.row_uncolored.append(u_cells)

    @staticmethod
    def _apply_row_bounds(
        state: SolverState,
        c_cells: list[int],
        u_cells: list[int],
        c_m: int,
        c_u: int,
        u_m: int,
        u_u: int,
        lo: int,
        hi: int,
    ) -> bool:
        if lo > hi:
            return False
        vals = state.vals
        if c_u > 0:
            if c_m == hi:
                for idx in c_cells:
                    if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                        return False
            elif c_m + c_u == lo:
                for idx in c_cells:
                    if vals[idx] == UNKNOWN and not state.assign(idx, MINE):
                        return False
        if u_u > 0:
            if u_m == hi:
                for idx in u_cells:
                    if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                        return False
            elif u_m + u_u == lo:
                for idx in u_cells:
                    if vals[idx] == UNKNOWN and not state.assign(idx, MINE):
                        return False
        return True

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        row_lo: list[int] = []
        row_hi: list[int] = []
        row_stats: list[tuple[int, int, int, int]] = []

        for r in range(self.rows):
            c_cells = self.row_colored[r]
            u_cells = self.row_uncolored[r]
            c_m = 0
            c_u = 0
            for idx in c_cells:
                v = vals[idx]
                if v == MINE:
                    c_m += 1
                elif v == UNKNOWN:
                    c_u += 1
            u_m = 0
            u_u = 0
            for idx in u_cells:
                v = vals[idx]
                if v == MINE:
                    u_m += 1
                elif v == UNKNOWN:
                    u_u += 1
            lo = c_m if c_m >= u_m else u_m
            hi = (c_m + c_u) if (c_m + c_u) <= (u_m + u_u) else (u_m + u_u)
            if not self._apply_row_bounds(state, c_cells, u_cells, c_m, c_u, u_m, u_u, lo, hi):
                return False
            row_lo.append(lo)
            row_hi.append(hi)
            row_stats.append((c_m, c_u, u_m, u_u))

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
                    c_m, c_u, u_m, u_u = row_stats[r]
                    prev_mark = state.mark()
                    if not self._apply_row_bounds(
                        state,
                        self.row_colored[r],
                        self.row_uncolored[r],
                        c_m,
                        c_u,
                        u_m,
                        u_u,
                        lo_r,
                        hi_r,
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
