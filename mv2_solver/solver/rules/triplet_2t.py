"""Rule [2T] Triplet: no 3 consecutive mines or non-mines in any row or column."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class Triplet2TConstraint(RuleConstraint):
    """Forbids 3 consecutive mines and 3 consecutive non-mines horizontally or vertically."""

    rule_id = RuleId.R2T
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.windows: list[tuple[int, int, int]] = []
        for r in range(rows):
            for c in range(cols - 2):
                base = r * cols + c
                self.windows.append((base, base + 1, base + 2))
        for r in range(rows - 2):
            for c in range(cols):
                base = r * cols + c
                self.windows.append((base, base + cols, base + 2 * cols))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        for a, b, c in self.windows:
            va, vb, vc = vals[a], vals[b], vals[c]
            m = (va == MINE) + (vb == MINE) + (vc == MINE)
            s = (va == SAFE) + (vb == SAFE) + (vc == SAFE)
            if m == 3 or s == 3:
                return False
            u = 3 - m - s
            if u == 1:
                unk = a if va == UNKNOWN else (b if vb == UNKNOWN else c)
                if m == 2:
                    if not state.assign(unk, SAFE):
                        return False
                elif s == 2:
                    if not state.assign(unk, MINE):
                        return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for a, b, c in self.windows:
            m = (vals[a] == MINE) + (vals[b] == MINE) + (vals[c] == MINE)
            if m == 0 or m == 3:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        for a, b, c in self.windows:
            unks = [idx for idx in (a, b, c) if vals[idx] == UNKNOWN]
            if len(unks) == 2:
                return unks
        return []
