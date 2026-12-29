"""Rule [2H] Horizontal: any mine must have a horizontally adjacent mine."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class Horizontal2HConstraint(RuleConstraint):
    """Every mine must have at least one horizontally adjacent mine (`(r, c±1)`)."""

    rule_id = RuleId.R2H
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.h_neigh: list[list[int]] = [[] for _ in range(rows * cols)]
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                if c > 0:
                    self.h_neigh[idx].append(idx - 1)
                if c + 1 < cols:
                    self.h_neigh[idx].append(idx + 1)

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        h_neigh = self.h_neigh
        for i in range(state.n):
            v = vals[i]
            if v == SAFE:
                continue
            hm = 0
            hu = 0
            last_u = -1
            for nb in h_neigh[i]:
                nv = vals[nb]
                if nv == MINE:
                    hm += 1
                elif nv == UNKNOWN:
                    hu += 1
                    last_u = nb
            if v == MINE:
                if hm == 0:
                    if hu == 0:
                        return False
                    if hu == 1:
                        if not state.assign(last_u, MINE):
                            return False
            else:  # UNKNOWN
                if hm == 0 and hu == 0:
                    if not state.assign(i, SAFE):
                        return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        h_neigh = self.h_neigh
        for i in range(state.n):
            if vals[i] == MINE and not any(vals[nb] == MINE for nb in h_neigh[i]):
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        h_neigh = self.h_neigh
        for i in range(state.n):
            if vals[i] == MINE:
                has_m = False
                unks: list[int] = []
                for nb in h_neigh[i]:
                    nv = vals[nb]
                    if nv == MINE:
                        has_m = True
                        break
                    if nv == UNKNOWN:
                        unks.append(nb)
                if not has_m and unks:
                    return unks
        return []
