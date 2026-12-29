"""Rule [2F] Flowers: exactly 1 mine orthogonally adjacent to any colored-cell mine."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class Flowers2FConstraint(RuleConstraint):
    """Every mine on a colored cell has exact 1 mine among its 4 orthogonal neighbors."""

    rule_id = RuleId.R2F
    is_clue_rule = False

    def __init__(self, colored_indices: list[int]) -> None:
        self.colored_indices = list(colored_indices)

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        neigh4 = state.neigh4
        for idx in self.colored_indices:
            v = vals[idx]
            if v == SAFE:
                continue
            m = 0
            u = 0
            last_u = -1
            for nb in neigh4[idx]:
                nv = vals[nb]
                if nv == MINE:
                    m += 1
                elif nv == UNKNOWN:
                    u += 1
                    last_u = nb
            if v == MINE:
                if m > 1 or m + u < 1:
                    return False
                if m == 1 and u > 0:
                    for nb in neigh4[idx]:
                        if vals[nb] == UNKNOWN:
                            if not state.assign(nb, SAFE):
                                return False
                elif m == 0 and u == 1:
                    if not state.assign(last_u, MINE):
                        return False
            else:  # UNKNOWN
                if m > 1 or m + u < 1:
                    if not state.assign(idx, SAFE):
                        return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh4 = state.neigh4
        for idx in self.colored_indices:
            if vals[idx] == MINE:
                if sum(1 for nb in neigh4[idx] if vals[nb] == MINE) != 1:
                    return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        neigh4 = state.neigh4
        for idx in self.colored_indices:
            if vals[idx] == MINE:
                m = 0
                unks: list[int] = []
                for nb in neigh4[idx]:
                    nv = vals[nb]
                    if nv == MINE:
                        m += 1
                    elif nv == UNKNOWN:
                        unks.append(nb)
                if m == 0 and unks:
                    return unks
        return []
