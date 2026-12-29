"""Rule [2M] Modulo: clues indicate (mines in surrounding 8 cells) mod 3."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
)


class Modulo2MConstraint(RuleConstraint):
    """Each clue equals the remainder of surrounding mine count divided by 3."""

    rule_id = RuleId.R2M
    is_clue_rule = True

    def __init__(self, clues: list[tuple[int, int]]) -> None:
        for idx, k in clues:
            if k not in (0, 1, 2):
                raise UnsatisfiableBoardError(
                    f"Modulo clue {k} at cell index {idx} is not in {{0, 1, 2}}"
                )
        self.clues = clues

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        for idx, k in self.clues:
            m = 0
            u = 0
            for nb in neigh8[idx]:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1
            valid = [t for t in range(m, m + u + 1) if t % 3 == k]
            if not valid:
                return False
            if u == 0:
                continue
            if len(valid) == 1:
                t = valid[0]
                if t == m:
                    for nb in neigh8[idx]:
                        if vals[nb] == UNKNOWN:
                            if not state.assign(nb, SAFE):
                                return False
                elif t == m + u:
                    for nb in neigh8[idx]:
                        if vals[nb] == UNKNOWN:
                            if not state.assign(nb, MINE):
                                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        for idx, k in self.clues:
            if sum(1 for nb in neigh8[idx] if vals[nb] == MINE) % 3 != k:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        neigh8 = state.neigh8
        best_len = 100
        best_unks: list[int] = []
        for idx, _k in self.clues:
            unks = [nb for nb in neigh8[idx] if vals[nb] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks
