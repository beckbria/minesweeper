"""Rule [2M] Modulo: clues indicate (mines in surrounding 8 cells) mod 3 (composable with [2D])."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
)


def _deviation_scope(rows: int, cols: int, idx: int) -> list[int]:
    r, c = divmod(idx, cols)
    cr = r - 1
    return [
        rr * cols + cc
        for rr in range(cr - 1, cr + 2)
        for cc in range(c - 1, c + 2)
        if 0 <= rr < rows and 0 <= cc < cols
    ]


def _deviation_prime_scope(rows: int, cols: int, idx: int) -> list[int]:
    r, c = divmod(idx, cols)
    return [
        rr * cols + cc
        for rr in (r - 1, r)
        for cc in range(c - 1, c + 2)
        if (rr != r or cc != c) and 0 <= rr < rows and 0 <= cc < cols
    ]


class Modulo2MConstraint(RuleConstraint):
    """Each clue equals the remainder of surrounding mine count divided by 3."""

    rule_id = RuleId.R2M
    is_clue_rule = True
    branch_priority_penalty = 3

    def __init__(
        self,
        clues: list[tuple[int, int]],
        *,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        rows: int = 0,
        cols: int = 0,
    ) -> None:
        for idx, k in clues:
            if k not in (0, 1, 2):
                raise UnsatisfiableBoardError(
                    f"Modulo clue {k} at cell index {idx} is not in {{0, 1, 2}}"
                )
        self.clues = clues
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        if use_deviation:
            self.scopes: list[list[int]] | None = [
                _deviation_scope(rows, cols, idx) for idx, _k in clues
            ]
        elif use_deviation_prime:
            self.scopes = [_deviation_prime_scope(rows, cols, idx) for idx, _k in clues]
        else:
            self.scopes = None

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        scopes = self.scopes
        for ci, (idx, k) in enumerate(self.clues):
            nbs = scopes[ci] if scopes is not None else neigh8[idx]
            m = 0
            u = 0
            for nb in nbs:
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
            lo, hi = valid[0], valid[-1]
            if m == hi:
                for nb in nbs:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, SAFE):
                            return False
            elif m + u == lo:
                for nb in nbs:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        scopes = self.scopes
        for ci, (idx, k) in enumerate(self.clues):
            nbs = scopes[ci] if scopes is not None else neigh8[idx]
            if sum(1 for nb in nbs if vals[nb] == MINE) % 3 != k:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        neigh8 = state.neigh8
        scopes = self.scopes
        best_len = 100
        best_unks: list[int] = []
        for ci, (idx, _k) in enumerate(self.clues):
            nbs = scopes[ci] if scopes is not None else neigh8[idx]
            unks = [nb for nb in nbs if vals[nb] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks
