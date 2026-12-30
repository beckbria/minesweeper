"""Rule [2D] Deviation: clues count mines in the 3x3 area centered on the cell above."""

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


class Deviation2DConstraint(RuleConstraint):
    """Each clue at `(r, c)` counts mines in the 3x3 window centered on `(r - 1, c)`."""

    rule_id = RuleId.R2D
    is_clue_rule = True

    def __init__(self, rows: int, cols: int, clues: list[tuple[int, int]]) -> None:
        self.clues: list[tuple[list[int], int]] = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            cr = r - 1
            scope = [
                rr * cols + cc
                for rr in range(cr - 1, cr + 2)
                for cc in range(c - 1, c + 2)
                if 0 <= rr < rows and 0 <= cc < cols
            ]
            if not (0 <= target <= len(scope)):
                raise UnsatisfiableBoardError(
                    f"Deviation clue {target} at ({r}, {c}) out of range [0, {len(scope)}]"
                )
            self.clues.append((scope, target))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        for scope, target in self.clues:
            mines = 0
            unknowns = 0
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    mines += 1
                elif v == UNKNOWN:
                    unknowns += 1
            if mines > target or mines + unknowns < target:
                return False
            if unknowns == 0:
                continue
            if mines == target:
                for nb in scope:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, SAFE):
                            return False
            elif mines + unknowns == target:
                for nb in scope:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for scope, target in self.clues:
            if sum(1 for nb in scope if vals[nb] == MINE) != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_score = 100
        best_unks: list[int] = []
        for scope, target in self.clues:
            mines = 0
            unks: list[int] = []
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    mines += 1
                elif v == UNKNOWN:
                    unks.append(nb)
            if not unks:
                continue
            rem = target - mines
            slack = min(rem, len(unks) - rem)
            score = len(unks) * 2 + slack
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class DeviationPrime2DConstraint(Deviation2DConstraint):
    """Rule [2D'] Deviation': clues count mines in the surrounding 3x3 area excluding the bottom row."""

    rule_id = RuleId.R2D_PRIME
    is_clue_rule = True

    def __init__(self, rows: int, cols: int, clues: list[tuple[int, int]]) -> None:
        self.clues = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            scope = [
                rr * cols + cc
                for rr in (r - 1, r)
                for cc in range(c - 1, c + 2)
                if (rr != r or cc != c) and 0 <= rr < rows and 0 <= cc < cols
            ]
            if not (0 <= target <= len(scope)):
                raise UnsatisfiableBoardError(
                    f"Deviation' clue {target} at ({r}, {c}) out of range [0, {len(scope)}]"
                )
            self.clues.append((scope, target))
