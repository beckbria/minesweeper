"""Global mine count [R] and Vanilla [V] clue constraints."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class GlobalMineCountConstraint(RuleConstraint):
    """Enforces exact total mine count `[R]` (and optional divisibility)."""

    rule_id = RuleId.R
    is_clue_rule = False

    def __init__(self, total_mines: int, group_size: int | None = None) -> None:
        self.total_mines = total_mines
        self.group_size = group_size

    def propagate(self, state: SolverState) -> bool:
        t = self.total_mines
        if self.group_size is not None and t % self.group_size != 0:
            return False
        m = state.mine_count
        u = state.unknown_count
        if m > t or m + u < t:
            return False
        if u == 0:
            return m == t
        if m == t:
            for i in range(state.n):
                if state.vals[i] == UNKNOWN:
                    if not state.assign(i, SAFE):
                        return False
        elif m + u == t:
            for i in range(state.n):
                if state.vals[i] == UNKNOWN:
                    if not state.assign(i, MINE):
                        return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        return state.mine_count == self.total_mines


class VanillaClueConstraint(RuleConstraint):
    """Enforces standard 8-neighbor mine counts `[V]` for every revealed clue."""

    rule_id = RuleId.V
    is_clue_rule = True

    def __init__(self, clues: list[tuple[int, int]]) -> None:
        # list of (cell_idx, clue_val)
        self.clues = clues

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        for idx, target in self.clues:
            mines = 0
            unknowns = 0
            for nb in neigh8[idx]:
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
                for nb in neigh8[idx]:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, SAFE):
                            return False
            elif mines + unknowns == target:
                for nb in neigh8[idx]:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        for idx, target in self.clues:
            if sum(1 for nb in neigh8[idx] if vals[nb] == MINE) != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        """Prefer unknowns adjacent to the tightest active clue."""
        vals = state.vals
        neigh8 = state.neigh8
        best_slack = 100
        best_unks: list[int] = []
        for idx, target in self.clues:
            mines = 0
            unks: list[int] = []
            for nb in neigh8[idx]:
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
            if score < best_slack:
                best_slack = score
                best_unks = unks
        return best_unks
