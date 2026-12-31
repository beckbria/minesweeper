"""Rule [2F] Flowers: exactly 1 mine orthogonally adjacent to any colored-cell mine."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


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

        # Disjoint safe-cell lower bound (mine-capacity upper bound) under [2F]:
        # Each pairwise-disjoint subset of UNKNOWN cells below forces at least
        # `loss` SAFE cells:
        #   1. Colored MINE with 0 mine neighbors and u >= 2 unused unknown neighbors:
        #      at most 1 of those u neighbors can be a mine -> loss >= u - 1.
        #   2. Colored UNKNOWN with 1 mine neighbor and an unused unknown neighbor nb:
        #      {idx, nb} cannot both be mines -> loss >= 1.
        #   3. Colored UNKNOWN with 0 mine neighbors and 2 unused unknown neighbors nb1, nb2:
        #      {idx, nb1, nb2} cannot all be mines -> loss >= 1.
        if state.total_mines is not None and state.unknown_count > 0:
            rem_mines = state.total_mines - state.mine_count
            slack = state.unknown_count - rem_mines
            if slack < 0:
                return False
            used = bytearray(state.n)
            loss = 0
            for idx in self.colored_indices:
                if vals[idx] != MINE:
                    continue
                has_m = False
                unks: list[int] = []
                for nb in neigh4[idx]:
                    nv = vals[nb]
                    if nv == MINE:
                        has_m = True
                        break
                    if nv == UNKNOWN and not used[nb]:
                        unks.append(nb)
                if not has_m and len(unks) >= 2:
                    for nb in unks:
                        used[nb] = 1
                    loss += len(unks) - 1
                    if loss > slack:
                        return False
            for idx in self.colored_indices:
                if vals[idx] != UNKNOWN or used[idx]:
                    continue
                m = 0
                nb_u = -1
                for nb in neigh4[idx]:
                    nv = vals[nb]
                    if nv == MINE:
                        m += 1
                    elif nv == UNKNOWN and not used[nb] and nb_u < 0:
                        nb_u = nb
                if m == 1 and nb_u >= 0:
                    used[idx] = 1
                    used[nb_u] = 1
                    loss += 1
                    if loss > slack:
                        return False
            for idx in self.colored_indices:
                if vals[idx] != UNKNOWN or used[idx]:
                    continue
                m = 0
                nb1 = -1
                nb2 = -1
                for nb in neigh4[idx]:
                    nv = vals[nb]
                    if nv == MINE:
                        m += 1
                        break
                    if nv == UNKNOWN and not used[nb]:
                        if nb1 < 0:
                            nb1 = nb
                        elif nb2 < 0:
                            nb2 = nb
                if m == 0 and nb2 >= 0:
                    used[idx] = 1
                    used[nb1] = 1
                    used[nb2] = 1
                    loss += 1
                    if loss > slack:
                        return False
            if loss == slack:
                for i in range(state.n):
                    if vals[i] == UNKNOWN and not used[i]:
                        if not state.assign(i, MINE):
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
