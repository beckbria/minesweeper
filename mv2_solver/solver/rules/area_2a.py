"""Rule [2A] Area: clues sum the areas of distinct adjacent 4-connected mine regions."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class Area2AConstraint(RuleConstraint):
    """Each clue equals the sum of areas of distinct 4-connected mine regions touching it orthogonally."""

    rule_id = RuleId.R2A
    is_clue_rule = True

    def __init__(self, clues: list[tuple[int, int]]) -> None:
        self.clues = list(clues)

    def propagate(self, state: SolverState) -> bool:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4

        # 1. Build fresh 4-connected components of MINE cells
        comp_id = [-1] * n
        comp_sizes: list[int] = []
        comp_cells: list[list[int]] = []
        for i in range(n):
            if vals[i] == MINE and comp_id[i] == -1:
                cid = len(comp_sizes)
                stack = [i]
                comp_id[i] = cid
                cells: list[int] = []
                while stack:
                    cur = stack.pop()
                    cells.append(cur)
                    for nb in neigh4[cur]:
                        if vals[nb] == MINE and comp_id[nb] == -1:
                            comp_id[nb] = cid
                            stack.append(nb)
                comp_sizes.append(len(cells))
                comp_cells.append(cells)

        for idx, target in self.clues:
            # Rule 1: target == 0 -> all orthogonal neighbors are SAFE
            if target == 0:
                for nb in neigh4[idx]:
                    if vals[nb] == MINE:
                        return False
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, SAFE):
                            return False
                continue

            adj_cids: set[int] = set()
            for nb in neigh4[idx]:
                cid = comp_id[nb]
                if cid != -1:
                    adj_cids.add(cid)

            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            if min_sum > target:
                return False

            # Rule 2: already satisfied -> close orthogonal neighbors of clue and of touching components
            if min_sum == target:
                for nb in neigh4[idx]:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, SAFE):
                            return False
                for cid in adj_cids:
                    for cell in comp_cells[cid]:
                        for nb in neigh4[cell]:
                            if vals[nb] == UNKNOWN:
                                if not state.assign(nb, SAFE):
                                    return False
                continue

            # Rule 3: merge-exclusion -> forbid any UNKNOWN touching the clue or a touching component
            # if making it a mine would push total connected mine area > target
            candidates: set[int] = set()
            for nb in neigh4[idx]:
                if vals[nb] == UNKNOWN:
                    candidates.add(nb)
            for cid in adj_cids:
                for cell in comp_cells[cid]:
                    for nb in neigh4[cell]:
                        if vals[nb] == UNKNOWN:
                            candidates.add(nb)
            for u in candidates:
                merged = set(adj_cids)
                for nb in neigh4[u]:
                    c2 = comp_id[nb]
                    if c2 != -1:
                        merged.add(c2)
                if 1 + sum(comp_sizes[c] for c in merged) > target:
                    if not state.assign(u, SAFE):
                        return False

            # Rule 4: target > 0 and no adjacent mine yet -> force single unknown exit
            if min_sum == 0:
                unks = [nb for nb in neigh4[idx] if vals[nb] == UNKNOWN]
                if not unks:
                    return False
                if len(unks) == 1:
                    if not state.assign(unks[0], MINE):
                        return False
                    # Topology changed; return early for fresh fixpoint pass!
                    return True

            # Rule 5: reachability upper bound (BFS over MINE|UNKNOWN starting from neigh4[idx])
            visited = [False] * n
            stack = []
            for nb in neigh4[idx]:
                if vals[nb] != SAFE and not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
            reach: list[int] = []
            mines_in_reach = 0
            while stack:
                cur = stack.pop()
                reach.append(cur)
                if vals[cur] == MINE:
                    mines_in_reach += 1
                for nb in neigh4[cur]:
                    if not visited[nb] and vals[nb] != SAFE:
                        visited[nb] = True
                        stack.append(nb)
            max_possible = len(reach)
            if state.total_mines is not None:
                mines_outside = state.mine_count - mines_in_reach
                max_possible = min(max_possible, state.total_mines - mines_outside)
            if max_possible < target:
                return False
            if len(reach) == target:
                assigned_any = False
                for cell in reach:
                    if vals[cell] == UNKNOWN:
                        if not state.assign(cell, MINE):
                            return False
                        assigned_any = True
                if assigned_any:
                    return True

        return True

    def check_complete(self, state: SolverState) -> bool:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        comp_id = [-1] * n
        comp_sizes: list[int] = []
        for i in range(n):
            if vals[i] == MINE and comp_id[i] == -1:
                cid = len(comp_sizes)
                stack = [i]
                comp_id[i] = cid
                sz = 0
                while stack:
                    cur = stack.pop()
                    sz += 1
                    for nb in neigh4[cur]:
                        if vals[nb] == MINE and comp_id[nb] == -1:
                            comp_id[nb] = cid
                            stack.append(nb)
                comp_sizes.append(sz)

        for idx, target in self.clues:
            seen: set[int] = set()
            for nb in neigh4[idx]:
                cid = comp_id[nb]
                if cid != -1:
                    seen.add(cid)
            if sum(comp_sizes[cid] for cid in seen) != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        best_len = 1000
        best_unks: list[int] = []
        for idx, target in self.clues:
            unks = [nb for nb in neigh4[idx] if vals[nb] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks
