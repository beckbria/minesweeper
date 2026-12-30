"""Rule [2G] Group: every 4-connected mine region has exact size 4."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState

GROUP_SIZE = 4
GROUP_PRIME_SIZE = 3


class Group2GConstraint(RuleConstraint):
    """Enforces that every orthogonally connected component of mines has size 4.

    Diagonal touching between distinct size-4 mine regions is allowed.
    """

    rule_id = RuleId.R2G
    is_clue_rule = False

    def __init__(self, group_size: int = GROUP_SIZE) -> None:
        self.group_size = group_size

    def propagate(self, state: SolverState) -> bool:
        k = self.group_size
        if state.total_mines is not None and state.total_mines % k != 0:
            return False
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4

        # 1. Identify all 4-connected components of MINE cells
        comp_id = [-1] * n
        comp_sizes: list[int] = []
        comp_cells_list: list[list[int]] = []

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
                size = len(cells)
                if size > k:
                    return False
                comp_sizes.append(size)
                comp_cells_list.append(cells)

        # 2. Close completed components (size == k) -> all orthogonal neighbors are SAFE
        for cid, size in enumerate(comp_sizes):
            if size == k:
                for cur in comp_cells_list[cid]:
                    for nb in neigh4[cur]:
                        if vals[nb] == UNKNOWN:
                            if not state.assign(nb, SAFE):
                                return False

        # 3. Forbid any UNKNOWN cell whose orthogonal mine neighbors would merge to > k
        if comp_sizes:
            for u in range(n):
                if vals[u] != UNKNOWN:
                    continue
                adj_sum = 1
                seen_cids: list[int] = []
                for nb in neigh4[u]:
                    cid = comp_id[nb]
                    if cid != -1 and cid not in seen_cids:
                        seen_cids.append(cid)
                        adj_sum += comp_sizes[cid]
                if adj_sum > k:
                    if not state.assign(u, SAFE):
                        return False

        # 4. For each incomplete component (size < k), compute reachable MINE|UNKNOWN size
        #    and forced single-exit growth.
        for cid, size in enumerate(comp_sizes):
            if size == k:
                continue
            unk_border: list[int] = []
            seen_b = set()
            for cur in comp_cells_list[cid]:
                for nb in neigh4[cur]:
                    if vals[nb] == UNKNOWN and nb not in seen_b:
                        seen_b.add(nb)
                        unk_border.append(nb)
            if not unk_border:
                return False
            if len(unk_border) == 1:
                if not state.assign(unk_border[0], MINE):
                    return False
                # Component grew/merged; return early so next fixpoint pass rebuilds fresh components!
                return True

            # Flood-fill reachable non-SAFE cells starting from this component
            # (Note: incompatible UNKNOWN cells were already marked SAFE in step 3!)
            visited = [False] * n
            stack = list(comp_cells_list[cid])
            for c_idx in stack:
                visited[c_idx] = True
            reach: list[int] = []
            while stack:
                cur = stack.pop()
                reach.append(cur)
                for nb in neigh4[cur]:
                    if not visited[nb] and vals[nb] != SAFE:
                        visited[nb] = True
                        stack.append(nb)
            if len(reach) < k:
                return False
            if len(reach) == k:
                for c_idx in reach:
                    if vals[c_idx] == UNKNOWN:
                        if not state.assign(c_idx, MINE):
                            return False
                # Component is now complete; return early so next fixpoint pass rebuilds fresh components!
                return True

        # 5. Dead-pocket elimination + global packing upper bound
        p_visited = [False] * n
        max_packable = 0
        for i in range(n):
            if vals[i] != SAFE and not p_visited[i]:
                stack = [i]
                p_visited[i] = True
                pocket: list[int] = []
                has_mine = False
                while stack:
                    cur = stack.pop()
                    pocket.append(cur)
                    if vals[cur] == MINE:
                        has_mine = True
                    for nb in neigh4[cur]:
                        if vals[nb] != SAFE and not p_visited[nb]:
                            p_visited[nb] = True
                            stack.append(nb)
                psize = len(pocket)
                if psize < k:
                    if has_mine:
                        return False
                    for c_idx in pocket:
                        if vals[c_idx] == UNKNOWN:
                            if not state.assign(c_idx, SAFE):
                                return False
                else:
                    max_packable += k * (psize // k)

        if state.total_mines is not None and max_packable < state.total_mines:
            return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.group_size
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        visited = [False] * n
        for i in range(n):
            if vals[i] == MINE and not visited[i]:
                stack = [i]
                visited[i] = True
                size = 0
                while stack:
                    cur = stack.pop()
                    size += 1
                    for nb in neigh4[cur]:
                        if vals[nb] == MINE and not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
                if size != k:
                    return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        """Prioritize unknowns orthogonally adjacent to incomplete mine groups."""
        k = self.group_size
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        visited = [False] * n
        best_key = (1000, 1000)
        best_exits: list[int] = []
        for i in range(n):
            if vals[i] == MINE and not visited[i]:
                stack = [i]
                visited[i] = True
                cells: list[int] = []
                while stack:
                    cur = stack.pop()
                    cells.append(cur)
                    for nb in neigh4[cur]:
                        if vals[nb] == MINE and not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
                if len(cells) < k:
                    exits: list[int] = []
                    seen = set()
                    for cur in cells:
                        for nb in neigh4[cur]:
                            if vals[nb] == UNKNOWN and nb not in seen:
                                seen.add(nb)
                                exits.append(nb)
                    if exits:
                        key = (len(exits), k - len(cells))
                        if key < best_key:
                            best_key = key
                            best_exits = exits
        return best_exits


class DualDConstraint(Group2GConstraint):
    """MV1 `[D]` Dual: every 4-connected mine region has exact size 2 (diagonal allowed)."""

    rule_id = RuleId.D
    is_clue_rule = False

    def __init__(self) -> None:
        super().__init__(group_size=2)


class GroupPrime2GConstraint(Group2GConstraint):
    """Rule [2G'] Group': every 4-connected mine region has exact size 3 (diagonal allowed)."""

    rule_id = RuleId.R2G_PRIME
    is_clue_rule = False

    def __init__(self) -> None:
        super().__init__(group_size=GROUP_PRIME_SIZE)
