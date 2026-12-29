"""MV1 connectivity global rules: [C] Connected and [O] Outside."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


def _find_components(
    n: int,
    vals: list[int],
    neigh: list[list[int]],
    target_val: int,
    subset: list[int] | None = None,
) -> list[list[int]]:
    visited = [False] * n
    comps: list[list[int]] = []
    iterable = subset if subset is not None else range(n)
    for i in iterable:
        if vals[i] == target_val and not visited[i]:
            stack = [i]
            visited[i] = True
            comp: list[int] = []
            while stack:
                cur = stack.pop()
                comp.append(cur)
                for nb in neigh[cur]:
                    if vals[nb] == target_val and not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            comps.append(comp)
    return comps


def _find_pockets(
    n: int,
    vals: list[int],
    neigh: list[list[int]],
    blocked_val: int,
    marker_val: int,
) -> tuple[list[list[int]], list[int]]:
    p_id = [-1] * n
    pockets: list[list[int]] = []
    marked_pockets: list[int] = []
    for i in range(n):
        if vals[i] != blocked_val and p_id[i] == -1:
            pid = len(pockets)
            stack = [i]
            p_id[i] = pid
            cells: list[int] = []
            has_marker = False
            while stack:
                cur = stack.pop()
                cells.append(cur)
                if vals[cur] == marker_val:
                    has_marker = True
                for nb in neigh[cur]:
                    if vals[nb] != blocked_val and p_id[nb] == -1:
                        p_id[nb] = pid
                        stack.append(nb)
            pockets.append(cells)
            if has_marker:
                marked_pockets.append(pid)
    return pockets, marked_pockets


def _propagate_single_component(
    state: SolverState,
    neigh: list[list[int]],
    target_val: int,
    blocked_val: int,
    min_total: int | None,
) -> bool:
    """Enforce that all cells of `target_val` form at most one connected component."""
    n = state.n
    vals = state.vals
    pockets, target_pockets = _find_pockets(n, vals, neigh, blocked_val, target_val)
    if len(target_pockets) >= 2:
        return False

    if len(target_pockets) == 1:
        star = target_pockets[0]
        if min_total is not None and len(pockets[star]) < min_total:
            return False
        for pid, p_cells in enumerate(pockets):
            if pid == star:
                continue
            for idx in p_cells:
                if vals[idx] == UNKNOWN and not state.assign(idx, blocked_val):
                    return False

        comps = _find_components(n, vals, neigh, target_val, subset=pockets[star])
        if len(comps) >= 2:
            # Single-exit forcing per disconnected component
            for comp in comps:
                exits = set()
                for cur in comp:
                    for nb in neigh[cur]:
                        if vals[nb] == UNKNOWN:
                            exits.add(nb)
                if not exits:
                    return False
                if len(exits) == 1:
                    ex = next(iter(exits))
                    if not state.assign(ex, target_val):
                        return False
                    return True
            # Articulation-point forcing inside star pocket
            anchors = [comp[0] for comp in comps]
            anchor0 = anchors[0]
            other_anchors = anchors[1:]
            for u in pockets[star]:
                if vals[u] != UNKNOWN:
                    continue
                deg = sum(1 for nb in neigh[u] if vals[nb] != blocked_val)
                if deg < 2:
                    continue
                bfs_vis = {u, anchor0}
                stack = [anchor0]
                while stack:
                    cur = stack.pop()
                    for nb in neigh[cur]:
                        if nb not in bfs_vis and vals[nb] != blocked_val:
                            bfs_vis.add(nb)
                            stack.append(nb)
                if any(a not in bfs_vis for a in other_anchors):
                    if not state.assign(u, target_val):
                        return False
                    return True
    elif min_total is not None and min_total > 0:
        has_viable = False
        for p_cells in pockets:
            if len(p_cells) >= min_total:
                has_viable = True
            else:
                for idx in p_cells:
                    if vals[idx] == UNKNOWN and not state.assign(idx, blocked_val):
                        return False
        if not has_viable:
            return False
    return True


class ConnectedCConstraint(RuleConstraint):
    """MV1 `[C]` Connected: all mines form a single 8-connected component."""

    rule_id = RuleId.C
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols

    def propagate(self, state: SolverState) -> bool:
        return _propagate_single_component(
            state, state.neigh8, MINE, SAFE, state.total_mines
        )

    def check_complete(self, state: SolverState) -> bool:
        comps = _find_components(state.n, state.vals, state.neigh8, MINE)
        return len(comps) <= 1

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        neigh = state.neigh8
        comps = _find_components(state.n, vals, neigh, MINE)
        if len(comps) >= 2:
            smallest = min(comps, key=len)
            exits: list[int] = []
            seen: set[int] = set()
            for cur in smallest:
                for nb in neigh[cur]:
                    if vals[nb] == UNKNOWN and nb not in seen:
                        seen.add(nb)
                        exits.append(nb)
            if exits:
                return exits
        return []


class OutsideOConstraint(RuleConstraint):
    """MV1 `[O]` Outside: all non-mines are 4-connected; all mines 4-connect to border."""

    rule_id = RuleId.O
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.border: set[int] = {
            r * cols + c
            for r in range(rows)
            for c in range(cols)
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1
        }
        self.border_list: list[int] = sorted(self.border)

    def propagate(self, state: SolverState) -> bool:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4

        # 1. All SAFE cells form a single 4-connected component
        min_safe = (n - state.total_mines) if state.total_mines is not None else None
        if not _propagate_single_component(state, neigh4, SAFE, MINE, min_safe):
            return False

        # 2. All MINE cells must be 4-connected to the board border through non-SAFE cells
        reach = [False] * n
        stack: list[int] = []
        for b in self.border_list:
            if vals[b] != SAFE:
                reach[b] = True
                stack.append(b)
        while stack:
            cur = stack.pop()
            for nb in neigh4[cur]:
                if not reach[nb] and vals[nb] != SAFE:
                    reach[nb] = True
                    stack.append(nb)
        for i in range(n):
            if not reach[i]:
                if vals[i] == MINE:
                    return False
                if vals[i] == UNKNOWN and not state.assign(i, SAFE):
                    return False

        # 3. For each 4-connected MINE component not yet touching the border:
        #    single-exit forcing and articulation-point forcing to border.
        m_comps = _find_components(n, vals, neigh4, MINE)
        border = self.border
        for comp in m_comps:
            if any(idx in border for idx in comp):
                continue
            exits = set()
            for cur in comp:
                for nb in neigh4[cur]:
                    if vals[nb] == UNKNOWN:
                        exits.add(nb)
            if not exits:
                return False
            if len(exits) == 1:
                ex = next(iter(exits))
                if not state.assign(ex, MINE):
                    return False
                return True

            # Articulation point: any UNKNOWN whose removal disconnects `comp` from border
            anchor = comp[0]
            # Restrict candidates to UNKNOWN cells reachable from border (already guaranteed)
            # that have degree >= 2 in non-SAFE graph.
            for u in range(n):
                if vals[u] != UNKNOWN:
                    continue
                deg = sum(1 for nb in neigh4[u] if vals[nb] != SAFE)
                if deg < 2:
                    continue
                vis = {u, anchor}
                st = [anchor]
                reached_border = False
                while st:
                    cur = st.pop()
                    if cur in border:
                        reached_border = True
                        break
                    for nb in neigh4[cur]:
                        if nb not in vis and vals[nb] != SAFE:
                            vis.add(nb)
                            st.append(nb)
                if not reached_border:
                    if not state.assign(u, MINE):
                        return False
                    return True
        return True

    def check_complete(self, state: SolverState) -> bool:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        # 1. All SAFE cells form <= 1 4-connected component
        if len(_find_components(n, vals, neigh4, SAFE)) > 1:
            return False
        # 2. Every MINE 4-component touches the border
        for comp in _find_components(n, vals, neigh4, MINE):
            if not any(idx in self.border for idx in comp):
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        neigh4 = state.neigh4
        border = self.border
        # Prioritize exits of interior mine components first
        interior = [
            c
            for c in _find_components(state.n, vals, neigh4, MINE)
            if not any(idx in border for idx in c)
        ]
        if interior:
            best = min(interior, key=len)
            exits: list[int] = []
            seen: set[int] = set()
            for cur in best:
                for nb in neigh4[cur]:
                    if vals[nb] == UNKNOWN and nb not in seen:
                        seen.add(nb)
                        exits.append(nb)
            if exits:
                return exits
        s_comps = _find_components(state.n, vals, neigh4, SAFE)
        if len(s_comps) >= 2:
            best_s = min(s_comps, key=len)
            exits = []
            seen = set()
            for cur in best_s:
                for nb in neigh4[cur]:
                    if vals[nb] == UNKNOWN and nb not in seen:
                        seen.add(nb)
                        exits.append(nb)
            if exits:
                return exits
        return []
