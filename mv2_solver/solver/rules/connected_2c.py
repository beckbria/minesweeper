"""Rule [2C] Connected: orthogonal mine regions are rectangles, all mines 8-connected."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class Connected2CConstraint(RuleConstraint):
    """(1) Every 4-connected mine region is a rectangle; (2) all mines are 8-connected."""

    rule_id = RuleId.R2C
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.blocks: list[tuple[int, int, int, int]] = [
            (
                r * cols + c,
                r * cols + c + 1,
                (r + 1) * cols + c,
                (r + 1) * cols + c + 1,
            )
            for r in range(rows - 1)
            for c in range(cols - 1)
        ]

    def propagate(self, state: SolverState) -> bool:
        n = state.n
        vals = state.vals
        neigh8 = state.neigh8

        # 1. Exact 2x2 rectangle rule: no 2x2 block may have exactly 3 mines
        for a, b, c, d in self.blocks:
            va, vb, vc, vd = vals[a], vals[b], vals[c], vals[d]
            m = (va == MINE) + (vb == MINE) + (vc == MINE) + (vd == MINE)
            s = (va == SAFE) + (vb == SAFE) + (vc == SAFE) + (vd == SAFE)
            u = 4 - m - s
            if m == 3:
                if s == 1:
                    return False
                if u == 1:
                    unk = (
                        a if va == UNKNOWN else (b if vb == UNKNOWN else (c if vc == UNKNOWN else d))
                    )
                    if not state.assign(unk, MINE):
                        return False
                    # Adding a mine can affect 8-connectivity; restart fixpoint pass
                    return True
            elif m == 2 and s == 1 and u == 1:
                unk = (
                    a if va == UNKNOWN else (b if vb == UNKNOWN else (c if vc == UNKNOWN else d))
                )
                if not state.assign(unk, SAFE):
                    return False

        # 2. Partition non-SAFE cells into 8-connected pockets
        p_id = [-1] * n
        pockets: list[list[int]] = []
        mine_pockets: list[int] = []
        for i in range(n):
            if vals[i] != SAFE and p_id[i] == -1:
                pid = len(pockets)
                stack = [i]
                p_id[i] = pid
                cells: list[int] = []
                has_mine = False
                while stack:
                    cur = stack.pop()
                    cells.append(cur)
                    if vals[cur] == MINE:
                        has_mine = True
                    for nb in neigh8[cur]:
                        if vals[nb] != SAFE and p_id[nb] == -1:
                            p_id[nb] = pid
                            stack.append(nb)
                pockets.append(cells)
                if has_mine:
                    mine_pockets.append(pid)

        if len(mine_pockets) >= 2:
            return False

        if len(mine_pockets) == 1:
            star = mine_pockets[0]
            if state.total_mines is not None and len(pockets[star]) < state.total_mines:
                return False
            # Any other pocket cannot contain mines
            for pid, p_cells in enumerate(pockets):
                if pid == star:
                    continue
                for idx in p_cells:
                    if vals[idx] == UNKNOWN:
                        if not state.assign(idx, SAFE):
                            return False
            # Check 8-connected MINE components inside star pocket
            visited = [False] * n
            m_comps: list[list[int]] = []
            for idx in pockets[star]:
                if vals[idx] == MINE and not visited[idx]:
                    stack = [idx]
                    visited[idx] = True
                    comp: list[int] = []
                    while stack:
                        cur = stack.pop()
                        comp.append(cur)
                        for nb in neigh8[cur]:
                            if vals[nb] == MINE and not visited[nb]:
                                visited[nb] = True
                                stack.append(nb)
                    m_comps.append(comp)

            if len(m_comps) >= 2:
                # Single-exit forcing per disconnected mine component
                for comp in m_comps:
                    exits = set()
                    for cur in comp:
                        for nb in neigh8[cur]:
                            if vals[nb] == UNKNOWN:
                                exits.add(nb)
                    if not exits:
                        return False
                    if len(exits) == 1:
                        ex = next(iter(exits))
                        if not state.assign(ex, MINE):
                            return False
                        return True

                # Articulation-point forcing: any UNKNOWN cell whose removal disconnects
                # the mine components inside pocket P* MUST be a mine.
                star_cells = pockets[star]
                anchors = [comp[0] for comp in m_comps]
                anchor0 = anchors[0]
                other_anchors = anchors[1:]
                for u in star_cells:
                    if vals[u] != UNKNOWN:
                        continue
                    deg = sum(1 for nb in neigh8[u] if vals[nb] != SAFE)
                    if deg < 2:
                        continue
                    bfs_vis = {u, anchor0}
                    stack = [anchor0]
                    while stack:
                        cur = stack.pop()
                        for nb in neigh8[cur]:
                            if nb not in bfs_vis and vals[nb] != SAFE:
                                bfs_vis.add(nb)
                                stack.append(nb)
                    if any(a not in bfs_vis for a in other_anchors):
                        if not state.assign(u, MINE):
                            return False
                        return True
        elif state.total_mines is not None and state.total_mines > 0:
            has_viable = False
            for p_cells in pockets:
                if len(p_cells) >= state.total_mines:
                    has_viable = True
                else:
                    for idx in p_cells:
                        if vals[idx] == UNKNOWN:
                            if not state.assign(idx, SAFE):
                                return False
            if not has_viable:
                return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        # 1. No 2x2 block has exactly 3 mines
        for a, b, c, d in self.blocks:
            m = (vals[a] == MINE) + (vals[b] == MINE) + (vals[c] == MINE) + (vals[d] == MINE)
            if m == 3:
                return False
        # 2. All mines form at most 1 8-connected component
        neigh8 = state.neigh8
        first = -1
        mine_total = 0
        for i in range(state.n):
            if vals[i] == MINE:
                mine_total += 1
                if first < 0:
                    first = i
        if mine_total <= 1:
            return True
        vis = {first}
        stack = [first]
        while stack:
            cur = stack.pop()
            for nb in neigh8[cur]:
                if vals[nb] == MINE and nb not in vis:
                    vis.add(nb)
                    stack.append(nb)
        return len(vis) == mine_total

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        n = state.n
        vals = state.vals
        neigh8 = state.neigh8
        visited = [False] * n
        m_comps: list[list[int]] = []
        for i in range(n):
            if vals[i] == MINE and not visited[i]:
                stack = [i]
                visited[i] = True
                comp: list[int] = []
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in neigh8[cur]:
                        if vals[nb] == MINE and not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
                m_comps.append(comp)
        if len(m_comps) >= 2:
            smallest = min(m_comps, key=len)
            exits = []
            seen = set()
            for cur in smallest:
                for nb in neigh8[cur]:
                    if vals[nb] == UNKNOWN and nb not in seen:
                        seen.add(nb)
                        exits.append(nb)
            if exits:
                return exits
        for a, b, c, d in self.blocks:
            m = sum(1 for x in (a, b, c, d) if vals[x] == MINE)
            if m == 2:
                unks = [x for x in (a, b, c, d) if vals[x] == UNKNOWN]
                if unks:
                    return unks
        return []
