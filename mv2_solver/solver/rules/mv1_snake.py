"""MV1 Rule [S] Snake: all mines form a single non-self-touching simple path."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class SnakeSConstraint(RuleConstraint):
    """All mines form a single 4-connected simple path (max 4-deg 2, no cycles, connected)."""

    rule_id = RuleId.S
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols

    def propagate(self, state: SolverState) -> bool:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        need_multi = state.mine_count >= 2 or (
            state.total_mines is not None and state.total_mines >= 2
        )

        # 1. Degree checks on MINE cells
        for i in range(n):
            if vals[i] != MINE:
                continue
            m_deg = 0
            u_nbs: list[int] = []
            for nb in neigh4[i]:
                v = vals[nb]
                if v == MINE:
                    m_deg += 1
                elif v == UNKNOWN:
                    u_nbs.append(nb)
            if m_deg > 2:
                return False
            if m_deg == 2:
                if u_nbs:
                    for nb in u_nbs:
                        if not state.assign(nb, SAFE):
                            return False
                    return True
            elif m_deg == 0 and need_multi:
                if not u_nbs:
                    return False
                if len(u_nbs) == 1:
                    if not state.assign(u_nbs[0], MINE):
                        return False
                    return True

        # 2. Build 4-connected MINE components and detect cycles
        comp_id = [-1] * n
        m_comps: list[list[int]] = []
        for i in range(n):
            if vals[i] == MINE and comp_id[i] == -1:
                cid = len(m_comps)
                stack = [i]
                comp_id[i] = cid
                comp: list[int] = []
                twice_edges = 0
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in neigh4[cur]:
                        if vals[nb] == MINE:
                            twice_edges += 1
                            if comp_id[nb] == -1:
                                comp_id[nb] = cid
                                stack.append(nb)
                if twice_edges // 2 >= len(comp):
                    # Cycle detected!
                    return False
                m_comps.append(comp)

        # 3. Forbid UNKNOWN cells that would create degree >= 3 or close a cycle
        if m_comps:
            assigned_safe = False
            for u in range(n):
                if vals[u] != UNKNOWN:
                    continue
                adj_cids: list[int] = []
                m_deg = 0
                closes_cycle = False
                for nb in neigh4[u]:
                    cid = comp_id[nb]
                    if cid != -1:
                        m_deg += 1
                        if cid in adj_cids:
                            closes_cycle = True
                        else:
                            adj_cids.append(cid)
                if m_deg >= 3 or closes_cycle:
                    if not state.assign(u, SAFE):
                        return False
                    assigned_safe = True
            if assigned_safe:
                return True

        # 4. Locked endpoint counting (a simple path has at most 2 endpoints)
        if m_comps and need_multi:
            locked_eps = 0
            open_deg1: list[tuple[int, list[int]]] = []
            for i in range(n):
                if vals[i] != MINE:
                    continue
                m_deg = 0
                u_nbs = []
                for nb in neigh4[i]:
                    v = vals[nb]
                    if v == MINE:
                        m_deg += 1
                    elif v == UNKNOWN:
                        u_nbs.append(nb)
                if m_deg == 1:
                    if not u_nbs:
                        locked_eps += 1
                    else:
                        open_deg1.append((i, u_nbs))
                elif m_deg == 0 and len(u_nbs) == 1:
                    locked_eps += 1
            if locked_eps > 2:
                return False
            if locked_eps == 2 and open_deg1:
                for _i, u_nbs in open_deg1:
                    if len(u_nbs) == 1:
                        if not state.assign(u_nbs[0], MINE):
                            return False
                        return True

        # 5. 4-connectivity pockets of non-SAFE cells
        p_id = [-1] * n
        pockets: list[list[int]] = []
        mine_pockets: list[int] = []
        for i in range(n):
            if vals[i] != SAFE and p_id[i] == -1:
                pid = len(pockets)
                stack = [i]
                p_id[i] = pid
                p_cells: list[int] = []
                has_mine = False
                while stack:
                    cur = stack.pop()
                    p_cells.append(cur)
                    if vals[cur] == MINE:
                        has_mine = True
                    for nb in neigh4[cur]:
                        if vals[nb] != SAFE and p_id[nb] == -1:
                            p_id[nb] = pid
                            stack.append(nb)
                pockets.append(p_cells)
                if has_mine:
                    mine_pockets.append(pid)

        if len(mine_pockets) >= 2:
            return False

        if len(mine_pockets) == 1:
            star = mine_pockets[0]
            if state.total_mines is not None and len(pockets[star]) < state.total_mines:
                return False
            for pid, p_cells in enumerate(pockets):
                if pid == star:
                    continue
                for idx in p_cells:
                    if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                        return False

            if len(m_comps) >= 2:
                for comp in m_comps:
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
                # Articulation-point forcing inside P*
                anchors = [comp[0] for comp in m_comps]
                anchor0 = anchors[0]
                other_anchors = anchors[1:]
                for u in pockets[star]:
                    if vals[u] != UNKNOWN:
                        continue
                    deg = sum(1 for nb in neigh4[u] if vals[nb] != SAFE)
                    if deg < 2:
                        continue
                    vis = {u, anchor0}
                    st = [anchor0]
                    while st:
                        cur = st.pop()
                        for nb in neigh4[cur]:
                            if nb not in vis and vals[nb] != SAFE:
                                vis.add(nb)
                                st.append(nb)
                    if any(a not in vis for a in other_anchors):
                        if not state.assign(u, MINE):
                            return False
                        return True
            elif (
                len(m_comps) == 1
                and state.total_mines is not None
                and len(m_comps[0]) < state.total_mines
            ):
                exits = set()
                for cur in m_comps[0]:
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
        elif state.total_mines is not None and state.total_mines > 0:
            has_viable = False
            for p_cells in pockets:
                if len(p_cells) >= state.total_mines:
                    has_viable = True
                else:
                    for idx in p_cells:
                        if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                            return False
            if not has_viable:
                return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        first = -1
        mine_total = 0
        twice_edges = 0
        for i in range(n):
            if vals[i] == MINE:
                mine_total += 1
                if first < 0:
                    first = i
                deg = sum(1 for nb in neigh4[i] if vals[nb] == MINE)
                if deg > 2:
                    return False
                twice_edges += deg
        if mine_total <= 1:
            return True
        if twice_edges // 2 != mine_total - 1:
            return False
        vis = {first}
        stack = [first]
        while stack:
            cur = stack.pop()
            for nb in neigh4[cur]:
                if vals[nb] == MINE and nb not in vis:
                    vis.add(nb)
                    stack.append(nb)
        return len(vis) == mine_total

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        n = state.n
        vals = state.vals
        neigh4 = state.neigh4
        best_key = (1000, 1000)
        best_exits: list[int] = []
        visited = [False] * n
        for i in range(n):
            if vals[i] == MINE and not visited[i]:
                stack = [i]
                visited[i] = True
                comp: list[int] = []
                while stack:
                    cur = stack.pop()
                    comp.append(cur)
                    for nb in neigh4[cur]:
                        if vals[nb] == MINE and not visited[nb]:
                            visited[nb] = True
                            stack.append(nb)
                exits: list[int] = []
                seen: set[int] = set()
                for cur in comp:
                    for nb in neigh4[cur]:
                        if vals[nb] == UNKNOWN and nb not in seen:
                            seen.add(nb)
                            exits.append(nb)
                if exits:
                    key = (len(exits), len(comp))
                    if key < best_key:
                        best_key = key
                        best_exits = exits
        return best_exits
