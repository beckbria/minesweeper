"""Rule [2C] Connected: orthogonal mine regions are rectangles, all mines 8-connected."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import (
    _propagate_single_component,
    _smallest_comp_exits_mask,
)


class Connected2CConstraint(RuleConstraint):
    """(1) Every 4-connected mine region is a rectangle; (2) all mines are 8-connected."""

    rule_id = RuleId.R2C
    is_clue_rule = False
    is_expensive = True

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
        vals = state.vals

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

        # 2. Enforce all mines form a single 8-connected component (bitmask + Tarjan O(V + E))
        return _propagate_single_component(
            state, state.neigh8, MINE, SAFE, state.total_mines, use_8_conn=True
        )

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
        mm = state.mine_mask
        if mm and state.flood8(mm & -mm, mm) != mm:
            unk_m = state.all_mask ^ mm ^ state.safe_mask
            exits = _smallest_comp_exits_mask(state, mm, unk_m, use_8_conn=True)
            if exits:
                return exits
        vals = state.vals
        for a, b, c, d in self.blocks:
            m = sum(1 for x in (a, b, c, d) if vals[x] == MINE)
            if m == 2:
                unks = [x for x in (a, b, c, d) if vals[x] == UNKNOWN]
                if unks:
                    return unks
        return []
