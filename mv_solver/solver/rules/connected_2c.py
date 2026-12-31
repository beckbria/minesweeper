"""Rule [2C] Connected: orthogonal mine regions are rectangles, all mines 8-connected."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import (
    _assign_mask,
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
        tl = 0
        for r in range(rows - 1):
            base = r * cols
            for c in range(cols - 1):
                tl |= 1 << (base + c)
        self.valid_tl_mask: int = tl

    def propagate(self, state: SolverState) -> bool:
        # 1. Exact 2x2 rectangle rule in O(1) bitops: no 2x2 block may have exactly 3 mines
        tl = self.valid_tl_mask
        if tl:
            cols = self.cols
            mm = state.mine_mask
            sm = state.safe_mask
            um = state.all_mask ^ mm ^ sm
            a_m, b_m, c_m, d_m = mm, mm >> 1, mm >> cols, mm >> (cols + 1)
            a_s, b_s, c_s, d_s = sm, sm >> 1, sm >> cols, sm >> (cols + 1)
            if (
                (a_s & b_m & c_m & d_m)
                | (a_m & b_s & c_m & d_m)
                | (a_m & b_m & c_s & d_m)
                | (a_m & b_m & c_m & d_s)
            ) & tl:
                return False
            if um:
                a_u, b_u, c_u, d_u = um, um >> 1, um >> cols, um >> (cols + 1)
                force_mine = (
                    (a_u & b_m & c_m & d_m & tl)
                    | ((a_m & b_u & c_m & d_m & tl) << 1)
                    | ((a_m & b_m & c_u & d_m & tl) << cols)
                    | ((a_m & b_m & c_m & d_u & tl) << (cols + 1))
                )
                force_safe = (
                    (a_u & ((b_s & c_m & d_m) | (b_m & c_s & d_m) | (b_m & c_m & d_s)) & tl)
                    | (
                        (b_u & ((a_s & c_m & d_m) | (a_m & c_s & d_m) | (a_m & c_m & d_s)) & tl)
                        << 1
                    )
                    | (
                        (c_u & ((a_s & b_m & d_m) | (a_m & b_s & d_m) | (a_m & b_m & d_s)) & tl)
                        << cols
                    )
                    | (
                        (d_u & ((a_s & b_m & c_m) | (a_m & b_s & c_m) | (a_m & b_m & c_s)) & tl)
                        << (cols + 1)
                    )
                )
                if force_mine & force_safe:
                    return False
                if force_mine:
                    if not _assign_mask(state, force_mine, MINE):
                        return False
                    # Adding mines can affect 8-connectivity; restart fixpoint pass
                    return True
                if force_safe and not _assign_mask(state, force_safe, SAFE):
                    return False

        # 2. Enforce all mines form a single 8-connected component (bitmask + Tarjan O(V + E))
        return _propagate_single_component(
            state, state.neigh8, MINE, SAFE, state.total_mines, use_8_conn=True
        )

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        # 1. No 2x2 block has exactly 3 mines
        tl = self.valid_tl_mask
        if tl and mm:
            cols = self.cols
            sm = state.safe_mask
            a_m, b_m, c_m, d_m = mm, mm >> 1, mm >> cols, mm >> (cols + 1)
            a_s, b_s, c_s, d_s = sm, sm >> 1, sm >> cols, sm >> (cols + 1)
            if (
                (a_s & b_m & c_m & d_m)
                | (a_m & b_s & c_m & d_m)
                | (a_m & b_m & c_s & d_m)
                | (a_m & b_m & c_m & d_s)
            ) & tl:
                return False
        # 2. All mines form at most 1 8-connected component
        if mm and state.flood8(mm & -mm, mm) != mm:
            return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        mm = state.mine_mask
        if mm and state.flood8(mm & -mm, mm) != mm:
            unk_m = state.all_mask ^ mm ^ state.safe_mask
            exits = _smallest_comp_exits_mask(state, mm, unk_m, use_8_conn=True)
            if exits:
                return exits
        vals = state.vals
        for a, b, c, d in self.blocks:
            m = (vals[a] == MINE) + (vals[b] == MINE) + (vals[c] == MINE) + (vals[d] == MINE)
            if m == 2:
                unks = [x for x in (a, b, c, d) if vals[x] == UNKNOWN]
                if unks:
                    return unks
        return []
