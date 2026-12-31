"""MV1 Rule [S] Snake: all mines form a single non-self-touching simple path."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import (
    _assign_mask,
    _mask_to_indices,
    _propagate_single_component,
)


class SnakeSConstraint(RuleConstraint):
    """All mines form a single 4-connected simple path (max 4-deg 2, no cycles, connected)."""

    rule_id = RuleId.S
    is_clue_rule = False
    is_expensive = True

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        n = rows * cols
        neigh4_masks = [0] * n
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                m = 0
                if r > 0:
                    m |= 1 << (base - cols + c)
                if r + 1 < rows:
                    m |= 1 << (base + cols + c)
                if c > 0:
                    m |= 1 << (base + c - 1)
                if c + 1 < cols:
                    m |= 1 << (base + c + 1)
                neigh4_masks[base + c] = m
        self.neigh4_masks: list[int] = neigh4_masks

    def propagate(self, state: SolverState) -> bool:
        n = state.n
        if n == 0:
            return True
        mm = state.mine_mask
        sm = state.safe_mask
        unk_m = state.all_mask ^ mm ^ sm
        neigh4_masks = self.neigh4_masks
        need_multi = state.mine_count >= 2 or (
            state.total_mines is not None and state.total_mines >= 2
        )

        # 1. Degree checks on MINE cells
        bits = mm
        while bits:
            lsb = bits & -bits
            i = lsb.bit_length() - 1
            bits ^= lsb
            nb_m = neigh4_masks[i]
            m_deg = (nb_m & mm).bit_count()
            if m_deg > 2:
                return False
            u_m = nb_m & unk_m
            if m_deg == 2:
                if u_m:
                    if not _assign_mask(state, u_m, SAFE):
                        return False
                    unk_m ^= u_m
            elif m_deg == 0 and need_multi:
                if u_m == 0:
                    return False
                if (u_m & (u_m - 1)) == 0:
                    if not state.assign(u_m.bit_length() - 1, MINE):
                        return False
                    return True

        # 2. Build 4-connected MINE components via bitmask flood-fill and detect cycles
        cols = self.cols
        not_cl = state.not_col_last_mask
        comp_id = [-1] * n
        m_comp_masks: list[int] = []
        rem = mm
        while rem:
            seed = rem & -rem
            comp_m = state.flood4(seed, rem)
            rem ^= comp_m
            edges = (comp_m & ((comp_m & not_cl) << 1)).bit_count() + (
                comp_m & (comp_m << cols)
            ).bit_count()
            if edges >= comp_m.bit_count():
                return False
            cid = len(m_comp_masks)
            m_comp_masks.append(comp_m)
            cb = comp_m
            while cb:
                lsb = cb & -cb
                comp_id[lsb.bit_length() - 1] = cid
                cb ^= lsb

        # 3. Forbid UNKNOWN cells that would create degree >= 3 or close a cycle
        if m_comp_masks:
            cand_u = state.expand4(mm) & unk_m
            bad_u = 0
            bits = cand_u
            while bits:
                lsb = bits & -bits
                u = lsb.bit_length() - 1
                bits ^= lsb
                m_nbs = neigh4_masks[u] & mm
                m_deg = m_nbs.bit_count()
                if m_deg >= 3:
                    bad_u |= lsb
                elif m_deg == 2:
                    b1 = m_nbs & -m_nbs
                    b2 = m_nbs ^ b1
                    if comp_id[b1.bit_length() - 1] == comp_id[b2.bit_length() - 1]:
                        bad_u |= lsb
            if bad_u:
                if not _assign_mask(state, bad_u, SAFE):
                    return False
                return True

        # 4. Locked endpoint counting (a simple path has at most 2 endpoints)
        if m_comp_masks and need_multi:
            locked_eps = 0
            open_deg1_single_u = 0
            bits = mm
            while bits:
                lsb = bits & -bits
                i = lsb.bit_length() - 1
                bits ^= lsb
                nb_m = neigh4_masks[i]
                m_deg = (nb_m & mm).bit_count()
                u_m = nb_m & unk_m
                if m_deg == 1:
                    if u_m == 0:
                        locked_eps += 1
                    elif (u_m & (u_m - 1)) == 0:
                        open_deg1_single_u |= u_m
                elif m_deg == 0 and u_m != 0 and (u_m & (u_m - 1)) == 0:
                    locked_eps += 1
            if locked_eps > 2:
                return False
            if locked_eps == 2 and open_deg1_single_u:
                first_u = (open_deg1_single_u & -open_deg1_single_u).bit_length() - 1
                if not state.assign(first_u, MINE):
                    return False
                return True

        # 5. Single-component 4-connectivity pockets + O(V + E) Tarjan articulation points
        if not _propagate_single_component(
            state, state.neigh4, MINE, SAFE, state.total_mines, use_8_conn=False
        ):
            return False

        # Single-exit growth when one partial mine component still needs more mines
        if (
            len(m_comp_masks) == 1
            and state.total_mines is not None
            and state.mine_count < state.total_mines
        ):
            cur_unk = state.all_mask ^ state.mine_mask ^ state.safe_mask
            exits_m = state.expand4(state.mine_mask) & cur_unk
            if exits_m == 0:
                return False
            if (exits_m & (exits_m - 1)) == 0:
                if not state.assign(exits_m.bit_length() - 1, MINE):
                    return False
                return True

        return True

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        mine_total = mm.bit_count()
        if mine_total <= 1:
            return True
        neigh4_masks = self.neigh4_masks
        bits = mm
        while bits:
            lsb = bits & -bits
            if (neigh4_masks[lsb.bit_length() - 1] & mm).bit_count() > 2:
                return False
            bits ^= lsb
        edges = (mm & ((mm & state.not_col_last_mask) << 1)).bit_count() + (
            mm & (mm << self.cols)
        ).bit_count()
        if edges != mine_total - 1:
            return False
        return state.flood4(mm & -mm, mm) == mm

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        mm = state.mine_mask
        if mm == 0:
            return []
        unk_m = state.all_mask ^ mm ^ state.safe_mask
        best_key = (1000, 1000)
        best_exits_m = 0
        rem = mm
        while rem:
            seed = rem & -rem
            comp_m = state.flood4(seed, rem)
            rem ^= comp_m
            exits_m = state.expand4(comp_m) & unk_m
            if exits_m:
                key = (exits_m.bit_count(), comp_m.bit_count())
                if key < best_key:
                    best_key = key
                    best_exits_m = exits_m
        return _mask_to_indices(best_exits_m) if best_exits_m else []
