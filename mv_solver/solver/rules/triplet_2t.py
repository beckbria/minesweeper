"""Rule [2T] Triplet: no 3 consecutive mines or non-mines in any row or column."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import _assign_mask


class Triplet2TConstraint(RuleConstraint):
    """Forbids 3 consecutive mines and 3 consecutive non-mines horizontally or vertically."""

    rule_id = RuleId.R2T
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.windows: list[tuple[int, int, int]] = []
        h_mask = 0
        for r in range(rows):
            base = r * cols
            for c in range(cols - 2):
                idx = base + c
                self.windows.append((idx, idx + 1, idx + 2))
                h_mask |= 1 << idx
        v_mask = 0
        for r in range(rows - 2):
            base = r * cols
            for c in range(cols):
                idx = base + c
                self.windows.append((idx, idx + cols, idx + 2 * cols))
                v_mask |= 1 << idx
        specs: list[tuple[int, int]] = []
        if h_mask:
            specs.append((1, h_mask))
        if v_mask:
            specs.append((cols, v_mask))
        self._dir_specs: tuple[tuple[int, int], ...] = tuple(specs)

    def propagate(self, state: SolverState) -> bool:
        if not self._dir_specs:
            return True
        mm = state.mine_mask
        sm = state.safe_mask
        um = state.all_mask ^ mm ^ sm
        force_safe = 0
        force_mine = 0

        # 1. O(1) bitmask stencil check for MMM and SSS
        for step, vmask in self._dir_specs:
            step2 = step + step
            m1, m2 = mm >> step, mm >> step2
            s1, s2 = sm >> step, sm >> step2
            if (mm & m1 & m2 & vmask) or (sm & s1 & s2 & vmask):
                return False
            if um:
                u1, u2 = um >> step, um >> step2
                force_safe |= (
                    (um & m1 & m2 & vmask)
                    | ((mm & u1 & m2 & vmask) << step)
                    | ((mm & m1 & u2 & vmask) << step2)
                )
                force_mine |= (
                    (um & s1 & s2 & vmask)
                    | ((sm & u1 & s2 & vmask) << step)
                    | ((sm & s1 & u2 & vmask) << step2)
                )

        if force_safe & force_mine:
            return False
        if force_safe:
            if not _assign_mask(state, force_safe, SAFE):
                return False
        if force_mine:
            if not _assign_mask(state, force_mine, MINE):
                return False
        if force_safe or force_mine:
            return True

        # 2. Disjoint 3-window mine- and safe-budget packing bounds (when total_mines is known)
        if state.total_mines is not None and um:
            rem_m = state.total_mines - state.mine_count
            rem_s = (state.n - state.total_mines) - state.safe_count
            if rem_m < 0 or rem_s < 0:
                return False

            # 2a. Unsatisfied no-SSS windows (each needs >= 1 MINE)
            need_m_2: list[int] = []
            need_m_3: list[int] = []
            # 2b. Unsatisfied no-MMM windows (each needs >= 1 SAFE)
            need_s_2: list[int] = []
            need_s_3: list[int] = []
            for step, vmask in self._dir_specs:
                step2 = step + step
                unsat_m = vmask & ~(mm | (mm >> step) | (mm >> step2))
                while unsat_m:
                    lsb = unsat_m & -unsat_m
                    wm = (lsb | (lsb << step) | (lsb << step2)) & um
                    cnt = wm.bit_count()
                    if cnt == 0:
                        return False
                    if cnt == 2:
                        need_m_2.append(wm)
                    else:
                        need_m_3.append(wm)
                    unsat_m ^= lsb
                unsat_s = vmask & ~(sm | (sm >> step) | (sm >> step2))
                while unsat_s:
                    lsb = unsat_s & -unsat_s
                    wm = (lsb | (lsb << step) | (lsb << step2)) & um
                    cnt = wm.bit_count()
                    if cnt == 0:
                        return False
                    if cnt == 2:
                        need_s_2.append(wm)
                    else:
                        need_s_3.append(wm)
                    unsat_s ^= lsb

            if need_m_2 or need_m_3:
                used = 0
                lb_m = 0
                for wm in need_m_2:
                    if (wm & used) == 0:
                        used |= wm
                        lb_m += 1
                        if lb_m > rem_m:
                            return False
                for wm in need_m_3:
                    if (wm & used) == 0:
                        used |= wm
                        lb_m += 1
                        if lb_m > rem_m:
                            return False
                if lb_m == rem_m:
                    rem_free = um & ~used
                    if rem_free and not _assign_mask(state, rem_free, SAFE):
                        return False
                    if rem_free:
                        return True

            if need_s_2 or need_s_3:
                used = 0
                lb_s = 0
                for wm in need_s_2:
                    if (wm & used) == 0:
                        used |= wm
                        lb_s += 1
                        if lb_s > rem_s:
                            return False
                for wm in need_s_3:
                    if (wm & used) == 0:
                        used |= wm
                        lb_s += 1
                        if lb_s > rem_s:
                            return False
                if lb_s == rem_s:
                    rem_free = um & ~used
                    if rem_free and not _assign_mask(state, rem_free, MINE):
                        return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        sm = state.safe_mask
        for step, vmask in self._dir_specs:
            step2 = step + step
            if (mm & (mm >> step) & (mm >> step2) & vmask) or (
                sm & (sm >> step) & (sm >> step2) & vmask
            ):
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        for a, b, c in self.windows:
            unks = [idx for idx in (a, b, c) if vals[idx] == UNKNOWN]
            if len(unks) == 2:
                return unks
        return []
