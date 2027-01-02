"""Rule [2S] Segment: each row contains exactly one consecutive segment of mines."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import _assign_mask


def _liar_can_mask(state: SolverState, liar_target: str | None) -> int:
    """Return bitmask of cells eligible to hold `[2L]`/`[2L']` `'O'`, or `-1` if inactive."""
    if liar_target == "sec" and state.sec_n == state.n:
        return state.all_mask ^ state.sec_safe_mask
    if liar_target == "tert" and state.tert_n == state.n:
        return state.all_mask ^ state.tert_safe_mask
    return -1


class Segment2SConstraint(RuleConstraint):
    """Each row has a single non-empty contiguous horizontal segment of mines."""

    rule_id = RuleId.R2S
    is_clue_rule = False

    def __init__(
        self, rows: int, cols: int, *, liar_target: str | None = None
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.liar_target = liar_target
        self.full_mask = (1 << cols) - 1
        # All non-empty intervals (lo, hi, length, bitmask) inclusive for one row
        self.intervals: list[tuple[int, int, int, int]] = [
            (lo, hi, hi - lo + 1, ((1 << (hi - lo + 1)) - 1) << lo)
            for lo in range(cols)
            for hi in range(lo, cols)
        ]

    def _filter_row(
        self, state: SolverState, r: int, can_liar_all: int
    ) -> list[tuple[int, int, int, int]]:
        cols = self.cols
        shift = r * cols
        full_mask = self.full_mask
        m_mask = (state.mine_mask >> shift) & full_mask
        s_mask = (state.safe_mask >> shift) & full_mask
        if can_liar_all >= 0:
            can_row = (can_liar_all >> shift) & full_mask
            if not can_row:
                return []
            return [
                iv
                for iv in self.intervals
                if (iv[3] & m_mask) == m_mask
                and (iv[3] & s_mask) == 0
                and ((full_mask ^ iv[3]) & can_row) != 0
            ]
        return [
            iv
            for iv in self.intervals
            if (iv[3] & m_mask) == m_mask and (iv[3] & s_mask) == 0
        ]

    def _apply_intersection(
        self, state: SolverState, r: int, valid: list[tuple[int, int, int, int]]
    ) -> bool:
        cols = self.cols
        shift = r * cols
        full_mask = self.full_mask
        all_on = full_mask
        any_on = 0
        for _lo, _hi, _l, mask in valid:
            all_on &= mask
            any_on |= mask
        um_row = ((state.all_mask ^ state.mine_mask ^ state.safe_mask) >> shift) & full_mask
        force_m = (all_on & um_row) << shift
        if force_m and not _assign_mask(state, force_m, MINE):
            return False
        force_s = ((full_mask ^ any_on) & um_row) << shift
        if force_s and not _assign_mask(state, force_s, SAFE):
            return False
        return True

    def propagate(self, state: SolverState) -> bool:
        can_liar_all = _liar_can_mask(state, self.liar_target)
        row_valid: list[list[tuple[int, int, int, int]]] = []
        row_min_len: list[int] = []
        row_max_len: list[int] = []

        # Pass 1: per-row exact interval intersection
        for r in range(self.rows):
            valid = self._filter_row(state, r, can_liar_all)
            if not valid:
                return False
            if not self._apply_intersection(state, r, valid):
                return False
            row_valid.append(valid)
            row_min_len.append(min(iv[2] for iv in valid))
            row_max_len.append(max(iv[2] for iv in valid))

        # Pass 2: sound global mine-count coupling across rows
        total = state.total_mines
        if total is not None:
            sum_min = sum(row_min_len)
            sum_max = sum(row_max_len)
            if total < sum_min or total > sum_max:
                return False
            for r in range(self.rows):
                lo_len = total - (sum_max - row_max_len[r])
                hi_len = total - (sum_min - row_min_len[r])
                if lo_len > row_min_len[r] or hi_len < row_max_len[r]:
                    filtered = [iv for iv in row_valid[r] if lo_len <= iv[2] <= hi_len]
                    if not filtered:
                        return False
                    prev_mark = state.mark()
                    if not self._apply_intersection(state, r, filtered):
                        return False
                    if state.mark() > prev_mark:
                        # Row domain tightened; return early so next fixpoint pass rebuilds all row bounds
                        return True
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        cols = self.cols
        for r in range(self.rows):
            base = r * cols
            mine_cols = [c for c in range(cols) if vals[base + c] == MINE]
            if not mine_cols:
                return False
            if mine_cols[-1] - mine_cols[0] + 1 != len(mine_cols):
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        cols = self.cols
        can_liar_all = _liar_can_mask(state, self.liar_target)
        best_count = 1000
        best_unks: list[int] = []
        for r in range(self.rows):
            valid = self._filter_row(state, r, can_liar_all)
            if len(valid) > 1 and len(valid) < best_count:
                base = r * cols
                unks = [base + c for c in range(cols) if vals[base + c] == UNKNOWN]
                if unks:
                    best_count = len(valid)
                    best_unks = unks
        return best_unks


def _valid_segment_prime_mask(mask: int, cols: int) -> bool:
    """Return True iff no two circularly consecutive mine runs in `mask` have equal length."""
    first_len = 0
    prev_len = 0
    cur_len = 0
    run_count = 0
    for c in range(cols):
        if (mask >> c) & 1:
            cur_len += 1
        elif cur_len:
            if cur_len == prev_len:
                return False
            if run_count == 0:
                first_len = cur_len
            prev_len = cur_len
            run_count += 1
            cur_len = 0
    if cur_len:
        if cur_len == prev_len:
            return False
        if run_count == 0:
            first_len = cur_len
        prev_len = cur_len
        run_count += 1
    if run_count >= 2 and prev_len == first_len:
        return False
    return True


class SegmentPrime2SConstraint(RuleConstraint):
    """Rule [2S'] Segment': no two circularly consecutive mine segments in the same row have equal length."""

    rule_id = RuleId.R2S_PRIME
    is_clue_rule = False

    def __init__(
        self, rows: int, cols: int, *, liar_target: str | None = None
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.liar_target = liar_target
        self.full_mask = (1 << cols) - 1
        self.valid_masks: list[tuple[int, int]] = [
            (mask, mask.bit_count())
            for mask in range(1 << cols)
            if _valid_segment_prime_mask(mask, cols)
        ]

    def _filter_row(
        self, state: SolverState, r: int, can_liar_all: int
    ) -> list[tuple[int, int]]:
        cols = self.cols
        shift = r * cols
        full_mask = self.full_mask
        m_mask = (state.mine_mask >> shift) & full_mask
        s_mask = (state.safe_mask >> shift) & full_mask
        if can_liar_all >= 0:
            can_row = (can_liar_all >> shift) & full_mask
            if not can_row:
                return []
            return [
                (mask, cnt)
                for mask, cnt in self.valid_masks
                if (mask & m_mask) == m_mask
                and (mask & s_mask) == 0
                and ((full_mask ^ mask) & can_row) != 0
            ]
        return [
            (mask, cnt)
            for mask, cnt in self.valid_masks
            if (mask & m_mask) == m_mask and (mask & s_mask) == 0
        ]

    def _apply_masks(
        self, state: SolverState, r: int, valid: list[tuple[int, int]]
    ) -> bool:
        cols = self.cols
        shift = r * cols
        full_mask = self.full_mask
        all_on = full_mask
        any_on = 0
        for mask, _cnt in valid:
            all_on &= mask
            any_on |= mask
        um_row = ((state.all_mask ^ state.mine_mask ^ state.safe_mask) >> shift) & full_mask
        force_m = (all_on & um_row) << shift
        if force_m and not _assign_mask(state, force_m, MINE):
            return False
        force_s = ((full_mask ^ any_on) & um_row) << shift
        if force_s and not _assign_mask(state, force_s, SAFE):
            return False
        return True

    def propagate(self, state: SolverState) -> bool:
        can_liar_all = _liar_can_mask(state, self.liar_target)
        row_valid: list[list[tuple[int, int]]] = []
        row_min: list[int] = []
        row_max: list[int] = []

        for r in range(self.rows):
            valid = self._filter_row(state, r, can_liar_all)
            if not valid:
                return False
            if not self._apply_masks(state, r, valid):
                return False
            row_valid.append(valid)
            row_min.append(min(cnt for _m, cnt in valid))
            row_max.append(max(cnt for _m, cnt in valid))

        total = state.total_mines
        if total is not None:
            sum_min = sum(row_min)
            sum_max = sum(row_max)
            if total < sum_min or total > sum_max:
                return False
            for r in range(self.rows):
                lo_r = total - (sum_max - row_max[r])
                hi_r = total - (sum_min - row_min[r])
                if lo_r > row_min[r] or hi_r < row_max[r]:
                    filtered = [mc for mc in row_valid[r] if lo_r <= mc[1] <= hi_r]
                    if not filtered:
                        return False
                    prev_mark = state.mark()
                    if not self._apply_masks(state, r, filtered):
                        return False
                    if state.mark() > prev_mark:
                        return True
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        cols = self.cols
        for r in range(self.rows):
            base = r * cols
            mask = 0
            for c in range(cols):
                if vals[base + c] == MINE:
                    mask |= 1 << c
            if not _valid_segment_prime_mask(mask, cols):
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        cols = self.cols
        can_liar_all = _liar_can_mask(state, self.liar_target)
        best_count = 10_000
        best_unks: list[int] = []
        for r in range(self.rows):
            valid = self._filter_row(state, r, can_liar_all)
            if 1 < len(valid) < best_count:
                base = r * cols
                unks = [base + c for c in range(cols) if vals[base + c] == UNKNOWN]
                if unks:
                    best_count = len(valid)
                    best_unks = unks
        return best_unks
