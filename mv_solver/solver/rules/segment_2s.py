"""Rule [2S] Segment: each row contains exactly one consecutive segment of mines."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class Segment2SConstraint(RuleConstraint):
    """Each row has a single non-empty contiguous horizontal segment of mines."""

    rule_id = RuleId.R2S
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        # All non-empty intervals (lo, hi, length) inclusive for one row
        self.intervals: list[tuple[int, int, int]] = [
            (lo, hi, hi - lo + 1)
            for lo in range(cols)
            for hi in range(lo, cols)
        ]

    def _filter_row(self, vals: list[int], r: int) -> list[tuple[int, int, int]]:
        cols = self.cols
        base = r * cols
        req_mines = [c for c in range(cols) if vals[base + c] == MINE]
        forb_safes = [c for c in range(cols) if vals[base + c] == SAFE]
        if req_mines:
            m_min = req_mines[0]
            m_max = req_mines[-1]
        else:
            m_min = cols
            m_max = -1

        valid: list[tuple[int, int, int]] = []
        for lo, hi, length in self.intervals:
            if req_mines and (lo > m_min or hi < m_max):
                continue
            if any(lo <= sc <= hi for sc in forb_safes):
                continue
            valid.append((lo, hi, length))
        return valid

    def _apply_intersection(
        self, state: SolverState, r: int, valid: list[tuple[int, int, int]]
    ) -> bool:
        cols = self.cols
        base = r * cols
        vals = state.vals
        common_lo = max(lo for lo, _hi, _l in valid)
        common_hi = min(hi for _lo, hi, _l in valid)
        reach_lo = min(lo for lo, _hi, _l in valid)
        reach_hi = max(hi for _lo, hi, _l in valid)

        for c in range(common_lo, common_hi + 1):
            if vals[base + c] == UNKNOWN:
                if not state.assign(base + c, MINE):
                    return False
        for c in range(cols):
            if (c < reach_lo or c > reach_hi) and vals[base + c] == UNKNOWN:
                if not state.assign(base + c, SAFE):
                    return False
        return True

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        row_valid: list[list[tuple[int, int, int]]] = []
        row_min_len: list[int] = []
        row_max_len: list[int] = []

        # Pass 1: per-row exact interval intersection
        for r in range(self.rows):
            valid = self._filter_row(vals, r)
            if not valid:
                return False
            if not self._apply_intersection(state, r, valid):
                return False
            row_valid.append(valid)
            row_min_len.append(min(length for _lo, _hi, length in valid))
            row_max_len.append(max(length for _lo, _hi, length in valid))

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
        best_count = 1000
        best_unks: list[int] = []
        for r in range(self.rows):
            valid = self._filter_row(vals, r)
            if len(valid) > 1 and len(valid) < best_count:
                base = r * cols
                unks = [base + c for c in range(cols) if vals[base + c] == UNKNOWN]
                if unks:
                    best_count = len(valid)
                    best_unks = unks
        return best_unks


def _valid_segment_prime_mask(mask: int, cols: int) -> bool:
    """Return True iff no two consecutive mine runs in `mask` have equal length."""
    prev_len = 0
    cur_len = 0
    for c in range(cols):
        if (mask >> c) & 1:
            cur_len += 1
        elif cur_len:
            if cur_len == prev_len:
                return False
            prev_len = cur_len
            cur_len = 0
    if cur_len and cur_len == prev_len:
        return False
    return True


class SegmentPrime2SConstraint(RuleConstraint):
    """Rule [2S'] Segment': no two consecutive mine segments in the same row have equal length."""

    rule_id = RuleId.R2S_PRIME
    is_clue_rule = False

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        self.full_mask = (1 << cols) - 1
        self.valid_masks: list[tuple[int, int]] = [
            (mask, mask.bit_count())
            for mask in range(1 << cols)
            if _valid_segment_prime_mask(mask, cols)
        ]

    def _filter_row(self, vals: list[int], r: int) -> list[tuple[int, int]]:
        cols = self.cols
        base = r * cols
        m_mask = 0
        s_mask = 0
        for c in range(cols):
            v = vals[base + c]
            if v == MINE:
                m_mask |= 1 << c
            elif v == SAFE:
                s_mask |= 1 << c
        return [
            (mask, cnt)
            for mask, cnt in self.valid_masks
            if (mask & m_mask) == m_mask and (mask & s_mask) == 0
        ]

    def _apply_masks(
        self, state: SolverState, r: int, valid: list[tuple[int, int]]
    ) -> bool:
        cols = self.cols
        base = r * cols
        vals = state.vals
        all_on = self.full_mask
        any_on = 0
        for mask, _cnt in valid:
            all_on &= mask
            any_on |= mask
        for c in range(cols):
            idx = base + c
            if vals[idx] != UNKNOWN:
                continue
            if (all_on >> c) & 1:
                if not state.assign(idx, MINE):
                    return False
            elif not ((any_on >> c) & 1):
                if not state.assign(idx, SAFE):
                    return False
        return True

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        row_valid: list[list[tuple[int, int]]] = []
        row_min: list[int] = []
        row_max: list[int] = []

        for r in range(self.rows):
            valid = self._filter_row(vals, r)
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
        best_count = 10_000
        best_unks: list[int] = []
        for r in range(self.rows):
            valid = self._filter_row(vals, r)
            if 1 < len(valid) < best_count:
                base = r * cols
                unks = [base + c for c in range(cols) if vals[base + c] == UNKNOWN]
                if unks:
                    best_count = len(valid)
                    best_unks = unks
        return best_unks
