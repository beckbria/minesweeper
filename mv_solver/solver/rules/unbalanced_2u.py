"""Rule [2U] Unbalanced: each column has a different number of mines (with secondary/tertiary tracking board)."""

from __future__ import annotations

from mv_solver.models import GameState, RuleId
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
)
from mv_solver.solver.rules.bijection import (
    check_bijection_complete,
    check_tert_bijection_complete,
    choose_bijection_branch,
    choose_tert_bijection_branch,
    propagate_bijection,
    propagate_tert_bijection,
)


def _propagate_injective_cols_into_rows(
    arr: list[int],
    assign_fn,
    t_rows: int,
    t_cols: int,
) -> bool:
    """Enforce exact 1 MINE per column (0..t_cols-1) and at most 1 MINE per row (0..t_rows-1)."""
    changed = True
    while changed:
        changed = False
        for c in range(t_cols):
            ones = 0
            u_cnt = 0
            u_last = -1
            for r in range(t_rows):
                v = arr[r * t_cols + c]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
                    u_last = r
            if ones > 1:
                return False
            if ones == 1:
                if u_cnt > 0:
                    for r in range(t_rows):
                        if arr[r * t_cols + c] == UNKNOWN:
                            if not assign_fn(r * t_cols + c, SAFE):
                                return False
                            changed = True
            elif u_cnt == 0:
                return False
            elif u_cnt == 1:
                if not assign_fn(u_last * t_cols + c, MINE):
                    return False
                changed = True

        for r in range(t_rows):
            base = r * t_cols
            ones = 0
            u_cnt = 0
            for c in range(t_cols):
                v = arr[base + c]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
            if ones > 1:
                return False
            if ones == 1 and u_cnt > 0:
                for c in range(t_cols):
                    if arr[base + c] == UNKNOWN:
                        if not assign_fn(base + c, SAFE):
                            return False
                        changed = True

    # Kuhn bipartite matching: every column c in 0..t_cols-1 must match a distinct row r in 0..t_rows-1
    match_row = [-1] * t_rows
    col_matched = [False] * t_cols
    for c in range(t_cols):
        for r in range(t_rows):
            if arr[r * t_cols + c] == MINE:
                if match_row[r] != -1:
                    return False
                match_row[r] = c
                col_matched[c] = True
                break

    def aug(c: int, seen: list[bool]) -> bool:
        for r in range(t_rows):
            if seen[r] or arr[r * t_cols + c] == SAFE:
                continue
            seen[r] = True
            mc = match_row[r]
            if mc == -1 or (not col_matched[mc] and aug(mc, seen)) or (
                col_matched[mc] and arr[r * t_cols + mc] != MINE and aug(mc, seen)
            ):
                match_row[r] = c
                return True
        return False

    for c in range(t_cols):
        if not col_matched[c]:
            if not aug(c, [False] * t_rows):
                return False

    return True


class Unbalanced2UConstraint(RuleConstraint):
    """Each primary board column contains a pairwise distinct number of mines.

    Couples primary column mine counts with the secondary (or tertiary, when
    stacked with a secondary-board clue rule) tracking matrix (`row = mine_count`,
    `col = column_index`).
    """

    rule_id = RuleId.R2U
    is_clue_rule = False

    def __init__(self, game_state: GameState, *, use_tertiary: bool = False) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Unbalanced [2U] constraint")
        self.rows = board.rows
        self.cols = board.cols
        if self.cols > self.rows + 1:
            raise UnsatisfiableBoardError(
                f"Unbalanced [2U] impossible on {self.rows}x{self.cols} board (more columns than possible counts)"
            )
        self.use_tertiary = use_tertiary
        track_board = game_state.tertiary_board if use_tertiary else game_state.secondary_board
        if track_board is not None:
            if track_board.cols != self.cols or not (self.cols <= track_board.rows <= self.rows + 1):
                raise UnsatisfiableBoardError(
                    f"Unbalanced [2U] tracking board shape {track_board.rows}x{track_board.cols} "
                    f"incompatible with {self.rows}x{self.cols} primary board"
                )
            self.t_rows = track_board.rows
        else:
            tm = game_state.hud.total_mines
            if self.rows == self.cols and (tm is None or tm == self.cols * (self.cols - 1) // 2):
                self.t_rows = self.cols
            else:
                self.t_rows = self.rows + 1

        self.col_cells: list[list[int]] = [
            [r * self.cols + c for r in range(self.rows)] for c in range(self.cols)
        ]
        self.col_masks: list[int] = [
            sum(1 << idx for idx in indices) for indices in self.col_cells
        ]

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        cols = self.cols
        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)

        # Compute current mine and unknown counts per column via 64-bit bitmasks
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        col_m = [(cmask & mm).bit_count() for cmask in self.col_masks]
        col_u = [(cmask & um).bit_count() for cmask in self.col_masks]

        if not has_track:
            # Tracking-free fallback: Hall/Kuhn matching of columns into 0..rows
            t_rows = self.rows + 1
            match_row = [-1] * t_rows

            def aug_free(c: int, seen: list[bool]) -> bool:
                for d in range(col_m[c], col_m[c] + col_u[c] + 1):
                    if seen[d]:
                        continue
                    seen[d] = True
                    mc = match_row[d]
                    if mc == -1 or aug_free(mc, seen):
                        match_row[d] = c
                        return True
                return False

            for c in range(cols):
                if not aug_free(c, [False] * t_rows):
                    return False
            return True

        if self.use_tertiary:
            t_rows = state.tert_rows
            arr = state.tert_vals
            assign_fn = state.assign_tert
        else:
            t_rows = state.sec_rows
            arr = state.sec_vals
            assign_fn = state.assign_sec

        # 1. Primary column intervals -> tracking board rejections/locks
        for c in range(cols):
            lo = col_m[c]
            hi = lo + col_u[c]
            if lo >= t_rows:
                return False
            for d in range(t_rows):
                sidx = d * cols + c
                if d < lo or d > hi:
                    sv = arr[sidx]
                    if sv == MINE:
                        return False
                    if sv == UNKNOWN and not assign_fn(sidx, SAFE):
                        return False
            if col_u[c] == 0:
                sidx = lo * cols + c
                if arr[sidx] == SAFE:
                    return False
                if arr[sidx] == UNKNOWN and not assign_fn(sidx, MINE):
                    return False

        # 2. AllDifferent / Bijection propagation on tracking board
        if t_rows == cols:
            ok = (
                propagate_tert_bijection(state, cols)
                if self.use_tertiary
                else propagate_bijection(state, cols)
            )
            if not ok:
                return False
        else:
            if not _propagate_injective_cols_into_rows(arr, assign_fn, t_rows, cols):
                return False

        # 3. Total-mine sum domain tightening across column count domains
        lo_dom = [0] * cols
        hi_dom = [-1] * cols
        for c in range(cols):
            lo_c = t_rows
            hi_c = -1
            for d in range(col_m[c], min(t_rows - 1, col_m[c] + col_u[c]) + 1):
                if arr[d * cols + c] != SAFE:
                    if d < lo_c:
                        lo_c = d
                    hi_c = d
            if hi_c < 0:
                return False
            lo_dom[c] = lo_c
            hi_dom[c] = hi_c

        if state.total_mines is not None:
            tm = state.total_mines
            sum_lo = sum(lo_dom)
            sum_hi = sum(hi_dom)
            if tm < sum_lo or tm > sum_hi:
                return False
            for c in range(cols):
                min_allowed = tm - (sum_hi - hi_dom[c])
                max_allowed = tm - (sum_lo - lo_dom[c])
                new_lo = t_rows
                new_hi = -1
                for d in range(lo_dom[c], hi_dom[c] + 1):
                    sidx = d * cols + c
                    if arr[sidx] == SAFE:
                        continue
                    if d < min_allowed or d > max_allowed:
                        if arr[sidx] == MINE:
                            return False
                        if not assign_fn(sidx, SAFE):
                            return False
                    else:
                        if d < new_lo:
                            new_lo = d
                        new_hi = d
                if new_hi < 0:
                    return False
                lo_dom[c] = new_lo
                hi_dom[c] = new_hi

        # 4. Tracking board bounds -> primary column forcing
        for c in range(cols):
            u = col_u[c]
            if u == 0:
                continue
            m = col_m[c]
            if m == hi_dom[c]:
                for idx in self.col_cells[c]:
                    if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                        return False
            elif m + u == lo_dom[c]:
                for idx in self.col_cells[c]:
                    if vals[idx] == UNKNOWN and not state.assign(idx, MINE):
                        return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        cols = self.cols
        counts = [
            sum(1 for idx in indices if vals[idx] == MINE) for indices in self.col_cells
        ]
        if len(set(counts)) != cols:
            return False

        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)
        if not has_track:
            return True

        if self.use_tertiary:
            t_rows = state.tert_rows
            arr = state.tert_vals
            if t_rows == cols and not check_tert_bijection_complete(state, cols):
                return False
        else:
            t_rows = state.sec_rows
            arr = state.sec_vals
            if t_rows == cols and not check_bijection_complete(state, cols):
                return False

        if any(v == UNKNOWN for v in arr):
            return False
        for c, cnt in enumerate(counts):
            if cnt >= t_rows:
                return False
            for d in range(t_rows):
                expected = MINE if d == cnt else SAFE
                if arr[d * cols + c] != expected:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        if self.use_tertiary or state.sec_n == 0 or state.sec_rows != self.cols:
            return []
        if state.unknown_count > 0:
            return []
        return choose_bijection_branch(state, self.cols)

    def priority_tert_branch_candidates(self, state: SolverState) -> list[int]:
        if not self.use_tertiary or state.tert_n == 0 or state.tert_rows != self.cols:
            return []
        if state.unknown_count > 0:
            return []
        return choose_tert_bijection_branch(state, self.cols)

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        for indices in self.col_cells:
            unks = [idx for idx in indices if vals[idx] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks
