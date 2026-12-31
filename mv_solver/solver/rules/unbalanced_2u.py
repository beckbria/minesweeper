"""Rules [2U] Unbalanced (columns) and [2U'] Unbalanced' (rows) with secondary/tertiary tracking boards."""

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


def unbalanced_uses_shared_secondary(
    game_state: GameState,
    rules: set[RuleId] | None = None,
) -> bool:
    """Return True when `[2U]` shares the `[2E]` secondary tracking board.

    In Minesweeper Variants 2, `[2U][2E]` displays a single `k x k` tracking board
    whose letters `A..` simultaneously encode `[2E]` clue values and `[2U]` column mine
    counts (columns `0..k-1`, with column captions updating from `A` to `A=0`, etc. as
    cells lock). The same shared secondary board also allows 3-grid `[2U][2E][2L]` /
    `[2U][2E][2L']` (`secondary` = shared `[2E]/[2U]`, `tertiary` = `[2L]/[2L']`).

    Returns False when `[2E]` is absent, when `[2E^]` (2-to-2) or `[2I]` is active,
    when an explicit 3rd grid is provided for `[2U]` without a liar rule, or when the
    `[2E]` cipher dimensions cannot cover all primary columns (e.g. `3x3` `[2E][2M]`
    on a `5x5` board).
    """
    rset = rules if rules is not None else set(game_state.hud.rules)
    if RuleId.R2U not in rset or RuleId.R2E not in rset:
        return False
    if RuleId.R2E_CARET in rset or RuleId.R2I in rset:
        return False
    has_extra_tert = (
        RuleId.R2L in rset or RuleId.R2L_PRIME in rset or RuleId.R2U_PRIME in rset
    )
    if not has_extra_tert and game_state.tertiary_board is not None:
        return False
    board = game_state.board
    if board is None:
        return False
    sec = game_state.secondary_board
    if sec is not None:
        return sec.cols == board.cols and board.cols <= sec.rows <= board.rows + 1
    k = 3 if RuleId.R2M in rset else (5 if RuleId.R2X in rset else board.rows)
    return k == board.cols and board.cols <= k <= board.rows + 1


class Unbalanced2UConstraint(RuleConstraint):
    """Each primary board column contains a pairwise distinct number of mines.

    Couples primary column mine counts with the secondary tracking matrix
    (standalone `[2U]` or shared with `[2E]` in `[2U][2E]` / `[2U][2E][2L]`),
    or with the tertiary tracking matrix when stacked with an incompatible
    secondary-board clue rule (`[2L]`, `[2L']`, `[2I]`, `[2E^]`, etc.).
    Matrix layout: `row = mine_count`, `col = column_index`.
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


def _propagate_injective_rows_into_cols(
    arr: list[int],
    assign_fn,
    rows: int,
    t_cols: int,
) -> bool:
    """Enforce exact 1 MINE per row (0..rows-1) and at most 1 MINE per column (0..t_cols-1)."""
    changed = True
    while changed:
        changed = False
        for r in range(rows):
            base = r * t_cols
            ones = 0
            u_cnt = 0
            u_last = -1
            for d in range(t_cols):
                v = arr[base + d]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
                    u_last = d
            if ones > 1:
                return False
            if ones == 1:
                if u_cnt > 0:
                    for d in range(t_cols):
                        if arr[base + d] == UNKNOWN:
                            if not assign_fn(base + d, SAFE):
                                return False
                            changed = True
            elif u_cnt == 0:
                return False
            elif u_cnt == 1:
                if not assign_fn(base + u_last, MINE):
                    return False
                changed = True

        for d in range(t_cols):
            ones = 0
            u_cnt = 0
            for r in range(rows):
                v = arr[r * t_cols + d]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
            if ones > 1:
                return False
            if ones == 1 and u_cnt > 0:
                for r in range(rows):
                    if arr[r * t_cols + d] == UNKNOWN:
                        if not assign_fn(r * t_cols + d, SAFE):
                            return False
                        changed = True

    # Kuhn bipartite matching: every row r in 0..rows-1 must match a distinct col d in 0..t_cols-1
    match_col = [-1] * t_cols
    row_matched = [False] * rows
    for r in range(rows):
        base = r * t_cols
        for d in range(t_cols):
            if arr[base + d] == MINE:
                if match_col[d] != -1:
                    return False
                match_col[d] = r
                row_matched[r] = True
                break

    def aug(r: int, seen: list[bool]) -> bool:
        base = r * t_cols
        for d in range(t_cols):
            if seen[d] or arr[base + d] == SAFE:
                continue
            seen[d] = True
            mr = match_col[d]
            if mr == -1 or (not row_matched[mr] and aug(mr, seen)) or (
                row_matched[mr] and arr[mr * t_cols + d] != MINE and aug(mr, seen)
            ):
                match_col[d] = r
                return True
        return False

    for r in range(rows):
        if not row_matched[r]:
            if not aug(r, [False] * t_cols):
                return False

    return True


class UnbalancedPrime2UConstraint(RuleConstraint):
    """Each primary board row contains a pairwise distinct number of mines (`[2U']` Unbalanced').

    Couples primary row mine counts with the tertiary tracking matrix in 3-grid layouts
    (such as `2W` = `[2U][2U'][&&]`, where the left grid tracks `[2U']` rows `V..Z` and
    the right grid tracks `[2U]` columns `A..E`, or `[2U']` paired with a clue tracking
    rule), or with the secondary tracking matrix when `[2U']` is the only tracking rule.
    Matrix layout: `row = row_index`, `col = mine_count`.
    """

    rule_id = RuleId.R2U_PRIME
    is_clue_rule = False

    def __init__(self, game_state: GameState, *, use_tertiary: bool = False) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Unbalanced' [2U'] constraint")
        self.rows = board.rows
        self.cols = board.cols
        if self.rows > self.cols + 1:
            raise UnsatisfiableBoardError(
                f"Unbalanced' [2U'] impossible on {self.rows}x{self.cols} board (more rows than possible counts)"
            )
        self.use_tertiary = use_tertiary
        track_board = game_state.tertiary_board if use_tertiary else game_state.secondary_board
        if track_board is not None:
            if track_board.rows != self.rows or not (self.rows <= track_board.cols <= self.cols + 1):
                raise UnsatisfiableBoardError(
                    f"Unbalanced' [2U'] tracking board shape {track_board.rows}x{track_board.cols} "
                    f"incompatible with {self.rows}x{self.cols} primary board"
                )
            self.t_cols = track_board.cols
        else:
            tm = game_state.hud.total_mines
            if self.rows == self.cols and (tm is None or tm == self.rows * (self.rows - 1) // 2):
                self.t_cols = self.rows
            else:
                self.t_cols = self.cols + 1

        self.row_cells: list[list[int]] = [
            [r * self.cols + c for c in range(self.cols)] for r in range(self.rows)
        ]
        self.row_masks: list[int] = [
            sum(1 << idx for idx in indices) for indices in self.row_cells
        ]

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        rows = self.rows
        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)

        # Compute current mine and unknown counts per row via 64-bit bitmasks
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        row_m = [(rmask & mm).bit_count() for rmask in self.row_masks]
        row_u = [(rmask & um).bit_count() for rmask in self.row_masks]

        if not has_track:
            # Tracking-free fallback: Hall/Kuhn matching of rows into 0..cols
            t_cols = self.cols + 1
            match_col = [-1] * t_cols

            def aug_free(r: int, seen: list[bool]) -> bool:
                for d in range(row_m[r], row_m[r] + row_u[r] + 1):
                    if seen[d]:
                        continue
                    seen[d] = True
                    mr = match_col[d]
                    if mr == -1 or aug_free(mr, seen):
                        match_col[d] = r
                        return True
                return False

            for r in range(rows):
                if not aug_free(r, [False] * t_cols):
                    return False
            return True

        if self.use_tertiary:
            t_cols = state.tert_cols
            arr = state.tert_vals
            assign_fn = state.assign_tert
        else:
            t_cols = state.sec_cols
            arr = state.sec_vals
            assign_fn = state.assign_sec

        # 1. Primary row intervals -> tracking board rejections/locks
        for r in range(rows):
            lo = row_m[r]
            hi = lo + row_u[r]
            if lo >= t_cols:
                return False
            base = r * t_cols
            for d in range(t_cols):
                sidx = base + d
                if d < lo or d > hi:
                    sv = arr[sidx]
                    if sv == MINE:
                        return False
                    if sv == UNKNOWN and not assign_fn(sidx, SAFE):
                        return False
            if row_u[r] == 0:
                sidx = base + lo
                if arr[sidx] == SAFE:
                    return False
                if arr[sidx] == UNKNOWN and not assign_fn(sidx, MINE):
                    return False

        # 2. AllDifferent / Bijection propagation on tracking board
        if t_cols == rows:
            ok = (
                propagate_tert_bijection(state, rows)
                if self.use_tertiary
                else propagate_bijection(state, rows)
            )
            if not ok:
                return False
        else:
            if not _propagate_injective_rows_into_cols(arr, assign_fn, rows, t_cols):
                return False

        # 3. Total-mine sum domain tightening across row count domains
        lo_dom = [0] * rows
        hi_dom = [-1] * rows
        for r in range(rows):
            lo_r = t_cols
            hi_r = -1
            base = r * t_cols
            for d in range(row_m[r], min(t_cols - 1, row_m[r] + row_u[r]) + 1):
                if arr[base + d] != SAFE:
                    if d < lo_r:
                        lo_r = d
                    hi_r = d
            if hi_r < 0:
                return False
            lo_dom[r] = lo_r
            hi_dom[r] = hi_r

        if state.total_mines is not None:
            tm = state.total_mines
            sum_lo = sum(lo_dom)
            sum_hi = sum(hi_dom)
            if tm < sum_lo or tm > sum_hi:
                return False
            for r in range(rows):
                min_allowed = tm - (sum_hi - hi_dom[r])
                max_allowed = tm - (sum_lo - lo_dom[r])
                new_lo = t_cols
                new_hi = -1
                base = r * t_cols
                for d in range(lo_dom[r], hi_dom[r] + 1):
                    sidx = base + d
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
                lo_dom[r] = new_lo
                hi_dom[r] = new_hi

        # 4. Tracking board bounds -> primary row forcing
        for r in range(rows):
            u = row_u[r]
            if u == 0:
                continue
            m = row_m[r]
            if m == hi_dom[r]:
                for idx in self.row_cells[r]:
                    if vals[idx] == UNKNOWN and not state.assign(idx, SAFE):
                        return False
            elif m + u == lo_dom[r]:
                for idx in self.row_cells[r]:
                    if vals[idx] == UNKNOWN and not state.assign(idx, MINE):
                        return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        rows = self.rows
        counts = [
            sum(1 for idx in indices if vals[idx] == MINE) for indices in self.row_cells
        ]
        if len(set(counts)) != rows:
            return False

        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)
        if not has_track:
            return True

        if self.use_tertiary:
            t_cols = state.tert_cols
            arr = state.tert_vals
            if t_cols == rows and not check_tert_bijection_complete(state, rows):
                return False
        else:
            t_cols = state.sec_cols
            arr = state.sec_vals
            if t_cols == rows and not check_bijection_complete(state, rows):
                return False

        if any(v == UNKNOWN for v in arr):
            return False
        for r, cnt in enumerate(counts):
            if cnt >= t_cols:
                return False
            base = r * t_cols
            for d in range(t_cols):
                expected = MINE if d == cnt else SAFE
                if arr[base + d] != expected:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        if self.use_tertiary or state.sec_n == 0 or state.sec_cols != self.rows:
            return []
        if state.unknown_count > 0:
            return []
        return choose_bijection_branch(state, self.rows)

    def priority_tert_branch_candidates(self, state: SolverState) -> list[int]:
        if not self.use_tertiary or state.tert_n == 0 or state.tert_cols != self.rows:
            return []
        if state.unknown_count > 0:
            return []
        return choose_tert_bijection_branch(state, self.rows)

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        for indices in self.row_cells:
            unks = [idx for idx in indices if vals[idx] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks
