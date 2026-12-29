"""Shared exact bipartite-matching (AllDifferent) propagator for k x k secondary boards."""

from __future__ import annotations

from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, SolverState


def _max_matching(
    k: int,
    sec_vals: list[int],
    skip_row: int = -1,
    skip_col: int = -1,
    forbid_edge: tuple[int, int] | None = None,
) -> tuple[int, list[int]]:
    """Compute maximum bipartite matching over non-REJECTED edges using Kuhn's algorithm.

    Returns `(matched_count, match_col)` where `match_col[c]` is the row matched to col `c` (or -1).
    """
    match_col = [-1] * k
    fr, fc = forbid_edge if forbid_edge is not None else (-1, -1)

    def dfs(r: int, seen: list[bool]) -> bool:
        base = r * k
        for c in range(k):
            if c == skip_col or seen[c]:
                continue
            if r == fr and c == fc:
                continue
            if sec_vals[base + c] == SAFE:
                continue
            seen[c] = True
            mc = match_col[c]
            if mc == -1 or dfs(mc, seen):
                match_col[c] = r
                return True
        return False

    matched = 0
    for r in range(k):
        if r == skip_row:
            continue
        seen = [False] * k
        if dfs(r, seen):
            matched += 1
    return matched, match_col


def propagate_bijection(state: SolverState, k: int) -> bool:
    """Enforce exact 1 LOCKED (1) per row and per column on the k x k secondary matrix.

    Returns False on contradiction. Returns True immediately after assigning any cell
    to LOCKED (1) so the outer fixpoint loop restarts with clean row/col state.
    """
    sec = state.sec_vals

    # 1. Unit propagation on rows and columns
    for r in range(k):
        base = r * k
        ones = 0
        unks: list[int] = []
        one_c = -1
        for c in range(k):
            v = sec[base + c]
            if v == MINE:
                ones += 1
                one_c = c
            elif v == UNKNOWN:
                unks.append(c)
        if ones > 1:
            return False
        if ones == 1:
            for c in unks:
                if not state.assign_sec(base + c, SAFE):
                    return False
        elif len(unks) == 0:
            return False
        elif len(unks) == 1:
            if not state.assign_sec(base + unks[0], MINE):
                return False
            return True

    for c in range(k):
        ones = 0
        unks_r: list[int] = []
        for r in range(k):
            v = sec[r * k + c]
            if v == MINE:
                ones += 1
            elif v == UNKNOWN:
                unks_r.append(r)
        if ones > 1:
            return False
        if ones == 1:
            for r in unks_r:
                if not state.assign_sec(r * k + c, SAFE):
                    return False
        elif len(unks_r) == 0:
            return False
        elif len(unks_r) == 1:
            if not state.assign_sec(unks_r[0] * k + c, MINE):
                return False
            return True

    # 2. Exact bipartite-matching arc consistency (Hall's theorem / mandatory & forbidden edges)
    matched, match_col = _max_matching(k, sec)
    if matched < k:
        return False

    for r in range(k):
        base = r * k
        for c in range(k):
            sidx = base + c
            if sec[sidx] != UNKNOWN:
                continue
            # Can (r, c) be 1? Only if remaining (k-1)x(k-1) submatrix has a perfect matching.
            m_excl, _ = _max_matching(k, sec, skip_row=r, skip_col=c)
            if m_excl < k - 1:
                if not state.assign_sec(sidx, SAFE):
                    return False
                continue
            # Can (r, c) be 0? If it is in the current matching, check if another matching avoids it.
            if match_col[c] == r:
                m_forb, _ = _max_matching(k, sec, forbid_edge=(r, c))
                if m_forb < k:
                    if not state.assign_sec(sidx, MINE):
                        return False
                    return True

    return True


def check_bijection_complete(state: SolverState, k: int) -> bool:
    """Verify the k x k secondary matrix is a complete permutation matrix."""
    sec = state.sec_vals
    row_sum = [0] * k
    col_sum = [0] * k
    for r in range(k):
        base = r * k
        for c in range(k):
            v = sec[base + c]
            if v == UNKNOWN:
                return False
            if v == MINE:
                row_sum[r] += 1
                col_sum[c] += 1
    return all(x == 1 for x in row_sum) and all(x == 1 for x in col_sum)


def choose_bijection_branch(
    state: SolverState,
    k: int,
    priority_cols: list[int] | None = None,
    priority_rows: list[int] | None = None,
) -> list[int]:
    """Return UNKNOWN secondary indices from the tightest unassigned row or column."""
    sec = state.sec_vals
    best_key = (2, 1000)
    best_unks: list[int] = []

    pcols = set(priority_cols or ())
    prows = set(priority_rows or ())

    for c in range(k):
        unks = [r * k + c for r in range(k) if sec[r * k + c] == UNKNOWN]
        if len(unks) >= 2:
            key = (0 if c in pcols else 1, len(unks))
            if key < best_key:
                best_key = key
                best_unks = unks

    for r in range(k):
        base = r * k
        unks = [base + c for c in range(k) if sec[base + c] == UNKNOWN]
        if len(unks) >= 2:
            key = (0 if r in prows else 1, len(unks))
            if key < best_key:
                best_key = key
                best_unks = unks

    return best_unks
