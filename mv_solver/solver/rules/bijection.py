"""Shared exact bipartite-matching (AllDifferent) propagator for k x k secondary boards."""

from __future__ import annotations

from mv_solver.solver.base import MINE, SAFE, UNKNOWN, SolverState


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

    Uses local unit propagation plus Régin's AllDifferent arc-consistency filter
    (single Kuhn maximum matching + single Tarjan SCC pass) to fixpoint, cached
    by `state.sec_change_seq`. Returns False on contradiction.
    """
    if state._sec_bij_clean_seq == state.sec_change_seq and state._sec_bij_clean_k == k:
        return True

    sec = state.sec_vals

    while True:
        # 1. Local unit propagation on rows and columns to fixpoint
        changed_unit = True
        while changed_unit:
            changed_unit = False
            for r in range(k):
                base = r * k
                ones = 0
                u_cnt = 0
                u_last = -1
                for c in range(k):
                    v = sec[base + c]
                    if v == MINE:
                        ones += 1
                    elif v == UNKNOWN:
                        u_cnt += 1
                        u_last = c
                if ones > 1:
                    return False
                if ones == 1:
                    if u_cnt > 0:
                        for c in range(k):
                            if sec[base + c] == UNKNOWN:
                                if not state.assign_sec(base + c, SAFE):
                                    return False
                                changed_unit = True
                elif u_cnt == 0:
                    return False
                elif u_cnt == 1:
                    if not state.assign_sec(base + u_last, MINE):
                        return False
                    changed_unit = True

            for c in range(k):
                ones = 0
                u_cnt = 0
                u_last = -1
                for r in range(k):
                    v = sec[r * k + c]
                    if v == MINE:
                        ones += 1
                    elif v == UNKNOWN:
                        u_cnt += 1
                        u_last = r
                if ones > 1:
                    return False
                if ones == 1:
                    if u_cnt > 0:
                        for r in range(k):
                            if sec[r * k + c] == UNKNOWN:
                                if not state.assign_sec(r * k + c, SAFE):
                                    return False
                                changed_unit = True
                elif u_cnt == 0:
                    return False
                elif u_cnt == 1:
                    if not state.assign_sec(u_last * k + c, MINE):
                        return False
                    changed_unit = True

        if state.sec_unknown_count == 0:
            state._sec_bij_clean_seq = state.sec_change_seq
            state._sec_bij_clean_k = k
            return True

        # 2. Régin's exact AllDifferent arc consistency (1 max matching + 1 Tarjan SCC)
        match_col = [-1] * k
        match_row = [-1] * k
        for r in range(k):
            base = r * k
            for c in range(k):
                if sec[base + c] == MINE:
                    if match_col[c] != -1:
                        return False
                    match_col[c] = r
                    match_row[r] = c
                    break

        def aug(r: int, seen: list[bool]) -> bool:
            base = r * k
            for c in range(k):
                if seen[c] or sec[base + c] == SAFE:
                    continue
                seen[c] = True
                mc = match_col[c]
                if mc == -1 or aug(mc, seen):
                    match_col[c] = r
                    match_row[r] = c
                    return True
            return False

        for r in range(k):
            if match_row[r] == -1:
                if not aug(r, [False] * k):
                    return False

        # Tarjan SCC on directed graph of rows: r -> match_col[c] for allowed c != match_row[r]
        idx_arr = [-1] * k
        low = [0] * k
        on_stack = [False] * k
        stack: list[int] = []
        scc = [-1] * k
        timer = 0
        scc_cnt = 0

        def strongconnect(v: int) -> None:
            nonlocal timer, scc_cnt
            idx_arr[v] = low[v] = timer
            timer += 1
            stack.append(v)
            on_stack[v] = True
            base = v * k
            mv = match_row[v]
            for c in range(k):
                if c != mv and sec[base + c] != SAFE:
                    w = match_col[c]
                    if idx_arr[w] == -1:
                        strongconnect(w)
                        if low[w] < low[v]:
                            low[v] = low[w]
                    elif on_stack[w]:
                        if idx_arr[w] < low[v]:
                            low[v] = idx_arr[w]
            if low[v] == idx_arr[v]:
                while True:
                    w = stack.pop()
                    on_stack[w] = False
                    scc[w] = scc_cnt
                    if w == v:
                        break
                scc_cnt += 1

        for r in range(k):
            if idx_arr[r] == -1:
                strongconnect(r)

        pruned = False
        for r in range(k):
            base = r * k
            sr = scc[r]
            mr = match_row[r]
            for c in range(k):
                if c != mr and sec[base + c] == UNKNOWN:
                    if scc[match_col[c]] != sr:
                        if not state.assign_sec(base + c, SAFE):
                            return False
                        pruned = True

        if not pruned:
            state._sec_bij_clean_seq = state.sec_change_seq
            state._sec_bij_clean_k = k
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
    priority_only: bool = False,
) -> list[int]:
    """Return UNKNOWN secondary indices from the tightest unassigned row or column."""
    sec = state.sec_vals
    best_key = (2, 1000)
    best_unks: list[int] = []

    pcols = set(priority_cols or ())
    prows = set(priority_rows or ())

    for c in range(k):
        if priority_only and c not in pcols:
            continue
        unks = [r * k + c for r in range(k) if sec[r * k + c] == UNKNOWN]
        if len(unks) >= 2:
            key = (0 if c in pcols else 1, len(unks))
            if key < best_key:
                best_key = key
                best_unks = unks

    for r in range(k):
        if priority_only and r not in prows:
            continue
        base = r * k
        unks = [base + c for c in range(k) if sec[base + c] == UNKNOWN]
        if len(unks) >= 2:
            key = (0 if r in prows else 1, len(unks))
            if key < best_key:
                best_key = key
                best_unks = unks

    return best_unks
