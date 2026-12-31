"""Shared exact bipartite-matching (1-regular and 2-regular) propagators for k x k tracking boards."""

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


def _propagate_bijection_target(state: SolverState, k: int, target: str) -> bool:
    """Enforce exact 1 LOCKED (1) per row and per column on secondary or tertiary k x k matrix."""
    is_tert = target == "tert"
    if is_tert:
        if (
            state._tert_bij_clean_seq == state.tert_change_seq
            and state._tert_bij_clean_k == k
            and state._tert_bij_clean_deg == 1
        ):
            return True
        sec = state.tert_vals
        assign_fn = state.assign_tert
    else:
        if (
            state._sec_bij_clean_seq == state.sec_change_seq
            and state._sec_bij_clean_k == k
            and state._sec_bij_clean_deg == 1
        ):
            return True
        sec = state.sec_vals
        assign_fn = state.assign_sec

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
                                if not assign_fn(base + c, SAFE):
                                    return False
                                changed_unit = True
                elif u_cnt == 0:
                    return False
                elif u_cnt == 1:
                    if not assign_fn(base + u_last, MINE):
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
                                if not assign_fn(r * k + c, SAFE):
                                    return False
                                changed_unit = True
                elif u_cnt == 0:
                    return False
                elif u_cnt == 1:
                    if not assign_fn(u_last * k + c, MINE):
                        return False
                    changed_unit = True

        unk_rem = state.tert_unknown_count if is_tert else state.sec_unknown_count
        if unk_rem == 0:
            if is_tert:
                state._tert_bij_clean_seq = state.tert_change_seq
                state._tert_bij_clean_k = k
                state._tert_bij_clean_deg = 1
            else:
                state._sec_bij_clean_seq = state.sec_change_seq
                state._sec_bij_clean_k = k
                state._sec_bij_clean_deg = 1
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
                        if not assign_fn(base + c, SAFE):
                            return False
                        pruned = True

        if not pruned:
            if is_tert:
                state._tert_bij_clean_seq = state.tert_change_seq
                state._tert_bij_clean_k = k
                state._tert_bij_clean_deg = 1
            else:
                state._sec_bij_clean_seq = state.sec_change_seq
                state._sec_bij_clean_k = k
                state._sec_bij_clean_deg = 1
            return True


def propagate_bijection(state: SolverState, k: int) -> bool:
    """Enforce exact 1 LOCKED (1) per row and per column on the k x k secondary matrix."""
    return _propagate_bijection_target(state, k, "sec")


def propagate_tert_bijection(state: SolverState, k: int) -> bool:
    """Enforce exact 1 LOCKED (1) per row and per column on the k x k tertiary matrix."""
    return _propagate_bijection_target(state, k, "tert")


def propagate_biregular2(state: SolverState, k: int, target: str = "sec") -> bool:
    """Enforce exact 2 LOCKED (1) per row and per column on a k x k tracking matrix (for `[2E^]`).

    Uses local row/col unit propagation plus exact `{0, 1}` residual b-matching flow
    and Tarjan SCC domain consistency (pruning both impossible `1`s and mandatory `1`s).
    """
    if k < 2:
        return False
    is_tert = target == "tert"
    if is_tert:
        if (
            state._tert_bij_clean_seq == state.tert_change_seq
            and state._tert_bij_clean_k == k
            and state._tert_bij_clean_deg == 2
        ):
            return True
        sec = state.tert_vals
        assign_fn = state.assign_tert
    else:
        if (
            state._sec_bij_clean_seq == state.sec_change_seq
            and state._sec_bij_clean_k == k
            and state._sec_bij_clean_deg == 2
        ):
            return True
        sec = state.sec_vals
        assign_fn = state.assign_sec

    while True:
        # 1. Local unit propagation on rows and columns to fixpoint
        changed_unit = True
        while changed_unit:
            changed_unit = False
            for r in range(k):
                base = r * k
                ones = 0
                u_cnt = 0
                for c in range(k):
                    v = sec[base + c]
                    if v == MINE:
                        ones += 1
                    elif v == UNKNOWN:
                        u_cnt += 1
                if ones > 2 or ones + u_cnt < 2:
                    return False
                if u_cnt > 0:
                    if ones == 2:
                        for c in range(k):
                            if sec[base + c] == UNKNOWN:
                                if not assign_fn(base + c, SAFE):
                                    return False
                                changed_unit = True
                    elif ones + u_cnt == 2:
                        for c in range(k):
                            if sec[base + c] == UNKNOWN:
                                if not assign_fn(base + c, MINE):
                                    return False
                                changed_unit = True

            for c in range(k):
                ones = 0
                u_cnt = 0
                for r in range(k):
                    v = sec[r * k + c]
                    if v == MINE:
                        ones += 1
                    elif v == UNKNOWN:
                        u_cnt += 1
                if ones > 2 or ones + u_cnt < 2:
                    return False
                if u_cnt > 0:
                    if ones == 2:
                        for r in range(k):
                            if sec[r * k + c] == UNKNOWN:
                                if not assign_fn(r * k + c, SAFE):
                                    return False
                                changed_unit = True
                    elif ones + u_cnt == 2:
                        for r in range(k):
                            if sec[r * k + c] == UNKNOWN:
                                if not assign_fn(r * k + c, MINE):
                                    return False
                                changed_unit = True

        unk_rem = state.tert_unknown_count if is_tert else state.sec_unknown_count
        if unk_rem == 0:
            if is_tert:
                state._tert_bij_clean_seq = state.tert_change_seq
                state._tert_bij_clean_k = k
                state._tert_bij_clean_deg = 2
            else:
                state._sec_bij_clean_seq = state.sec_change_seq
                state._sec_bij_clean_k = k
                state._sec_bij_clean_deg = 2
            return True

        # 2. Find saturating {0, 1} flow over UNKNOWN edges for remaining row/col demands
        rem_r = [2] * k
        rem_c = [2] * k
        for r in range(k):
            base = r * k
            for c in range(k):
                if sec[base + c] == MINE:
                    rem_r[r] -= 1
                    rem_c[c] -= 1
        if any(x < 0 for x in rem_r) or any(x < 0 for x in rem_c):
            return False

        flow = [[0] * k for _ in range(k)]
        col_used = [0] * k

        def aug_row(u: int, seen_r: list[bool], seen_c: list[bool]) -> bool:
            seen_r[u] = True
            base = u * k
            fu = flow[u]
            for c in range(k):
                if seen_c[c] or sec[base + c] != UNKNOWN or fu[c] != 0:
                    continue
                seen_c[c] = True
                if col_used[c] < rem_c[c]:
                    fu[c] = 1
                    col_used[c] += 1
                    return True
                for v in range(k):
                    if not seen_r[v] and sec[v * k + c] == UNKNOWN and flow[v][c] == 1:
                        if aug_row(v, seen_r, seen_c):
                            flow[v][c] = 0
                            fu[c] = 1
                            return True
            return False

        for r in range(k):
            for _ in range(rem_r[r]):
                if not aug_row(r, [False] * k, [False] * k):
                    return False

        # 3. Tarjan SCC on 2k-vertex residual graph (0..k-1 = rows, k..2k-1 = cols)
        v_cnt = 2 * k
        adj: list[list[int]] = [[] for _ in range(v_cnt)]
        for r in range(k):
            base = r * k
            fr = flow[r]
            for c in range(k):
                if sec[base + c] == UNKNOWN:
                    if fr[c] == 0:
                        adj[r].append(k + c)
                    else:
                        adj[k + c].append(r)

        idx_arr = [-1] * v_cnt
        low = [0] * v_cnt
        on_stack = [False] * v_cnt
        stack: list[int] = []
        scc = [-1] * v_cnt
        timer = 0
        scc_cnt = 0

        def strongconnect(v: int) -> None:
            nonlocal timer, scc_cnt
            idx_arr[v] = low[v] = timer
            timer += 1
            stack.append(v)
            on_stack[v] = True
            for w in adj[v]:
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

        for v in range(v_cnt):
            if idx_arr[v] == -1:
                strongconnect(v)

        pruned = False
        for r in range(k):
            base = r * k
            sr = scc[r]
            fr = flow[r]
            for c in range(k):
                if sec[base + c] == UNKNOWN and sr != scc[k + c]:
                    forced_val = MINE if fr[c] == 1 else SAFE
                    if not assign_fn(base + c, forced_val):
                        return False
                    pruned = True

        if not pruned:
            if is_tert:
                state._tert_bij_clean_seq = state.tert_change_seq
                state._tert_bij_clean_k = k
                state._tert_bij_clean_deg = 2
            else:
                state._sec_bij_clean_seq = state.sec_change_seq
                state._sec_bij_clean_k = k
                state._sec_bij_clean_deg = 2
            return True


def propagate_2hitting_set_col(
    state: SolverState,
    k: int,
    l_col: int,
    clue_masks: list[int],
) -> bool:
    """Prune/lock column `l_col` on `[2E^]` so its 2 digits hit every mask in `clue_masks`."""
    if not clue_masks:
        return True
    sec = state.sec_vals
    avail: list[int] = []
    locked_mask = 0
    for d in range(k):
        sv = sec[d * k + l_col]
        if sv != SAFE:
            avail.append(d)
            if sv == MINE:
                locked_mask |= 1 << d
    if locked_mask.bit_count() > 2 or len(avail) < 2:
        return False

    union_mask = 0
    inter_mask = (1 << k) - 1
    valid_cnt = 0
    m_avail = len(avail)
    for i in range(m_avail):
        b1 = 1 << avail[i]
        for j in range(i + 1, m_avail):
            pmask = b1 | (1 << avail[j])
            if (pmask & locked_mask) != locked_mask:
                continue
            if all(pmask & cm for cm in clue_masks):
                union_mask |= pmask
                inter_mask &= pmask
                valid_cnt += 1

    if valid_cnt == 0:
        return False

    for d in avail:
        bit = 1 << d
        sidx = d * k + l_col
        if not (union_mask & bit):
            if sec[sidx] == MINE:
                return False
            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                return False
        elif (inter_mask & bit) and sec[sidx] == UNKNOWN:
            if not state.assign_sec(sidx, MINE):
                return False
    return True


def _check_regular_complete(sec: list[int], k: int, deg: int) -> bool:
    if k < deg:
        return False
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
    return all(x == deg for x in row_sum) and all(x == deg for x in col_sum)


def check_bijection_complete(state: SolverState, k: int) -> bool:
    """Verify the k x k secondary matrix is a complete permutation matrix."""
    return _check_regular_complete(state.sec_vals, k, 1)


def check_tert_bijection_complete(state: SolverState, k: int) -> bool:
    """Verify the k x k tertiary matrix is a complete permutation matrix."""
    return _check_regular_complete(state.tert_vals, k, 1)


def check_biregular2_complete(state: SolverState, k: int, target: str = "sec") -> bool:
    """Verify the k x k matrix has exact 2 LOCKED (1) entries in every row and column."""
    arr = state.tert_vals if target == "tert" else state.sec_vals
    return _check_regular_complete(arr, k, 2)


def _choose_regular_branch(
    sec: list[int],
    k: int,
    priority_cols: list[int] | None = None,
    priority_rows: list[int] | None = None,
    priority_only: bool = False,
) -> list[int]:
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


def choose_bijection_branch(
    state: SolverState,
    k: int,
    priority_cols: list[int] | None = None,
    priority_rows: list[int] | None = None,
    priority_only: bool = False,
) -> list[int]:
    """Return UNKNOWN secondary indices from the tightest unassigned row or column."""
    return _choose_regular_branch(
        state.sec_vals,
        k,
        priority_cols=priority_cols,
        priority_rows=priority_rows,
        priority_only=priority_only,
    )


def choose_tert_bijection_branch(
    state: SolverState,
    k: int,
    priority_cols: list[int] | None = None,
    priority_rows: list[int] | None = None,
    priority_only: bool = False,
) -> list[int]:
    """Return UNKNOWN tertiary indices from the tightest unassigned row or column."""
    return _choose_regular_branch(
        state.tert_vals,
        k,
        priority_cols=priority_cols,
        priority_rows=priority_rows,
        priority_only=priority_only,
    )


def choose_biregular2_branch(
    state: SolverState,
    k: int,
    priority_cols: list[int] | None = None,
    priority_rows: list[int] | None = None,
    priority_only: bool = False,
    target: str = "sec",
) -> list[int]:
    """Return UNKNOWN indices from the tightest unresolved row or column in a 2-regular matrix."""
    arr = state.tert_vals if target == "tert" else state.sec_vals
    return _choose_regular_branch(
        arr,
        k,
        priority_cols=priority_cols,
        priority_rows=priority_rows,
        priority_only=priority_only,
    )


def choose_liar_clue_branch(
    state: SolverState,
    k: int,
    clue_indices: list[int],
    priority_cols: list[int] | None = None,
    priority_rows: list[int] | None = None,
    target: str = "sec",
) -> list[int]:
    """Return UNKNOWN tracking cells for `[2L]`/`[2L']` branching.

    While primary cells remain unassigned (`state.unknown_count > 0`), restrict
    branching to undecided revealed clue coordinates (placed first in their
    tighter row/column domain) so non-clue rows/columns are deferred until all
    primary cells are resolved.
    """
    arr = state.tert_vals if target == "tert" else state.sec_vals
    if state.unknown_count == 0:
        return _choose_regular_branch(
            arr,
            k,
            priority_cols=priority_cols,
            priority_rows=priority_rows,
            priority_only=False,
        )

    best_len = 1000
    best_line: list[int] = []
    for idx in clue_indices:
        if arr[idx] != UNKNOWN:
            continue
        r, c = divmod(idx, k)
        base = r * k
        r_unks = [base + cc for cc in range(k) if arr[base + cc] == UNKNOWN]
        c_unks = [rr * k + c for rr in range(k) if arr[rr * k + c] == UNKNOWN]
        line = r_unks if len(r_unks) <= len(c_unks) else c_unks
        if line and len(line) < best_len:
            best_len = len(line)
            best_line = [idx] + [x for x in line if x != idx]
    return best_line
