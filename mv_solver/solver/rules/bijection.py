"""Shared exact bipartite-matching (1-regular and 2-regular) propagators for k x k tracking boards."""

from __future__ import annotations

from mv_solver.solver.base import MINE, SAFE, UNKNOWN, SolverState

_K_MASKS_CACHE: dict[int, tuple[int, int, tuple[int, ...], tuple[int, ...]]] = {}


def _get_k_masks(k: int) -> tuple[int, int, tuple[int, ...], tuple[int, ...]]:
    cached = _K_MASKS_CACHE.get(k)
    if cached is not None:
        return cached
    row_all = (1 << k) - 1
    all_k = (1 << (k * k)) - 1
    row_masks = tuple(row_all << (r * k) for r in range(k))
    col_masks = tuple(sum(1 << (r * k + c) for r in range(k)) for c in range(k))
    val = (row_all, all_k, row_masks, col_masks)
    _K_MASKS_CACHE[k] = val
    return val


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
        assign_fn = state.assign_tert
        m_mask = state.tert_mine_mask
        s_mask = state.tert_safe_mask
    else:
        if (
            state._sec_bij_clean_seq == state.sec_change_seq
            and state._sec_bij_clean_k == k
            and state._sec_bij_clean_deg == 1
        ):
            return True
        assign_fn = state.assign_sec
        m_mask = state.sec_mine_mask
        s_mask = state.sec_safe_mask

    row_all, all_k, _row_masks, col_masks = _get_k_masks(k)
    u_mask = all_k ^ m_mask ^ s_mask

    while True:
        # 1. Bitmask local unit propagation on rows and columns to fixpoint
        changed_unit = True
        while changed_unit:
            changed_unit = False
            for r in range(k):
                shift = r * k
                rm = (m_mask >> shift) & row_all
                if rm:
                    if rm & (rm - 1):
                        return False
                    ru = (u_mask >> shift) & row_all
                    if ru:
                        while ru:
                            lsb = ru & -ru
                            idx = shift + lsb.bit_length() - 1
                            if not assign_fn(idx, SAFE):
                                return False
                            bit = 1 << idx
                            s_mask |= bit
                            u_mask ^= bit
                            ru ^= lsb
                        changed_unit = True
                else:
                    ru = (u_mask >> shift) & row_all
                    if not ru:
                        return False
                    if not (ru & (ru - 1)):
                        idx = shift + ru.bit_length() - 1
                        if not assign_fn(idx, MINE):
                            return False
                        bit = 1 << idx
                        m_mask |= bit
                        u_mask ^= bit
                        changed_unit = True

            for cm in col_masks:
                cm_m = m_mask & cm
                if cm_m:
                    if cm_m & (cm_m - 1):
                        return False
                    cm_u = u_mask & cm
                    if cm_u:
                        while cm_u:
                            lsb = cm_u & -cm_u
                            idx = lsb.bit_length() - 1
                            if not assign_fn(idx, SAFE):
                                return False
                            s_mask |= lsb
                            u_mask ^= lsb
                            cm_u ^= lsb
                        changed_unit = True
                else:
                    cm_u = u_mask & cm
                    if not cm_u:
                        return False
                    if not (cm_u & (cm_u - 1)):
                        idx = cm_u.bit_length() - 1
                        if not assign_fn(idx, MINE):
                            return False
                        m_mask |= cm_u
                        u_mask ^= cm_u
                        changed_unit = True

        if not u_mask:
            if is_tert:
                state._tert_bij_clean_seq = state.tert_change_seq
                state._tert_bij_clean_k = k
                state._tert_bij_clean_deg = 1
            else:
                state._sec_bij_clean_seq = state.sec_change_seq
                state._sec_bij_clean_k = k
                state._sec_bij_clean_deg = 1
            return True

        # Collect only unlocked rows (locked rows are isolated 1-node SCCs after Step 1).
        free_rows: list[int] = []
        avail: list[int] = []
        for r in range(k):
            shift = r * k
            if not ((m_mask >> shift) & row_all):
                free_rows.append(r)
                avail.append((u_mask >> shift) & row_all)

        f_cnt = len(free_rows)
        # Any <= 3x3 matrix with all row and column degrees >= 2 is guaranteed matchable
        # with zero prunable edges (complement has max degree <= 1).
        if f_cnt <= 3:
            if is_tert:
                state._tert_bij_clean_seq = state.tert_change_seq
                state._tert_bij_clean_k = k
                state._tert_bij_clean_deg = 1
            else:
                state._sec_bij_clean_seq = state.sec_change_seq
                state._sec_bij_clean_k = k
                state._sec_bij_clean_deg = 1
            return True

        # 2. Régin's exact AllDifferent arc consistency over unlocked rows (bitmask Kuhn + Tarjan SCC)
        match_col = [-1] * k
        match_row = [-1] * f_cnt
        matched_col_mask = 0
        for i in range(f_cnt):
            free_c = avail[i] & ~matched_col_mask
            if free_c:
                lsb = free_c & -free_c
                c = lsb.bit_length() - 1
                match_row[i] = c
                match_col[c] = i
                matched_col_mask |= lsb

        seen_mask = 0

        def aug(u: int) -> bool:
            nonlocal seen_mask
            cand = avail[u] & ~seen_mask
            while cand:
                lsb = cand & -cand
                cand ^= lsb
                seen_mask |= lsb
                c = lsb.bit_length() - 1
                mc = match_col[c]
                if mc == -1 or aug(mc):
                    match_col[c] = u
                    match_row[u] = c
                    return True
            return False

        for i in range(f_cnt):
            if match_row[i] == -1:
                seen_mask = 0
                if not aug(i):
                    return False

        # Tarjan SCC on directed graph of unlocked rows: i -> match_col[c] for c in avail[i] \ {match_row[i]}
        idx_arr = [-1] * f_cnt
        low = [0] * f_cnt
        on_stack = [False] * f_cnt
        stack: list[int] = []
        scc = [-1] * f_cnt
        timer = 0
        scc_cnt = 0

        def strongconnect(v: int) -> None:
            nonlocal timer, scc_cnt
            idx_arr[v] = low[v] = timer
            timer += 1
            stack.append(v)
            on_stack[v] = True
            edges = avail[v] ^ (1 << match_row[v])
            while edges:
                lsb = edges & -edges
                edges ^= lsb
                w = match_col[lsb.bit_length() - 1]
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

        for i in range(f_cnt):
            if idx_arr[i] == -1:
                strongconnect(i)

        pruned = False
        if scc_cnt > 1:
            for i in range(f_cnt):
                si = scc[i]
                edges = avail[i] ^ (1 << match_row[i])
                shift = free_rows[i] * k
                while edges:
                    lsb = edges & -edges
                    edges ^= lsb
                    c = lsb.bit_length() - 1
                    if scc[match_col[c]] != si:
                        idx = shift + c
                        if not assign_fn(idx, SAFE):
                            return False
                        bit = 1 << idx
                        s_mask |= bit
                        u_mask ^= bit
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


def propagate_liar_exclusivity_and_slots(
    state: SolverState,
    k: int,
    target: str = "sec",
) -> bool:
    """Propagate `[2L]`/`[2L']` mine/liar exclusivity, bijection, and global safe-slot bounds."""
    is_tert = target == "tert"
    l_mm = state.tert_mine_mask if is_tert else state.sec_mine_mask
    l_sm = state.tert_safe_mask if is_tert else state.sec_safe_mask
    assign_l = state.assign_tert if is_tert else state.assign_sec

    # 1. Bitmask exclusivity: a mine can never be a liar ('O'), and a liar must be SAFE
    mm = state.mine_mask
    if mm & l_mm:
        return False
    to_rej = mm & ~l_sm
    while to_rej:
        lsb = to_rej & -to_rej
        if not assign_l(lsb.bit_length() - 1, SAFE):
            return False
        to_rej ^= lsb
    to_safe = l_mm & ~state.safe_mask
    while to_safe:
        lsb = to_safe & -to_safe
        if not state.assign(lsb.bit_length() - 1, SAFE):
            return False
        to_safe ^= lsb

    # 2. Exact 1 'O' per row and per column (bitmask Régin AllDifferent)
    if not _propagate_bijection_target(state, k, target):
        return False

    # Sync any newly locked 'O' cells back to primary SAFE
    l_mm = state.tert_mine_mask if is_tert else state.sec_mine_mask
    if state.mine_mask & l_mm:
        return False
    to_safe = l_mm & ~state.safe_mask
    while to_safe:
        lsb = to_safe & -to_safe
        if not state.assign(lsb.bit_length() - 1, SAFE):
            return False
        to_safe ^= lsb

    # 3. Global [2L]/[2L'] + [R] safe-slot lower bound: every row/col without a
    #    known SAFE non-rejected cell needs >= 1 UNKNOWN primary cell to be SAFE.
    tm = state.total_mines
    if tm is not None and state.unknown_count > 0:
        rem_safe = state.unknown_count - (tm - state.mine_count)
        if rem_safe < 0:
            return False
        l_sm = state.tert_safe_mask if is_tert else state.sec_safe_mask
        all_m = state.all_mask
        unk_m = all_m ^ state.mine_mask ^ state.safe_mask
        can_be_liar = all_m ^ l_sm
        safe_can = state.safe_mask & can_be_liar
        unk_can = unk_m & can_be_liar
        _ra, _ak, row_masks, col_masks = _get_k_masks(k)

        rows_need = 0
        need_rows_mask = 0
        for rm in row_masks:
            if not (safe_can & rm):
                if not (unk_can & rm):
                    return False
                rows_need += 1
                need_rows_mask |= rm
        if rem_safe < rows_need:
            return False
        if rem_safe == rows_need and rows_need > 0:
            forced_m = unk_m & ((all_m ^ need_rows_mask) | l_sm)
            while forced_m:
                lsb = forced_m & -forced_m
                idx = lsb.bit_length() - 1
                if not state.assign(idx, MINE):
                    return False
                if not assign_l(idx, SAFE):
                    return False
                forced_m ^= lsb
            return True

        cols_need = 0
        need_cols_mask = 0
        for cm in col_masks:
            if not (safe_can & cm):
                if not (unk_can & cm):
                    return False
                cols_need += 1
                need_cols_mask |= cm
        if rem_safe < cols_need:
            return False
        if rem_safe == cols_need and cols_need > 0:
            forced_m = unk_m & ((all_m ^ need_cols_mask) | l_sm)
            while forced_m:
                lsb = forced_m & -forced_m
                idx = lsb.bit_length() - 1
                if not state.assign(idx, MINE):
                    return False
                if not assign_l(idx, SAFE):
                    return False
                forced_m ^= lsb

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
        assign_fn = state.assign_tert
        m_mask = state.tert_mine_mask
        s_mask = state.tert_safe_mask
    else:
        if (
            state._sec_bij_clean_seq == state.sec_change_seq
            and state._sec_bij_clean_k == k
            and state._sec_bij_clean_deg == 2
        ):
            return True
        assign_fn = state.assign_sec
        m_mask = state.sec_mine_mask
        s_mask = state.sec_safe_mask

    row_all, all_k, _row_masks, col_masks = _get_k_masks(k)
    u_mask = all_k ^ m_mask ^ s_mask

    while True:
        # 1. Bitmask local unit propagation on rows and columns to fixpoint
        changed_unit = True
        while changed_unit:
            changed_unit = False
            for r in range(k):
                shift = r * k
                ones = ((m_mask >> shift) & row_all).bit_count()
                ru = (u_mask >> shift) & row_all
                u_cnt = ru.bit_count()
                if ones > 2 or ones + u_cnt < 2:
                    return False
                if ru:
                    if ones == 2:
                        while ru:
                            lsb = ru & -ru
                            idx = shift + lsb.bit_length() - 1
                            if not assign_fn(idx, SAFE):
                                return False
                            bit = 1 << idx
                            s_mask |= bit
                            u_mask ^= bit
                            ru ^= lsb
                        changed_unit = True
                    elif ones + u_cnt == 2:
                        while ru:
                            lsb = ru & -ru
                            idx = shift + lsb.bit_length() - 1
                            if not assign_fn(idx, MINE):
                                return False
                            bit = 1 << idx
                            m_mask |= bit
                            u_mask ^= bit
                            ru ^= lsb
                        changed_unit = True

            for cm in col_masks:
                ones = (m_mask & cm).bit_count()
                cu = u_mask & cm
                u_cnt = cu.bit_count()
                if ones > 2 or ones + u_cnt < 2:
                    return False
                if cu:
                    if ones == 2:
                        while cu:
                            lsb = cu & -cu
                            idx = lsb.bit_length() - 1
                            if not assign_fn(idx, SAFE):
                                return False
                            s_mask |= lsb
                            u_mask ^= lsb
                            cu ^= lsb
                        changed_unit = True
                    elif ones + u_cnt == 2:
                        while cu:
                            lsb = cu & -cu
                            idx = lsb.bit_length() - 1
                            if not assign_fn(idx, MINE):
                                return False
                            m_mask |= lsb
                            u_mask ^= lsb
                            cu ^= lsb
                        changed_unit = True

        if not u_mask:
            if is_tert:
                state._tert_bij_clean_seq = state.tert_change_seq
                state._tert_bij_clean_k = k
                state._tert_bij_clean_deg = 2
            else:
                state._sec_bij_clean_seq = state.sec_change_seq
                state._sec_bij_clean_k = k
                state._sec_bij_clean_deg = 2
            return True

        # 2. Find saturating {0, 1} flow over UNKNOWN edges using bitmasks
        u_row = [(u_mask >> (r * k)) & row_all for r in range(k)]
        rem_r = [2 - ((m_mask >> (r * k)) & row_all).bit_count() for r in range(k)]
        rem_c = [2 - (m_mask & col_masks[c]).bit_count() for c in range(k)]
        if any(x < 0 for x in rem_r) or any(x < 0 for x in rem_c):
            return False

        flow_row = [0] * k
        flow_col = [0] * k
        col_used = [0] * k
        seen_r = 0
        seen_c = 0

        def aug_row(u: int) -> bool:
            nonlocal seen_r, seen_c
            seen_r |= 1 << u
            cand = u_row[u] & ~flow_row[u] & ~seen_c
            while cand:
                lsb = cand & -cand
                cand ^= lsb
                seen_c |= lsb
                c = lsb.bit_length() - 1
                if col_used[c] < rem_c[c]:
                    flow_row[u] |= lsb
                    flow_col[c] |= 1 << u
                    col_used[c] += 1
                    return True
                back = flow_col[c] & ~seen_r
                while back:
                    v_bit = back & -back
                    back ^= v_bit
                    v = v_bit.bit_length() - 1
                    if aug_row(v):
                        flow_row[v] ^= lsb
                        flow_col[c] ^= v_bit
                        flow_row[u] |= lsb
                        flow_col[c] |= 1 << u
                        return True
            return False

        for r in range(k):
            for _ in range(rem_r[r]):
                seen_r = 0
                seen_c = 0
                if not aug_row(r):
                    return False

        # 3. Bitmask Tarjan SCC on 2k-vertex residual graph (0..k-1 = rows, k..2k-1 = cols)
        v_cnt = 2 * k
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
            if v < k:
                edges = u_row[v] & ~flow_row[v]
                while edges:
                    lsb = edges & -edges
                    edges ^= lsb
                    w = k + lsb.bit_length() - 1
                    if idx_arr[w] == -1:
                        strongconnect(w)
                        if low[w] < low[v]:
                            low[v] = low[w]
                    elif on_stack[w]:
                        if idx_arr[w] < low[v]:
                            low[v] = idx_arr[w]
            else:
                edges = flow_col[v - k]
                while edges:
                    lsb = edges & -edges
                    edges ^= lsb
                    w = lsb.bit_length() - 1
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
            if u_row[r] and idx_arr[r] == -1:
                strongconnect(r)
        for c in range(k):
            if flow_col[c] and idx_arr[k + c] == -1:
                strongconnect(k + c)

        pruned = False
        if scc_cnt > 1:
            for r in range(k):
                ru = u_row[r]
                if not ru:
                    continue
                sr = scc[r]
                fr = flow_row[r]
                shift = r * k
                while ru:
                    lsb = ru & -ru
                    ru ^= lsb
                    c = lsb.bit_length() - 1
                    if sr != scc[k + c]:
                        idx = shift + c
                        forced_val = MINE if (fr & lsb) else SAFE
                        if not assign_fn(idx, forced_val):
                            return False
                        bit = 1 << idx
                        if forced_val == MINE:
                            m_mask |= bit
                        else:
                            s_mask |= bit
                        u_mask ^= bit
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
