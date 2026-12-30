"""MV1 connectivity global rules: [C] Connected and [O] Outside."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


def _mask_to_indices(mask: int) -> list[int]:
    out: list[int] = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


def _assign_mask(state: SolverState, mask: int, val: int) -> bool:
    while mask:
        lsb = mask & -mask
        if not state.assign(lsb.bit_length() - 1, val):
            return False
        mask ^= lsb
    return True


def _propagate_single_component(
    state: SolverState,
    neigh: list[list[int]],
    target_val: int,
    blocked_val: int,
    min_total: int | None,
    use_8_conn: bool = False,
) -> bool:
    """Enforce that all cells of `target_val` form at most one connected component.

    Uses O(1)-op bitmask flood-fill for pocket/connectivity fast-paths and a
    single-pass O(V + E) Tarjan DFS to find all articulation points at once when
    multiple disconnected `target_val` components exist.
    """
    n = state.n
    if n == 0:
        return True
    vals = state.vals
    all_m = state.all_mask
    mine_m = state.mine_mask
    safe_m = state.safe_mask
    unk_m = all_m ^ mine_m ^ safe_m

    if target_val == MINE:
        target_mask = mine_m
        non_blocked = all_m ^ safe_m
    else:
        target_mask = safe_m
        non_blocked = all_m ^ mine_m

    flood = state.flood8 if use_8_conn else state.flood4

    if target_mask == 0:
        if min_total is not None and min_total > 0:
            rem = non_blocked
            has_viable = False
            while rem:
                seed = rem & -rem
                pocket = flood(seed, rem)
                rem ^= pocket
                if pocket.bit_count() >= min_total:
                    has_viable = True
                else:
                    if not _assign_mask(state, pocket & unk_m, blocked_val):
                        return False
            if not has_viable:
                return False
        return True

    root_bit = target_mask & -target_mask
    pocket = flood(root_bit, non_blocked)

    # Any target_val cell outside `pocket` means >= 2 disjoint pockets -> UNSAT
    if target_mask & ~pocket:
        return False
    if min_total is not None and pocket.bit_count() < min_total:
        return False

    # Unknown cells outside the unique viable pocket cannot be target_val
    outside_unk = unk_m & ~pocket
    if outside_unk:
        if not _assign_mask(state, outside_unk, blocked_val):
            return False

    # Fast-path: if all target_val cells are already 1 connected component,
    # no UNKNOWN cell can be an articulation point separating them.
    if flood(root_bit, target_mask) == target_mask:
        return True

    # Single-pass O(V + E) Tarjan DFS rooted at `root` (which has target_val).
    # Any UNKNOWN vertex `u` with a child `v` having low[v] >= disc[u] whose
    # subtree contains a target_val cell separates that cell from `root` and
    # MUST be assigned `target_val`.
    root = root_bit.bit_length() - 1
    disc = [-1] * n
    low = [0] * n
    cuts: list[int] = []
    timer = 0

    def dfs(u: int, parent: int) -> bool:
        nonlocal timer
        d = timer
        disc[u] = d
        low[u] = d
        timer = d + 1
        has_t = vals[u] == target_val
        u_is_unk = vals[u] == UNKNOWN
        for v in neigh[u]:
            if vals[v] == blocked_val:
                continue
            dv = disc[v]
            if dv == -1:
                child_has = dfs(v, u)
                lv = low[v]
                if lv < low[u]:
                    low[u] = lv
                if child_has:
                    has_t = True
                    if lv >= d and u_is_unk:
                        cuts.append(u)
            elif v != parent and dv < low[u]:
                low[u] = dv
        return has_t

    dfs(root, -1)

    for u in cuts:
        if vals[u] == UNKNOWN and not state.assign(u, target_val):
            return False
    return True


def _smallest_comp_exits_mask(
    state: SolverState,
    comp_source_mask: int,
    unk_mask: int,
    use_8_conn: bool = False,
) -> list[int]:
    """Return unknown neighbor indices of the smallest connected component in `comp_source_mask`."""
    flood = state.flood8 if use_8_conn else state.flood4
    expand = state.expand8 if use_8_conn else state.expand4
    rem = comp_source_mask
    best_comp = 0
    best_sz = state.n + 1
    while rem:
        seed = rem & -rem
        comp = flood(seed, rem)
        rem ^= comp
        sz = comp.bit_count()
        if sz < best_sz:
            best_sz = sz
            best_comp = comp
    if best_comp:
        exits = expand(best_comp) & unk_mask
        if exits:
            return _mask_to_indices(exits)
    return []


class ConnectedCConstraint(RuleConstraint):
    """MV1 `[C]` Connected: all mines form a single 8-connected component."""

    rule_id = RuleId.C
    is_clue_rule = False
    is_expensive = True

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols

    def propagate(self, state: SolverState) -> bool:
        return _propagate_single_component(
            state, state.neigh8, MINE, SAFE, state.total_mines, use_8_conn=True
        )

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        if mm == 0:
            return True
        return state.flood8(mm & -mm, mm) == mm

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        mm = state.mine_mask
        if mm == 0:
            return []
        if state.flood8(mm & -mm, mm) == mm:
            return []
        unk_m = state.all_mask ^ mm ^ state.safe_mask
        return _smallest_comp_exits_mask(state, mm, unk_m, use_8_conn=True)


class OutsideOConstraint(RuleConstraint):
    """MV1 `[O]` Outside: all non-mines are 4-connected; all mines 4-connect to border."""

    rule_id = RuleId.O
    is_clue_rule = False
    is_expensive = True

    def __init__(self, rows: int, cols: int) -> None:
        self.rows = rows
        self.cols = cols
        n = rows * cols
        self.border: set[int] = {
            r * cols + c
            for r in range(rows)
            for c in range(cols)
            if r == 0 or r == rows - 1 or c == 0 or c == cols - 1
        }
        self.border_list: list[int] = sorted(self.border)
        self.is_border: list[bool] = [i in self.border for i in range(n)]
        b_mask = 0
        for b in self.border_list:
            b_mask |= 1 << b
        self.border_mask: int = b_mask
        tl_mask = 0
        for r in range(rows - 1):
            base = r * cols
            for c in range(cols - 1):
                tl_mask |= 1 << (base + c)
        self.tl_mask: int = tl_mask

    def propagate(self, state: SolverState) -> bool:
        n = state.n
        if n == 0:
            return True
        vals = state.vals
        neigh4 = state.neigh4

        # 0. Planar topology invariant (Jordan Curve Theorem):
        #    Since SAFE cells form one 4-connected component and MINE cells all 4-connect
        #    to the exterior border, no 2x2 checkerboard (`S M / M S` or `M S / S M`) can
        #    ever occur in a valid `[O]` board. Enforce in O(1) bitops across all 2x2 blocks.
        tl = self.tl_mask
        if tl:
            cols = self.cols
            sm = state.safe_mask
            mm = state.mine_mask
            um = state.all_mask ^ sm ^ mm
            a_s, b_s, c_s, d_s = sm, sm >> 1, sm >> cols, sm >> (cols + 1)
            a_m, b_m, c_m, d_m = mm, mm >> 1, mm >> cols, mm >> (cols + 1)
            if ((a_s & d_s & b_m & c_m) | (a_m & d_m & b_s & c_s)) & tl:
                return False
            a_u, b_u, c_u, d_u = um, um >> 1, um >> cols, um >> (cols + 1)
            force_safe = (
                (((a_s & d_s & b_m & c_u) & tl) << cols)
                | (((a_s & d_s & c_m & b_u) & tl) << 1)
                | (((b_s & c_s & a_m & d_u) & tl) << (cols + 1))
                | ((b_s & c_s & d_m & a_u) & tl)
            )
            force_mine = (
                (((a_m & d_m & b_s & c_u) & tl) << cols)
                | (((a_m & d_m & c_s & b_u) & tl) << 1)
                | (((b_m & c_m & a_s & d_u) & tl) << (cols + 1))
                | ((b_m & c_m & d_s & a_u) & tl)
            )
            if force_safe & force_mine:
                return False
            if force_safe and not _assign_mask(state, force_safe, SAFE):
                return False
            if force_mine and not _assign_mask(state, force_mine, MINE):
                return False

        # 1. All SAFE cells form a single 4-connected component
        min_safe = (n - state.total_mines) if state.total_mines is not None else None
        if not _propagate_single_component(
            state, neigh4, SAFE, MINE, min_safe, use_8_conn=False
        ):
            return False

        # 2. All MINE cells must be 4-connected to the border through non-SAFE cells
        all_m = state.all_mask
        sm = state.safe_mask
        mm = state.mine_mask
        unk_m = all_m ^ mm ^ sm
        non_safe = all_m ^ sm

        reach = state.flood4(self.border_mask, non_safe)
        if mm & ~reach:
            return False
        enclosed_unk = unk_m & ~reach
        if enclosed_unk:
            if not _assign_mask(state, enclosed_unk, SAFE):
                return False

        # 3. Single-pass O(V + E) Tarjan DFS with virtual border super-node to find
        #    all UNKNOWN cut vertices separating interior MINE cells from the border.
        if mm == 0:
            return True
        border_mines = state.flood4(self.border_mask, mm)
        if border_mines == mm:
            # All mines already 4-connect to the border -> no cut vertices needed.
            return True

        is_border = self.is_border
        disc = [-1] * n
        low = [0] * n
        cuts: list[int] = []
        timer = 1  # Virtual border super-node has disc = 0

        def dfs(u: int, parent: int) -> bool:
            nonlocal timer
            d = timer
            disc[u] = d
            # Any border cell reached from a non-virtual parent has a back-edge to virtual root (0).
            lu = 0 if (parent != -1 and is_border[u]) else d
            low[u] = lu
            timer = d + 1
            has_m = vals[u] == MINE
            u_is_unk = vals[u] == UNKNOWN
            for v in neigh4[u]:
                if vals[v] == SAFE:
                    continue
                dv = disc[v]
                if dv == -1:
                    child_has = dfs(v, u)
                    lv = low[v]
                    if lv < lu:
                        lu = lv
                        low[u] = lu
                    if child_has:
                        has_m = True
                        if lv >= d and u_is_unk:
                            cuts.append(u)
                elif v != parent and dv < lu:
                    lu = dv
                    low[u] = lu
            return has_m

        for b in self.border_list:
            if vals[b] != SAFE and disc[b] == -1:
                dfs(b, -1)

        for u in cuts:
            if vals[u] == UNKNOWN and not state.assign(u, MINE):
                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        sm = state.safe_mask
        if sm and state.flood4(sm & -sm, sm) != sm:
            return False
        mm = state.mine_mask
        if mm and state.flood4(self.border_mask, mm) != mm:
            return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        mm = state.mine_mask
        sm = state.safe_mask
        unk_m = state.all_mask ^ mm ^ sm
        if mm:
            interior_mines = mm & ~state.flood4(self.border_mask, mm)
            if interior_mines:
                exits = _smallest_comp_exits_mask(
                    state, interior_mines, unk_m, use_8_conn=False
                )
                if exits:
                    return exits
        if sm and state.flood4(sm & -sm, sm) != sm:
            exits = _smallest_comp_exits_mask(state, sm, unk_m, use_8_conn=False)
            if exits:
                return exits
        return []
