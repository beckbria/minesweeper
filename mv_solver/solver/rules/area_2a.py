"""Rule [2A] Area: clues sum the areas of distinct adjacent 4-connected mine regions (composable with [2M], [2E], [2L])."""

from __future__ import annotations

from collections import deque

from mv_solver.models import CellState, GameState, RuleId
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
    check_biregular2_complete,
    choose_bijection_branch,
    choose_biregular2_branch,
    choose_liar_clue_branch,
    propagate_2hitting_set_col,
    propagate_bijection,
    propagate_biregular2,
)


def _mask_to_cells(mask: int) -> list[int]:
    cells: list[int] = []
    bits = mask
    while bits:
        lsb = bits & -bits
        cells.append(lsb.bit_length() - 1)
        bits ^= lsb
    return cells


def _build_mine_components_masked(
    state: SolverState,
) -> tuple[list[int], list[int], list[list[int]], list[int]]:
    n = state.n
    mm = state.mine_mask
    comp_id = [-1] * n
    comp_sizes: list[int] = []
    comp_cells: list[list[int]] = []
    comp_masks: list[int] = []
    rem = mm
    flood4 = state.flood4
    while rem:
        seed = rem & -rem
        cmask = flood4(seed, mm)
        rem ^= cmask
        cid = len(comp_sizes)
        cells: list[int] = []
        bits = cmask
        while bits:
            lsb = bits & -bits
            idx = lsb.bit_length() - 1
            comp_id[idx] = cid
            cells.append(idx)
            bits ^= lsb
        comp_sizes.append(len(cells))
        comp_cells.append(cells)
        comp_masks.append(cmask)
    return comp_id, comp_sizes, comp_cells, comp_masks


def _build_mine_components(
    state: SolverState,
) -> tuple[list[int], list[int], list[list[int]]]:
    comp_id, comp_sizes, comp_cells, _comp_masks = _build_mine_components_masked(state)
    return comp_id, comp_sizes, comp_cells


def _reachability_upper_bound(
    state: SolverState,
    idx: int,
    flowers_colored_mask: int = 0,
) -> tuple[list[int], int]:
    n = state.n
    vals = state.vals
    neigh4 = state.neigh4
    visited = [False] * n
    stack: list[int] = []
    reach: list[int] = []
    mines_in_reach = 0

    if flowers_colored_mask == 0:
        for nb in neigh4[idx]:
            if vals[nb] != SAFE and not visited[nb]:
                visited[nb] = True
                stack.append(nb)
        while stack:
            cur = stack.pop()
            reach.append(cur)
            if vals[cur] == MINE:
                mines_in_reach += 1
            for nb in neigh4[cur]:
                if not visited[nb] and vals[nb] != SAFE:
                    visited[nb] = True
                    stack.append(nb)
    else:
        # Under [2F] Flowers, every colored mine has degree exact 1 in the 4-connected
        # mine graph: no colored cell can be an internal vertex of a mine path, and an
        # edge src -> dst into a colored cell dst is impossible if dst already has a
        # MINE neighbor other than src.
        def add_cell(c_idx: int) -> None:
            nonlocal mines_in_reach
            visited[c_idx] = True
            reach.append(c_idx)
            if vals[c_idx] == MINE:
                mines_in_reach += 1
            if not ((flowers_colored_mask >> c_idx) & 1):
                stack.append(c_idx)

        def colored_edge_allowed(src: int, dst: int) -> bool:
            for nb in neigh4[dst]:
                if nb != src and vals[nb] == MINE:
                    return False
            return True

        for nb in neigh4[idx]:
            if vals[nb] == SAFE or visited[nb]:
                continue
            if (flowers_colored_mask >> nb) & 1:
                mine_nbs = [x for x in neigh4[nb] if vals[x] == MINE]
                if len(mine_nbs) > 1:
                    continue
                if not mine_nbs and not any(vals[x] != SAFE for x in neigh4[nb]):
                    continue
                add_cell(nb)
                nexts = mine_nbs if mine_nbs else [x for x in neigh4[nb] if vals[x] != SAFE]
                for x in nexts:
                    if not visited[x]:
                        if (flowers_colored_mask >> x) & 1:
                            if colored_edge_allowed(nb, x):
                                add_cell(x)
                        else:
                            add_cell(x)
            else:
                add_cell(nb)

        while stack:
            cur = stack.pop()
            for nb in neigh4[cur]:
                if visited[nb] or vals[nb] == SAFE:
                    continue
                if (flowers_colored_mask >> nb) & 1:
                    if colored_edge_allowed(cur, nb):
                        add_cell(nb)
                else:
                    add_cell(nb)

    max_possible = len(reach)
    if state.total_mines is not None:
        mines_outside = state.mine_count - mines_in_reach
        max_possible = min(max_possible, state.total_mines - mines_outside)
    return reach, max_possible


def _reachability_from_seed(
    state: SolverState,
    seed_nb: int,
    flowers_colored_mask: int,
) -> int:
    """Return a sound `[2F]`-bounded upper bound on a single mine component containing `seed_nb`."""
    vals = state.vals
    if vals[seed_nb] == SAFE:
        return 0
    n = state.n
    neigh4 = state.neigh4
    visited = [False] * n
    stack: list[int] = []
    reach_cnt = 0
    mines_in_reach = 0

    def add_cell(c_idx: int) -> None:
        nonlocal reach_cnt, mines_in_reach
        visited[c_idx] = True
        reach_cnt += 1
        if vals[c_idx] == MINE:
            mines_in_reach += 1
        if not ((flowers_colored_mask >> c_idx) & 1):
            stack.append(c_idx)

    def colored_edge_allowed(src: int, dst: int) -> bool:
        for nb in neigh4[dst]:
            if nb != src and vals[nb] == MINE:
                return False
        return True

    if (flowers_colored_mask >> seed_nb) & 1:
        mine_nbs = [x for x in neigh4[seed_nb] if vals[x] == MINE]
        if len(mine_nbs) > 1:
            return 0
        if not mine_nbs and not any(vals[x] != SAFE for x in neigh4[seed_nb]):
            return 0
        add_cell(seed_nb)
        nexts = mine_nbs if mine_nbs else [x for x in neigh4[seed_nb] if vals[x] != SAFE]
        for x in nexts:
            if not visited[x]:
                if (flowers_colored_mask >> x) & 1:
                    if colored_edge_allowed(seed_nb, x):
                        add_cell(x)
                else:
                    add_cell(x)
    else:
        add_cell(seed_nb)

    while stack:
        cur = stack.pop()
        for nb in neigh4[cur]:
            if visited[nb] or vals[nb] == SAFE:
                continue
            if (flowers_colored_mask >> nb) & 1:
                if colored_edge_allowed(cur, nb):
                    add_cell(nb)
            else:
                add_cell(nb)

    if state.total_mines is not None:
        mines_outside = state.mine_count - mines_in_reach
        return min(reach_cnt, state.total_mines - mines_outside)
    return reach_cnt


def _build_clue_pockets(
    state: SolverState,
    clue_indices: list[int],
    exact_component_size: int | None = None,
) -> tuple[list[int], list[int], list[int], list[int], list[int]]:
    """Compute 4-connected non-SAFE pockets reachable from `clue_indices` using bitmask flood-fill."""
    n = state.n
    mm = state.mine_mask
    allowed = state.all_mask ^ state.safe_mask
    seed_all = 0
    expand4 = state.expand4
    for idx in clue_indices:
        seed_all |= expand4(1 << idx)
    seed_all &= allowed

    pocket_id = [-1] * n
    pocket_sizes: list[int] = []
    pocket_mines: list[int] = []
    pocket_masks: list[int] = []
    flood4 = state.flood4
    rem = seed_all
    while rem:
        seed = rem & -rem
        pmask = flood4(seed, allowed)
        rem &= ~pmask
        pid = len(pocket_sizes)
        bits = pmask
        while bits:
            lsb = bits & -bits
            pocket_id[lsb.bit_length() - 1] = pid
            bits ^= lsb
        pocket_sizes.append(pmask.bit_count())
        pocket_mines.append((pmask & mm).bit_count())
        pocket_masks.append(pmask)

    total_mines = state.total_mines
    mine_count = state.mine_count
    if total_mines is None:
        pocket_caps = list(pocket_sizes)
    else:
        pocket_caps = [
            min(sz, total_mines - (mine_count - m))
            for sz, m in zip(pocket_sizes, pocket_mines)
        ]
    if exact_component_size is not None:
        ecs = exact_component_size
        pocket_caps = [min(cap, ecs * (sz // ecs)) for cap, sz in zip(pocket_caps, pocket_sizes)]
    return pocket_id, pocket_sizes, pocket_mines, pocket_caps, pocket_masks


def _build_non_safe_pockets(
    state: SolverState,
) -> tuple[list[int], list[int], list[int], list[int], list[list[int]]]:
    """Compute 4-connected components of non-SAFE cells and per-pocket area upper bounds."""
    n = state.n
    vals = state.vals
    neigh4 = state.neigh4
    pocket_id = [-1] * n
    pocket_sizes: list[int] = []
    pocket_mines: list[int] = []
    pocket_cells: list[list[int]] = []
    for i in range(n):
        if vals[i] != SAFE and pocket_id[i] == -1:
            pid = len(pocket_sizes)
            stack = [i]
            pocket_id[i] = pid
            cells: list[int] = []
            mines = 0
            while stack:
                cur = stack.pop()
                cells.append(cur)
                if vals[cur] == MINE:
                    mines += 1
                for nb in neigh4[cur]:
                    if vals[nb] != SAFE and pocket_id[nb] == -1:
                        pocket_id[nb] = pid
                        stack.append(nb)
            pocket_sizes.append(len(cells))
            pocket_mines.append(mines)
            pocket_cells.append(cells)

    total_mines = state.total_mines
    mine_count = state.mine_count
    if total_mines is None:
        pocket_caps = list(pocket_sizes)
    else:
        pocket_caps = [
            min(sz, total_mines - (mine_count - m))
            for sz, m in zip(pocket_sizes, pocket_mines)
        ]
    return pocket_id, pocket_sizes, pocket_mines, pocket_caps, pocket_cells


def _reachable_adj_cids(
    state: SolverState,
    sources: list[int],
    adj_cids: set[int],
    comp_id: list[int],
    budget: int,
) -> set[int]:
    """Return subset of `adj_cids` reachable from `sources` using <= `budget` cells outside `adj_cids`.

    Uses 0-1 BFS over non-SAFE cells where cells in `adj_cids` have cost 0 and all
    other non-SAFE cells have cost 1. Any `c in adj_cids` NOT returned cannot merge
    with any cell in `sources` without exceeding the clue's slack `budget`.
    """
    if budget < 0 or not adj_cids:
        return set()
    if budget == 0:
        return {comp_id[s] for s in sources if comp_id[s] in adj_cids}

    vals = state.vals
    neigh4 = state.neigh4
    dist: dict[int, int] = {}
    dq: deque[int] = deque()
    for s in sources:
        if vals[s] == SAFE:
            continue
        cost = 0 if comp_id[s] in adj_cids else 1
        if cost <= budget and cost < dist.get(s, budget + 1):
            dist[s] = cost
            if cost == 0:
                dq.appendleft(s)
            else:
                dq.append(s)

    reached: set[int] = set()
    while dq:
        cur = dq.popleft()
        d = dist[cur]
        cid = comp_id[cur]
        if cid in adj_cids:
            reached.add(cid)
        for nb in neigh4[cur]:
            if vals[nb] == SAFE:
                continue
            nd = d if comp_id[nb] in adj_cids else d + 1
            if nd <= budget and nd < dist.get(nb, budget + 1):
                dist[nb] = nd
                if nd == d:
                    dq.appendleft(nb)
                else:
                    dq.append(nb)
    return reached


def _compute_comp_upper_bounds(
    state: SolverState,
    clue_records: list[tuple[int, set[int], int, int]],
    comp_id: list[int],
    comp_sizes: list[int],
    comp_cells: list[list[int]],
    pocket_id: list[int] | None = None,
    pocket_caps: list[int] | None = None,
    comp_masks: list[int] | None = None,
    exact_component_size: int | None = None,
) -> list[int]:
    """Compute sound upper bounds on the final size of each existing MINE component."""
    num_comps = len(comp_sizes)
    if num_comps == 0:
        return []
    vals = state.vals
    neigh4 = state.neigh4
    cap_init = state.total_mines if state.total_mines is not None else state.n
    if exact_component_size is not None and exact_component_size < cap_init:
        cap_init = exact_component_size
    comp_max = [cap_init] * num_comps
    unk_mask = state.all_mask ^ state.mine_mask ^ state.safe_mask
    expand4 = state.expand4

    for cid, cells in enumerate(comp_cells):
        if pocket_id is not None and pocket_caps is not None:
            pid = pocket_id[cells[0]]
            if pid != -1:
                pcap = pocket_caps[pid]
                if pcap < comp_max[cid]:
                    comp_max[cid] = pcap
        if comp_masks is not None:
            is_closed = (expand4(comp_masks[cid]) & unk_mask) == 0
        else:
            is_closed = all(vals[nb] != UNKNOWN for cell in cells for nb in neigh4[cell])
        if is_closed and comp_sizes[cid] < comp_max[cid]:
            comp_max[cid] = comp_sizes[cid]

    for _idx, adj_cids, min_sum, hi in clue_records:
        if len(adj_cids) == 1:
            cid = next(iter(adj_cids))
            if hi < comp_max[cid]:
                comp_max[cid] = hi
        elif len(adj_cids) > 1:
            slack = hi - min_sum
            for cid in adj_cids:
                if comp_sizes[cid] + slack < comp_max[cid]:
                    reached = _reachable_adj_cids(state, comp_cells[cid], adj_cids, comp_id, slack)
                    unreached_sum = sum(comp_sizes[c2] for c2 in adj_cids if c2 not in reached)
                    cap = hi - unreached_sum
                    if cap < comp_max[cid]:
                        comp_max[cid] = cap
    return comp_max


def _tighten_clue_upper_bound(
    state: SolverState,
    ci: int,
    idx: int,
    max_possible: int,
    comp_id: list[int],
    comp_sizes: list[int],
    comp_max: list[int],
    clue_records: list[tuple[int, set[int], int, int]],
    cell_to_clues: dict[int, list[int]],
    pocket_id: list[int] | None = None,
    pocket_caps: list[int] | None = None,
    exact_component_size: int | None = None,
    flowers_colored_mask: int = 0,
) -> int:
    """Tighten a clue's upper bound via component caps, neighbor-clue caps, and pocket caps.

    For a clue's non-SAFE orthogonal neighbors N(q) (|N(q)| <= 4), computes a sound
    subadditive cover bound over all 2^|N(q)| <= 16 subsets of N(q).
    """
    vals = state.vals
    neigh4 = state.neigh4
    nbs = [nb for nb in neigh4[idx] if vals[nb] != SAFE]
    k = len(nbs)
    if k == 0:
        return 0

    full = (1 << k) - 1
    ub = [max_possible] * (1 << k)
    ub[0] = 0
    has_tighter = False

    # 0. Exact component-size singleton cap (e.g. [2G]=4, [2G']=3, [D]=2, [U]=1)
    #    and [2F]-bounded per-neighbor reachability cap when pocket_id is unavailable
    if exact_component_size is not None and exact_component_size < max_possible:
        for bi in range(k):
            ub[1 << bi] = exact_component_size
        has_tighter = True
    if flowers_colored_mask != 0:
        for bi, nb in enumerate(nbs):
            fcap = _reachability_from_seed(state, nb, flowers_colored_mask)
            if fcap < ub[1 << bi]:
                ub[1 << bi] = fcap
                has_tighter = True

    # 1. Per-pocket reachability caps (when non-SAFE pockets are available)
    if pocket_id is not None and pocket_caps is not None:
        pid_masks: dict[int, int] = {}
        for bi, nb in enumerate(nbs):
            pid = pocket_id[nb]
            pid_masks[pid] = pid_masks.get(pid, 0) | (1 << bi)
        if len(pid_masks) > 1:
            for pid, m in pid_masks.items():
                pcap = pocket_caps[pid]
                if pcap < ub[m]:
                    ub[m] = pcap
                    has_tighter = True

    # 2. Existing mine component caps (cells in or 4-adjacent to a component cid)
    touched_cids: set[int] = set()
    for nb in nbs:
        c = comp_id[nb]
        if c != -1:
            touched_cids.add(c)
        else:
            for nb2 in neigh4[nb]:
                c2 = comp_id[nb2]
                if c2 != -1:
                    touched_cids.add(c2)
    for cid in touched_cids:
        cap = comp_max[cid]
        if cap >= max_possible:
            continue
        m = 0
        for bi, nb in enumerate(nbs):
            if comp_id[nb] == cid or (
                vals[nb] == UNKNOWN and any(comp_id[nb2] == cid for nb2 in neigh4[nb])
            ):
                m |= 1 << bi
        if m and cap < ub[m]:
            ub[m] = cap
            has_tighter = True

    # 3. Cross-clue caps from other clues sharing orthogonal neighbors with `idx`
    other_cis: set[int] = set()
    for nb in nbs:
        for oci in cell_to_clues.get(nb, ()):
            if oci != ci:
                other_cis.add(oci)
    for oci in other_cis:
        oidx, oadj, omin, ohi = clue_records[oci]
        if ohi - omin >= max_possible:
            continue
        o_nbs = neigh4[oidx]
        shared: list[int] = []
        m = 0
        for bi, nb in enumerate(nbs):
            if nb in o_nbs:
                m |= 1 << bi
                shared.append(nb)
        if not m:
            continue
        if oadj:
            reached = _reachable_adj_cids(state, shared, oadj, comp_id, ohi - omin)
            unreached_sum = sum(comp_sizes[c2] for c2 in oadj if c2 not in reached)
            cap = ohi - unreached_sum
        else:
            cap = ohi
        if cap < ub[m]:
            ub[m] = cap
            has_tighter = True

    if not has_tighter:
        return max_possible

    # Downward monotonicity + subadditive closure on 2^k <= 16 masks
    for m in range(full, 0, -1):
        v = ub[m]
        for bi in range(k):
            if m & (1 << bi):
                sub = m ^ (1 << bi)
                if v < ub[sub]:
                    ub[sub] = v
    for m in range(1, full + 1):
        sub = (m - 1) & m
        while sub:
            cand = ub[sub] + ub[m ^ sub]
            if cand < ub[m]:
                ub[m] = cand
            sub = (sub - 1) & m

    return ub[full] if ub[full] < max_possible else max_possible


def _clue_frontier_unknowns_mask(
    state: SolverState,
    idx: int,
    mm: int,
    um: int,
) -> int:
    """Return bitmask of UNKNOWN orthogonal neighbors of `idx` and mine components touching `idx`."""
    expand4 = state.expand4
    nb_mask = expand4(1 << idx)
    adj_m = nb_mask & mm
    if adj_m:
        tc = state.flood4(adj_m, mm)
        return (nb_mask | expand4(tc)) & um
    return nb_mask & um


def _clue_frontier_unknowns(
    state: SolverState,
    idx: int,
    comp_id: list[int],
    comp_cells: list[list[int]],
) -> list[int]:
    """Return UNKNOWN orthogonal neighbors of `idx` and of mine components touching `idx`."""
    vals = state.vals
    neigh4 = state.neigh4
    unks: list[int] = []
    seen: set[int] = set()
    for nb in neigh4[idx]:
        if vals[nb] == UNKNOWN and nb not in seen:
            seen.add(nb)
            unks.append(nb)
    adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
    for cid in adj_cids:
        for cell in comp_cells[cid]:
            for nb in neigh4[cell]:
                if vals[nb] == UNKNOWN and nb not in seen:
                    seen.add(nb)
                    unks.append(nb)
    return unks


def _propagate_area_clue(
    state: SolverState,
    idx: int,
    adj_cids: set[int],
    comp_id: list[int],
    comp_sizes: list[int],
    comp_cells: list[list[int]],
    min_sum: int,
    valid_areas: list[int],
    reach: list[int],
    comp_masks: list[int] | None = None,
) -> tuple[bool, bool]:
    """Propagate Area rules for a clue with non-empty sorted `valid_areas`.

    Returns `(ok, topology_changed)`.
    """
    if not valid_areas:
        return False, False
    vals = state.vals
    neigh4 = state.neigh4
    lo = valid_areas[0]
    hi = valid_areas[-1]

    if min_sum > hi:
        return False, False

    # Rule 1: hi == 0 -> all orthogonal neighbors are SAFE
    if hi == 0:
        for nb in neigh4[idx]:
            if vals[nb] == MINE:
                return False, False
            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                return False, False
        return True, False

    # Rule 2: already at max allowed sum -> close orthogonal neighbors of clue and touching components
    if min_sum == hi:
        if comp_masks is not None:
            um = state.all_mask ^ state.mine_mask ^ state.safe_mask
            cm_union = 1 << idx
            for cid in adj_cids:
                cm_union |= comp_masks[cid]
            bits = state.expand4(cm_union) & um
            while bits:
                lsb = bits & -bits
                if not state.assign(lsb.bit_length() - 1, SAFE):
                    return False, False
                bits ^= lsb
            return True, False
        for nb in neigh4[idx]:
            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                return False, False
        for cid in adj_cids:
            for cell in comp_cells[cid]:
                for nb in neigh4[cell]:
                    if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                        return False, False
        return True, False

    # Rule 3: merge-exclusion -> forbid any UNKNOWN touching clue or touching component
    # if making it a mine would push total connected mine area > hi
    if comp_masks is not None:
        um = state.all_mask ^ state.mine_mask ^ state.safe_mask
        cm_union = 1 << idx
        for cid in adj_cids:
            cm_union |= comp_masks[cid]
        cand_bits = state.expand4(cm_union) & um
        while cand_bits:
            lsb = cand_bits & -cand_bits
            u = lsb.bit_length() - 1
            cand_bits ^= lsb
            merged = set(adj_cids)
            for nb in neigh4[u]:
                c2 = comp_id[nb]
                if c2 != -1:
                    merged.add(c2)
            if 1 + sum(comp_sizes[c] for c in merged) > hi:
                if not state.assign(u, SAFE):
                    return False, False
    else:
        candidates: set[int] = set()
        for nb in neigh4[idx]:
            if vals[nb] == UNKNOWN:
                candidates.add(nb)
        for cid in adj_cids:
            for cell in comp_cells[cid]:
                for nb in neigh4[cell]:
                    if vals[nb] == UNKNOWN:
                        candidates.add(nb)
        for u in candidates:
            merged = set(adj_cids)
            for nb in neigh4[u]:
                c2 = comp_id[nb]
                if c2 != -1:
                    merged.add(c2)
            if 1 + sum(comp_sizes[c] for c in merged) > hi:
                if not state.assign(u, SAFE):
                    return False, False

    # Rule 4: lo > 0 and no adjacent mine yet -> force single unknown exit
    if min_sum == 0 and lo > 0:
        unks = [nb for nb in neigh4[idx] if vals[nb] == UNKNOWN]
        if not unks:
            return False, False
        if len(unks) == 1:
            if not state.assign(unks[0], MINE):
                return False, False
            return True, True

    # Rule 5: reachability lower bound -> if all reachable cells are needed to reach lo
    if len(reach) == lo and lo > min_sum:
        assigned_any = False
        for cell in reach:
            if vals[cell] == UNKNOWN:
                if not state.assign(cell, MINE):
                    return False, False
                assigned_any = True
        if assigned_any:
            return True, True

    return True, False


class Area2AConstraint(RuleConstraint):
    """Each clue equals the sum of areas of distinct 4-connected mine regions touching it orthogonally."""

    rule_id = RuleId.R2A
    is_clue_rule = True
    is_expensive = True
    branch_priority_penalty = 6

    def __init__(
        self,
        clues: list[tuple[int, int]],
        *,
        use_modulo: bool = False,
        flowers_colored_mask: int = 0,
        exact_component_size: int | None = None,
    ) -> None:
        if use_modulo:
            for idx, k in clues:
                if k not in (0, 1, 2):
                    raise UnsatisfiableBoardError(
                        f"Area+Modulo [2A][2M] clue {k} at cell index {idx} is not in {{0, 1, 2}}"
                    )
        self.clues = list(clues)
        self.use_modulo = use_modulo
        self.flowers_colored_mask = flowers_colored_mask
        self.exact_component_size = exact_component_size
        self._clue_indices = [idx for idx, _ in self.clues]

    def propagate(self, state: SolverState) -> bool:
        neigh4 = state.neigh4
        vals = state.vals
        use_modulo = self.use_modulo
        fmask = self.flowers_colored_mask
        ecs = self.exact_component_size

        # Handle exact-0 clues first so newly-assigned SAFE cells are visible to pocket/cap bounds
        if not use_modulo:
            for idx, target in self.clues:
                if target == 0:
                    for nb in neigh4[idx]:
                        if vals[nb] == MINE:
                            return False
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False

        comp_id, comp_sizes, comp_cells, comp_masks = _build_mine_components_masked(state)
        if ecs is not None and any(sz > ecs for sz in comp_sizes):
            return False
        if fmask == 0:
            pocket_id, pocket_sizes, pocket_mines, pocket_caps, pocket_masks = (
                _build_clue_pockets(state, self._clue_indices, exact_component_size=ecs)
            )
        else:
            pocket_id = pocket_sizes = pocket_mines = pocket_caps = pocket_masks = None

        # Pass 1: per-clue reachability and initial valid area ranges
        clue_records: list[tuple[int, set[int], int, int]] = []
        clue_work: list[tuple[int, int, set[int], int, list[int], list[int], int, set[int] | None]] = []
        total_mines = state.total_mines
        mine_count = state.mine_count

        for idx, target in self.clues:
            if not use_modulo and target == 0:
                continue
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            if (
                pocket_id is not None
                and pocket_sizes is not None
                and pocket_mines is not None
                and pocket_caps is not None
            ):
                adj_pids = {pocket_id[nb] for nb in neigh4[idx] if pocket_id[nb] != -1}
                max_possible = sum(pocket_caps[pid] for pid in adj_pids)
                if total_mines is not None:
                    mines_in_reach = sum(pocket_mines[pid] for pid in adj_pids)
                    max_possible = min(max_possible, total_mines - (mine_count - mines_in_reach))
                reach: list[int] = []
            else:
                adj_pids = None
                reach, max_possible = _reachability_upper_bound(state, idx, fmask)

            if use_modulo:
                valid = [
                    t
                    for t in range(min_sum, max_possible + 1)
                    if t % 3 == target and (ecs is None or t % ecs == 0)
                ]
            else:
                valid = (
                    [target]
                    if (min_sum <= target <= max_possible and (ecs is None or target % ecs == 0))
                    else []
                )
            if not valid:
                return False
            clue_records.append((idx, adj_cids, min_sum, valid[-1]))
            clue_work.append((idx, target, adj_cids, min_sum, valid, reach, max_possible, adj_pids))

        # Pass 2: cross-clue, component-cap, and pocket-cap upper-bound tightening + propagation
        comp_max = _compute_comp_upper_bounds(
            state,
            clue_records,
            comp_id,
            comp_sizes,
            comp_cells,
            pocket_id,
            pocket_caps,
            comp_masks=comp_masks,
            exact_component_size=ecs,
        )
        cell_to_clues: dict[int, list[int]] = {}
        for ci, (idx, *_rest) in enumerate(clue_records):
            for nb in neigh4[idx]:
                if vals[nb] != SAFE:
                    cell_to_clues.setdefault(nb, []).append(ci)

        for ci, (idx, target, adj_cids, min_sum, valid, reach, max_possible, adj_pids) in enumerate(
            clue_work
        ):
            new_max = _tighten_clue_upper_bound(
                state,
                ci,
                idx,
                max_possible,
                comp_id,
                comp_sizes,
                comp_max,
                clue_records,
                cell_to_clues,
                pocket_id,
                pocket_caps,
                exact_component_size=ecs,
                flowers_colored_mask=fmask,
            )
            if new_max < max_possible:
                max_possible = new_max
                if use_modulo:
                    valid = [t for t in valid if t <= max_possible]
                else:
                    valid = (
                        [target]
                        if (min_sum <= target <= max_possible and (ecs is None or target % ecs == 0))
                        else []
                    )
                if not valid:
                    return False

            if (
                adj_pids is not None
                and pocket_sizes is not None
                and pocket_caps is not None
                and pocket_masks is not None
            ):
                live_pids = [pid for pid in adj_pids if pocket_caps[pid] > 0]
                reach_len = sum(pocket_sizes[pid] for pid in live_pids)
                if reach_len == valid[0] and valid[0] > min_sum:
                    rmask = 0
                    for pid in live_pids:
                        rmask |= pocket_masks[pid]
                    reach = _mask_to_cells(rmask)

            ok, topo_changed = _propagate_area_clue(
                state,
                idx,
                adj_cids,
                comp_id,
                comp_sizes,
                comp_cells,
                min_sum,
                valid,
                reach,
                comp_masks=comp_masks,
            )
            if not ok:
                return False
            if topo_changed:
                return True

        return True

    def check_complete(self, state: SolverState) -> bool:
        neigh4 = state.neigh4
        comp_id, comp_sizes, _ = _build_mine_components(state)
        use_modulo = self.use_modulo

        for idx, target in self.clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
            if actual != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        best_len = 1000
        best_mask = 0
        for idx, _target in self.clues:
            fm = _clue_frontier_unknowns_mask(state, idx, mm, um)
            cnt = fm.bit_count()
            if cnt and cnt < best_len:
                best_len = cnt
                best_mask = fm
        return _mask_to_cells(best_mask) if best_mask else []


class EncryptedArea2E2AConstraint(RuleConstraint):
    """Combined [2E]/[2E^]+[2A] (and optional [2M]): encrypted area sums with k x k cipher board."""

    rule_id = RuleId.R2E
    is_clue_rule = True
    is_expensive = True
    branch_priority_penalty = 6

    def __init__(
        self,
        game_state: GameState,
        *,
        caret: bool = False,
        use_modulo: bool = False,
        flowers_colored_mask: int = 0,
        exact_component_size: int | None = None,
    ) -> None:
        self.caret = caret
        self.rule_id = RuleId.R2E_CARET if caret else RuleId.R2E
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+Area [2E][2A] constraint")
        self.use_modulo = use_modulo
        self.flowers_colored_mask = flowers_colored_mask
        self.exact_component_size = exact_component_size
        sec = game_state.secondary_board
        if sec is not None:
            if sec.rows != sec.cols or (caret and sec.cols < 2):
                raise UnsatisfiableBoardError(
                    f"Encrypted [2E] secondary board must be square, got {sec.rows}x{sec.cols}"
                )
            self.k = sec.cols
        else:
            self.k = 3 if use_modulo else board.rows

        self.clues: list[tuple[int, int]] = []
        self.numeric_clues: list[tuple[int, tuple[int, ...]]] = []
        self.locked_hints: list[tuple[int, int]] = []
        present: set[int] = set()
        rows, cols = board.rows, board.cols
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * cols + c
                if cell.clue_options is not None:
                    digits: list[int] = []
                    letters: list[int] = []
                    for tok in cell.clue_options:
                        if tok.isdigit():
                            dv = int(tok)
                            if dv < 0 or (use_modulo and dv > 2):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted+Area pipe digit {dv} at ({r}, {c}) out of range"
                                )
                            digits.append(dv)
                        elif len(tok) == 1 and tok.isalpha():
                            li = ord(tok.upper()) - ord("A")
                            if not (0 <= li < self.k):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted+Area pipe letter {tok!r} at ({r}, {c}) out of range for k={self.k}"
                                )
                            letters.append(li)
                        else:
                            raise UnsatisfiableBoardError(
                                f"Encrypted+Area pipe token {tok!r} at ({r}, {c}) invalid"
                            )
                    if not letters and digits:
                        self.numeric_clues.append((idx, tuple(sorted(set(digits)))))
                    elif len(letters) == 1:
                        li = letters[0]
                        for dv in digits:
                            if not (0 <= dv < self.k):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted+Area locked digit {dv} at ({r}, {c}) out of range for k={self.k}"
                                )
                            self.locked_hints.append((dv, li))
                        self.clues.append((idx, li))
                        present.add(li)
                    else:
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Area pipe clue {cell.clue_options!r} at ({r}, {c}) unsupported"
                        )
                elif cell.clue_letter:
                    if len(cell.clue_letter) != 1:
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Area clue at ({r}, {c}) invalid letter {cell.clue_letter!r}"
                        )
                    li = ord(cell.clue_letter.upper()) - ord("A")
                    if not (0 <= li < self.k):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Area letter {cell.clue_letter!r} at ({r}, {c}) out of range for k={self.k}"
                        )
                    self.clues.append((idx, li))
                    present.add(li)
                elif cell.clue_value is not None:
                    if cell.clue_value < 0 or (use_modulo and cell.clue_value > 2):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Area numeric clue {cell.clue_value} at ({r}, {c}) out of range"
                        )
                    self.numeric_clues.append((idx, (cell.clue_value,)))
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Area clue at ({r}, {c}) missing clue_letter/clue_value"
                    )
        self.present_letters: list[int] = sorted(present)
        self._clue_indices = [idx for idx, _ in self.numeric_clues] + [
            idx for idx, _ in self.clues
        ]

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        caret = self.caret
        prev_mark = state.mark()
        for d_lock, l_col in self.locked_hints:
            sidx = d_lock * k + l_col
            if state.sec_vals[sidx] == SAFE:
                return False
            if state.sec_vals[sidx] == UNKNOWN and not state.assign_sec(sidx, MINE):
                return False
        if caret:
            if not propagate_biregular2(state, k):
                return False
        else:
            if not propagate_bijection(state, k):
                return False
        if state.mark() > prev_mark:
            return True

        neigh4 = state.neigh4
        vals = state.vals
        sec = state.sec_vals
        comp_id, comp_sizes, comp_cells, comp_masks = _build_mine_components_masked(state)
        use_modulo = self.use_modulo
        fmask = self.flowers_colored_mask
        ecs = self.exact_component_size
        if ecs is not None and any(sz > ecs for sz in comp_sizes):
            return False
        if fmask == 0:
            pocket_id, pocket_sizes, pocket_mines, pocket_caps, pocket_masks = (
                _build_clue_pockets(state, self._clue_indices, exact_component_size=ecs)
            )
        else:
            pocket_id = pocket_sizes = pocket_mines = pocket_caps = pocket_masks = None

        total_mines = state.total_mines
        mine_count = state.mine_count
        clue_records: list[tuple[int, set[int], int, int]] = []
        # (is_letter, idx, targets_or_lcol, adj_cids, min_sum, valid, reach, max_possible, adj_pids, allowed_d)
        clue_work: list[
            tuple[
                bool,
                int,
                int | tuple[int, ...],
                set[int],
                int,
                list[int],
                list[int],
                int,
                set[int] | None,
                set[int] | None,
            ]
        ] = []

        def _reach_info(idx: int) -> tuple[list[int], int, set[int] | None]:
            if (
                pocket_id is not None
                and pocket_sizes is not None
                and pocket_mines is not None
                and pocket_caps is not None
            ):
                adj_pids = {pocket_id[nb] for nb in neigh4[idx] if pocket_id[nb] != -1}
                mp = sum(pocket_caps[pid] for pid in adj_pids)
                if total_mines is not None:
                    mir = sum(pocket_mines[pid] for pid in adj_pids)
                    mp = min(mp, total_mines - (mine_count - mir))
                return [], mp, adj_pids
            r, mp = _reachability_upper_bound(state, idx, fmask)
            return r, mp, None

        for idx, targets in self.numeric_clues:
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            reach, max_possible, adj_pids = _reach_info(idx)
            if use_modulo:
                valid = [
                    t
                    for t in range(min_sum, max_possible + 1)
                    if (t % 3) in targets and (ecs is None or t % ecs == 0)
                ]
            else:
                valid = [
                    t
                    for t in targets
                    if min_sum <= t <= max_possible and (ecs is None or t % ecs == 0)
                ]
            if not valid:
                return False
            clue_records.append((idx, adj_cids, min_sum, valid[-1]))
            clue_work.append(
                (False, idx, targets, adj_cids, min_sum, valid, reach, max_possible, adj_pids, None)
            )

        for idx, l_col in self.clues:
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            reach, max_possible, adj_pids = _reach_info(idx)

            allowed_d: set[int] = set()
            for d in range(k):
                sidx = d * k + l_col
                if use_modulo:
                    feasible_d = d in (0, 1, 2) and any(
                        t % 3 == d and (ecs is None or t % ecs == 0)
                        for t in range(min_sum, max_possible + 1)
                    )
                else:
                    feasible_d = (min_sum <= d <= max_possible) and (ecs is None or d % ecs == 0)
                if not feasible_d:
                    if not caret:
                        if sec[sidx] == MINE:
                            return False
                        if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                            return False
                elif sec[sidx] != SAFE:
                    allowed_d.add(d)

            if not allowed_d:
                return False
            if use_modulo:
                valid = [
                    t
                    for t in range(min_sum, max_possible + 1)
                    if (t % 3) in allowed_d and (ecs is None or t % ecs == 0)
                ]
            else:
                valid = sorted(
                    d
                    for d in allowed_d
                    if min_sum <= d <= max_possible and (ecs is None or d % ecs == 0)
                )
            if not valid:
                return False
            clue_records.append((idx, adj_cids, min_sum, valid[-1]))
            clue_work.append(
                (True, idx, l_col, adj_cids, min_sum, valid, reach, max_possible, adj_pids, allowed_d)
            )

        comp_max = _compute_comp_upper_bounds(
            state,
            clue_records,
            comp_id,
            comp_sizes,
            comp_cells,
            pocket_id,
            pocket_caps,
            comp_masks=comp_masks,
            exact_component_size=ecs,
        )
        cell_to_clues: dict[int, list[int]] = {}
        for ci, (idx, *_rest) in enumerate(clue_records):
            for nb in neigh4[idx]:
                if vals[nb] != SAFE:
                    cell_to_clues.setdefault(nb, []).append(ci)

        by_letter_masks: dict[int, list[int]] = {}
        for ci, (
            is_letter,
            idx,
            tag,
            adj_cids,
            min_sum,
            valid,
            reach,
            max_possible,
            adj_pids,
            allowed_d,
        ) in enumerate(clue_work):
            new_max = _tighten_clue_upper_bound(
                state,
                ci,
                idx,
                max_possible,
                comp_id,
                comp_sizes,
                comp_max,
                clue_records,
                cell_to_clues,
                pocket_id,
                pocket_caps,
                exact_component_size=ecs,
                flowers_colored_mask=fmask,
            )
            if new_max < max_possible:
                max_possible = new_max
                if is_letter:
                    assert allowed_d is not None and isinstance(tag, int)
                    l_col = tag
                    new_allowed: set[int] = set()
                    for d in allowed_d:
                        sidx = d * k + l_col
                        if use_modulo:
                            feasible_d = any(
                                t % 3 == d and (ecs is None or t % ecs == 0)
                                for t in range(min_sum, max_possible + 1)
                            )
                        else:
                            feasible_d = (min_sum <= d <= max_possible) and (
                                ecs is None or d % ecs == 0
                            )
                        if not feasible_d:
                            if not caret:
                                if sec[sidx] == MINE:
                                    return False
                                if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                    return False
                        elif sec[sidx] != SAFE:
                            new_allowed.add(d)
                    if not new_allowed:
                        return False
                    allowed_d = new_allowed
                    if use_modulo:
                        valid = [
                            t
                            for t in range(min_sum, max_possible + 1)
                            if (t % 3) in new_allowed and (ecs is None or t % ecs == 0)
                        ]
                    else:
                        valid = sorted(
                            d
                            for d in new_allowed
                            if min_sum <= d <= max_possible and (ecs is None or d % ecs == 0)
                        )
                else:
                    assert isinstance(tag, tuple)
                    if use_modulo:
                        valid = [t for t in valid if t <= max_possible]
                    else:
                        valid = [
                            t
                            for t in tag
                            if min_sum <= t <= max_possible and (ecs is None or t % ecs == 0)
                        ]
                if not valid:
                    return False

            if caret and is_letter and allowed_d is not None:
                assert isinstance(tag, int)
                by_letter_masks.setdefault(tag, []).append(sum(1 << d for d in allowed_d))

            if (
                adj_pids is not None
                and pocket_sizes is not None
                and pocket_caps is not None
                and pocket_masks is not None
            ):
                live_pids = [pid for pid in adj_pids if pocket_caps[pid] > 0]
                reach_len = sum(pocket_sizes[pid] for pid in live_pids)
                if reach_len == valid[0] and valid[0] > min_sum:
                    rmask = 0
                    for pid in live_pids:
                        rmask |= pocket_masks[pid]
                    reach = _mask_to_cells(rmask)

            ok, topo_changed = _propagate_area_clue(
                state,
                idx,
                adj_cids,
                comp_id,
                comp_sizes,
                comp_cells,
                min_sum,
                valid,
                reach,
                comp_masks=comp_masks,
            )
            if not ok:
                return False
            if topo_changed:
                return True

        if caret and by_letter_masks:
            for l_col, masks in by_letter_masks.items():
                if not propagate_2hitting_set_col(state, k, l_col, masks):
                    return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.k
        if self.caret:
            if not check_biregular2_complete(state, k):
                return False
        else:
            if not check_bijection_complete(state, k):
                return False
        sec = state.sec_vals
        letter_to_digits: list[set[int]] = [set() for _ in range(k)]
        for d in range(k):
            base = d * k
            for l_col in range(k):
                if sec[base + l_col] == MINE:
                    letter_to_digits[l_col].add(d)
        neigh4 = state.neigh4
        comp_id, comp_sizes, _ = _build_mine_components(state)
        use_modulo = self.use_modulo
        for idx, targets in self.numeric_clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
            if actual not in targets:
                return False
        for idx, l_col in self.clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
            if actual not in letter_to_digits[l_col]:
                return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        if self.caret:
            return choose_biregular2_branch(
                state,
                self.k,
                priority_cols=self.present_letters,
                priority_only=state.unknown_count > 0,
            )
        return choose_bijection_branch(
            state,
            self.k,
            priority_cols=self.present_letters,
            priority_only=state.unknown_count > 0,
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        sec = state.sec_vals
        k = self.k
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        best_score = 1000
        best_mask = 0
        for idx, _target in self.numeric_clues:
            fm = _clue_frontier_unknowns_mask(state, idx, mm, um)
            cnt = fm.bit_count()
            if cnt and 10 + cnt < best_score:
                best_score = 10 + cnt
                best_mask = fm
        for idx, l_col in self.clues:
            fm = _clue_frontier_unknowns_mask(state, idx, mm, um)
            cnt = fm.bit_count()
            if not cnt:
                continue
            allowed = sum(1 for d in range(k) if sec[d * k + l_col] != SAFE)
            score = allowed * 10 + cnt
            if score < best_score:
                best_score = score
                best_mask = fm
        return _mask_to_cells(best_mask) if best_mask else []


class LiarArea2L2AConstraint(RuleConstraint):
    """Combined [2L]/[2L']+[2A] (and optional [2M]): 1 liar or non-liar/row&col; liar shifts area sum by ±1."""

    rule_id = RuleId.R2L
    is_clue_rule = True
    is_expensive = True
    branch_priority_penalty = 6

    def __init__(
        self,
        game_state: GameState,
        *,
        liar_prime: bool = False,
        use_modulo: bool = False,
        flowers_colored_mask: int = 0,
        exact_component_size: int | None = None,
    ) -> None:
        self.liar_prime = liar_prime
        self.rule_id = RuleId.R2L_PRIME if liar_prime else RuleId.R2L
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar+Area [2L][2A] constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.k = board.rows
        self.use_modulo = use_modulo
        self.flowers_colored_mask = flowers_colored_mask
        self.exact_component_size = exact_component_size
        self.clues: list[tuple[int, int]] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None or cell.clue_value < 0 or (use_modulo and cell.clue_value > 3):
                    raise UnsatisfiableBoardError(
                        f"Liar+Area [2L][2A] clue at ({r}, {c}) invalid value {cell.clue_value!r}"
                    )
                self.clues.append((r * self.k + c, cell.clue_value))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)
        self._clue_indices = [idx for idx, _ in self.clues]

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        n = state.n
        vals = state.vals
        sec = state.sec_vals

        for i in range(n):
            if vals[i] == MINE:
                if sec[i] == MINE:
                    return False
                if sec[i] == UNKNOWN and not state.assign_sec(i, SAFE):
                    return False
            elif sec[i] == MINE:
                if vals[i] == MINE:
                    return False
                if vals[i] == UNKNOWN and not state.assign(i, SAFE):
                    return False

        prev_mark = state.mark()
        if not propagate_bijection(state, k):
            return False
        if state.mark() > prev_mark:
            return True

        neigh4 = state.neigh4
        comp_id, comp_sizes, comp_cells, comp_masks = _build_mine_components_masked(state)
        use_modulo = self.use_modulo
        fmask = self.flowers_colored_mask
        ecs = self.exact_component_size
        if ecs is not None and any(sz > ecs for sz in comp_sizes):
            return False
        if fmask == 0:
            pocket_id, pocket_sizes, pocket_mines, pocket_caps, pocket_masks = (
                _build_clue_pockets(state, self._clue_indices, exact_component_size=ecs)
            )
        else:
            pocket_id = pocket_sizes = pocket_mines = pocket_caps = pocket_masks = None

        total_mines = state.total_mines
        mine_count = state.mine_count
        clue_records: list[tuple[int, set[int], int, int]] = []
        clue_work: list[
            tuple[
                int,
                set[int],
                int,
                list[int],
                list[int],
                list[int],
                list[int],
                int,
                set[int] | None,
            ]
        ] = []

        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        for idx, target in self.clues:
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            if (
                pocket_id is not None
                and pocket_sizes is not None
                and pocket_mines is not None
                and pocket_caps is not None
            ):
                adj_pids: set[int] | None = {
                    pocket_id[nb] for nb in neigh4[idx] if pocket_id[nb] != -1
                }
                max_possible = sum(pocket_caps[pid] for pid in adj_pids)
                if total_mines is not None:
                    mines_in_reach = sum(pocket_mines[pid] for pid in adj_pids)
                    max_possible = min(max_possible, total_mines - (mine_count - mines_in_reach))
                reach: list[int] = []
            else:
                adj_pids = None
                reach, max_possible = _reachability_upper_bound(state, idx, fmask)

            if use_modulo:
                truth_valid = [
                    t
                    for t in range(min_sum, max_possible + 1)
                    if t % 3 == target and (ecs is None or t % ecs == 0)
                ]
                liar_res = {tc for tc in (target - 1, target + 1) if 0 <= tc <= 2}
                liar_valid = [
                    t
                    for t in range(min_sum, max_possible + 1)
                    if (t % 3) in liar_res and (ecs is None or t % ecs == 0)
                ]
            else:
                truth_valid = (
                    [target]
                    if (min_sum <= target <= max_possible and (ecs is None or target % ecs == 0))
                    else []
                )
                liar_valid = [
                    tc
                    for tc in (target - 1, target + 1)
                    if tc >= 0
                    and min_sum <= tc <= max_possible
                    and (ecs is None or tc % ecs == 0)
                ]

            sv = sec[idx]
            if sv == truth_val:
                valid = truth_valid
            elif sv == liar_val:
                valid = liar_valid
            else:
                if not truth_valid and not liar_valid:
                    return False
                if not truth_valid:
                    if not state.assign_sec(idx, liar_val):
                        return False
                    return True
                if not liar_valid:
                    if not state.assign_sec(idx, truth_val):
                        return False
                    return True
                valid = sorted(set(truth_valid) | set(liar_valid))

            if not valid:
                return False
            clue_records.append((idx, adj_cids, min_sum, valid[-1]))
            clue_work.append(
                (idx, adj_cids, min_sum, truth_valid, liar_valid, valid, reach, max_possible, adj_pids)
            )

        comp_max = _compute_comp_upper_bounds(
            state,
            clue_records,
            comp_id,
            comp_sizes,
            comp_cells,
            pocket_id,
            pocket_caps,
            comp_masks=comp_masks,
            exact_component_size=ecs,
        )
        cell_to_clues: dict[int, list[int]] = {}
        for ci, (idx, *_rest) in enumerate(clue_records):
            for nb in neigh4[idx]:
                if vals[nb] != SAFE:
                    cell_to_clues.setdefault(nb, []).append(ci)

        for ci, (
            idx,
            adj_cids,
            min_sum,
            truth_valid,
            liar_valid,
            valid,
            reach,
            max_possible,
            adj_pids,
        ) in enumerate(clue_work):
            new_max = _tighten_clue_upper_bound(
                state,
                ci,
                idx,
                max_possible,
                comp_id,
                comp_sizes,
                comp_max,
                clue_records,
                cell_to_clues,
                pocket_id,
                pocket_caps,
                exact_component_size=ecs,
                flowers_colored_mask=fmask,
            )
            if new_max < max_possible:
                max_possible = new_max
                truth_valid = [t for t in truth_valid if t <= max_possible]
                liar_valid = [t for t in liar_valid if t <= max_possible]
                sv = sec[idx]
                if sv == truth_val:
                    valid = truth_valid
                elif sv == liar_val:
                    valid = liar_valid
                else:
                    if not truth_valid and not liar_valid:
                        return False
                    if not truth_valid:
                        if not state.assign_sec(idx, liar_val):
                            return False
                        return True
                    if not liar_valid:
                        if not state.assign_sec(idx, truth_val):
                            return False
                        return True
                    valid = sorted(set(truth_valid) | set(liar_valid))
                if not valid:
                    return False

            if (
                adj_pids is not None
                and pocket_sizes is not None
                and pocket_caps is not None
                and pocket_masks is not None
            ):
                live_pids = [pid for pid in adj_pids if pocket_caps[pid] > 0]
                reach_len = sum(pocket_sizes[pid] for pid in live_pids)
                if reach_len == valid[0] and valid[0] > min_sum:
                    rmask = 0
                    for pid in live_pids:
                        rmask |= pocket_masks[pid]
                    reach = _mask_to_cells(rmask)

            ok, topo_changed = _propagate_area_clue(
                state,
                idx,
                adj_cids,
                comp_id,
                comp_sizes,
                comp_cells,
                min_sum,
                valid,
                reach,
                comp_masks=comp_masks,
            )
            if not ok:
                return False
            if topo_changed:
                return True

        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.k
        if not check_bijection_complete(state, k):
            return False
        vals = state.vals
        sec = state.sec_vals
        for i in range(state.n):
            if vals[i] == MINE and sec[i] == MINE:
                return False
        neigh4 = state.neigh4
        comp_id, comp_sizes, _ = _build_mine_components(state)
        truth_val = MINE if self.liar_prime else SAFE
        use_modulo = self.use_modulo
        for idx, target in self.clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
            if sec[idx] == truth_val:
                if actual != target:
                    return False
            else:
                if abs(actual - target) != 1:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        return choose_liar_clue_branch(
            state,
            self.k,
            self._clue_indices,
            priority_cols=self.clue_cols,
            priority_rows=self.clue_rows,
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        sec = state.sec_vals
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        best_score = 1000
        best_mask = 0
        for idx, _target in self.clues:
            fm = _clue_frontier_unknowns_mask(state, idx, mm, um)
            cnt = fm.bit_count()
            if not cnt:
                continue
            status_pen = 0 if sec[idx] != UNKNOWN else 5
            score = status_pen + cnt
            if score < best_score:
                best_score = score
                best_mask = fm
        return _mask_to_cells(best_mask) if best_mask else []
