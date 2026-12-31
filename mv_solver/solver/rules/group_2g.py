"""Rule [2G] Group: every 4-connected mine region has exact size 4."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import _assign_mask, _mask_to_indices

GROUP_SIZE = 4
GROUP_PRIME_SIZE = 3


class Group2GConstraint(RuleConstraint):
    """Enforces that every orthogonally connected component of mines has size 4.

    Diagonal touching between distinct size-4 mine regions is allowed.
    """

    rule_id = RuleId.R2G
    is_clue_rule = False

    def __init__(self, group_size: int = GROUP_SIZE) -> None:
        self.group_size = group_size

    def propagate(self, state: SolverState) -> bool:
        k = self.group_size
        if state.total_mines is not None and state.total_mines % k != 0:
            return False
        n = state.n
        if n == 0:
            return True

        mm = state.mine_mask
        sm = state.safe_mask
        all_m = state.all_mask
        unk_m = all_m ^ mm ^ sm
        non_safe = all_m ^ sm
        neigh4 = state.neigh4

        # 1. Identify all 4-connected components of MINE cells via bitmask flood-fill
        completed_mask = 0
        incomplete_mm = 0
        comp_id = [-1] * n
        inc_comps: list[tuple[int, int]] = []  # (comp_mask, size)

        rem = mm
        while rem:
            seed = rem & -rem
            comp_m = state.flood4(seed, rem)
            rem ^= comp_m
            size = comp_m.bit_count()
            if size > k:
                return False
            if size == k:
                completed_mask |= comp_m
            else:
                cid = len(inc_comps)
                inc_comps.append((comp_m, size))
                incomplete_mm |= comp_m
                cb = comp_m
                while cb:
                    lsb = cb & -cb
                    comp_id[lsb.bit_length() - 1] = cid
                    cb ^= lsb

        # 2. Close completed components (size == k) -> all orthogonal unknown neighbors are SAFE
        if completed_mask:
            close_u = state.expand4(completed_mask) & unk_m
            if close_u:
                if not _assign_mask(state, close_u, SAFE):
                    return False
                unk_m ^= close_u
                non_safe ^= close_u

        # 3. Forbid any UNKNOWN cell whose orthogonal mine neighbors would merge to > k
        if len(inc_comps) >= 2:
            cand_u = state.expand4(incomplete_mm) & unk_m
            bad_u = 0
            bits = cand_u
            while bits:
                lsb = bits & -bits
                u = lsb.bit_length() - 1
                bits ^= lsb
                adj_sum = 1
                c0 = -1
                c1 = -1
                c2 = -1
                for nb in neigh4[u]:
                    cid = comp_id[nb]
                    if cid != -1 and cid != c0 and cid != c1 and cid != c2:
                        if c0 == -1:
                            c0 = cid
                        elif c1 == -1:
                            c1 = cid
                        else:
                            c2 = cid
                        adj_sum += inc_comps[cid][1]
                if adj_sum > k:
                    bad_u |= lsb
            if bad_u:
                if not _assign_mask(state, bad_u, SAFE):
                    return False
                unk_m ^= bad_u
                non_safe ^= bad_u

        # 4. For each incomplete component (size < k), check single-exit growth & reachable pocket size
        for comp_m, _size in inc_comps:
            unk_border = state.expand4(comp_m) & unk_m
            if unk_border == 0:
                return False
            if (unk_border & (unk_border - 1)) == 0:
                if not state.assign(unk_border.bit_length() - 1, MINE):
                    return False
                return True

            reach = state.flood4(comp_m, non_safe)
            rsz = reach.bit_count()
            if rsz < k:
                return False
            if rsz == k:
                fill_u = reach & unk_m
                if fill_u and not _assign_mask(state, fill_u, MINE):
                    return False
                return True

        # 5. Dead-pocket elimination + global packing upper bound
        rem = non_safe
        max_packable = 0
        while rem:
            seed = rem & -rem
            pocket = state.flood4(seed, rem)
            rem ^= pocket
            psize = pocket.bit_count()
            if psize < k:
                if pocket & mm:
                    return False
                dead_u = pocket & unk_m
                if dead_u and not _assign_mask(state, dead_u, SAFE):
                    return False
            else:
                max_packable += k * (psize // k)

        if state.total_mines is not None and max_packable < state.total_mines:
            return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.group_size
        rem = state.mine_mask
        while rem:
            seed = rem & -rem
            comp_m = state.flood4(seed, rem)
            rem ^= comp_m
            if comp_m.bit_count() != k:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        """Prioritize unknowns orthogonally adjacent to incomplete mine groups."""
        k = self.group_size
        mm = state.mine_mask
        if mm == 0:
            return []
        unk_m = state.all_mask ^ mm ^ state.safe_mask
        best_key = (1000, 1000)
        best_exits_m = 0
        rem = mm
        while rem:
            seed = rem & -rem
            comp_m = state.flood4(seed, rem)
            rem ^= comp_m
            sz = comp_m.bit_count()
            if sz < k:
                exits_m = state.expand4(comp_m) & unk_m
                if exits_m:
                    key = (exits_m.bit_count(), k - sz)
                    if key < best_key:
                        best_key = key
                        best_exits_m = exits_m
        return _mask_to_indices(best_exits_m) if best_exits_m else []


class DualDConstraint(Group2GConstraint):
    """MV1 `[D]` Dual: every 4-connected mine region has exact size 2 (diagonal allowed)."""

    rule_id = RuleId.D
    is_clue_rule = False

    def __init__(self) -> None:
        super().__init__(group_size=2)


class GroupPrime2GConstraint(Group2GConstraint):
    """Rule [2G'] Group': every 4-connected mine region has exact size 3 (diagonal allowed)."""

    rule_id = RuleId.R2G_PRIME
    is_clue_rule = False

    def __init__(self) -> None:
        super().__init__(group_size=GROUP_PRIME_SIZE)
