"""MV1 neighborhood clue rules: [K], [X], [X'], [L], [M], [N]."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState
from mv_solver.solver.rules.mv1_connectivity import _assign_mask


def _unit_prop_group(state: SolverState, group: list[int], target: int) -> bool:
    vals = state.vals
    m = 0
    u = 0
    for nb in group:
        v = vals[nb]
        if v == MINE:
            m += 1
        elif v == UNKNOWN:
            u += 1
    if m > target or m + u < target:
        return False
    if u == 0:
        return True
    if m == target:
        for nb in group:
            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                return False
    elif m + u == target:
        for nb in group:
            if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                return False
    return True


class _NeighborhoodCountConstraint(RuleConstraint):
    """Base bitmask + pairwise subset/difference constraint for exact mine counts."""

    is_clue_rule = True

    def __init__(self, clue_groups: list[tuple[list[int], int]]) -> None:
        self.clue_groups = clue_groups
        nb_masks = [sum(1 << nb for nb in group) for group, _ in clue_groups]
        pairs: list[tuple[int, int]] = []
        m = len(nb_masks)
        for i in range(m):
            mi = nb_masks[i]
            for j in range(i + 1, m):
                if mi & nb_masks[j]:
                    pairs.append((i, j))
        self._nb_masks = nb_masks
        self._overlap_pairs = pairs

    def propagate(self, state: SolverState) -> bool:
        if not self.clue_groups:
            return True
        nb_masks = self._nb_masks
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        mark_before = state.mark()

        u_masks: list[int] = []
        rems: list[int] = []
        for k, (_group, target) in enumerate(self.clue_groups):
            nb_m = nb_masks[k]
            mines = (nb_m & mm).bit_count()
            u_m = nb_m & um
            rem = target - mines
            cnt = u_m.bit_count()
            if rem < 0 or rem > cnt:
                return False
            if cnt > 0:
                if rem == 0:
                    if not _assign_mask(state, u_m, SAFE):
                        return False
                    u_m = 0
                elif rem == cnt:
                    if not _assign_mask(state, u_m, MINE):
                        return False
                    u_m = 0
                    rem = 0
            u_masks.append(u_m)
            rems.append(rem)

        if state.mark() > mark_before:
            return True

        for i, j in self._overlap_pairs:
            mi = u_masks[i]
            mj = u_masks[j]
            if mi == 0 or mj == 0 or (mi & mj) == 0:
                continue
            ri = rems[i]
            rj = rems[j]
            diff_ij = mi & ~mj
            diff_ji = mj & ~mi
            if ri > rj:
                c_ij = diff_ij.bit_count()
                if ri - rj > c_ij:
                    return False
                if ri - rj == c_ij:
                    if not _assign_mask(state, diff_ij, MINE):
                        return False
                    if not _assign_mask(state, diff_ji, SAFE):
                        return False
            elif rj > ri:
                c_ji = diff_ji.bit_count()
                if rj - ri > c_ji:
                    return False
                if rj - ri == c_ji:
                    if not _assign_mask(state, diff_ji, MINE):
                        return False
                    if not _assign_mask(state, diff_ij, SAFE):
                        return False
            else:
                if diff_ij == 0 and diff_ji != 0:
                    if not _assign_mask(state, diff_ji, SAFE):
                        return False
                elif diff_ji == 0 and diff_ij != 0:
                    if not _assign_mask(state, diff_ij, SAFE):
                        return False
            if state.mark() > mark_before:
                return True
        return True

    def check_complete(self, state: SolverState) -> bool:
        mm = state.mine_mask
        nb_masks = self._nb_masks
        for k, (_group, target) in enumerate(self.clue_groups):
            if (nb_masks[k] & mm).bit_count() != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_score = 1000
        best_unks: list[int] = []
        for group, target in self.clue_groups:
            m = 0
            unks: list[int] = []
            for nb in group:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    unks.append(nb)
            if not unks:
                continue
            rem = target - m
            slack = min(rem, len(unks) - rem)
            score = len(unks) * 2 + slack
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class LinearMaskClueConstraint(_NeighborhoodCountConstraint):
    """Merged exact-count linear neighborhood constraint across MV1 `[V]`, `[X]`, `[X']`, `[K]`."""

    rule_id = RuleId.V


class KnightKConstraint(_NeighborhoodCountConstraint):
    """MV1 `[K]` Knight: count of mines within a knight's move."""

    rule_id = RuleId.K

    def __init__(self, rows: int, cols: int, clues: list[tuple[int, int]]) -> None:
        offsets = (
            (-2, -1), (-2, 1), (-1, -2), (-1, 2),
            (1, -2), (1, 2), (2, -1), (2, 1),
        )
        groups: list[tuple[list[int], int]] = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            nbs = [
                (r + dr) * cols + (c + dc)
                for dr, dc in offsets
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
            groups.append((nbs, target))
        super().__init__(groups)


class CrossXConstraint(_NeighborhoodCountConstraint):
    """MV1 `[X]` Cross: count of mines in cross region within Manhattan distance 2."""

    rule_id = RuleId.X

    def __init__(self, rows: int, cols: int, clues: list[tuple[int, int]]) -> None:
        offsets = (
            (-2, 0), (-1, 0), (1, 0), (2, 0),
            (0, -2), (0, -1), (0, 1), (0, 2),
        )
        groups: list[tuple[list[int], int]] = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            nbs = [
                (r + dr) * cols + (c + dc)
                for dr, dc in offsets
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
            groups.append((nbs, target))
        super().__init__(groups)


class MiniCrossXPrimeConstraint(_NeighborhoodCountConstraint):
    """MV1 `[X']` Mini Cross: count of mines in 4 orthogonal neighbors."""

    rule_id = RuleId.X_PRIME

    def __init__(self, rows: int, cols: int, clues: list[tuple[int, int]]) -> None:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
        groups: list[tuple[list[int], int]] = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            nbs = [
                (r + dr) * cols + (c + dc)
                for dr, dc in offsets
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ]
            groups.append((nbs, target))
        super().__init__(groups)


_KNIGHT_OFFSETS = (
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2), (1, 2), (2, -1), (2, 1),
)
_CROSS_OFFSETS = (
    (-2, 0), (-1, 0), (1, 0), (2, 0),
    (0, -2), (0, -1), (0, 1), (0, 2),
)
_MINI_CROSS_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_NEIGH8_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1), (0, 1),
    (1, -1), (1, 0), (1, 1),
)


def _mv1_scope(rows: int, cols: int, idx: int, shape_rule: RuleId | None) -> list[int]:
    if shape_rule == RuleId.K:
        offsets = _KNIGHT_OFFSETS
    elif shape_rule == RuleId.X:
        offsets = _CROSS_OFFSETS
    elif shape_rule == RuleId.X_PRIME:
        offsets = _MINI_CROSS_OFFSETS
    else:
        offsets = _NEIGH8_OFFSETS
    r, c = divmod(idx, cols)
    return [
        (r + dr) * cols + (c + dc)
        for dr, dc in offsets
        if 0 <= r + dr < rows and 0 <= c + dc < cols
    ]


class LiarLConstraint(RuleConstraint):
    """MV1 `[L]` Liar: every clue is either `actual + 1` or `actual - 1` (composable with X, X', K)."""

    rule_id = RuleId.L
    is_clue_rule = True
    branch_priority_penalty = 2

    def __init__(
        self,
        clues: list[tuple[int, int]],
        *,
        rows: int = 0,
        cols: int = 0,
        shape_rule: RuleId | None = None,
    ) -> None:
        self.clues = clues
        self.shape_rule = shape_rule
        self.scopes: list[list[int]] | None = (
            [_mv1_scope(rows, cols, idx, shape_rule) for idx, _v in clues]
            if shape_rule is not None
            else None
        )

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        scopes = self.scopes
        for ci, (idx, clue_val) in enumerate(self.clues):
            nbs = scopes[ci] if scopes is not None else neigh8[idx]
            m = 0
            u = 0
            for nb in nbs:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1
            t_lo = clue_val - 1
            t_hi = clue_val + 1
            ok_lo = t_lo >= 0 and (m <= t_lo <= m + u)
            ok_hi = t_hi <= len(nbs) and (m <= t_hi <= m + u)
            if not ok_lo and not ok_hi:
                return False
            if u == 0:
                continue
            if ok_lo != ok_hi:
                t = t_lo if ok_lo else t_hi
                if m == t:
                    for nb in nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif m + u == t:
                    for nb in nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False
            else:
                if m == t_hi:
                    for nb in nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif m + u == t_lo:
                    for nb in nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False
                elif u == 1:
                    return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        scopes = self.scopes
        for ci, (idx, clue_val) in enumerate(self.clues):
            nbs = scopes[ci] if scopes is not None else neigh8[idx]
            m = sum(1 for nb in nbs if vals[nb] == MINE)
            if abs(m - clue_val) != 1:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        neigh8 = state.neigh8
        scopes = self.scopes
        best_len = 100
        best_unks: list[int] = []
        for ci, (idx, _val) in enumerate(self.clues):
            nbs = scopes[ci] if scopes is not None else neigh8[idx]
            unks = [nb for nb in nbs if vals[nb] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks


def _multiple_target_bounds(
    cm: int, cu: int, um: int, uu: int, target: int
) -> tuple[int, int, int, int] | None:
    if target < 0:
        return None
    c_min_w, c_max_w = cm, cm + cu
    u_min_w, u_max_w = um, um + uu
    c_lo = max(c_min_w, (target - u_max_w + 1) // 2)
    c_hi = min(c_max_w, (target - u_min_w) // 2)
    if c_lo > c_hi:
        return None
    u_lo = max(u_min_w, target - 2 * c_hi)
    u_hi = min(u_max_w, target - 2 * c_lo)
    if u_lo > u_hi:
        return None
    if uu == 1:
        if (u_lo % 2) != (target % 2):
            u_lo += 1
        if (u_hi % 2) != (target % 2):
            u_hi -= 1
        if u_lo > u_hi:
            return None
    return c_lo, c_hi, u_lo, u_hi


class MultipleMConstraint(RuleConstraint):
    """MV1 `[M]` Multiple: colored mines count as 2 (composable with X, X', K, and L)."""

    rule_id = RuleId.M
    is_clue_rule = True

    def __init__(
        self,
        rows: int,
        cols: int,
        colored_mask: list[bool],
        clues: list[tuple[int, int]],
        *,
        shape_rule: RuleId | None = None,
        liar: bool = False,
    ) -> None:
        self.shape_rule = shape_rule
        self.liar = liar
        if liar:
            self.branch_priority_penalty = 2
        self.entries: list[tuple[list[int], list[int], int]] = []
        for idx, target in clues:
            c_nbs: list[int] = []
            u_nbs: list[int] = []
            for nidx in _mv1_scope(rows, cols, idx, shape_rule):
                if colored_mask[nidx]:
                    c_nbs.append(nidx)
                else:
                    u_nbs.append(nidx)
            self.entries.append((c_nbs, u_nbs, target))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        liar = self.liar
        for c_nbs, u_nbs, target in self.entries:
            cm = cu = um = uu = 0
            for nb in c_nbs:
                v = vals[nb]
                if v == MINE:
                    cm += 1
                elif v == UNKNOWN:
                    cu += 1
            for nb in u_nbs:
                v = vals[nb]
                if v == MINE:
                    um += 1
                elif v == UNKNOWN:
                    uu += 1

            targets = (target - 1, target + 1) if liar else (target,)
            c_lo, c_hi = 100, -1
            u_lo, u_hi = 100, -1
            any_ok = False
            for t in targets:
                res = _multiple_target_bounds(cm, cu, um, uu, t)
                if res is not None:
                    any_ok = True
                    if res[0] < c_lo:
                        c_lo = res[0]
                    if res[1] > c_hi:
                        c_hi = res[1]
                    if res[2] < u_lo:
                        u_lo = res[2]
                    if res[3] > u_hi:
                        u_hi = res[3]
            if not any_ok:
                return False

            if cu > 0:
                if cm == c_hi:
                    for nb in c_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif cm + cu == c_lo:
                    for nb in c_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False
            if uu > 0:
                if um == u_hi:
                    for nb in u_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif um + uu == u_lo:
                    for nb in u_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        liar = self.liar
        for c_nbs, u_nbs, target in self.entries:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            actual = 2 * cm + um
            if liar:
                if abs(actual - target) != 1:
                    return False
            elif actual != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        for c_nbs, u_nbs, _t in self.entries:
            unks = [nb for nb in c_nbs if vals[nb] == UNKNOWN] + [
                nb for nb in u_nbs if vals[nb] == UNKNOWN
            ]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks


def _negation_target_bounds(
    cm: int, cu: int, um: int, uu: int, d: int
) -> tuple[int, int, int, int] | None:
    if d < 0:
        return None
    c_lo0, c_hi0 = cm, cm + cu
    u_lo0, u_hi0 = um, um + uu

    # Branch 1: C - U == d
    c1_lo = max(c_lo0, u_lo0 + d)
    c1_hi = min(c_hi0, u_hi0 + d)
    b1 = c1_lo <= c1_hi
    u1_lo = c1_lo - d
    u1_hi = c1_hi - d

    # Branch 2: U - C == d
    u2_lo = max(u_lo0, c_lo0 + d)
    u2_hi = min(u_hi0, c_hi0 + d)
    b2 = u2_lo <= u2_hi
    c2_lo = u2_lo - d
    c2_hi = u2_hi - d

    if not b1 and not b2:
        return None
    if b1 and b2:
        return min(c1_lo, c2_lo), max(c1_hi, c2_hi), min(u1_lo, u2_lo), max(u1_hi, u2_hi)
    if b1:
        return c1_lo, c1_hi, u1_lo, u1_hi
    return c2_lo, c2_hi, u2_lo, u2_hi


def _multiple_negation_target_bounds(
    cm: int, cu: int, um: int, uu: int, d: int
) -> tuple[int, int, int, int] | None:
    """Exact (c_lo, c_hi, u_lo, u_hi) bounds for `|2*C - U| == d`."""
    if d < 0:
        return None
    c_lo0, c_hi0 = cm, cm + cu
    u_lo0, u_hi0 = um, um + uu

    # Branch 1: 2*C - U == d  <=>  U = 2*C - d in [u_lo0, u_hi0]
    c1_lo = max(c_lo0, (u_lo0 + d + 1) // 2)
    c1_hi = min(c_hi0, (u_hi0 + d) // 2)
    b1 = c1_lo <= c1_hi
    u1_lo = 2 * c1_lo - d
    u1_hi = 2 * c1_hi - d

    # Branch 2: U - 2*C == d  <=>  U = 2*C + d in [u_lo0, u_hi0]
    c2_lo = max(c_lo0, (u_lo0 - d + 1) // 2)
    c2_hi = min(c_hi0, (u_hi0 - d) // 2)
    b2 = c2_lo <= c2_hi
    u2_lo = 2 * c2_lo + d
    u2_hi = 2 * c2_hi + d

    if not b1 and not b2:
        return None
    if b1 and b2:
        return min(c1_lo, c2_lo), max(c1_hi, c2_hi), min(u1_lo, u2_lo), max(u1_hi, u2_hi)
    if b1:
        return c1_lo, c1_hi, u1_lo, u1_hi
    return c2_lo, c2_hi, u2_lo, u2_hi


class NegationNConstraint(RuleConstraint):
    """MV1 `[N]` Negation: clue equals `|w*colored_mines - uncolored_mines|` (composable with M, X, X', K, L)."""

    rule_id = RuleId.N
    is_clue_rule = True
    branch_priority_penalty = 2

    def __init__(
        self,
        rows: int,
        cols: int,
        colored_mask: list[bool],
        clues: list[tuple[int, int]],
        *,
        shape_rule: RuleId | None = None,
        liar: bool = False,
        multiple: bool = False,
    ) -> None:
        self.shape_rule = shape_rule
        self.liar = liar
        self.multiple = multiple
        if liar:
            self.branch_priority_penalty = 4
        self.entries: list[tuple[list[int], list[int], int]] = []
        for idx, target in clues:
            c_nbs: list[int] = []
            u_nbs: list[int] = []
            for nidx in _mv1_scope(rows, cols, idx, shape_rule):
                if colored_mask[nidx]:
                    c_nbs.append(nidx)
                else:
                    u_nbs.append(nidx)
            self.entries.append((c_nbs, u_nbs, target))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        liar = self.liar
        multiple = self.multiple
        bounds_fn = _multiple_negation_target_bounds if multiple else _negation_target_bounds
        for c_nbs, u_nbs, d in self.entries:
            cm = cu = um = uu = 0
            for nb in c_nbs:
                v = vals[nb]
                if v == MINE:
                    cm += 1
                elif v == UNKNOWN:
                    cu += 1
            for nb in u_nbs:
                v = vals[nb]
                if v == MINE:
                    um += 1
                elif v == UNKNOWN:
                    uu += 1

            targets = (d - 1, d + 1) if liar else (d,)
            c_lo, c_hi = 100, -1
            u_lo, u_hi = 100, -1
            any_ok = False
            for t in targets:
                res = bounds_fn(cm, cu, um, uu, t)
                if res is not None:
                    any_ok = True
                    if res[0] < c_lo:
                        c_lo = res[0]
                    if res[1] > c_hi:
                        c_hi = res[1]
                    if res[2] < u_lo:
                        u_lo = res[2]
                    if res[3] > u_hi:
                        u_hi = res[3]
            if not any_ok:
                return False

            # Exact parity forcing when exactly 1 total unknown remains (|C - U| == C + U mod 2)
            if not multiple and cu + uu == 1:
                parity_target = (d + 1) if liar else d
                need = MINE if (cm + um + 1 - parity_target) % 2 == 0 else SAFE
                for nb in c_nbs:
                    if vals[nb] == UNKNOWN and not state.assign(nb, need):
                        return False
                for nb in u_nbs:
                    if vals[nb] == UNKNOWN and not state.assign(nb, need):
                        return False
                continue

            if cu > 0:
                if cm == c_hi:
                    for nb in c_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif cm + cu == c_lo:
                    for nb in c_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False
            if uu > 0:
                if um == u_hi:
                    for nb in u_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif um + uu == u_lo:
                    for nb in u_nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        liar = self.liar
        weight_c = 2 if self.multiple else 1
        for c_nbs, u_nbs, d in self.entries:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            actual = abs(weight_c * cm - um)
            if liar:
                if abs(actual - d) != 1:
                    return False
            elif actual != d:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        for c_nbs, u_nbs, _d in self.entries:
            unks = [nb for nb in c_nbs if vals[nb] == UNKNOWN] + [
                nb for nb in u_nbs if vals[nb] == UNKNOWN
            ]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks
