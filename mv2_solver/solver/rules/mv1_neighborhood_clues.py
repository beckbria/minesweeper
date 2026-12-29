"""MV1 neighborhood clue rules: [K], [X], [X'], [L], [M], [N]."""

from __future__ import annotations

from mv2_solver.models import RuleId
from mv2_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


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
    """Base unit-propagation constraint for exact mine counts in a fixed cell list."""

    is_clue_rule = True

    def __init__(self, clue_groups: list[tuple[list[int], int]]) -> None:
        self.clue_groups = clue_groups

    def propagate(self, state: SolverState) -> bool:
        for group, target in self.clue_groups:
            if not _unit_prop_group(state, group, target):
                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for group, target in self.clue_groups:
            if sum(1 for nb in group if vals[nb] == MINE) != target:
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


class LiarLConstraint(RuleConstraint):
    """MV1 `[L]` Liar: every clue is either `actual + 1` or `actual - 1` (never equal)."""

    rule_id = RuleId.L
    is_clue_rule = True

    def __init__(self, clues: list[tuple[int, int]]) -> None:
        self.clues = clues

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        for idx, clue_val in self.clues:
            nbs = neigh8[idx]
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
                # Both t_lo and t_hi are still feasible
                if m == t_hi:
                    for nb in nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif m + u == t_lo:
                    for nb in nbs:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False
                elif u == 1:
                    # Wait: m can be t_lo (and m+1 = t_lo+1 = clue_val) — not feasible for ok_hi!
                    # Actually m <= t_lo <= m+1 and m <= t_hi <= m+1 is impossible since t_hi - t_lo = 2 > 1.
                    return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        for idx, clue_val in self.clues:
            m = sum(1 for nb in neigh8[idx] if vals[nb] == MINE)
            if abs(m - clue_val) != 1:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        neigh8 = state.neigh8
        best_len = 100
        best_unks: list[int] = []
        for idx, _val in self.clues:
            unks = [nb for nb in neigh8[idx] if vals[nb] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks


class MultipleMConstraint(RuleConstraint):
    """MV1 `[M]` Multiple: each mine in a colored cell counts as 2 in `neigh8`."""

    rule_id = RuleId.M
    is_clue_rule = True

    def __init__(
        self,
        rows: int,
        cols: int,
        colored_mask: list[bool],
        clues: list[tuple[int, int]],
    ) -> None:
        self.entries: list[tuple[list[int], list[int], int]] = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            c_nbs: list[int] = []
            u_nbs: list[int] = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        nidx = nr * cols + nc
                        if colored_mask[nidx]:
                            c_nbs.append(nidx)
                        else:
                            u_nbs.append(nidx)
            self.entries.append((c_nbs, u_nbs, target))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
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

            # Weighted sum: 2*C + U == target
            c_min_w, c_max_w = cm, cm + cu
            u_min_w, u_max_w = um, um + uu

            # Feasible values of C (integer) with target - 2*C in [u_min_w, u_max_w]
            # and same parity as target? Actually U = target - 2*C always has target's parity!
            c_lo = max(c_min_w, (target - u_max_w + 1) // 2)
            c_hi = min(c_max_w, (target - u_min_w) // 2)
            if c_lo > c_hi:
                return False

            # Tight bounds on U from C in [c_lo, c_hi]
            u_lo = max(u_min_w, target - 2 * c_hi)
            u_hi = min(u_max_w, target - 2 * c_lo)
            if u_lo > u_hi:
                return False

            # Parity forcing for a single remaining uncolored unknown
            if uu == 1:
                if (u_lo % 2) != (target % 2):
                    u_lo += 1
                if (u_hi % 2) != (target % 2):
                    u_hi -= 1
                if u_lo > u_hi:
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
        for c_nbs, u_nbs, target in self.entries:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            if 2 * cm + um != target:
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


class NegationNConstraint(RuleConstraint):
    """MV1 `[N]` Negation: clue equals `|colored_mines - uncolored_mines|` in `neigh8`."""

    rule_id = RuleId.N
    is_clue_rule = True

    def __init__(
        self,
        rows: int,
        cols: int,
        colored_mask: list[bool],
        clues: list[tuple[int, int]],
    ) -> None:
        self.entries: list[tuple[list[int], list[int], int]] = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            c_nbs: list[int] = []
            u_nbs: list[int] = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        nidx = nr * cols + nc
                        if colored_mask[nidx]:
                            c_nbs.append(nidx)
                        else:
                            u_nbs.append(nidx)
            self.entries.append((c_nbs, u_nbs, target))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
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
                return False

            if b1 and b2:
                c_lo, c_hi = min(c1_lo, c2_lo), max(c1_hi, c2_hi)
                u_lo, u_hi = min(u1_lo, u2_lo), max(u1_hi, u2_hi)
            elif b1:
                c_lo, c_hi = c1_lo, c1_hi
                u_lo, u_hi = u1_lo, u1_hi
            else:
                c_lo, c_hi = c2_lo, c2_hi
                u_lo, u_hi = u2_lo, u2_hi

            # Exact parity forcing when exactly 1 total unknown remains
            if cu + uu == 1:
                if (cm + um + 1 - d) % 2 == 0:
                    need = MINE
                else:
                    need = SAFE
                for nb in c_nbs:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, need):
                            return False
                for nb in u_nbs:
                    if vals[nb] == UNKNOWN:
                        if not state.assign(nb, need):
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
        for c_nbs, u_nbs, d in self.entries:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            if abs(cm - um) != d:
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
