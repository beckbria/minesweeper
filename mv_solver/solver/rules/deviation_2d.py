"""Rule [2D] Deviation: clues count mines in the 3x3 area centered on the cell above."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
)


class Deviation2DConstraint(RuleConstraint):
    """Each clue at `(r, c)` counts mines in the 3x3 window centered on `(r - 1, c)`."""

    rule_id = RuleId.R2D
    is_clue_rule = True

    def __init__(self, rows: int, cols: int, clues: list[tuple[int, int]]) -> None:
        self.clues: list[tuple[list[int], int]] = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            cr = r - 1
            scope = [
                rr * cols + cc
                for rr in range(cr - 1, cr + 2)
                for cc in range(c - 1, c + 2)
                if 0 <= rr < rows and 0 <= cc < cols
            ]
            if not (0 <= target <= len(scope)):
                raise UnsatisfiableBoardError(
                    f"Deviation clue {target} at ({r}, {c}) out of range [0, {len(scope)}]"
                )
            self.clues.append((scope, target))
        self._init_masks()

    def _init_masks(self) -> None:
        nb_masks = [sum(1 << nb for nb in scope) for scope, _ in self.clues]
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
        if not self.clues:
            return True
        nb_masks = self._nb_masks
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        mark_before = state.mark()

        u_masks: list[int] = []
        rems: list[int] = []
        for k, (_scope, target) in enumerate(self.clues):
            nb_m = nb_masks[k]
            mines = (nb_m & mm).bit_count()
            u_m = nb_m & um
            rem = target - mines
            cnt = u_m.bit_count()
            if rem < 0 or rem > cnt:
                return False
            if cnt > 0:
                if rem == 0:
                    m_bits = u_m
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        m_bits ^= lsb
                    u_m = 0
                elif rem == cnt:
                    m_bits = u_m
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, MINE):
                            return False
                        m_bits ^= lsb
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
                    m_bits = diff_ij
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, MINE):
                            return False
                        m_bits ^= lsb
                    m_bits = diff_ji
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        m_bits ^= lsb
            elif rj > ri:
                c_ji = diff_ji.bit_count()
                if rj - ri > c_ji:
                    return False
                if rj - ri == c_ji:
                    m_bits = diff_ji
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, MINE):
                            return False
                        m_bits ^= lsb
                    m_bits = diff_ij
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        m_bits ^= lsb
            else:
                if diff_ij == 0 and diff_ji != 0:
                    m_bits = diff_ji
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        m_bits ^= lsb
                elif diff_ji == 0 and diff_ij != 0:
                    m_bits = diff_ij
                    while m_bits:
                        lsb = m_bits & -m_bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        m_bits ^= lsb
            if state.mark() > mark_before:
                return True
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for scope, target in self.clues:
            if sum(1 for nb in scope if vals[nb] == MINE) != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_score = 100
        best_unks: list[int] = []
        for scope, target in self.clues:
            mines = 0
            unks: list[int] = []
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    mines += 1
                elif v == UNKNOWN:
                    unks.append(nb)
            if not unks:
                continue
            rem = target - mines
            slack = min(rem, len(unks) - rem)
            score = len(unks) * 2 + slack
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class DeviationPrime2DConstraint(Deviation2DConstraint):
    """Rule [2D'] Deviation': clues count mines in the surrounding 3x3 area excluding the bottom row."""

    rule_id = RuleId.R2D_PRIME
    is_clue_rule = True

    def __init__(self, rows: int, cols: int, clues: list[tuple[int, int]]) -> None:
        self.clues = []
        for idx, target in clues:
            r, c = divmod(idx, cols)
            scope = [
                rr * cols + cc
                for rr in (r - 1, r)
                for cc in range(c - 1, c + 2)
                if (rr != r or cc != c) and 0 <= rr < rows and 0 <= cc < cols
            ]
            if not (0 <= target <= len(scope)):
                raise UnsatisfiableBoardError(
                    f"Deviation' clue {target} at ({r}, {c}) out of range [0, {len(scope)}]"
                )
            self.clues.append((scope, target))
        self._init_masks()
