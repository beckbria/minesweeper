"""Global mine count [R] and Vanilla [V] clue constraints."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState


class GlobalMineCountConstraint(RuleConstraint):
    """Enforces exact total mine count `[R]` (and optional divisibility)."""

    rule_id = RuleId.R
    is_clue_rule = False

    def __init__(self, total_mines: int, group_size: int | None = None) -> None:
        self.total_mines = total_mines
        self.group_size = group_size

    def propagate(self, state: SolverState) -> bool:
        t = self.total_mines
        if self.group_size is not None and t % self.group_size != 0:
            return False
        m = state.mine_count
        u = state.unknown_count
        if m > t or m + u < t:
            return False
        if u == 0:
            return m == t
        if m == t:
            for i in range(state.n):
                if state.vals[i] == UNKNOWN:
                    if not state.assign(i, SAFE):
                        return False
        elif m + u == t:
            for i in range(state.n):
                if state.vals[i] == UNKNOWN:
                    if not state.assign(i, MINE):
                        return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        return state.mine_count == self.total_mines


class VanillaClueConstraint(RuleConstraint):
    """Enforces standard 8-neighbor mine counts `[V]` for every revealed clue."""

    rule_id = RuleId.V
    is_clue_rule = True

    def __init__(self, clues: list[tuple[int, int]]) -> None:
        # list of (cell_idx, clue_val)
        self.clues = clues
        self._nb_masks: list[int] | None = None
        self._overlap_pairs: list[tuple[int, int]] | None = None

    def _init_masks(self, state: SolverState) -> None:
        neigh8 = state.neigh8
        nb_masks = [sum(1 << nb for nb in neigh8[idx]) for idx, _ in self.clues]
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
        if self._nb_masks is None:
            self._init_masks(state)
        nb_masks = self._nb_masks
        assert nb_masks is not None
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask

        u_masks: list[int] = []
        rems: list[int] = []
        for k, (_, target) in enumerate(self.clues):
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

        # Pairwise subset / difference propagation across overlapping clues
        pairs = self._overlap_pairs
        assert pairs is not None
        for i, j in pairs:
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
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        neigh8 = state.neigh8
        for idx, target in self.clues:
            if sum(1 for nb in neigh8[idx] if vals[nb] == MINE) != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        """Prefer unknowns adjacent to the tightest active clue."""
        vals = state.vals
        neigh8 = state.neigh8
        best_slack = 100
        best_unks: list[int] = []
        for idx, target in self.clues:
            mines = 0
            unks: list[int] = []
            for nb in neigh8[idx]:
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
            if score < best_slack:
                best_slack = score
                best_unks = unks
        return best_unks
