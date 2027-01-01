"""Rule [2L]/[2L'] Liar: each row and column has exact 1 liar ([2L]) or 1 non-liar ([2L']); composable with [2D], [2M]."""

from __future__ import annotations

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
    choose_liar_clue_branch,
    propagate_liar_exclusivity_and_slots,
)
from mv_solver.solver.rules.encrypted_2e import _clue_scope, _matching_counts
from mv_solver.solver.rules.mv1_connectivity import _assign_mask


class Liar2LConstraint(RuleConstraint):
    """Exact 1 liar per row and column; a liar clue is actual+1 or actual-1."""

    rule_id = RuleId.R2L
    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        liar_prime: bool = False,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        use_modulo: bool = False,
        shape_rule: RuleId | None = None,
    ) -> None:
        self.liar_prime = liar_prime
        self.rule_id = RuleId.R2L_PRIME if liar_prime else RuleId.R2L
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar [2L] constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.k = board.rows
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        self.shape_rule = shape_rule
        self.clues: list[tuple[int, int, list[int]]] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        max_clue = 3 if use_modulo else 9
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None or not (0 <= cell.clue_value <= max_clue):
                    raise UnsatisfiableBoardError(
                        f"Liar [2L] clue at ({r}, {c}) invalid value {cell.clue_value!r}"
                    )
                scope = _clue_scope(
                    self.k, self.k, r, c, use_deviation, use_deviation_prime, shape_rule=shape_rule
                )
                self.clues.append((r * self.k + c, cell.clue_value, scope))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)
        self._clue_indices = [idx for idx, _val, _scope in self.clues]
        self._scope_masks = [sum(1 << nb for nb in scope) for _idx, _val, scope in self.clues]
        self._clue_meta = [
            (idx, target, len(scope), smask)
            for (idx, target, scope), smask in zip(self.clues, self._scope_masks)
        ]
        self._overlap_pairs: list[tuple[int, int]] = []
        if not use_modulo:
            m_cl = len(self._scope_masks)
            for i in range(m_cl):
                mi = self._scope_masks[i]
                for j in range(i + 1, m_cl):
                    if mi & self._scope_masks[j]:
                        self._overlap_pairs.append((i, j))

    @staticmethod
    def _prop_bounds(state: SolverState, u_m: int, lo: int, hi: int, m: int, u: int) -> bool:
        if m > hi or m + u < lo:
            return False
        if u == 0:
            return True
        if m == hi:
            return _assign_mask(state, u_m, SAFE)
        if m + u == lo:
            return _assign_mask(state, u_m, MINE)
        return True

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        sec = state.sec_vals

        # 1-2. Bitmask mine/liar exclusivity, Régin AllDifferent bijection, and global safe-slot bound
        prev_mark = state.mark()
        if not propagate_liar_exclusivity_and_slots(state, k, target="sec"):
            return False
        if state.mark() > prev_mark:
            return True

        # 3. Clue propagation coupled with liar/non-liar flag (bitmask-accelerated)
        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        use_modulo = self.use_modulo
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        mark_before = state.mark()

        if not use_modulo:
            u_masks: list[int] = []
            mines_arr: list[int] = []
            lo_rems: list[int] = []
            hi_rems: list[int] = []

            for idx, target, deg, smask in self._clue_meta:
                m = (smask & mm).bit_count()
                u_m = smask & um
                u = u_m.bit_count()
                hi_m = m + u
                truth_ok = m <= target <= hi_m
                t_lo = target - 1
                t_hi = target + 1
                l_lo_ok = t_lo >= 0 and m <= t_lo <= hi_m
                l_hi_ok = t_hi <= deg and m <= t_hi <= hi_m

                sv = sec[idx]
                if sv == truth_val:  # Truth-teller
                    if not truth_ok:
                        return False
                    lo = hi = target
                elif sv == liar_val:  # Liar
                    if l_lo_ok:
                        lo = t_lo
                        hi = t_hi if l_hi_ok else t_lo
                    elif l_hi_ok:
                        lo = hi = t_hi
                    else:
                        return False
                else:  # UNKNOWN liar status
                    if l_lo_ok:
                        l_lo = t_lo
                        l_hi = t_hi if l_hi_ok else t_lo
                        liar_ok = True
                    elif l_hi_ok:
                        l_lo = l_hi = t_hi
                        liar_ok = True
                    else:
                        liar_ok = False
                    if not truth_ok and not liar_ok:
                        return False
                    if not truth_ok:
                        if not state.assign_sec(idx, liar_val):
                            return False
                        return True
                    if not liar_ok:
                        if not state.assign_sec(idx, truth_val):
                            return False
                        return True
                    lo = l_lo if l_lo < target else target
                    hi = l_hi if l_hi > target else target

                if u > 0:
                    if m == hi:
                        if not _assign_mask(state, u_m, SAFE):
                            return False
                    elif hi_m == lo:
                        if not _assign_mask(state, u_m, MINE):
                            return False

                u_masks.append(u_m)
                mines_arr.append(m)
                lo_rems.append(lo - m)
                hi_rems.append(hi - m)

            if state.mark() > mark_before:
                return True

            # 4. Pairwise interval subset/difference bounds across overlapping non-modulo clues
            if self._overlap_pairs:
                clue_meta = self._clue_meta
                for i, j in self._overlap_pairs:
                    mi = u_masks[i]
                    mj = u_masks[j]
                    if mi == 0 or mj == 0 or (mi & mj) == 0:
                        continue
                    diff_ij = mi & ~mj
                    diff_ji = mj & ~mi
                    c_ij = diff_ij.bit_count()
                    c_ji = diff_ji.bit_count()
                    lo_i, hi_i = lo_rems[i], hi_rems[i]
                    lo_j, hi_j = lo_rems[j], hi_rems[j]
                    if lo_i - hi_j > c_ij or lo_j - hi_i > c_ji:
                        return False
                    if lo_i - hi_j == c_ij:
                        if not _assign_mask(state, diff_ij, MINE):
                            return False
                        if not _assign_mask(state, diff_ji, SAFE):
                            return False
                    elif lo_j - hi_i == c_ji:
                        if not _assign_mask(state, diff_ji, MINE):
                            return False
                        if not _assign_mask(state, diff_ij, SAFE):
                            return False

                    # Also tighten undecided liar status using neighbor-overlap count bounds
                    idx_i, target_i, deg_i, _ = clue_meta[i]
                    if sec[idx_i] == UNKNOWN:
                        mi_cnt = mi.bit_count()
                        m_i = mines_arr[i]
                        min_ai = m_i + (lo_j - c_ji if lo_j > c_ji else 0)
                        max_ai = m_i + (hi_j + c_ij if hi_j + c_ij < mi_cnt else mi_cnt)
                        t_ok = min_ai <= target_i <= max_ai
                        l_ok = (
                            (target_i - 1 >= 0 and min_ai <= target_i - 1 <= max_ai)
                            or (target_i + 1 <= deg_i and min_ai <= target_i + 1 <= max_ai)
                        )
                        if not t_ok and not l_ok:
                            return False
                        if not t_ok:
                            if not state.assign_sec(idx_i, liar_val):
                                return False
                        elif not l_ok:
                            if not state.assign_sec(idx_i, truth_val):
                                return False

                    idx_j, target_j, deg_j, _ = clue_meta[j]
                    if sec[idx_j] == UNKNOWN:
                        mj_cnt = mj.bit_count()
                        m_j = mines_arr[j]
                        min_aj = m_j + (lo_i - c_ij if lo_i > c_ij else 0)
                        max_aj = m_j + (hi_i + c_ji if hi_i + c_ji < mj_cnt else mj_cnt)
                        t_ok = min_aj <= target_j <= max_aj
                        l_ok = (
                            (target_j - 1 >= 0 and min_aj <= target_j - 1 <= max_aj)
                            or (target_j + 1 <= deg_j and min_aj <= target_j + 1 <= max_aj)
                        )
                        if not t_ok and not l_ok:
                            return False
                        if not t_ok:
                            if not state.assign_sec(idx_j, liar_val):
                                return False
                        elif not l_ok:
                            if not state.assign_sec(idx_j, truth_val):
                                return False

                    if state.mark() > mark_before:
                        return True
            return True

        # Modulo [2L][2M] path
        for idx, target, _deg, smask in self._clue_meta:
            m = (smask & mm).bit_count()
            u_m = smask & um
            u = u_m.bit_count()

            truth_counts = _matching_counts(m, u, target, True)
            liar_counts_set: set[int] = set()
            for t_cand in (target - 1, target + 1):
                if 0 <= t_cand <= 2:
                    liar_counts_set.update(_matching_counts(m, u, t_cand, True))
            liar_counts = sorted(liar_counts_set)

            sv = sec[idx]
            if sv == truth_val:  # Truth-teller
                if not truth_counts:
                    return False
                lo, hi = truth_counts[0], truth_counts[-1]
                if not self._prop_bounds(state, u_m, lo, hi, m, u):
                    return False
            elif sv == liar_val:  # Liar
                if not liar_counts:
                    return False
                lo, hi = liar_counts[0], liar_counts[-1]
                if not self._prop_bounds(state, u_m, lo, hi, m, u):
                    return False
            else:  # UNKNOWN liar status
                if not truth_counts and not liar_counts:
                    return False
                if not truth_counts:
                    if not state.assign_sec(idx, liar_val):
                        return False
                    return True
                if not liar_counts:
                    if not state.assign_sec(idx, truth_val):
                        return False
                    return True
                lo = min(truth_counts[0], liar_counts[0])
                hi = max(truth_counts[-1], liar_counts[-1])
                if not self._prop_bounds(state, u_m, lo, hi, m, u):
                    return False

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
        truth_val = MINE if self.liar_prime else SAFE
        use_modulo = self.use_modulo
        for idx, target, nbs in self.clues:
            actual = sum(1 for nb in nbs if vals[nb] == MINE)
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
        vals = state.vals
        sec = state.sec_vals
        best_score = 1000
        best_unks: list[int] = []
        for idx, _target, nbs in self.clues:
            unks = [nb for nb in nbs if vals[nb] == UNKNOWN]
            if not unks:
                continue
            status_pen = 0 if sec[idx] != UNKNOWN else 5
            score = status_pen + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks
