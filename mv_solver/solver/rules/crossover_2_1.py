"""MV2 + MV1 '2+1&' crossover clue constraints (MV2 secondary-board rules + MV1 clue rules).

Supports composing MV2 secondary-board clue rules (`[2E]`, `[2E^]`, `[2L]`, `[2L']`, `[2I]`)
with MV1 clue rules (`[1M]`, `[1N]`, `[1L]`, `[1P]`, `[1W]`, `[1W']`, `[1E]`, `[1E']`,
and—via scope extension in `encrypted_2e.py`/`liar_2l.py`—`[1K]`, `[1X]`, `[1X']`).
"""

from __future__ import annotations

from itertools import permutations

from mv_solver.models import Cell, CellState, GameState, RuleId
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
    build_clue_list,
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
    propagate_liar_exclusivity_and_slots,
)
from mv_solver.solver.rules.incompleteness_2i import CENTER_SEC_IDX, OUTER_INDICES, OUTER_OFFSETS
from mv_solver.solver.rules.mv1_connectivity import _assign_mask
from mv_solver.solver.rules.mv1_eyesight import (
    _apply_ray_bounds,
    _build_rays,
    _convolve_mask,
    _propagate_four_ray_sum,
    _ray_achievable_mask,
    _ray_bounds,
    _ray_sight,
)
from mv_solver.solver.rules.mv1_neighborhood_clues import (
    _multiple_target_bounds,
    _mv1_scope,
    _negation_target_bounds,
)
from mv_solver.solver.rules.mv1_ring_clues import (
    RING_LONGEST,
    RING_PARTITION,
    RING_WALL,
    _RING_OFFSETS,
)

# Precompute distinct permutations of every valid Wall tuple (at most 3 perms per tuple!).
_WALL_PERMS: dict[tuple[int, ...], tuple[tuple[int, ...], ...]] = {
    wt: tuple(sorted(set(permutations(wt)))) for wt in set(RING_WALL)
}


def _parse_encrypted_scalar_cell(
    cell: Cell,
    r: int,
    c: int,
    k: int,
    max_num: int,
    caret: bool,
    label: str,
    *,
    val_offset: int = 0,
) -> tuple[int, tuple[int, ...], list[tuple[int, int]]]:
    """Decode an encrypted scalar clue cell into `(l_col_or_neg1, fixed_targets, locked_hints)`."""
    if cell.clue_options is not None:
        if not caret:
            raise UnsatisfiableBoardError(
                f"{label} pipe clue {cell.clue_options!r} at ({r}, {c}) requires [2E^]"
            )
        digits: list[int] = []
        letters: list[int] = []
        for tok in cell.clue_options:
            if tok.isdigit():
                dv = int(tok)
                if not (0 <= dv <= max_num):
                    raise UnsatisfiableBoardError(
                        f"{label} pipe digit {dv} at ({r}, {c}) out of range"
                    )
                digits.append(dv)
            elif len(tok) == 1 and tok.isalpha():
                li = ord(tok.upper()) - ord("A")
                if not (0 <= li < k):
                    raise UnsatisfiableBoardError(
                        f"{label} pipe letter {tok!r} at ({r}, {c}) out of range for k={k}"
                    )
                letters.append(li)
            else:
                raise UnsatisfiableBoardError(
                    f"{label} pipe token {tok!r} at ({r}, {c}) invalid"
                )
        if not letters and digits:
            return -1, tuple(sorted(set(digits))), []
        if len(letters) == 1:
            li = letters[0]
            hints: list[tuple[int, int]] = []
            for dv in digits:
                row_i = dv - val_offset
                if not (0 <= row_i < k):
                    raise UnsatisfiableBoardError(
                        f"{label} locked digit {dv} at ({r}, {c}) out of range for k={k} (offset={val_offset})"
                    )
                hints.append((row_i, li))
            return li, (), hints
        raise UnsatisfiableBoardError(
            f"{label} pipe clue {cell.clue_options!r} at ({r}, {c}) unsupported"
        )
    if cell.clue_letter:
        if len(cell.clue_letter) != 1:
            raise UnsatisfiableBoardError(
                f"{label} clue at ({r}, {c}) invalid letter (raw_text={cell.raw_text!r})"
            )
        li = ord(cell.clue_letter.upper()) - ord("A")
        if not (0 <= li < k):
            raise UnsatisfiableBoardError(
                f"{label} letter {cell.clue_letter!r} at ({r}, {c}) out of range for k={k}"
            )
        return li, (), []
    if cell.clue_value is not None:
        if not (0 <= cell.clue_value <= max_num):
            raise UnsatisfiableBoardError(
                f"{label} numeric clue {cell.clue_value} at ({r}, {c}) out of range [0, {max_num}]"
            )
        return -1, (cell.clue_value,), []
    raise UnsatisfiableBoardError(
        f"{label} clue at ({r}, {c}) missing clue_letter/clue_value (raw_text={cell.raw_text!r})"
    )


def _sec_cipher_k(game_state: GameState, caret: bool, label: str) -> int:
    board = game_state.board
    assert board is not None
    sec = game_state.secondary_board
    if sec is not None:
        if sec.rows != sec.cols or (caret and sec.cols < 2):
            raise UnsatisfiableBoardError(
                f"{label} secondary board must be square, got {sec.rows}x{sec.cols}"
            )
        return sec.cols
    return board.rows


def _liar_target_ok(m: int, u: int, deg: int, d: int) -> list[int]:
    out: list[int] = []
    if d - 1 >= 0 and m <= d - 1 <= m + u:
        out.append(d - 1)
    if d + 1 <= deg and m <= d + 1 <= m + u:
        out.append(d + 1)
    return out


class EncryptedMV1LinearConstraint(RuleConstraint):
    """Combined `[2E]`/`[2E^]` + MV1 `[1M]` Multiple, `[1N]` Negation, or `[1L]` Liar."""

    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        mv1_rule: RuleId,
        *,
        caret: bool = False,
        shape_rule: RuleId | None = None,
    ) -> None:
        if mv1_rule not in (RuleId.M, RuleId.N, RuleId.L):
            raise UnsatisfiableBoardError(
                f"EncryptedMV1LinearConstraint does not support [{mv1_rule.value}]"
            )
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+MV1 constraint")
        self.rule_id = RuleId.R2E_CARET if caret else RuleId.R2E
        self.mv1_rule = mv1_rule
        self.caret = caret
        self.shape_rule = shape_rule
        if mv1_rule in (RuleId.N, RuleId.L):
            self.branch_priority_penalty = 2
        self.k = _sec_cipher_k(game_state, caret, f"[{self.rule_id.value}][1{mv1_rule.value}]")

        rows, cols = board.rows, board.cols
        max_num = 16 if mv1_rule == RuleId.M else 9
        # Each clue: (idx, l_col, fixed_targets, c_mask, u_mask, deg)
        # For RuleId.L, c_mask holds the full scope bitmask and u_mask is 0.
        self.clues: list[tuple[int, int, tuple[int, ...], int, int, int]] = []
        self.locked_hints: list[tuple[int, int]] = []
        present: set[int] = set()
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * cols + c
                l_col, fixed_t, hints = _parse_encrypted_scalar_cell(
                    cell,
                    r,
                    c,
                    self.k,
                    max_num,
                    caret,
                    f"[{self.rule_id.value}][1{mv1_rule.value}]",
                )
                self.locked_hints.extend(hints)
                if l_col >= 0:
                    present.add(l_col)
                scope = _mv1_scope(rows, cols, idx, shape_rule)
                if mv1_rule == RuleId.L:
                    c_mask = sum(1 << nb for nb in scope)
                    u_mask = 0
                else:
                    c_mask = 0
                    u_mask = 0
                    for nb in scope:
                        nr, nc = divmod(nb, cols)
                        if board.cell(nr, nc).colored:
                            c_mask |= 1 << nb
                        else:
                            u_mask |= 1 << nb
                self.clues.append((idx, l_col, fixed_t, c_mask, u_mask, len(scope)))

        self.present_letters: list[int] = sorted(present)
        self._overlap_pairs: list[tuple[int, int]] = []
        if mv1_rule == RuleId.M:
            n_cl = len(self.clues)
            for i in range(n_cl):
                mi = self.clues[i][3] | self.clues[i][4]
                for j in range(i + 1, n_cl):
                    if mi & (self.clues[j][3] | self.clues[j][4]):
                        self._overlap_pairs.append((i, j))

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        caret = self.caret
        sec = state.sec_vals

        prev_mark = state.mark()
        for d_lock, l_col in self.locked_hints:
            sidx = d_lock * k + l_col
            if sec[sidx] == SAFE:
                return False
            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, MINE):
                return False
        if caret:
            if not propagate_biregular2(state, k):
                return False
        else:
            if not propagate_bijection(state, k):
                return False
        if state.mark() > prev_mark:
            return True

        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        mv1 = self.mv1_rule
        mark_before = state.mark()

        if mv1 == RuleId.M:
            uc_masks: list[int] = []
            uu_masks: list[int] = []
            cur_ws: list[int] = []
            lo_ws: list[int] = []
            hi_ws: list[int] = []
            d_masks: list[int] = []

            for _idx, l_col, fixed_t, c_mask, u_mask, _deg in self.clues:
                cm = (c_mask & mm).bit_count()
                uc_m = c_mask & um
                cu = uc_m.bit_count()
                um_cnt = (u_mask & mm).bit_count()
                uu_m = u_mask & um
                uu = uu_m.bit_count()
                cur_w = 2 * cm + um_cnt

                c_lo, c_hi = 100, -1
                u_lo, u_hi = 100, -1
                lo_d, hi_d = 100, -1
                dmask = 0
                any_ok = False

                if l_col < 0:
                    for d in fixed_t:
                        res = _multiple_target_bounds(cm, cu, um_cnt, uu, d)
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
                            if d < lo_d:
                                lo_d = d
                            if d > hi_d:
                                hi_d = d
                else:
                    for d in range(k):
                        sidx = d * k + l_col
                        res = _multiple_target_bounds(cm, cu, um_cnt, uu, d)
                        if res is None:
                            if not caret:
                                sv = sec[sidx]
                                if sv == MINE:
                                    return False
                                if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                    return False
                        elif sec[sidx] != SAFE:
                            any_ok = True
                            dmask |= 1 << d
                            if res[0] < c_lo:
                                c_lo = res[0]
                            if res[1] > c_hi:
                                c_hi = res[1]
                            if res[2] < u_lo:
                                u_lo = res[2]
                            if res[3] > u_hi:
                                u_hi = res[3]
                            if d < lo_d:
                                lo_d = d
                            if d > hi_d:
                                hi_d = d

                if not any_ok:
                    return False

                if cu > 0:
                    if cm == c_hi:
                        if not _assign_mask(state, uc_m, SAFE):
                            return False
                        uc_m = 0
                    elif cm + cu == c_lo:
                        if not _assign_mask(state, uc_m, MINE):
                            return False
                        cm += cu
                        cur_w += 2 * cu
                        uc_m = 0
                if uu > 0:
                    if um_cnt == u_hi:
                        if not _assign_mask(state, uu_m, SAFE):
                            return False
                        uu_m = 0
                    elif um_cnt + uu == u_lo:
                        if not _assign_mask(state, uu_m, MINE):
                            return False
                        um_cnt += uu
                        cur_w += uu
                        uu_m = 0

                uc_masks.append(uc_m)
                uu_masks.append(uu_m)
                cur_ws.append(cur_w)
                lo_ws.append(lo_d - cur_w)
                hi_ws.append(hi_d - cur_w)
                d_masks.append(dmask)

            if state.mark() > mark_before:
                return True

            # Pass 2: weighted pairwise subset/difference propagation across overlapping [1M] clues
            for i, j in self._overlap_pairs:
                uc_i, uu_i = uc_masks[i], uu_masks[i]
                uc_j, uu_j = uc_masks[j], uu_masks[j]
                all_i = uc_i | uu_i
                all_j = uc_j | uu_j
                if (all_i & all_j) == 0:
                    continue
                diff_ij_c = uc_i & ~uc_j
                diff_ij_u = uu_i & ~uu_j
                diff_ji_c = uc_j & ~uc_i
                diff_ji_u = uu_j & ~uu_i
                max_w_ij = 2 * diff_ij_c.bit_count() + diff_ij_u.bit_count()
                max_w_ji = 2 * diff_ji_c.bit_count() + diff_ji_u.bit_count()
                li = self.clues[i][1]
                lj = self.clues[j][1]
                cw_i = cur_ws[i]
                cw_j = cur_ws[j]

                if not caret and li >= 0 and li == lj:
                    delta = cw_j - cw_i
                    if delta > max_w_ij or -delta > max_w_ji:
                        return False
                    if delta == max_w_ij:
                        if not _assign_mask(state, diff_ij_c | diff_ij_u, MINE):
                            return False
                        if not _assign_mask(state, diff_ji_c | diff_ji_u, SAFE):
                            return False
                    elif -delta == max_w_ji:
                        if not _assign_mask(state, diff_ji_c | diff_ji_u, MINE):
                            return False
                        if not _assign_mask(state, diff_ij_c | diff_ij_u, SAFE):
                            return False
                    elif max_w_ij - delta == 1:
                        if not _assign_mask(state, diff_ij_c, MINE):
                            return False
                        if not _assign_mask(state, diff_ji_c, SAFE):
                            return False
                    elif max_w_ji + delta == 1:
                        if not _assign_mask(state, diff_ji_c, MINE):
                            return False
                        if not _assign_mask(state, diff_ij_c, SAFE):
                            return False
                    if state.mark() > mark_before:
                        return True
                    continue

                lo_i, hi_i = lo_ws[i], hi_ws[i]
                lo_j, hi_j = lo_ws[j], hi_ws[j]
                if lo_i - hi_j > max_w_ij or lo_j - hi_i > max_w_ji:
                    return False

                if li >= 0:
                    min_di = cw_i + lo_j - max_w_ji
                    max_di = cw_i + hi_j + max_w_ij
                    if not caret:
                        for d in range(k):
                            if d < min_di or d > max_di:
                                sidx = d * k + li
                                sv = sec[sidx]
                                if sv == MINE:
                                    return False
                                if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                    return False
                    else:
                        lo_cl = max(0, min_di)
                        hi_cl = min(k - 1, max_di)
                        if lo_cl > hi_cl:
                            return False
                        d_masks[i] &= ((1 << (hi_cl - lo_cl + 1)) - 1) << lo_cl
                        if d_masks[i] == 0:
                            return False
                if lj >= 0:
                    min_dj = cw_j + lo_i - max_w_ij
                    max_dj = cw_j + hi_i + max_w_ji
                    if not caret:
                        for d in range(k):
                            if d < min_dj or d > max_dj:
                                sidx = d * k + lj
                                sv = sec[sidx]
                                if sv == MINE:
                                    return False
                                if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                    return False
                    else:
                        lo_cl = max(0, min_dj)
                        hi_cl = min(k - 1, max_dj)
                        if lo_cl > hi_cl:
                            return False
                        d_masks[j] &= ((1 << (hi_cl - lo_cl + 1)) - 1) << lo_cl
                        if d_masks[j] == 0:
                            return False

                gap_ij = max_w_ij - (lo_i - hi_j)
                gap_ji = max_w_ji - (lo_j - hi_i)
                if gap_ij == 0:
                    if not _assign_mask(state, diff_ij_c | diff_ij_u, MINE):
                        return False
                    if not _assign_mask(state, diff_ji_c | diff_ji_u, SAFE):
                        return False
                elif gap_ji == 0:
                    if not _assign_mask(state, diff_ji_c | diff_ji_u, MINE):
                        return False
                    if not _assign_mask(state, diff_ij_c | diff_ij_u, SAFE):
                        return False
                elif gap_ij == 1:
                    if not _assign_mask(state, diff_ij_c, MINE):
                        return False
                    if not _assign_mask(state, diff_ji_c, SAFE):
                        return False
                elif gap_ji == 1:
                    if not _assign_mask(state, diff_ji_c, MINE):
                        return False
                    if not _assign_mask(state, diff_ij_c, SAFE):
                        return False

                if state.mark() > mark_before:
                    return True

            if caret:
                by_letter: dict[int, list[int]] = {}
                for ci, cl in enumerate(self.clues):
                    if cl[1] >= 0:
                        by_letter.setdefault(cl[1], []).append(d_masks[ci])
                for l_col, masks in by_letter.items():
                    if not propagate_2hitting_set_col(state, k, l_col, masks):
                        return False
            return True

        if mv1 == RuleId.N:
            by_letter_n: dict[int, list[int]] = {}
            for _idx, l_col, fixed_t, c_mask, u_mask, _deg in self.clues:
                cm = (c_mask & mm).bit_count()
                uc_m = c_mask & um
                cu = uc_m.bit_count()
                um_cnt = (u_mask & mm).bit_count()
                uu_m = u_mask & um
                uu = uu_m.bit_count()

                c_lo, c_hi = 100, -1
                u_lo, u_hi = 100, -1
                dmask = 0
                parities = 0
                any_ok = False

                if l_col < 0:
                    for d in fixed_t:
                        res = _negation_target_bounds(cm, cu, um_cnt, uu, d)
                        if res is not None:
                            any_ok = True
                            parities |= 1 << (d & 1)
                            if res[0] < c_lo:
                                c_lo = res[0]
                            if res[1] > c_hi:
                                c_hi = res[1]
                            if res[2] < u_lo:
                                u_lo = res[2]
                            if res[3] > u_hi:
                                u_hi = res[3]
                else:
                    for d in range(k):
                        sidx = d * k + l_col
                        res = _negation_target_bounds(cm, cu, um_cnt, uu, d)
                        if res is None:
                            if not caret:
                                sv = sec[sidx]
                                if sv == MINE:
                                    return False
                                if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                    return False
                        elif sec[sidx] != SAFE:
                            any_ok = True
                            dmask |= 1 << d
                            parities |= 1 << (d & 1)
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
                if caret and l_col >= 0:
                    by_letter_n.setdefault(l_col, []).append(dmask)

                if cu + uu == 1 and parities in (1, 2):
                    p = 0 if parities == 1 else 1
                    need = MINE if ((cm + um_cnt + 1 - p) & 1) == 0 else SAFE
                    if not _assign_mask(state, uc_m | uu_m, need):
                        return False
                    continue

                if cu > 0:
                    if cm == c_hi:
                        if not _assign_mask(state, uc_m, SAFE):
                            return False
                    elif cm + cu == c_lo:
                        if not _assign_mask(state, uc_m, MINE):
                            return False
                if uu > 0:
                    if um_cnt == u_hi:
                        if not _assign_mask(state, uu_m, SAFE):
                            return False
                    elif um_cnt + uu == u_lo:
                        if not _assign_mask(state, uu_m, MINE):
                            return False

            if caret:
                for l_col, masks in by_letter_n.items():
                    if not propagate_2hitting_set_col(state, k, l_col, masks):
                        return False
            return True

        # mv1 == RuleId.L: every clue value is off by ±1 from actual mine count
        by_letter_l: dict[int, list[int]] = {}
        for _idx, l_col, fixed_t, scope_m, _unused, deg in self.clues:
            m = (scope_m & mm).bit_count()
            u_m = scope_m & um
            u = u_m.bit_count()
            valid_actuals: set[int] = set()
            dmask = 0

            if l_col < 0:
                for d in fixed_t:
                    valid_actuals.update(_liar_target_ok(m, u, deg, d))
            else:
                for d in range(k):
                    sidx = d * k + l_col
                    acts = _liar_target_ok(m, u, deg, d)
                    if not acts:
                        if not caret:
                            sv = sec[sidx]
                            if sv == MINE:
                                return False
                            if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                    elif sec[sidx] != SAFE:
                        dmask |= 1 << d
                        valid_actuals.update(acts)

            if not valid_actuals:
                return False
            if caret and l_col >= 0:
                by_letter_l.setdefault(l_col, []).append(dmask)

            if u == 1:
                can_m = (m + 1) in valid_actuals
                can_s = m in valid_actuals
                if not can_m and not can_s:
                    return False
                if not can_m:
                    if not _assign_mask(state, u_m, SAFE):
                        return False
                elif not can_s:
                    if not _assign_mask(state, u_m, MINE):
                        return False
            elif u > 1:
                lo_a = min(valid_actuals)
                hi_a = max(valid_actuals)
                if m == hi_a:
                    if not _assign_mask(state, u_m, SAFE):
                        return False
                elif m + u == lo_a:
                    if not _assign_mask(state, u_m, MINE):
                        return False

        if caret:
            for l_col, masks in by_letter_l.items():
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
        mm = state.mine_mask
        mv1 = self.mv1_rule
        for _idx, l_col, fixed_t, c_mask, u_mask, _deg in self.clues:
            if mv1 == RuleId.M:
                actual = 2 * (c_mask & mm).bit_count() + (u_mask & mm).bit_count()
            elif mv1 == RuleId.N:
                actual = abs((c_mask & mm).bit_count() - (u_mask & mm).bit_count())
            else:
                actual = (c_mask & mm).bit_count()
            cands = (
                fixed_t
                if l_col < 0
                else tuple(d for d in range(k) if sec[d * k + l_col] == MINE)
            )
            if mv1 == RuleId.L:
                if not any(abs(actual - d) == 1 for d in cands):
                    return False
            else:
                if actual not in cands:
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
        um = state.all_mask ^ state.mine_mask ^ state.safe_mask
        sec = state.sec_vals
        k = self.k
        best_score = 10_000
        best_mask = 0
        for _idx, l_col, fixed_t, c_mask, u_mask, _deg in self.clues:
            u_all = (c_mask | u_mask) & um
            if u_all == 0:
                continue
            allowed = (
                len(fixed_t)
                if l_col < 0
                else sum(1 for d in range(k) if sec[d * k + l_col] != SAFE)
            )
            score = allowed * 10 + u_all.bit_count()
            if score < best_score:
                best_score = score
                best_mask = u_all
        if best_mask == 0:
            return []
        out: list[int] = []
        bits = best_mask
        while bits:
            lsb = bits & -bits
            out.append(lsb.bit_length() - 1)
            bits ^= lsb
        return out


class LiarMV1LinearConstraint(RuleConstraint):
    """Combined `[2L]`/`[2L']` + MV1 `[1M]` Multiple, `[1N]` Negation, or `[1L]` Liar."""

    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        mv1_rule: RuleId,
        *,
        liar_prime: bool = False,
        shape_rule: RuleId | None = None,
    ) -> None:
        if mv1_rule not in (RuleId.M, RuleId.N, RuleId.L):
            raise UnsatisfiableBoardError(
                f"LiarMV1LinearConstraint does not support [{mv1_rule.value}]"
            )
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar+MV1 constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.liar_prime = liar_prime
        self.rule_id = RuleId.R2L_PRIME if liar_prime else RuleId.R2L
        self.mv1_rule = mv1_rule
        self.shape_rule = shape_rule
        self.k = board.rows
        if mv1_rule in (RuleId.N, RuleId.L):
            self.branch_priority_penalty = 2

        max_clue = 17 if mv1_rule == RuleId.M else (10 if mv1_rule == RuleId.L else 9)
        # Each clue: (idx, target, c_mask, u_mask)
        # For RuleId.L, c_mask holds the full scope bitmask and u_mask is 0.
        self.clues: list[tuple[int, int, int, int]] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None or not (0 <= cell.clue_value <= max_clue):
                    raise UnsatisfiableBoardError(
                        f"[{self.rule_id.value}][1{mv1_rule.value}] clue at ({r}, {c}) invalid value {cell.clue_value!r}"
                    )
                idx = r * self.k + c
                scope = _mv1_scope(self.k, self.k, idx, shape_rule)
                if mv1_rule == RuleId.L:
                    c_mask = sum(1 << nb for nb in scope)
                    u_mask = 0
                else:
                    c_mask = 0
                    u_mask = 0
                    for nb in scope:
                        nr, nc = divmod(nb, self.k)
                        if board.cell(nr, nc).colored:
                            c_mask |= 1 << nb
                        else:
                            u_mask |= 1 << nb
                self.clues.append((idx, cell.clue_value, c_mask, u_mask))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)
        self._clue_indices = [idx for idx, *_rest in self.clues]
        self._overlap_pairs: list[tuple[int, int]] = []
        if mv1_rule == RuleId.L:
            n_cl = len(self.clues)
            for i in range(n_cl):
                mi = self.clues[i][2]
                for j in range(i + 1, n_cl):
                    if mi & self.clues[j][2]:
                        self._overlap_pairs.append((i, j))

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        sec = state.sec_vals
        prev_mark = state.mark()
        if not propagate_liar_exclusivity_and_slots(state, k, target="sec"):
            return False
        if state.mark() > prev_mark:
            return True

        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask

        if self.mv1_rule == RuleId.L:
            mark_before = state.mark()
            u_masks: list[int] = []
            mines_arr: list[int] = []
            lo_rems: list[int] = []
            hi_rems: list[int] = []

            for idx, target, smask, _unused in self.clues:
                m = (smask & mm).bit_count()
                u_m = smask & um
                u = u_m.bit_count()
                hi_m = m + u

                # [1L] produces v1 = actual ± 1; [2L] truth displays v1 (actual ∈ {t-1, t+1}),
                # while [2L] liar shifts v1 by ±1 again (actual ∈ {t-2, t, t+2}).
                # Note: 0 <= m <= hi_m <= deg, so m <= x <= hi_m guarantees 0 <= x <= deg.
                t1 = target - 1
                t2 = target + 1
                t1_ok = m <= t1 <= hi_m
                t2_ok = m <= t2 <= hi_m
                truth_ok = t1_ok or t2_ok

                l0 = target - 2
                l1 = target
                l2 = target + 2
                l0_ok = m <= l0 <= hi_m
                l1_ok = m <= l1 <= hi_m
                l2_ok = m <= l2 <= hi_m
                liar_ok = l0_ok or l1_ok or l2_ok

                sv = sec[idx]
                if sv == truth_val:
                    if not truth_ok:
                        return False
                    if u == 1:
                        # t1 and t2 share parity, so exactly one of m, m+1 matches
                        can_m = (t1_ok and hi_m == t1) or (t2_ok and hi_m == t2)
                        if not _assign_mask(state, u_m, MINE if can_m else SAFE):
                            return False
                        return True
                    lo = t1 if t1_ok else t2
                    hi = t2 if t2_ok else t1
                elif sv == liar_val:
                    if not liar_ok:
                        return False
                    if u == 1:
                        # l0, l1, l2 share parity, so exactly one of m, m+1 matches
                        can_m = (
                            (l0_ok and hi_m == l0)
                            or (l1_ok and hi_m == l1)
                            or (l2_ok and hi_m == l2)
                        )
                        if not _assign_mask(state, u_m, MINE if can_m else SAFE):
                            return False
                        return True
                    lo = l0 if l0_ok else (l1 if l1_ok else l2)
                    hi = l2 if l2_ok else (l1 if l1_ok else l0)
                else:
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
                    t_lo = t1 if t1_ok else t2
                    t_hi = t2 if t2_ok else t1
                    l_lo = l0 if l0_ok else (l1 if l1_ok else l2)
                    l_hi = l2 if l2_ok else (l1 if l1_ok else l0)
                    lo = t_lo if t_lo < l_lo else l_lo
                    hi = t_hi if t_hi > l_hi else l_hi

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

            if self._overlap_pairs:
                clues = self.clues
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

                    idx_i, target_i, _, _ = clues[i]
                    if sec[idx_i] == UNKNOWN:
                        mi_cnt = mi.bit_count()
                        m_i = mines_arr[i]
                        min_ai = m_i + (lo_j - c_ji if lo_j > c_ji else 0)
                        max_ai = m_i + (hi_j + c_ij if hi_j + c_ij < mi_cnt else mi_cnt)
                        t_ok = (min_ai <= target_i - 1 <= max_ai) or (
                            min_ai <= target_i + 1 <= max_ai
                        )
                        l_ok = (
                            (min_ai <= target_i - 2 <= max_ai)
                            or (min_ai <= target_i <= max_ai)
                            or (min_ai <= target_i + 2 <= max_ai)
                        )
                        if not t_ok and not l_ok:
                            return False
                        if not t_ok:
                            if not state.assign_sec(idx_i, liar_val):
                                return False
                        elif not l_ok:
                            if not state.assign_sec(idx_i, truth_val):
                                return False

                    idx_j, target_j, _, _ = clues[j]
                    if sec[idx_j] == UNKNOWN:
                        mj_cnt = mj.bit_count()
                        m_j = mines_arr[j]
                        min_aj = m_j + (lo_i - c_ij if lo_i > c_ij else 0)
                        max_aj = m_j + (hi_i + c_ji if hi_i + c_ji < mj_cnt else mj_cnt)
                        t_ok = (min_aj <= target_j - 1 <= max_aj) or (
                            min_aj <= target_j + 1 <= max_aj
                        )
                        l_ok = (
                            (min_aj <= target_j - 2 <= max_aj)
                            or (min_aj <= target_j <= max_aj)
                            or (min_aj <= target_j + 2 <= max_aj)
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

        bounds_fn = (
            _multiple_target_bounds if self.mv1_rule == RuleId.M else _negation_target_bounds
        )
        is_neg = self.mv1_rule == RuleId.N

        for idx, target, c_mask, u_mask in self.clues:
            cm = (c_mask & mm).bit_count()
            uc_m = c_mask & um
            cu = uc_m.bit_count()
            um_cnt = (u_mask & mm).bit_count()
            uu_m = u_mask & um
            uu = uu_m.bit_count()

            t_res = bounds_fn(cm, cu, um_cnt, uu, target)
            l_res: tuple[int, int, int, int] | None = None
            for lt in (target - 1, target + 1):
                if lt < 0:
                    continue
                r_lt = bounds_fn(cm, cu, um_cnt, uu, lt)
                if r_lt is not None:
                    if l_res is None:
                        l_res = r_lt
                    else:
                        l_res = (
                            min(l_res[0], r_lt[0]),
                            max(l_res[1], r_lt[1]),
                            min(l_res[2], r_lt[2]),
                            max(l_res[3], r_lt[3]),
                        )

            sv = sec[idx]
            if sv == truth_val:
                if t_res is None:
                    return False
                c_lo, c_hi, u_lo, u_hi = t_res
                if is_neg and cu + uu == 1:
                    need = MINE if ((cm + um_cnt + 1 - target) & 1) == 0 else SAFE
                    if not _assign_mask(state, uc_m | uu_m, need):
                        return False
                    continue
            elif sv == liar_val:
                if l_res is None:
                    return False
                c_lo, c_hi, u_lo, u_hi = l_res
                if is_neg and cu + uu == 1:
                    need = MINE if ((cm + um_cnt + 1 - (target + 1)) & 1) == 0 else SAFE
                    if not _assign_mask(state, uc_m | uu_m, need):
                        return False
                    continue
            else:
                if t_res is None and l_res is None:
                    return False
                if t_res is None:
                    if not state.assign_sec(idx, liar_val):
                        return False
                    return True
                if l_res is None:
                    if not state.assign_sec(idx, truth_val):
                        return False
                    return True
                c_lo = min(t_res[0], l_res[0])
                c_hi = max(t_res[1], l_res[1])
                u_lo = min(t_res[2], l_res[2])
                u_hi = max(t_res[3], l_res[3])

            if cu > 0:
                if cm == c_hi:
                    if not _assign_mask(state, uc_m, SAFE):
                        return False
                elif cm + cu == c_lo:
                    if not _assign_mask(state, uc_m, MINE):
                        return False
            if uu > 0:
                if um_cnt == u_hi:
                    if not _assign_mask(state, uu_m, SAFE):
                        return False
                elif um_cnt + uu == u_lo:
                    if not _assign_mask(state, uu_m, MINE):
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
        mm = state.mine_mask
        mv1 = self.mv1_rule
        if mv1 == RuleId.L:
            for idx, target, smask, _unused in self.clues:
                actual = (smask & mm).bit_count()
                if sec[idx] == truth_val:
                    if abs(actual - target) != 1:
                        return False
                else:
                    if actual != target and abs(actual - target) != 2:
                        return False
            return True
        is_m = mv1 == RuleId.M
        for idx, target, c_mask, u_mask in self.clues:
            cm = (c_mask & mm).bit_count()
            um_cnt = (u_mask & mm).bit_count()
            actual = (2 * cm + um_cnt) if is_m else abs(cm - um_cnt)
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
        um = state.all_mask ^ state.mine_mask ^ state.safe_mask
        sec = state.sec_vals
        best_score = 1000
        best_mask = 0
        for idx, _target, c_mask, u_mask in self.clues:
            u_all = (c_mask | u_mask) & um
            if u_all == 0:
                continue
            status_pen = 0 if sec[idx] != UNKNOWN else 5
            score = status_pen + u_all.bit_count()
            if score < best_score:
                best_score = score
                best_mask = u_all
        if best_mask == 0:
            return []
        out: list[int] = []
        bits = best_mask
        while bits:
            lsb = bits & -bits
            out.append(lsb.bit_length() - 1)
            bits ^= lsb
        return out


class IncompletenessMV1Constraint(RuleConstraint):
    """Combined `[2I]` Incompleteness (7-of-8 neighborhood) + MV1 `[1M]`, `[1N]`, or `[1L]`."""

    rule_id = RuleId.R2I
    is_clue_rule = True

    def __init__(self, game_state: GameState, mv1_rule: RuleId) -> None:
        if mv1_rule not in (RuleId.M, RuleId.N, RuleId.L):
            raise UnsatisfiableBoardError(
                f"Incompleteness [2I] cannot combine with [{mv1_rule.value}]"
            )
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Incompleteness+MV1 constraint")
        sec = game_state.secondary_board
        if sec is not None and (sec.rows != 3 or sec.cols != 3):
            raise UnsatisfiableBoardError(
                f"Incompleteness [2I] secondary board must be 3x3, got {sec.rows}x{sec.cols}"
            )
        self.mv1_rule = mv1_rule
        self.rows = board.rows
        self.cols = board.cols
        if mv1_rule in (RuleId.N, RuleId.L):
            self.branch_priority_penalty = 2

        max_v = 14 if mv1_rule == RuleId.M else (7 if mv1_rule == RuleId.N else 8)
        raw_clues = build_clue_list(game_state)
        # Each clue: (target, by_excl_dict, all_nbs)
        # by_excl_dict[excl] = (c_mask, u_mask, deg) (for L, c_mask=scope_mask, u_mask=0)
        self.clues: list[tuple[int, dict[int, tuple[int, int, int]], list[int]]] = []
        for idx, target in raw_clues:
            r, c = divmod(idx, self.cols)
            if not (0 <= target <= max_v):
                raise UnsatisfiableBoardError(
                    f"[2I][1{mv1_rule.value}] clue {target} at ({r}, {c}) out of range [0, {max_v}]"
                )
            offset_to_nb: dict[int, int] = {}
            all_nbs: list[int] = []
            for sidx, dr, dc in OUTER_OFFSETS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    nidx = nr * self.cols + nc
                    offset_to_nb[sidx] = nidx
                    all_nbs.append(nidx)

            by_excl: dict[int, tuple[int, int, int]] = {}
            for excl in OUTER_INDICES:
                sc = [nb for sidx, nb in offset_to_nb.items() if sidx != excl]
                if mv1_rule == RuleId.L:
                    by_excl[excl] = (sum(1 << nb for nb in sc), 0, len(sc))
                else:
                    cm = 0
                    um_b = 0
                    for nb in sc:
                        nr, nc = divmod(nb, self.cols)
                        if board.cell(nr, nc).colored:
                            cm |= 1 << nb
                        else:
                            um_b |= 1 << nb
                    by_excl[excl] = (cm, um_b, len(sc))
            self.clues.append((target, by_excl, all_nbs))

    def _feasible_for_masks(
        self, target: int, c_mask: int, u_mask: int, deg: int, mm: int, um: int
    ) -> bool:
        if self.mv1_rule == RuleId.L:
            m = (c_mask & mm).bit_count()
            u = (c_mask & um).bit_count()
            return bool(_liar_target_ok(m, u, deg, target))
        cm = (c_mask & mm).bit_count()
        cu = (c_mask & um).bit_count()
        um_cnt = (u_mask & mm).bit_count()
        uu = (u_mask & um).bit_count()
        fn = _multiple_target_bounds if self.mv1_rule == RuleId.M else _negation_target_bounds
        return fn(cm, cu, um_cnt, uu, target) is not None

    def propagate(self, state: SolverState) -> bool:
        sec = state.sec_vals
        if sec[CENTER_SEC_IDX] == MINE:
            return False
        if sec[CENTER_SEC_IDX] == UNKNOWN and not state.assign_sec(CENTER_SEC_IDX, SAFE):
            return False

        rej = [s for s in OUTER_INDICES if sec[s] == SAFE]
        unk = [s for s in OUTER_INDICES if sec[s] == UNKNOWN]
        if len(rej) > 1:
            return False
        if len(rej) == 1:
            for s in unk:
                if not state.assign_sec(s, MINE):
                    return False
            cand_excl = rej
        else:
            if not unk:
                return False
            if len(unk) == 1 and not state.assign_sec(unk[0], SAFE):
                return False
            cand_excl = list(unk)

        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        surviving: list[int] = []
        for excl in cand_excl:
            ok = True
            for target, by_excl, _all_nbs in self.clues:
                cm_b, um_b, deg = by_excl[excl]
                if not self._feasible_for_masks(target, cm_b, um_b, deg, mm, um):
                    ok = False
                    break
            if ok:
                surviving.append(excl)
            else:
                if sec[excl] == SAFE:
                    return False
                if sec[excl] == UNKNOWN and not state.assign_sec(excl, MINE):
                    return False

        if not surviving:
            return False

        if len(surviving) == 1:
            e_only = surviving[0]
            if sec[e_only] == UNKNOWN and not state.assign_sec(e_only, SAFE):
                return False
            for s in OUTER_INDICES:
                if s != e_only and sec[s] == UNKNOWN and not state.assign_sec(s, MINE):
                    return False

            mv1 = self.mv1_rule
            for target, by_excl, _all_nbs in self.clues:
                c_mask, u_mask, deg = by_excl[e_only]
                if mv1 == RuleId.L:
                    m = (c_mask & mm).bit_count()
                    u_m = c_mask & um
                    u = u_m.bit_count()
                    acts = _liar_target_ok(m, u, deg, target)
                    if not acts:
                        return False
                    if u == 1:
                        can_m = (m + 1) in acts
                        can_s = m in acts
                        if not can_m and not can_s:
                            return False
                        if not can_m and not _assign_mask(state, u_m, SAFE):
                            return False
                        if not can_s and not _assign_mask(state, u_m, MINE):
                            return False
                    elif u > 1:
                        if m == acts[-1] and not _assign_mask(state, u_m, SAFE):
                            return False
                        if m + u == acts[0] and not _assign_mask(state, u_m, MINE):
                            return False
                else:
                    cm = (c_mask & mm).bit_count()
                    uc_m = c_mask & um
                    cu = uc_m.bit_count()
                    um_cnt = (u_mask & mm).bit_count()
                    uu_m = u_mask & um
                    uu = uu_m.bit_count()
                    fn = _multiple_target_bounds if mv1 == RuleId.M else _negation_target_bounds
                    res = fn(cm, cu, um_cnt, uu, target)
                    if res is None:
                        return False
                    c_lo, c_hi, u_lo, u_hi = res
                    if mv1 == RuleId.N and cu + uu == 1:
                        need = MINE if ((cm + um_cnt + 1 - target) & 1) == 0 else SAFE
                        if not _assign_mask(state, uc_m | uu_m, need):
                            return False
                        continue
                    if cu > 0:
                        if cm == c_hi and not _assign_mask(state, uc_m, SAFE):
                            return False
                        if cm + cu == c_lo and not _assign_mask(state, uc_m, MINE):
                            return False
                    if uu > 0:
                        if um_cnt == u_hi and not _assign_mask(state, uu_m, SAFE):
                            return False
                        if um_cnt + uu == u_lo and not _assign_mask(state, uu_m, MINE):
                            return False
            return True

        # Multiple surviving offsets: force primary assignments forced across all surviving offsets
        vals = state.vals
        for target, by_excl, all_nbs in self.clues:
            unks = [nb for nb in all_nbs if vals[nb] == UNKNOWN]
            if not unks:
                continue
            for nb in unks:
                if vals[nb] != UNKNOWN:
                    continue
                bit = 1 << nb
                mm_m = mm | bit
                um_next = um & ~bit
                can_mine = False
                can_safe = False
                for excl in surviving:
                    c_mask, u_mask, deg = by_excl[excl]
                    if not can_mine and self._feasible_for_masks(
                        target, c_mask, u_mask, deg, mm_m, um_next
                    ):
                        can_mine = True
                    if not can_safe and self._feasible_for_masks(
                        target, c_mask, u_mask, deg, mm, um_next
                    ):
                        can_safe = True
                    if can_mine and can_safe:
                        break
                if not can_mine and not can_safe:
                    return False
                if not can_mine:
                    if not state.assign(nb, SAFE):
                        return False
                    return True
                if not can_safe:
                    if not state.assign(nb, MINE):
                        return False
                    return True
        return True

    def check_complete(self, state: SolverState) -> bool:
        sec = state.sec_vals
        if sec[CENTER_SEC_IDX] != SAFE:
            return False
        rej = [s for s in OUTER_INDICES if sec[s] == SAFE]
        if len(rej) != 1:
            return False
        excl = rej[0]
        if any(sec[s] != MINE for s in OUTER_INDICES if s != excl):
            return False
        mm = state.mine_mask
        mv1 = self.mv1_rule
        for target, by_excl, _all_nbs in self.clues:
            c_mask, u_mask, _deg = by_excl[excl]
            if mv1 == RuleId.M:
                actual = 2 * (c_mask & mm).bit_count() + (u_mask & mm).bit_count()
                if actual != target:
                    return False
            elif mv1 == RuleId.N:
                actual = abs((c_mask & mm).bit_count() - (u_mask & mm).bit_count())
                if actual != target:
                    return False
            else:
                actual = (c_mask & mm).bit_count()
                if abs(actual - target) != 1:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        sec = state.sec_vals
        return [s for s in OUTER_INDICES if sec[s] == UNKNOWN]

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        sec = state.sec_vals
        rej = [s for s in OUTER_INDICES if sec[s] == SAFE]
        if len(rej) != 1:
            return []
        excl = rej[0]
        um = state.all_mask ^ state.mine_mask ^ state.safe_mask
        best_cnt = 100
        best_mask = 0
        for _target, by_excl, _all_nbs in self.clues:
            c_mask, u_mask, _deg = by_excl[excl]
            u_all = (c_mask | u_mask) & um
            cnt = u_all.bit_count()
            if 0 < cnt < best_cnt:
                best_cnt = cnt
                best_mask = u_all
        if best_mask == 0:
            return []
        out: list[int] = []
        bits = best_mask
        while bits:
            lsb = bits & -bits
            out.append(lsb.bit_length() - 1)
            bits ^= lsb
        return out


class EncryptedMV1RingConstraint(RuleConstraint):
    """Combined `[2E]`/`[2E^]` + MV1 cyclic 8-ring rules `[1P]`, `[1W']`, or `[1W]`."""

    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        mv1_rule: RuleId,
        *,
        caret: bool = False,
    ) -> None:
        if mv1_rule not in (RuleId.P, RuleId.W_PRIME, RuleId.W):
            raise UnsatisfiableBoardError(
                f"EncryptedMV1RingConstraint does not support [{mv1_rule.value}]"
            )
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+Ring constraint")
        self.rule_id = RuleId.R2E_CARET if caret else RuleId.R2E
        self.mv1_rule = mv1_rule
        self.caret = caret
        if mv1_rule in (RuleId.P, RuleId.W_PRIME):
            self.branch_priority_penalty = 2
        self.k = _sec_cipher_k(game_state, caret, f"[{self.rule_id.value}][1{mv1_rule.value}]")

        rows, cols = board.rows, board.cols
        self.locked_hints: list[tuple[int, int]] = []
        present: set[int] = set()
        # For P / W': (ring_cells, l_col, fixed_targets, masks_by_val)
        self.scalar_entries: list[
            tuple[list[int], int, tuple[int, ...], dict[int, list[int]]]
        ] = []
        # For W: (ring_cells, parsed_tokens, valid_ring_masks)
        # Each parsed token is (is_letter, val_or_lcol)
        self.wall_entries: list[
            tuple[list[int], tuple[tuple[bool, int], ...], list[int]]
        ] = []

        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                ring_cells: list[int] = []
                oob_mask = 0
                for bit, (dr, dc) in enumerate(_RING_OFFSETS):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        ring_cells.append(nr * cols + nc)
                    else:
                        ring_cells.append(-1)
                        oob_mask |= 1 << bit

                if mv1_rule == RuleId.W:
                    raw_toks: tuple[str, ...] | None = cell.wall_tokens
                    if raw_toks is None:
                        if cell.wall_lengths is not None:
                            raw_toks = tuple(str(d) for d in cell.wall_lengths)
                        elif cell.clue_letter:
                            raw_toks = (cell.clue_letter,)
                        elif cell.clue_value is not None:
                            raw_toks = (str(cell.clue_value),)
                    if not raw_toks:
                        raise UnsatisfiableBoardError(
                            f"[{self.rule_id.value}][1W] clue at ({r}, {c}) missing wall tokens"
                        )
                    parsed: list[tuple[bool, int]] = []
                    for tok in raw_toks:
                        if tok.isdigit():
                            dv = int(tok)
                            if not (0 <= dv <= 8):
                                raise UnsatisfiableBoardError(
                                    f"[{self.rule_id.value}][1W] digit {dv} at ({r}, {c}) out of range"
                                )
                            parsed.append((False, dv))
                        elif len(tok) == 1 and tok.isalpha():
                            li = ord(tok.upper()) - ord("A")
                            if not (0 <= li < self.k):
                                raise UnsatisfiableBoardError(
                                    f"[{self.rule_id.value}][1W] letter {tok!r} at ({r}, {c}) out of range for k={self.k}"
                                )
                            parsed.append((True, li))
                            present.add(li)
                        else:
                            raise UnsatisfiableBoardError(
                                f"[{self.rule_id.value}][1W] invalid token {tok!r} at ({r}, {c})"
                            )
                    t_len = len(parsed)
                    valid_masks = [
                        m
                        for m in range(256)
                        if (m & oob_mask) == 0 and len(RING_WALL[m]) == t_len
                    ]
                    self.wall_entries.append((ring_cells, tuple(parsed), valid_masks))
                else:
                    max_num = 4 if mv1_rule == RuleId.P else 8
                    l_col, fixed_t, hints = _parse_encrypted_scalar_cell(
                        cell,
                        r,
                        c,
                        self.k,
                        max_num,
                        caret,
                        f"[{self.rule_id.value}][1{mv1_rule.value}]",
                    )
                    self.locked_hints.extend(hints)
                    if l_col >= 0:
                        present.add(l_col)
                    table = RING_PARTITION if mv1_rule == RuleId.P else RING_LONGEST
                    masks_by_val: dict[int, list[int]] = {}
                    for m in range(256):
                        if (m & oob_mask) == 0:
                            masks_by_val.setdefault(table[m], []).append(m)
                    self.scalar_entries.append((ring_cells, l_col, fixed_t, masks_by_val))

        self.present_letters: list[int] = sorted(present)

    def _wall_match_supports(
        self,
        parsed: tuple[tuple[bool, int], ...],
        runs: tuple[int, ...],
        sec: list[int],
        k: int,
        caret: bool,
    ) -> list[tuple[int, ...]]:
        """Return all valid ordered digit assignments matching `parsed` to permutations of `runs`."""
        t_len = len(parsed)
        matches: list[tuple[int, ...]] = []
        for perm in _WALL_PERMS[runs]:
            ok = True
            if not caret:
                # Bijection: same letter -> same digit, different letters -> different digits
                l_to_d: dict[int, int] = {}
                d_to_l: dict[int, int] = {}
                for i in range(t_len):
                    is_l, v = parsed[i]
                    d = perm[i]
                    if not is_l:
                        if d != v:
                            ok = False
                            break
                    else:
                        if not (0 <= d < k) or sec[d * k + v] == SAFE:
                            ok = False
                            break
                        prev_d = l_to_d.get(v)
                        if prev_d is not None and prev_d != d:
                            ok = False
                            break
                        prev_l = d_to_l.get(d)
                        if prev_l is not None and prev_l != v:
                            ok = False
                            break
                        l_to_d[v] = d
                        d_to_l[d] = v
            else:
                for i in range(t_len):
                    is_l, v = parsed[i]
                    d = perm[i]
                    if not is_l:
                        if d != v:
                            ok = False
                            break
                    else:
                        if not (0 <= d < k) or sec[d * k + v] == SAFE:
                            ok = False
                            break
            if ok:
                matches.append(perm)
        return matches

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        caret = self.caret
        sec = state.sec_vals

        prev_mark = state.mark()
        for d_lock, l_col in self.locked_hints:
            sidx = d_lock * k + l_col
            if sec[sidx] == SAFE:
                return False
            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, MINE):
                return False
        if caret:
            if not propagate_biregular2(state, k):
                return False
        else:
            if not propagate_bijection(state, k):
                return False
        if state.mark() > prev_mark:
            return True

        vals = state.vals
        by_letter: dict[int, list[int]] = {}

        if self.mv1_rule == RuleId.W:
            for ring_cells, parsed, valid_masks in self.wall_entries:
                req_ones = 0
                req_zeros = 0
                unk_mask = 0
                for bit in range(8):
                    ci = ring_cells[bit]
                    if ci < 0:
                        continue
                    v = vals[ci]
                    if v == MINE:
                        req_ones |= 1 << bit
                    elif v == SAFE:
                        req_zeros |= 1 << bit
                    else:
                        unk_mask |= 1 << bit
                req_known = req_ones | req_zeros

                t_len = len(parsed)
                pos_dmasks = [0] * t_len
                and_all = 0xFF
                or_all = 0
                matched = False
                for m in valid_masks:
                    if (m & req_known) != req_ones:
                        continue
                    perms = self._wall_match_supports(parsed, RING_WALL[m], sec, k, caret)
                    if not perms:
                        continue
                    matched = True
                    and_all &= m
                    or_all |= m
                    for perm in perms:
                        for pos in range(t_len):
                            if parsed[pos][0]:
                                pos_dmasks[pos] |= 1 << perm[pos]
                if not matched:
                    return False

                for pos in range(t_len):
                    is_l, l_col = parsed[pos]
                    if not is_l:
                        continue
                    dm = pos_dmasks[pos]
                    if dm == 0:
                        return False
                    if not caret:
                        for d in range(k):
                            if not (dm & (1 << d)):
                                sidx = d * k + l_col
                                if sec[sidx] == MINE:
                                    return False
                                if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                    return False
                    else:
                        by_letter.setdefault(l_col, []).append(dm)

                if unk_mask:
                    force_mine = and_all & unk_mask
                    force_safe = (~or_all) & unk_mask
                    if force_mine:
                        for bit in range(8):
                            if force_mine & (1 << bit):
                                if not state.assign(ring_cells[bit], MINE):
                                    return False
                    if force_safe:
                        for bit in range(8):
                            if force_safe & (1 << bit):
                                if not state.assign(ring_cells[bit], SAFE):
                                    return False
        else:
            for ring_cells, l_col, fixed_t, masks_by_val in self.scalar_entries:
                req_ones = 0
                req_zeros = 0
                unk_mask = 0
                for bit in range(8):
                    ci = ring_cells[bit]
                    if ci < 0:
                        continue
                    v = vals[ci]
                    if v == MINE:
                        req_ones |= 1 << bit
                    elif v == SAFE:
                        req_zeros |= 1 << bit
                    else:
                        unk_mask |= 1 << bit
                req_known = req_ones | req_zeros

                and_all = 0xFF
                or_all = 0
                matched = False
                dmask = 0
                cand_vals = fixed_t if l_col < 0 else tuple(range(k))
                for d in cand_vals:
                    if l_col >= 0 and sec[d * k + l_col] == SAFE:
                        continue
                    d_matched = False
                    d_and = 0xFF
                    d_or = 0
                    for m in masks_by_val.get(d, ()):
                        if (m & req_known) == req_ones:
                            d_matched = True
                            d_and &= m
                            d_or |= m
                    if d_matched:
                        matched = True
                        and_all &= d_and
                        or_all |= d_or
                        if l_col >= 0:
                            dmask |= 1 << d
                    elif l_col >= 0 and not caret:
                        sidx = d * k + l_col
                        if sec[sidx] == MINE:
                            return False
                        if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                            return False

                if not matched:
                    return False
                if caret and l_col >= 0:
                    by_letter.setdefault(l_col, []).append(dmask)

                if unk_mask:
                    force_mine = and_all & unk_mask
                    force_safe = (~or_all) & unk_mask
                    if force_mine:
                        for bit in range(8):
                            if force_mine & (1 << bit):
                                if not state.assign(ring_cells[bit], MINE):
                                    return False
                    if force_safe:
                        for bit in range(8):
                            if force_safe & (1 << bit):
                                if not state.assign(ring_cells[bit], SAFE):
                                    return False

        if caret:
            for l_col, masks in by_letter.items():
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
        vals = state.vals
        sec = state.sec_vals

        if self.mv1_rule == RuleId.W:
            for ring_cells, parsed, _valid_masks in self.wall_entries:
                mask = 0
                for bit in range(8):
                    ci = ring_cells[bit]
                    if ci >= 0 and vals[ci] == MINE:
                        mask |= 1 << bit
                runs = RING_WALL[mask]
                if len(runs) != len(parsed):
                    return False
                ok = False
                for perm in _WALL_PERMS[runs]:
                    match = True
                    for (is_l, v), d in zip(parsed, perm):
                        if not is_l:
                            if d != v:
                                match = False
                                break
                        else:
                            if not (0 <= d < k) or sec[d * k + v] != MINE:
                                match = False
                                break
                    if match:
                        ok = True
                        break
                if not ok:
                    return False
            return True

        table = RING_PARTITION if self.mv1_rule == RuleId.P else RING_LONGEST
        for ring_cells, l_col, fixed_t, _mbv in self.scalar_entries:
            mask = 0
            for bit in range(8):
                ci = ring_cells[bit]
                if ci >= 0 and vals[ci] == MINE:
                    mask |= 1 << bit
            actual = table[mask]
            if l_col < 0:
                if actual not in fixed_t:
                    return False
            else:
                if not (0 <= actual < k) or sec[actual * k + l_col] != MINE:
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
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        rings = (
            [rc for rc, _p, _vm in self.wall_entries]
            if self.mv1_rule == RuleId.W
            else [rc for rc, _lc, _ft, _mbv in self.scalar_entries]
        )
        for ring_cells in rings:
            unks = [ci for ci in ring_cells if ci >= 0 and vals[ci] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks


def _wall_liar_match(actual: tuple[int, ...], clue: tuple[int, ...]) -> bool:
    """Return True if `actual` differs from `clue` by ±1 on exactly one run length."""
    if len(actual) != len(clue):
        return False
    for i in range(len(clue)):
        for delta in (-1, 1):
            nv = clue[i] + delta
            if nv < 0:
                continue
            cand = tuple(sorted(clue[:i] + (nv,) + clue[i + 1 :]))
            if actual == cand:
                return True
    return False


class LiarMV1RingConstraint(RuleConstraint):
    """Combined `[2L]`/`[2L']` + MV1 cyclic 8-ring rules `[1P]`, `[1W']`, or `[1W]`."""

    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        mv1_rule: RuleId,
        *,
        liar_prime: bool = False,
    ) -> None:
        if mv1_rule not in (RuleId.P, RuleId.W_PRIME, RuleId.W):
            raise UnsatisfiableBoardError(
                f"LiarMV1RingConstraint does not support [{mv1_rule.value}]"
            )
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar+Ring constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.liar_prime = liar_prime
        self.rule_id = RuleId.R2L_PRIME if liar_prime else RuleId.R2L
        self.mv1_rule = mv1_rule
        self.k = board.rows
        if mv1_rule in (RuleId.P, RuleId.W_PRIME):
            self.branch_priority_penalty = 2

        # Each entry: (idx, ring_cells, truth_masks, liar_masks)
        self.entries: list[tuple[int, list[int], list[int], list[int]]] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * self.k + c
                ring_cells: list[int] = []
                oob_mask = 0
                for bit, (dr, dc) in enumerate(_RING_OFFSETS):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.k and 0 <= nc < self.k:
                        ring_cells.append(nr * self.k + nc)
                    else:
                        ring_cells.append(-1)
                        oob_mask |= 1 << bit

                if mv1_rule == RuleId.W:
                    if cell.wall_lengths is None:
                        raise UnsatisfiableBoardError(
                            f"[{self.rule_id.value}][1W] clue at ({r}, {c}) missing wall_lengths"
                        )
                    wt = tuple(sorted(cell.wall_lengths))
                    t_masks = [
                        m for m in range(256) if (m & oob_mask) == 0 and RING_WALL[m] == wt
                    ]
                    l_masks = [
                        m
                        for m in range(256)
                        if (m & oob_mask) == 0 and _wall_liar_match(RING_WALL[m], wt)
                    ]
                else:
                    max_v = 5 if mv1_rule == RuleId.P else 9
                    if cell.clue_value is None or not (0 <= cell.clue_value <= max_v):
                        raise UnsatisfiableBoardError(
                            f"[{self.rule_id.value}][1{mv1_rule.value}] clue at ({r}, {c}) invalid value {cell.clue_value!r}"
                        )
                    target = cell.clue_value
                    table = RING_PARTITION if mv1_rule == RuleId.P else RING_LONGEST
                    t_masks = [
                        m for m in range(256) if (m & oob_mask) == 0 and table[m] == target
                    ]
                    l_masks = [
                        m
                        for m in range(256)
                        if (m & oob_mask) == 0 and abs(table[m] - target) == 1
                    ]
                self.entries.append((idx, ring_cells, t_masks, l_masks))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)
        self._clue_indices = [idx for idx, *_rest in self.entries]

    @staticmethod
    def _scan_masks(masks: list[int], req_known: int, req_ones: int) -> tuple[bool, int, int]:
        and_all = 0xFF
        or_all = 0
        matched = False
        for m in masks:
            if (m & req_known) == req_ones:
                matched = True
                and_all &= m
                or_all |= m
        return matched, and_all, or_all

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        sec = state.sec_vals
        prev_mark = state.mark()
        if not propagate_liar_exclusivity_and_slots(state, k, target="sec"):
            return False
        if state.mark() > prev_mark:
            return True

        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        vals = state.vals

        for idx, ring_cells, t_masks, l_masks in self.entries:
            req_ones = 0
            req_zeros = 0
            unk_mask = 0
            for bit in range(8):
                ci = ring_cells[bit]
                if ci < 0:
                    continue
                v = vals[ci]
                if v == MINE:
                    req_ones |= 1 << bit
                elif v == SAFE:
                    req_zeros |= 1 << bit
                else:
                    unk_mask |= 1 << bit
            req_known = req_ones | req_zeros

            sv = sec[idx]
            if sv == truth_val:
                ok, and_all, or_all = self._scan_masks(t_masks, req_known, req_ones)
                if not ok:
                    return False
            elif sv == liar_val:
                ok, and_all, or_all = self._scan_masks(l_masks, req_known, req_ones)
                if not ok:
                    return False
            else:
                t_ok, t_and, t_or = self._scan_masks(t_masks, req_known, req_ones)
                l_ok, l_and, l_or = self._scan_masks(l_masks, req_known, req_ones)
                if not t_ok and not l_ok:
                    return False
                if not t_ok:
                    if not state.assign_sec(idx, liar_val):
                        return False
                    return True
                if not l_ok:
                    if not state.assign_sec(idx, truth_val):
                        return False
                    return True
                and_all = t_and & l_and
                or_all = t_or | l_or

            if unk_mask:
                force_mine = and_all & unk_mask
                force_safe = (~or_all) & unk_mask
                if force_mine:
                    for bit in range(8):
                        if force_mine & (1 << bit):
                            if not state.assign(ring_cells[bit], MINE):
                                return False
                if force_safe:
                    for bit in range(8):
                        if force_safe & (1 << bit):
                            if not state.assign(ring_cells[bit], SAFE):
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
        for idx, ring_cells, t_masks, l_masks in self.entries:
            mask = 0
            for bit in range(8):
                ci = ring_cells[bit]
                if ci >= 0 and vals[ci] == MINE:
                    mask |= 1 << bit
            valid = t_masks if sec[idx] == truth_val else l_masks
            if mask not in valid:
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
        for idx, ring_cells, _tm, _lm in self.entries:
            unks = [ci for ci in ring_cells if ci >= 0 and vals[ci] == UNKNOWN]
            if not unks:
                continue
            status_pen = 0 if sec[idx] != UNKNOWN else 5
            score = status_pen + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class EncryptedMV1EyesightConstraint(RuleConstraint):
    """Combined `[2E]`/`[2E^]` + MV1 `[1E]` Eyesight or `[1E']` Eyesight'."""

    is_clue_rule = True
    branch_priority_penalty = 3

    def __init__(
        self,
        game_state: GameState,
        mv1_rule: RuleId,
        *,
        caret: bool = False,
        val_offset: int | None = None,
    ) -> None:
        if mv1_rule not in (RuleId.E, RuleId.E_PRIME):
            raise UnsatisfiableBoardError(
                f"EncryptedMV1EyesightConstraint does not support [{mv1_rule.value}]"
            )
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+Eyesight constraint")
        self.rule_id = RuleId.R2E_CARET if caret else RuleId.R2E
        self.mv1_rule = mv1_rule
        self.caret = caret
        self.k = _sec_cipher_k(game_state, caret, f"[{self.rule_id.value}][1{mv1_rule.value}]")
        if val_offset is not None:
            self.val_offset = val_offset
        elif (
            game_state.secondary_board is not None
            and game_state.secondary_board.cipher_row_offset is not None
        ):
            self.val_offset = game_state.secondary_board.cipher_row_offset
        else:
            # Standalone [2E]/[2E^]+[1E] encodes 1..k (Eyesight includes self, so min clue is 1).
            self.val_offset = 1 if mv1_rule == RuleId.E else 0
        self._last_branch_slack = 0

        rows, cols = board.rows, board.cols
        max_num = rows + cols
        self.locked_hints: list[tuple[int, int]] = []
        present: set[int] = set()
        # Each entry: (rays, l_col, fixed_targets, clue_dir)
        self.entries: list[
            tuple[
                tuple[list[int], list[int], list[int], list[int]],
                int,
                tuple[int, ...],
                str | None,
            ]
        ] = []
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * cols + c
                l_col, fixed_t, hints = _parse_encrypted_scalar_cell(
                    cell,
                    r,
                    c,
                    self.k,
                    max_num,
                    caret,
                    f"[{self.rule_id.value}][1{mv1_rule.value}]",
                    val_offset=self.val_offset,
                )
                self.locked_hints.extend(hints)
                if l_col >= 0:
                    present.add(l_col)
                self.entries.append((_build_rays(rows, cols, idx), l_col, fixed_t, cell.clue_dir))
        self.present_letters: list[int] = sorted(present)

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        caret = self.caret
        val_offset = self.val_offset
        sec = state.sec_vals

        prev_mark = state.mark()
        for d_lock, l_col in self.locked_hints:
            sidx = d_lock * k + l_col
            if sec[sidx] == SAFE:
                return False
            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, MINE):
                return False
        if caret:
            if not propagate_biregular2(state, k):
                return False
        else:
            if not propagate_bijection(state, k):
                return False
        if state.mark() > prev_mark:
            return True

        vals = state.vals
        by_letter: dict[int, list[int]] = {}
        is_prime = self.mv1_rule == RuleId.E_PRIME

        for rays, l_col, fixed_t, cdir in self.entries:
            if not is_prime:
                m0 = _ray_achievable_mask(vals, rays[0])
                m1 = _ray_achievable_mask(vals, rays[1])
                m2 = _ray_achievable_mask(vals, rays[2])
                m3 = _ray_achievable_mask(vals, rays[3])
                m01 = _convolve_mask(m0, m1)
                m23 = _convolve_mask(m2, m3)
                total_m = _convolve_mask(m01, m23)

                allowed_ray_sum = 0
                dmask = 0
                if l_col < 0:
                    for d_val in fixed_t:
                        if d_val >= 1 and ((total_m >> (d_val - 1)) & 1):
                            allowed_ray_sum |= 1 << (d_val - 1)
                else:
                    for row_i in range(k):
                        d_val = row_i + val_offset
                        sidx = row_i * k + l_col
                        if d_val >= 1 and ((total_m >> (d_val - 1)) & 1):
                            if sec[sidx] != SAFE:
                                allowed_ray_sum |= 1 << (d_val - 1)
                                dmask |= 1 << row_i
                        elif not caret:
                            if sec[sidx] == MINE:
                                return False
                            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                if not allowed_ray_sum:
                    return False
                if caret and l_col >= 0:
                    by_letter.setdefault(l_col, []).append(dmask)

                if not _propagate_four_ray_sum(
                    state, rays, (m0, m1, m2, m3), m01, m23, allowed_ray_sum
                ):
                    return False
            else:
                bounds = [_ray_bounds(vals, ray) for ray in rays]
                (mn_u, mx_u), (mn_d, mx_d), (mn_l, mx_l), (mn_r, mx_r) = bounds
                mn_v, mx_v = mn_u + mn_d, mx_u + mx_d
                mn_h, mx_h = mn_l + mn_r, mx_l + mx_r
                if cdir == "V":
                    mag_lo = max(1, mn_v - mx_h)
                    mag_hi = mx_v - mn_h
                elif cdir == "H":
                    mag_lo = max(1, mn_h - mx_v)
                    mag_hi = mx_h - mn_v
                else:
                    # No arrow in [1E'] means exact 0 difference
                    mag_lo = 0 if (mn_v <= mx_h and mn_h <= mx_v) else 1
                    mag_hi = 0 if mag_lo == 0 else -1

                cands_m: list[int] = []
                dmask = 0
                if l_col < 0:
                    cands_m = [d for d in fixed_t if mag_lo <= d <= mag_hi]
                else:
                    for row_i in range(k):
                        d_val = row_i + val_offset
                        sidx = row_i * k + l_col
                        if mag_lo <= d_val <= mag_hi:
                            if sec[sidx] != SAFE:
                                cands_m.append(d_val)
                                dmask |= 1 << row_i
                        elif not caret:
                            if sec[sidx] == MINE:
                                return False
                            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                if not cands_m:
                    return False
                if caret and l_col >= 0:
                    by_letter.setdefault(l_col, []).append(dmask)

                if cdir == "V":
                    diff_lo, diff_hi = cands_m[0], cands_m[-1]
                elif cdir == "H":
                    diff_lo, diff_hi = -cands_m[-1], -cands_m[0]
                else:
                    diff_lo = diff_hi = 0

                v_lo = max(mn_v, mn_h + diff_lo)
                v_hi = min(mx_v, mx_h + diff_hi)
                h_lo = max(mn_h, mn_v - diff_hi)
                h_hi = min(mx_h, mx_v - diff_lo)
                if v_lo > v_hi or h_lo > h_hi:
                    return False
                for ray, lo, hi in (
                    (rays[0], max(mn_u, v_lo - mx_d), min(mx_u, v_hi - mn_d)),
                    (rays[1], max(mn_d, v_lo - mx_u), min(mx_d, v_hi - mn_u)),
                    (rays[2], max(mn_l, h_lo - mx_r), min(mx_l, h_hi - mn_r)),
                    (rays[3], max(mn_r, h_lo - mx_l), min(mx_r, h_hi - mn_l)),
                ):
                    if not _apply_ray_bounds(state, ray, lo, hi):
                        return False

        if caret:
            for l_col, masks in by_letter.items():
                if not propagate_2hitting_set_col(state, k, l_col, masks):
                    return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.k
        val_offset = self.val_offset
        if self.caret:
            if not check_biregular2_complete(state, k):
                return False
        else:
            if not check_bijection_complete(state, k):
                return False
        vals = state.vals
        sec = state.sec_vals
        is_prime = self.mv1_rule == RuleId.E_PRIME
        for rays, l_col, fixed_t, cdir in self.entries:
            if not is_prime:
                actual = 1 + sum(_ray_sight(vals, ray) for ray in rays)
            else:
                v = _ray_sight(vals, rays[0]) + _ray_sight(vals, rays[1])
                h = _ray_sight(vals, rays[2]) + _ray_sight(vals, rays[3])
                if cdir == "V":
                    if v <= h:
                        return False
                    actual = v - h
                elif cdir == "H":
                    if h <= v:
                        return False
                    actual = h - v
                else:
                    if v != h:
                        return False
                    actual = 0
            if l_col < 0:
                if actual not in fixed_t:
                    return False
            else:
                row_i = actual - val_offset
                if not (0 <= row_i < k) or sec[row_i * k + l_col] != MINE:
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
        vals = state.vals
        best_slack = 1000
        best_cands: list[int] = []
        for rays, _l_col, _ft, _cdir in self.entries:
            bounds = [_ray_bounds(vals, ray) for ray in rays]
            front: list[int] = []
            slack = 0
            for ray, (mn_d, mx_d) in zip(rays, bounds):
                slack += mx_d - mn_d
                if mn_d < mx_d and mn_d < len(ray) and vals[ray[mn_d]] == UNKNOWN:
                    front.append(ray[mn_d])
            if front and slack < best_slack:
                best_slack = slack
                best_cands = front
        self._last_branch_slack = max(0, best_slack) if best_cands else 0
        return best_cands

    def branch_priority_score(self, state: SolverState, unks: list[int]) -> int:
        return len(unks) + self.branch_priority_penalty + self._last_branch_slack


class LiarMV1EyesightConstraint(RuleConstraint):
    """Combined `[2L]`/`[2L']` + MV1 `[1E]` Eyesight or `[1E']` Eyesight'."""

    is_clue_rule = True
    branch_priority_penalty = 5

    def __init__(
        self,
        game_state: GameState,
        mv1_rule: RuleId,
        *,
        liar_prime: bool = False,
    ) -> None:
        if mv1_rule not in (RuleId.E, RuleId.E_PRIME):
            raise UnsatisfiableBoardError(
                f"LiarMV1EyesightConstraint does not support [{mv1_rule.value}]"
            )
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar+Eyesight constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.liar_prime = liar_prime
        self.rule_id = RuleId.R2L_PRIME if liar_prime else RuleId.R2L
        self.mv1_rule = mv1_rule
        self.k = board.rows
        self._last_branch_slack = 0

        # Each entry: (idx, rays, target_int)
        # For E: target_int = clue_value - 1 (sum of 4 rays)
        # For E': target_int = signed (V - H)
        self.entries: list[
            tuple[int, tuple[list[int], list[int], list[int], list[int]], int]
        ] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None:
                    raise UnsatisfiableBoardError(
                        f"[{self.rule_id.value}][1{mv1_rule.value}] clue at ({r}, {c}) missing clue_value"
                    )
                idx = r * self.k + c
                if mv1_rule == RuleId.E:
                    t_int = cell.clue_value - 1
                else:
                    if cell.clue_dir == "V":
                        t_int = cell.clue_value
                    elif cell.clue_dir == "H":
                        t_int = -cell.clue_value
                    else:
                        t_int = 0
                self.entries.append((idx, _build_rays(self.k, self.k, idx), t_int))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)
        self._clue_indices = [idx for idx, *_rest in self.entries]

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        sec = state.sec_vals
        prev_mark = state.mark()
        if not propagate_liar_exclusivity_and_slots(state, k, target="sec"):
            return False
        if state.mark() > prev_mark:
            return True

        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        vals = state.vals
        is_prime = self.mv1_rule == RuleId.E_PRIME

        for idx, rays, target in self.entries:
            sv = sec[idx]
            if not is_prime:
                m0 = _ray_achievable_mask(vals, rays[0])
                m1 = _ray_achievable_mask(vals, rays[1])
                m2 = _ray_achievable_mask(vals, rays[2])
                m3 = _ray_achievable_mask(vals, rays[3])
                m01 = _convolve_mask(m0, m1)
                m23 = _convolve_mask(m2, m3)
                total_m = _convolve_mask(m01, m23)
                t_mask = (1 << target) if (target >= 0 and ((total_m >> target) & 1)) else 0
                l_mask = 0
                for t in (target - 1, target + 1):
                    if t >= 0 and ((total_m >> t) & 1):
                        l_mask |= 1 << t

                if sv == truth_val:
                    if not t_mask:
                        return False
                    allowed_sum = t_mask
                elif sv == liar_val:
                    if not l_mask:
                        return False
                    allowed_sum = l_mask
                else:
                    if not t_mask and not l_mask:
                        return False
                    if not t_mask:
                        if not state.assign_sec(idx, liar_val):
                            return False
                        return True
                    if not l_mask:
                        if not state.assign_sec(idx, truth_val):
                            return False
                        return True
                    allowed_sum = t_mask | l_mask

                if not _propagate_four_ray_sum(
                    state, rays, (m0, m1, m2, m3), m01, m23, allowed_sum
                ):
                    return False
            else:
                bounds = [_ray_bounds(vals, ray) for ray in rays]
                (mn_u, mx_u), (mn_d, mx_d), (mn_l, mx_l), (mn_r, mx_r) = bounds
                mn_v, mx_v = mn_u + mn_d, mx_u + mx_d
                mn_h, mx_h = mn_l + mn_r, mx_l + mx_r
                diff_min = mn_v - mx_h
                diff_max = mx_v - mn_h
                t_ok = diff_min <= target <= diff_max
                l_cands = [d for d in (target - 1, target + 1) if diff_min <= d <= diff_max]
                l_ok = bool(l_cands)

                if sv == truth_val:
                    if not t_ok:
                        return False
                    d_lo = d_hi = target
                elif sv == liar_val:
                    if not l_ok:
                        return False
                    d_lo, d_hi = l_cands[0], l_cands[-1]
                else:
                    if not t_ok and not l_ok:
                        return False
                    if not t_ok:
                        if not state.assign_sec(idx, liar_val):
                            return False
                        return True
                    if not l_ok:
                        if not state.assign_sec(idx, truth_val):
                            return False
                        return True
                    d_lo = min(target, l_cands[0])
                    d_hi = max(target, l_cands[-1])

                v_lo = max(mn_v, mn_h + d_lo)
                v_hi = min(mx_v, mx_h + d_hi)
                h_lo = max(mn_h, mn_v - d_hi)
                h_hi = min(mx_h, mx_v - d_lo)
                if v_lo > v_hi or h_lo > h_hi:
                    return False
                for ray, lo, hi in (
                    (rays[0], max(mn_u, v_lo - mx_d), min(mx_u, v_hi - mn_d)),
                    (rays[1], max(mn_d, v_lo - mx_u), min(mx_d, v_hi - mn_u)),
                    (rays[2], max(mn_l, h_lo - mx_r), min(mx_l, h_hi - mn_r)),
                    (rays[3], max(mn_r, h_lo - mx_l), min(mx_r, h_hi - mn_l)),
                ):
                    if not _apply_ray_bounds(state, ray, lo, hi):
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
        is_prime = self.mv1_rule == RuleId.E_PRIME
        for idx, rays, target in self.entries:
            if not is_prime:
                actual = sum(_ray_sight(vals, ray) for ray in rays)
            else:
                v = _ray_sight(vals, rays[0]) + _ray_sight(vals, rays[1])
                h = _ray_sight(vals, rays[2]) + _ray_sight(vals, rays[3])
                actual = v - h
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
        best_slack = 1000
        best_cands: list[int] = []
        for _idx, rays, _target in self.entries:
            bounds = [_ray_bounds(vals, ray) for ray in rays]
            front: list[int] = []
            slack = 0
            for ray, (mn_d, mx_d) in zip(rays, bounds):
                slack += mx_d - mn_d
                if mn_d < mx_d and mn_d < len(ray) and vals[ray[mn_d]] == UNKNOWN:
                    front.append(ray[mn_d])
            if front and slack < best_slack:
                best_slack = slack
                best_cands = front
        self._last_branch_slack = max(0, best_slack) if best_cands else 0
        return best_cands

    def branch_priority_score(self, state: SolverState, unks: list[int]) -> int:
        return len(unks) + self.branch_priority_penalty + self._last_branch_slack
