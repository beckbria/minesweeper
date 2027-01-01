"""Combined Encrypted + Liar constraint (`[2E]`/`[2E^]` + `[2L]`/`[2L']`, composable with `[2D]`, `[2D']`, `[2M]`).

Supports both:
- 3-grid `[&&]` layouts (`secondary` = `[2E]`/`[2E^]` cipher matrix, `tertiary` = `[2L]`/`[2L']` liar matrix)
- 2-grid shared layouts (`[2E][2L]`/`[2E][2L']` without `[&&]`, where the single `k x k` `secondary` matrix
  simultaneously encodes letter-to-digit assignments `(d, l_col)` AND primary liar/non-liar coordinates `(r, c)`).
"""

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
    check_biregular2_complete,
    check_tert_bijection_complete,
    choose_bijection_branch,
    choose_biregular2_branch,
    choose_liar_clue_branch,
    propagate_2hitting_set_col,
    propagate_bijection,
    propagate_biregular2,
    propagate_liar_exclusivity_and_slots,
)
from mv_solver.solver.rules.encrypted_2e import _clue_scope, _matching_counts
from mv_solver.solver.rules.mv1_connectivity import _assign_mask


def encrypted_liar_uses_shared_secondary(
    game_state: GameState,
    rules: set[RuleId] | list[RuleId] | None = None,
) -> bool:
    """Return True when `[2E]` and `[2L]`/`[2L']` share a single `k x k` secondary tracking board.

    In Minesweeper Variants 2, `[2E][2L]` without `[&&]` displays a single `k x k` secondary grid
    whose locked cells `'O'` at `(r, c)` simultaneously specify both:
    - `[2E]` cipher assignment: letter `chr('A' + c)` equals digit `r`, AND
    - `[2L]`/`[2L']` position: primary cell `(r, c)` is the unique liar (or non-liar) in row `r` and column `c`.

    Returns False for 3-grid `[&&]` layouts (`tertiary_board is not None` or `[&&]` puzzle tag),
    for 2-to-2 `[2E^]` (incompatible with 1-to-1 `[2L]`), for `[2I]`, or when board/cipher dimensions
    do not match `k x k`.
    """
    rset = set(rules) if rules is not None else set(game_state.hud.rules)
    if RuleId.R2E not in rset:
        return False
    if RuleId.R2L not in rset and RuleId.R2L_PRIME not in rset:
        return False
    if RuleId.R2E_CARET in rset or RuleId.R2I in rset:
        return False
    if game_state.tertiary_board is not None:
        return False
    if game_state.hud.puzzle_id and "[&&]" in game_state.hud.puzzle_id:
        return False
    board = game_state.board
    if board is None or board.rows != board.cols:
        return False
    sec = game_state.secondary_board
    if sec is not None:
        return sec.rows == board.rows and sec.cols == board.cols
    k_e = 3 if RuleId.R2M in rset else (5 if RuleId.R2X in rset else board.rows)
    return k_e == board.rows


class EncryptedLiar2E2LConstraint(RuleConstraint):
    """Unified constraint coupling primary mines, cipher matrix, and liar matrix (2-grid shared or 3-grid)."""

    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        caret: bool = False,
        liar_prime: bool = False,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        use_modulo: bool = False,
        shared_secondary: bool = False,
        shape_rule: RuleId | None = None,
    ) -> None:
        self.rule_id = RuleId.R2E_CARET if caret else RuleId.R2E
        self.caret = caret
        self.liar_prime = liar_prime
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        self.shared_secondary = shared_secondary
        self.shape_rule = shape_rule
        if use_modulo:
            self.branch_priority_penalty = 3

        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+Liar [2EL&] constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square primary board, got {board.rows}x{board.cols}"
            )
        self.k_l = board.rows

        if shared_secondary:
            if caret:
                raise UnsatisfiableBoardError(
                    "Shared secondary Encrypted+Liar is incompatible with 2-to-2 [2E^]"
                )
            sec = game_state.secondary_board
            if sec is not None and (sec.rows != self.k_l or sec.cols != self.k_l):
                raise UnsatisfiableBoardError(
                    f"Shared [2E][2L] secondary board must be {self.k_l}x{self.k_l}, got {sec.rows}x{sec.cols}"
                )
            self.k_e = self.k_l
        else:
            sec = game_state.secondary_board
            if sec is not None:
                if sec.rows != sec.cols or (caret and sec.cols < 2):
                    raise UnsatisfiableBoardError(
                        f"Encrypted secondary board must be square, got {sec.rows}x{sec.cols}"
                    )
                self.k_e = sec.cols
            else:
                self.k_e = 3 if use_modulo else board.rows

            tert = game_state.tertiary_board
            if tert is not None and (tert.rows != self.k_l or tert.cols != self.k_l):
                raise UnsatisfiableBoardError(
                    f"Liar tertiary board must be {self.k_l}x{self.k_l}, got {tert.rows}x{tert.cols}"
                )

        # Each clue: (idx, l_col, fixed_digits_tuple, scope, scope_mask)
        self.clues: list[tuple[int, int, tuple[int, ...], list[int], int]] = []
        self.locked_hints: list[tuple[int, int]] = []
        present: set[int] = set()
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        max_num = 3 if use_modulo else 8

        for r in range(self.k_l):
            for c in range(self.k_l):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * self.k_l + c
                scope = _clue_scope(
                    self.k_l, self.k_l, r, c, use_deviation, use_deviation_prime, shape_rule=shape_rule
                )
                smask = sum(1 << nb for nb in scope)
                if cell.clue_options is not None:
                    digits: list[int] = []
                    letters: list[int] = []
                    for tok in cell.clue_options:
                        if tok.isdigit():
                            dv = int(tok)
                            if not (0 <= dv <= max_num):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted+Liar pipe digit {dv} at ({r}, {c}) out of range"
                                )
                            digits.append(dv)
                        elif len(tok) == 1 and tok.isalpha():
                            li = ord(tok.upper()) - ord("A")
                            if not (0 <= li < self.k_e):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted+Liar pipe letter {tok!r} at ({r}, {c}) out of range for k={self.k_e}"
                                )
                            letters.append(li)
                        else:
                            raise UnsatisfiableBoardError(
                                f"Encrypted+Liar pipe token {tok!r} at ({r}, {c}) invalid"
                            )
                    if not letters and digits:
                        self.clues.append((idx, -1, tuple(sorted(set(digits))), scope, smask))
                    elif len(letters) == 1:
                        li = letters[0]
                        for dv in digits:
                            if not (0 <= dv < self.k_e):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted+Liar locked digit {dv} at ({r}, {c}) out of range for k={self.k_e}"
                                )
                            self.locked_hints.append((dv, li))
                        self.clues.append((idx, li, (), scope, smask))
                        present.add(li)
                    else:
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Liar pipe clue {cell.clue_options!r} at ({r}, {c}) unsupported"
                        )
                elif cell.clue_letter:
                    if len(cell.clue_letter) != 1:
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Liar clue at ({r}, {c}) invalid letter (raw_text={cell.raw_text!r})"
                        )
                    li = ord(cell.clue_letter.upper()) - ord("A")
                    if not (0 <= li < self.k_e):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Liar letter {cell.clue_letter!r} at ({r}, {c}) out of range for k={self.k_e}"
                        )
                    self.clues.append((idx, li, (), scope, smask))
                    present.add(li)
                elif cell.clue_value is not None:
                    if not (0 <= cell.clue_value <= max_num):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Liar numeric clue {cell.clue_value} at ({r}, {c}) out of range"
                        )
                    self.clues.append((idx, -1, (cell.clue_value,), scope, smask))
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Liar clue at ({r}, {c}) missing clue_letter/clue_value (raw_text={cell.raw_text!r})"
                    )
                clue_rows.add(r)
                clue_cols.add(c)

        self.present_letters: list[int] = sorted(present)
        self.clue_rows: list[int] = sorted(clue_rows)
        self.clue_cols: list[int] = sorted(clue_cols)
        self._clue_indices: list[int] = [idx for idx, *_rest in self.clues]
        self._overlap_pairs: list[tuple[int, int]] = []
        if not use_modulo:
            m_cl = len(self.clues)
            for i in range(m_cl):
                mi = self.clues[i][4]
                for j in range(i + 1, m_cl):
                    if mi & self.clues[j][4]:
                        self._overlap_pairs.append((i, j))

    def propagate(self, state: SolverState) -> bool:
        k_e = self.k_e
        k_l = self.k_l
        sec = state.sec_vals
        shared = self.shared_secondary
        liar_vals = sec if shared else state.tert_vals
        assign_liar = state.assign_sec if shared else state.assign_tert

        # 1-2. Liar exclusivity/bijection/safe-slots + cipher matrix
        prev_mark = state.mark()
        if shared:
            if not propagate_liar_exclusivity_and_slots(state, k_l, target="sec"):
                return False
            for d_lock, l_col in self.locked_hints:
                sidx = d_lock * k_e + l_col
                if sec[sidx] == SAFE:
                    return False
                if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, MINE):
                    return False
        else:
            if not propagate_liar_exclusivity_and_slots(state, k_l, target="tert"):
                return False
            for d_lock, l_col in self.locked_hints:
                sidx = d_lock * k_e + l_col
                if sec[sidx] == SAFE:
                    return False
                if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, MINE):
                    return False
            if self.caret:
                if not propagate_biregular2(state, k_e):
                    return False
            else:
                if not propagate_bijection(state, k_e):
                    return False
        if state.mark() > prev_mark:
            return True

        # 3. Coupled clue propagation (2-grid shared or 3-grid)
        truth_tval = MINE if self.liar_prime else SAFE
        liar_tval = SAFE if self.liar_prime else MINE
        use_modulo = self.use_modulo
        caret = self.caret

        by_letter_masks: dict[int, list[int]] = {}
        u_masks: list[int] = []
        lo_rems: list[int] = []
        hi_rems: list[int] = []
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        mark_before = state.mark()

        for idx, l_col, fixed_digits, scope, smask in self.clues:
            deg = len(scope)
            m = (smask & mm).bit_count()
            u_m = smask & um
            u = u_m.bit_count()
            max_domain = 2 if use_modulo else deg

            dom_d = (
                list(fixed_digits)
                if l_col < 0
                else [d for d in range(k_e) if sec[d * k_e + l_col] != SAFE]
            )
            if not dom_d:
                return False

            tv = liar_vals[idx]
            allow_truth = tv != liar_tval
            allow_liar = tv != truth_tval
            cr, cc = divmod(idx, k_l)

            can_be_truth = False
            can_be_liar = False
            feas_d_mask = 0
            lo_c = 100
            hi_c = -1

            for d in dom_d:
                if shared and l_col >= 0:
                    # On a shared 2-grid [2E][2L]/[2E][2L'] board, locking sec[d, l_col] = O
                    # simultaneously sets sec[cr, cc]:
                    # - same cell (d == cr and l_col == cc) => sec[idx] MUST be MINE
                    # - same row or same col (d == cr xor l_col == cc) => sec[idx] MUST be SAFE
                    # - disjoint row and col => sec[idx] stays governed by current tv
                    if d == cr and l_col == cc:
                        if tv == SAFE:
                            continue
                        d_allow_truth = truth_tval == MINE
                        d_allow_liar = liar_tval == MINE
                    elif d == cr or l_col == cc:
                        if tv == MINE:
                            continue
                        d_allow_truth = truth_tval == SAFE
                        d_allow_liar = liar_tval == SAFE
                    else:
                        d_allow_truth = allow_truth
                        d_allow_liar = allow_liar
                else:
                    d_allow_truth = allow_truth
                    d_allow_liar = allow_liar

                d_ok = False
                if not use_modulo:
                    hi_m = m + u
                    if d_allow_truth and m <= d <= hi_m:
                        can_be_truth = True
                        d_ok = True
                        if d < lo_c:
                            lo_c = d
                        if d > hi_c:
                            hi_c = d
                    if d_allow_liar:
                        t_lo = d - 1
                        if t_lo >= 0 and m <= t_lo <= hi_m:
                            can_be_liar = True
                            d_ok = True
                            if t_lo < lo_c:
                                lo_c = t_lo
                            if t_lo > hi_c:
                                hi_c = t_lo
                        t_hi = d + 1
                        if t_hi <= max_domain and m <= t_hi <= hi_m:
                            can_be_liar = True
                            d_ok = True
                            if t_hi < lo_c:
                                lo_c = t_hi
                            if t_hi > hi_c:
                                hi_c = t_hi
                else:
                    if d_allow_truth:
                        t_cnts = _matching_counts(m, u, d, True)
                        if t_cnts:
                            can_be_truth = True
                            d_ok = True
                            if t_cnts[0] < lo_c:
                                lo_c = t_cnts[0]
                            if t_cnts[-1] > hi_c:
                                hi_c = t_cnts[-1]
                    if d_allow_liar:
                        for tc in (d - 1, d + 1):
                            if 0 <= tc <= max_domain:
                                l_cnts = _matching_counts(m, u, tc, True)
                                if l_cnts:
                                    can_be_liar = True
                                    d_ok = True
                                    if l_cnts[0] < lo_c:
                                        lo_c = l_cnts[0]
                                    if l_cnts[-1] > hi_c:
                                        hi_c = l_cnts[-1]
                if d_ok:
                    feas_d_mask |= 1 << d

            if feas_d_mask == 0 or hi_c < 0:
                return False

            if tv == UNKNOWN:
                if not can_be_truth:
                    if not assign_liar(idx, liar_tval):
                        return False
                    return True
                if not can_be_liar:
                    if not assign_liar(idx, truth_tval):
                        return False
                    return True

            if l_col >= 0:
                if not caret:
                    for d in dom_d:
                        if not (feas_d_mask & (1 << d)):
                            sidx = d * k_e + l_col
                            if sec[sidx] == MINE:
                                return False
                            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                else:
                    by_letter_masks.setdefault(l_col, []).append(feas_d_mask)

            if m > hi_c or m + u < lo_c:
                return False
            if u > 0:
                if m == hi_c:
                    if not _assign_mask(state, u_m, SAFE):
                        return False
                    u_m = 0
                    u = 0
                elif m + u == lo_c:
                    if not _assign_mask(state, u_m, MINE):
                        return False
                    m += u
                    u_m = 0
                    u = 0

            if not use_modulo:
                u_masks.append(u_m)
                lo_rems.append(max(0, lo_c - m))
                hi_rems.append(min(u, hi_c - m))

        if caret and by_letter_masks:
            for l_col, masks in by_letter_masks.items():
                if not propagate_2hitting_set_col(state, k_e, l_col, masks):
                    return False

        if state.mark() > mark_before:
            return True

        # 4. Pairwise subset/difference bounds across overlapping clues (non-modulo)
        if not use_modulo:
            for i, j in self._overlap_pairs:
                mi = u_masks[i]
                mj = u_masks[j]
                if (mi & mj) == 0:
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
                    if diff_ij and not _assign_mask(state, diff_ij, MINE):
                        return False
                    if diff_ji and not _assign_mask(state, diff_ji, SAFE):
                        return False
                elif lo_j - hi_i == c_ji:
                    if diff_ji and not _assign_mask(state, diff_ji, MINE):
                        return False
                    if diff_ij and not _assign_mask(state, diff_ij, SAFE):
                        return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        k_e = self.k_e
        k_l = self.k_l
        shared = self.shared_secondary
        if self.caret:
            if not check_biregular2_complete(state, k_e):
                return False
        else:
            if not check_bijection_complete(state, k_e):
                return False
        if not shared and not check_tert_bijection_complete(state, k_l):
            return False

        vals = state.vals
        sec = state.sec_vals
        liar_vals = sec if shared else state.tert_vals
        for i in range(state.n):
            if vals[i] == MINE and liar_vals[i] == MINE:
                return False

        truth_tval = MINE if self.liar_prime else SAFE
        use_modulo = self.use_modulo
        for idx, l_col, fixed_digits, scope, _smask in self.clues:
            actual = sum(1 for nb in scope if vals[nb] == MINE)
            if use_modulo:
                actual %= 3
            is_truth = liar_vals[idx] == truth_tval
            if l_col < 0:
                d_cands = list(fixed_digits)
            else:
                d_cands = [d for d in range(k_e) if sec[d * k_e + l_col] == MINE]
            if is_truth:
                if actual not in d_cands:
                    return False
            else:
                if not any(abs(actual - d) == 1 for d in d_cands):
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        if self.caret:
            return choose_biregular2_branch(
                state,
                self.k_e,
                priority_cols=self.present_letters,
                priority_only=state.unknown_count > 0,
            )
        c_let = choose_bijection_branch(
            state,
            self.k_e,
            priority_cols=self.present_letters,
            priority_only=state.unknown_count > 0,
        )
        if not self.shared_secondary:
            return c_let
        c_liar = choose_liar_clue_branch(
            state,
            self.k_l,
            self._clue_indices,
            priority_cols=self.clue_cols,
            priority_rows=self.clue_rows,
            target="sec",
        )
        if not c_let:
            return c_liar
        if not c_liar:
            return c_let
        return c_let if len(c_let) <= len(c_liar) else c_liar

    def priority_tert_branch_candidates(self, state: SolverState) -> list[int]:
        if self.shared_secondary:
            return []
        return choose_liar_clue_branch(
            state,
            self.k_l,
            self._clue_indices,
            priority_cols=self.clue_cols,
            priority_rows=self.clue_rows,
            target="tert",
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        sec = state.sec_vals
        liar_vals = sec if self.shared_secondary else state.tert_vals
        k_e = self.k_e
        best_score = 10_000
        best_unks: list[int] = []
        for idx, l_col, _fixed_d, scope, _smask in self.clues:
            unks = [nb for nb in scope if vals[nb] == UNKNOWN]
            if not unks:
                continue
            allowed = 1 if l_col < 0 else sum(1 for d in range(k_e) if sec[d * k_e + l_col] != SAFE)
            liar_pen = 0 if liar_vals[idx] != UNKNOWN else 5
            score = allowed * 10 + liar_pen + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks
