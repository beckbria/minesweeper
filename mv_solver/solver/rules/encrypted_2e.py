"""Rule [2E] Encrypted: letter clues map bijectively to numeric counts (composable with [2D], [2M])."""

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
    choose_bijection_branch,
    choose_biregular2_branch,
    propagate_2hitting_set_col,
    propagate_bijection,
    propagate_biregular2,
)
from mv_solver.solver.rules.mv1_neighborhood_clues import _mv1_scope


def _clue_scope(
    rows: int,
    cols: int,
    r: int,
    c: int,
    use_deviation: bool = False,
    use_deviation_prime: bool = False,
    shape_rule: RuleId | None = None,
) -> list[int]:
    if shape_rule is not None:
        return _mv1_scope(rows, cols, r * cols + c, shape_rule)
    if use_deviation:
        cr = r - 1
        return [
            rr * cols + cc
            for rr in range(cr - 1, cr + 2)
            for cc in range(c - 1, c + 2)
            if 0 <= rr < rows and 0 <= cc < cols
        ]
    if use_deviation_prime:
        return [
            rr * cols + cc
            for rr in (r - 1, r)
            for cc in range(c - 1, c + 2)
            if (rr != r or cc != c) and 0 <= rr < rows and 0 <= cc < cols
        ]
    return [
        rr * cols + cc
        for rr in range(r - 1, r + 2)
        for cc in range(c - 1, c + 2)
        if (rr != r or cc != c) and 0 <= rr < rows and 0 <= cc < cols
    ]


def _matching_counts(m: int, u: int, target: int, use_modulo: bool) -> list[int]:
    if use_modulo:
        if target not in (0, 1, 2):
            return []
        return [t for t in range(m, m + u + 1) if t % 3 == target]
    if m <= target <= m + u:
        return [target]
    return []


class Encrypted2EConstraint(RuleConstraint):
    """Enforces a bijection between letters A.. and digits 0..k-1 on the k x k secondary board."""

    rule_id = RuleId.R2E
    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        use_modulo: bool = False,
        use_cell_rules: bool = False,
        shape_rule: RuleId | None = None,
    ) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted [2E] constraint")
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        self.use_cell_rules = use_cell_rules
        self.shape_rule = shape_rule
        if use_modulo:
            self.branch_priority_penalty = 3
        sec = game_state.secondary_board
        if sec is not None:
            if sec.rows != sec.cols:
                raise UnsatisfiableBoardError(
                    f"Encrypted [2E] secondary board must be square, got {sec.rows}x{sec.cols}"
                )
            self.k = sec.cols
        else:
            self.k = 3 if use_modulo else board.rows

        self.clues: list[tuple[int, int, list[int]]] = []
        self.numeric_clues: list[tuple[int, int, list[int]]] = []
        self._linear_clues: list[tuple[int, int, int]] = []
        present: set[int] = set()
        rows, cols = board.rows, board.cols
        max_num = 2 if use_modulo else 8
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * cols + c
                if use_cell_rules:
                    eff = cell.effective_cell_rules
                    c_shape = next(
                        (sr for sr in (RuleId.K, RuleId.X, RuleId.X_PRIME) if sr in eff),
                        None,
                    )
                    scope = _clue_scope(
                        rows,
                        cols,
                        r,
                        c,
                        RuleId.R2D in eff,
                        RuleId.R2D_PRIME in eff,
                        shape_rule=c_shape,
                    )
                else:
                    scope = _clue_scope(
                        rows, cols, r, c, use_deviation, use_deviation_prime, shape_rule=shape_rule
                    )
                if cell.clue_letter:
                    if len(cell.clue_letter) != 1:
                        raise UnsatisfiableBoardError(
                            f"Encrypted [2E] clue at ({r}, {c}) missing clue_letter/clue_value (raw_text={cell.raw_text!r})"
                        )
                    li = ord(cell.clue_letter.upper()) - ord("A")
                    if not (0 <= li < self.k):
                        raise UnsatisfiableBoardError(
                            f"Encrypted [2E] letter {cell.clue_letter!r} at ({r}, {c}) out of range for k={self.k}"
                        )
                    self.clues.append((idx, li, scope))
                    present.add(li)
                    if not use_modulo:
                        self._linear_clues.append((sum(1 << nb for nb in scope), li, -1))
                elif cell.clue_value is not None:
                    if not (0 <= cell.clue_value <= max_num):
                        raise UnsatisfiableBoardError(
                            f"Encrypted [2E] numeric clue {cell.clue_value} at ({r}, {c}) out of range"
                        )
                    self.numeric_clues.append((idx, cell.clue_value, scope))
                    if not use_modulo:
                        self._linear_clues.append(
                            (sum(1 << nb for nb in scope), -1, cell.clue_value)
                        )
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted [2E] clue at ({r}, {c}) missing clue_letter/clue_value (raw_text={cell.raw_text!r})"
                    )
        self.present_letters: list[int] = sorted(present)
        self._overlap_pairs: list[tuple[int, int]] = []
        if not use_modulo:
            m_lc = len(self._linear_clues)
            for i in range(m_lc):
                mi = self._linear_clues[i][0]
                for j in range(i + 1, m_lc):
                    if mi & self._linear_clues[j][0]:
                        self._overlap_pairs.append((i, j))

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        prev_mark = state.mark()
        if not propagate_bijection(state, k):
            return False
        if state.mark() > prev_mark:
            return True

        vals = state.vals
        sec = state.sec_vals
        use_modulo = self.use_modulo

        if not use_modulo:
            mm = state.mine_mask
            um = state.all_mask ^ mm ^ state.safe_mask
            mark_before = state.mark()
            lclues = self._linear_clues
            u_masks: list[int] = []
            mines_arr: list[int] = []
            lo_rems: list[int] = []
            hi_rems: list[int] = []

            # Pass 1: single-clue bitmask propagation
            for scope_m, l_col, target_fix in lclues:
                m = (scope_m & mm).bit_count()
                u_m = scope_m & um
                u = u_m.bit_count()

                if l_col < 0:
                    target = target_fix
                    if m > target or m + u < target:
                        return False
                    if u > 0:
                        if m == target:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, SAFE):
                                    return False
                                bits ^= lsb
                            u_m = 0
                            u = 0
                        elif m + u == target:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, MINE):
                                    return False
                                bits ^= lsb
                            m += u
                            u_m = 0
                            u = 0
                    lo_r = target - m
                    hi_r = lo_r
                else:
                    hi_c = m + u
                    lo_d = k
                    hi_d = -1
                    for d in range(k):
                        sidx = d * k + l_col
                        if m <= d <= hi_c:
                            if sec[sidx] != SAFE:
                                if d < lo_d:
                                    lo_d = d
                                hi_d = d
                        else:
                            sv = sec[sidx]
                            if sv == MINE:
                                return False
                            if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                    if hi_d < 0:
                        return False
                    lo_r = lo_d - m
                    hi_r = hi_d - m
                    if u > 0:
                        if hi_r == 0:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, SAFE):
                                    return False
                                bits ^= lsb
                            u_m = 0
                            u = 0
                        elif lo_r == u:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, MINE):
                                    return False
                                bits ^= lsb
                            m += u
                            lo_r = 0
                            hi_r = 0
                            u_m = 0
                            u = 0

                u_masks.append(u_m)
                mines_arr.append(m)
                lo_rems.append(lo_r)
                hi_rems.append(hi_r)

            if state.mark() > mark_before:
                return True

            # Pass 2: pairwise subset/difference propagation across overlapping clues
            for i, j in self._overlap_pairs:
                mi = u_masks[i]
                mj = u_masks[j]
                if (mi & mj) == 0:
                    continue
                diff_ij = mi & ~mj
                diff_ji = mj & ~mi
                c_ij = diff_ij.bit_count()
                c_ji = diff_ji.bit_count()
                li = lclues[i][1]
                lj = lclues[j][1]
                m_i = mines_arr[i]
                m_j = mines_arr[j]

                if li >= 0 and li == lj:
                    delta = m_j - m_i
                    if delta > c_ij or -delta > c_ji:
                        return False
                    if delta == c_ij:
                        bits = diff_ij
                        while bits:
                            lsb = bits & -bits
                            if not state.assign(lsb.bit_length() - 1, MINE):
                                return False
                            bits ^= lsb
                        bits = diff_ji
                        while bits:
                            lsb = bits & -bits
                            if not state.assign(lsb.bit_length() - 1, SAFE):
                                return False
                            bits ^= lsb
                        if state.mark() > mark_before:
                            return True
                    elif -delta == c_ji:
                        bits = diff_ji
                        while bits:
                            lsb = bits & -bits
                            if not state.assign(lsb.bit_length() - 1, MINE):
                                return False
                            bits ^= lsb
                        bits = diff_ij
                        while bits:
                            lsb = bits & -bits
                            if not state.assign(lsb.bit_length() - 1, SAFE):
                                return False
                            bits ^= lsb
                        if state.mark() > mark_before:
                            return True
                    continue

                lo_i = lo_rems[i]
                hi_i = hi_rems[i]
                lo_j = lo_rems[j]
                hi_j = hi_rems[j]
                if lo_i - hi_j > c_ij or lo_j - hi_i > c_ji:
                    return False

                if li >= 0:
                    min_di = m_i + lo_j - c_ji
                    max_di = m_i + hi_j + c_ij
                    for d in range(k):
                        if d < min_di or d > max_di:
                            sidx = d * k + li
                            sv = sec[sidx]
                            if sv == MINE:
                                return False
                            if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                if lj >= 0:
                    min_dj = m_j + lo_i - c_ij
                    max_dj = m_j + hi_i + c_ji
                    for d in range(k):
                        if d < min_dj or d > max_dj:
                            sidx = d * k + lj
                            sv = sec[sidx]
                            if sv == MINE:
                                return False
                            if sv == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False

                if lo_i - hi_j == c_ij:
                    bits = diff_ij
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, MINE):
                            return False
                        bits ^= lsb
                    bits = diff_ji
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        bits ^= lsb
                elif lo_j - hi_i == c_ji:
                    bits = diff_ji
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, MINE):
                            return False
                        bits ^= lsb
                    bits = diff_ij
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        bits ^= lsb

                if state.mark() > mark_before:
                    return True

            return True

        for _idx, target, scope in self.numeric_clues:
            m = 0
            u = 0
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1
            valid = _matching_counts(m, u, target, use_modulo)
            if not valid:
                return False
            if u > 0:
                lo, hi = valid[0], valid[-1]
                if m == hi:
                    for nb in scope:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif m + u == lo:
                    for nb in scope:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False

        for _idx, l_col, scope in self.clues:
            m = 0
            u = 0
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1

            # Prune impossible digit assignments for letter l_col
            allowed_counts: set[int] = set()
            has_allowed_digit = False
            for d in range(k):
                sidx = d * k + l_col
                counts_d = _matching_counts(m, u, d, use_modulo)
                if not counts_d:
                    if sec[sidx] == MINE:
                        return False
                    if sec[sidx] == UNKNOWN:
                        if not state.assign_sec(sidx, SAFE):
                            return False
                elif sec[sidx] != SAFE:
                    has_allowed_digit = True
                    allowed_counts.update(counts_d)

            if not has_allowed_digit or not allowed_counts:
                return False
            lo_c = min(allowed_counts)
            hi_c = max(allowed_counts)
            if m > hi_c or m + u < lo_c:
                return False
            if u == 0:
                if m not in allowed_counts:
                    return False
                continue
            if m == hi_c:
                for nb in scope:
                    if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                        return False
            elif m + u == lo_c:
                for nb in scope:
                    if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                        return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.k
        if not check_bijection_complete(state, k):
            return False
        sec = state.sec_vals
        letter_to_digit = [-1] * k
        for d in range(k):
            base = d * k
            for l_col in range(k):
                if sec[base + l_col] == MINE:
                    letter_to_digit[l_col] = d
        vals = state.vals
        use_modulo = self.use_modulo
        for _idx, target, scope in self.numeric_clues:
            actual = sum(1 for nb in scope if vals[nb] == MINE)
            if use_modulo:
                actual %= 3
            if actual != target:
                return False
        for _idx, l_col, scope in self.clues:
            actual = sum(1 for nb in scope if vals[nb] == MINE)
            if use_modulo:
                actual %= 3
            if actual != letter_to_digit[l_col]:
                return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        return choose_bijection_branch(
            state,
            self.k,
            priority_cols=self.present_letters,
            priority_only=state.unknown_count > 0,
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        sec = state.sec_vals
        k = self.k
        best_score = 1000
        best_unks: list[int] = []
        for _idx, _target, scope in self.numeric_clues:
            unks = [nb for nb in scope if vals[nb] == UNKNOWN]
            if not unks:
                continue
            score = 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        for _idx, l_col, scope in self.clues:
            unks = [nb for nb in scope if vals[nb] == UNKNOWN]
            if not unks:
                continue
            allowed = sum(1 for d in range(k) if sec[d * k + l_col] != SAFE)
            score = allowed * 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class EncryptedCaret2ECaretConstraint(RuleConstraint):
    """Rule [2E^] Encrypted^: each letter maps to 2 numbers, and each number maps to 2 letters."""

    rule_id = RuleId.R2E_CARET
    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        use_modulo: bool = False,
        use_cell_rules: bool = False,
        shape_rule: RuleId | None = None,
    ) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted^ [2E^] constraint")
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        self.use_cell_rules = use_cell_rules
        self.shape_rule = shape_rule
        if use_modulo:
            self.branch_priority_penalty = 3
        sec = game_state.secondary_board
        if sec is not None:
            if sec.rows != sec.cols or sec.cols < 2:
                raise UnsatisfiableBoardError(
                    f"Encrypted^ [2E^] secondary board must be k x k (k>=2), got {sec.rows}x{sec.cols}"
                )
            self.k = sec.cols
        else:
            self.k = 3 if use_modulo else board.rows

        self.clues: list[tuple[int, int, list[int]]] = []
        # Each fixed clue: (idx, allowed_digits_tuple, scope) — covers single digits and `d1|d2`
        self.fixed_clues: list[tuple[int, tuple[int, ...], list[int]]] = []
        self.locked_hints: list[tuple[int, int]] = []
        # Linear clue: (scope_mask, l_col_or_neg1, fixed_digit_mask)
        self._linear_clues: list[tuple[int, int, int]] = []
        present: set[int] = set()
        rows, cols = board.rows, board.cols
        max_num = 2 if use_modulo else 8
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * cols + c
                if use_cell_rules:
                    eff = cell.effective_cell_rules
                    c_shape = next(
                        (sr for sr in (RuleId.K, RuleId.X, RuleId.X_PRIME) if sr in eff),
                        None,
                    )
                    scope = _clue_scope(
                        rows,
                        cols,
                        r,
                        c,
                        RuleId.R2D in eff,
                        RuleId.R2D_PRIME in eff,
                        shape_rule=c_shape,
                    )
                else:
                    scope = _clue_scope(
                        rows, cols, r, c, use_deviation, use_deviation_prime, shape_rule=shape_rule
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
                                    f"Encrypted^ [2E^] pipe clue digit {dv} at ({r}, {c}) out of range"
                                )
                            digits.append(dv)
                        elif len(tok) == 1 and tok.isalpha():
                            li = ord(tok.upper()) - ord("A")
                            if not (0 <= li < self.k):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted^ [2E^] pipe clue letter {tok!r} at ({r}, {c}) out of range for k={self.k}"
                                )
                            letters.append(li)
                        else:
                            raise UnsatisfiableBoardError(
                                f"Encrypted^ [2E^] pipe clue token {tok!r} at ({r}, {c}) invalid"
                            )
                    if not letters and digits:
                        d_tup = tuple(sorted(set(digits)))
                        self.fixed_clues.append((idx, d_tup, scope))
                        if not use_modulo:
                            self._linear_clues.append(
                                (smask, -1, sum(1 << d for d in d_tup))
                            )
                    elif len(letters) == 1:
                        li = letters[0]
                        for dv in digits:
                            if not (0 <= dv < self.k):
                                raise UnsatisfiableBoardError(
                                    f"Encrypted^ [2E^] locked digit {dv} at ({r}, {c}) out of range for k={self.k}"
                                )
                            self.locked_hints.append((dv, li))
                        self.clues.append((idx, li, scope))
                        present.add(li)
                        if not use_modulo:
                            self._linear_clues.append((smask, li, 0))
                    else:
                        raise UnsatisfiableBoardError(
                            f"Encrypted^ [2E^] pipe clue {cell.clue_options!r} at ({r}, {c}) unsupported"
                        )
                elif cell.clue_letter:
                    if len(cell.clue_letter) != 1:
                        raise UnsatisfiableBoardError(
                            f"Encrypted^ [2E^] clue at ({r}, {c}) invalid letter (raw_text={cell.raw_text!r})"
                        )
                    li = ord(cell.clue_letter.upper()) - ord("A")
                    if not (0 <= li < self.k):
                        raise UnsatisfiableBoardError(
                            f"Encrypted^ [2E^] letter {cell.clue_letter!r} at ({r}, {c}) out of range for k={self.k}"
                        )
                    self.clues.append((idx, li, scope))
                    present.add(li)
                    if not use_modulo:
                        self._linear_clues.append((smask, li, 0))
                elif cell.clue_value is not None:
                    if not (0 <= cell.clue_value <= max_num):
                        raise UnsatisfiableBoardError(
                            f"Encrypted^ [2E^] numeric clue {cell.clue_value} at ({r}, {c}) out of range"
                        )
                    self.fixed_clues.append((idx, (cell.clue_value,), scope))
                    if not use_modulo:
                        self._linear_clues.append((smask, -1, 1 << cell.clue_value))
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted^ [2E^] clue at ({r}, {c}) missing clue_letter/clue_value (raw_text={cell.raw_text!r})"
                    )
        self.present_letters: list[int] = sorted(present)
        self._overlap_pairs: list[tuple[int, int]] = []
        if not use_modulo:
            m_lc = len(self._linear_clues)
            for i in range(m_lc):
                mi = self._linear_clues[i][0]
                for j in range(i + 1, m_lc):
                    if mi & self._linear_clues[j][0]:
                        self._overlap_pairs.append((i, j))

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        prev_mark = state.mark()
        for d_lock, l_col in self.locked_hints:
            sidx = d_lock * k + l_col
            if state.sec_vals[sidx] == SAFE:
                return False
            if state.sec_vals[sidx] == UNKNOWN and not state.assign_sec(sidx, MINE):
                return False
        if not propagate_biregular2(state, k):
            return False
        if state.mark() > prev_mark:
            return True

        vals = state.vals
        sec = state.sec_vals
        use_modulo = self.use_modulo

        if not use_modulo:
            mm = state.mine_mask
            um = state.all_mask ^ mm ^ state.safe_mask
            mark_before = state.mark()
            lclues = self._linear_clues
            u_masks: list[int] = []
            mines_arr: list[int] = []
            lo_rems: list[int] = []
            hi_rems: list[int] = []
            d_masks: list[int] = []

            # Pass 1: single-clue bitmask bounds
            for scope_m, l_col, fixed_mask in lclues:
                m = (scope_m & mm).bit_count()
                u_m = scope_m & um
                u = u_m.bit_count()

                if l_col < 0:
                    hi_c = m + u
                    win = ((1 << (hi_c - m + 1)) - 1) << m
                    dmask = fixed_mask & win
                    if dmask == 0:
                        return False
                    lo_d = (dmask & -dmask).bit_length() - 1
                    hi_d = dmask.bit_length() - 1
                    lo_r = lo_d - m
                    hi_r = hi_d - m
                    if u > 0:
                        if hi_r == 0:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, SAFE):
                                    return False
                                bits ^= lsb
                            u_m = 0
                            u = 0
                        elif lo_r == u:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, MINE):
                                    return False
                                bits ^= lsb
                            m += u
                            lo_r = 0
                            hi_r = 0
                            u_m = 0
                            u = 0
                else:
                    hi_c = m + u
                    lo_d = k
                    hi_d = -1
                    dmask = 0
                    for d in range(m, min(k - 1, hi_c) + 1):
                        if sec[d * k + l_col] != SAFE:
                            dmask |= 1 << d
                            if d < lo_d:
                                lo_d = d
                            hi_d = d
                    if dmask == 0:
                        return False
                    lo_r = lo_d - m
                    hi_r = hi_d - m
                    if u > 0:
                        if hi_r == 0:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, SAFE):
                                    return False
                                bits ^= lsb
                            u_m = 0
                            u = 0
                        elif lo_r == u:
                            bits = u_m
                            while bits:
                                lsb = bits & -bits
                                if not state.assign(lsb.bit_length() - 1, MINE):
                                    return False
                                bits ^= lsb
                            m += u
                            lo_r = 0
                            hi_r = 0
                            u_m = 0
                            u = 0

                u_masks.append(u_m)
                mines_arr.append(m)
                lo_rems.append(lo_r)
                hi_rems.append(hi_r)
                d_masks.append(dmask)

            # Pass 2: pairwise interval difference tightening across overlapping clues
            # (Note: in [2E^], two clues with the same letter need NOT take the same value!)
            for i, j in self._overlap_pairs:
                mi = u_masks[i]
                mj = u_masks[j]
                if (mi & mj) == 0:
                    continue
                diff_ij = mi & ~mj
                diff_ji = mj & ~mi
                c_ij = diff_ij.bit_count()
                c_ji = diff_ji.bit_count()
                lo_i = lo_rems[i]
                hi_i = hi_rems[i]
                lo_j = lo_rems[j]
                hi_j = hi_rems[j]
                if lo_i - hi_j > c_ij or lo_j - hi_i > c_ji:
                    return False

                li = lclues[i][1]
                lj = lclues[j][1]
                if li >= 0:
                    min_di = max(0, mines_arr[i] + lo_j - c_ji)
                    max_di = min(k - 1, mines_arr[i] + hi_j + c_ij)
                    if min_di > max_di:
                        return False
                    win_i = ((1 << (max_di - min_di + 1)) - 1) << min_di
                    d_masks[i] &= win_i
                    if d_masks[i] == 0:
                        return False
                if lj >= 0:
                    min_dj = max(0, mines_arr[j] + lo_i - c_ij)
                    max_dj = min(k - 1, mines_arr[j] + hi_i + c_ji)
                    if min_dj > max_dj:
                        return False
                    win_j = ((1 << (max_dj - min_dj + 1)) - 1) << min_dj
                    d_masks[j] &= win_j
                    if d_masks[j] == 0:
                        return False

                if lo_i - hi_j == c_ij:
                    bits = diff_ij
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, MINE):
                            return False
                        bits ^= lsb
                    bits = diff_ji
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        bits ^= lsb
                elif lo_j - hi_i == c_ji:
                    bits = diff_ji
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, MINE):
                            return False
                        bits ^= lsb
                    bits = diff_ij
                    while bits:
                        lsb = bits & -bits
                        if not state.assign(lsb.bit_length() - 1, SAFE):
                            return False
                        bits ^= lsb

            # Pass 3: 2-element hitting-set secondary column propagation per letter
            by_letter: dict[int, list[int]] = {}
            for idx_c, (_sm, l_col, _tf) in enumerate(lclues):
                if l_col >= 0:
                    by_letter.setdefault(l_col, []).append(d_masks[idx_c])
            for l_col, masks in by_letter.items():
                if not propagate_2hitting_set_col(state, k, l_col, masks):
                    return False

            if state.mark() > mark_before:
                return True
            return True

        # Modulo [2E^][2M] path
        for _idx, d_tup, scope in self.fixed_clues:
            m = 0
            u = 0
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1
            allowed_counts: set[int] = set()
            for target in d_tup:
                allowed_counts.update(_matching_counts(m, u, target, use_modulo))
            if not allowed_counts:
                return False
            lo, hi = min(allowed_counts), max(allowed_counts)
            if u > 0:
                if m == hi:
                    for nb in scope:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif m + u == lo:
                    for nb in scope:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False

        by_letter_mod: dict[int, list[int]] = {}
        for _idx, l_col, scope in self.clues:
            m = 0
            u = 0
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1
            allowed_counts: set[int] = set()
            dmask = 0
            for d in range(k):
                if sec[d * k + l_col] == SAFE:
                    continue
                counts_d = _matching_counts(m, u, d, use_modulo)
                if counts_d:
                    dmask |= 1 << d
                    allowed_counts.update(counts_d)
            if dmask == 0 or not allowed_counts:
                return False
            by_letter_mod.setdefault(l_col, []).append(dmask)
            lo_c = min(allowed_counts)
            hi_c = max(allowed_counts)
            if m > hi_c or m + u < lo_c:
                return False
            if u == 0:
                if m not in allowed_counts:
                    return False
                continue
            if m == hi_c:
                for nb in scope:
                    if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                        return False
            elif m + u == lo_c:
                for nb in scope:
                    if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                        return False

        for l_col, masks in by_letter_mod.items():
            if not propagate_2hitting_set_col(state, k, l_col, masks):
                return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.k
        if not check_biregular2_complete(state, k):
            return False
        sec = state.sec_vals
        vals = state.vals
        use_modulo = self.use_modulo
        for _idx, d_tup, scope in self.fixed_clues:
            actual = sum(1 for nb in scope if vals[nb] == MINE)
            if use_modulo:
                actual %= 3
            if actual not in d_tup:
                return False
        for _idx, l_col, scope in self.clues:
            actual = sum(1 for nb in scope if vals[nb] == MINE)
            if use_modulo:
                actual %= 3
            if not (0 <= actual < k) or sec[actual * k + l_col] != MINE:
                return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        return choose_biregular2_branch(
            state,
            self.k,
            priority_cols=self.present_letters,
            priority_only=state.unknown_count > 0,
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        sec = state.sec_vals
        k = self.k
        best_score = 1000
        best_unks: list[int] = []
        for _idx, d_tup, scope in self.fixed_clues:
            unks = [nb for nb in scope if vals[nb] == UNKNOWN]
            if not unks:
                continue
            score = len(d_tup) * 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        for _idx, l_col, scope in self.clues:
            unks = [nb for nb in scope if vals[nb] == UNKNOWN]
            if not unks:
                continue
            allowed = sum(1 for d in range(k) if sec[d * k + l_col] != SAFE)
            score = max(1, allowed - 1) * 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks
