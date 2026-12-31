"""Rule [2X] Cross: unordered (colored, uncolored) mine counts (composable with [2D], [2M], [2E], [2L])."""

from __future__ import annotations

from mv_solver.models import Board, CellState, GameState, RuleId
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
from mv_solver.solver.rules.encrypted_2e import _clue_scope, _matching_counts


def _split_colored_scope(
    board: Board,
    r: int,
    c: int,
    use_deviation: bool = False,
    use_deviation_prime: bool = False,
) -> tuple[list[int], list[int]]:
    rows, cols = board.rows, board.cols
    colored_nbs: list[int] = []
    uncolored_nbs: list[int] = []
    for nidx in _clue_scope(rows, cols, r, c, use_deviation, use_deviation_prime):
        nr, nc = divmod(nidx, cols)
        if board.cell(nr, nc).colored:
            colored_nbs.append(nidx)
        else:
            uncolored_nbs.append(nidx)
    return colored_nbs, uncolored_nbs


def _propagate_pair_bounds(
    state: SolverState,
    c_nbs: list[int],
    u_nbs: list[int],
    c_m: int,
    c_u: int,
    u_m: int,
    u_u: int,
    c_lo: int,
    c_hi: int,
    u_lo: int,
    u_hi: int,
    s_lo: int,
    s_hi: int,
) -> bool:
    vals = state.vals
    if c_m > c_hi or c_m + c_u < c_lo:
        return False
    if u_m > u_hi or u_m + u_u < u_lo:
        return False
    tm = c_m + u_m
    tu_all = c_u + u_u
    if tm > s_hi or tm + tu_all < s_lo:
        return False

    if c_u > 0:
        if c_m == c_hi:
            for nb in c_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                    return False
        elif c_m + c_u == c_lo:
            for nb in c_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                    return False
    if u_u > 0:
        if u_m == u_hi:
            for nb in u_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                    return False
        elif u_m + u_u == u_lo:
            for nb in u_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                    return False
    if tu_all > 0:
        if tm == s_hi:
            for nb in c_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                    return False
            for nb in u_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                    return False
        elif tm + tu_all == s_lo:
            for nb in c_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                    return False
            for nb in u_nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                    return False
    return True


def _feasible_pair_bounds(
    target_pairs: set[tuple[int, int]],
    c_m: int,
    c_u: int,
    u_m: int,
    u_u: int,
    use_modulo: bool,
) -> tuple[int, int, int, int, int, int] | None:
    """Return `(c_lo, c_hi, u_lo, u_hi, s_lo, s_hi)` over all feasible `(tc, tu)` counts, or None."""
    c_lo = 100
    c_hi = -1
    u_lo = 100
    u_hi = -1
    s_lo = 100
    s_hi = -1
    found = False
    for ta, tb in target_pairs:
        cs = _matching_counts(c_m, c_u, ta, use_modulo)
        if not cs:
            continue
        us = _matching_counts(u_m, u_u, tb, use_modulo)
        if not us:
            continue
        found = True
        if cs[0] < c_lo:
            c_lo = cs[0]
        if cs[-1] > c_hi:
            c_hi = cs[-1]
        if us[0] < u_lo:
            u_lo = us[0]
        if us[-1] > u_hi:
            u_hi = us[-1]
        if cs[0] + us[0] < s_lo:
            s_lo = cs[0] + us[0]
        if cs[-1] + us[-1] > s_hi:
            s_hi = cs[-1] + us[-1]
    if not found:
        return None
    return c_lo, c_hi, u_lo, u_hi, s_lo, s_hi


class Cross2XConstraint(RuleConstraint):
    """Each clue `(a, b)` gives mine counts in colored and uncolored neighbors (unordered)."""

    rule_id = RuleId.R2X
    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        use_modulo: bool = False,
    ) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Cross [2X] constraint")
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        rows, cols = board.rows, board.cols
        self.clues: list[tuple[list[int], list[int], int, int]] = []
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_pair is None:
                    raise UnsatisfiableBoardError(
                        f"Cross [2X] clue at ({r}, {c}) missing clue_pair (raw_text={cell.raw_text!r})"
                    )
                a, b = cell.clue_pair
                if use_modulo and (a not in (0, 1, 2) or b not in (0, 1, 2)):
                    raise UnsatisfiableBoardError(
                        f"Cross+Modulo [2X][2M] clue {(a, b)} at ({r}, {c}) not in {{0, 1, 2}}"
                    )
                colored_nbs, uncolored_nbs = _split_colored_scope(
                    board, r, c, use_deviation, use_deviation_prime
                )
                self.clues.append((colored_nbs, uncolored_nbs, a, b))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        use_modulo = self.use_modulo
        for c_nbs, u_nbs, a, b in self.clues:
            c_m = 0
            c_u = 0
            for nb in c_nbs:
                v = vals[nb]
                if v == MINE:
                    c_m += 1
                elif v == UNKNOWN:
                    c_u += 1

            u_m = 0
            u_u = 0
            for nb in u_nbs:
                v = vals[nb]
                if v == MINE:
                    u_m += 1
                elif v == UNKNOWN:
                    u_u += 1

            bounds = _feasible_pair_bounds({(a, b), (b, a)}, c_m, c_u, u_m, u_u, use_modulo)
            if bounds is None:
                return False
            if not _propagate_pair_bounds(state, c_nbs, u_nbs, c_m, c_u, u_m, u_u, *bounds):
                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        use_modulo = self.use_modulo
        for c_nbs, u_nbs, a, b in self.clues:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            if use_modulo:
                cm %= 3
                um %= 3
            if not ((cm == a and um == b) or (cm == b and um == a)):
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        for c_nbs, u_nbs, _a, _b in self.clues:
            unks = [nb for nb in c_nbs if vals[nb] == UNKNOWN] + [
                nb for nb in u_nbs if vals[nb] == UNKNOWN
            ]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks


class EncryptedCross2E2XConstraint(RuleConstraint):
    """Combined [2E]/[2E^]+[2X] (and optional [2D], [2M]): unordered encrypted pairs with cipher board."""

    rule_id = RuleId.R2E
    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        caret: bool = False,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        use_modulo: bool = False,
    ) -> None:
        self.caret = caret
        self.rule_id = RuleId.R2E_CARET if caret else RuleId.R2E
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+Cross [2E][2X] constraint")
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        sec = game_state.secondary_board
        if sec is not None:
            if sec.rows != sec.cols or (caret and sec.cols < 2):
                raise UnsatisfiableBoardError(
                    f"Encrypted [2E] secondary board must be square, got {sec.rows}x{sec.cols}"
                )
            self.k = sec.cols
        else:
            self.k = 3 if use_modulo else 5

        max_digit = 2 if use_modulo else 8
        # Each clue: (c_nbs, u_nbs, l1, d1, l2, d2) where letter has l>=0, d=-1; digit has l=-1, d>=0
        self.clues: list[tuple[list[int], list[int], int, int, int, int]] = []
        present: set[int] = set()
        rows, cols = board.rows, board.cols
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_pair_tokens is not None:
                    t1, t2 = cell.clue_pair_tokens
                elif cell.clue_pair is not None:
                    t1, t2 = str(cell.clue_pair[0]), str(cell.clue_pair[1])
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Cross [2E][2X] clue at ({r}, {c}) missing pair tokens (raw_text={cell.raw_text!r})"
                    )
                parsed: list[tuple[int, int]] = []
                for tok in (t1, t2):
                    if len(tok) == 1 and tok.isdigit():
                        dv = int(tok)
                        if not (0 <= dv <= max_digit):
                            raise UnsatisfiableBoardError(
                                f"Encrypted+Cross clue digit {dv} at ({r}, {c}) out of range"
                            )
                        parsed.append((-1, dv))
                    elif len(tok) == 1 and tok.isalpha():
                        li = ord(tok.upper()) - ord("A")
                        if not (0 <= li < self.k):
                            raise UnsatisfiableBoardError(
                                f"Encrypted+Cross letter {tok!r} at ({r}, {c}) out of range for k={self.k}"
                            )
                        present.add(li)
                        parsed.append((li, -1))
                    else:
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Cross token {tok!r} at ({r}, {c}) is invalid"
                        )
                c_nbs, u_nbs = _split_colored_scope(board, r, c, use_deviation, use_deviation_prime)
                self.clues.append((c_nbs, u_nbs, parsed[0][0], parsed[0][1], parsed[1][0], parsed[1][1]))
        self.present_letters: list[int] = sorted(present)

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        caret = self.caret
        prev_mark = state.mark()
        if caret:
            if not propagate_biregular2(state, k):
                return False
        else:
            if not propagate_bijection(state, k):
                return False
        if state.mark() > prev_mark:
            return True

        vals = state.vals
        sec = state.sec_vals
        use_modulo = self.use_modulo
        by_letter_masks: dict[int, list[int]] = {}
        by_same_letter_pair_masks: dict[int, list[list[int]]] = {}

        for c_nbs, u_nbs, l1, d1_fix, l2, d2_fix in self.clues:
            c_m = 0
            c_u = 0
            for nb in c_nbs:
                v = vals[nb]
                if v == MINE:
                    c_m += 1
                elif v == UNKNOWN:
                    c_u += 1

            u_m = 0
            u_u = 0
            for nb in u_nbs:
                v = vals[nb]
                if v == MINE:
                    u_m += 1
                elif v == UNKNOWN:
                    u_u += 1

            dom1 = [d1_fix] if l1 < 0 else [d for d in range(k) if sec[d * k + l1] != SAFE]
            dom2 = [d2_fix] if l2 < 0 else [d for d in range(k) if sec[d * k + l2] != SAFE]
            if not dom1 or not dom2:
                return False

            same_letter = l1 >= 0 and l1 == l2
            diff_letters = l1 >= 0 and l2 >= 0 and l1 != l2

            all_ds = set(dom1) | set(dom2)
            c_match = {d: _matching_counts(c_m, c_u, d, use_modulo) for d in all_ds}
            u_match = {d: _matching_counts(u_m, u_u, d, use_modulo) for d in all_ds}

            sup1: set[int] = set()
            sup2: set[int] = set()
            same_pair_masks: list[int] = []
            c_lo = 100
            c_hi = -1
            u_lo = 100
            u_hi = -1
            s_lo = 100
            s_hi = -1

            for v1 in dom1:
                for v2 in dom2:
                    if not caret:
                        if same_letter and v1 != v2:
                            continue
                        if diff_letters and v1 == v2:
                            continue
                    ok_pair = False
                    c1, u2 = c_match[v1], u_match[v2]
                    if c1 and u2:
                        ok_pair = True
                        if c1[0] < c_lo:
                            c_lo = c1[0]
                        if c1[-1] > c_hi:
                            c_hi = c1[-1]
                        if u2[0] < u_lo:
                            u_lo = u2[0]
                        if u2[-1] > u_hi:
                            u_hi = u2[-1]
                        if c1[0] + u2[0] < s_lo:
                            s_lo = c1[0] + u2[0]
                        if c1[-1] + u2[-1] > s_hi:
                            s_hi = c1[-1] + u2[-1]
                    if v1 != v2:
                        c2, u1 = c_match[v2], u_match[v1]
                        if c2 and u1:
                            ok_pair = True
                            if c2[0] < c_lo:
                                c_lo = c2[0]
                            if c2[-1] > c_hi:
                                c_hi = c2[-1]
                            if u1[0] < u_lo:
                                u_lo = u1[0]
                            if u1[-1] > u_hi:
                                u_hi = u1[-1]
                            if c2[0] + u1[0] < s_lo:
                                s_lo = c2[0] + u1[0]
                            if c2[-1] + u1[-1] > s_hi:
                                s_hi = c2[-1] + u1[-1]
                    if ok_pair:
                        sup1.add(v1)
                        sup2.add(v2)
                        if caret and same_letter:
                            same_pair_masks.append((1 << v1) | (1 << v2))

            if not sup1 or not sup2:
                return False

            if not caret:
                if l1 >= 0:
                    for d in dom1:
                        if d not in sup1:
                            sidx = d * k + l1
                            if sec[sidx] == MINE:
                                return False
                            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                if l2 >= 0 and not same_letter:
                    for d in dom2:
                        if d not in sup2:
                            sidx = d * k + l2
                            if sec[sidx] == MINE:
                                return False
                            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
            else:
                if same_letter:
                    by_same_letter_pair_masks.setdefault(l1, []).append(same_pair_masks)
                else:
                    if l1 >= 0:
                        by_letter_masks.setdefault(l1, []).append(sum(1 << d for d in sup1))
                    if l2 >= 0:
                        by_letter_masks.setdefault(l2, []).append(sum(1 << d for d in sup2))

            if not _propagate_pair_bounds(
                state, c_nbs, u_nbs, c_m, c_u, u_m, u_u, c_lo, c_hi, u_lo, u_hi, s_lo, s_hi
            ):
                return False

        if caret:
            for l_col, masks in by_letter_masks.items():
                if not propagate_2hitting_set_col(state, k, l_col, masks):
                    return False
            for l_col, clue_pms in by_same_letter_pair_masks.items():
                avail = [d for d in range(k) if sec[d * k + l_col] != SAFE]
                locked = sum(1 << d for d in avail if sec[d * k + l_col] == MINE)
                if locked.bit_count() > 2 or len(avail) < 2:
                    return False
                u_mask = 0
                i_mask = (1 << k) - 1
                cnt_ok = 0
                for i in range(len(avail)):
                    for j in range(i + 1, len(avail)):
                        pm = (1 << avail[i]) | (1 << avail[j])
                        if (pm & locked) != locked:
                            continue
                        if all(any((req & pm) == req for req in pms) for pms in clue_pms):
                            u_mask |= pm
                            i_mask &= pm
                            cnt_ok += 1
                if cnt_ok == 0:
                    return False
                for d in avail:
                    bit = 1 << d
                    sidx = d * k + l_col
                    if not (u_mask & bit):
                        if sec[sidx] == MINE:
                            return False
                        if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                            return False
                    elif (i_mask & bit) and sec[sidx] == UNKNOWN:
                        if not state.assign_sec(sidx, MINE):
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
        letter_to_digits: list[list[int]] = [[] for _ in range(k)]
        for d in range(k):
            base = d * k
            for l_col in range(k):
                if sec[base + l_col] == MINE:
                    letter_to_digits[l_col].append(d)
        vals = state.vals
        use_modulo = self.use_modulo
        for c_nbs, u_nbs, l1, d1_fix, l2, d2_fix in self.clues:
            dom1 = [d1_fix] if l1 < 0 else letter_to_digits[l1]
            dom2 = [d2_fix] if l2 < 0 else letter_to_digits[l2]
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            if use_modulo:
                cm %= 3
                um %= 3
            if not any(
                (cm == a and um == b) or (cm == b and um == a)
                for a in dom1
                for b in dom2
            ):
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
        sec = state.sec_vals
        k = self.k
        best_score = 10_000
        best_unks: list[int] = []
        for c_nbs, u_nbs, l1, _d1, l2, _d2 in self.clues:
            unks = [nb for nb in c_nbs if vals[nb] == UNKNOWN] + [
                nb for nb in u_nbs if vals[nb] == UNKNOWN
            ]
            if not unks:
                continue
            a1 = 1 if l1 < 0 else sum(1 for d in range(k) if sec[d * k + l1] != SAFE)
            a2 = 1 if l2 < 0 else sum(1 for d in range(k) if sec[d * k + l2] != SAFE)
            score = (a1 * a2) * 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class LiarCross2L2XConstraint(RuleConstraint):
    """Combined [2L]/[2L']+[2X] (and optional [2D], [2M]): 1 liar or non-liar/row&col; liar shifts ONE number by ±1."""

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
    ) -> None:
        self.liar_prime = liar_prime
        self.rule_id = RuleId.R2L_PRIME if liar_prime else RuleId.R2L
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar+Cross [2L][2X] constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.k = board.rows
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        max_clue = 3 if use_modulo else 8
        # Each clue: (idx, c_nbs, u_nbs, truth_pairs, liar_pairs)
        self.clues: list[
            tuple[int, list[int], list[int], set[tuple[int, int]], set[tuple[int, int]]]
        ] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_pair is None:
                    raise UnsatisfiableBoardError(
                        f"Liar+Cross [2L][2X] clue at ({r}, {c}) missing clue_pair (raw_text={cell.raw_text!r})"
                    )
                a, b = cell.clue_pair
                if not (0 <= a <= max_clue and 0 <= b <= max_clue):
                    raise UnsatisfiableBoardError(
                        f"Liar+Cross [2L][2X] clue {(a, b)} at ({r}, {c}) out of range"
                    )
                c_nbs, u_nbs = _split_colored_scope(board, r, c, use_deviation, use_deviation_prime)
                max_c = 2 if use_modulo else len(c_nbs)
                max_u = 2 if use_modulo else len(u_nbs)
                truth_pairs = {
                    (tc, tu)
                    for (tc, tu) in ((a, b), (b, a))
                    if 0 <= tc <= max_c and 0 <= tu <= max_u
                }
                liar_pairs = {
                    (tc, tu)
                    for (tc, tu) in (
                        (a - 1, b),
                        (a + 1, b),
                        (a, b - 1),
                        (a, b + 1),
                        (b - 1, a),
                        (b + 1, a),
                        (b, a - 1),
                        (b, a + 1),
                    )
                    if 0 <= tc <= max_c and 0 <= tu <= max_u
                }
                self.clues.append((r * self.k + c, c_nbs, u_nbs, truth_pairs, liar_pairs))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)
        self._clue_indices = [idx for idx, _cn, _un, _tp, _lp in self.clues]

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

        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        use_modulo = self.use_modulo
        for idx, c_nbs, u_nbs, truth_pairs, liar_pairs in self.clues:
            c_m = 0
            c_u = 0
            for nb in c_nbs:
                v = vals[nb]
                if v == MINE:
                    c_m += 1
                elif v == UNKNOWN:
                    c_u += 1

            u_m = 0
            u_u = 0
            for nb in u_nbs:
                v = vals[nb]
                if v == MINE:
                    u_m += 1
                elif v == UNKNOWN:
                    u_u += 1

            t_bounds = _feasible_pair_bounds(truth_pairs, c_m, c_u, u_m, u_u, use_modulo)
            l_bounds = _feasible_pair_bounds(liar_pairs, c_m, c_u, u_m, u_u, use_modulo)
            sv = sec[idx]

            if sv == truth_val:
                if t_bounds is None:
                    return False
                if not _propagate_pair_bounds(state, c_nbs, u_nbs, c_m, c_u, u_m, u_u, *t_bounds):
                    return False
            elif sv == liar_val:
                if l_bounds is None:
                    return False
                if not _propagate_pair_bounds(state, c_nbs, u_nbs, c_m, c_u, u_m, u_u, *l_bounds):
                    return False
            else:
                if t_bounds is None and l_bounds is None:
                    return False
                if t_bounds is None:
                    if not state.assign_sec(idx, liar_val):
                        return False
                    return True
                if l_bounds is None:
                    if not state.assign_sec(idx, truth_val):
                        return False
                    return True
                merged = (
                    min(t_bounds[0], l_bounds[0]),
                    max(t_bounds[1], l_bounds[1]),
                    min(t_bounds[2], l_bounds[2]),
                    max(t_bounds[3], l_bounds[3]),
                    min(t_bounds[4], l_bounds[4]),
                    max(t_bounds[5], l_bounds[5]),
                )
                if not _propagate_pair_bounds(state, c_nbs, u_nbs, c_m, c_u, u_m, u_u, *merged):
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
        for idx, c_nbs, u_nbs, truth_pairs, liar_pairs in self.clues:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            if use_modulo:
                cm %= 3
                um %= 3
            if sec[idx] == truth_val:
                if (cm, um) not in truth_pairs:
                    return False
            else:
                if (cm, um) not in liar_pairs:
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
        for idx, c_nbs, u_nbs, _tp, _lp in self.clues:
            unks = [nb for nb in c_nbs if vals[nb] == UNKNOWN] + [
                nb for nb in u_nbs if vals[nb] == UNKNOWN
            ]
            if not unks:
                continue
            status_pen = 0 if sec[idx] != UNKNOWN else 5
            score = status_pen + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class CrossPrime2XConstraint(RuleConstraint):
    """Rule [2X'] Cross': clue equals mines in colored OR non-colored surrounding cells."""

    rule_id = RuleId.R2X_PRIME
    is_clue_rule = True
    branch_priority_penalty = 2

    def __init__(
        self,
        game_state: GameState,
        *,
        use_deviation: bool = False,
        use_deviation_prime: bool = False,
        use_modulo: bool = False,
    ) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Cross' [2X'] constraint")
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        if use_modulo:
            self.branch_priority_penalty = 5
        rows, cols = board.rows, board.cols
        self.clues: list[tuple[list[int], list[int], int]] = []
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None:
                    raise UnsatisfiableBoardError(
                        f"Cross' [2X'] clue at ({r}, {c}) missing clue_value (raw_text={cell.raw_text!r})"
                    )
                target = cell.clue_value
                colored_nbs, uncolored_nbs = _split_colored_scope(
                    board, r, c, use_deviation, use_deviation_prime
                )
                if use_modulo:
                    if target not in (0, 1, 2):
                        raise UnsatisfiableBoardError(
                            f"Cross'+Modulo [2X'][2M] clue {target} at ({r}, {c}) not in {{0, 1, 2}}"
                        )
                elif not (0 <= target <= max(len(colored_nbs), len(uncolored_nbs))):
                    raise UnsatisfiableBoardError(
                        f"Cross' [2X'] clue {target} at ({r}, {c}) out of range"
                    )
                self.clues.append((colored_nbs, uncolored_nbs, target))

    @staticmethod
    def _propagate_one_side(
        state: SolverState,
        nbs: list[int],
        m: int,
        u: int,
        valid_counts: list[int],
    ) -> bool:
        if u == 0:
            return True
        vals = state.vals
        lo, hi = valid_counts[0], valid_counts[-1]
        if m == hi:
            for nb in nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                    return False
        elif m + u == lo:
            for nb in nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                    return False
        return True

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        use_modulo = self.use_modulo
        for c_nbs, u_nbs, target in self.clues:
            c_m = 0
            c_u = 0
            for nb in c_nbs:
                v = vals[nb]
                if v == MINE:
                    c_m += 1
                elif v == UNKNOWN:
                    c_u += 1

            u_m = 0
            u_u = 0
            for nb in u_nbs:
                v = vals[nb]
                if v == MINE:
                    u_m += 1
                elif v == UNKNOWN:
                    u_u += 1

            c_counts = _matching_counts(c_m, c_u, target, use_modulo)
            u_counts = _matching_counts(u_m, u_u, target, use_modulo)
            if not c_counts and not u_counts:
                return False
            if c_counts and not u_counts:
                if not self._propagate_one_side(state, c_nbs, c_m, c_u, c_counts):
                    return False
            elif u_counts and not c_counts:
                if not self._propagate_one_side(state, u_nbs, u_m, u_u, u_counts):
                    return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        use_modulo = self.use_modulo
        for c_nbs, u_nbs, target in self.clues:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
            if use_modulo:
                cm %= 3
                um %= 3
            if cm != target and um != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        use_modulo = self.use_modulo
        best_key = (1000, 1000)
        best_unks: list[int] = []
        for c_nbs, u_nbs, target in self.clues:
            c_m = 0
            c_unks: list[int] = []
            for nb in c_nbs:
                v = vals[nb]
                if v == MINE:
                    c_m += 1
                elif v == UNKNOWN:
                    c_unks.append(nb)
            u_m = 0
            u_unks: list[int] = []
            for nb in u_nbs:
                v = vals[nb]
                if v == MINE:
                    u_m += 1
                elif v == UNKNOWN:
                    u_unks.append(nb)

            c_counts = _matching_counts(c_m, len(c_unks), target, use_modulo)
            u_counts = _matching_counts(u_m, len(u_unks), target, use_modulo)
            # Skip clues already satisfied by a completed side
            if (not c_unks and c_counts) or (not u_unks and u_counts):
                continue
            if c_counts and not u_counts:
                key = (0, len(c_unks))
                cands = c_unks
            elif u_counts and not c_counts:
                key = (0, len(u_unks))
                cands = u_unks
            else:
                cands = c_unks + u_unks
                key = (1, len(cands))
            if cands and key < best_key:
                best_key = key
                best_unks = cands
        return best_unks
