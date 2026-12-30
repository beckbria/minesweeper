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
    choose_bijection_branch,
    propagate_bijection,
)


def _clue_scope(
    rows: int,
    cols: int,
    r: int,
    c: int,
    use_deviation: bool = False,
    use_deviation_prime: bool = False,
) -> list[int]:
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
    ) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted [2E] constraint")
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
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
        present: set[int] = set()
        rows, cols = board.rows, board.cols
        max_num = 2 if use_modulo else 8
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * cols + c
                scope = _clue_scope(rows, cols, r, c, use_deviation, use_deviation_prime)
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
                elif cell.clue_value is not None:
                    if not (0 <= cell.clue_value <= max_num):
                        raise UnsatisfiableBoardError(
                            f"Encrypted [2E] numeric clue {cell.clue_value} at ({r}, {c}) out of range"
                        )
                    self.numeric_clues.append((idx, cell.clue_value, scope))
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted [2E] clue at ({r}, {c}) missing clue_letter/clue_value (raw_text={cell.raw_text!r})"
                    )
        self.present_letters: list[int] = sorted(present)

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
        return choose_bijection_branch(state, self.k, priority_cols=self.present_letters)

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
