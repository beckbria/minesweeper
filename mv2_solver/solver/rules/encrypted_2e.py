"""Rule [2E] Encrypted: letter clues map bijectively to numeric 8-neighbor counts."""

from __future__ import annotations

from mv2_solver.models import CellState, GameState, RuleId
from mv2_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
)
from mv2_solver.solver.rules.bijection import (
    check_bijection_complete,
    choose_bijection_branch,
    propagate_bijection,
)


class Encrypted2EConstraint(RuleConstraint):
    """Enforces a bijection between letters A.. and digits 0..k-1 on the k x k secondary board."""

    rule_id = RuleId.R2E
    is_clue_rule = True

    def __init__(self, game_state: GameState) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted [2E] constraint")
        sec = game_state.secondary_board
        if sec is not None:
            if sec.rows != sec.cols:
                raise UnsatisfiableBoardError(
                    f"Encrypted [2E] secondary board must be square, got {sec.rows}x{sec.cols}"
                )
            self.k = sec.cols
        else:
            self.k = board.rows

        self.clues: list[tuple[int, int]] = []
        self.numeric_clues: list[tuple[int, int]] = []
        present: set[int] = set()
        rows, cols = board.rows, board.cols
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                idx = r * cols + c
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
                    self.clues.append((idx, li))
                    present.add(li)
                elif cell.clue_value is not None:
                    if not (0 <= cell.clue_value <= 8):
                        raise UnsatisfiableBoardError(
                            f"Encrypted [2E] numeric clue {cell.clue_value} at ({r}, {c}) out of range"
                        )
                    self.numeric_clues.append((idx, cell.clue_value))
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
        neigh8 = state.neigh8

        for idx, target in self.numeric_clues:
            m = 0
            u = 0
            for nb in neigh8[idx]:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1
            if m > target or m + u < target:
                return False
            if u > 0:
                if m == target:
                    for nb in neigh8[idx]:
                        if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                            return False
                elif m + u == target:
                    for nb in neigh8[idx]:
                        if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                            return False

        for idx, l_col in self.clues:
            m = 0
            u = 0
            for nb in neigh8[idx]:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1

            # Prune impossible digit assignments for letter l_col
            allowed: list[int] = []
            for d in range(k):
                sidx = d * k + l_col
                if d < m or d > m + u:
                    if sec[sidx] == MINE:
                        return False
                    if sec[sidx] == UNKNOWN:
                        if not state.assign_sec(sidx, SAFE):
                            return False
                elif sec[sidx] != SAFE:
                    allowed.append(d)

            if not allowed:
                return False
            lo_d = allowed[0]
            hi_d = allowed[-1]
            if m > hi_d or m + u < lo_d:
                return False
            if u == 0:
                if m not in allowed:
                    return False
                continue
            if m == hi_d:
                for nb in neigh8[idx]:
                    if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                        return False
            elif m + u == lo_d:
                for nb in neigh8[idx]:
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
        neigh8 = state.neigh8
        for idx, target in self.numeric_clues:
            actual = sum(1 for nb in neigh8[idx] if vals[nb] == MINE)
            if actual != target:
                return False
        for idx, l_col in self.clues:
            actual = sum(1 for nb in neigh8[idx] if vals[nb] == MINE)
            if actual != letter_to_digit[l_col]:
                return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        return choose_bijection_branch(state, self.k, priority_cols=self.present_letters)

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        sec = state.sec_vals
        neigh8 = state.neigh8
        k = self.k
        best_score = 1000
        best_unks: list[int] = []
        for idx, _target in self.numeric_clues:
            unks = [nb for nb in neigh8[idx] if vals[nb] == UNKNOWN]
            if not unks:
                continue
            score = 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        for idx, l_col in self.clues:
            unks = [nb for nb in neigh8[idx] if vals[nb] == UNKNOWN]
            if not unks:
                continue
            allowed = sum(1 for d in range(k) if sec[d * k + l_col] != SAFE)
            score = allowed * 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks
