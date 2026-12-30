"""Rule [2E'] Self-Referential: if clue X sees N mines, cell marked X=N is a mine."""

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
from mv_solver.solver.rules.encrypted_2e import _clue_scope, _matching_counts


class SelfReferential2EPrimeConstraint(RuleConstraint):
    """For every revealed letter clue X (column l_col), if it sees N mines, cell (N, l_col) is a mine.

    Cells on the R x C board carry implicit coordinates X=N where X = chr(ord('A') + col)
    and N = row (0 .. R-1). A letter clue cannot see N >= R mines (since no cell X=N exists).
    """

    rule_id = RuleId.R2E_PRIME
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
            raise UnsatisfiableBoardError(
                "No board present for Self-Referential [2E'] constraint"
            )
        self.rows = board.rows
        self.cols = board.cols
        self.use_deviation = use_deviation
        self.use_deviation_prime = use_deviation_prime
        self.use_modulo = use_modulo
        self.max_d = min(3, self.rows) if use_modulo else self.rows

        # Each entry: (clue_idx, letter_col, scope_list, scope_set)
        self.clues: list[tuple[int, int, list[int], frozenset[int]]] = []
        for r in range(self.rows):
            for c in range(self.cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if not cell.clue_letter or len(cell.clue_letter) != 1:
                    raise UnsatisfiableBoardError(
                        f"Self-Referential [2E'] clue at ({r}, {c}) missing clue_letter "
                        f"(raw_text={cell.raw_text!r})"
                    )
                l_col = ord(cell.clue_letter.upper()) - ord("A")
                if not (0 <= l_col < self.cols):
                    raise UnsatisfiableBoardError(
                        f"Self-Referential [2E'] letter {cell.clue_letter!r} at ({r}, {c}) "
                        f"out of range for cols={self.cols}"
                    )
                idx = r * self.cols + c
                scope = _clue_scope(
                    self.rows, self.cols, r, c, use_deviation, use_deviation_prime
                )
                self.clues.append((idx, l_col, scope, frozenset(scope)))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        cols = self.cols
        max_d = self.max_d
        use_modulo = self.use_modulo

        for _idx, l_col, scope, scope_set in self.clues:
            m = 0
            u = 0
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1

            feasible_targets: list[int] = []
            allowed_counts: set[int] = set()
            for d in range(max_d):
                t = d * cols + l_col
                vt = vals[t]
                if vt == SAFE:
                    continue
                # Account for self-coupling if target cell `t` is itself an UNKNOWN neighbor
                if vt == UNKNOWN and t in scope_set:
                    counts_d = _matching_counts(m + 1, u - 1, d, use_modulo)
                else:
                    counts_d = _matching_counts(m, u, d, use_modulo)
                if counts_d:
                    feasible_targets.append(t)
                    allowed_counts.update(counts_d)

            if not feasible_targets or not allowed_counts:
                return False

            if len(feasible_targets) == 1:
                t_only = feasible_targets[0]
                if vals[t_only] == UNKNOWN:
                    if not state.assign(t_only, MINE):
                        return False
                    # Re-enter fixpoint so m/u and other clues see the new mine immediately
                    return True

            lo = min(allowed_counts)
            hi = max(allowed_counts)
            if m > hi or m + u < lo:
                return False
            if u == 0:
                if m not in allowed_counts:
                    return False
                continue
            if m == hi:
                for nb in scope:
                    if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                        return False
            elif m + u == lo:
                for nb in scope:
                    if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                        return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        rows = self.rows
        cols = self.cols
        use_modulo = self.use_modulo
        for _idx, l_col, scope, _scope_set in self.clues:
            cnt = sum(1 for nb in scope if vals[nb] == MINE)
            if use_modulo:
                cnt %= 3
            if not (0 <= cnt < rows):
                return False
            if vals[cnt * cols + l_col] != MINE:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        cols = self.cols
        max_d = self.max_d
        use_modulo = self.use_modulo
        best_key = (1000, 1000)
        best_cands: list[int] = []
        for _idx, l_col, scope, scope_set in self.clues:
            m = 0
            unks: list[int] = []
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    unks.append(nb)
            u = len(unks)
            if u == 0:
                continue
            feas_t: list[int] = []
            for d in range(max_d):
                t = d * cols + l_col
                vt = vals[t]
                if vt == SAFE:
                    continue
                if vt == UNKNOWN and t in scope_set:
                    ok = bool(_matching_counts(m + 1, u - 1, d, use_modulo))
                else:
                    ok = bool(_matching_counts(m, u, d, use_modulo))
                if ok:
                    feas_t.append(t)
            key = (len(feas_t), u)
            if key < best_key:
                best_key = key
                best_cands = unks
        return best_cands
