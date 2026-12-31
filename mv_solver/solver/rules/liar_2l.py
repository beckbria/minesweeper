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
    propagate_bijection,
)
from mv_solver.solver.rules.encrypted_2e import _clue_scope, _matching_counts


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
        self.clues: list[tuple[int, int, list[int]]] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        max_clue = 3 if use_modulo else 8
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None or not (0 <= cell.clue_value <= max_clue):
                    raise UnsatisfiableBoardError(
                        f"Liar [2L] clue at ({r}, {c}) invalid value {cell.clue_value!r}"
                    )
                scope = _clue_scope(self.k, self.k, r, c, use_deviation, use_deviation_prime)
                self.clues.append((r * self.k + c, cell.clue_value, scope))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)
        self._clue_indices = [idx for idx, _val, _scope in self.clues]

    @staticmethod
    def _prop_bounds(state: SolverState, nbs: list[int], lo: int, hi: int, m: int, u: int) -> bool:
        if m > hi or m + u < lo:
            return False
        if u == 0:
            return True
        vals = state.vals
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
        k = self.k
        n = state.n
        vals = state.vals
        sec = state.sec_vals

        # 1. Exclusivity: a mine cell can never be a liar, and a liar cell must be safe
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

        # 2. Exact 1 liar per row and per column (AllDifferent / bipartite matching)
        prev_mark = state.mark()
        if not propagate_bijection(state, k):
            return False
        if state.mark() > prev_mark:
            return True

        # 3. Clue propagation coupled with liar/non-liar flag
        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        use_modulo = self.use_modulo
        for idx, target, nbs in self.clues:
            deg = len(nbs)
            m = 0
            u = 0
            for nb in nbs:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1

            truth_counts = _matching_counts(m, u, target, use_modulo)
            max_domain = 2 if use_modulo else deg
            liar_counts_set: set[int] = set()
            for t_cand in (target - 1, target + 1):
                if 0 <= t_cand <= max_domain:
                    liar_counts_set.update(_matching_counts(m, u, t_cand, use_modulo))
            liar_counts = sorted(liar_counts_set)

            sv = sec[idx]
            if sv == truth_val:  # Truth-teller
                if not truth_counts:
                    return False
                if not self._prop_bounds(state, nbs, truth_counts[0], truth_counts[-1], m, u):
                    return False
            elif sv == liar_val:  # Liar
                if not liar_counts:
                    return False
                if not self._prop_bounds(state, nbs, liar_counts[0], liar_counts[-1], m, u):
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
                if not self._prop_bounds(state, nbs, lo, hi, m, u):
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
