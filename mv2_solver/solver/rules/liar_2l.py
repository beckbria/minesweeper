"""Rule [2L] Liar: each row and column has exact 1 liar (±1 off from actual count)."""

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


class Liar2LConstraint(RuleConstraint):
    """Exact 1 liar per row and column; a liar clue is actual+1 or actual-1."""

    rule_id = RuleId.R2L
    is_clue_rule = True

    def __init__(self, game_state: GameState) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar [2L] constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.k = board.rows
        self.clues: list[tuple[int, int]] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None or not (0 <= cell.clue_value <= 8):
                    raise UnsatisfiableBoardError(
                        f"Liar [2L] clue at ({r}, {c}) invalid value {cell.clue_value!r}"
                    )
                self.clues.append((r * self.k + c, cell.clue_value))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)

    @staticmethod
    def _unit_prop(state: SolverState, nbs: list[int], target: int, m: int, u: int) -> bool:
        if m > target or m + u < target:
            return False
        if u == 0:
            return True
        vals = state.vals
        if m == target:
            for nb in nbs:
                if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                    return False
        elif m + u == target:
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

        # 3. Clue propagation coupled with liar flag
        neigh8 = state.neigh8
        for idx, target in self.clues:
            nbs = neigh8[idx]
            deg = len(nbs)
            m = 0
            u = 0
            for nb in nbs:
                v = vals[nb]
                if v == MINE:
                    m += 1
                elif v == UNKNOWN:
                    u += 1

            truth_ok = m <= target <= m + u
            liar_targets = [
                t for t in (target - 1, target + 1) if 0 <= t <= deg and m <= t <= m + u
            ]
            liar_ok = bool(liar_targets)
            sv = sec[idx]

            if sv == SAFE:  # Truth-teller
                if not truth_ok:
                    return False
                if not self._unit_prop(state, nbs, target, m, u):
                    return False
            elif sv == MINE:  # Liar
                if not liar_ok:
                    return False
                if len(liar_targets) == 1:
                    if not self._unit_prop(state, nbs, liar_targets[0], m, u):
                        return False
                else:
                    # Both target-1 and target+1 are feasible
                    if u > 0:
                        if m == target + 1:
                            for nb in nbs:
                                if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                                    return False
                        elif m + u == target - 1:
                            for nb in nbs:
                                if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                                    return False
            else:  # UNKNOWN liar status
                if not truth_ok and not liar_ok:
                    return False
                if not truth_ok:
                    if not state.assign_sec(idx, MINE):
                        return False
                    return True
                if not liar_ok:
                    if not state.assign_sec(idx, SAFE):
                        return False
                    return True
                lo = max(0, target - 1)
                hi = min(deg, target + 1)
                if u > 0:
                    if m == hi:
                        for nb in nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                                return False
                    elif m + u == lo:
                        for nb in nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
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
        neigh8 = state.neigh8
        for idx, target in self.clues:
            actual = sum(1 for nb in neigh8[idx] if vals[nb] == MINE)
            if sec[idx] == SAFE:
                if actual != target:
                    return False
            else:
                if abs(actual - target) != 1:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        return choose_bijection_branch(
            state,
            self.k,
            priority_cols=self.clue_cols,
            priority_rows=self.clue_rows,
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        sec = state.sec_vals
        neigh8 = state.neigh8
        best_score = 1000
        best_unks: list[int] = []
        for idx, _target in self.clues:
            unks = [nb for nb in neigh8[idx] if vals[nb] == UNKNOWN]
            if not unks:
                continue
            status_pen = 0 if sec[idx] != UNKNOWN else 5
            score = status_pen + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks
