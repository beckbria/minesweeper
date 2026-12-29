"""Rule [2X] Cross: unordered (colored, uncolored) mine counts in surrounding 8 cells."""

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


class Cross2XConstraint(RuleConstraint):
    """Each clue `(a, b)` gives mine counts in colored and uncolored 8-neighbors (unordered)."""

    rule_id = RuleId.R2X
    is_clue_rule = True

    def __init__(self, game_state: GameState) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Cross [2X] constraint")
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
                colored_nbs: list[int] = []
                uncolored_nbs: list[int] = []
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            nidx = nr * cols + nc
                            if board.cell(nr, nc).colored:
                                colored_nbs.append(nidx)
                            else:
                                uncolored_nbs.append(nidx)
                self.clues.append((colored_nbs, uncolored_nbs, a, b))

    @staticmethod
    def _unit_prop(state: SolverState, group: list[int], target: int, m: int, u: int) -> bool:
        if m > target or m + u < target:
            return False
        if u == 0:
            return True
        vals = state.vals
        if m == target:
            for nb in group:
                if vals[nb] == UNKNOWN:
                    if not state.assign(nb, SAFE):
                        return False
        elif m + u == target:
            for nb in group:
                if vals[nb] == UNKNOWN:
                    if not state.assign(nb, MINE):
                        return False
        return True

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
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

            opt1 = (c_m <= a <= c_m + c_u) and (u_m <= b <= u_m + u_u)
            opt2 = (c_m <= b <= c_m + c_u) and (u_m <= a <= u_m + u_u)
            if not opt1 and not opt2:
                return False

            if a == b or opt1 != opt2:
                tc, tu = (a, b) if opt1 else (b, a)
                if not self._unit_prop(state, c_nbs, tc, c_m, c_u):
                    return False
                if not self._unit_prop(state, u_nbs, tu, u_m, u_u):
                    return False
            else:
                lo, hi = (a, b) if a < b else (b, a)
                # Shared bounds across both branches
                if c_u > 0:
                    if c_m == hi:
                        for nb in c_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                                return False
                    elif c_m + c_u == lo:
                        for nb in c_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                                return False
                if u_u > 0:
                    if u_m == hi:
                        for nb in u_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                                return False
                    elif u_m + u_u == lo:
                        for nb in u_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                                return False
                # Total sum across C ∪ U is always a + b (invariant to branch ordering)
                tot = a + b
                tm = c_m + u_m
                tu_all = c_u + u_u
                if tm > tot or tm + tu_all < tot:
                    return False
                if tu_all > 0:
                    if tm == tot:
                        for nb in c_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                                return False
                        for nb in u_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                                return False
                    elif tm + tu_all == tot:
                        for nb in c_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                                return False
                        for nb in u_nbs:
                            if vals[nb] == UNKNOWN and not state.assign(nb, MINE):
                                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for c_nbs, u_nbs, a, b in self.clues:
            cm = sum(1 for nb in c_nbs if vals[nb] == MINE)
            um = sum(1 for nb in u_nbs if vals[nb] == MINE)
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
