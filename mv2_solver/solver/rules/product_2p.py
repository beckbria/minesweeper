"""Rule [2P] Product: clues give the product of distances to the nearest two mines."""

from __future__ import annotations

from collections import defaultdict

from mv2_solver.models import CellState, GameState, RuleId
from mv2_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
)


class Product2PConstraint(RuleConstraint):
    """Exact squared-distance ring constraint for `[2P]` Product clues."""

    rule_id = RuleId.R2P
    is_clue_rule = True

    def __init__(self, game_state: GameState) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Product [2P] constraint")
        rows, cols = board.rows, board.cols
        # Each entry: (clue_idx, product_sq, rings[list[list[int]]], valid_pairs[(k1, k2)])
        self.clues: list[tuple[int, int, list[list[int]], list[tuple[int, int]]]] = []
        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.product_sq is None:
                    raise UnsatisfiableBoardError(
                        f"Product [2P] clue at ({r}, {c}) missing product_sq (raw_text={cell.raw_text!r})"
                    )
                by_dist: dict[int, list[int]] = defaultdict(list)
                for rr in range(rows):
                    for cc in range(cols):
                        if rr == r and cc == c:
                            continue
                        d2 = (rr - r) ** 2 + (cc - c) ** 2
                        by_dist[d2].append(rr * cols + cc)
                dists = sorted(by_dist.keys())
                rings = [by_dist[d] for d in dists]
                valid_pairs: list[tuple[int, int]] = []
                for k1 in range(len(dists)):
                    d1 = dists[k1]
                    for k2 in range(k1, len(dists)):
                        if d1 * dists[k2] != cell.product_sq:
                            continue
                        if k1 == k2 and len(rings[k1]) < 2:
                            continue
                        valid_pairs.append((k1, k2))
                if not valid_pairs:
                    raise UnsatisfiableBoardError(
                        f"Product [2P] clue {cell.raw_text!r} (sq={cell.product_sq}) at ({r}, {c}) is unachievable"
                    )
                self.clues.append((r * cols + c, cell.product_sq, rings, valid_pairs))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        for _idx, _psq, rings, valid_pairs in self.clues:
            m_rings = len(rings)
            r_m = [0] * m_rings
            r_u = [0] * m_rings
            for k, cells in enumerate(rings):
                mc = 0
                uc = 0
                for ci in cells:
                    v = vals[ci]
                    if v == MINE:
                        mc += 1
                    elif v == UNKNOWN:
                        uc += 1
                r_m[k] = mc
                r_u[k] = uc

            # Prefix sums of mines for O(1) inner emptiness checks
            pref_m = [0] * (m_rings + 1)
            for k in range(m_rings):
                pref_m[k + 1] = pref_m[k] + r_m[k]

            feasible: list[tuple[int, int]] = []
            for k1, k2 in valid_pairs:
                if pref_m[k1] != 0:
                    continue
                if k1 == k2:
                    if r_m[k1] + r_u[k1] >= 2:
                        feasible.append((k1, k2))
                else:
                    if (
                        r_m[k1] <= 1 <= r_m[k1] + r_u[k1]
                        and (pref_m[k2] - pref_m[k1 + 1]) == 0
                        and r_m[k2] + r_u[k2] >= 1
                    ):
                        feasible.append((k1, k2))
            if not feasible:
                return False

            max_k2 = max(k2 for _k1, k2 in feasible)
            for j in range(max_k2 + 1):
                if r_u[j] == 0:
                    continue
                ub = 0
                lb = 100
                ring_cap = len(rings[j])
                for k1, k2 in feasible:
                    if j < k1 or (k1 < j < k2):
                        cap = 0
                        req = 0
                    elif k1 == k2 == j:
                        cap = ring_cap
                        req = 2
                    elif j == k1:
                        cap = 1
                        req = 1
                    elif j == k2:
                        cap = ring_cap
                        req = 1
                    else:
                        cap = ring_cap
                        req = 0
                    if cap > ub:
                        ub = cap
                    if req < lb:
                        lb = req

                if ub == 0:
                    for ci in rings[j]:
                        if vals[ci] == UNKNOWN and not state.assign(ci, SAFE):
                            return False
                elif ub == 1 and r_m[j] == 1:
                    for ci in rings[j]:
                        if vals[ci] == UNKNOWN and not state.assign(ci, SAFE):
                            return False
                elif lb > 0 and r_m[j] + r_u[j] == lb:
                    for ci in rings[j]:
                        if vals[ci] == UNKNOWN and not state.assign(ci, MINE):
                            return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        cols = self.cols if hasattr(self, "cols") else state.cols
        for idx, psq, _rings, _pairs in self.clues:
            r, c = divmod(idx, cols)
            d1 = 1_000_000
            d2 = 1_000_000
            for i in range(state.n):
                if vals[i] == MINE:
                    rr, cc = divmod(i, cols)
                    d = (rr - r) ** 2 + (cc - c) ** 2
                    if d < d1:
                        d2 = d1
                        d1 = d
                    elif d < d2:
                        d2 = d
            if d2 == 1_000_000:
                return False
            if d1 * d2 != psq:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 1000
        best_unks: list[int] = []
        for _idx, _psq, rings, valid_pairs in self.clues:
            max_k = max(k2 for _k1, k2 in valid_pairs)
            for j in range(max_k + 1):
                unks = [ci for ci in rings[j] if vals[ci] == UNKNOWN]
                if unks and len(unks) < best_len:
                    best_len = len(unks)
                    best_unks = unks
        return best_unks
