"""Deterministic trail-based backtracking solver with assumption refutation."""

from __future__ import annotations

from mv2_solver.models import Action, CellState, GameState, Move
from mv2_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
)
from mv2_solver.solver.rules import build_constraints


class SolverEngine:
    """Computes only deterministically provable moves via witness intersection."""

    def __init__(self, default_node_limit: int = 200_000) -> None:
        self.default_node_limit = default_node_limit

    def _init_state(self, game_state: GameState) -> tuple[SolverState, list[RuleConstraint]]:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present in GameState")

        total_mines = game_state.hud.total_mines
        if total_mines is None and game_state.hud.remaining_mines is not None:
            total_mines = game_state.hud.remaining_mines + board.count_state(CellState.FLAG)

        constraints = build_constraints(game_state)
        state = SolverState(board.rows, board.cols, total_mines=total_mines)

        for r in range(board.rows):
            for c in range(board.cols):
                idx = r * board.cols + c
                cell = board.cell(r, c)
                if cell.state == CellState.FLAG:
                    if not state.assign(idx, MINE):
                        raise UnsatisfiableBoardError(f"Conflict assigning flag at ({r}, {c})")
                elif cell.state in (CellState.CLUE, CellState.HIDDEN_CLUE):
                    if not state.assign(idx, SAFE):
                        raise UnsatisfiableBoardError(f"Conflict assigning clue at ({r}, {c})")
                elif cell.state == CellState.UNKNOWN:
                    raise UnsatisfiableBoardError(
                        f"Unrecognized cell at ({r}, {c}) (raw_text={cell.raw_text!r})"
                    )

        if not self._propagate_all(state, constraints):
            raise UnsatisfiableBoardError("Initial board state contradicts active rules")
        return state, constraints

    @staticmethod
    def _propagate_all(state: SolverState, constraints: list[RuleConstraint]) -> bool:
        while True:
            state.changed = False
            for cons in constraints:
                if not cons.propagate(state):
                    return False
            if not state.changed:
                return True

    @staticmethod
    def _check_all(state: SolverState, constraints: list[RuleConstraint]) -> bool:
        return all(cons.check_complete(state) for cons in constraints)

    @staticmethod
    def _choose_branch_var(state: SolverState, constraints: list[RuleConstraint]) -> int:
        # Ask clue and structural constraints for priority candidates
        for cons in constraints:
            cands = cons.priority_branch_candidates(state)
            if cands:
                for idx in cands:
                    if state.vals[idx] == UNKNOWN:
                        return idx
        # Fallback: pick first unknown cell with the most already-assigned 4-neighbors
        best_idx = -1
        best_deg = -1
        vals = state.vals
        neigh4 = state.neigh4
        for i in range(state.n):
            if vals[i] == UNKNOWN:
                deg = sum(1 for nb in neigh4[i] if vals[nb] != UNKNOWN)
                if deg > best_deg:
                    best_deg = deg
                    best_idx = i
        return best_idx

    def solve_feasibility(
        self,
        state: SolverState,
        constraints: list[RuleConstraint],
        assumptions: list[tuple[int, int]] | None = None,
        node_limit: int | None = None,
        prefer_val: int = MINE,
    ) -> tuple[list[int] | None, bool]:
        """Search for one valid complete assignment satisfying assumptions.

        Returns `(witness_vals, timed_out)`. When `timed_out` is True, callers
        MUST NOT treat `None` as a proof of unsatisfiability.
        """
        limit = node_limit if node_limit is not None else self.default_node_limit
        nodes = [0]
        timed_out = [False]
        base_mark = state.mark()

        if assumptions:
            for idx, val in assumptions:
                if not state.assign(idx, val):
                    state.undo_to(base_mark)
                    return None, False
            if not self._propagate_all(state, constraints):
                state.undo_to(base_mark)
                return None, False

        second_val = SAFE if prefer_val == MINE else MINE

        def dfs() -> list[int] | None:
            nodes[0] += 1
            if nodes[0] > limit:
                timed_out[0] = True
                return None
            if state.unknown_count == 0:
                if self._check_all(state, constraints):
                    return state.snapshot()
                return None

            var = self._choose_branch_var(state, constraints)
            if var < 0:
                return None

            for val in (prefer_val, second_val):
                m = state.mark()
                if state.assign(var, val) and self._propagate_all(state, constraints):
                    sol = dfs()
                    if sol is not None:
                        return sol
                    if timed_out[0]:
                        state.undo_to(m)
                        return None
                state.undo_to(m)
            return None

        witness = dfs()
        state.undo_to(base_mark)
        return witness, timed_out[0]

    def find_forced_moves(
        self,
        game_state: GameState,
        find_all: bool = True,
        node_limit: int | None = None,
    ) -> list[Move]:
        """Return deterministically forced moves for all UNREVEALED cells."""
        board = game_state.board
        if board is None:
            return []

        state, constraints = self._init_state(game_state)
        cols = board.cols

        # Collect any cells already forced purely by initial fixpoint propagation
        forced_moves: list[Move] = []
        forced_indices: set[int] = set()
        for r in range(board.rows):
            for c in range(cols):
                idx = r * cols + c
                if board.cell(r, c).state == CellState.UNREVEALED and state.vals[idx] != UNKNOWN:
                    action = Action.FLAG if state.vals[idx] == MINE else Action.REVEAL
                    forced_moves.append(
                        Move(
                            row=r,
                            col=c,
                            action=action,
                            reason="Unit/structural propagation",
                        )
                    )
                    forced_indices.add(idx)

        if forced_moves and not find_all:
            return forced_moves

        unknown_cells = [
            r * cols + c
            for r in range(board.rows)
            for c in range(cols)
            if state.vals[r * cols + c] == UNKNOWN
        ]
        if not unknown_cells:
            return self._sort_moves(forced_moves)

        # Find initial witness solution
        witness0, timed_out = self.solve_feasibility(
            state, constraints, assumptions=None, node_limit=node_limit
        )
        if timed_out:
            return self._sort_moves(forced_moves)
        if witness0 is None:
            raise UnsatisfiableBoardError("No valid solution exists for current board")

        cand_mine = {u for u in unknown_cells if witness0[u] == MINE}
        cand_safe = {u for u in unknown_cells if witness0[u] == SAFE}

        # Order candidates: frontier cells adjacent to revealed clues or flags first
        def frontier_key(idx: int) -> tuple[int, int]:
            has_revealed = any(
                board.cell(nb // cols, nb % cols).state != CellState.UNREVEALED
                for nb in state.neigh8[idx]
            )
            return (0 if has_revealed else 1, idx)

        ordered = sorted(unknown_cells, key=frontier_key)
        for u in ordered:
            if u in cand_mine:
                alt_val = SAFE
                action = Action.FLAG
            elif u in cand_safe:
                alt_val = MINE
                action = Action.REVEAL
            else:
                continue

            alt_witness, alt_to = self.solve_feasibility(
                state,
                constraints,
                assumptions=[(u, alt_val)],
                node_limit=node_limit,
                prefer_val=alt_val,
            )
            if alt_to:
                # Never treat timeout as UNSAT; skip this cell safely
                cand_mine.discard(u)
                cand_safe.discard(u)
                continue

            if alt_witness is not None:
                # Intersect both candidate sets against counterexample witness
                cand_mine = {x for x in cand_mine if alt_witness[x] == MINE}
                cand_safe = {x for x in cand_safe if alt_witness[x] == SAFE}
            else:
                # Proven UNSAT under opposite assumption -> u is forced!
                if u not in forced_indices:
                    r, c = divmod(u, cols)
                    forced_moves.append(
                        Move(
                            row=r,
                            col=c,
                            action=action,
                            reason="Proven by refutation",
                        )
                    )
                    forced_indices.add(u)
                cand_mine.discard(u)
                cand_safe.discard(u)
                if not find_all:
                    return self._sort_moves(forced_moves)

        return self._sort_moves(forced_moves)

    @staticmethod
    def _sort_moves(moves: list[Move]) -> list[Move]:
        # Prefer REVEAL before FLAG (revealing gains information faster), then row-major
        return sorted(
            moves,
            key=lambda m: (0 if m.action == Action.REVEAL else 1, m.row, m.col),
        )
