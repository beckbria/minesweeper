"""Base solver state with O(1) trail-based undo and RuleConstraint ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod

from mv2_solver.models import GameState, RuleId

UNKNOWN = -1
SAFE = 0
MINE = 1


class SolverError(Exception):
    """Base error raised by the solver package."""


class UnsupportedRuleError(SolverError):
    """Raised when a board uses a rule not yet implemented."""


class UnsatisfiableBoardError(SolverError):
    """Raised when no valid mine configuration satisfies the parsed board."""


class SolverState:
    """Mutable assignment state with fast trail-based undo for backtracking."""

    def __init__(
        self,
        rows: int,
        cols: int,
        total_mines: int | None = None,
        sec_rows: int = 0,
        sec_cols: int = 0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.n = rows * cols
        self.total_mines = total_mines
        self.vals: list[int] = [UNKNOWN] * self.n
        self.mine_count = 0
        self.safe_count = 0

        # Optional secondary board binary matrix (-1=UNKNOWN, 0=REJECTED, 1=LOCKED)
        self.sec_rows = sec_rows
        self.sec_cols = sec_cols
        self.sec_n = sec_rows * sec_cols
        self.sec_vals: list[int] = [UNKNOWN] * self.sec_n
        self.sec_locked_count = 0
        self.sec_rejected_count = 0

        # Trail encodes primary indices as `idx >= 0`, secondary indices as `~sidx < 0`
        self.trail: list[int] = []
        self.changed = False

        # Precompute 4- and 8-neighbor index lists
        self.neigh4: list[list[int]] = [[] for _ in range(self.n)]
        self.neigh8: list[list[int]] = [[] for _ in range(self.n)]
        for r in range(rows):
            for c in range(cols):
                idx = r * cols + c
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        self.neigh4[idx].append(nr * cols + nc)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        if dr == 0 and dc == 0:
                            continue
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < rows and 0 <= nc < cols:
                            self.neigh8[idx].append(nr * cols + nc)

    @property
    def unknown_count(self) -> int:
        return self.n - self.mine_count - self.safe_count

    @property
    def sec_unknown_count(self) -> int:
        return self.sec_n - self.sec_locked_count - self.sec_rejected_count

    def mark(self) -> int:
        return len(self.trail)

    def undo_to(self, mark: int) -> None:
        trail = self.trail
        vals = self.vals
        sec_vals = self.sec_vals
        while len(trail) > mark:
            entry = trail.pop()
            if entry >= 0:
                v = vals[entry]
                vals[entry] = UNKNOWN
                if v == MINE:
                    self.mine_count -= 1
                elif v == SAFE:
                    self.safe_count -= 1
            else:
                sidx = ~entry
                sv = sec_vals[sidx]
                sec_vals[sidx] = UNKNOWN
                if sv == MINE:
                    self.sec_locked_count -= 1
                elif sv == SAFE:
                    self.sec_rejected_count -= 1

    def assign(self, idx: int, val: int) -> bool:
        """Assign cell `idx` to SAFE (0) or MINE (1). Returns False on conflict."""
        cur = self.vals[idx]
        if cur == val:
            return True
        if cur != UNKNOWN:
            return False
        self.vals[idx] = val
        self.trail.append(idx)
        self.changed = True
        if val == MINE:
            self.mine_count += 1
        else:
            self.safe_count += 1
        return True

    def assign_sec(self, sidx: int, val: int) -> bool:
        """Assign secondary cell `sidx` to REJECTED (0) or LOCKED (1). Returns False on conflict."""
        cur = self.sec_vals[sidx]
        if cur == val:
            return True
        if cur != UNKNOWN:
            return False
        self.sec_vals[sidx] = val
        self.trail.append(~sidx)
        self.changed = True
        if val == MINE:
            self.sec_locked_count += 1
        else:
            self.sec_rejected_count += 1
        return True

    def snapshot(self) -> list[int]:
        return list(self.vals)

    def snapshot_sec(self) -> list[int]:
        return list(self.sec_vals)


class RuleConstraint(ABC):
    """Interface for composable Minesweeper Variants rule constraints."""

    rule_id: RuleId
    is_clue_rule: bool = False

    @abstractmethod
    def propagate(self, state: SolverState) -> bool:
        """Propagate forced assignments onto `state`. Return False on contradiction."""

    @abstractmethod
    def check_complete(self, state: SolverState) -> bool:
        """Verify a fully assigned board satisfies this constraint."""

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        """Optional heuristic ordering of UNKNOWN primary cell indices to branch on next."""
        return []

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        """Optional heuristic ordering of UNKNOWN secondary cell indices to branch on next."""
        return []


def build_clue_list(game_state: GameState) -> list[tuple[int, int]]:
    """Extract (cell_index, clue_value) pairs for CellState.CLUE cells."""
    from mv2_solver.models import CellState

    board = game_state.board
    if board is None:
        return []
    out: list[tuple[int, int]] = []
    for r in range(board.rows):
        for c in range(board.cols):
            cell = board.cell(r, c)
            if cell.state == CellState.CLUE and cell.clue_value is not None:
                out.append((r * board.cols + c, cell.clue_value))
    return out
