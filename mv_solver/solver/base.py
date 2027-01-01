"""Base solver state with O(1) trail-based undo and RuleConstraint ABC."""

from __future__ import annotations

from abc import ABC, abstractmethod

from mv_solver.models import GameState, RuleId

UNKNOWN = -1
SAFE = 0
MINE = 1
TERT_TRAIL_OFFSET = 1 << 20


class SolverError(Exception):
    """Base error raised by the solver package."""


class UnsupportedRuleError(SolverError):
    """Raised when a board uses a rule not yet implemented."""


class UnsatisfiableBoardError(SolverError):
    """Raised when no valid mine configuration satisfies the parsed board."""


class SolverAbortedError(SolverError):
    """Raised when the solver is aborted mid-search by the user."""


class SolverState:
    """Mutable assignment state with fast trail-based undo for backtracking."""

    def __init__(
        self,
        rows: int,
        cols: int,
        total_mines: int | None = None,
        sec_rows: int = 0,
        sec_cols: int = 0,
        tert_rows: int = 0,
        tert_cols: int = 0,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.n = rows * cols
        self.total_mines = total_mines
        self.vals: list[int] = [UNKNOWN] * self.n
        self.mine_count = 0
        self.safe_count = 0
        self.mine_mask = 0
        self.safe_mask = 0
        self.all_mask = (1 << self.n) - 1
        not_c0 = 0
        not_cl = 0
        for r in range(rows):
            base = r * cols
            for c in range(cols):
                bit = 1 << (base + c)
                if c > 0:
                    not_c0 |= bit
                if c < cols - 1:
                    not_cl |= bit
        self.not_col0_mask = not_c0
        self.not_col_last_mask = not_cl

        # Optional secondary board binary matrix (-1=UNKNOWN, 0=REJECTED, 1=LOCKED)
        self.sec_rows = sec_rows
        self.sec_cols = sec_cols
        self.sec_n = sec_rows * sec_cols
        self.sec_vals: list[int] = [UNKNOWN] * self.sec_n
        self.sec_locked_count = 0
        self.sec_rejected_count = 0
        self.sec_mine_mask = 0
        self.sec_safe_mask = 0
        self.sec_all_mask = (1 << self.sec_n) - 1
        self.sec_change_seq: int = 0
        self._sec_bij_clean_seq: int = -1
        self._sec_bij_clean_k: int = 0
        self._sec_bij_clean_deg: int = 0

        # Optional tertiary board binary matrix (-1=UNKNOWN, 0=REJECTED, 1=LOCKED)
        self.tert_rows = tert_rows
        self.tert_cols = tert_cols
        self.tert_n = tert_rows * tert_cols
        self.tert_vals: list[int] = [UNKNOWN] * self.tert_n
        self.tert_locked_count = 0
        self.tert_rejected_count = 0
        self.tert_mine_mask = 0
        self.tert_safe_mask = 0
        self.tert_all_mask = (1 << self.tert_n) - 1
        self.tert_change_seq: int = 0
        self._tert_bij_clean_seq: int = -1
        self._tert_bij_clean_k: int = 0
        self._tert_bij_clean_deg: int = 0

        # Trail encodes primary indices as `idx >= 0`, secondary as `~sidx`,
        # and tertiary as `~(TERT_TRAIL_OFFSET + tidx)`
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

    @property
    def tert_unknown_count(self) -> int:
        return self.tert_n - self.tert_locked_count - self.tert_rejected_count

    def mark(self) -> int:
        return len(self.trail)

    def undo_to(self, mark: int) -> None:
        trail = self.trail
        vals = self.vals
        sec_vals = self.sec_vals
        tert_vals = self.tert_vals
        while len(trail) > mark:
            entry = trail.pop()
            if entry >= 0:
                v = vals[entry]
                vals[entry] = UNKNOWN
                if v == MINE:
                    self.mine_count -= 1
                    self.mine_mask ^= 1 << entry
                elif v == SAFE:
                    self.safe_count -= 1
                    self.safe_mask ^= 1 << entry
            else:
                raw = ~entry
                if raw < TERT_TRAIL_OFFSET:
                    sv = sec_vals[raw]
                    sec_vals[raw] = UNKNOWN
                    if sv == MINE:
                        self.sec_locked_count -= 1
                        self.sec_mine_mask ^= 1 << raw
                    elif sv == SAFE:
                        self.sec_rejected_count -= 1
                        self.sec_safe_mask ^= 1 << raw
                    self.sec_change_seq += 1
                else:
                    tidx = raw - TERT_TRAIL_OFFSET
                    tv = tert_vals[tidx]
                    tert_vals[tidx] = UNKNOWN
                    if tv == MINE:
                        self.tert_locked_count -= 1
                        self.tert_mine_mask ^= 1 << tidx
                    elif tv == SAFE:
                        self.tert_rejected_count -= 1
                        self.tert_safe_mask ^= 1 << tidx
                    self.tert_change_seq += 1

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
        bit = 1 << idx
        if val == MINE:
            self.mine_count += 1
            self.mine_mask |= bit
        else:
            self.safe_count += 1
            self.safe_mask |= bit
        return True

    def flood4(self, seed: int, allowed: int) -> int:
        """4-connected bitmask flood-fill starting from `seed` within `allowed`."""
        vis = seed & allowed
        f = vis
        cols = self.cols
        not_c0 = self.not_col0_mask
        not_cl = self.not_col_last_mask
        all_m = self.all_mask
        while f:
            nxt = (
                ((f << 1) & not_c0)
                | ((f >> 1) & not_cl)
                | ((f << cols) & all_m)
                | (f >> cols)
            ) & allowed & ~vis
            vis |= nxt
            f = nxt
        return vis

    def flood8(self, seed: int, allowed: int) -> int:
        """8-connected bitmask flood-fill starting from `seed` within `allowed`."""
        vis = seed & allowed
        f = vis
        cols = self.cols
        not_c0 = self.not_col0_mask
        not_cl = self.not_col_last_mask
        all_m = self.all_mask
        while f:
            horiz = f | ((f << 1) & not_c0) | ((f >> 1) & not_cl)
            nxt = (
                horiz | ((horiz << cols) & all_m) | (horiz >> cols)
            ) & allowed & ~vis
            vis |= nxt
            f = nxt
        return vis

    def expand4(self, mask: int) -> int:
        """Return 4-neighbors of all bits in `mask`."""
        cols = self.cols
        return (
            ((mask << 1) & self.not_col0_mask)
            | ((mask >> 1) & self.not_col_last_mask)
            | ((mask << cols) & self.all_mask)
            | (mask >> cols)
        )

    def expand8(self, mask: int) -> int:
        """Return 8-neighbors (plus `mask` itself) of all bits in `mask`."""
        cols = self.cols
        horiz = mask | ((mask << 1) & self.not_col0_mask) | ((mask >> 1) & self.not_col_last_mask)
        return (horiz | ((horiz << cols) & self.all_mask) | (horiz >> cols)) & ~mask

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
        self.sec_change_seq += 1
        bit = 1 << sidx
        if val == MINE:
            self.sec_locked_count += 1
            self.sec_mine_mask |= bit
        else:
            self.sec_rejected_count += 1
            self.sec_safe_mask |= bit
        return True

    def assign_tert(self, tidx: int, val: int) -> bool:
        """Assign tertiary cell `tidx` to REJECTED (0) or LOCKED (1). Returns False on conflict."""
        cur = self.tert_vals[tidx]
        if cur == val:
            return True
        if cur != UNKNOWN:
            return False
        self.tert_vals[tidx] = val
        self.trail.append(~(TERT_TRAIL_OFFSET + tidx))
        self.changed = True
        self.tert_change_seq += 1
        bit = 1 << tidx
        if val == MINE:
            self.tert_locked_count += 1
            self.tert_mine_mask |= bit
        else:
            self.tert_rejected_count += 1
            self.tert_safe_mask |= bit
        return True

    def snapshot(self) -> list[int]:
        return list(self.vals)

    def snapshot_sec(self) -> list[int]:
        return list(self.sec_vals)

    def snapshot_tert(self) -> list[int]:
        return list(self.tert_vals)


class RuleConstraint(ABC):
    """Interface for composable Minesweeper Variants rule constraints."""

    rule_id: RuleId
    is_clue_rule: bool = False
    is_expensive: bool = False
    prefer_safe_branching: bool = False
    branch_priority_penalty: int = 0

    @abstractmethod
    def propagate(self, state: SolverState) -> bool:
        """Propagate forced assignments onto `state`. Return False on contradiction."""

    @abstractmethod
    def check_complete(self, state: SolverState) -> bool:
        """Verify a fully assigned board satisfies this constraint."""

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        """Optional heuristic ordering of UNKNOWN primary cell indices to branch on next."""
        return []

    def branch_priority_score(self, state: SolverState, unks: list[int]) -> int:
        """MRV score used by SolverEngine._choose_branch_var (lower is preferred)."""
        return len(unks) + self.branch_priority_penalty

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        """Optional heuristic ordering of UNKNOWN secondary cell indices to branch on next."""
        return []

    def priority_tert_branch_candidates(self, state: SolverState) -> list[int]:
        """Optional heuristic ordering of UNKNOWN tertiary cell indices to branch on next."""
        return []


def build_clue_list(game_state: GameState) -> list[tuple[int, int]]:
    """Extract (cell_index, clue_value) pairs for CellState.CLUE cells."""
    from mv_solver.models import CellState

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
