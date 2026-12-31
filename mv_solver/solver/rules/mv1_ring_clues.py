"""MV1 cyclic 8-neighbor ring clue rules: [P] Partition, [W] Wall, [W'] Longest Wall."""

from __future__ import annotations

from mv_solver.models import RuleId
from mv_solver.solver.base import MINE, SAFE, UNKNOWN, RuleConstraint, SolverState

# Clockwise 8-neighbor ring around a clue cell.
_RING_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
)


def _cyclic_runs(mask: int) -> tuple[int, ...]:
    """Return sorted run lengths of consecutive 1-bits on an 8-bit cyclic ring."""
    if mask == 0:
        return (0,)
    if mask == 0xFF:
        return (8,)
    bits = [(mask >> i) & 1 for i in range(8)]
    # Start at any 0-bit so no run wraps across the scan boundary.
    start = bits.index(0)
    runs: list[int] = []
    cur = 0
    for k in range(8):
        b = bits[(start + k) & 7]
        if b:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    runs.sort()
    return tuple(runs)


RING_WALL: list[tuple[int, ...]] = [_cyclic_runs(m) for m in range(256)]
RING_PARTITION: list[int] = [0 if m == 0 else len(RING_WALL[m]) for m in range(256)]
RING_LONGEST: list[int] = [max(RING_WALL[m]) for m in range(256)]
VALID_WALL_TUPLES: frozenset[tuple[int, ...]] = frozenset(RING_WALL)


def _build_ring_entries(
    rows: int,
    cols: int,
    clues: list[tuple[int, object]],
    match_fn,
) -> list[tuple[list[int], list[int]]]:
    """Build `(ring_cells_8_or_neg1, valid_masks)` entries for each clue."""
    entries: list[tuple[list[int], list[int]]] = []
    for idx, target in clues:
        r, c = divmod(idx, cols)
        ring_cells: list[int] = []
        oob_mask = 0
        for bit, (dr, dc) in enumerate(_RING_OFFSETS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                ring_cells.append(nr * cols + nc)
            else:
                ring_cells.append(-1)
                oob_mask |= 1 << bit
        valid_masks = [
            m for m in range(256) if (m & oob_mask) == 0 and match_fn(m, target)
        ]
        entries.append((ring_cells, valid_masks))
    return entries


class _RingMaskClueConstraint(RuleConstraint):
    """Exact generalized arc consistency over the 256 possible 8-neighbor bitmasks."""

    is_clue_rule = True

    def __init__(self, entries: list[tuple[list[int], list[int]]]) -> None:
        self.entries = entries

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        for ring_cells, valid_masks in self.entries:
            req_ones = 0
            req_zeros = 0
            unk_mask = 0
            for bit in range(8):
                ci = ring_cells[bit]
                if ci < 0:
                    continue
                v = vals[ci]
                if v == MINE:
                    req_ones |= 1 << bit
                elif v == SAFE:
                    req_zeros |= 1 << bit
                else:
                    unk_mask |= 1 << bit
            req_known = req_ones | req_zeros
            and_all = 0xFF
            or_all = 0
            matched = False
            for m in valid_masks:
                if (m & req_known) == req_ones:
                    matched = True
                    and_all &= m
                    or_all |= m
            if not matched:
                return False
            if unk_mask:
                force_mine = and_all & unk_mask
                force_safe = (~or_all) & unk_mask
                if force_mine:
                    for bit in range(8):
                        if force_mine & (1 << bit):
                            if not state.assign(ring_cells[bit], MINE):
                                return False
                if force_safe:
                    for bit in range(8):
                        if force_safe & (1 << bit):
                            if not state.assign(ring_cells[bit], SAFE):
                                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        for ring_cells, valid_masks in self.entries:
            mask = 0
            for bit in range(8):
                ci = ring_cells[bit]
                if ci >= 0 and vals[ci] == MINE:
                    mask |= 1 << bit
            if mask not in valid_masks:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_count = 1000
        best_unks: list[int] = []
        for ring_cells, valid_masks in self.entries:
            req_ones = 0
            req_zeros = 0
            unks: list[int] = []
            for bit in range(8):
                ci = ring_cells[bit]
                if ci < 0:
                    continue
                v = vals[ci]
                if v == MINE:
                    req_ones |= 1 << bit
                elif v == SAFE:
                    req_zeros |= 1 << bit
                else:
                    unks.append(ci)
            if not unks:
                continue
            req_known = req_ones | req_zeros
            cnt = 0
            for m in valid_masks:
                if (m & req_known) == req_ones:
                    cnt += 1
                    if cnt >= best_count:
                        break
            if cnt < best_count:
                best_count = cnt
                best_unks = unks
        return best_unks


class PartitionPConstraint(_RingMaskClueConstraint):
    """MV1 `[P]` Partition: count of consecutive mine runs on the cyclic 8-ring."""

    rule_id = RuleId.P
    branch_priority_penalty = 2

    def __init__(
        self, rows: int, cols: int, clues: list[tuple[int, int]], *, liar: bool = False
    ) -> None:
        if liar:
            self.branch_priority_penalty = 4
        match_fn = (
            (lambda m, t: abs(RING_PARTITION[m] - t) == 1)
            if liar
            else (lambda m, t: RING_PARTITION[m] == t)
        )
        entries = _build_ring_entries(rows, cols, clues, match_fn)
        super().__init__(entries)


class WallWConstraint(_RingMaskClueConstraint):
    """MV1 `[W]` Wall: sorted lengths of consecutive mine runs on the cyclic 8-ring."""

    rule_id = RuleId.W

    def __init__(
        self, rows: int, cols: int, clues: list[tuple[int, tuple[int, ...]]]
    ) -> None:
        entries = _build_ring_entries(
            rows,
            cols,
            [(idx, tuple(sorted(wt))) for idx, wt in clues],
            lambda m, t: RING_WALL[m] == t,
        )
        super().__init__(entries)


class LongestWallWPrimeConstraint(_RingMaskClueConstraint):
    """MV1 `[W']` Longest Wall: max length of consecutive mine run on the cyclic 8-ring."""

    rule_id = RuleId.W_PRIME
    branch_priority_penalty = 2

    def __init__(
        self, rows: int, cols: int, clues: list[tuple[int, int]], *, liar: bool = False
    ) -> None:
        if liar:
            self.branch_priority_penalty = 4
        match_fn = (
            (lambda m, t: abs(RING_LONGEST[m] - t) == 1)
            if liar
            else (lambda m, t: RING_LONGEST[m] == t)
        )
        entries = _build_ring_entries(rows, cols, clues, match_fn)
        super().__init__(entries)
