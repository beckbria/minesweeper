"""Rule [2A] Area: clues sum the areas of distinct adjacent 4-connected mine regions (composable with [2M], [2E], [2L])."""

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
    choose_bijection_branch,
    propagate_bijection,
)


def _build_mine_components(
    state: SolverState,
) -> tuple[list[int], list[int], list[list[int]]]:
    n = state.n
    vals = state.vals
    neigh4 = state.neigh4
    comp_id = [-1] * n
    comp_sizes: list[int] = []
    comp_cells: list[list[int]] = []
    for i in range(n):
        if vals[i] == MINE and comp_id[i] == -1:
            cid = len(comp_sizes)
            stack = [i]
            comp_id[i] = cid
            cells: list[int] = []
            while stack:
                cur = stack.pop()
                cells.append(cur)
                for nb in neigh4[cur]:
                    if vals[nb] == MINE and comp_id[nb] == -1:
                        comp_id[nb] = cid
                        stack.append(nb)
            comp_sizes.append(len(cells))
            comp_cells.append(cells)
    return comp_id, comp_sizes, comp_cells


def _reachability_upper_bound(
    state: SolverState,
    idx: int,
    flowers_colored_mask: int = 0,
) -> tuple[list[int], int]:
    n = state.n
    vals = state.vals
    neigh4 = state.neigh4
    visited = [False] * n
    stack: list[int] = []
    reach: list[int] = []
    mines_in_reach = 0

    if flowers_colored_mask == 0:
        for nb in neigh4[idx]:
            if vals[nb] != SAFE and not visited[nb]:
                visited[nb] = True
                stack.append(nb)
        while stack:
            cur = stack.pop()
            reach.append(cur)
            if vals[cur] == MINE:
                mines_in_reach += 1
            for nb in neigh4[cur]:
                if not visited[nb] and vals[nb] != SAFE:
                    visited[nb] = True
                    stack.append(nb)
    else:
        # Under [2F] Flowers, every colored mine has degree exact 1 in the 4-connected
        # mine graph: no colored cell can be an internal vertex of a mine path, and an
        # edge src -> dst into a colored cell dst is impossible if dst already has a
        # MINE neighbor other than src.
        def add_cell(c_idx: int) -> None:
            nonlocal mines_in_reach
            visited[c_idx] = True
            reach.append(c_idx)
            if vals[c_idx] == MINE:
                mines_in_reach += 1
            if not ((flowers_colored_mask >> c_idx) & 1):
                stack.append(c_idx)

        def colored_edge_allowed(src: int, dst: int) -> bool:
            for nb in neigh4[dst]:
                if nb != src and vals[nb] == MINE:
                    return False
            return True

        for nb in neigh4[idx]:
            if vals[nb] == SAFE or visited[nb]:
                continue
            if (flowers_colored_mask >> nb) & 1:
                mine_nbs = [x for x in neigh4[nb] if vals[x] == MINE]
                if len(mine_nbs) > 1:
                    continue
                if not mine_nbs and not any(vals[x] != SAFE for x in neigh4[nb]):
                    continue
                add_cell(nb)
                nexts = mine_nbs if mine_nbs else [x for x in neigh4[nb] if vals[x] != SAFE]
                for x in nexts:
                    if not visited[x]:
                        if (flowers_colored_mask >> x) & 1:
                            if colored_edge_allowed(nb, x):
                                add_cell(x)
                        else:
                            add_cell(x)
            else:
                add_cell(nb)

        while stack:
            cur = stack.pop()
            for nb in neigh4[cur]:
                if visited[nb] or vals[nb] == SAFE:
                    continue
                if (flowers_colored_mask >> nb) & 1:
                    if colored_edge_allowed(cur, nb):
                        add_cell(nb)
                else:
                    add_cell(nb)

    max_possible = len(reach)
    if state.total_mines is not None:
        mines_outside = state.mine_count - mines_in_reach
        max_possible = min(max_possible, state.total_mines - mines_outside)
    return reach, max_possible


def _clue_frontier_unknowns(
    state: SolverState,
    idx: int,
    comp_id: list[int],
    comp_cells: list[list[int]],
) -> list[int]:
    """Return UNKNOWN orthogonal neighbors of `idx` and of mine components touching `idx`."""
    vals = state.vals
    neigh4 = state.neigh4
    unks: list[int] = []
    seen: set[int] = set()
    for nb in neigh4[idx]:
        if vals[nb] == UNKNOWN and nb not in seen:
            seen.add(nb)
            unks.append(nb)
    adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
    for cid in adj_cids:
        for cell in comp_cells[cid]:
            for nb in neigh4[cell]:
                if vals[nb] == UNKNOWN and nb not in seen:
                    seen.add(nb)
                    unks.append(nb)
    return unks


def _propagate_area_clue(
    state: SolverState,
    idx: int,
    adj_cids: set[int],
    comp_id: list[int],
    comp_sizes: list[int],
    comp_cells: list[list[int]],
    min_sum: int,
    valid_areas: list[int],
    reach: list[int],
) -> tuple[bool, bool]:
    """Propagate Area rules for a clue with non-empty sorted `valid_areas`.

    Returns `(ok, topology_changed)`.
    """
    if not valid_areas:
        return False, False
    vals = state.vals
    neigh4 = state.neigh4
    lo = valid_areas[0]
    hi = valid_areas[-1]

    if min_sum > hi:
        return False, False

    # Rule 1: hi == 0 -> all orthogonal neighbors are SAFE
    if hi == 0:
        for nb in neigh4[idx]:
            if vals[nb] == MINE:
                return False, False
            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                return False, False
        return True, False

    # Rule 2: already at max allowed sum -> close orthogonal neighbors of clue and touching components
    if min_sum == hi:
        for nb in neigh4[idx]:
            if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                return False, False
        for cid in adj_cids:
            for cell in comp_cells[cid]:
                for nb in neigh4[cell]:
                    if vals[nb] == UNKNOWN and not state.assign(nb, SAFE):
                        return False, False
        return True, False

    # Rule 3: merge-exclusion -> forbid any UNKNOWN touching clue or touching component
    # if making it a mine would push total connected mine area > hi
    candidates: set[int] = set()
    for nb in neigh4[idx]:
        if vals[nb] == UNKNOWN:
            candidates.add(nb)
    for cid in adj_cids:
        for cell in comp_cells[cid]:
            for nb in neigh4[cell]:
                if vals[nb] == UNKNOWN:
                    candidates.add(nb)
    for u in candidates:
        merged = set(adj_cids)
        for nb in neigh4[u]:
            c2 = comp_id[nb]
            if c2 != -1:
                merged.add(c2)
        if 1 + sum(comp_sizes[c] for c in merged) > hi:
            if not state.assign(u, SAFE):
                return False, False

    # Rule 4: lo > 0 and no adjacent mine yet -> force single unknown exit
    if min_sum == 0 and lo > 0:
        unks = [nb for nb in neigh4[idx] if vals[nb] == UNKNOWN]
        if not unks:
            return False, False
        if len(unks) == 1:
            if not state.assign(unks[0], MINE):
                return False, False
            return True, True

    # Rule 5: reachability lower bound -> if all reachable cells are needed to reach lo
    if len(reach) == lo and lo > min_sum:
        assigned_any = False
        for cell in reach:
            if vals[cell] == UNKNOWN:
                if not state.assign(cell, MINE):
                    return False, False
                assigned_any = True
        if assigned_any:
            return True, True

    return True, False


class Area2AConstraint(RuleConstraint):
    """Each clue equals the sum of areas of distinct 4-connected mine regions touching it orthogonally."""

    rule_id = RuleId.R2A
    is_clue_rule = True

    def __init__(
        self,
        clues: list[tuple[int, int]],
        *,
        use_modulo: bool = False,
        flowers_colored_mask: int = 0,
    ) -> None:
        if use_modulo:
            for idx, k in clues:
                if k not in (0, 1, 2):
                    raise UnsatisfiableBoardError(
                        f"Area+Modulo [2A][2M] clue {k} at cell index {idx} is not in {{0, 1, 2}}"
                    )
        self.clues = list(clues)
        self.use_modulo = use_modulo
        self.flowers_colored_mask = flowers_colored_mask

    def propagate(self, state: SolverState) -> bool:
        neigh4 = state.neigh4
        comp_id, comp_sizes, comp_cells = _build_mine_components(state)
        use_modulo = self.use_modulo
        fmask = self.flowers_colored_mask

        for idx, target in self.clues:
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            if not use_modulo and target == 0:
                ok, _ = _propagate_area_clue(
                    state, idx, adj_cids, comp_id, comp_sizes, comp_cells, min_sum, [0], []
                )
                if not ok:
                    return False
                continue

            reach, max_possible = _reachability_upper_bound(state, idx, fmask)
            if use_modulo:
                valid = [t for t in range(min_sum, max_possible + 1) if t % 3 == target]
            else:
                valid = [target] if min_sum <= target <= max_possible else []
            ok, topo_changed = _propagate_area_clue(
                state, idx, adj_cids, comp_id, comp_sizes, comp_cells, min_sum, valid, reach
            )
            if not ok:
                return False
            if topo_changed:
                return True

        return True

    def check_complete(self, state: SolverState) -> bool:
        neigh4 = state.neigh4
        comp_id, comp_sizes, _ = _build_mine_components(state)
        use_modulo = self.use_modulo

        for idx, target in self.clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
            if actual != target:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        comp_id, _comp_sizes, comp_cells = _build_mine_components(state)
        best_len = 1000
        best_unks: list[int] = []
        for idx, _target in self.clues:
            unks = _clue_frontier_unknowns(state, idx, comp_id, comp_cells)
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks


class EncryptedArea2E2AConstraint(RuleConstraint):
    """Combined [2E]+[2A] (and optional [2M]): encrypted area sums with k x k cipher board."""

    rule_id = RuleId.R2E
    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        use_modulo: bool = False,
        flowers_colored_mask: int = 0,
    ) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+Area [2E][2A] constraint")
        self.use_modulo = use_modulo
        self.flowers_colored_mask = flowers_colored_mask
        sec = game_state.secondary_board
        if sec is not None:
            if sec.rows != sec.cols:
                raise UnsatisfiableBoardError(
                    f"Encrypted [2E] secondary board must be square, got {sec.rows}x{sec.cols}"
                )
            self.k = sec.cols
        else:
            self.k = 3 if use_modulo else board.rows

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
                            f"Encrypted+Area clue at ({r}, {c}) invalid letter {cell.clue_letter!r}"
                        )
                    li = ord(cell.clue_letter.upper()) - ord("A")
                    if not (0 <= li < self.k):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Area letter {cell.clue_letter!r} at ({r}, {c}) out of range for k={self.k}"
                        )
                    self.clues.append((idx, li))
                    present.add(li)
                elif cell.clue_value is not None:
                    if cell.clue_value < 0 or (use_modulo and cell.clue_value > 2):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Area numeric clue {cell.clue_value} at ({r}, {c}) out of range"
                        )
                    self.numeric_clues.append((idx, cell.clue_value))
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Area clue at ({r}, {c}) missing clue_letter/clue_value"
                    )
        self.present_letters: list[int] = sorted(present)

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        prev_mark = state.mark()
        if not propagate_bijection(state, k):
            return False
        if state.mark() > prev_mark:
            return True

        neigh4 = state.neigh4
        sec = state.sec_vals
        comp_id, comp_sizes, comp_cells = _build_mine_components(state)
        use_modulo = self.use_modulo
        fmask = self.flowers_colored_mask

        for idx, target in self.numeric_clues:
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            reach, max_possible = _reachability_upper_bound(state, idx, fmask)
            if use_modulo:
                valid = [t for t in range(min_sum, max_possible + 1) if t % 3 == target]
            else:
                valid = [target] if min_sum <= target <= max_possible else []
            ok, topo_changed = _propagate_area_clue(
                state, idx, adj_cids, comp_id, comp_sizes, comp_cells, min_sum, valid, reach
            )
            if not ok:
                return False
            if topo_changed:
                return True

        for idx, l_col in self.clues:
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            reach, max_possible = _reachability_upper_bound(state, idx, fmask)

            allowed_d: set[int] = set()
            for d in range(k):
                sidx = d * k + l_col
                if use_modulo:
                    feasible_d = d in (0, 1, 2) and any(
                        t % 3 == d for t in range(min_sum, max_possible + 1)
                    )
                else:
                    feasible_d = min_sum <= d <= max_possible
                if not feasible_d:
                    if sec[sidx] == MINE:
                        return False
                    if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                        return False
                elif sec[sidx] != SAFE:
                    allowed_d.add(d)

            if not allowed_d:
                return False
            if use_modulo:
                valid = [t for t in range(min_sum, max_possible + 1) if (t % 3) in allowed_d]
            else:
                valid = sorted(d for d in allowed_d if min_sum <= d <= max_possible)
            ok, topo_changed = _propagate_area_clue(
                state, idx, adj_cids, comp_id, comp_sizes, comp_cells, min_sum, valid, reach
            )
            if not ok:
                return False
            if topo_changed:
                return True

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
        neigh4 = state.neigh4
        comp_id, comp_sizes, _ = _build_mine_components(state)
        use_modulo = self.use_modulo
        for idx, target in self.numeric_clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
            if actual != target:
                return False
        for idx, l_col in self.clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
            if actual != letter_to_digit[l_col]:
                return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        return choose_bijection_branch(state, self.k, priority_cols=self.present_letters)

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        sec = state.sec_vals
        k = self.k
        comp_id, _comp_sizes, comp_cells = _build_mine_components(state)
        best_score = 1000
        best_unks: list[int] = []
        for idx, _target in self.numeric_clues:
            unks = _clue_frontier_unknowns(state, idx, comp_id, comp_cells)
            if unks and 10 + len(unks) < best_score:
                best_score = 10 + len(unks)
                best_unks = unks
        for idx, l_col in self.clues:
            unks = _clue_frontier_unknowns(state, idx, comp_id, comp_cells)
            if not unks:
                continue
            allowed = sum(1 for d in range(k) if sec[d * k + l_col] != SAFE)
            score = allowed * 10 + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks


class LiarArea2L2AConstraint(RuleConstraint):
    """Combined [2L]+[2A] (and optional [2M]): 1 liar/row&col; liar shifts area sum by ±1."""

    rule_id = RuleId.R2L
    is_clue_rule = True

    def __init__(
        self,
        game_state: GameState,
        *,
        use_modulo: bool = False,
        flowers_colored_mask: int = 0,
    ) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar+Area [2L][2A] constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.k = board.rows
        self.use_modulo = use_modulo
        self.flowers_colored_mask = flowers_colored_mask
        self.clues: list[tuple[int, int]] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()
        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.clue_value is None or cell.clue_value < 0 or (use_modulo and cell.clue_value > 3):
                    raise UnsatisfiableBoardError(
                        f"Liar+Area [2L][2A] clue at ({r}, {c}) invalid value {cell.clue_value!r}"
                    )
                self.clues.append((r * self.k + c, cell.clue_value))
                clue_rows.add(r)
                clue_cols.add(c)
        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        n = state.n
        vals = state.vals
        sec = state.sec_vals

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

        prev_mark = state.mark()
        if not propagate_bijection(state, k):
            return False
        if state.mark() > prev_mark:
            return True

        neigh4 = state.neigh4
        comp_id, comp_sizes, comp_cells = _build_mine_components(state)
        use_modulo = self.use_modulo
        fmask = self.flowers_colored_mask

        for idx, target in self.clues:
            adj_cids = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            min_sum = sum(comp_sizes[cid] for cid in adj_cids)
            reach, max_possible = _reachability_upper_bound(state, idx, fmask)

            if use_modulo:
                truth_valid = [t for t in range(min_sum, max_possible + 1) if t % 3 == target]
                liar_res = {tc for tc in (target - 1, target + 1) if 0 <= tc <= 2}
                liar_valid = [t for t in range(min_sum, max_possible + 1) if (t % 3) in liar_res]
            else:
                truth_valid = [target] if min_sum <= target <= max_possible else []
                liar_valid = [
                    tc
                    for tc in (target - 1, target + 1)
                    if tc >= 0 and min_sum <= tc <= max_possible
                ]

            sv = sec[idx]
            if sv == SAFE:
                valid = truth_valid
            elif sv == MINE:
                valid = liar_valid
            else:
                if not truth_valid and not liar_valid:
                    return False
                if not truth_valid:
                    if not state.assign_sec(idx, MINE):
                        return False
                    return True
                if not liar_valid:
                    if not state.assign_sec(idx, SAFE):
                        return False
                    return True
                valid = sorted(set(truth_valid) | set(liar_valid))

            ok, topo_changed = _propagate_area_clue(
                state, idx, adj_cids, comp_id, comp_sizes, comp_cells, min_sum, valid, reach
            )
            if not ok:
                return False
            if topo_changed:
                return True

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
        neigh4 = state.neigh4
        comp_id, comp_sizes, _ = _build_mine_components(state)
        use_modulo = self.use_modulo
        for idx, target in self.clues:
            seen = {comp_id[nb] for nb in neigh4[idx] if comp_id[nb] != -1}
            actual = sum(comp_sizes[cid] for cid in seen)
            if use_modulo:
                actual %= 3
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
        sec = state.sec_vals
        comp_id, _comp_sizes, comp_cells = _build_mine_components(state)
        best_score = 1000
        best_unks: list[int] = []
        for idx, _target in self.clues:
            unks = _clue_frontier_unknowns(state, idx, comp_id, comp_cells)
            if not unks:
                continue
            status_pen = 0 if sec[idx] != UNKNOWN else 5
            score = status_pen + len(unks)
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks
