"""Rule [2B] Bridge: mines form K disjoint left-to-right horizontal/diagonal chains."""

from __future__ import annotations

import itertools

from mv_solver.models import RuleId
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
    UnsupportedRuleError,
)


def bridge_chain_count(rows: int, cols: int) -> int:
    """3 chains on 7x7 or larger boards, 2 chains otherwise."""
    return 3 if (rows >= 7 or cols >= 7) else 2


def _has_diag_bijection(si: tuple[int, ...], sj: tuple[int, ...]) -> bool:
    """Return True iff sorted row tuples `si` and `sj` admit a bijection with |a - b| == 1."""
    k = len(si)
    if len(sj) != k:
        return False

    def rec(idx: int, used_mask: int) -> bool:
        if idx == k:
            return True
        a = si[idx]
        for j, b in enumerate(sj):
            if not ((used_mask >> j) & 1) and abs(a - b) == 1:
                if rec(idx + 1, used_mask | (1 << j)):
                    return True
        return False

    return rec(0, 0)


class Bridge2BConstraint(RuleConstraint):
    """Exact forward-backward arc consistency for K disjoint left-to-right mine chains."""

    rule_id = RuleId.R2B
    is_clue_rule = False

    def __init__(
        self,
        rows: int,
        cols: int,
        total_mines: int | None = None,
        *,
        liar_target: str | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.liar_target = liar_target
        self.k = bridge_chain_count(rows, cols)
        expected_mines = self.k * cols
        if total_mines is not None:
            if total_mines < expected_mines:
                raise UnsatisfiableBoardError(
                    f"Bridge [2B] requires at least {expected_mines} mines on {rows}x{cols}, got {total_mines}"
                )
            if total_mines > expected_mines:
                raise UnsupportedRuleError(
                    f"Bridge [2B] with non-standard mine count {total_mines} (expected {expected_mines}) is not supported"
                )

        states = list(itertools.combinations(range(rows), self.k))
        self.state_masks: list[int] = []
        for s in states:
            mask = 0
            for r in s:
                mask |= 1 << r
            self.state_masks.append(mask)

        # Symmetric transition graph: order-preserving bijection theorem
        # for K disjoint non-crossing/crossing unit-step chains across columns.
        num_states = len(states)
        self.adj: list[list[int]] = [[] for _ in range(num_states)]
        for i in range(num_states):
            si = states[i]
            for j in range(i, num_states):
                sj = states[j]
                if all(abs(a - b) <= 1 for a, b in zip(si, sj)):
                    self.adj[i].append(j)
                    if i != j:
                        self.adj[j].append(i)

    def _compute_domains(self, state: SolverState) -> list[list[int]] | None:
        vals = state.vals
        rows, cols = self.rows, self.cols
        masks = self.state_masks
        adj = self.adj
        full_mask = (1 << rows) - 1
        l_sm = -1
        if self.liar_target == "sec" and state.sec_n == state.n:
            l_sm = state.sec_safe_mask
        elif self.liar_target == "tert" and state.tert_n == state.n:
            l_sm = state.tert_safe_mask

        dom: list[list[int]] = []
        for c in range(cols):
            m_mask = 0
            s_mask = 0
            can_liar_col = 0
            for r in range(rows):
                idx = r * cols + c
                v = vals[idx]
                bit = 1 << r
                if v == MINE:
                    m_mask |= bit
                elif v == SAFE:
                    s_mask |= bit
                if l_sm >= 0 and not ((l_sm >> idx) & 1):
                    can_liar_col |= bit
            if l_sm >= 0:
                if not can_liar_col:
                    return None
                col_dom = [
                    si
                    for si, sm in enumerate(masks)
                    if (sm & m_mask) == m_mask
                    and (sm & s_mask) == 0
                    and ((full_mask ^ sm) & can_liar_col) != 0
                ]
            else:
                col_dom = [
                    si
                    for si, sm in enumerate(masks)
                    if (sm & m_mask) == m_mask and (sm & s_mask) == 0
                ]
            if not col_dom:
                return None
            dom.append(col_dom)

        # Forward sweep
        for c in range(1, cols):
            prev_set = set(dom[c - 1])
            nxt = [si for si in dom[c] if any(p in prev_set for p in adj[si])]
            if not nxt:
                return None
            dom[c] = nxt

        # Backward sweep
        for c in range(cols - 2, -1, -1):
            next_set = set(dom[c + 1])
            prv = [si for si in dom[c] if any(nx in next_set for nx in adj[si])]
            if not prv:
                return None
            dom[c] = prv

        return dom

    def propagate(self, state: SolverState) -> bool:
        dom = self._compute_domains(state)
        if dom is None:
            return False
        masks = self.state_masks
        rows, cols = self.rows, self.cols
        full_mask = (1 << rows) - 1
        vals = state.vals

        for c in range(cols):
            all_on = full_mask
            any_on = 0
            for si in dom[c]:
                sm = masks[si]
                all_on &= sm
                any_on |= sm
            for r in range(rows):
                idx = r * cols + c
                if vals[idx] != UNKNOWN:
                    continue
                if (all_on >> r) & 1:
                    if not state.assign(idx, MINE):
                        return False
                elif not ((any_on >> r) & 1):
                    if not state.assign(idx, SAFE):
                        return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        rows, cols = self.rows, self.cols
        prev_tuple: tuple[int, ...] | None = None
        for c in range(cols):
            cur = tuple(r for r in range(rows) if vals[r * cols + c] == MINE)
            if len(cur) != self.k:
                return False
            if prev_tuple is not None and not all(
                abs(a - b) <= 1 for a, b in zip(prev_tuple, cur)
            ):
                return False
            prev_tuple = cur
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        dom = self._compute_domains(state)
        if not dom:
            return []
        best_c = -1
        best_sz = 10_000
        for c, col_dom in enumerate(dom):
            if 1 < len(col_dom) < best_sz:
                best_sz = len(col_dom)
                best_c = c
        if best_c < 0:
            return []
        return [
            r * self.cols + best_c
            for r in range(self.rows)
            if state.vals[r * self.cols + best_c] == UNKNOWN
        ]


class BridgePrime2BConstraint(Bridge2BConstraint):
    """Rule [2B'] Bridge': mines form K disjoint left-to-right chains connected only diagonally."""

    rule_id = RuleId.R2B_PRIME
    is_clue_rule = False

    def __init__(
        self,
        rows: int,
        cols: int,
        total_mines: int | None = None,
        *,
        liar_target: str | None = None,
    ) -> None:
        self.rows = rows
        self.cols = cols
        self.liar_target = liar_target
        if total_mines is not None:
            if total_mines <= 0 or total_mines % cols != 0:
                raise UnsatisfiableBoardError(
                    f"Bridge' [2B'] requires total_mines to be a positive multiple of {cols}, got {total_mines}"
                )
            k = total_mines // cols
            if k > rows:
                raise UnsatisfiableBoardError(
                    f"Bridge' [2B'] requires at most {rows} chains on {rows}x{cols}, got {k}"
                )
            self.k = k
        else:
            self.k = bridge_chain_count(rows, cols)

        states = list(itertools.combinations(range(rows), self.k))
        self.state_masks = []
        for s in states:
            mask = 0
            for r in s:
                mask |= 1 << r
            self.state_masks.append(mask)

        num_states = len(states)
        self.adj = [[] for _ in range(num_states)]
        for i in range(num_states):
            si = states[i]
            for j in range(i, num_states):
                sj = states[j]
                if _has_diag_bijection(si, sj):
                    self.adj[i].append(j)
                    if i != j:
                        self.adj[j].append(i)

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        rows, cols = self.rows, self.cols
        prev_tuple: tuple[int, ...] | None = None
        for c in range(cols):
            cur = tuple(r for r in range(rows) if vals[r * cols + c] == MINE)
            if len(cur) != self.k:
                return False
            if prev_tuple is not None and not _has_diag_bijection(prev_tuple, cur):
                return False
            prev_tuple = cur
        return True
