"""Rule [2I] Incompleteness: clues count mines in a shared 7-of-8 surrounding neighborhood."""

from __future__ import annotations

from mv_solver.models import GameState, RuleId
from mv_solver.solver.base import (
    MINE,
    SAFE,
    UNKNOWN,
    RuleConstraint,
    SolverState,
    UnsatisfiableBoardError,
    build_clue_list,
)
from mv_solver.solver.rules.encrypted_2e import _matching_counts
from mv_solver.solver.rules.mv1_connectivity import _assign_mask

# 3x3 secondary board outer indices and their corresponding (dr, dc) offsets.
# Center index 4 ((1, 1)) displays '7' and is fixed internally to SAFE.
OUTER_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, -1, -1),
    (1, -1, 0),
    (2, -1, 1),
    (3, 0, -1),
    (5, 0, 1),
    (6, 1, -1),
    (7, 1, 0),
    (8, 1, 1),
)
OUTER_INDICES: tuple[int, ...] = tuple(s for s, _dr, _dc in OUTER_OFFSETS)
CENTER_SEC_IDX = 4


class Incompleteness2IConstraint(RuleConstraint):
    """Exactly 1 of the 8 surrounding neighbor offsets is excluded for all clues.

    On the 3x3 secondary board:
    - `sec_vals[s] == MINE (1)` -> `SECONDARY_LOCKED` ('O'): offset included (7 cells)
    - `sec_vals[s] == SAFE (0)` -> `SECONDARY_REJECTED` ('X'): offset excluded (1 cell)
    - `sec_vals[4]` -> fixed to `SAFE` (the '7' center marker, never clicked)
    """

    rule_id = RuleId.R2I
    is_clue_rule = True

    def __init__(self, game_state: GameState, *, use_modulo: bool = False) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Incompleteness [2I] constraint")
        sec = game_state.secondary_board
        if sec is not None and (sec.rows != 3 or sec.cols != 3):
            raise UnsatisfiableBoardError(
                f"Incompleteness [2I] secondary board must be 3x3, got {sec.rows}x{sec.cols}"
            )
        self.rows = board.rows
        self.cols = board.cols
        self.use_modulo = use_modulo

        raw_clues = build_clue_list(game_state)
        # Each entry: (target, scopes_by_excl_sidx, scope_sets_by_excl_sidx, all_nbs)
        self.clues: list[tuple[int, dict[int, list[int]], dict[int, frozenset[int]], list[int]]] = []
        for idx, target in raw_clues:
            r, c = divmod(idx, self.cols)
            offset_to_nb: dict[int, int] = {}
            all_nbs: list[int] = []
            for sidx, dr, dc in OUTER_OFFSETS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols:
                    nidx = nr * self.cols + nc
                    offset_to_nb[sidx] = nidx
                    all_nbs.append(nidx)

            scopes: dict[int, list[int]] = {}
            scope_sets: dict[int, frozenset[int]] = {}
            max_scope_len = 0
            for excl in OUTER_INDICES:
                sc = [nb for sidx, nb in offset_to_nb.items() if sidx != excl]
                scopes[excl] = sc
                scope_sets[excl] = frozenset(sc)
                if len(sc) > max_scope_len:
                    max_scope_len = len(sc)

            if use_modulo:
                if target not in (0, 1, 2):
                    raise UnsatisfiableBoardError(
                        f"Incompleteness+Modulo clue {target} at ({r}, {c}) not in {{0, 1, 2}}"
                    )
            elif not (0 <= target <= max_scope_len):
                raise UnsatisfiableBoardError(
                    f"Incompleteness [2I] clue {target} at ({r}, {c}) out of range [0, {max_scope_len}]"
                )
            self.clues.append((target, scopes, scope_sets, all_nbs))

        # Precompute per-excluded-offset bitmasks and overlap pairs for fast propagation
        self._scope_masks_by_excl: dict[int, list[int]] = {}
        self._overlap_pairs_by_excl: dict[int, list[tuple[int, int]]] = {}
        m_cl = len(self.clues)
        for excl in OUTER_INDICES:
            masks = [sum(1 << nb for nb in scopes[excl]) for _t, scopes, _ss, _an in self.clues]
            self._scope_masks_by_excl[excl] = masks
            if not use_modulo:
                pairs: list[tuple[int, int]] = []
                for i in range(m_cl):
                    mi = masks[i]
                    for j in range(i + 1, m_cl):
                        if mi & masks[j]:
                            pairs.append((i, j))
                self._overlap_pairs_by_excl[excl] = pairs

    def _candidate_excluded(self, sec: list[int]) -> list[int] | None:
        rej = [s for s in OUTER_INDICES if sec[s] == SAFE]
        if len(rej) > 1:
            return None
        if len(rej) == 1:
            return rej
        unk = [s for s in OUTER_INDICES if sec[s] == UNKNOWN]
        if not unk:
            return None
        return unk

    def propagate(self, state: SolverState) -> bool:
        sec = state.sec_vals
        vals = state.vals
        use_modulo = self.use_modulo

        # Fix center '7' cell internally so sec_unknown_count reaches 0
        if sec[CENTER_SEC_IDX] == MINE:
            return False
        if sec[CENTER_SEC_IDX] == UNKNOWN and not state.assign_sec(CENTER_SEC_IDX, SAFE):
            return False

        # Exact 1 excluded (SAFE) and 7 included (MINE) among the 8 outer secondary cells
        rej = [s for s in OUTER_INDICES if sec[s] == SAFE]
        unk = [s for s in OUTER_INDICES if sec[s] == UNKNOWN]
        if len(rej) > 1:
            return False
        if len(rej) == 1:
            for s in unk:
                if not state.assign_sec(s, MINE):
                    return False
            cand_excl = rej
        else:
            if not unk:
                return False
            if len(unk) == 1:
                if not state.assign_sec(unk[0], SAFE):
                    return False
            cand_excl = list(unk)

        # Prune candidate excluded offsets against every clue (bitmask-accelerated)
        mm = state.mine_mask
        um = state.all_mask ^ mm ^ state.safe_mask
        surviving: list[int] = []
        for excl in cand_excl:
            ok = True
            masks = self._scope_masks_by_excl[excl]
            for ci, (target, _scopes, _ssets, _all_nbs) in enumerate(self.clues):
                smask = masks[ci]
                m = (smask & mm).bit_count()
                u = (smask & um).bit_count()
                if not _matching_counts(m, u, target, use_modulo):
                    ok = False
                    break
            if ok:
                surviving.append(excl)
            else:
                if sec[excl] == SAFE:
                    return False
                if sec[excl] == UNKNOWN and not state.assign_sec(excl, MINE):
                    return False

        if not surviving:
            return False
        if len(surviving) == 1:
            e_only = surviving[0]
            if sec[e_only] == UNKNOWN and not state.assign_sec(e_only, SAFE):
                return False
            for s in OUTER_INDICES:
                if s != e_only and sec[s] == UNKNOWN:
                    if not state.assign_sec(s, MINE):
                        return False

            # Exact single-offset clue propagation (+ pairwise subset/difference when non-modulo)
            masks = self._scope_masks_by_excl[e_only]
            if not use_modulo:
                mark_before = state.mark()
                u_masks: list[int] = []
                rems: list[int] = []
                for ci, (target, _scopes, _ssets, _all_nbs) in enumerate(self.clues):
                    smask = masks[ci]
                    m = (smask & mm).bit_count()
                    u_m = smask & um
                    u = u_m.bit_count()
                    rem = target - m
                    if rem < 0 or rem > u:
                        return False
                    if u > 0:
                        if rem == 0:
                            if not _assign_mask(state, u_m, SAFE):
                                return False
                            u_m = 0
                        elif rem == u:
                            if not _assign_mask(state, u_m, MINE):
                                return False
                            u_m = 0
                            rem = 0
                    u_masks.append(u_m)
                    rems.append(rem)

                if state.mark() > mark_before:
                    return True

                for i, j in self._overlap_pairs_by_excl[e_only]:
                    mi = u_masks[i]
                    mj = u_masks[j]
                    if mi == 0 or mj == 0 or (mi & mj) == 0:
                        continue
                    ri = rems[i]
                    rj = rems[j]
                    diff_ij = mi & ~mj
                    diff_ji = mj & ~mi
                    if ri > rj:
                        c_ij = diff_ij.bit_count()
                        if ri - rj > c_ij:
                            return False
                        if ri - rj == c_ij:
                            if not _assign_mask(state, diff_ij, MINE):
                                return False
                            if not _assign_mask(state, diff_ji, SAFE):
                                return False
                    elif rj > ri:
                        c_ji = diff_ji.bit_count()
                        if rj - ri > c_ji:
                            return False
                        if rj - ri == c_ji:
                            if not _assign_mask(state, diff_ji, MINE):
                                return False
                            if not _assign_mask(state, diff_ij, SAFE):
                                return False
                    else:
                        if diff_ij == 0 and diff_ji != 0:
                            if not _assign_mask(state, diff_ji, SAFE):
                                return False
                        elif diff_ji == 0 and diff_ij != 0:
                            if not _assign_mask(state, diff_ij, SAFE):
                                return False
                    if state.mark() > mark_before:
                        return True
                return True

            for ci, (target, _scopes, _ssets, _all_nbs) in enumerate(self.clues):
                smask = masks[ci]
                m = (smask & mm).bit_count()
                u_m = smask & um
                u = u_m.bit_count()
                valid = _matching_counts(m, u, target, True)
                if not valid:
                    return False
                if u > 0:
                    lo, hi = valid[0], valid[-1]
                    if m == hi:
                        if not _assign_mask(state, u_m, SAFE):
                            return False
                    elif m + u == lo:
                        if not _assign_mask(state, u_m, MINE):
                            return False
            return True

        # Multiple candidate excluded offsets remain: propagate any primary assignment
        # forced across ALL surviving offsets for a clue.
        for target, scopes, ssets, all_nbs in self.clues:
            unks = [nb for nb in all_nbs if vals[nb] == UNKNOWN]
            if not unks:
                continue
            stats: list[tuple[int, int, frozenset[int]]] = []
            for excl in surviving:
                sc = scopes[excl]
                m = 0
                u = 0
                for nb in sc:
                    v = vals[nb]
                    if v == MINE:
                        m += 1
                    elif v == UNKNOWN:
                        u += 1
                stats.append((m, u, ssets[excl]))
            for nb in unks:
                if vals[nb] != UNKNOWN:
                    continue
                can_mine = False
                can_safe = False
                for m, u, sset in stats:
                    if nb in sset:
                        if not can_mine and _matching_counts(m + 1, u - 1, target, use_modulo):
                            can_mine = True
                        if not can_safe and _matching_counts(m, u - 1, target, use_modulo):
                            can_safe = True
                    else:
                        if _matching_counts(m, u, target, use_modulo):
                            can_mine = True
                            can_safe = True
                    if can_mine and can_safe:
                        break
                if not can_mine and not can_safe:
                    return False
                if not can_mine:
                    if not state.assign(nb, SAFE):
                        return False
                    return True
                if not can_safe:
                    if not state.assign(nb, MINE):
                        return False
                    return True

        return True

    def check_complete(self, state: SolverState) -> bool:
        sec = state.sec_vals
        if sec[CENTER_SEC_IDX] != SAFE:
            return False
        rej = [s for s in OUTER_INDICES if sec[s] == SAFE]
        if len(rej) != 1:
            return False
        excl = rej[0]
        if any(sec[s] != MINE for s in OUTER_INDICES if s != excl):
            return False
        vals = state.vals
        use_modulo = self.use_modulo
        for target, scopes, _ssets, _all_nbs in self.clues:
            cnt = sum(1 for nb in scopes[excl] if vals[nb] == MINE)
            if use_modulo:
                cnt %= 3
            if cnt != target:
                return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        sec = state.sec_vals
        return [s for s in OUTER_INDICES if sec[s] == UNKNOWN]

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        cand = self._candidate_excluded(state.sec_vals)
        if not cand or len(cand) != 1:
            return []
        excl = cand[0]
        vals = state.vals
        best_score = 100
        best_unks: list[int] = []
        for target, scopes, _ssets, _all_nbs in self.clues:
            scope = scopes[excl]
            mines = 0
            unks: list[int] = []
            for nb in scope:
                v = vals[nb]
                if v == MINE:
                    mines += 1
                elif v == UNKNOWN:
                    unks.append(nb)
            if not unks:
                continue
            rem = target - mines
            slack = min(abs(rem), abs(len(unks) - rem))
            score = len(unks) * 2 + slack
            if score < best_score:
                best_score = score
                best_unks = unks
        return best_unks
