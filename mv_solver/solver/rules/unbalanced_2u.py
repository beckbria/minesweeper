"""Rules [2U] Unbalanced (columns) and [2U'] Unbalanced' (rows) with secondary/tertiary tracking boards."""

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
    _get_k_masks,
    check_bijection_complete,
    check_tert_bijection_complete,
    choose_bijection_branch,
    choose_tert_bijection_branch,
    propagate_bijection,
    propagate_tert_bijection,
)
from mv_solver.solver.rules.encrypted_2e import _clue_scope
from mv_solver.solver.rules.mv1_connectivity import _assign_mask

_NON_LINEAR_CLUE_RULES: frozenset[RuleId] = frozenset(
    {
        RuleId.E,
        RuleId.E_PRIME,
        RuleId.K,
        RuleId.L,
        RuleId.M,
        RuleId.N,
        RuleId.P,
        RuleId.W,
        RuleId.W_PRIME,
        RuleId.X,
        RuleId.X_PRIME,
        RuleId.HASH,
        RuleId.R2A,
        RuleId.R2E_PRIME,
        RuleId.R2M,
        RuleId.R2P,
        RuleId.R2X_PRIME,
    }
)

_BOARD_CLUE_WRAPPERS: frozenset[RuleId] = frozenset(
    {
        RuleId.R2E,
        RuleId.R2E_CARET,
        RuleId.R2L,
        RuleId.R2L_PRIME,
        RuleId.R2I,
    }
)

_INCOMP_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (0, -1, -1),
    (1, -1, 0),
    (2, -1, 1),
    (3, 0, -1),
    (5, 0, 1),
    (6, 1, -1),
    (7, 1, 0),
    (8, 1, 1),
)

# Tuple fields: (idx, kind, lo_fix, hi_fix, l_col, deg, smask, is_liar, is_liar_prime, excl_masks)
# kind: 0 = fixed numeric/interval, 1 = encrypted letter l_col on sec, 2 = [2I] incompleteness
_LinearClueSpec = tuple[int, int, int, int, int, int, int, bool, bool, dict[int, int] | None]


def _extract_linear_clues(
    game_state: GameState,
    rows: int,
    cols: int,
) -> list[_LinearClueSpec]:
    """Extract linear clue specs compatible with `[2U]`/`[2U']` across `[V]`, `[2D]`, `[2D']`,
    `[2L]`/`[2L']`, `[2X]`, `[2E]`/`[2E^]`/`[2EL&]`, `[2I]`, and per-cell `[2#]` Hashtag.
    """
    board = game_state.board
    if board is None:
        return []
    rset = set(game_state.hud.rules)
    has_hash = RuleId.R2HASH in rset or RuleId.HASH in rset
    if not has_hash and (rset & _NON_LINEAR_CLUE_RULES):
        return []
    board_wrappers = rset & _BOARD_CLUE_WRAPPERS

    sec = game_state.secondary_board
    k_e = sec.cols if (sec is not None and sec.rows == sec.cols) else rows

    out: list[_LinearClueSpec] = []
    for r in range(rows):
        for c in range(cols):
            cell = board.cell(r, c)
            if cell.state != CellState.CLUE:
                continue
            if has_hash:
                cell_rules = cell.effective_cell_rules
                if not cell_rules:
                    continue
                eff = set(cell_rules) | board_wrappers
                if eff & _NON_LINEAR_CLUE_RULES:
                    continue
            else:
                eff = rset

            idx = r * cols + c
            has_2d = RuleId.R2D in eff
            has_2d_prime = RuleId.R2D_PRIME in eff
            has_2i = RuleId.R2I in eff
            has_2x = RuleId.R2X in eff
            has_any_2e = RuleId.R2E in eff or RuleId.R2E_CARET in eff
            is_liar_prime = RuleId.R2L_PRIME in eff
            is_liar = is_liar_prime or (RuleId.R2L in eff)

            if has_2i:
                if cell.clue_value is None or has_any_2e or is_liar or has_2x:
                    continue
                offset_bit: dict[int, int] = {}
                full_m = 0
                deg = 0
                for sidx, dr, dc in _INCOMP_OFFSETS:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        bit = 1 << (nr * cols + nc)
                        offset_bit[sidx] = bit
                        full_m |= bit
                        deg += 1
                excl_masks = {
                    sidx: full_m ^ offset_bit.get(sidx, 0) for sidx, _dr, _dc in _INCOMP_OFFSETS
                }
                out.append((idx, 2, cell.clue_value, cell.clue_value, -1, deg, full_m, False, False, excl_masks))
                continue

            scope = _clue_scope(rows, cols, r, c, has_2d, has_2d_prime)
            smask = sum(1 << nb for nb in scope)
            deg = len(scope)

            if has_2x:
                if cell.clue_pair is None:
                    continue
                if has_any_2e and cell.clue_pair_tokens is not None and not all(
                    t.isdigit() for t in cell.clue_pair_tokens
                ):
                    continue
                tot = cell.clue_pair[0] + cell.clue_pair[1]
                out.append((idx, 0, tot, tot, -1, deg, smask, is_liar, is_liar_prime, None))
                continue

            if has_any_2e:
                if cell.clue_options is not None:
                    digits = [int(t) for t in cell.clue_options if t.isdigit()]
                    letters = [
                        ord(t.upper()) - ord("A")
                        for t in cell.clue_options
                        if len(t) == 1 and t.isalpha()
                    ]
                    if not letters and digits:
                        out.append(
                            (idx, 0, min(digits), max(digits), -1, deg, smask, is_liar, is_liar_prime, None)
                        )
                    elif len(letters) == 1 and 0 <= letters[0] < k_e:
                        out.append(
                            (idx, 1, 0, deg, letters[0], deg, smask, is_liar, is_liar_prime, None)
                        )
                    continue
                if cell.clue_letter and len(cell.clue_letter) == 1:
                    li = ord(cell.clue_letter.upper()) - ord("A")
                    if 0 <= li < k_e:
                        out.append((idx, 1, 0, deg, li, deg, smask, is_liar, is_liar_prime, None))
                    continue
                if cell.clue_value is not None:
                    v = cell.clue_value
                    out.append((idx, 0, v, v, -1, deg, smask, is_liar, is_liar_prime, None))
                continue

            if cell.clue_value is not None:
                v = cell.clue_value
                out.append((idx, 0, v, v, -1, deg, smask, is_liar, is_liar_prime, None))
    return out


def _compute_clue_rem_intervals(
    clues: list[_LinearClueSpec],
    state: SolverState,
    mm: int,
    um: int,
    liar_vals: list[int] | None,
) -> tuple[list[int], list[int], list[int]] | None:
    """Compute `(u_masks, lo_rems, hi_rems)` for each linear clue, or None on contradiction."""
    u_masks: list[int] = []
    lo_rems: list[int] = []
    hi_rems: list[int] = []

    sec_n = state.sec_n
    sec_cols = state.sec_cols
    sec_rows = state.sec_rows
    sec_avail = (state.sec_all_mask ^ state.sec_safe_mask) if sec_n > 0 else 0
    sec_col_masks = _get_k_masks(sec_cols)[3] if (sec_n > 0 and sec_rows == sec_cols) else ()

    # For [2I] incompleteness: detect if the single excluded direction is already locked
    incomp_excl = -1
    if sec_n == 9:
        sec_v = state.sec_vals
        rej = [s for s in (0, 1, 2, 3, 5, 6, 7, 8) if sec_v[s] == SAFE]
        if len(rej) == 1:
            incomp_excl = rej[0]

    for idx, kind, lo_fix, hi_fix, l_col, deg, smask, is_liar, is_liar_prime, excl_masks in clues:
        if kind == 2:
            # Incompleteness [2I]: exact 7-neighbor mask once excluded dir is known, else [t, t+1] on 8-nbs
            if incomp_excl >= 0 and excl_masks is not None:
                em = excl_masks[incomp_excl]
                m = (em & mm).bit_count()
                u_m = em & um
                u = u_m.bit_count()
                rem = lo_fix - m
                if rem < 0 or rem > u:
                    return None
                u_masks.append(u_m)
                lo_rems.append(rem)
                hi_rems.append(rem)
            else:
                m = (smask & mm).bit_count()
                u_m = smask & um
                u = u_m.bit_count()
                hi_m = m + u
                lo = lo_fix if lo_fix >= m else m
                hi_t = lo_fix + 1 if lo_fix + 1 <= deg else deg
                hi = hi_t if hi_t <= hi_m else hi_m
                if lo > hi:
                    return None
                u_masks.append(u_m)
                lo_rems.append(lo - m)
                hi_rems.append(hi - m)
            continue

        m = (smask & mm).bit_count()
        u_m = smask & um
        u = u_m.bit_count()
        hi_m = m + u

        if kind == 1:
            # Encrypted letter clue on square sec board
            if not sec_col_masks or l_col >= sec_cols:
                u_masks.append(u_m)
                lo_rems.append(0)
                hi_rems.append(u)
                continue
            av = sec_col_masks[l_col] & sec_avail
            if not av:
                return None
            lo_d = ((av & -av).bit_length() - 1) // sec_cols
            hi_d = (av.bit_length() - 1) // sec_cols
            if is_liar and liar_vals is not None:
                truth_val = MINE if is_liar_prime else SAFE
                sv = liar_vals[idx]
                if sv != truth_val:
                    lo_d = lo_d - 1 if lo_d > 0 else 0
                    hi_d = hi_d + 1 if hi_d < deg else deg
            lo = lo_d if lo_d >= m else m
            hi = hi_d if hi_d <= hi_m else hi_m
            if lo > hi:
                return None
            u_masks.append(u_m)
            lo_rems.append(lo - m)
            hi_rems.append(hi - m)
            continue

        # kind == 0: fixed numeric / interval clue (optionally wrapped in [2L]/[2L'])
        if not is_liar or liar_vals is None:
            lo = lo_fix if lo_fix >= m else m
            hi = hi_fix if hi_fix <= hi_m else hi_m
            if lo > hi:
                return None
            u_masks.append(u_m)
            lo_rems.append(lo - m)
            hi_rems.append(hi - m)
            continue

        truth_val = MINE if is_liar_prime else SAFE
        liar_val = SAFE if is_liar_prime else MINE
        sv = liar_vals[idx]
        if lo_fix == hi_fix:
            target = lo_fix
            if sv == truth_val:
                if target < m or target > hi_m:
                    return None
                lo = hi = target
            elif sv == liar_val:
                t_lo = target - 1
                t_hi = target + 1
                l1 = t_lo >= 0 and m <= t_lo <= hi_m
                l2 = t_hi <= deg and m <= t_hi <= hi_m
                if l1:
                    lo = t_lo
                    hi = t_hi if l2 else t_lo
                elif l2:
                    lo = hi = t_hi
                else:
                    return None
            else:
                t_ok = m <= target <= hi_m
                t_lo = target - 1
                t_hi = target + 1
                l1 = t_lo >= 0 and m <= t_lo <= hi_m
                l2 = t_hi <= deg and m <= t_hi <= hi_m
                lo = 99
                hi = -1
                if l1:
                    lo = t_lo
                    hi = t_lo
                if t_ok:
                    if target < lo:
                        lo = target
                    if target > hi:
                        hi = target
                if l2:
                    if t_hi < lo:
                        lo = t_hi
                    hi = t_hi
                if hi < 0:
                    return None
        else:
            lo_d = lo_fix if sv == truth_val else (lo_fix - 1 if lo_fix > 0 else 0)
            hi_d = hi_fix if sv == truth_val else (hi_fix + 1 if hi_fix < deg else deg)
            lo = lo_d if lo_d >= m else m
            hi = hi_d if hi_d <= hi_m else hi_m
            if lo > hi:
                return None
        u_masks.append(u_m)
        lo_rems.append(lo - m)
        hi_rems.append(hi - m)
    return u_masks, lo_rems, hi_rems


def _propagate_injective_cols_into_rows(
    arr: list[int],
    assign_fn,
    t_rows: int,
    t_cols: int,
) -> bool:
    """Enforce exact 1 MINE per column (0..t_cols-1) and at most 1 MINE per row (0..t_rows-1)."""
    changed = True
    while changed:
        changed = False
        for c in range(t_cols):
            ones = 0
            u_cnt = 0
            u_last = -1
            for r in range(t_rows):
                v = arr[r * t_cols + c]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
                    u_last = r
            if ones > 1:
                return False
            if ones == 1:
                if u_cnt > 0:
                    for r in range(t_rows):
                        if arr[r * t_cols + c] == UNKNOWN:
                            if not assign_fn(r * t_cols + c, SAFE):
                                return False
                            changed = True
            elif u_cnt == 0:
                return False
            elif u_cnt == 1:
                if not assign_fn(u_last * t_cols + c, MINE):
                    return False
                changed = True

        for r in range(t_rows):
            base = r * t_cols
            ones = 0
            u_cnt = 0
            for c in range(t_cols):
                v = arr[base + c]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
            if ones > 1:
                return False
            if ones == 1 and u_cnt > 0:
                for c in range(t_cols):
                    if arr[base + c] == UNKNOWN:
                        if not assign_fn(base + c, SAFE):
                            return False
                        changed = True

    # Kuhn bipartite matching: every column c in 0..t_cols-1 must match a distinct row r in 0..t_rows-1
    match_row = [-1] * t_rows
    col_matched = [False] * t_cols
    for c in range(t_cols):
        for r in range(t_rows):
            if arr[r * t_cols + c] == MINE:
                if match_row[r] != -1:
                    return False
                match_row[r] = c
                col_matched[c] = True
                break

    def aug(c: int, seen: list[bool]) -> bool:
        for r in range(t_rows):
            if seen[r] or arr[r * t_cols + c] == SAFE:
                continue
            seen[r] = True
            mc = match_row[r]
            if mc == -1 or (not col_matched[mc] and aug(mc, seen)) or (
                col_matched[mc] and arr[r * t_cols + mc] != MINE and aug(mc, seen)
            ):
                match_row[r] = c
                return True
        return False

    for c in range(t_cols):
        if not col_matched[c]:
            if not aug(c, [False] * t_rows):
                return False

    return True


def unbalanced_uses_shared_secondary(
    game_state: GameState,
    rules: set[RuleId] | list[RuleId] | None = None,
) -> bool:
    """Return True when `[2U]` shares the secondary tracking board with `[2E]` or `[2L]`/`[2L']`.

    - `[2U][2E]` (2-grid) and `[2U][2E][2L]` / `[2U][2E][2U']` (3-grid): `[2U]` shares the
      `[2E]` secondary tracking board whose letters `A..` simultaneously encode `[2E]` clue
      values and `[2U]` column mine counts (`col = column/letter`, `row = digit/mine count`).
    - `[2U][2L]` / `[2U][2L']` (2-grid, no `[&&]`): when `tertiary_board is None` (and no
      `[&&]` puzzle tag), `[2U]` and `[2L]`/`[2L']` share the single `k x k` secondary tracking
      board (`row = mine count & primary row`, `col = column index & primary col`).
    """
    rset = set(rules) if rules is not None else set(game_state.hud.rules)
    if RuleId.R2U not in rset:
        return False
    if RuleId.R2E_CARET in rset or RuleId.R2I in rset:
        return False
    board = game_state.board
    if board is None:
        return False
    sec = game_state.secondary_board

    if RuleId.R2E in rset:
        has_extra_tert = (
            RuleId.R2L in rset or RuleId.R2L_PRIME in rset or RuleId.R2U_PRIME in rset
        )
        if not has_extra_tert and game_state.tertiary_board is not None:
            return False
        if sec is not None:
            return sec.cols == board.cols and board.cols <= sec.rows <= board.rows + 1
        k = 3 if RuleId.R2M in rset else (5 if RuleId.R2X in rset else board.rows)
        return k == board.cols and board.cols <= k <= board.rows + 1

    has_liar = RuleId.R2L in rset or RuleId.R2L_PRIME in rset
    if has_liar and RuleId.R2U_PRIME not in rset:
        if game_state.tertiary_board is not None:
            return False
        if game_state.hud.puzzle_id and "[&&]" in game_state.hud.puzzle_id:
            return False
        if board.rows != board.cols:
            return False
        if sec is not None:
            return sec.rows == board.rows and sec.cols == board.cols
        return True

    return False


def unbalanced_prime_uses_shared_secondary(
    game_state: GameState,
    rules: set[RuleId] | list[RuleId] | None = None,
) -> bool:
    """Return True when 2-grid `[2U'][2L]` / `[2U'][2L']` (no `[&&]`) share one `k x k` secondary board.

    Cell `(r, c)` on the shared secondary board is locked (`'O'`) iff primary row `r` has exact
    `c` mines AND primary cell `(r, c)` is the unique liar (or non-liar) in row `r` and column `c`.
    """
    rset = set(rules) if rules is not None else set(game_state.hud.rules)
    if RuleId.R2U_PRIME not in rset:
        return False
    if any(r in rset for r in (RuleId.R2U, RuleId.R2E, RuleId.R2E_CARET, RuleId.R2I)):
        return False
    if RuleId.R2L not in rset and RuleId.R2L_PRIME not in rset:
        return False
    if game_state.tertiary_board is not None:
        return False
    if game_state.hud.puzzle_id and "[&&]" in game_state.hud.puzzle_id:
        return False
    board = game_state.board
    if board is None or board.rows != board.cols:
        return False
    sec = game_state.secondary_board
    if sec is not None:
        return sec.rows == board.rows and sec.cols == board.cols
    return True


class Unbalanced2UConstraint(RuleConstraint):
    """Each primary board column contains a pairwise distinct number of mines.

    Couples primary column mine counts with the secondary tracking matrix
    (standalone `[2U]` or shared with `[2E]` in `[2U][2E]` / `[2U][2E][2L]`),
    or with the tertiary tracking matrix when stacked with an incompatible
    secondary-board clue rule (`[2L]`, `[2L']`, `[2I]`, `[2E^]`, etc.).
    Matrix layout: `row = mine_count`, `col = column_index`.
    """

    rule_id = RuleId.R2U
    is_clue_rule = False

    def __init__(self, game_state: GameState, *, use_tertiary: bool = False) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Unbalanced [2U] constraint")
        self.rows = board.rows
        self.cols = board.cols
        if self.cols > self.rows + 1:
            raise UnsatisfiableBoardError(
                f"Unbalanced [2U] impossible on {self.rows}x{self.cols} board (more columns than possible counts)"
            )
        self.use_tertiary = use_tertiary
        track_board = game_state.tertiary_board if use_tertiary else game_state.secondary_board
        if track_board is not None:
            if track_board.cols != self.cols or not (self.cols <= track_board.rows <= self.rows + 1):
                raise UnsatisfiableBoardError(
                    f"Unbalanced [2U] tracking board shape {track_board.rows}x{track_board.cols} "
                    f"incompatible with {self.rows}x{self.cols} primary board"
                )
            self.t_rows = track_board.rows
        else:
            tm = game_state.hud.total_mines
            if self.rows == self.cols and (tm is None or tm == self.cols * (self.cols - 1) // 2):
                self.t_rows = self.cols
            else:
                self.t_rows = self.rows + 1

        rset = set(game_state.hud.rules)
        has_liar = RuleId.R2L in rset or RuleId.R2L_PRIME in rset
        self.shared_with_liar = (
            has_liar
            and not use_tertiary
            and game_state.tertiary_board is None
            and not (game_state.hud.puzzle_id and "[&&]" in game_state.hud.puzzle_id)
            and self.rows == self.cols
            and self.t_rows == self.cols
        )
        if not has_liar:
            self.liar_target: str | None = None
        elif self.shared_with_liar:
            self.liar_target = "sec"
        else:
            self.liar_target = "sec" if use_tertiary else "tert"
        self.col_cells: list[list[int]] = [
            [r * self.cols + c for r in range(self.rows)] for c in range(self.cols)
        ]
        self.col_masks: list[int] = [
            sum(1 << idx for idx in indices) for indices in self.col_cells
        ]
        self._lin_clues = _extract_linear_clues(game_state, self.rows, self.cols)
        self._col_overlap_clues: list[list[int]] = [
            [
                ci
                for ci, spec in enumerate(self._lin_clues)
                if spec[6] & self.col_masks[c]
            ]
            for c in range(self.cols)
        ]
        self._cached_t_rows = -1
        self._t_col_masks: list[int] = []
        self._t_prefix_masks: list[list[int]] = []
        self._t_suffix_masks: list[list[int]] = []
        self._t_row_masks: list[int] = []

    def _ensure_track_masks(self, t_rows: int) -> None:
        if self._cached_t_rows == t_rows:
            return
        cols = self.cols
        self._cached_t_rows = t_rows
        self._t_col_masks = [
            sum(1 << (d * cols + c) for d in range(t_rows)) for c in range(cols)
        ]
        # prefix[c][lo] = bits for d < lo; suffix[c][hi] = bits for d > hi
        self._t_prefix_masks = []
        self._t_suffix_masks = []
        for c in range(cols):
            pref = [0] * (t_rows + 1)
            for d in range(t_rows):
                pref[d + 1] = pref[d] | (1 << (d * cols + c))
            full = pref[t_rows]
            suff = [0] * (t_rows + 1)
            for hi in range(t_rows):
                suff[hi] = full ^ pref[hi + 1]
            self._t_prefix_masks.append(pref)
            self._t_suffix_masks.append(suff)
        row_all = (1 << cols) - 1
        self._t_row_masks = [row_all << (d * cols) for d in range(t_rows)]

    def propagate(self, state: SolverState) -> bool:
        cols = self.cols
        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)

        # Compute current mine and unknown counts per column via 64-bit bitmasks
        mm = state.mine_mask
        sm = state.safe_mask
        um = state.all_mask ^ mm ^ sm
        col_masks = self.col_masks
        col_m = [(cmask & mm).bit_count() for cmask in col_masks]
        col_u = [(cmask & um).bit_count() for cmask in col_masks]

        # Cross-rule [2L]/[2L'] coupling: a column with no known SAFE cell eligible to
        # hold its mandatory liar/non-liar ('O') must reserve >= 1 UNKNOWN cell as SAFE.
        l_sm = -1
        liar_vals: list[int] | None = None
        if self.liar_target == "sec" and state.sec_n == state.n:
            l_sm = state.sec_safe_mask
            liar_vals = state.sec_vals
        elif self.liar_target == "tert" and state.tert_n == state.n:
            l_sm = state.tert_safe_mask
            liar_vals = state.tert_vals

        extra_safe: list[int] | None = None
        if l_sm >= 0:
            safe_can = sm & ~l_sm
            unk_can = um & ~l_sm
            extra_safe = [0] * cols
            for c in range(cols):
                cmask = col_masks[c]
                if not (safe_can & cmask):
                    if not (unk_can & cmask):
                        return False
                    extra_safe[c] = 1

        # Cross-rule linear clue <-> column interval tightening
        clue_u: list[int] | None = None
        clue_lo: list[int] | None = None
        clue_hi: list[int] | None = None
        col_lo_tight = [col_m[c] for c in range(cols)]
        col_hi_tight = [
            col_m[c] + col_u[c] - (extra_safe[c] if extra_safe is not None else 0)
            for c in range(cols)
        ]
        if self._lin_clues:
            c_res = _compute_clue_rem_intervals(self._lin_clues, state, mm, um, liar_vals)
            if c_res is None:
                return False
            clue_u, clue_lo, clue_hi = c_res
            for c in range(cols):
                c_um = col_masks[c] & um
                if not c_um:
                    continue
                m_c = col_m[c]
                lo_c = col_lo_tight[c]
                hi_c = col_hi_tight[c]
                for ci in self._col_overlap_clues[c]:
                    cu = clue_u[ci]
                    if not (cu & c_um):
                        continue
                    min_c = m_c + clue_lo[ci] - (cu & ~c_um).bit_count()
                    if min_c > lo_c:
                        lo_c = min_c
                    max_c = m_c + clue_hi[ci] + (c_um & ~cu).bit_count()
                    if max_c < hi_c:
                        hi_c = max_c
                if lo_c > hi_c:
                    return False
                col_lo_tight[c] = lo_c
                col_hi_tight[c] = hi_c

        if not has_track:
            # Tracking-free fallback: Hall/Kuhn matching of columns into 0..rows
            t_rows = self.rows + 1
            match_row = [-1] * t_rows

            def aug_free(c: int, seen: list[bool]) -> bool:
                for d in range(col_lo_tight[c], col_hi_tight[c] + 1):
                    if seen[d]:
                        continue
                    seen[d] = True
                    mc = match_row[d]
                    if mc == -1 or aug_free(mc, seen):
                        match_row[d] = c
                        return True
                return False

            for c in range(cols):
                if not aug_free(c, [False] * t_rows):
                    return False
            return True

        if self.use_tertiary:
            t_rows = state.tert_rows
            arr = state.tert_vals
            assign_fn = state.assign_tert
            t_mm = state.tert_mine_mask
            t_sm = state.tert_safe_mask
            t_all = state.tert_all_mask
        else:
            t_rows = state.sec_rows
            arr = state.sec_vals
            assign_fn = state.assign_sec
            t_mm = state.sec_mine_mask
            t_sm = state.sec_safe_mask
            t_all = state.sec_all_mask

        self._ensure_track_masks(t_rows)
        t_um = t_all ^ t_mm ^ t_sm
        t_pref = self._t_prefix_masks
        t_suff = self._t_suffix_masks

        # 0. Exact sum check / single omitted count rejection when t_rows == cols or cols + 1
        tm = state.total_mines
        skip_sum_tighten = False
        if tm is not None:
            if t_rows == cols:
                if tm != cols * (cols - 1) // 2:
                    return False
                skip_sum_tighten = True
            elif t_rows == cols + 1:
                omitted = t_rows * (t_rows - 1) // 2 - tm
                if omitted < 0 or omitted >= t_rows:
                    return False
                om_mask = self._t_row_masks[omitted]
                if om_mask & t_mm:
                    return False
                to_rej = om_mask & t_um
                while to_rej:
                    lsb = to_rej & -to_rej
                    if not assign_fn(lsb.bit_length() - 1, SAFE):
                        return False
                    t_sm |= lsb
                    t_um ^= lsb
                    to_rej ^= lsb

        # 1. Primary column intervals -> tracking board rejections/locks (bitmask)
        shared_liar = self.shared_with_liar
        for c in range(cols):
            lo = col_lo_tight[c]
            hi = col_hi_tight[c]
            u = col_u[c]
            if lo >= t_rows or hi < lo:
                return False
            hi_clamped = hi if hi < t_rows else t_rows - 1
            bad = t_pref[c][lo] | t_suff[c][hi_clamped]
            # Shared 2-grid [2U][2L]/[2U][2L']: locking sec[d, c] = O forces primary (d, c) SAFE
            # (liar/non-liar), so d == col_m[c] + col_u[c] is unreachable if primary (d, c) is UNKNOWN.
            if shared_liar and u > 0:
                max_raw = col_m[c] + u
                if max_raw < t_rows:
                    top_bit = 1 << (max_raw * cols + c)
                    if um & top_bit:
                        bad |= top_bit
            if bad & t_mm:
                return False
            to_rej = bad & t_um
            while to_rej:
                lsb = to_rej & -to_rej
                if not assign_fn(lsb.bit_length() - 1, SAFE):
                    return False
                t_sm |= lsb
                t_um ^= lsb
                to_rej ^= lsb
            if u == 0:
                sidx = col_m[c] * cols + c
                bit = 1 << sidx
                if t_sm & bit:
                    return False
                if shared_liar and (mm & bit):
                    return False
                if t_um & bit:
                    if not assign_fn(sidx, MINE):
                        return False
                    t_mm |= bit
                    t_um ^= bit

        # 2. AllDifferent / Bijection propagation on tracking board
        if t_rows == cols:
            ok = (
                propagate_tert_bijection(state, cols)
                if self.use_tertiary
                else propagate_bijection(state, cols)
            )
            if not ok:
                return False
        else:
            if self.use_tertiary:
                cached_ok = (
                    state._tert_bij_clean_seq == state.tert_change_seq
                    and state._tert_bij_clean_k == cols
                    and state._tert_bij_clean_deg == -t_rows
                )
            else:
                cached_ok = (
                    state._sec_bij_clean_seq == state.sec_change_seq
                    and state._sec_bij_clean_k == cols
                    and state._sec_bij_clean_deg == -t_rows
                )
            if not cached_ok:
                if not _propagate_injective_cols_into_rows(arr, assign_fn, t_rows, cols):
                    return False
                if self.use_tertiary:
                    state._tert_bij_clean_seq = state.tert_change_seq
                    state._tert_bij_clean_k = cols
                    state._tert_bij_clean_deg = -t_rows
                else:
                    state._sec_bij_clean_seq = state.sec_change_seq
                    state._sec_bij_clean_k = cols
                    state._sec_bij_clean_deg = -t_rows

        # Refresh tracking masks after bijection propagation
        if self.use_tertiary:
            t_mm = state.tert_mine_mask
            t_sm = state.tert_safe_mask
        else:
            t_mm = state.sec_mine_mask
            t_sm = state.sec_safe_mask
        t_avail_all = t_all ^ t_sm

        # 3. Extract [lo_dom, hi_dom] per column via bit_length + optional sum tightening
        lo_dom = [0] * cols
        hi_dom = [0] * cols
        t_col_masks = self._t_col_masks
        for c in range(cols):
            av = t_col_masks[c] & t_avail_all
            if not av:
                return False
            lo_dom[c] = ((av & -av).bit_length() - 1) // cols
            hi_dom[c] = (av.bit_length() - 1) // cols

        if tm is not None and not skip_sum_tighten:
            sum_lo = sum(lo_dom)
            sum_hi = sum(hi_dom)
            if tm < sum_lo or tm > sum_hi:
                return False
            t_um = t_avail_all ^ t_mm
            for c in range(cols):
                min_allowed = tm - (sum_hi - hi_dom[c])
                max_allowed = tm - (sum_lo - lo_dom[c])
                if min_allowed <= lo_dom[c] and max_allowed >= hi_dom[c]:
                    continue
                if min_allowed > max_allowed or min_allowed >= t_rows or max_allowed < 0:
                    return False
                lo_c = min_allowed if min_allowed > 0 else 0
                hi_c = max_allowed if max_allowed < t_rows else t_rows - 1
                bad = t_pref[c][lo_c] | t_suff[c][hi_c]
                if bad & t_mm:
                    return False
                to_rej = bad & t_um
                while to_rej:
                    lsb = to_rej & -to_rej
                    if not assign_fn(lsb.bit_length() - 1, SAFE):
                        return False
                    t_sm |= lsb
                    t_um ^= lsb
                    t_avail_all ^= lsb
                    to_rej ^= lsb
                av = t_col_masks[c] & t_avail_all
                if not av:
                    return False
                lo_dom[c] = ((av & -av).bit_length() - 1) // cols
                hi_dom[c] = (av.bit_length() - 1) // cols

        # 4. Tracking board bounds -> primary column forcing (including clue-overlap differences)
        if shared_liar:
            l_sm = t_sm
        for c in range(cols):
            u = col_u[c]
            if u == 0:
                continue
            m = col_m[c]
            ex = extra_safe[c] if extra_safe is not None else 0
            if m + u - ex < lo_dom[c] or m > hi_dom[c]:
                return False
            c_um = col_masks[c] & um
            if m == hi_dom[c]:
                if not _assign_mask(state, c_um, SAFE):
                    return False
            elif m + u == lo_dom[c]:
                if not _assign_mask(state, c_um, MINE):
                    return False
            else:
                if ex == 1 and m + u - 1 == lo_dom[c]:
                    # Exactly 1 unknown in column c can be SAFE, and it must be the liar ('O'),
                    # so every unknown already rejected on the liar board must be a MINE.
                    forced_mines = c_um & l_sm
                    if forced_mines and not _assign_mask(state, forced_mines, MINE):
                        return False
                if clue_u is not None and clue_lo is not None and clue_hi is not None:
                    l_lo_rem = lo_dom[c] - m
                    l_hi_rem = hi_dom[c] - m
                    for ci in self._col_overlap_clues[c]:
                        cu = clue_u[ci]
                        if not (cu & c_um):
                            continue
                        diff_c = cu & ~c_um
                        diff_l = c_um & ~cu
                        n_c = diff_c.bit_count()
                        n_l = diff_l.bit_count()
                        c_lo_r = clue_lo[ci]
                        c_hi_r = clue_hi[ci]
                        if c_lo_r - l_hi_rem > n_c or l_lo_rem - c_hi_r > n_l:
                            return False
                        if c_lo_r - l_hi_rem == n_c:
                            if diff_c and not _assign_mask(state, diff_c, MINE):
                                return False
                            if diff_l and not _assign_mask(state, diff_l, SAFE):
                                return False
                        elif l_lo_rem - c_hi_r == n_l:
                            if diff_l and not _assign_mask(state, diff_l, MINE):
                                return False
                            if diff_c and not _assign_mask(state, diff_c, SAFE):
                                return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        cols = self.cols
        counts = [
            sum(1 for idx in indices if vals[idx] == MINE) for indices in self.col_cells
        ]
        if len(set(counts)) != cols:
            return False

        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)
        if not has_track:
            return True

        if self.use_tertiary:
            t_rows = state.tert_rows
            arr = state.tert_vals
            if t_rows == cols and not check_tert_bijection_complete(state, cols):
                return False
        else:
            t_rows = state.sec_rows
            arr = state.sec_vals
            if t_rows == cols and not check_bijection_complete(state, cols):
                return False

        if any(v == UNKNOWN for v in arr):
            return False
        for c, cnt in enumerate(counts):
            if cnt >= t_rows:
                return False
            for d in range(t_rows):
                expected = MINE if d == cnt else SAFE
                if arr[d * cols + c] != expected:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        if self.use_tertiary or state.sec_n == 0 or state.sec_rows != self.cols:
            return []
        if state.unknown_count > 0:
            return []
        return choose_bijection_branch(state, self.cols)

    def priority_tert_branch_candidates(self, state: SolverState) -> list[int]:
        if not self.use_tertiary or state.tert_n == 0 or state.tert_rows != self.cols:
            return []
        if state.unknown_count > 0:
            return []
        return choose_tert_bijection_branch(state, self.cols)

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        for indices in self.col_cells:
            unks = [idx for idx in indices if vals[idx] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks


def _propagate_injective_rows_into_cols(
    arr: list[int],
    assign_fn,
    rows: int,
    t_cols: int,
) -> bool:
    """Enforce exact 1 MINE per row (0..rows-1) and at most 1 MINE per column (0..t_cols-1)."""
    changed = True
    while changed:
        changed = False
        for r in range(rows):
            base = r * t_cols
            ones = 0
            u_cnt = 0
            u_last = -1
            for d in range(t_cols):
                v = arr[base + d]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
                    u_last = d
            if ones > 1:
                return False
            if ones == 1:
                if u_cnt > 0:
                    for d in range(t_cols):
                        if arr[base + d] == UNKNOWN:
                            if not assign_fn(base + d, SAFE):
                                return False
                            changed = True
            elif u_cnt == 0:
                return False
            elif u_cnt == 1:
                if not assign_fn(base + u_last, MINE):
                    return False
                changed = True

        for d in range(t_cols):
            ones = 0
            u_cnt = 0
            for r in range(rows):
                v = arr[r * t_cols + d]
                if v == MINE:
                    ones += 1
                elif v == UNKNOWN:
                    u_cnt += 1
            if ones > 1:
                return False
            if ones == 1 and u_cnt > 0:
                for r in range(rows):
                    if arr[r * t_cols + d] == UNKNOWN:
                        if not assign_fn(r * t_cols + d, SAFE):
                            return False
                        changed = True

    # Kuhn bipartite matching: every row r in 0..rows-1 must match a distinct col d in 0..t_cols-1
    match_col = [-1] * t_cols
    row_matched = [False] * rows
    for r in range(rows):
        base = r * t_cols
        for d in range(t_cols):
            if arr[base + d] == MINE:
                if match_col[d] != -1:
                    return False
                match_col[d] = r
                row_matched[r] = True
                break

    def aug(r: int, seen: list[bool]) -> bool:
        base = r * t_cols
        for d in range(t_cols):
            if seen[d] or arr[base + d] == SAFE:
                continue
            seen[d] = True
            mr = match_col[d]
            if mr == -1 or (not row_matched[mr] and aug(mr, seen)) or (
                row_matched[mr] and arr[mr * t_cols + d] != MINE and aug(mr, seen)
            ):
                match_col[d] = r
                return True
        return False

    for r in range(rows):
        if not row_matched[r]:
            if not aug(r, [False] * t_cols):
                return False

    return True


class UnbalancedPrime2UConstraint(RuleConstraint):
    """Each primary board row contains a pairwise distinct number of mines (`[2U']` Unbalanced').

    Couples primary row mine counts with the tertiary tracking matrix in 3-grid layouts
    (such as `2W` = `[2U][2U'][&&]`, where the left grid tracks `[2U']` rows `V..Z` and
    the right grid tracks `[2U]` columns `A..E`, or `[2U']` paired with a clue tracking
    rule), or with the secondary tracking matrix when `[2U']` is the only tracking rule.
    Matrix layout: `row = row_index`, `col = mine_count`.
    """

    rule_id = RuleId.R2U_PRIME
    is_clue_rule = False

    def __init__(self, game_state: GameState, *, use_tertiary: bool = False) -> None:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Unbalanced' [2U'] constraint")
        self.rows = board.rows
        self.cols = board.cols
        if self.rows > self.cols + 1:
            raise UnsatisfiableBoardError(
                f"Unbalanced' [2U'] impossible on {self.rows}x{self.cols} board (more rows than possible counts)"
            )
        self.use_tertiary = use_tertiary
        track_board = game_state.tertiary_board if use_tertiary else game_state.secondary_board
        if track_board is not None:
            if track_board.rows != self.rows or not (self.rows <= track_board.cols <= self.cols + 1):
                raise UnsatisfiableBoardError(
                    f"Unbalanced' [2U'] tracking board shape {track_board.rows}x{track_board.cols} "
                    f"incompatible with {self.rows}x{self.cols} primary board"
                )
            self.t_cols = track_board.cols
        else:
            tm = game_state.hud.total_mines
            if self.rows == self.cols and (tm is None or tm == self.rows * (self.rows - 1) // 2):
                self.t_cols = self.rows
            else:
                self.t_cols = self.cols + 1

        rset = set(game_state.hud.rules)
        has_liar = RuleId.R2L in rset or RuleId.R2L_PRIME in rset
        self.shared_with_liar = (
            has_liar
            and not use_tertiary
            and game_state.tertiary_board is None
            and not (game_state.hud.puzzle_id and "[&&]" in game_state.hud.puzzle_id)
            and self.rows == self.cols
            and self.t_cols == self.rows
        )
        if not has_liar:
            self.liar_target: str | None = None
        elif self.shared_with_liar:
            self.liar_target = "sec"
        else:
            self.liar_target = "sec" if use_tertiary else "tert"
        self.row_cells: list[list[int]] = [
            [r * self.cols + c for c in range(self.cols)] for r in range(self.rows)
        ]
        self.row_masks: list[int] = [
            sum(1 << idx for idx in indices) for indices in self.row_cells
        ]
        self._lin_clues = _extract_linear_clues(game_state, self.rows, self.cols)
        self._row_overlap_clues: list[list[int]] = [
            [
                ci
                for ci, spec in enumerate(self._lin_clues)
                if spec[6] & self.row_masks[r]
            ]
            for r in range(self.rows)
        ]
        self._cached_t_cols = -1
        self._t_row_all = 0
        self._t_col_masks: list[int] = []

    def _ensure_track_masks(self, t_cols: int) -> None:
        if self._cached_t_cols == t_cols:
            return
        rows = self.rows
        self._cached_t_cols = t_cols
        self._t_row_all = (1 << t_cols) - 1
        self._t_col_masks = [
            sum(1 << (r * t_cols + d) for r in range(rows)) for d in range(t_cols)
        ]

    def propagate(self, state: SolverState) -> bool:
        rows = self.rows
        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)

        # Compute current mine and unknown counts per row via 64-bit bitmasks
        mm = state.mine_mask
        sm = state.safe_mask
        um = state.all_mask ^ mm ^ sm
        row_masks = self.row_masks
        row_m = [(rmask & mm).bit_count() for rmask in row_masks]
        row_u = [(rmask & um).bit_count() for rmask in row_masks]

        # Cross-rule [2L]/[2L'] coupling: a row with no known SAFE cell eligible to
        # hold its mandatory liar/non-liar ('O') must reserve >= 1 UNKNOWN cell as SAFE.
        l_sm = -1
        liar_vals: list[int] | None = None
        if self.liar_target == "sec" and state.sec_n == state.n:
            l_sm = state.sec_safe_mask
            liar_vals = state.sec_vals
        elif self.liar_target == "tert" and state.tert_n == state.n:
            l_sm = state.tert_safe_mask
            liar_vals = state.tert_vals

        extra_safe: list[int] | None = None
        if l_sm >= 0:
            safe_can = sm & ~l_sm
            unk_can = um & ~l_sm
            extra_safe = [0] * rows
            for r in range(rows):
                rmask = row_masks[r]
                if not (safe_can & rmask):
                    if not (unk_can & rmask):
                        return False
                    extra_safe[r] = 1

        # Cross-rule linear clue <-> row interval tightening
        clue_u: list[int] | None = None
        clue_lo: list[int] | None = None
        clue_hi: list[int] | None = None
        row_lo_tight = [row_m[r] for r in range(rows)]
        row_hi_tight = [
            row_m[r] + row_u[r] - (extra_safe[r] if extra_safe is not None else 0)
            for r in range(rows)
        ]
        if self._lin_clues:
            c_res = _compute_clue_rem_intervals(self._lin_clues, state, mm, um, liar_vals)
            if c_res is None:
                return False
            clue_u, clue_lo, clue_hi = c_res
            for r in range(rows):
                r_um = row_masks[r] & um
                if not r_um:
                    continue
                m_r = row_m[r]
                lo_r = row_lo_tight[r]
                hi_r = row_hi_tight[r]
                for ci in self._row_overlap_clues[r]:
                    cu = clue_u[ci]
                    if not (cu & r_um):
                        continue
                    min_r = m_r + clue_lo[ci] - (cu & ~r_um).bit_count()
                    if min_r > lo_r:
                        lo_r = min_r
                    max_r = m_r + clue_hi[ci] + (r_um & ~cu).bit_count()
                    if max_r < hi_r:
                        hi_r = max_r
                if lo_r > hi_r:
                    return False
                row_lo_tight[r] = lo_r
                row_hi_tight[r] = hi_r

        if not has_track:
            # Tracking-free fallback: Hall/Kuhn matching of rows into 0..cols
            t_cols = self.cols + 1
            match_col = [-1] * t_cols

            def aug_free(r: int, seen: list[bool]) -> bool:
                for d in range(row_lo_tight[r], row_hi_tight[r] + 1):
                    if seen[d]:
                        continue
                    seen[d] = True
                    mr = match_col[d]
                    if mr == -1 or aug_free(mr, seen):
                        match_col[d] = r
                        return True
                return False

            for r in range(rows):
                if not aug_free(r, [False] * t_cols):
                    return False
            return True

        if self.use_tertiary:
            t_cols = state.tert_cols
            arr = state.tert_vals
            assign_fn = state.assign_tert
            t_mm = state.tert_mine_mask
            t_sm = state.tert_safe_mask
            t_all = state.tert_all_mask
        else:
            t_cols = state.sec_cols
            arr = state.sec_vals
            assign_fn = state.assign_sec
            t_mm = state.sec_mine_mask
            t_sm = state.sec_safe_mask
            t_all = state.sec_all_mask

        self._ensure_track_masks(t_cols)
        t_um = t_all ^ t_mm ^ t_sm
        t_row_all = self._t_row_all

        # 0. Exact sum check / single omitted count rejection when t_cols == rows or rows + 1
        tm = state.total_mines
        skip_sum_tighten = False
        if tm is not None:
            if t_cols == rows:
                if tm != rows * (rows - 1) // 2:
                    return False
                skip_sum_tighten = True
            elif t_cols == rows + 1:
                omitted = t_cols * (t_cols - 1) // 2 - tm
                if omitted < 0 or omitted >= t_cols:
                    return False
                om_mask = self._t_col_masks[omitted]
                if om_mask & t_mm:
                    return False
                to_rej = om_mask & t_um
                while to_rej:
                    lsb = to_rej & -to_rej
                    if not assign_fn(lsb.bit_length() - 1, SAFE):
                        return False
                    t_sm |= lsb
                    t_um ^= lsb
                    to_rej ^= lsb

        # 1. Primary row intervals -> tracking board rejections/locks (bitmask)
        shared_liar = self.shared_with_liar
        for r in range(rows):
            lo = row_lo_tight[r]
            hi = row_hi_tight[r]
            u = row_u[r]
            if lo >= t_cols or hi < lo:
                return False
            hi_clamped = hi if hi < t_cols else t_cols - 1
            base = r * t_cols
            allowed_local = ((1 << (hi_clamped + 1)) - 1) ^ ((1 << lo) - 1)
            bad = (t_row_all ^ allowed_local) << base
            # Shared 2-grid [2U'][2L]/[2U'][2L']: locking sec[r, d] = O forces primary (r, d) SAFE
            # (liar/non-liar), so d == row_m[r] + row_u[r] is unreachable if primary (r, d) is UNKNOWN.
            if shared_liar and u > 0:
                max_raw = row_m[r] + u
                if max_raw < t_cols:
                    top_bit = 1 << (base + max_raw)
                    if um & top_bit:
                        bad |= top_bit
            if bad & t_mm:
                return False
            to_rej = bad & t_um
            while to_rej:
                lsb = to_rej & -to_rej
                if not assign_fn(lsb.bit_length() - 1, SAFE):
                    return False
                t_sm |= lsb
                t_um ^= lsb
                to_rej ^= lsb
            if u == 0:
                sidx = base + row_m[r]
                bit = 1 << sidx
                if t_sm & bit:
                    return False
                if shared_liar and (mm & bit):
                    return False
                if t_um & bit:
                    if not assign_fn(sidx, MINE):
                        return False
                    t_mm |= bit
                    t_um ^= bit

        # 2. AllDifferent / Bijection propagation on tracking board
        if t_cols == rows:
            ok = (
                propagate_tert_bijection(state, rows)
                if self.use_tertiary
                else propagate_bijection(state, rows)
            )
            if not ok:
                return False
        else:
            if self.use_tertiary:
                cached_ok = (
                    state._tert_bij_clean_seq == state.tert_change_seq
                    and state._tert_bij_clean_k == rows
                    and state._tert_bij_clean_deg == -t_cols
                )
            else:
                cached_ok = (
                    state._sec_bij_clean_seq == state.sec_change_seq
                    and state._sec_bij_clean_k == rows
                    and state._sec_bij_clean_deg == -t_cols
                )
            if not cached_ok:
                if not _propagate_injective_rows_into_cols(arr, assign_fn, rows, t_cols):
                    return False
                if self.use_tertiary:
                    state._tert_bij_clean_seq = state.tert_change_seq
                    state._tert_bij_clean_k = rows
                    state._tert_bij_clean_deg = -t_cols
                else:
                    state._sec_bij_clean_seq = state.sec_change_seq
                    state._sec_bij_clean_k = rows
                    state._sec_bij_clean_deg = -t_cols

        # Refresh tracking masks after bijection propagation
        if self.use_tertiary:
            t_mm = state.tert_mine_mask
            t_sm = state.tert_safe_mask
        else:
            t_mm = state.sec_mine_mask
            t_sm = state.sec_safe_mask
        t_avail_all = t_all ^ t_sm

        # 3. Extract [lo_dom, hi_dom] per row via bit_length + optional sum tightening
        lo_dom = [0] * rows
        hi_dom = [0] * rows
        for r in range(rows):
            av = (t_avail_all >> (r * t_cols)) & t_row_all
            if not av:
                return False
            lo_dom[r] = (av & -av).bit_length() - 1
            hi_dom[r] = av.bit_length() - 1

        if tm is not None and not skip_sum_tighten:
            sum_lo = sum(lo_dom)
            sum_hi = sum(hi_dom)
            if tm < sum_lo or tm > sum_hi:
                return False
            t_um = t_avail_all ^ t_mm
            for r in range(rows):
                min_allowed = tm - (sum_hi - hi_dom[r])
                max_allowed = tm - (sum_lo - lo_dom[r])
                if min_allowed <= lo_dom[r] and max_allowed >= hi_dom[r]:
                    continue
                if min_allowed > max_allowed or min_allowed >= t_cols or max_allowed < 0:
                    return False
                lo_r = min_allowed if min_allowed > 0 else 0
                hi_r = max_allowed if max_allowed < t_cols else t_cols - 1
                base = r * t_cols
                allowed_local = ((1 << (hi_r + 1)) - 1) ^ ((1 << lo_r) - 1)
                bad = (t_row_all ^ allowed_local) << base
                if bad & t_mm:
                    return False
                to_rej = bad & t_um
                while to_rej:
                    lsb = to_rej & -to_rej
                    if not assign_fn(lsb.bit_length() - 1, SAFE):
                        return False
                    t_sm |= lsb
                    t_um ^= lsb
                    t_avail_all ^= lsb
                    to_rej ^= lsb
                av = (t_avail_all >> base) & t_row_all
                if not av:
                    return False
                lo_dom[r] = (av & -av).bit_length() - 1
                hi_dom[r] = av.bit_length() - 1

        # 4. Tracking board bounds -> primary row forcing (including clue-overlap differences)
        if shared_liar:
            l_sm = t_sm
        for r in range(rows):
            u = row_u[r]
            if u == 0:
                continue
            m = row_m[r]
            ex = extra_safe[r] if extra_safe is not None else 0
            if m + u - ex < lo_dom[r] or m > hi_dom[r]:
                return False
            r_um = row_masks[r] & um
            if m == hi_dom[r]:
                if not _assign_mask(state, r_um, SAFE):
                    return False
            elif m + u == lo_dom[r]:
                if not _assign_mask(state, r_um, MINE):
                    return False
            else:
                if ex == 1 and m + u - 1 == lo_dom[r]:
                    # Exactly 1 unknown in row r can be SAFE, and it must be the liar ('O'),
                    # so every unknown already rejected on the liar board must be a MINE.
                    forced_mines = r_um & l_sm
                    if forced_mines and not _assign_mask(state, forced_mines, MINE):
                        return False
                if clue_u is not None and clue_lo is not None and clue_hi is not None:
                    l_lo_rem = lo_dom[r] - m
                    l_hi_rem = hi_dom[r] - m
                    for ci in self._row_overlap_clues[r]:
                        cu = clue_u[ci]
                        if not (cu & r_um):
                            continue
                        diff_c = cu & ~r_um
                        diff_l = r_um & ~cu
                        n_c = diff_c.bit_count()
                        n_l = diff_l.bit_count()
                        c_lo_r = clue_lo[ci]
                        c_hi_r = clue_hi[ci]
                        if c_lo_r - l_hi_rem > n_c or l_lo_rem - c_hi_r > n_l:
                            return False
                        if c_lo_r - l_hi_rem == n_c:
                            if diff_c and not _assign_mask(state, diff_c, MINE):
                                return False
                            if diff_l and not _assign_mask(state, diff_l, SAFE):
                                return False
                        elif l_lo_rem - c_hi_r == n_l:
                            if diff_l and not _assign_mask(state, diff_l, MINE):
                                return False
                            if diff_c and not _assign_mask(state, diff_c, SAFE):
                                return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        vals = state.vals
        rows = self.rows
        counts = [
            sum(1 for idx in indices if vals[idx] == MINE) for indices in self.row_cells
        ]
        if len(set(counts)) != rows:
            return False

        has_track = (state.tert_n > 0) if self.use_tertiary else (state.sec_n > 0)
        if not has_track:
            return True

        if self.use_tertiary:
            t_cols = state.tert_cols
            arr = state.tert_vals
            if t_cols == rows and not check_tert_bijection_complete(state, rows):
                return False
        else:
            t_cols = state.sec_cols
            arr = state.sec_vals
            if t_cols == rows and not check_bijection_complete(state, rows):
                return False

        if any(v == UNKNOWN for v in arr):
            return False
        for r, cnt in enumerate(counts):
            if cnt >= t_cols:
                return False
            base = r * t_cols
            for d in range(t_cols):
                expected = MINE if d == cnt else SAFE
                if arr[base + d] != expected:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        if self.use_tertiary or state.sec_n == 0 or state.sec_cols != self.rows:
            return []
        if state.unknown_count > 0:
            return []
        return choose_bijection_branch(state, self.rows)

    def priority_tert_branch_candidates(self, state: SolverState) -> list[int]:
        if not self.use_tertiary or state.tert_n == 0 or state.tert_cols != self.rows:
            return []
        if state.unknown_count > 0:
            return []
        return choose_tert_bijection_branch(state, self.rows)

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 100
        best_unks: list[int] = []
        for indices in self.row_cells:
            unks = [idx for idx in indices if vals[idx] == UNKNOWN]
            if unks and len(unks) < best_len:
                best_len = len(unks)
                best_unks = unks
        return best_unks
