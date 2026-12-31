"""Rule [2P] Product: clues give the product of distances to the nearest two mines (composable with [2L])."""

from __future__ import annotations

import math
from collections import defaultdict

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
    check_biregular2_complete,
    choose_bijection_branch,
    choose_biregular2_branch,
    propagate_2hitting_set_col,
    propagate_bijection,
    propagate_biregular2,
)


def _build_rings(rows: int, cols: int, r: int, c: int) -> tuple[list[int], list[list[int]]]:
    """Return sorted squared distances and corresponding cell-index rings around (r, c)."""
    by_dist: dict[int, list[int]] = defaultdict(list)
    for rr in range(rows):
        dr2 = (rr - r) ** 2
        base = rr * cols
        for cc in range(cols):
            if rr == r and cc == c:
                continue
            by_dist[dr2 + (cc - c) ** 2].append(base + cc)
    dists = sorted(by_dist.keys())
    rings = [by_dist[d] for d in dists]
    return dists, rings


def _pairs_for_product_sq(
    dists: list[int],
    rings: list[list[int]],
    target_sq: int,
) -> list[tuple[int, int]]:
    """Return all achievable ring-index pairs `(k1, k2)` with `dists[k1] * dists[k2] == target_sq`."""
    valid_pairs: list[tuple[int, int]] = []
    m = len(dists)
    for k1 in range(m):
        d1 = dists[k1]
        for k2 in range(k1, m):
            if d1 * dists[k2] != target_sq:
                continue
            if k1 == k2 and len(rings[k1]) < 2:
                continue
            valid_pairs.append((k1, k2))
    return valid_pairs


def _ring_counts(
    vals: list[int],
    rings: list[list[int]],
) -> tuple[list[int], list[int], list[int]]:
    """Compute per-ring mine counts, unknown counts, and prefix mine sums."""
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

    pref_m = [0] * (m_rings + 1)
    for k in range(m_rings):
        pref_m[k + 1] = pref_m[k] + r_m[k]
    return r_m, r_u, pref_m


def _feasible_ring_pairs(
    valid_pairs: list[tuple[int, int]],
    r_m: list[int],
    r_u: list[int],
    pref_m: list[int],
) -> list[tuple[int, int]]:
    """Filter candidate `(k1, k2)` ring pairs to those feasible under current counts."""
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
    return feasible


def _propagate_ring_bounds(
    state: SolverState,
    rings: list[list[int]],
    r_m: list[int],
    r_u: list[int],
    feasible: list[tuple[int, int]],
) -> bool:
    """Propagate ring-level lower/upper mine bounds implied by a non-empty `feasible` set."""
    vals = state.vals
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


def _nearest_two_product_sq(state: SolverState, idx: int) -> int | None:
    """Compute exact `d1^2 * d2^2` to the nearest two mines from cell `idx`."""
    vals = state.vals
    cols = state.cols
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
        return None
    return d1 * d2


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
                if cell.product_sq is None or cell.product_offset != 0:
                    raise UnsatisfiableBoardError(
                        f"Product [2P] clue at ({r}, {c}) missing product_sq (raw_text={cell.raw_text!r})"
                    )
                dists, rings = _build_rings(rows, cols, r, c)
                valid_pairs = _pairs_for_product_sq(dists, rings, cell.product_sq)
                if not valid_pairs:
                    raise UnsatisfiableBoardError(
                        f"Product [2P] clue {cell.raw_text!r} (sq={cell.product_sq}) at ({r}, {c}) is unachievable"
                    )
                max_k = max(k2 for _k1, k2 in valid_pairs)
                self.clues.append((r * cols + c, cell.product_sq, rings[: max_k + 1], valid_pairs))

    def propagate(self, state: SolverState) -> bool:
        vals = state.vals
        for _idx, _psq, rings, valid_pairs in self.clues:
            r_m, r_u, pref_m = _ring_counts(vals, rings)
            feasible = _feasible_ring_pairs(valid_pairs, r_m, r_u, pref_m)
            if not feasible:
                return False
            if not _propagate_ring_bounds(state, rings, r_m, r_u, feasible):
                return False
        return True

    def check_complete(self, state: SolverState) -> bool:
        for idx, psq, _rings, _pairs in self.clues:
            prod = _nearest_two_product_sq(state, idx)
            if prod != psq:
                return False
        return True

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        best_len = 1000
        best_unks: list[int] = []
        for _idx, _psq, rings, valid_pairs in self.clues:
            r_m, r_u, pref_m = _ring_counts(vals, rings)
            feas = _feasible_ring_pairs(valid_pairs, r_m, r_u, pref_m)
            if not feas:
                continue
            if len(feas) == 1:
                k1, k2 = feas[0]
                if all(r_u[j] == 0 for j in range(k2)) and (
                    r_m[k1] >= 2 if k1 == k2 else (r_m[k1] == 1 and r_m[k2] >= 1)
                ):
                    continue
            max_k = max(k2 for _k1, k2 in feas)
            for j in range(max_k + 1):
                if r_u[j] == 0:
                    continue
                unks = [ci for ci in rings[j] if vals[ci] == UNKNOWN]
                if unks and len(unks) < best_len:
                    best_len = len(unks)
                    best_unks = unks
        return best_unks


class LiarProduct2L2PConstraint(RuleConstraint):
    """Combined `[2L][2P]` (Liar + Product): 1 liar per row/col; liar shifts displayed value by ±1.

    Arithmetic liar semantics (outside the square root):
    - Integer clue `n` (`product_sq = n^2`, `product_offset = 0`):
      truth -> `d1*d2 = n` (for `n >= 1`); liar -> `d1*d2 in {n-1 (if >=1), n+1}`.
      (`n = 0` or any non-achievable integer has empty truth set -> immediately forced liar.)
    - Pure radical clue `a√b` (`b > 1` square-free, `product_offset = 0`):
      truth -> `d1^2*d2^2 = a^2*b`; liar -> impossible (empty liar set -> immediately forced truth-teller).
    - Offset radical clue `a√b ± 1` (`product_offset in {-1, +1}`):
      truth -> impossible (empty truth set -> immediately forced liar);
      liar -> `d1^2*d2^2 = a^2*b`.
    """

    rule_id = RuleId.R2L
    is_clue_rule = True

    def __init__(self, game_state: GameState, *, liar_prime: bool = False) -> None:
        self.liar_prime = liar_prime
        self.rule_id = RuleId.R2L_PRIME if liar_prime else RuleId.R2L
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Liar+Product [2L][2P] constraint")
        if board.rows != board.cols:
            raise UnsatisfiableBoardError(
                f"Liar [2L] requires a square board, got {board.rows}x{board.cols}"
            )
        self.k = board.rows
        # Each entry: (idx, rings, truth_pairs, liar_pairs, truth_sqs, liar_sqs)
        self.clues: list[
            tuple[
                int,
                list[list[int]],
                list[tuple[int, int]],
                list[tuple[int, int]],
                frozenset[int],
                frozenset[int],
            ]
        ] = []
        clue_rows: set[int] = set()
        clue_cols: set[int] = set()

        for r in range(self.k):
            for c in range(self.k):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.product_sq is None or cell.product_offset not in (-1, 0, 1):
                    raise UnsatisfiableBoardError(
                        f"Liar+Product [2L][2P] clue at ({r}, {c}) invalid "
                        f"(product_sq={cell.product_sq!r}, product_offset={cell.product_offset!r}, raw_text={cell.raw_text!r})"
                    )
                psq = cell.product_sq
                poff = cell.product_offset
                dists, rings = _build_rings(self.k, self.k, r, c)
                root = math.isqrt(psq)
                is_int = poff == 0 and root * root == psq

                if poff != 0:
                    # Offset radical `a√b ± 1`: can only be a liar with true product `a√b`
                    if root * root == psq:
                        raise UnsatisfiableBoardError(
                            f"Liar+Product [2L][2P] offset clue at ({r}, {c}) must have irrational radicand"
                        )
                    truth_pairs: list[tuple[int, int]] = []
                    truth_sqs: frozenset[int] = frozenset()
                    liar_pairs = _pairs_for_product_sq(dists, rings, psq)
                    liar_sqs = frozenset({psq}) if liar_pairs else frozenset()
                elif is_int:
                    truth_pairs = _pairs_for_product_sq(dists, rings, psq) if root >= 1 else []
                    truth_sqs = frozenset({psq}) if truth_pairs else frozenset()
                    liar_cand_sqs: list[int] = []
                    if root >= 2:
                        liar_cand_sqs.append((root - 1) ** 2)
                    liar_cand_sqs.append((root + 1) ** 2)
                    liar_pairs_set: set[tuple[int, int]] = set()
                    valid_liar_sqs: set[int] = set()
                    for lsq in liar_cand_sqs:
                        lp = _pairs_for_product_sq(dists, rings, lsq)
                        if lp:
                            valid_liar_sqs.add(lsq)
                            liar_pairs_set.update(lp)
                    liar_pairs = sorted(liar_pairs_set)
                    liar_sqs = frozenset(valid_liar_sqs)
                else:
                    # Pure radical `a√b` (b > 1 square-free): never achievable as `actual ± 1`
                    truth_pairs = _pairs_for_product_sq(dists, rings, psq)
                    truth_sqs = frozenset({psq}) if truth_pairs else frozenset()
                    liar_pairs = []
                    liar_sqs = frozenset()

                if not truth_pairs and not liar_pairs:
                    raise UnsatisfiableBoardError(
                        f"Liar+Product [2L][2P] clue {cell.raw_text!r} (sq={psq}, off={poff}) "
                        f"at ({r}, {c}) is unachievable as both truth and liar"
                    )
                max_k = max(k2 for _k1, k2 in (truth_pairs + liar_pairs))
                self.clues.append(
                    (r * self.k + c, rings[: max_k + 1], truth_pairs, liar_pairs, truth_sqs, liar_sqs)
                )
                clue_rows.add(r)
                clue_cols.add(c)

        self.clue_rows = sorted(clue_rows)
        self.clue_cols = sorted(clue_cols)

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        n = state.n
        vals = state.vals
        sec = state.sec_vals

        # 1. Exclusivity: a mine can never be a liar, and a liar must be safe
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

        # 2. Exact 1 liar per row and column
        prev_mark = state.mark()
        if not propagate_bijection(state, k):
            return False
        if state.mark() > prev_mark:
            return True

        # 3. Coupled [2P] ring propagation and [2L]/[2L'] liar-status deduction
        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        for idx, rings, truth_pairs, liar_pairs, _ts, _ls in self.clues:
            r_m, r_u, pref_m = _ring_counts(vals, rings)
            sv = sec[idx]
            if sv == truth_val:
                feasible = _feasible_ring_pairs(truth_pairs, r_m, r_u, pref_m)
                if not feasible:
                    return False
                if not _propagate_ring_bounds(state, rings, r_m, r_u, feasible):
                    return False
            elif sv == liar_val:
                feasible = _feasible_ring_pairs(liar_pairs, r_m, r_u, pref_m)
                if not feasible:
                    return False
                if not _propagate_ring_bounds(state, rings, r_m, r_u, feasible):
                    return False
            else:
                ft = _feasible_ring_pairs(truth_pairs, r_m, r_u, pref_m)
                fl = _feasible_ring_pairs(liar_pairs, r_m, r_u, pref_m)
                if not ft and not fl:
                    return False
                if not ft:
                    if not state.assign_sec(idx, liar_val):
                        return False
                    return True
                if not fl:
                    if not state.assign_sec(idx, truth_val):
                        return False
                    return True
                if not _propagate_ring_bounds(state, rings, r_m, r_u, ft + fl):
                    return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        if not check_bijection_complete(state, self.k):
            return False
        vals = state.vals
        sec = state.sec_vals
        for i in range(state.n):
            if vals[i] == MINE and sec[i] == MINE:
                return False
        truth_val = MINE if self.liar_prime else SAFE
        for idx, _rings, _tp, _lp, truth_sqs, liar_sqs in self.clues:
            prod = _nearest_two_product_sq(state, idx)
            if prod is None:
                return False
            if sec[idx] == truth_val:
                if prod not in truth_sqs:
                    return False
            else:
                if prod not in liar_sqs:
                    return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        # Defer secondary liar-grid branching until primary cells are assigned;
        # primary clue-ring branching resolves clue liar statuses directly and
        # avoids multiplying primary search by k! irrelevant liar permutations.
        if state.unknown_count > 0:
            return []
        return choose_bijection_branch(
            state,
            self.k,
            priority_cols=self.clue_cols,
            priority_rows=self.clue_rows,
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        sec = state.sec_vals
        truth_val = MINE if self.liar_prime else SAFE
        liar_val = SAFE if self.liar_prime else MINE
        best_score = 1000
        best_unks: list[int] = []
        for idx, rings, truth_pairs, liar_pairs, _ts, _ls in self.clues:
            sv = sec[idx]
            r_m, r_u, pref_m = _ring_counts(vals, rings)
            if sv == truth_val:
                feas = _feasible_ring_pairs(truth_pairs, r_m, r_u, pref_m)
            elif sv == liar_val:
                feas = _feasible_ring_pairs(liar_pairs, r_m, r_u, pref_m)
            else:
                feas = _feasible_ring_pairs(
                    truth_pairs, r_m, r_u, pref_m
                ) + _feasible_ring_pairs(liar_pairs, r_m, r_u, pref_m)
            if not feas:
                continue
            if sv != UNKNOWN and len(feas) == 1:
                k1, k2 = feas[0]
                if all(r_u[j] == 0 for j in range(k2)) and (
                    r_m[k1] >= 2 if k1 == k2 else (r_m[k1] == 1 and r_m[k2] >= 1)
                ):
                    continue
            max_k = max(k2 for _k1, k2 in feas)
            status_pen = 0 if sv != UNKNOWN else 5
            for j in range(max_k + 1):
                if r_u[j] == 0:
                    continue
                unks = [ci for ci in rings[j] if vals[ci] == UNKNOWN]
                if unks and status_pen + len(unks) < best_score:
                    best_score = status_pen + len(unks)
                    best_unks = unks
        return best_unks


def _is_square_free(n: int) -> bool:
    if n < 1:
        return False
    d = 2
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 1
    return True


def _simplify_product_sq(psq: int) -> tuple[int, int]:
    """Factor `psq = a^2 * b` with `b` square-free."""
    a = 1
    b = psq
    d = 2
    while d * d <= b:
        while b % (d * d) == 0:
            b //= d * d
            a *= d
        d += 1
    return a, b


class EncryptedProduct2E2PConstraint(RuleConstraint):
    """Combined `[2E][2P]` (Encrypted + Product): radical/integer product clues with k x k cipher board.

    Supports both fully/partially encrypted clues (`√G`, `A√B`, `A√10`, `2√G`, `G`) and
    unencrypted/decoded clues (`1`, `√2`, `√10`, `2√5`).
    """

    rule_id = RuleId.R2E
    is_clue_rule = True

    def __init__(self, game_state: GameState, *, caret: bool = False) -> None:
        self.caret = caret
        self.rule_id = RuleId.R2E_CARET if caret else RuleId.R2E
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present for Encrypted+Product [2E][2P] constraint")
        sec = game_state.secondary_board
        if sec is not None:
            if sec.rows != sec.cols or (caret and sec.cols < 2):
                raise UnsatisfiableBoardError(
                    f"Encrypted [2E] secondary board must be square, got {sec.rows}x{sec.cols}"
                )
            self.k = sec.cols
        else:
            self.k = board.rows

        rows, cols = board.rows, board.cols
        # Each clue: (idx, la, da_fix, lb, db_fix, rings, options[(da, db, psq, pairs)], valid_ab[(da,db)->psq])
        self.clues: list[
            tuple[
                int,
                int,
                int,
                int,
                int,
                list[list[int]],
                list[tuple[int, int, int, list[tuple[int, int]]]],
                dict[tuple[int, int], int],
            ]
        ] = []
        present: set[int] = set()

        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                if cell.product_tokens is not None:
                    a_tok, b_tok = cell.product_tokens
                elif cell.product_sq is not None:
                    a_val, b_val = _simplify_product_sq(cell.product_sq)
                    a_tok, b_tok = str(a_val), str(b_val)
                elif cell.clue_letter:
                    a_tok, b_tok = cell.clue_letter, "1"
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Product [2E][2P] clue at ({r}, {c}) missing product tokens "
                        f"(raw_text={cell.raw_text!r})"
                    )

                if a_tok.isdigit():
                    la = -1
                    da_fix = int(a_tok)
                    if da_fix < 1:
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Product coefficient {a_tok!r} at ({r}, {c}) invalid"
                        )
                    a_cands = [da_fix]
                elif len(a_tok) == 1 and a_tok.isalpha():
                    la = ord(a_tok.upper()) - ord("A")
                    da_fix = -1
                    if not (0 <= la < self.k):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Product letter {a_tok!r} at ({r}, {c}) out of range for k={self.k}"
                        )
                    present.add(la)
                    # An explicit letter before '√' must be >= 2; a standalone letter integer is >= 1.
                    a_cands = list(range(1 if b_tok == "1" else 2, self.k))
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Product coefficient {a_tok!r} at ({r}, {c}) invalid"
                    )

                if b_tok.isdigit():
                    lb = -1
                    db_fix = int(b_tok)
                    if db_fix < 1 or not _is_square_free(db_fix):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Product radicand {b_tok!r} at ({r}, {c}) invalid"
                        )
                    b_cands = [db_fix]
                elif len(b_tok) == 1 and b_tok.isalpha():
                    lb = ord(b_tok.upper()) - ord("A")
                    db_fix = -1
                    if not (0 <= lb < self.k):
                        raise UnsatisfiableBoardError(
                            f"Encrypted+Product letter {b_tok!r} at ({r}, {c}) out of range for k={self.k}"
                        )
                    present.add(lb)
                    b_cands = [d for d in range(2, self.k) if _is_square_free(d)]
                else:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Product radicand {b_tok!r} at ({r}, {c}) invalid"
                    )

                dists, rings = _build_rings(rows, cols, r, c)
                options: list[tuple[int, int, int, list[tuple[int, int]]]] = []
                valid_ab: dict[tuple[int, int], int] = {}
                same_letter = la >= 0 and la == lb
                diff_letters = la >= 0 and lb >= 0 and la != lb
                for da in a_cands:
                    for db in b_cands:
                        if not caret:
                            if same_letter and da != db:
                                continue
                            if diff_letters and da == db:
                                continue
                        psq = da * da * db
                        pairs = _pairs_for_product_sq(dists, rings, psq)
                        if pairs:
                            options.append((da, db, psq, pairs))
                            valid_ab[(da, db)] = psq
                if not options:
                    raise UnsatisfiableBoardError(
                        f"Encrypted+Product clue {cell.raw_text!r} at ({r}, {c}) has no achievable values"
                    )
                max_k = max(k2 for _da, _db, _psq, pairs in options for _k1, k2 in pairs)
                self.clues.append(
                    (r * cols + c, la, da_fix, lb, db_fix, rings[: max_k + 1], options, valid_ab)
                )

        self.present_letters: list[int] = sorted(present)

    def propagate(self, state: SolverState) -> bool:
        k = self.k
        caret = self.caret
        prev_mark = state.mark()
        if caret:
            if not propagate_biregular2(state, k):
                return False
        else:
            if not propagate_bijection(state, k):
                return False
        if state.mark() > prev_mark:
            return True

        vals = state.vals
        sec = state.sec_vals
        by_letter_masks: dict[int, list[int]] = {}
        by_same_letter_pair_masks: dict[int, list[list[int]]] = {}

        for _idx, la, _da_fix, lb, _db_fix, rings, options, _valid_ab in self.clues:
            r_m, r_u, pref_m = _ring_counts(vals, rings)
            sup_a: set[int] = set()
            sup_b: set[int] = set()
            same_pms: list[int] = []
            all_feasible: set[tuple[int, int]] = set()

            for da, db, _psq, pairs in options:
                if la >= 0 and sec[da * k + la] == SAFE:
                    continue
                if lb >= 0 and sec[db * k + lb] == SAFE:
                    continue
                feas = _feasible_ring_pairs(pairs, r_m, r_u, pref_m)
                if feas:
                    sup_a.add(da)
                    sup_b.add(db)
                    if caret and la >= 0 and la == lb:
                        same_pms.append((1 << da) | (1 << db))
                    all_feasible.update(feas)

            if not all_feasible:
                return False

            if not caret:
                if la >= 0:
                    for d in range(k):
                        if d not in sup_a:
                            sidx = d * k + la
                            if sec[sidx] == MINE:
                                return False
                            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
                if lb >= 0:
                    for d in range(k):
                        if d not in sup_b:
                            sidx = d * k + lb
                            if sec[sidx] == MINE:
                                return False
                            if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                                return False
            else:
                if la >= 0 and la == lb:
                    by_same_letter_pair_masks.setdefault(la, []).append(same_pms)
                else:
                    if la >= 0:
                        by_letter_masks.setdefault(la, []).append(sum(1 << d for d in sup_a))
                    if lb >= 0:
                        by_letter_masks.setdefault(lb, []).append(sum(1 << d for d in sup_b))

            if not _propagate_ring_bounds(state, rings, r_m, r_u, list(all_feasible)):
                return False

        if caret:
            for l_col, masks in by_letter_masks.items():
                if not propagate_2hitting_set_col(state, k, l_col, masks):
                    return False
            for l_col, clue_pms in by_same_letter_pair_masks.items():
                avail = [d for d in range(k) if sec[d * k + l_col] != SAFE]
                locked = sum(1 << d for d in avail if sec[d * k + l_col] == MINE)
                if locked.bit_count() > 2 or len(avail) < 2:
                    return False
                u_mask = 0
                i_mask = (1 << k) - 1
                cnt_ok = 0
                for i in range(len(avail)):
                    for j in range(i + 1, len(avail)):
                        pm = (1 << avail[i]) | (1 << avail[j])
                        if (pm & locked) != locked:
                            continue
                        if all(any((req & pm) == req for req in pms) for pms in clue_pms):
                            u_mask |= pm
                            i_mask &= pm
                            cnt_ok += 1
                if cnt_ok == 0:
                    return False
                for d in avail:
                    bit = 1 << d
                    sidx = d * k + l_col
                    if not (u_mask & bit):
                        if sec[sidx] == MINE:
                            return False
                        if sec[sidx] == UNKNOWN and not state.assign_sec(sidx, SAFE):
                            return False
                    elif (i_mask & bit) and sec[sidx] == UNKNOWN:
                        if not state.assign_sec(sidx, MINE):
                            return False

        return True

    def check_complete(self, state: SolverState) -> bool:
        k = self.k
        if self.caret:
            if not check_biregular2_complete(state, k):
                return False
        else:
            if not check_bijection_complete(state, k):
                return False
        sec = state.sec_vals
        letter_to_digits: list[list[int]] = [[] for _ in range(k)]
        for d in range(k):
            base = d * k
            for l_col in range(k):
                if sec[base + l_col] == MINE:
                    letter_to_digits[l_col].append(d)

        for idx, la, da_fix, lb, db_fix, _rings, _options, valid_ab in self.clues:
            dom_a = letter_to_digits[la] if la >= 0 else [da_fix]
            dom_b = letter_to_digits[lb] if lb >= 0 else [db_fix]
            prod = _nearest_two_product_sq(state, idx)
            if prod is None:
                return False
            if not any(valid_ab.get((da, db)) == prod for da in dom_a for db in dom_b):
                return False
        return True

    def priority_sec_branch_candidates(self, state: SolverState) -> list[int]:
        if self.caret:
            return choose_biregular2_branch(
                state,
                self.k,
                priority_cols=self.present_letters,
                priority_only=state.unknown_count > 0,
            )
        return choose_bijection_branch(
            state,
            self.k,
            priority_cols=self.present_letters,
            priority_only=state.unknown_count > 0,
        )

    def priority_branch_candidates(self, state: SolverState) -> list[int]:
        vals = state.vals
        sec = state.sec_vals
        k = self.k
        best_score = 1000
        best_unks: list[int] = []
        for _idx, la, _da_fix, lb, _db_fix, rings, options, _valid_ab in self.clues:
            r_m, r_u, pref_m = _ring_counts(vals, rings)
            feas_set: set[tuple[int, int]] = set()
            n_opts = 0
            for da, db, _psq, pairs in options:
                if la >= 0 and sec[da * k + la] == SAFE:
                    continue
                if lb >= 0 and sec[db * k + lb] == SAFE:
                    continue
                f = _feasible_ring_pairs(pairs, r_m, r_u, pref_m)
                if f:
                    n_opts += 1
                    feas_set.update(f)
            if not feas_set:
                continue
            if n_opts == 1 and len(feas_set) == 1:
                k1, k2 = next(iter(feas_set))
                if all(r_u[j] == 0 for j in range(k2)) and (
                    r_m[k1] >= 2 if k1 == k2 else (r_m[k1] == 1 and r_m[k2] >= 1)
                ):
                    continue
            max_k = max(k2 for _k1, k2 in feas_set)
            pen = (n_opts - 1) * 5
            for j in range(max_k + 1):
                if r_u[j] == 0:
                    continue
                unks = [ci for ci in rings[j] if vals[ci] == UNKNOWN]
                if unks and pen + len(unks) < best_score:
                    best_score = pen + len(unks)
                    best_unks = unks
        return best_unks
