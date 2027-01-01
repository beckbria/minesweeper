"""Deterministic trail-based backtracking solver with assumption refutation."""

from __future__ import annotations

from collections import deque
from typing import Callable

from mv_solver.models import Action, Board, CellState, GameState, Move, RuleId
from mv_solver.solver.base import (
    MINE,
    SAFE,
    TERT_TRAIL_OFFSET,
    UNKNOWN,
    RuleConstraint,
    SolverAbortedError,
    SolverState,
    UnsatisfiableBoardError,
)
from mv_solver.solver.rules import build_constraints
from mv_solver.solver.rules.encrypted_liar_2el import encrypted_liar_uses_shared_secondary
from mv_solver.solver.rules.unbalanced_2u import (
    unbalanced_prime_uses_shared_secondary,
    unbalanced_uses_shared_secondary,
)
from mv_solver.solver.symmetry import compute_coupled_symmetries


class SolverEngine:
    """Computes only deterministically provable moves via witness intersection."""

    def __init__(self, default_node_limit: int = 200_000) -> None:
        self.default_node_limit = default_node_limit

    @staticmethod
    def _tracking_layout(game_state: GameState) -> tuple[RuleId | None, RuleId | None]:
        rset = set(game_state.hud.rules)
        e_rule = (
            RuleId.R2E_CARET
            if RuleId.R2E_CARET in rset
            else (RuleId.R2E if RuleId.R2E in rset else None)
        )
        l_rule = (
            RuleId.R2L_PRIME
            if RuleId.R2L_PRIME in rset
            else (RuleId.R2L if RuleId.R2L in rset else None)
        )
        has_2i = RuleId.R2I in rset
        has_2u = RuleId.R2U in rset
        has_2u_prime = RuleId.R2U_PRIME in rset
        if (e_rule is not None or has_2i) and l_rule is not None:
            if e_rule == RuleId.R2E and encrypted_liar_uses_shared_secondary(game_state, rset):
                return (RuleId.R2E, RuleId.R2U_PRIME if has_2u_prime else None)
            return (e_rule or RuleId.R2I, l_rule)
        clue_sec = e_rule or l_rule or (RuleId.R2I if has_2i else None)
        if clue_sec is not None:
            if has_2u and unbalanced_uses_shared_secondary(game_state, rset):
                return (clue_sec, RuleId.R2U_PRIME if has_2u_prime else None)
            if has_2u_prime and unbalanced_prime_uses_shared_secondary(game_state, rset):
                return (clue_sec, None)
            if has_2u and has_2u_prime:
                return (clue_sec, None)
            if has_2u:
                return (clue_sec, RuleId.R2U)
            if has_2u_prime:
                return (clue_sec, RuleId.R2U_PRIME)
            return (clue_sec, None)
        if has_2u and has_2u_prime:
            return (RuleId.R2U, RuleId.R2U_PRIME)
        if has_2u:
            return (RuleId.R2U, None)
        if has_2u_prime:
            return (RuleId.R2U_PRIME, None)
        return (None, None)

    @staticmethod
    def _default_track_dims(
        rule: RuleId | None,
        track_board: Board | None,
        game_state: GameState,
        total_mines: int | None,
    ) -> tuple[int, int]:
        if rule is None:
            return (0, 0)
        if track_board is not None:
            return (track_board.rows, track_board.cols)
        board = game_state.board
        assert board is not None
        rules = game_state.hud.rules
        if rule == RuleId.R2I:
            return (3, 3)
        if rule in (RuleId.R2E, RuleId.R2E_CARET):
            if RuleId.R2M in rules:
                return (3, 3)
            if RuleId.R2X in rules:
                return (5, 5)
            return (board.rows, board.rows)
        if rule == RuleId.R2U:
            if board.rows == board.cols and (
                total_mines is None or total_mines == board.cols * (board.cols - 1) // 2
            ):
                return (board.cols, board.cols)
            return (board.rows + 1, board.cols)
        if rule == RuleId.R2U_PRIME:
            if board.rows == board.cols and (
                total_mines is None or total_mines == board.rows * (board.rows - 1) // 2
            ):
                return (board.rows, board.rows)
            return (board.rows, board.cols + 1)
        return (board.rows, board.cols)

    def _init_state(self, game_state: GameState) -> tuple[SolverState, list[RuleConstraint]]:
        board = game_state.board
        if board is None:
            raise UnsatisfiableBoardError("No board present in GameState")

        total_mines = game_state.hud.total_mines
        if total_mines is None and game_state.hud.remaining_mines is not None:
            total_mines = game_state.hud.remaining_mines + board.count_state(CellState.FLAG)

        constraints = build_constraints(game_state)
        sec_rule, tert_rule = self._tracking_layout(game_state)
        sec_board = game_state.secondary_board
        tert_board = game_state.tertiary_board
        sec_rows, sec_cols = self._default_track_dims(sec_rule, sec_board, game_state, total_mines)
        tert_rows, tert_cols = self._default_track_dims(
            tert_rule, tert_board, game_state, total_mines
        )

        state = SolverState(
            board.rows,
            board.cols,
            total_mines=total_mines,
            sec_rows=sec_rows,
            sec_cols=sec_cols,
            tert_rows=tert_rows,
            tert_cols=tert_cols,
        )

        def _track_label(target: str, rule: RuleId, tboard: Board | None) -> str:
            parts = [f"[{rule.value}]"]
            if (
                board.geometry is not None
                and tboard is not None
                and tboard.geometry is not None
            ):
                if tboard.geometry.x_lines[0] < board.geometry.x_lines[0]:
                    parts.append("left")
                elif tboard.geometry.x_lines[0] > board.geometry.x_lines[0]:
                    parts.append("right")
            return f"{target} ({', '.join(parts)})"

        liar_assign: Callable[[int, int], bool] | None = None
        liar_is_prime = False
        liar_label = "liar"
        if tert_rule in (RuleId.R2L, RuleId.R2L_PRIME) and state.tert_n == state.n:
            liar_assign = state.assign_tert
            liar_is_prime = tert_rule == RuleId.R2L_PRIME
            liar_label = _track_label("tertiary", tert_rule, tert_board)
        elif sec_rule in (RuleId.R2L, RuleId.R2L_PRIME) and state.sec_n == state.n:
            liar_assign = state.assign_sec
            liar_is_prime = sec_rule == RuleId.R2L_PRIME
            liar_label = _track_label("secondary", sec_rule, sec_board)
        elif encrypted_liar_uses_shared_secondary(game_state) and state.sec_n == state.n:
            liar_assign = state.assign_sec
            liar_is_prime = RuleId.R2L_PRIME in game_state.hud.rules
            l_rid = RuleId.R2L_PRIME if liar_is_prime else RuleId.R2L
            liar_label = _track_label("secondary", l_rid, sec_board)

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
                    if liar_assign is not None:
                        if cell.state == CellState.HIDDEN_CLUE:
                            if not liar_assign(idx, SAFE):
                                raise UnsatisfiableBoardError(
                                    f"Conflict rejecting hidden clue on {liar_label} board at ({r}, {c})"
                                )
                        elif cell.liar_marked:
                            lval = SAFE if liar_is_prime else MINE
                            if not liar_assign(idx, lval):
                                raise UnsatisfiableBoardError(
                                    f"Conflict assigning liar marker on {liar_label} board at ({r}, {c})"
                                )
                elif cell.state == CellState.UNKNOWN:
                    raise UnsatisfiableBoardError(
                        f"Unrecognized cell at ({r}, {c}) (raw_text={cell.raw_text!r})"
                    )

        if sec_rule is not None and sec_board is not None:
            sec_label = _track_label("secondary", sec_rule, sec_board)
            for r in range(sec_board.rows):
                for c in range(sec_board.cols):
                    sidx = r * sec_board.cols + c
                    scell = sec_board.cell(r, c)
                    if scell.state == CellState.SECONDARY_LOCKED:
                        if not state.assign_sec(sidx, MINE):
                            raise UnsatisfiableBoardError(
                                f"Conflict assigning {sec_label} lock at ({r}, {c})"
                            )
                    elif scell.state == CellState.SECONDARY_REJECTED:
                        if not state.assign_sec(sidx, SAFE):
                            raise UnsatisfiableBoardError(
                                f"Conflict assigning {sec_label} reject at ({r}, {c})"
                            )
                    elif scell.state == CellState.UNKNOWN:
                        raise UnsatisfiableBoardError(
                            f"Unrecognized {sec_label} cell at ({r}, {c}) (raw_text={scell.raw_text!r})"
                        )

        if tert_rule is not None and tert_board is not None:
            tert_label = _track_label("tertiary", tert_rule, tert_board)
            for r in range(tert_board.rows):
                for c in range(tert_board.cols):
                    tidx = r * tert_board.cols + c
                    tcell = tert_board.cell(r, c)
                    if tcell.state == CellState.SECONDARY_LOCKED:
                        if not state.assign_tert(tidx, MINE):
                            raise UnsatisfiableBoardError(
                                f"Conflict assigning {tert_label} lock at ({r}, {c})"
                            )
                    elif tcell.state == CellState.SECONDARY_REJECTED:
                        if not state.assign_tert(tidx, SAFE):
                            raise UnsatisfiableBoardError(
                                f"Conflict assigning {tert_label} reject at ({r}, {c})"
                            )
                    elif tcell.state == CellState.UNKNOWN:
                        raise UnsatisfiableBoardError(
                            f"Unrecognized {tert_label} cell at ({r}, {c}) (raw_text={tcell.raw_text!r})"
                        )

        if not self._propagate_all(state, constraints):
            raise UnsatisfiableBoardError("Initial board state contradicts active rules")
        return state, constraints

    @staticmethod
    def _split_constraints(
        constraints: list[RuleConstraint],
    ) -> tuple[list[RuleConstraint], list[RuleConstraint]]:
        cheap: list[RuleConstraint] = []
        expensive: list[RuleConstraint] = []
        for cons in constraints:
            if cons.is_expensive:
                expensive.append(cons)
            else:
                cheap.append(cons)
        return cheap, expensive

    @staticmethod
    def _propagate_split(
        state: SolverState,
        cheap: list[RuleConstraint],
        expensive: list[RuleConstraint],
    ) -> bool:
        if not expensive:
            while True:
                state.changed = False
                for cons in cheap:
                    if not cons.propagate(state):
                        return False
                if not state.changed:
                    return True
        while True:
            while True:
                state.changed = False
                for cons in cheap:
                    if not cons.propagate(state):
                        return False
                if not state.changed:
                    break
            state.changed = False
            for cons in expensive:
                if not cons.propagate(state):
                    return False
            if not state.changed:
                return True

    @classmethod
    def _propagate_all(cls, state: SolverState, constraints: list[RuleConstraint]) -> bool:
        cheap, expensive = cls._split_constraints(constraints)
        return cls._propagate_split(state, cheap, expensive)

    @staticmethod
    def _check_all(state: SolverState, constraints: list[RuleConstraint]) -> bool:
        return all(cons.check_complete(state) for cons in constraints)

    @staticmethod
    def _choose_branch_var(
        state: SolverState,
        constraints: list[RuleConstraint],
        cell_rank: list[int] | None = None,
    ) -> tuple[str, int]:
        # 1. Rule-provided secondary/tertiary variable hints (global MRV across all constraints)
        best_aux_len = 1_000_000
        best_aux_kind = ""
        best_aux_idx = -1
        if state.sec_unknown_count > 0:
            sec_vals = state.sec_vals
            for cons in constraints:
                cands = cons.priority_sec_branch_candidates(state)
                if not cands:
                    continue
                first_u = -1
                u_cnt = 0
                for sidx in cands:
                    if sec_vals[sidx] == UNKNOWN:
                        if first_u < 0:
                            first_u = sidx
                        u_cnt += 1
                if u_cnt > 0 and u_cnt < best_aux_len:
                    best_aux_len = u_cnt
                    best_aux_kind = "sec"
                    best_aux_idx = first_u
        if state.tert_unknown_count > 0:
            tert_vals = state.tert_vals
            for cons in constraints:
                cands = cons.priority_tert_branch_candidates(state)
                if not cands:
                    continue
                first_u = -1
                u_cnt = 0
                for tidx in cands:
                    if tert_vals[tidx] == UNKNOWN:
                        if first_u < 0:
                            first_u = tidx
                        u_cnt += 1
                if u_cnt > 0 and u_cnt < best_aux_len:
                    best_aux_len = u_cnt
                    best_aux_kind = "tert"
                    best_aux_idx = first_u
        if best_aux_idx >= 0 and state.unknown_count == 0:
            return (best_aux_kind, best_aux_idx)

        # 2. Rule-provided primary variable hints
        if state.unknown_count > 0:
            vals = state.vals
            # 2a. Clue constraints: pick globally tightest candidate set (MRV + penalty)
            best_score = 1_000_000
            best_unks: list[int] | None = None
            for cons in constraints:
                if not cons.is_clue_rule:
                    continue
                cands = cons.priority_branch_candidates(state)
                if not cands:
                    continue
                unks = [idx for idx in cands if vals[idx] == UNKNOWN]
                if not unks:
                    continue
                score = cons.branch_priority_score(state, unks)
                if score < best_score:
                    best_score = score
                    best_unks = unks
            # Compare secondary/tertiary domain size against primary clue MRV so a loose
            # 8-way tracking row does not preempt a tight 2-way primary clue.
            if best_aux_idx >= 0 and (best_unks is None or best_aux_len <= best_score):
                return (best_aux_kind, best_aux_idx)
            if best_unks is not None:
                if cell_rank is None:
                    return ("pri", best_unks[0])
                best_c = best_unks[0]
                best_r = cell_rank[best_c]
                for idx in best_unks[1:]:
                    rk = cell_rank[idx]
                    if rk < best_r:
                        best_r = rk
                        best_c = idx
                return ("pri", best_c)

            # 2b. Non-clue constraints: keep first-match priority order
            if best_aux_idx >= 0:
                return (best_aux_kind, best_aux_idx)
            for cons in constraints:
                if cons.is_clue_rule:
                    continue
                cands = cons.priority_branch_candidates(state)
                if cands:
                    if cell_rank is None:
                        for idx in cands:
                            if vals[idx] == UNKNOWN:
                                return ("pri", idx)
                    else:
                        best_c = -1
                        best_r = 1_000_000
                        for idx in cands:
                            if vals[idx] == UNKNOWN:
                                rk = cell_rank[idx]
                                if rk < best_r:
                                    best_r = rk
                                    best_c = idx
                        if best_c >= 0:
                            return ("pri", best_c)

            # 3. Fallback primary: highest already-assigned 4-neighbor degree
            #    (ties broken by `cell_rank` when provided, else lowest index)
            best_idx = -1
            best_deg = -1
            best_rank = 1_000_000
            neigh4 = state.neigh4
            if cell_rank is None:
                for i in range(state.n):
                    if vals[i] == UNKNOWN:
                        deg = sum(1 for nb in neigh4[i] if vals[nb] != UNKNOWN)
                        if deg > best_deg:
                            best_deg = deg
                            best_idx = i
            else:
                for i in range(state.n):
                    if vals[i] == UNKNOWN:
                        deg = sum(1 for nb in neigh4[i] if vals[nb] != UNKNOWN)
                        rk = cell_rank[i]
                        if deg > best_deg or (deg == best_deg and rk < best_rank):
                            best_deg = deg
                            best_rank = rk
                            best_idx = i
            if best_idx >= 0:
                return ("pri", best_idx)

        # 4. Fallback secondary / tertiary
        for sidx in range(state.sec_n):
            if state.sec_vals[sidx] == UNKNOWN:
                return ("sec", sidx)
        for tidx in range(state.tert_n):
            if state.tert_vals[tidx] == UNKNOWN:
                return ("tert", tidx)

        return ("", -1)

    @staticmethod
    def _build_diverse_ranks(
        rows: int, cols: int, sym_perms: list[list[int]]
    ) -> list[list[int]]:
        """Build clean sweep-line rank tables for diverse witness seeding.

        Uses axis-aligned sweep orders (reversed row-major, column-major,
        reversed column-major, and horizontally mirrored row-major) so DFS
        maintains a clean sweep-line frontier for connectivity/packing rules.
        Skips sweeps whose starting corner is already in `(0, 0)`'s symmetry
        orbit, since `sym_perms` already produces those witnesses from `witness0`.
        """
        n = rows * cols
        covered = {perm[0] for perm in sym_perms}
        # Candidate sweep generators: (start_corner_idx, sort_key_fn)
        sweeps = [
            ((rows - 1) * cols + (cols - 1), lambda r, c: (rows - 1 - r, cols - 1 - c)),
            (cols - 1, lambda r, c: (r, cols - 1 - c)),
            ((rows - 1) * cols, lambda r, c: (cols - 1 - c, rows - 1 - r)),
            (0, lambda r, c: (c, r)),
        ]
        ranks: list[list[int]] = []
        for corner, key_fn in sweeps:
            if corner != 0 and corner in covered:
                continue
            # Only add transpose sweep `(c, r)` if transpose isn't already a symmetry
            if corner == 0 and any(perm[1] == cols for perm in sym_perms):
                continue
            order = sorted(range(n), key=lambda i: key_fn(i // cols, i % cols))
            rk = [0] * n
            for pos, idx in enumerate(order):
                rk[idx] = pos
            ranks.append(rk)
            for perm in sym_perms:
                covered.add(perm[corner])
        return ranks

    @staticmethod
    def _build_frontier_distances(
        rows: int, cols: int, initial_assigned: list[int], neigh8: list[list[int]]
    ) -> tuple[list[int], list[int]]:
        """Compute 8-connected BFS distance from initially revealed/flagged cells."""
        n = rows * cols
        INF = 10_000
        dist = [INF] * n
        adj_known = [0] * n
        q: deque[int] = deque()
        for idx in initial_assigned:
            dist[idx] = 0
            q.append(idx)
            for nb in neigh8[idx]:
                adj_known[nb] += 1
        while q:
            cur = q.popleft()
            nd = dist[cur] + 1
            for nb in neigh8[cur]:
                if dist[nb] > nd:
                    dist[nb] = nd
                    q.append(nb)
        return dist, adj_known

    def solve_feasibility_full(
        self,
        state: SolverState,
        constraints: list[RuleConstraint],
        assumptions: list[tuple[int, int]] | None = None,
        sec_assumptions: list[tuple[int, int]] | None = None,
        tert_assumptions: list[tuple[int, int]] | None = None,
        node_limit: int | None = None,
        prefer_val: int = MINE,
        cell_rank: list[int] | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> tuple[tuple[list[int], list[int], list[int]] | None, bool]:
        """Search for one valid complete assignment `(primary_vals, sec_vals, tert_vals)`.

        Returns `(witness_triple, timed_out)`. When `timed_out` is True, callers
        MUST NOT treat `None` as a proof of unsatisfiability.
        """
        limit = node_limit if node_limit is not None else self.default_node_limit
        cheap, expensive = self._split_constraints(constraints)
        propagate_split = self._propagate_split
        nodes = [0]
        timed_out = [False]
        aborted = [False]
        base_mark = state.mark()

        if should_abort is not None and should_abort():
            state.undo_to(base_mark)
            raise SolverAbortedError("Solver search aborted.")

        if assumptions:
            for idx, val in assumptions:
                if not state.assign(idx, val):
                    state.undo_to(base_mark)
                    return None, False
        if sec_assumptions:
            for sidx, val in sec_assumptions:
                if not state.assign_sec(sidx, val):
                    state.undo_to(base_mark)
                    return None, False
        if tert_assumptions:
            for tidx, val in tert_assumptions:
                if not state.assign_tert(tidx, val):
                    state.undo_to(base_mark)
                    return None, False
        if (assumptions or sec_assumptions or tert_assumptions) and not propagate_split(
            state, cheap, expensive
        ):
            state.undo_to(base_mark)
            return None, False

        second_val = SAFE if prefer_val == MINE else MINE

        def dfs() -> tuple[list[int], list[int], list[int]] | None:
            nodes[0] += 1
            if should_abort is not None and (nodes[0] & 511) == 0 and should_abort():
                aborted[0] = True
                return None
            if nodes[0] > limit:
                timed_out[0] = True
                return None
            if (
                state.unknown_count == 0
                and state.sec_unknown_count == 0
                and state.tert_unknown_count == 0
            ):
                if self._check_all(state, constraints):
                    return (state.snapshot(), state.snapshot_sec(), state.snapshot_tert())
                return None

            kind, var = self._choose_branch_var(state, constraints, cell_rank=cell_rank)
            if var < 0:
                return None

            if kind == "sec":
                assign_fn = state.assign_sec
            elif kind == "tert":
                assign_fn = state.assign_tert
            else:
                assign_fn = state.assign
            for val in (prefer_val, second_val):
                m = state.mark()
                if assign_fn(var, val) and propagate_split(state, cheap, expensive):
                    sol = dfs()
                    if sol is not None:
                        return sol
                    if timed_out[0] or aborted[0]:
                        state.undo_to(m)
                        return None
                state.undo_to(m)
            return None

        witness = dfs()
        state.undo_to(base_mark)
        if aborted[0]:
            raise SolverAbortedError("Solver search aborted.")
        return witness, timed_out[0]

    def solve_feasibility(
        self,
        state: SolverState,
        constraints: list[RuleConstraint],
        assumptions: list[tuple[int, int]] | None = None,
        node_limit: int | None = None,
        prefer_val: int = MINE,
    ) -> tuple[list[int] | None, bool]:
        """Backwards-compatible feasibility wrapper returning only primary witness values."""
        res, timed_out = self.solve_feasibility_full(
            state,
            constraints,
            assumptions=assumptions,
            node_limit=node_limit,
            prefer_val=prefer_val,
        )
        return (res[0] if res is not None else None), timed_out

    def find_forced_moves(
        self,
        game_state: GameState,
        find_all: bool = True,
        node_limit: int | None = None,
        should_abort: Callable[[], bool] | None = None,
    ) -> list[Move]:
        """Return deterministically forced moves for primary UNREVEALED and secondary UNDECIDED cells."""
        def _check_abort() -> None:
            if should_abort is not None and should_abort():
                raise SolverAbortedError("Solver search aborted.")

        _check_abort()
        board = game_state.board
        if board is None:
            return []

        state, constraints = self._init_state(game_state)
        cols = board.cols
        sec_board = game_state.secondary_board
        has_sec = sec_board is not None and state.sec_n > 0
        sec_cols = sec_board.cols if sec_board is not None else 0
        tert_board = game_state.tertiary_board
        has_tert = tert_board is not None and state.tert_n > 0
        tert_cols = tert_board.cols if tert_board is not None else 0

        # Collect forced moves already implied by initial fixpoint propagation
        forced_moves: list[Move] = []
        forced_pri: set[int] = set()
        forced_sec: set[int] = set()
        forced_tert: set[int] = set()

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
                            board_target="primary",
                            reason="Unit/structural propagation",
                        )
                    )
                    forced_pri.add(idx)

        if has_sec and sec_board is not None:
            for r in range(sec_board.rows):
                for c in range(sec_cols):
                    sidx = r * sec_cols + c
                    if (
                        sec_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED
                        and state.sec_vals[sidx] != UNKNOWN
                    ):
                        action = (
                            Action.SECONDARY_LOCK
                            if state.sec_vals[sidx] == MINE
                            else Action.SECONDARY_REJECT
                        )
                        forced_moves.append(
                            Move(
                                row=r,
                                col=c,
                                action=action,
                                board_target="secondary",
                                reason="Unit/bijection propagation",
                            )
                        )
                        forced_sec.add(sidx)

        if has_tert and tert_board is not None:
            for r in range(tert_board.rows):
                for c in range(tert_cols):
                    tidx = r * tert_cols + c
                    if (
                        tert_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED
                        and state.tert_vals[tidx] != UNKNOWN
                    ):
                        action = (
                            Action.SECONDARY_LOCK
                            if state.tert_vals[tidx] == MINE
                            else Action.SECONDARY_REJECT
                        )
                        forced_moves.append(
                            Move(
                                row=r,
                                col=c,
                                action=action,
                                board_target="tertiary",
                                reason="Unit/bijection propagation",
                            )
                        )
                        forced_tert.add(tidx)

        if forced_moves and not find_all:
            return self._sort_moves(forced_moves)

        unknown_pri = [
            r * cols + c
            for r in range(board.rows)
            for c in range(cols)
            if state.vals[r * cols + c] == UNKNOWN
        ]
        unknown_sec = (
            [
                r * sec_cols + c
                for r in range(sec_board.rows)
                for c in range(sec_cols)
                if sec_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED
                and state.sec_vals[r * sec_cols + c] == UNKNOWN
            ]
            if (has_sec and sec_board is not None)
            else []
        )
        unknown_tert = (
            [
                r * tert_cols + c
                for r in range(tert_board.rows)
                for c in range(tert_cols)
                if tert_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED
                and state.tert_vals[r * tert_cols + c] == UNKNOWN
            ]
            if (has_tert and tert_board is not None)
            else []
        )

        if not unknown_pri and not unknown_sec and not unknown_tert:
            return self._sort_moves(forced_moves)

        # Rules like [Q] propagate strongly on SAFE and passively on MINE.
        prefer_safe = any(c.prefer_safe_branching for c in constraints)
        init_prefer_val = SAFE if prefer_safe else MINE

        # Compute exact D4 symmetry subgroup (including coupled spatial secondary boards for [2L]/[2L']/[2I])
        coupled_syms = (
            compute_coupled_symmetries(game_state)
            if state.tert_n == 0
            else [(list(range(state.n)), None)]
        )
        sym_perms = [p for p, _s in coupled_syms]
        has_sym = len(sym_perms) > 1
        sec_sym_perms: list[list[int]] = (
            [sp for _p, sp in coupled_syms if sp is not None]
            if (
                has_sym
                and state.sec_n > 0
                and all(sp is not None and len(sp) == state.sec_n for _p, sp in coupled_syms)
            )
            else []
        )
        has_sec_sym = len(sec_sym_perms) > 1

        # Find initial witness solution
        _check_abort()
        witness0, timed_out = self.solve_feasibility_full(
            state,
            constraints,
            node_limit=node_limit,
            prefer_val=init_prefer_val,
            should_abort=should_abort,
        )
        if timed_out:
            return self._sort_moves(forced_moves)
        if witness0 is None:
            raise UnsatisfiableBoardError("No valid solution exists for current board")

        w0_pri, w0_sec, w0_tert = witness0
        cand_pri_mine = {u for u in unknown_pri if w0_pri[u] == MINE}
        cand_pri_safe = {u for u in unknown_pri if w0_pri[u] == SAFE}
        cand_sec_lock = {u for u in unknown_sec if w0_sec[u] == MINE}
        cand_sec_rej = {u for u in unknown_sec if w0_sec[u] == SAFE}
        cand_tert_lock = {u for u in unknown_tert if w0_tert[u] == MINE}
        cand_tert_rej = {u for u in unknown_tert if w0_tert[u] == SAFE}

        def intersect_witness(ap: list[int], asec: list[int], atert: list[int]) -> None:
            nonlocal cand_pri_mine, cand_pri_safe, cand_sec_lock, cand_sec_rej, cand_tert_lock, cand_tert_rej
            if has_sym:
                cand_pri_mine = {
                    x for x in cand_pri_mine if all(ap[perm[x]] == MINE for perm in sym_perms)
                }
                cand_pri_safe = {
                    x for x in cand_pri_safe if all(ap[perm[x]] == SAFE for perm in sym_perms)
                }
            else:
                cand_pri_mine = {x for x in cand_pri_mine if ap[x] == MINE}
                cand_pri_safe = {x for x in cand_pri_safe if ap[x] == SAFE}
            if has_sec_sym:
                if cand_sec_lock:
                    cand_sec_lock = {
                        x
                        for x in cand_sec_lock
                        if all(asec[sp[x]] == MINE for sp in sec_sym_perms)
                    }
                if cand_sec_rej:
                    cand_sec_rej = {
                        x
                        for x in cand_sec_rej
                        if all(asec[sp[x]] == SAFE for sp in sec_sym_perms)
                    }
            else:
                if cand_sec_lock:
                    cand_sec_lock = {x for x in cand_sec_lock if asec[x] == MINE}
                if cand_sec_rej:
                    cand_sec_rej = {x for x in cand_sec_rej if asec[x] == SAFE}
            if cand_tert_lock:
                cand_tert_lock = {x for x in cand_tert_lock if atert[x] == MINE}
            if cand_tert_rej:
                cand_tert_rej = {x for x in cand_tert_rej if atert[x] == SAFE}

        # Free witness multiplication across board symmetries
        if has_sym:
            intersect_witness(w0_pri, w0_sec, w0_tert)

        # Diverse witness seeding to quickly eliminate unconstrained cells on sparse boards
        eff_limit = node_limit if node_limit is not None else self.default_node_limit
        if len(cand_pri_mine) + len(cand_pri_safe) >= 8:
            seed_limit = min(200, max(60, eff_limit // 50))
            for seed_rank in self._build_diverse_ranks(board.rows, cols, sym_perms):
                _check_abort()
                if len(cand_pri_mine) + len(cand_pri_safe) < 4:
                    break
                sw, sto = self.solve_feasibility_full(
                    state,
                    constraints,
                    node_limit=seed_limit,
                    prefer_val=init_prefer_val,
                    cell_rank=seed_rank,
                    should_abort=should_abort,
                )
                if not sto and sw is not None:
                    intersect_witness(sw[0], sw[1], sw[2])

        cheap, expensive = self._split_constraints(constraints)

        def assert_proven_and_harvest(kind: str, var_idx: int, forced_val: int) -> None:
            """Assert a mathematically proven assignment onto `state` and harvest implied moves."""
            mark_before = state.mark()
            if kind == "pri":
                ok = state.assign(var_idx, forced_val)
            elif kind == "sec":
                ok = state.assign_sec(var_idx, forced_val)
            else:
                ok = state.assign_tert(var_idx, forced_val)
            if ok:
                ok = self._propagate_split(state, cheap, expensive)
            if not ok:
                state.undo_to(mark_before)
                return
            for entry in state.trail[mark_before:]:
                if entry >= 0:
                    cand_pri_mine.discard(entry)
                    cand_pri_safe.discard(entry)
                    if entry not in forced_pri:
                        r, c = divmod(entry, cols)
                        if board.cell(r, c).state == CellState.UNREVEALED:
                            act = Action.FLAG if state.vals[entry] == MINE else Action.REVEAL
                            forced_moves.append(
                                Move(
                                    row=r,
                                    col=c,
                                    action=act,
                                    board_target="primary",
                                    reason="Proven by refutation",
                                )
                            )
                            forced_pri.add(entry)
                else:
                    raw = ~entry
                    if raw < TERT_TRAIL_OFFSET:
                        if has_sec and sec_board is not None:
                            se = raw
                            cand_sec_lock.discard(se)
                            cand_sec_rej.discard(se)
                            if se not in forced_sec:
                                r, c = divmod(se, sec_cols)
                                if sec_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED:
                                    act = (
                                        Action.SECONDARY_LOCK
                                        if state.sec_vals[se] == MINE
                                        else Action.SECONDARY_REJECT
                                    )
                                    forced_moves.append(
                                        Move(
                                            row=r,
                                            col=c,
                                            action=act,
                                            board_target="secondary",
                                            reason="Proven by refutation",
                                        )
                                    )
                                    forced_sec.add(se)
                    elif has_tert and tert_board is not None:
                        te = raw - TERT_TRAIL_OFFSET
                        cand_tert_lock.discard(te)
                        cand_tert_rej.discard(te)
                        if te not in forced_tert:
                            r, c = divmod(te, tert_cols)
                            if tert_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED:
                                act = (
                                    Action.SECONDARY_LOCK
                                    if state.tert_vals[te] == MINE
                                    else Action.SECONDARY_REJECT
                                )
                                forced_moves.append(
                                    Move(
                                        row=r,
                                        col=c,
                                        action=act,
                                        board_target="tertiary",
                                        reason="Proven by refutation",
                                    )
                                )
                                forced_tert.add(te)

        initial_assigned = [
            r * cols + c
            for r in range(board.rows)
            for c in range(cols)
            if board.cell(r, c).state != CellState.UNREVEALED
        ]
        bfs_dist, adj_known = self._build_frontier_distances(
            board.rows, cols, initial_assigned, state.neigh8
        )

        def frontier_key(idx: int) -> tuple[int, int, int]:
            return (bfs_dist[idx], -adj_known[idx], idx)

        has_primary_reveal = any(
            m.board_target == "primary" and m.action == Action.REVEAL for m in forced_moves
        )
        far_field_limit = min(eff_limit, max(200, eff_limit // 20))

        for u in sorted(unknown_pri, key=frontier_key):
            _check_abort()
            if state.vals[u] != UNKNOWN:
                continue
            if u in cand_pri_mine:
                alt_val, forced_val, action = SAFE, MINE, Action.FLAG
            elif u in cand_pri_safe:
                alt_val, forced_val, action = MINE, SAFE, Action.REVEAL
            else:
                continue

            # Tiered far-field node budget: once at least one frontier REVEAL is in hand,
            # cap search effort on distant interior unknowns (BFS distance >= 3).
            u_limit = (
                far_field_limit
                if (find_all and initial_assigned and has_primary_reveal and bfs_dist[u] >= 3)
                else node_limit
            )
            alt_w, alt_to = self.solve_feasibility_full(
                state,
                constraints,
                assumptions=[(u, alt_val)],
                node_limit=u_limit,
                prefer_val=init_prefer_val,
                should_abort=should_abort,
            )
            if alt_to:
                if has_sym:
                    for perm in sym_perms:
                        v = perm[u]
                        cand_pri_mine.discard(v)
                        cand_pri_safe.discard(v)
                else:
                    cand_pri_mine.discard(u)
                    cand_pri_safe.discard(u)
                continue
            if alt_w is not None:
                intersect_witness(alt_w[0], alt_w[1], alt_w[2])
            else:
                orbit = (
                    sorted({perm[u] for perm in sym_perms})
                    if has_sym
                    else [u]
                )
                for v in orbit:
                    if v not in forced_pri:
                        r, c = divmod(v, cols)
                        if board.cell(r, c).state == CellState.UNREVEALED:
                            forced_moves.append(
                                Move(
                                    row=r,
                                    col=c,
                                    action=action,
                                    board_target="primary",
                                    reason="Proven by refutation",
                                )
                            )
                            forced_pri.add(v)
                            if action == Action.REVEAL:
                                has_primary_reveal = True
                    cand_pri_mine.discard(v)
                    cand_pri_safe.discard(v)
                if not find_all:
                    return self._sort_moves(forced_moves)
                for v in orbit:
                    if state.vals[v] == UNKNOWN:
                        assert_proven_and_harvest("pri", v, forced_val)
                if not has_primary_reveal:
                    has_primary_reveal = any(
                        m.board_target == "primary" and m.action == Action.REVEAL
                        for m in forced_moves
                    )

        for sidx in unknown_sec:
            _check_abort()
            if state.sec_vals[sidx] != UNKNOWN:
                continue
            if sidx in cand_sec_lock:
                alt_val, forced_val, action = SAFE, MINE, Action.SECONDARY_LOCK
            elif sidx in cand_sec_rej:
                alt_val, forced_val, action = MINE, SAFE, Action.SECONDARY_REJECT
            else:
                continue

            alt_w, alt_to = self.solve_feasibility_full(
                state,
                constraints,
                sec_assumptions=[(sidx, alt_val)],
                node_limit=node_limit,
                prefer_val=init_prefer_val,
                should_abort=should_abort,
            )
            if alt_to:
                if has_sec_sym:
                    for sp in sec_sym_perms:
                        sv = sp[sidx]
                        cand_sec_lock.discard(sv)
                        cand_sec_rej.discard(sv)
                else:
                    cand_sec_lock.discard(sidx)
                    cand_sec_rej.discard(sidx)
                continue
            if alt_w is not None:
                intersect_witness(alt_w[0], alt_w[1], alt_w[2])
            else:
                sec_orbit = (
                    sorted({sp[sidx] for sp in sec_sym_perms})
                    if has_sec_sym
                    else [sidx]
                )
                for sv in sec_orbit:
                    if sv not in forced_sec:
                        r, c = divmod(sv, sec_cols)
                        if sec_board is not None and sec_board.cell(r, c).state == CellState.SECONDARY_UNDECIDED:
                            forced_moves.append(
                                Move(
                                    row=r,
                                    col=c,
                                    action=action,
                                    board_target="secondary",
                                    reason="Proven by refutation",
                                )
                            )
                            forced_sec.add(sv)
                    cand_sec_lock.discard(sv)
                    cand_sec_rej.discard(sv)
                if not find_all:
                    return self._sort_moves(forced_moves)
                for sv in sec_orbit:
                    if state.sec_vals[sv] == UNKNOWN:
                        assert_proven_and_harvest("sec", sv, forced_val)

        for tidx in unknown_tert:
            _check_abort()
            if state.tert_vals[tidx] != UNKNOWN:
                continue
            if tidx in cand_tert_lock:
                alt_val, forced_val, action = SAFE, MINE, Action.SECONDARY_LOCK
            elif tidx in cand_tert_rej:
                alt_val, forced_val, action = MINE, SAFE, Action.SECONDARY_REJECT
            else:
                continue

            alt_w, alt_to = self.solve_feasibility_full(
                state,
                constraints,
                tert_assumptions=[(tidx, alt_val)],
                node_limit=node_limit,
                prefer_val=init_prefer_val,
                should_abort=should_abort,
            )
            if alt_to:
                cand_tert_lock.discard(tidx)
                cand_tert_rej.discard(tidx)
                continue
            if alt_w is not None:
                intersect_witness(alt_w[0], alt_w[1], alt_w[2])
            else:
                if tidx not in forced_tert:
                    r, c = divmod(tidx, tert_cols)
                    forced_moves.append(
                        Move(
                            row=r,
                            col=c,
                            action=action,
                            board_target="tertiary",
                            reason="Proven by refutation",
                        )
                    )
                    forced_tert.add(tidx)
                cand_tert_lock.discard(tidx)
                cand_tert_rej.discard(tidx)
                if not find_all:
                    return self._sort_moves(forced_moves)
                assert_proven_and_harvest("tert", tidx, forced_val)

        return self._sort_moves(forced_moves)

    @staticmethod
    def _sort_moves(moves: list[Move]) -> list[Move]:
        order = {
            Action.REVEAL: 0,
            Action.FLAG: 1,
            Action.SECONDARY_LOCK: 2,
            Action.SECONDARY_REJECT: 3,
        }
        target_order = {"primary": 0, "secondary": 1, "tertiary": 2}
        return sorted(
            moves,
            key=lambda m: (
                order.get(m.action, 9),
                target_order.get(m.board_target, 9),
                m.row,
                m.col,
            ),
        )
