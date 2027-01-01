"""Rule constraint registry for composable solving (MV1 + MV2, all rules supported)."""

from __future__ import annotations

from collections import defaultdict

from mv_solver.models import Board, Cell, CellState, GameState, RuleId
from mv_solver.solver.base import (
    RuleConstraint,
    UnsatisfiableBoardError,
    UnsupportedRuleError,
    build_clue_list,
)
from mv_solver.solver.rules.area_2a import (
    Area2AConstraint,
    EncryptedArea2E2AConstraint,
    LiarArea2L2AConstraint,
)
from mv_solver.solver.rules.bridge_2b import Bridge2BConstraint, BridgePrime2BConstraint
from mv_solver.solver.rules.connected_2c import Connected2CConstraint
from mv_solver.solver.rules.crossover_2_1 import (
    EncryptedMV1EyesightConstraint,
    EncryptedMV1LinearConstraint,
    EncryptedMV1RingConstraint,
    IncompletenessMV1Constraint,
    LiarMV1EyesightConstraint,
    LiarMV1LinearConstraint,
    LiarMV1RingConstraint,
)
from mv_solver.solver.rules.cross_2x import (
    Cross2XConstraint,
    CrossPrime2XConstraint,
    EncryptedCross2E2XConstraint,
    LiarCross2L2XConstraint,
)
from mv_solver.solver.rules.deviation_2d import (
    Deviation2DConstraint,
    DeviationPrime2DConstraint,
)
from mv_solver.solver.rules.encrypted_2e import (
    Encrypted2EConstraint,
    EncryptedCaret2ECaretConstraint,
    _clue_scope,
)
from mv_solver.solver.rules.encrypted_liar_2el import (
    EncryptedLiar2E2LConstraint,
    encrypted_liar_uses_shared_secondary,
)
from mv_solver.solver.rules.flowers_2f import Flowers2FConstraint
from mv_solver.solver.rules.group_2g import (
    GROUP_PRIME_SIZE,
    GROUP_SIZE,
    DualDConstraint,
    Group2GConstraint,
    GroupPrime2GConstraint,
)
from mv_solver.solver.rules.horizontal_2h import Horizontal2HConstraint
from mv_solver.solver.rules.incompleteness_2i import Incompleteness2IConstraint
from mv_solver.solver.rules.liar_2l import Liar2LConstraint
from mv_solver.solver.rules.modulo_2m import Modulo2MConstraint
from mv_solver.solver.rules.mv1_connectivity import ConnectedCConstraint, OutsideOConstraint
from mv_solver.solver.rules.mv1_eyesight import EyesightEConstraint, EyesightPrimeEConstraint
from mv_solver.solver.rules.mv1_local_global import (
    AntiKnightAConstraint,
    BalanceBConstraint,
    BattleshipDPrimeConstraint,
    HorizontalHConstraint,
    MinePackingBoundConstraint,
    QuadQConstraint,
    TripletPrimeTConstraint,
    TripletTConstraint,
    UnaryUConstraint,
)
from mv_solver.solver.rules.mv1_neighborhood_clues import (
    CrossXConstraint,
    KnightKConstraint,
    LiarLConstraint,
    LinearMaskClueConstraint,
    MiniCrossXPrimeConstraint,
    MultipleMConstraint,
    NegationNConstraint,
    _NeighborhoodCountConstraint,
    _mv1_scope,
)
from mv_solver.solver.rules.mv1_ring_clues import (
    LongestWallWPrimeConstraint,
    PartitionPConstraint,
    WallWConstraint,
)
from mv_solver.solver.rules.mv1_snake import SnakeSConstraint
from mv_solver.solver.rules.product_2p import (
    EncryptedProduct2E2PConstraint,
    LiarProduct2L2PConstraint,
    Product2PConstraint,
)
from mv_solver.solver.rules.segment_2s import Segment2SConstraint, SegmentPrime2SConstraint
from mv_solver.solver.rules.selfref_2eprime import SelfReferential2EPrimeConstraint
from mv_solver.solver.rules.triplet_2t import Triplet2TConstraint
from mv_solver.solver.rules.unbalanced_2u import (
    Unbalanced2UConstraint,
    UnbalancedPrime2UConstraint,
    unbalanced_prime_uses_shared_secondary,
    unbalanced_uses_shared_secondary,
)
from mv_solver.solver.rules.vanilla import GlobalMineCountConstraint, VanillaClueConstraint
from mv_solver.solver.rules.zerosum_2z import ZeroSum2ZConstraint

IMPLEMENTED_RULES: frozenset[RuleId] = frozenset(
    {
        RuleId.R,
        RuleId.V,
        # MV1 global
        RuleId.A,
        RuleId.B,
        RuleId.C,
        RuleId.D,
        RuleId.D_PRIME,
        RuleId.H,
        RuleId.O,
        RuleId.Q,
        RuleId.S,
        RuleId.T,
        RuleId.T_PRIME,
        RuleId.U,
        # MV1 clue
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
        # MV2
        RuleId.R2A,
        RuleId.R2B,
        RuleId.R2B_PRIME,
        RuleId.R2C,
        RuleId.R2D,
        RuleId.R2D_PRIME,
        RuleId.R2E,
        RuleId.R2E_PRIME,
        RuleId.R2E_CARET,
        RuleId.R2F,
        RuleId.R2G,
        RuleId.R2G_PRIME,
        RuleId.R2H,
        RuleId.R2I,
        RuleId.R2L,
        RuleId.R2L_PRIME,
        RuleId.R2M,
        RuleId.R2P,
        RuleId.R2S,
        RuleId.R2S_PRIME,
        RuleId.R2T,
        RuleId.R2U,
        RuleId.R2U_PRIME,
        RuleId.R2X,
        RuleId.R2X_PRIME,
        RuleId.R2Z,
        RuleId.R2HASH,
    }
)

ALTERNATE_CLUE_RULES: frozenset[RuleId] = frozenset(
    {
        # MV1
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
        # MV2
        RuleId.R2A,
        RuleId.R2D,
        RuleId.R2D_PRIME,
        RuleId.R2E,
        RuleId.R2E_PRIME,
        RuleId.R2E_CARET,
        RuleId.R2I,
        RuleId.R2L,
        RuleId.R2L_PRIME,
        RuleId.R2M,
        RuleId.R2P,
        RuleId.R2X,
        RuleId.R2X_PRIME,
        RuleId.R2HASH,
    }
)


def _colored_mask(game_state: GameState) -> list[bool]:
    board = game_state.board
    if board is None:
        return []
    return [
        board.cell(r, c).colored
        for r in range(board.rows)
        for c in range(board.cols)
    ]


def _colored_bitmask(game_state: GameState) -> int:
    board = game_state.board
    if board is None:
        return 0
    mask = 0
    cols = board.cols
    for r in range(board.rows):
        base = r * cols
        for c in range(cols):
            if board.cell(r, c).colored:
                mask |= 1 << (base + c)
    return mask


def _area_exact_component_size(active_rules: list[RuleId] | set[RuleId]) -> int | None:
    """Return exact 4-connected mine component size implied by active global rules, or None."""
    if RuleId.R2G in active_rules:
        return GROUP_SIZE
    if RuleId.R2G_PRIME in active_rules:
        return GROUP_PRIME_SIZE
    if RuleId.D in active_rules:
        return 2
    if RuleId.U in active_rules:
        return 1
    return None


def _build_wall_clues(game_state: GameState, filter_rule: RuleId | None = None) -> list[tuple[int, tuple[int, ...]]]:
    board = game_state.board
    if board is None:
        return []
    out: list[tuple[int, tuple[int, ...]]] = []
    for r in range(board.rows):
        for c in range(board.cols):
            cell = board.cell(r, c)
            if cell.state != CellState.CLUE:
                continue
            if filter_rule is not None and cell.cell_rule != filter_rule:
                continue
            if cell.wall_lengths is None:
                raise UnsatisfiableBoardError(
                    f"Wall [W] clue at ({r}, {c}) missing wall_lengths (raw_text={cell.raw_text!r})"
                )
            out.append((r * board.cols + c, cell.wall_lengths))
    return out


def _build_eprime_clues(
    game_state: GameState, filter_rule: RuleId | None = None
) -> list[tuple[int, int, str | None]]:
    board = game_state.board
    if board is None:
        return []
    out: list[tuple[int, int, str | None]] = []
    for r in range(board.rows):
        for c in range(board.cols):
            cell = board.cell(r, c)
            if cell.state != CellState.CLUE:
                continue
            if filter_rule is not None and cell.cell_rule != filter_rule:
                continue
            if cell.clue_value is None:
                raise UnsatisfiableBoardError(
                    f"Eyesight' [E'] clue at ({r}, {c}) missing clue_value (raw_text={cell.raw_text!r})"
                )
            out.append((r * board.cols + c, cell.clue_value, cell.clue_dir))
    return out


def _build_hash_constraints(game_state: GameState) -> list[RuleConstraint]:
    """Build per-cell clue constraints for MV1 `[#]` / `[#']` Hashtag boards."""
    board = game_state.board
    if board is None:
        return []
    rows, cols = board.rows, board.cols
    cmask = _colored_mask(game_state)
    by_rset: dict[frozenset[RuleId], list[tuple[int, int]]] = defaultdict(list)
    wall_by_rule: list[tuple[int, tuple[int, ...]]] = []
    ep_by_rule: list[tuple[int, int, str | None]] = []

    for r in range(rows):
        for c in range(cols):
            cell = board.cell(r, c)
            if cell.state != CellState.CLUE:
                continue
            eff = cell.effective_cell_rules
            if not eff:
                raise UnsatisfiableBoardError(
                    f"Hashtag [#] clue at ({r}, {c}) missing cell_rule (raw_text={cell.raw_text!r})"
                )
            idx = r * cols + c
            rset = frozenset(eff)
            # Drop redundant Vanilla [V] if paired with another rule
            if len(rset) > 1 and RuleId.V in rset:
                rset = rset - {RuleId.V}
            if rset == frozenset({RuleId.W}):
                if cell.wall_lengths is None:
                    raise UnsatisfiableBoardError(
                        f"Hashtag Wall clue at ({r}, {c}) missing wall_lengths"
                    )
                wall_by_rule.append((idx, cell.wall_lengths))
            elif rset == frozenset({RuleId.E_PRIME}):
                if cell.clue_value is None:
                    raise UnsatisfiableBoardError(
                        f"Hashtag Eyesight' clue at ({r}, {c}) missing clue_value"
                    )
                ep_by_rule.append((idx, cell.clue_value, cell.clue_dir))
            else:
                if cell.clue_value is None:
                    raise UnsatisfiableBoardError(
                        f"Hashtag [{''.join(x.value for x in eff)}] clue at ({r}, {c}) missing clue_value"
                    )
                by_rset[rset].append((idx, cell.clue_value))

    out: list[RuleConstraint] = []
    # Order tighter single-rule constraints first for stronger branching heuristics
    if wall_by_rule:
        out.append(WallWConstraint(rows, cols, wall_by_rule))
    if ep_by_rule:
        out.append(EyesightPrimeEConstraint(rows, cols, ep_by_rule))
    # Merge single-rule linear neighborhood clues ([V], [X], [X'], [K]) when 2+ shapes
    # coexist on a Hashtag board so cross-shape subset/difference deductions fire in 0 DFS nodes.
    linear_rids = (RuleId.V, RuleId.X, RuleId.X_PRIME, RuleId.K)
    present_linear: list[tuple[RuleId, list[tuple[int, int]]]] = []
    for rid in linear_rids:
        l_clues = by_rset.pop(frozenset({rid}), None)
        if l_clues:
            present_linear.append((rid, l_clues))

    single_order = (
        RuleId.E,
        RuleId.M,
        RuleId.V,
        RuleId.P,
        RuleId.W_PRIME,
        RuleId.N,
        RuleId.L,
    )
    for rid in single_order:
        if rid == RuleId.V:
            if len(present_linear) == 1:
                only_rid, only_clues = present_linear[0]
                if only_rid == RuleId.V:
                    out.append(VanillaClueConstraint(only_clues))
                elif only_rid == RuleId.X:
                    out.append(CrossXConstraint(rows, cols, only_clues))
                elif only_rid == RuleId.X_PRIME:
                    out.append(MiniCrossXPrimeConstraint(rows, cols, only_clues))
                elif only_rid == RuleId.K:
                    out.append(KnightKConstraint(rows, cols, only_clues))
            elif len(present_linear) >= 2:
                merged_groups: list[tuple[list[int], int]] = []
                for l_rid, l_clues in present_linear:
                    shape = None if l_rid == RuleId.V else l_rid
                    for idx, val in l_clues:
                        merged_groups.append((_mv1_scope(rows, cols, idx, shape), val))
                out.append(LinearMaskClueConstraint(merged_groups))
            continue
        clues = by_rset.pop(frozenset({rid}), None)
        if not clues:
            continue
        if rid == RuleId.E:
            out.append(EyesightEConstraint(rows, cols, clues))
        elif rid == RuleId.M:
            out.append(MultipleMConstraint(rows, cols, cmask, clues))
        elif rid == RuleId.P:
            out.append(PartitionPConstraint(rows, cols, clues))
        elif rid == RuleId.W_PRIME:
            out.append(LongestWallWPrimeConstraint(rows, cols, clues))
        elif rid == RuleId.N:
            out.append(NegationNConstraint(rows, cols, cmask, clues))
        elif rid == RuleId.L:
            out.append(LiarLConstraint(clues))

    # Multi-rule per-cell combinations from MV1 `[#']` (e.g. MX, MK, MN, NX, LX, LM, LN, LP, LW', LE, LMX, LMN, MNX)
    for rset, clues in list(by_rset.items()):
        cons = _build_mv1_combined_clue_constraint(rows, cols, cmask, rset, clues)
        if cons is not None:
            out.append(cons)
            del by_rset[rset]

    if by_rset:
        bad = ", ".join(
            f"[{''.join(sorted(r.value for r in rset))}]" for rset in by_rset
        )
        raise UnsupportedRuleError(f"Unsupported per-cell Hashtag [#] rule(s): {bad}")
    return out


MV1_CLUE_RULES: frozenset[RuleId] = frozenset(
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
    }
)


def _build_mv1_combined_clue_constraint(
    rows: int,
    cols: int,
    cmask: list[bool],
    rset: frozenset[RuleId],
    clues: list[tuple[int, int]],
) -> RuleConstraint | None:
    """Build a unified constraint for an MV1 multi-clue rule set (board-level or per-cell `[#']`)."""
    shape_rules_set = frozenset({RuleId.X, RuleId.X_PRIME, RuleId.K})
    has_l = RuleId.L in rset
    rem = rset - {RuleId.L}
    if rem == frozenset({RuleId.P}) and has_l:
        return PartitionPConstraint(rows, cols, clues, liar=True)
    if rem == frozenset({RuleId.W_PRIME}) and has_l:
        return LongestWallWPrimeConstraint(rows, cols, clues, liar=True)
    if rem == frozenset({RuleId.E}) and has_l:
        return EyesightEConstraint(rows, cols, clues, liar=True)

    shapes = rem & shape_rules_set
    non_shapes = rem - shape_rules_set
    if len(shapes) > 1:
        return None
    shape_rule = next(iter(shapes)) if shapes else None
    if non_shapes == frozenset({RuleId.M, RuleId.N}):
        return NegationNConstraint(
            rows, cols, cmask, clues, shape_rule=shape_rule, liar=has_l, multiple=True
        )
    if non_shapes == frozenset({RuleId.M}):
        return MultipleMConstraint(
            rows, cols, cmask, clues, shape_rule=shape_rule, liar=has_l
        )
    if non_shapes == frozenset({RuleId.N}):
        return NegationNConstraint(
            rows, cols, cmask, clues, shape_rule=shape_rule, liar=has_l
        )
    if not non_shapes and shape_rule is not None and has_l:
        return LiarLConstraint(clues, rows=rows, cols=cols, shape_rule=shape_rule)
    return None


MV2_CLUE_RULES: frozenset[RuleId] = frozenset(
    {
        RuleId.R2A,
        RuleId.R2D,
        RuleId.R2D_PRIME,
        RuleId.R2E,
        RuleId.R2E_PRIME,
        RuleId.R2E_CARET,
        RuleId.R2I,
        RuleId.R2L,
        RuleId.R2L_PRIME,
        RuleId.R2M,
        RuleId.R2P,
        RuleId.R2X,
        RuleId.R2X_PRIME,
        RuleId.R2HASH,
    }
)


def _filter_board_clues(
    game_state: GameState,
    keep_coords: set[tuple[int, int]],
) -> GameState:
    """Return a GameState view where only `keep_coords` remain `CLUE` (others become `HIDDEN_CLUE`)."""
    board = game_state.board
    assert board is not None
    cells: list[list[Cell]] = []
    for r in range(board.rows):
        row_cells: list[Cell] = []
        for c in range(board.cols):
            cell = board.cell(r, c)
            if cell.state == CellState.CLUE and (r, c) not in keep_coords:
                row_cells.append(
                    Cell(
                        row=r,
                        col=c,
                        state=CellState.HIDDEN_CLUE,
                        colored=cell.colored,
                        dimmed=cell.dimmed,
                        raw_text="?",
                    )
                )
            else:
                row_cells.append(cell)
        cells.append(row_cells)
    sub_board = Board(
        rows=board.rows,
        cols=board.cols,
        cells=cells,
        geometry=board.geometry,
        is_checkerboard=board.is_checkerboard,
    )
    return GameState(
        status=game_state.status,
        dialog=game_state.dialog,
        hud=game_state.hud,
        board=sub_board,
        secondary_board=game_state.secondary_board,
        tertiary_board=game_state.tertiary_board,
        next_button=game_state.next_button,
        finish_button=game_state.finish_button,
        image_size=game_state.image_size,
        canvas_offset=game_state.canvas_offset,
    )


def _build_single_mv2_clue_constraint(
    game_state: GameState,
    clue_rule: RuleId,
) -> RuleConstraint:
    board = game_state.board
    rows = board.rows if board is not None else 0
    cols = board.cols if board is not None else 0
    active_rules = game_state.hud.rules
    if clue_rule == RuleId.V:
        return VanillaClueConstraint(build_clue_list(game_state))
    if clue_rule == RuleId.R2A:
        fmask = _colored_bitmask(game_state) if RuleId.R2F in active_rules else 0
        ecs = _area_exact_component_size(active_rules)
        return Area2AConstraint(
            build_clue_list(game_state),
            flowers_colored_mask=fmask,
            exact_component_size=ecs,
        )
    if clue_rule == RuleId.R2D:
        return Deviation2DConstraint(rows, cols, build_clue_list(game_state))
    if clue_rule == RuleId.R2D_PRIME:
        return DeviationPrime2DConstraint(rows, cols, build_clue_list(game_state))
    if clue_rule == RuleId.R2E:
        return Encrypted2EConstraint(game_state)
    if clue_rule == RuleId.R2E_CARET:
        return EncryptedCaret2ECaretConstraint(game_state)
    if clue_rule == RuleId.R2E_PRIME:
        return SelfReferential2EPrimeConstraint(game_state)
    if clue_rule == RuleId.R2I:
        return Incompleteness2IConstraint(game_state)
    if clue_rule == RuleId.R2L:
        return Liar2LConstraint(game_state)
    if clue_rule == RuleId.R2L_PRIME:
        return Liar2LConstraint(game_state, liar_prime=True)
    if clue_rule == RuleId.R2M:
        return Modulo2MConstraint(build_clue_list(game_state))
    if clue_rule == RuleId.R2P:
        return Product2PConstraint(game_state)
    if clue_rule == RuleId.R2X:
        return Cross2XConstraint(game_state)
    if clue_rule == RuleId.R2X_PRIME:
        return CrossPrime2XConstraint(game_state)
    raise UnsupportedRuleError(f"Unsupported MV2 Hashtag [2#] per-cell rule: [{clue_rule.value}]")


def _build_mv2_hash_constraints(
    game_state: GameState,
    extra_board_clue_rules: list[RuleId],
) -> list[RuleConstraint]:
    """Build per-cell clue constraints for MV2 `[2#]` Hashtag (optionally paired with `[2E]`/`[2L]`/`[2I]`)."""
    board = game_state.board
    if board is None:
        return []
    extra_set = frozenset(extra_board_clue_rules)
    # Only secondary-board MV2 clue rules ([2E], [2E^], [2L], [2L'], [2I]) stack at board level with [2#].
    allowed_board_extras = frozenset(
        {RuleId.R2E, RuleId.R2E_CARET, RuleId.R2L, RuleId.R2L_PRIME, RuleId.R2I}
    )
    if not extra_set.issubset(allowed_board_extras) or len(extra_set) > 1:
        names = ", ".join(f"[{r.value}]" for r in [RuleId.R2HASH, *extra_board_clue_rules])
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )

    e_extra = (
        RuleId.R2E
        if RuleId.R2E in extra_set
        else (RuleId.R2E_CARET if RuleId.R2E_CARET in extra_set else None)
    )
    by_rset: dict[frozenset[RuleId], set[tuple[int, int]]] = defaultdict(set)
    linear_2e_coords: set[tuple[int, int]] = set()
    linear_2e_rsets = (
        frozenset(
            {
                frozenset({e_extra}),
                frozenset({e_extra, RuleId.R2D}),
                frozenset({e_extra, RuleId.R2D_PRIME}),
            }
        )
        if e_extra is not None
        else frozenset()
    )
    for r in range(board.rows):
        for c in range(board.cols):
            cell = board.cell(r, c)
            if cell.state != CellState.CLUE:
                continue
            eff = cell.effective_cell_rules
            if not eff:
                raise UnsatisfiableBoardError(
                    f"MV2 Hashtag [2#] clue at ({r}, {c}) missing cell_rule (raw_text={cell.raw_text!r})"
                )
            rset = frozenset(eff) | extra_set
            # Drop redundant Vanilla [V] when paired with another rule
            if len(rset) > 1 and RuleId.V in rset:
                rset = rset - {RuleId.V}
            # In [2E][2#] / [2E^][2#], strip [2E]/[2E^] from unencrypted/decoded non-linear clues
            if e_extra is not None and cell.clue_options is None:
                if RuleId.R2P in rset and cell.product_sq is not None:
                    rset = rset - {e_extra}
                elif RuleId.R2M in rset and cell.clue_value is not None and not cell.clue_letter:
                    rset = rset - {e_extra}
                elif (
                    RuleId.R2X in rset
                    and cell.clue_pair is not None
                    and (cell.clue_pair_tokens is None or all(t.isdigit() for t in cell.clue_pair_tokens))
                ):
                    rset = rset - {e_extra}
                elif RuleId.R2A in rset and cell.clue_value is not None and not cell.clue_letter:
                    rset = rset - {e_extra}
                elif rset in linear_2e_rsets:
                    linear_2e_coords.add((r, c))
                    continue
            elif e_extra is not None and rset in linear_2e_rsets:
                linear_2e_coords.add((r, c))
                continue
            by_rset[rset].add((r, c))

    def _rset_priority(rset: frozenset[RuleId]) -> tuple[int, tuple[str, ...]]:
        if RuleId.R2P in rset:
            pri = 0
        elif RuleId.R2X in rset:
            pri = 1
        elif rset.issubset({RuleId.V, RuleId.R2D, RuleId.R2D_PRIME, RuleId.R2E, RuleId.R2E_CARET}):
            pri = 2
        elif RuleId.R2X_PRIME in rset:
            pri = 3
        elif RuleId.R2M in rset:
            pri = 4
        elif RuleId.R2A in rset:
            pri = 5
        else:
            pri = 6
        return (pri, tuple(sorted(r.value for r in rset)))

    linear_cls = (
        EncryptedCaret2ECaretConstraint
        if e_extra == RuleId.R2E_CARET
        else Encrypted2EConstraint
    )
    out: list[RuleConstraint] = []
    used_board_extra = False
    linear_2e_added = False
    if linear_2e_coords:
        used_board_extra = True
    for rset, coords in sorted(by_rset.items(), key=lambda kv: _rset_priority(kv[0])):
        if not linear_2e_added and linear_2e_coords and _rset_priority(rset)[0] > 2:
            sub_gs = _filter_board_clues(game_state, linear_2e_coords)
            out.append(linear_cls(sub_gs, use_cell_rules=True))
            linear_2e_added = True
        sub_gs = _filter_board_clues(game_state, coords)
        if extra_set and extra_set.issubset(rset):
            used_board_extra = True
        if len(rset) == 1:
            out.append(_build_single_mv2_clue_constraint(sub_gs, next(iter(rset))))
        else:
            out.append(
                _build_mv2_combined_clue_constraint(
                    sub_gs, sorted(rset, key=lambda r: r.value)
                )
            )
    if not linear_2e_added and linear_2e_coords:
        sub_gs = _filter_board_clues(game_state, linear_2e_coords)
        out.append(linear_cls(sub_gs, use_cell_rules=True))

    if extra_board_clue_rules and not used_board_extra:
        # Ensure secondary-board bijection/mask is enforced even with 0 active clues of that type
        empty_gs = _filter_board_clues(game_state, set())
        out.append(_build_single_mv2_clue_constraint(empty_gs, extra_board_clue_rules[0]))

    return out


def _build_mixed_hash_constraints(
    game_state: GameState,
    extra_board_clue_rules: list[RuleId],
) -> list[RuleConstraint]:
    """Build per-cell clue constraints for MV2 `1+2#` (`[1#][2#]`) mixed-game Hashtag boards.

    Supports any mix of Vanilla `[V]`, MV1 per-cell rules (`[1M]`, `[1L]`, `[1W]`, `[1W']`,
    `[1N]`, `[1X]`, `[1X']`, `[1P]`, `[1E]`, `[1E']`, `[1K]`), and MV2 per-cell rules
    (`[2X]`, `[2X']`, `[2D]`, `[2D']`, `[2A]`, `[2M]`, `[2P]`), optionally stacked with a
    secondary-board clue rule (`[2E]`, `[2E^]`, `[2L]`, `[2L']`, `[2I]`).
    """
    board = game_state.board
    if board is None:
        return []
    rows, cols = board.rows, board.cols
    extra_set = frozenset(extra_board_clue_rules)
    allowed_board_extras = frozenset(
        {RuleId.R2E, RuleId.R2E_CARET, RuleId.R2L, RuleId.R2L_PRIME, RuleId.R2I}
    )
    if not extra_set.issubset(allowed_board_extras) or len(extra_set) > 1:
        names = ", ".join(
            f"[{r.value}]" for r in [RuleId.HASH, RuleId.R2HASH, *extra_board_clue_rules]
        )
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )

    if not extra_set:
        cmask = _colored_mask(game_state)
        linear_rids = (
            RuleId.V,
            RuleId.X,
            RuleId.X_PRIME,
            RuleId.K,
            RuleId.R2D,
            RuleId.R2D_PRIME,
        )
        linear_set = frozenset(linear_rids)
        linear_by_rid: dict[RuleId, list[tuple[int, int]]] = defaultdict(list)
        wall_by_rule: list[tuple[int, tuple[int, ...]]] = []
        ep_by_rule: list[tuple[int, int, str | None]] = []
        mv1_by_rset: dict[frozenset[RuleId], list[tuple[int, int]]] = defaultdict(list)
        mv2_coords_by_rset: dict[frozenset[RuleId], set[tuple[int, int]]] = defaultdict(set)

        for r in range(rows):
            for c in range(cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                eff = cell.effective_cell_rules
                if not eff:
                    raise UnsatisfiableBoardError(
                        f"Mixed Hashtag [1#][2#] clue at ({r}, {c}) missing cell_rule (raw_text={cell.raw_text!r})"
                    )
                idx = r * cols + c
                rset = frozenset(eff)
                if len(rset) > 1 and RuleId.V in rset:
                    rset = rset - {RuleId.V}
                if len(rset) == 1:
                    only = next(iter(rset))
                    if only in linear_set:
                        if cell.clue_value is None:
                            raise UnsatisfiableBoardError(
                                f"Mixed Hashtag [{only.value}] clue at ({r}, {c}) missing clue_value"
                            )
                        linear_by_rid[only].append((idx, cell.clue_value))
                    elif only == RuleId.W:
                        if cell.wall_lengths is None:
                            raise UnsatisfiableBoardError(
                                f"Mixed Hashtag [1W] clue at ({r}, {c}) missing wall_lengths"
                            )
                        wall_by_rule.append((idx, cell.wall_lengths))
                    elif only == RuleId.E_PRIME:
                        if cell.clue_value is None:
                            raise UnsatisfiableBoardError(
                                f"Mixed Hashtag [1E'] clue at ({r}, {c}) missing clue_value"
                            )
                        ep_by_rule.append((idx, cell.clue_value, cell.clue_dir))
                    elif only in MV1_CLUE_RULES:
                        if cell.clue_value is None:
                            raise UnsatisfiableBoardError(
                                f"Mixed Hashtag [{only.value}] clue at ({r}, {c}) missing clue_value"
                            )
                        mv1_by_rset[rset].append((idx, cell.clue_value))
                    elif only in MV2_CLUE_RULES:
                        mv2_coords_by_rset[rset].add((r, c))
                    else:
                        raise UnsupportedRuleError(
                            f"Unsupported [1#][2#] per-cell rule: [{only.value}]"
                        )
                elif rset.issubset(MV1_CLUE_RULES):
                    if cell.clue_value is None:
                        raise UnsatisfiableBoardError(
                            f"Mixed Hashtag [{''.join(x.value for x in eff)}] clue at ({r}, {c}) missing clue_value"
                        )
                    mv1_by_rset[rset].append((idx, cell.clue_value))
                elif rset.issubset(MV2_CLUE_RULES):
                    mv2_coords_by_rset[rset].add((r, c))
                else:
                    bad = "".join(sorted(x.value for x in rset))
                    raise UnsupportedRuleError(
                        f"Unsupported [1#][2#] per-cell rule combination: [{bad}]"
                    )

        out: list[RuleConstraint] = []
        # Tightest non-linear MV2/MV1 constraints first for stronger MRV branching
        for mv2_rid in (RuleId.R2P, RuleId.R2X):
            coords = mv2_coords_by_rset.pop(frozenset({mv2_rid}), None)
            if coords:
                out.append(
                    _build_single_mv2_clue_constraint(
                        _filter_board_clues(game_state, coords), mv2_rid
                    )
                )
        if wall_by_rule:
            out.append(WallWConstraint(rows, cols, wall_by_rule))
        if ep_by_rule:
            out.append(EyesightPrimeEConstraint(rows, cols, ep_by_rule))

        # Merge exact linear clues ([V], [1X], [1X'], [1K], [2D], [2D']) across both games
        # so cross-shape pairwise subset/difference deductions fire in 0 DFS nodes.
        present_linear = [
            (rid, linear_by_rid[rid]) for rid in linear_rids if linear_by_rid.get(rid)
        ]
        if len(present_linear) == 1:
            only_rid, only_clues = present_linear[0]
            if only_rid == RuleId.V:
                out.append(VanillaClueConstraint(only_clues))
            elif only_rid == RuleId.X:
                out.append(CrossXConstraint(rows, cols, only_clues))
            elif only_rid == RuleId.X_PRIME:
                out.append(MiniCrossXPrimeConstraint(rows, cols, only_clues))
            elif only_rid == RuleId.K:
                out.append(KnightKConstraint(rows, cols, only_clues))
            elif only_rid == RuleId.R2D:
                out.append(Deviation2DConstraint(rows, cols, only_clues))
            elif only_rid == RuleId.R2D_PRIME:
                out.append(DeviationPrime2DConstraint(rows, cols, only_clues))
        elif len(present_linear) >= 2:
            merged_groups: list[tuple[list[int], int]] = []
            for l_rid, l_clues in present_linear:
                for idx, val in l_clues:
                    if l_rid in (RuleId.R2D, RuleId.R2D_PRIME):
                        rr, cc = divmod(idx, cols)
                        scope = _clue_scope(
                            rows,
                            cols,
                            rr,
                            cc,
                            l_rid == RuleId.R2D,
                            l_rid == RuleId.R2D_PRIME,
                        )
                    else:
                        shape = None if l_rid == RuleId.V else l_rid
                        scope = _mv1_scope(rows, cols, idx, shape)
                    if not (0 <= val <= len(scope)):
                        rr, cc = divmod(idx, cols)
                        raise UnsatisfiableBoardError(
                            f"Mixed Hashtag [{l_rid.value}] clue {val} at ({rr}, {cc}) out of range [0, {len(scope)}]"
                        )
                    merged_groups.append((scope, val))
            out.append(LinearMaskClueConstraint(merged_groups))

        for rid in (RuleId.E, RuleId.M):
            clues = mv1_by_rset.pop(frozenset({rid}), None)
            if clues:
                if rid == RuleId.E:
                    out.append(EyesightEConstraint(rows, cols, clues))
                else:
                    out.append(MultipleMConstraint(rows, cols, cmask, clues))
        coords_2xp = mv2_coords_by_rset.pop(frozenset({RuleId.R2X_PRIME}), None)
        if coords_2xp:
            out.append(
                _build_single_mv2_clue_constraint(
                    _filter_board_clues(game_state, coords_2xp), RuleId.R2X_PRIME
                )
            )
        for rid in (RuleId.P, RuleId.W_PRIME, RuleId.N, RuleId.L):
            clues = mv1_by_rset.pop(frozenset({rid}), None)
            if not clues:
                continue
            if rid == RuleId.P:
                out.append(PartitionPConstraint(rows, cols, clues))
            elif rid == RuleId.W_PRIME:
                out.append(LongestWallWPrimeConstraint(rows, cols, clues))
            elif rid == RuleId.N:
                out.append(NegationNConstraint(rows, cols, cmask, clues))
            elif rid == RuleId.L:
                out.append(LiarLConstraint(clues))
        for mv2_rid in (RuleId.R2M, RuleId.R2A):
            coords = mv2_coords_by_rset.pop(frozenset({mv2_rid}), None)
            if coords:
                out.append(
                    _build_single_mv2_clue_constraint(
                        _filter_board_clues(game_state, coords), mv2_rid
                    )
                )

        for rset, clues in list(mv1_by_rset.items()):
            cons = _build_mv1_combined_clue_constraint(rows, cols, cmask, rset, clues)
            if cons is None:
                bad = "".join(sorted(x.value for x in rset))
                raise UnsupportedRuleError(f"Unsupported [1#][2#] per-cell rule(s): [{bad}]")
            out.append(cons)
            del mv1_by_rset[rset]

        for rset, coords in sorted(
            mv2_coords_by_rset.items(), key=lambda kv: tuple(sorted(x.value for x in kv[0]))
        ):
            sub_gs = _filter_board_clues(game_state, coords)
            out.append(
                _build_mv2_combined_clue_constraint(
                    sub_gs, sorted(rset, key=lambda x: x.value)
                )
            )
        return out

    # [1#][2#] combined with a secondary-board MV2 clue wrapper ([2E]/[2E^]/[2L]/[2L']/[2I])
    mv2_sec = next(iter(extra_set))
    e_extra = mv2_sec if mv2_sec in (RuleId.R2E, RuleId.R2E_CARET) else None
    linear_e_rsets = (
        frozenset(
            {
                frozenset({RuleId.V}),
                frozenset({RuleId.K}),
                frozenset({RuleId.X}),
                frozenset({RuleId.X_PRIME}),
                frozenset({RuleId.R2D}),
                frozenset({RuleId.R2D_PRIME}),
            }
        )
        if e_extra is not None
        else frozenset()
    )
    linear_e_coords: set[tuple[int, int]] = set()
    mv1_coords: dict[frozenset[RuleId], set[tuple[int, int]]] = defaultdict(set)
    mv2_coords: dict[frozenset[RuleId], set[tuple[int, int]]] = defaultdict(set)

    for r in range(rows):
        for c in range(cols):
            cell = board.cell(r, c)
            if cell.state != CellState.CLUE:
                continue
            eff = cell.effective_cell_rules
            if not eff:
                raise UnsatisfiableBoardError(
                    f"Crossover [{mv2_sec.value}][1#][2#] clue at ({r}, {c}) missing cell_rule (raw_text={cell.raw_text!r})"
                )
            rset = frozenset(eff)
            if len(rset) > 1 and RuleId.V in rset:
                rset = rset - {RuleId.V}
            if e_extra is not None and rset in linear_e_rsets:
                linear_e_coords.add((r, c))
                continue
            if rset == frozenset({RuleId.V}) or rset.issubset(MV2_CLUE_RULES):
                comb = rset | extra_set
                if len(comb) > 1 and RuleId.V in comb:
                    comb = comb - {RuleId.V}
                if e_extra is not None and cell.clue_options is None:
                    if RuleId.R2P in comb and cell.product_sq is not None:
                        comb = comb - {e_extra}
                    elif RuleId.R2M in comb and cell.clue_value is not None and not cell.clue_letter:
                        comb = comb - {e_extra}
                    elif (
                        RuleId.R2X in comb
                        and cell.clue_pair is not None
                        and (cell.clue_pair_tokens is None or all(t.isdigit() for t in cell.clue_pair_tokens))
                    ):
                        comb = comb - {e_extra}
                    elif RuleId.R2A in comb and cell.clue_value is not None and not cell.clue_letter:
                        comb = comb - {e_extra}
                mv2_coords[comb].add((r, c))
            elif rset.issubset(MV1_CLUE_RULES):
                mv1_coords[rset].add((r, c))
            else:
                bad = "".join(sorted(x.value for x in rset))
                raise UnsupportedRuleError(
                    f"Unsupported crossover [{mv2_sec.value}][1#][2#] per-cell rule [{bad}]."
                )

    out = []
    used_board_extra = False
    if linear_e_coords:
        used_board_extra = True
        linear_cls = (
            EncryptedCaret2ECaretConstraint
            if e_extra == RuleId.R2E_CARET
            else Encrypted2EConstraint
        )
        out.append(linear_cls(_filter_board_clues(game_state, linear_e_coords), use_cell_rules=True))
    for comb, coords in sorted(
        mv2_coords.items(), key=lambda kv: tuple(sorted(x.value for x in kv[0]))
    ):
        sub_gs = _filter_board_clues(game_state, coords)
        if extra_set.issubset(comb):
            used_board_extra = True
        if len(comb) == 1:
            out.append(_build_single_mv2_clue_constraint(sub_gs, next(iter(comb))))
        else:
            out.append(
                _build_mv2_combined_clue_constraint(
                    sub_gs, sorted(comb, key=lambda x: x.value)
                )
            )
    for rset, coords in sorted(
        mv1_coords.items(), key=lambda kv: tuple(sorted(x.value for x in kv[0]))
    ):
        sub_gs = _filter_board_clues(game_state, coords)
        cons = _build_single_crossover_2_1_constraint(
            sub_gs, mv2_sec, rset, default_e_offset=0
        )
        if cons is None:
            bad = "".join(sorted(x.value for x in rset))
            raise UnsupportedRuleError(
                f"Unsupported crossover [{mv2_sec.value}][1#][2#] per-cell rule [{bad}]."
            )
        used_board_extra = True
        out.append(cons)
    if not used_board_extra:
        empty_gs = _filter_board_clues(game_state, set())
        out.append(_build_single_mv2_clue_constraint(empty_gs, mv2_sec))
    return out


def _build_mv2_combined_clue_constraint(
    game_state: GameState,
    active_clue_rules: list[RuleId],
) -> RuleConstraint:
    """Build a single unified constraint for compatible MV2 multi-clue combinations (`&` / `+&`)."""
    clue_set = set(active_clue_rules)
    names = ", ".join(f"[{r.value}]" for r in active_clue_rules)

    # All combined clue rules must be MV2 clue rules
    if not clue_set.issubset(MV2_CLUE_RULES):
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )

    has_2e = RuleId.R2E in clue_set
    has_2e_caret = RuleId.R2E_CARET in clue_set
    has_any_2e = has_2e or has_2e_caret
    has_2e_prime = RuleId.R2E_PRIME in clue_set
    has_2l = RuleId.R2L in clue_set
    has_2l_prime = RuleId.R2L_PRIME in clue_set
    has_any_2l = has_2l or has_2l_prime
    has_2i = RuleId.R2I in clue_set
    has_2p = RuleId.R2P in clue_set
    has_2a = RuleId.R2A in clue_set
    has_2x = RuleId.R2X in clue_set
    has_2x_prime = RuleId.R2X_PRIME in clue_set
    has_2d = RuleId.R2D in clue_set
    has_2d_prime = RuleId.R2D_PRIME in clue_set
    has_2m = RuleId.R2M in clue_set

    # Conflicting variants within the same clue family or incompatible [2I]
    if (
        (has_2e and has_2e_caret)
        or (has_any_2e and has_2e_prime)
        or (has_2l and has_2l_prime)
        or (has_2d and has_2d_prime)
        or (has_2x and has_2x_prime)
        or (has_2i and (has_any_2e or has_any_2l))
    ):
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )

    # Encrypted + Liar ([2E]/[2E^] + [2L]/[2L'], optionally with [2D]/[2D']/[2M])
    # Supports both 2-grid shared secondary ([2E][2L] without [&&]) and 3-grid ([2EL&]).
    if has_any_2e and has_any_2l:
        if has_2p or has_2a or has_2x or has_2x_prime or has_2e_prime or has_2i:
            raise UnsupportedRuleError(
                f"Combining multiple clue-interpretation rules ({names}) is not supported."
            )
        shared_2el = (not has_2e_caret) and encrypted_liar_uses_shared_secondary(
            game_state, set(game_state.hud.rules) | clue_set
        )
        return EncryptedLiar2E2LConstraint(
            game_state,
            caret=has_2e_caret,
            liar_prime=has_2l_prime,
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            use_modulo=has_2m,
            shared_secondary=shared_2el,
        )

    # Product [2P] composes with Liar [2L]/[2L'] or Encrypted [2E]/[2E^]
    if has_2p:
        if has_any_2l and len(clue_set) == 2:
            return LiarProduct2L2PConstraint(game_state, liar_prime=has_2l_prime)
        if has_any_2e and len(clue_set) == 2:
            return EncryptedProduct2E2PConstraint(game_state, caret=has_2e_caret)
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )
    # Area [2A] does not compose with Cross, Deviation, Incompleteness, or Self-Referential
    if has_2a and (has_2x or has_2x_prime or has_2d or has_2d_prime or has_2i or has_2e_prime):
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )
    # Incompleteness [2I] composes cleanly with Modulo [2M]
    if has_2i:
        if has_2d or has_2d_prime or has_2x or has_2x_prime or has_2e_prime:
            raise UnsupportedRuleError(
                f"Combining multiple clue-interpretation rules ({names}) is not supported."
            )
        return Incompleteness2IConstraint(game_state, use_modulo=has_2m)

    board = game_state.board
    rows = board.rows if board is not None else 0
    cols = board.cols if board is not None else 0

    if has_2a:
        fmask = _colored_bitmask(game_state) if RuleId.R2F in game_state.hud.rules else 0
        ecs = _area_exact_component_size(game_state.hud.rules)
        if has_any_2e:
            return EncryptedArea2E2AConstraint(
                game_state,
                caret=has_2e_caret,
                use_modulo=has_2m,
                flowers_colored_mask=fmask,
                exact_component_size=ecs,
            )
        if has_any_2l:
            return LiarArea2L2AConstraint(
                game_state,
                liar_prime=has_2l_prime,
                use_modulo=has_2m,
                flowers_colored_mask=fmask,
                exact_component_size=ecs,
            )
        return Area2AConstraint(
            build_clue_list(game_state),
            use_modulo=has_2m,
            flowers_colored_mask=fmask,
            exact_component_size=ecs,
        )

    if has_2x_prime:
        if has_any_2e or has_2e_prime or has_any_2l:
            raise UnsupportedRuleError(
                f"Combining multiple clue-interpretation rules ({names}) is not supported."
            )
        return CrossPrime2XConstraint(
            game_state,
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            use_modulo=has_2m,
        )

    if has_2x:
        if has_2e_prime:
            raise UnsupportedRuleError(
                f"Combining multiple clue-interpretation rules ({names}) is not supported."
            )
        if has_any_2e:
            return EncryptedCross2E2XConstraint(
                game_state,
                caret=has_2e_caret,
                use_deviation=has_2d,
                use_deviation_prime=has_2d_prime,
                use_modulo=has_2m,
            )
        if has_any_2l:
            return LiarCross2L2XConstraint(
                game_state,
                liar_prime=has_2l_prime,
                use_deviation=has_2d,
                use_deviation_prime=has_2d_prime,
                use_modulo=has_2m,
            )
        return Cross2XConstraint(
            game_state,
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            use_modulo=has_2m,
        )

    # Single-count neighborhood family: [2D]/[2D'], [2M], [2E]/[2E^]/[2E'], [2L]/[2L'] combinations
    if has_2e_prime:
        if has_any_2l:
            raise UnsupportedRuleError(
                f"Combining multiple clue-interpretation rules ({names}) is not supported."
            )
        return SelfReferential2EPrimeConstraint(
            game_state,
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            use_modulo=has_2m,
        )
    if has_2e_caret:
        return EncryptedCaret2ECaretConstraint(
            game_state,
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            use_modulo=has_2m,
        )
    if has_2e:
        return Encrypted2EConstraint(
            game_state,
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            use_modulo=has_2m,
        )
    if has_any_2l:
        return Liar2LConstraint(
            game_state,
            liar_prime=has_2l_prime,
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            use_modulo=has_2m,
        )
    if has_2m:
        return Modulo2MConstraint(
            build_clue_list(game_state),
            use_deviation=has_2d,
            use_deviation_prime=has_2d_prime,
            rows=rows,
            cols=cols,
        )

    raise UnsupportedRuleError(
        f"Combining multiple clue-interpretation rules ({names}) is not supported."
    )


def _build_single_crossover_2_1_constraint(
    game_state: GameState,
    mv2_sec: RuleId,
    mv1_set: frozenset[RuleId],
    *,
    use_modulo: bool = False,
    default_e_offset: int | None = None,
) -> RuleConstraint | None:
    """Build a single constraint pairing one MV2 secondary clue rule with MV1 clue rule(s)."""
    is_e = mv2_sec in (RuleId.R2E, RuleId.R2E_CARET)
    is_l = mv2_sec in (RuleId.R2L, RuleId.R2L_PRIME)
    is_i = mv2_sec == RuleId.R2I
    caret = mv2_sec == RuleId.R2E_CARET
    liar_prime = mv2_sec == RuleId.R2L_PRIME

    # Pure Vanilla (used inside [2E][1#] / [2L][1#] / [2I][1#])
    if mv1_set == frozenset({RuleId.V}):
        if is_e:
            cls = EncryptedCaret2ECaretConstraint if caret else Encrypted2EConstraint
            return cls(game_state, use_modulo=use_modulo)
        if is_l:
            return Liar2LConstraint(game_state, liar_prime=liar_prime, use_modulo=use_modulo)
        if is_i:
            return Incompleteness2IConstraint(game_state, use_modulo=use_modulo)
        return None

    shape_set = frozenset({RuleId.K, RuleId.X, RuleId.X_PRIME})
    shapes = mv1_set & shape_set
    non_shapes = mv1_set - shape_set
    if len(shapes) > 1:
        return None
    shape_rule = next(iter(shapes)) if shapes else None

    # Pure MV1 neighborhood-scope clue ([1K], [1X], [1X'])
    if not non_shapes and shape_rule is not None:
        if is_e:
            cls = EncryptedCaret2ECaretConstraint if caret else Encrypted2EConstraint
            return cls(game_state, use_modulo=use_modulo, shape_rule=shape_rule)
        if is_l:
            return Liar2LConstraint(
                game_state, liar_prime=liar_prime, use_modulo=use_modulo, shape_rule=shape_rule
            )
        return None

    if use_modulo:
        return None

    # Linear weighted/signed/liar MV1 clues ([1M], [1N], [1L]), optionally with a shape rule
    if len(non_shapes) == 1:
        base = next(iter(non_shapes))
        if base in (RuleId.M, RuleId.N, RuleId.L):
            if is_e:
                return EncryptedMV1LinearConstraint(
                    game_state, base, caret=caret, shape_rule=shape_rule
                )
            if is_l:
                return LiarMV1LinearConstraint(
                    game_state, base, liar_prime=liar_prime, shape_rule=shape_rule
                )
            if is_i and shape_rule is None:
                return IncompletenessMV1Constraint(game_state, base)
            return None
        if shape_rule is not None:
            return None
        if base in (RuleId.P, RuleId.W_PRIME, RuleId.W):
            if is_e:
                return EncryptedMV1RingConstraint(game_state, base, caret=caret)
            if is_l:
                return LiarMV1RingConstraint(game_state, base, liar_prime=liar_prime)
            return None
        if base in (RuleId.E, RuleId.E_PRIME):
            if is_e:
                sec_b = game_state.secondary_board
                e_off = (
                    sec_b.cipher_row_offset
                    if (sec_b is not None and sec_b.cipher_row_offset is not None)
                    else (default_e_offset if base == RuleId.E else None)
                )
                return EncryptedMV1EyesightConstraint(
                    game_state, base, caret=caret, val_offset=e_off
                )
            if is_l:
                return LiarMV1EyesightConstraint(game_state, base, liar_prime=liar_prime)
            return None
    return None


def _build_crossover_2_1_clue_constraints(
    game_state: GameState,
    active_clue_rules: list[RuleId],
) -> list[RuleConstraint]:
    """Build constraint(s) for MV2 + MV1 '2+1&' clue-rule combinations."""
    names = ", ".join(f"[{r.value}]" for r in active_clue_rules)
    mv2_rules = [r for r in active_clue_rules if r in MV2_CLUE_RULES]
    mv1_rules = [r for r in active_clue_rules if r not in MV2_CLUE_RULES]
    if not mv2_rules or not mv1_rules:
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )

    mv2_set = frozenset(mv2_rules)
    mv1_set = frozenset(mv1_rules)
    has_2m = RuleId.R2M in mv2_set
    mv2_non_mod = mv2_set - {RuleId.R2M}

    # [2E]/[2E^] + [2L]/[2L'] + MV1 shape rule ([1K]/[1X]/[1X'])
    has_2e = RuleId.R2E in mv2_non_mod
    has_2e_caret = RuleId.R2E_CARET in mv2_non_mod
    has_2l = RuleId.R2L in mv2_non_mod
    has_2l_prime = RuleId.R2L_PRIME in mv2_non_mod
    if (
        (has_2e or has_2e_caret)
        and (has_2l or has_2l_prime)
        and not (has_2e and has_2e_caret)
        and not (has_2l and has_2l_prime)
        and len(mv2_non_mod) == 2
        and len(mv1_set) == 1
        and next(iter(mv1_set)) in (RuleId.K, RuleId.X, RuleId.X_PRIME)
    ):
        shape = next(iter(mv1_set))
        shared_2el = (not has_2e_caret) and encrypted_liar_uses_shared_secondary(
            game_state, set(game_state.hud.rules) | mv2_set
        )
        return [
            EncryptedLiar2E2LConstraint(
                game_state,
                caret=has_2e_caret,
                liar_prime=has_2l_prime,
                use_modulo=has_2m,
                shared_secondary=shared_2el,
                shape_rule=shape,
            )
        ]

    # Single MV2 secondary-board clue rule (+ optional [2M]) paired with MV1 clue rule(s)
    sec_mv2_allowed = frozenset(
        {RuleId.R2E, RuleId.R2E_CARET, RuleId.R2L, RuleId.R2L_PRIME, RuleId.R2I}
    )
    if len(mv2_non_mod) != 1 or not mv2_non_mod.issubset(sec_mv2_allowed):
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )
    mv2_sec = next(iter(mv2_non_mod))

    # MV1 [1#] Hashtag combined with an MV2 secondary-board clue rule
    if RuleId.HASH in mv1_set:
        if len(mv1_set) > 1 or has_2m:
            raise UnsupportedRuleError(
                f"Combining multiple clue-interpretation rules ({names}) is not supported."
            )
        board = game_state.board
        if board is None:
            return []
        by_rset: dict[frozenset[RuleId], set[tuple[int, int]]] = defaultdict(set)
        linear_e_coords: set[tuple[int, int]] = set()
        is_e = mv2_sec in (RuleId.R2E, RuleId.R2E_CARET)
        linear_e_rsets = frozenset(
            {
                frozenset({RuleId.V}),
                frozenset({RuleId.K}),
                frozenset({RuleId.X}),
                frozenset({RuleId.X_PRIME}),
            }
        )
        for r in range(board.rows):
            for c in range(board.cols):
                cell = board.cell(r, c)
                if cell.state != CellState.CLUE:
                    continue
                eff = cell.effective_cell_rules
                if not eff:
                    raise UnsatisfiableBoardError(
                        f"Crossover [{mv2_sec.value}][1#] clue at ({r}, {c}) missing cell_rule (raw_text={cell.raw_text!r})"
                    )
                rset = frozenset(eff)
                if len(rset) > 1 and RuleId.V in rset:
                    rset = rset - {RuleId.V}
                if is_e and rset in linear_e_rsets:
                    linear_e_coords.add((r, c))
                else:
                    by_rset[rset].add((r, c))

        out: list[RuleConstraint] = []
        if linear_e_coords:
            cls = (
                EncryptedCaret2ECaretConstraint
                if mv2_sec == RuleId.R2E_CARET
                else Encrypted2EConstraint
            )
            out.append(cls(_filter_board_clues(game_state, linear_e_coords), use_cell_rules=True))
        for rset, coords in sorted(
            by_rset.items(), key=lambda kv: tuple(sorted(r.value for r in kv[0]))
        ):
            sub_gs = _filter_board_clues(game_state, coords)
            cons = _build_single_crossover_2_1_constraint(
                sub_gs, mv2_sec, rset, default_e_offset=0
            )
            if cons is None:
                bad = "".join(sorted(r.value for r in rset))
                raise UnsupportedRuleError(
                    f"Unsupported crossover [{mv2_sec.value}][1#] per-cell rule [{bad}]."
                )
            out.append(cons)
        if not out:
            empty_gs = _filter_board_clues(game_state, set())
            out.append(_build_single_mv2_clue_constraint(empty_gs, mv2_sec))
        return out

    cons = _build_single_crossover_2_1_constraint(
        game_state, mv2_sec, mv1_set, use_modulo=has_2m
    )
    if cons is None:
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )
    return [cons]


def build_constraints(game_state: GameState) -> list[RuleConstraint]:
    """Build the full constraint stack for a parsed GameState.

    Raises UnsupportedRuleError if any active rule is not implemented or if
    conflicting clue-interpretation rules are combined.
    """
    active_rules = list(game_state.hud.rules)
    for rid in active_rules:
        if rid not in IMPLEMENTED_RULES:
            raise UnsupportedRuleError(
                f"Rule [{rid.value}] is not implemented yet. "
                f"Currently supported: {', '.join(r.value for r in sorted(IMPLEMENTED_RULES, key=lambda x: x.value))}"
            )

    active_clue_rules = [r for r in active_rules if r in ALTERNATE_CLUE_RULES]

    board = game_state.board
    rows = board.rows if board is not None else 0
    cols = board.cols if board is not None else 0
    constraints: list[RuleConstraint] = []
    has_2g = RuleId.R2G in active_rules
    has_2g_prime = RuleId.R2G_PRIME in active_rules

    total_mines = game_state.hud.total_mines
    if (
        total_mines is None
        and game_state.hud.remaining_mines is not None
        and board is not None
    ):
        total_mines = game_state.hud.remaining_mines + board.count_state(CellState.FLAG)

    if total_mines is not None:
        g_size = GROUP_SIZE if has_2g else (GROUP_PRIME_SIZE if has_2g_prime else None)
        constraints.append(
            GlobalMineCountConstraint(
                total_mines=total_mines,
                group_size=g_size,
            )
        )

    # Clue-interpretation rule(s) (default to Vanilla [V] if no alternate clue rule is active)
    if not active_clue_rules:
        constraints.append(VanillaClueConstraint(build_clue_list(game_state)))
    elif RuleId.HASH in active_clue_rules and RuleId.R2HASH in active_clue_rules:
        extra_clue_rules = [
            r for r in active_clue_rules if r not in (RuleId.HASH, RuleId.R2HASH)
        ]
        constraints.extend(_build_mixed_hash_constraints(game_state, extra_clue_rules))
    elif RuleId.R2HASH in active_clue_rules:
        extra_clue_rules = [r for r in active_clue_rules if r != RuleId.R2HASH]
        constraints.extend(_build_mv2_hash_constraints(game_state, extra_clue_rules))
    elif len(active_clue_rules) > 1:
        clue_set = frozenset(active_clue_rules)
        if clue_set.issubset(MV1_CLUE_RULES):
            cons = _build_mv1_combined_clue_constraint(
                rows, cols, _colored_mask(game_state), clue_set, build_clue_list(game_state)
            )
            if cons is None:
                names = ", ".join(f"[{r.value}]" for r in active_clue_rules)
                raise UnsupportedRuleError(
                    f"Combining multiple clue-interpretation rules ({names}) is not supported."
                )
            constraints.append(cons)
        elif clue_set.issubset(MV2_CLUE_RULES):
            constraints.append(_build_mv2_combined_clue_constraint(game_state, active_clue_rules))
        else:
            constraints.extend(_build_crossover_2_1_clue_constraints(game_state, active_clue_rules))
    else:
        clue_rule = active_clue_rules[0]
        if clue_rule == RuleId.HASH:
            constraints.extend(_build_hash_constraints(game_state))
        elif clue_rule == RuleId.E:
            constraints.append(EyesightEConstraint(rows, cols, build_clue_list(game_state)))
        elif clue_rule == RuleId.E_PRIME:
            constraints.append(EyesightPrimeEConstraint(rows, cols, _build_eprime_clues(game_state)))
        elif clue_rule == RuleId.K:
            constraints.append(KnightKConstraint(rows, cols, build_clue_list(game_state)))
        elif clue_rule == RuleId.L:
            constraints.append(LiarLConstraint(build_clue_list(game_state)))
        elif clue_rule == RuleId.M:
            constraints.append(
                MultipleMConstraint(rows, cols, _colored_mask(game_state), build_clue_list(game_state))
            )
        elif clue_rule == RuleId.N:
            constraints.append(
                NegationNConstraint(rows, cols, _colored_mask(game_state), build_clue_list(game_state))
            )
        elif clue_rule == RuleId.P:
            constraints.append(PartitionPConstraint(rows, cols, build_clue_list(game_state)))
        elif clue_rule == RuleId.W:
            constraints.append(WallWConstraint(rows, cols, _build_wall_clues(game_state)))
        elif clue_rule == RuleId.W_PRIME:
            constraints.append(LongestWallWPrimeConstraint(rows, cols, build_clue_list(game_state)))
        elif clue_rule == RuleId.X:
            constraints.append(CrossXConstraint(rows, cols, build_clue_list(game_state)))
        elif clue_rule == RuleId.X_PRIME:
            constraints.append(MiniCrossXPrimeConstraint(rows, cols, build_clue_list(game_state)))
        elif clue_rule == RuleId.R2A:
            fmask = _colored_bitmask(game_state) if RuleId.R2F in active_rules else 0
            ecs = _area_exact_component_size(active_rules)
            constraints.append(
                Area2AConstraint(
                    build_clue_list(game_state),
                    flowers_colored_mask=fmask,
                    exact_component_size=ecs,
                )
            )
        elif clue_rule == RuleId.R2D:
            constraints.append(
                Deviation2DConstraint(rows, cols, build_clue_list(game_state))
            )
        elif clue_rule == RuleId.R2D_PRIME:
            constraints.append(
                DeviationPrime2DConstraint(rows, cols, build_clue_list(game_state))
            )
        elif clue_rule == RuleId.R2E:
            constraints.append(Encrypted2EConstraint(game_state))
        elif clue_rule == RuleId.R2E_CARET:
            constraints.append(EncryptedCaret2ECaretConstraint(game_state))
        elif clue_rule == RuleId.R2E_PRIME:
            constraints.append(SelfReferential2EPrimeConstraint(game_state))
        elif clue_rule == RuleId.R2I:
            constraints.append(Incompleteness2IConstraint(game_state))
        elif clue_rule == RuleId.R2L:
            constraints.append(Liar2LConstraint(game_state))
        elif clue_rule == RuleId.R2L_PRIME:
            constraints.append(Liar2LConstraint(game_state, liar_prime=True))
        elif clue_rule == RuleId.R2M:
            constraints.append(Modulo2MConstraint(build_clue_list(game_state)))
        elif clue_rule == RuleId.R2P:
            constraints.append(Product2PConstraint(game_state))
        elif clue_rule == RuleId.R2X:
            constraints.append(Cross2XConstraint(game_state))
        elif clue_rule == RuleId.R2X_PRIME:
            constraints.append(CrossPrime2XConstraint(game_state))

    # Global mine-structure rules (all active structural rules stack freely)
    if board is not None:
        has_any_2l = RuleId.R2L in active_rules or RuleId.R2L_PRIME in active_rules
        has_e_or_i = any(
            r in active_rules for r in (RuleId.R2E, RuleId.R2E_CARET, RuleId.R2I)
        )
        shared_2el_flag = has_any_2l and encrypted_liar_uses_shared_secondary(
            game_state, active_rules
        )
        liar_target: str | None = (
            None
            if not has_any_2l
            else ("tert" if (has_e_or_i and not shared_2el_flag) else "sec")
        )

        # MV1 global rules
        if RuleId.A in active_rules:
            constraints.append(AntiKnightAConstraint(rows, cols))
        if RuleId.B in active_rules:
            bal_clues: list[tuple[int, int, int]] = []
            for cons in constraints:
                if isinstance(cons, VanillaClueConstraint):
                    for idx, target in cons.clues:
                        bal_clues.append(
                            (target, target, sum(1 << nb for nb in _mv1_scope(rows, cols, idx, None)))
                        )
                elif isinstance(cons, _NeighborhoodCountConstraint):
                    for (_grp, target), mask in zip(cons.clue_groups, cons._nb_masks):
                        bal_clues.append((target, target, mask))
                elif isinstance(cons, Deviation2DConstraint):
                    for (_sc, target), mask in zip(cons.clues, cons._nb_masks):
                        bal_clues.append((target, target, mask))
                elif isinstance(cons, LiarLConstraint):
                    for ci, (idx, target) in enumerate(cons.clues):
                        sc = (
                            cons.scopes[ci]
                            if cons.scopes is not None
                            else _mv1_scope(rows, cols, idx, None)
                        )
                        bal_clues.append(
                            (max(0, target - 1), min(len(sc), target + 1), sum(1 << nb for nb in sc))
                        )
            constraints.append(BalanceBConstraint(rows, cols, linear_clues=bal_clues))
        if RuleId.C in active_rules:
            constraints.append(ConnectedCConstraint(rows, cols))
        if RuleId.D in active_rules:
            constraints.append(DualDConstraint())
        if RuleId.D_PRIME in active_rules:
            constraints.append(BattleshipDPrimeConstraint(rows, cols))
        if RuleId.H in active_rules:
            constraints.append(HorizontalHConstraint(rows, cols))
        outside_cons: OutsideOConstraint | None = None
        quad_cons: QuadQConstraint | None = None
        triplet_2t_cons: Triplet2TConstraint | None = None
        if RuleId.O in active_rules:
            outside_cons = OutsideOConstraint(rows, cols)
            constraints.append(outside_cons)
        if RuleId.Q in active_rules:
            quad_cons = QuadQConstraint(rows, cols)
            constraints.append(quad_cons)
        if RuleId.S in active_rules:
            constraints.append(SnakeSConstraint(rows, cols))
        if RuleId.T in active_rules:
            constraints.append(TripletTConstraint(rows, cols))
        if RuleId.T_PRIME in active_rules:
            constraints.append(TripletPrimeTConstraint(rows, cols))
        if RuleId.U in active_rules:
            constraints.append(UnaryUConstraint(rows, cols))
        # MV2 global rules
        if has_2g:
            constraints.append(Group2GConstraint(group_size=GROUP_SIZE))
        if has_2g_prime:
            constraints.append(GroupPrime2GConstraint())
        if RuleId.R2B in active_rules:
            constraints.append(
                Bridge2BConstraint(rows, cols, total_mines=total_mines, liar_target=liar_target)
            )
        if RuleId.R2B_PRIME in active_rules:
            constraints.append(
                BridgePrime2BConstraint(
                    rows, cols, total_mines=total_mines, liar_target=liar_target
                )
            )
        if RuleId.R2C in active_rules:
            constraints.append(Connected2CConstraint(rows, cols))
        if RuleId.R2H in active_rules:
            constraints.append(Horizontal2HConstraint(rows, cols))
        if RuleId.R2T in active_rules:
            triplet_2t_cons = Triplet2TConstraint(rows, cols)
            constraints.append(triplet_2t_cons)

        # Generalized disjoint mine-budget lower-bound packing across [Q], [2T], [O], [2G]/[2G']/[D], and linear clues
        if total_mines is not None:
            linear_clue_masks: list[tuple[int, int]] = []
            for cons in constraints:
                if isinstance(cons, VanillaClueConstraint):
                    for idx, target in cons.clues:
                        linear_clue_masks.append(
                            (target, sum(1 << nb for nb in _mv1_scope(rows, cols, idx, None)))
                        )
                elif isinstance(cons, _NeighborhoodCountConstraint):
                    for (_grp, target), mask in zip(cons.clue_groups, cons._nb_masks):
                        linear_clue_masks.append((target, mask))
                elif isinstance(cons, Deviation2DConstraint):
                    for (_sc, target), mask in zip(cons.clues, cons._nb_masks):
                        linear_clue_masks.append((target, mask))
            pack_group_size = (
                GROUP_SIZE
                if has_2g
                else (GROUP_PRIME_SIZE if has_2g_prime else (2 if RuleId.D in active_rules else None))
            )
            has_structural_lb = (
                quad_cons is not None
                or outside_cons is not None
                or triplet_2t_cons is not None
                or (pack_group_size is not None and bool(linear_clue_masks))
            )
            if has_structural_lb:
                constraints.append(
                    MinePackingBoundConstraint(
                        rows,
                        cols,
                        valid_tl_mask=quad_cons.valid_tl_mask if quad_cons is not None else 0,
                        border_mask=outside_cons.border_mask if outside_cons is not None else 0,
                        linear_clues=linear_clue_masks,
                        triplet_2t_specs=(
                            triplet_2t_cons._dir_specs if triplet_2t_cons is not None else ()
                        ),
                        group_size=pack_group_size,
                    )
                )
        if RuleId.R2S in active_rules:
            constraints.append(Segment2SConstraint(rows, cols, liar_target=liar_target))
        if RuleId.R2S_PRIME in active_rules:
            constraints.append(SegmentPrime2SConstraint(rows, cols, liar_target=liar_target))
        if RuleId.R2F in active_rules:
            colored_indices = [
                r * cols + c
                for r in range(rows)
                for c in range(cols)
                if board.cell(r, c).colored
            ]
            constraints.append(Flowers2FConstraint(colored_indices))
        if RuleId.R2Z in active_rules:
            constraints.append(
                ZeroSum2ZConstraint(rows, cols, _colored_mask(game_state), liar_target=liar_target)
            )
        has_2u = RuleId.R2U in active_rules
        has_2u_prime = RuleId.R2U_PRIME in active_rules
        if has_2u or has_2u_prime:
            shared_2u = has_2u and unbalanced_uses_shared_secondary(game_state, active_rules)
            shared_2u_prime = has_2u_prime and unbalanced_prime_uses_shared_secondary(
                game_state, active_rules
            )
            shared_2el = encrypted_liar_uses_shared_secondary(game_state, active_rules)
            clue_sec_count = sum(
                1
                for grp in (
                    (RuleId.R2E, RuleId.R2E_CARET, RuleId.R2I),
                    (RuleId.R2L, RuleId.R2L_PRIME),
                )
                if any(r in active_rules for r in grp)
            )
            if shared_2el:
                clue_sec_count -= 1
            dedicated_unbal = (1 if (has_2u and not shared_2u) else 0) + (
                1 if (has_2u_prime and not shared_2u_prime) else 0
            )
            if clue_sec_count + dedicated_unbal > 2:
                raise UnsupportedRuleError(
                    "Combining [2U]/[2U'] with too many tracking-board rules (4+ grids) is not supported."
                )
            if has_2u:
                if shared_2u:
                    constraints.append(Unbalanced2UConstraint(game_state, use_tertiary=False))
                else:
                    constraints.append(
                        Unbalanced2UConstraint(game_state, use_tertiary=(clue_sec_count == 1))
                    )
            if has_2u_prime:
                if shared_2u_prime:
                    constraints.append(
                        UnbalancedPrime2UConstraint(game_state, use_tertiary=False)
                    )
                else:
                    constraints.append(
                        UnbalancedPrime2UConstraint(
                            game_state, use_tertiary=(has_2u or clue_sec_count == 1)
                        )
                    )

    return constraints
