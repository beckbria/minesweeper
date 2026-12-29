"""Rule constraint registry for composable solving (all 16 rules supported)."""

from __future__ import annotations

from mv2_solver.models import CellState, GameState, RuleId
from mv2_solver.solver.base import (
    RuleConstraint,
    UnsupportedRuleError,
    build_clue_list,
)
from mv2_solver.solver.rules.area_2a import Area2AConstraint
from mv2_solver.solver.rules.bridge_2b import Bridge2BConstraint
from mv2_solver.solver.rules.connected_2c import Connected2CConstraint
from mv2_solver.solver.rules.cross_2x import Cross2XConstraint
from mv2_solver.solver.rules.deviation_2d import Deviation2DConstraint
from mv2_solver.solver.rules.encrypted_2e import Encrypted2EConstraint
from mv2_solver.solver.rules.flowers_2f import Flowers2FConstraint
from mv2_solver.solver.rules.group_2g import GROUP_SIZE, Group2GConstraint
from mv2_solver.solver.rules.horizontal_2h import Horizontal2HConstraint
from mv2_solver.solver.rules.liar_2l import Liar2LConstraint
from mv2_solver.solver.rules.modulo_2m import Modulo2MConstraint
from mv2_solver.solver.rules.product_2p import Product2PConstraint
from mv2_solver.solver.rules.segment_2s import Segment2SConstraint
from mv2_solver.solver.rules.triplet_2t import Triplet2TConstraint
from mv2_solver.solver.rules.vanilla import GlobalMineCountConstraint, VanillaClueConstraint

IMPLEMENTED_RULES: frozenset[RuleId] = frozenset(
    {
        RuleId.R,
        RuleId.V,
        RuleId.R2A,
        RuleId.R2B,
        RuleId.R2C,
        RuleId.R2D,
        RuleId.R2E,
        RuleId.R2F,
        RuleId.R2G,
        RuleId.R2H,
        RuleId.R2L,
        RuleId.R2M,
        RuleId.R2P,
        RuleId.R2S,
        RuleId.R2T,
        RuleId.R2X,
    }
)

ALTERNATE_CLUE_RULES: frozenset[RuleId] = frozenset(
    {
        RuleId.R2A,
        RuleId.R2D,
        RuleId.R2E,
        RuleId.R2L,
        RuleId.R2M,
        RuleId.R2P,
        RuleId.R2X,
    }
)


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
    if len(active_clue_rules) > 1:
        names = ", ".join(f"[{r.value}]" for r in active_clue_rules)
        raise UnsupportedRuleError(
            f"Combining multiple clue-interpretation rules ({names}) is not supported."
        )

    board = game_state.board
    constraints: list[RuleConstraint] = []
    has_2g = RuleId.R2G in active_rules

    total_mines = game_state.hud.total_mines
    if (
        total_mines is None
        and game_state.hud.remaining_mines is not None
        and board is not None
    ):
        total_mines = game_state.hud.remaining_mines + board.count_state(CellState.FLAG)

    if total_mines is not None:
        constraints.append(
            GlobalMineCountConstraint(
                total_mines=total_mines,
                group_size=GROUP_SIZE if has_2g else None,
            )
        )

    # Clue-interpretation rule (default to Vanilla [V] if no alternate clue rule is active)
    if not active_clue_rules:
        constraints.append(VanillaClueConstraint(build_clue_list(game_state)))
    else:
        clue_rule = active_clue_rules[0]
        if clue_rule == RuleId.R2A:
            constraints.append(Area2AConstraint(build_clue_list(game_state)))
        elif clue_rule == RuleId.R2D:
            rows = board.rows if board is not None else 0
            cols = board.cols if board is not None else 0
            constraints.append(
                Deviation2DConstraint(rows, cols, build_clue_list(game_state))
            )
        elif clue_rule == RuleId.R2E:
            constraints.append(Encrypted2EConstraint(game_state))
        elif clue_rule == RuleId.R2L:
            constraints.append(Liar2LConstraint(game_state))
        elif clue_rule == RuleId.R2M:
            constraints.append(Modulo2MConstraint(build_clue_list(game_state)))
        elif clue_rule == RuleId.R2P:
            constraints.append(Product2PConstraint(game_state))
        elif clue_rule == RuleId.R2X:
            constraints.append(Cross2XConstraint(game_state))

    # Global mine-structure rules (all active structural rules stack freely)
    if board is not None:
        rows, cols = board.rows, board.cols
        if has_2g:
            constraints.append(Group2GConstraint(group_size=GROUP_SIZE))
        if RuleId.R2B in active_rules:
            constraints.append(Bridge2BConstraint(rows, cols, total_mines=total_mines))
        if RuleId.R2C in active_rules:
            constraints.append(Connected2CConstraint(rows, cols))
        if RuleId.R2H in active_rules:
            constraints.append(Horizontal2HConstraint(rows, cols))
        if RuleId.R2T in active_rules:
            constraints.append(Triplet2TConstraint(rows, cols))
        if RuleId.R2S in active_rules:
            constraints.append(Segment2SConstraint(rows, cols))
        if RuleId.R2F in active_rules:
            colored_indices = [
                r * cols + c
                for r in range(rows)
                for c in range(cols)
                if board.cell(r, c).colored
            ]
            constraints.append(Flowers2FConstraint(colored_indices))

    return constraints
