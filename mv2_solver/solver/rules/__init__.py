"""Rule constraint registry for composable solving."""

from __future__ import annotations

from mv2_solver.models import GameState, RuleId
from mv2_solver.solver.base import (
    RuleConstraint,
    UnsupportedRuleError,
    build_clue_list,
)
from mv2_solver.solver.rules.group_2g import GROUP_SIZE, Group2GConstraint
from mv2_solver.solver.rules.vanilla import GlobalMineCountConstraint, VanillaClueConstraint

IMPLEMENTED_RULES: frozenset[RuleId] = frozenset({RuleId.R, RuleId.V, RuleId.R2G})


def build_constraints(game_state: GameState) -> list[RuleConstraint]:
    """Build the full constraint stack for a parsed GameState.

    Raises UnsupportedRuleError if any active rule is not yet implemented so the
    solver can never make unsound deductions.
    """
    active_rules = list(game_state.hud.rules)
    for rid in active_rules:
        if rid not in IMPLEMENTED_RULES:
            raise UnsupportedRuleError(
                f"Rule [{rid.value}] is not implemented yet. "
                f"Currently supported: {', '.join(r.value for r in sorted(IMPLEMENTED_RULES, key=lambda x: x.value))}"
            )

    constraints: list[RuleConstraint] = []
    has_2g = RuleId.R2G in active_rules
    total_mines = game_state.hud.total_mines
    if total_mines is None and game_state.hud.remaining_mines is not None and game_state.board is not None:
        from mv2_solver.models import CellState

        total_mines = game_state.hud.remaining_mines + game_state.board.count_state(CellState.FLAG)

    if total_mines is not None:
        constraints.append(
            GlobalMineCountConstraint(
                total_mines=total_mines,
                group_size=GROUP_SIZE if has_2g else None,
            )
        )

    # Clue rule: default to Vanilla [V] when no alternate clue rule is active
    clues = build_clue_list(game_state)
    constraints.append(VanillaClueConstraint(clues))

    # Global mine-structure rules
    if has_2g:
        constraints.append(Group2GConstraint(group_size=GROUP_SIZE))

    return constraints
