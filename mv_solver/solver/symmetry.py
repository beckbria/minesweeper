"""Board and rule symmetry-group computation for sound orbit reduction."""

from __future__ import annotations

from mv_solver.models import Board, Cell, CellState, GameState, RuleId

# Dihedral group D4 transform identifiers
_D4_ALL: frozenset[str] = frozenset(
    {
        "id",
        "flip_h",
        "flip_v",
        "rot180",
        "transpose",
        "anti_transpose",
        "rot90",
        "rot270",
    }
)
_D2_HV: frozenset[str] = frozenset({"id", "flip_h", "flip_v", "rot180"})
_FLIP_H_ONLY: frozenset[str] = frozenset({"id", "flip_h"})
_ID_ONLY: frozenset[str] = frozenset({"id"})

# Fixed order so identity is always index 0
_TRANSFORM_ORDER: tuple[str, ...] = (
    "id",
    "flip_h",
    "flip_v",
    "rot180",
    "transpose",
    "anti_transpose",
    "rot90",
    "rot270",
)

_AXIS_SWAPPING_TRANSFORMS: frozenset[str] = frozenset(
    {"transpose", "anti_transpose", "rot90", "rot270"}
)

# Exact spatial symmetry subgroup preserved by each rule (assuming cell states,
# clue payloads, secondary board states, and cell coloring are preserved by the transform).
_RULE_SYMMETRIES: dict[RuleId, frozenset[str]] = {
    RuleId.R: _D4_ALL,
    RuleId.V: _D4_ALL,
    # MV1 global rules
    RuleId.A: _D4_ALL,
    RuleId.B: _D4_ALL,
    RuleId.C: _D4_ALL,
    RuleId.D: _D4_ALL,
    RuleId.D_PRIME: _D4_ALL,
    RuleId.H: _D2_HV,
    RuleId.O: _D4_ALL,
    RuleId.Q: _D4_ALL,
    RuleId.S: _D4_ALL,
    RuleId.T: _D4_ALL,
    RuleId.T_PRIME: _D4_ALL,
    RuleId.U: _D4_ALL,
    # MV1 clue rules
    RuleId.E: _D4_ALL,
    RuleId.E_PRIME: _D4_ALL,  # V<->H swapped automatically on 90-deg/diagonal transforms
    RuleId.K: _D4_ALL,
    RuleId.L: _D4_ALL,
    RuleId.M: _D4_ALL,
    RuleId.N: _D4_ALL,
    RuleId.P: _D4_ALL,
    RuleId.W: _D4_ALL,
    RuleId.W_PRIME: _D4_ALL,
    RuleId.X: _D4_ALL,
    RuleId.X_PRIME: _D4_ALL,
    RuleId.HASH: _D4_ALL,  # Refined below from per-cell rules
    # MV2 rules
    RuleId.R2A: _D4_ALL,
    RuleId.R2B: _D2_HV,
    RuleId.R2B_PRIME: _D2_HV,
    RuleId.R2C: _D4_ALL,
    RuleId.R2D: _FLIP_H_ONLY,
    RuleId.R2D_PRIME: _FLIP_H_ONLY,
    RuleId.R2E: _ID_ONLY,  # Fixed letter columns A..H
    RuleId.R2E_PRIME: _ID_ONLY,  # Fixed column-letter / row-digit coordinates
    RuleId.R2E_CARET: _ID_ONLY,  # Fixed letter columns A..H (2-to-2)
    RuleId.R2F: _D4_ALL,
    RuleId.R2G: _D4_ALL,
    RuleId.R2G_PRIME: _D4_ALL,
    RuleId.R2H: _D2_HV,
    RuleId.R2I: _D4_ALL,  # Coupled 3x3 spatial direction grid
    RuleId.R2L: _D4_ALL,  # Coupled NxN spatial liar matrix
    RuleId.R2L_PRIME: _D4_ALL,  # Coupled NxN spatial non-liar matrix
    RuleId.R2M: _D4_ALL,
    RuleId.R2P: _D4_ALL,
    RuleId.R2S: _D2_HV,
    RuleId.R2S_PRIME: _D2_HV,
    RuleId.R2T: _D4_ALL,
    RuleId.R2U: _ID_ONLY,  # Fixed column labels on tracking board
    RuleId.R2U_PRIME: _ID_ONLY,  # Fixed row labels on tracking board
    RuleId.R2X: _D4_ALL,
    RuleId.R2X_PRIME: _D4_ALL,
    RuleId.R2Z: _D2_HV,
    RuleId.R2HASH: _D4_ALL,  # Refined below from per-cell rules
}


def _build_perm(name: str, rows: int, cols: int) -> list[int] | None:
    """Return index permutation `perm` mapping cell `idx` -> transformed index."""
    if name in _AXIS_SWAPPING_TRANSFORMS and rows != cols:
        return None
    n = rows * cols
    perm = [0] * n
    for r in range(rows):
        base = r * cols
        for c in range(cols):
            if name == "id":
                nr, nc = r, c
            elif name == "flip_h":
                nr, nc = r, cols - 1 - c
            elif name == "flip_v":
                nr, nc = rows - 1 - r, c
            elif name == "rot180":
                nr, nc = rows - 1 - r, cols - 1 - c
            elif name == "transpose":
                nr, nc = c, r
            elif name == "anti_transpose":
                nr, nc = cols - 1 - c, rows - 1 - r
            elif name == "rot90":
                nr, nc = c, rows - 1 - r
            elif name == "rot270":
                nr, nc = cols - 1 - c, r
            else:
                return None
            perm[base + c] = nr * cols + nc
    return perm


def _cells_equivalent(a: Cell, b: Cell, *, swap_axes: bool = False) -> bool:
    """Return True iff two board cells have identical solver-relevant semantics."""
    a_dir = a.clue_dir
    if swap_axes:
        if a_dir == "V":
            a_dir = "H"
        elif a_dir == "H":
            a_dir = "V"
    return (
        a.state == b.state
        and a.colored == b.colored
        and a.clue_value == b.clue_value
        and a.clue_pair == b.clue_pair
        and a.clue_pair_tokens == b.clue_pair_tokens
        and a.product_sq == b.product_sq
        and a.product_tokens == b.product_tokens
        and a.clue_letter == b.clue_letter
        and a.liar_marked == b.liar_marked
        and a.wall_lengths == b.wall_lengths
        and a.wall_tokens == b.wall_tokens
        and a_dir == b.clue_dir
        and a.effective_cell_rules == b.effective_cell_rules
        and a.raw_text.endswith("?") == b.raw_text.endswith("?")
    )


def _board_preserves_perm(board: Board, perm: list[int], *, swap_axes: bool = False) -> bool:
    cols = board.cols
    cells = board.cells
    for r in range(board.rows):
        base = r * cols
        row = cells[r]
        for c in range(cols):
            t = perm[base + c]
            tr, tc = divmod(t, cols)
            if not _cells_equivalent(row[c], cells[tr][tc], swap_axes=swap_axes):
                return False
    return True


def compute_coupled_symmetries(
    game_state: GameState,
) -> list[tuple[list[int], list[int] | None]]:
    """Compute coupled `(primary_perm, secondary_perm)` D4 symmetries preserving rules and boards.

    Supports:
    - Single-board puzzles (`secondary_perm is None`)
    - Spatial dual-board `[2L]`/`[2L']` (`NxN` liar matrix aligned 1-to-1 with the primary board)
    - Spatial dual-board `[2I]` (`3x3` direction offset grid transformed by the same D4 element)

    Always returns a non-empty list whose first element is the identity (or `[]` if no board).
    """
    board = game_state.board
    if board is None:
        return []
    rows, cols = board.rows, board.cols
    n = rows * cols
    identity = list(range(n))

    sec_board = game_state.secondary_board
    if game_state.tertiary_board is not None:
        sec_id = list(range(sec_board.rows * sec_board.cols)) if sec_board is not None else None
        return [(identity, sec_id)]

    rules = set(game_state.hud.rules)
    has_liar_sec = RuleId.R2L in rules or RuleId.R2L_PRIME in rules
    has_2i_sec = RuleId.R2I in rules
    has_other_sec = bool(
        rules & {RuleId.R2E, RuleId.R2E_CARET, RuleId.R2E_PRIME, RuleId.R2U, RuleId.R2U_PRIME}
    )

    sec_mode: str | None = None
    if has_other_sec or (has_liar_sec and has_2i_sec):
        sec_id = list(range(sec_board.rows * sec_board.cols)) if sec_board is not None else None
        return [(identity, sec_id)]
    if has_liar_sec:
        if rows != cols:
            sec_id = list(range(sec_board.rows * sec_board.cols)) if sec_board is not None else None
            return [(identity, sec_id)]
        if sec_board is not None and (sec_board.rows != rows or sec_board.cols != cols):
            return [(identity, list(range(sec_board.rows * sec_board.cols)))]
        sec_mode = "2l"
    elif has_2i_sec:
        if sec_board is not None and (sec_board.rows != 3 or sec_board.cols != 3):
            return [(identity, list(range(sec_board.rows * sec_board.cols)))]
        sec_mode = "2i"
    elif sec_board is not None:
        # Unknown secondary board layout -> do not assume spatial coupling
        return [(identity, list(range(sec_board.rows * sec_board.cols)))]

    allowed: frozenset[str] = _D4_ALL
    for rid in game_state.hud.rules:
        allowed = allowed & _RULE_SYMMETRIES.get(rid, _ID_ONLY)
        if allowed == _ID_ONLY:
            break

    if allowed != _ID_ONLY and (RuleId.HASH in rules or RuleId.R2HASH in rules):
        for row in board.cells:
            for cell in row:
                if cell.state == CellState.CLUE:
                    for cr in cell.effective_cell_rules:
                        allowed = allowed & _RULE_SYMMETRIES.get(cr, _ID_ONLY)
                        if allowed == _ID_ONLY:
                            break
                if allowed == _ID_ONLY:
                    break
            if allowed == _ID_ONLY:
                break

    if sec_mode == "2l":
        id_sec: list[int] | None = list(range(n))
    elif sec_mode == "2i":
        id_sec = list(range(9))
    else:
        id_sec = None

    if allowed == _ID_ONLY:
        return [(identity, id_sec)]

    coupled: list[tuple[list[int], list[int] | None]] = [(identity, id_sec)]
    for name in _TRANSFORM_ORDER:
        if name == "id" or name not in allowed:
            continue
        perm = _build_perm(name, rows, cols)
        if perm is None:
            continue
        swap_axes = name in _AXIS_SWAPPING_TRANSFORMS
        if not _board_preserves_perm(board, perm, swap_axes=swap_axes):
            continue
        if sec_mode == "2l":
            sperm: list[int] | None = perm
            if sec_board is not None and not _board_preserves_perm(sec_board, perm):
                continue
        elif sec_mode == "2i":
            sperm = _build_perm(name, 3, 3)
            if sperm is None:
                continue
            if sec_board is not None and not _board_preserves_perm(sec_board, sperm):
                continue
        else:
            sperm = None
        coupled.append((perm, sperm))
    return coupled


def compute_board_symmetries(game_state: GameState) -> list[list[int]]:
    """Compute the subgroup of D4 primary-board index permutations preserving rules and board state.

    Always returns a non-empty list whose first element is the identity permutation.
    """
    return [pri_perm for pri_perm, _sec_perm in compute_coupled_symmetries(game_state)]
