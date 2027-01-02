"""Core domain models shared across vision, solver, Win32, and controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RuleId(str, Enum):
    R = "R"
    V = "V"
    # MV1 global rules
    A = "A"
    B = "B"
    C = "C"
    D = "D"
    D_PRIME = "D'"
    H = "H"
    O = "O"
    Q = "Q"
    S = "S"
    T = "T"
    T_PRIME = "T'"
    U = "U"
    # MV1 clue rules
    E = "E"
    E_PRIME = "E'"
    K = "K"
    L = "L"
    M = "M"
    N = "N"
    P = "P"
    W = "W"
    W_PRIME = "W'"
    X = "X"
    X_PRIME = "X'"
    HASH = "#"
    # MV2 rules
    R2A = "2A"
    R2B = "2B"
    R2B_PRIME = "2B'"
    R2C = "2C"
    R2D = "2D"
    R2D_PRIME = "2D'"
    R2E = "2E"
    R2E_PRIME = "2E'"
    R2E_CARET = "2E^"
    R2F = "2F"
    R2G = "2G"
    R2G_PRIME = "2G'"
    R2H = "2H"
    R2I = "2I"
    R2L = "2L"
    R2L_PRIME = "2L'"
    R2M = "2M"
    R2P = "2P"
    R2S = "2S"
    R2S_PRIME = "2S'"
    R2T = "2T"
    R2U = "2U"
    R2U_PRIME = "2U'"
    R2X = "2X"
    R2X_PRIME = "2X'"
    R2Z = "2Z"
    R2HASH = "2#"


VALID_RULE_CODES: dict[str, RuleId] = {r.value: r for r in RuleId}
BOARD_RULE_CODES: frozenset[RuleId] = frozenset(r for r in RuleId if r != RuleId.R)


class DialogKind(str, Enum):
    NONE = "NONE"
    RULES_START = "RULES_START"
    RULE_COMBO = "RULE_COMBO"
    FAILURE = "FAILURE"
    PERFECT_CLEAR = "PERFECT_CLEAR"


class GameStatus(str, Enum):
    PLAYING = "PLAYING"
    RULES_START = "RULES_START"
    RULE_COMBO = "RULE_COMBO"
    SOLVED = "SOLVED"
    PERFECT_CLEAR = "PERFECT_CLEAR"
    FAILURE = "FAILURE"


class MenuScreenKind(str, Enum):
    LEVEL_LIST = "LEVEL_LIST"
    GRID = "GRID"
    UNKNOWN = "UNKNOWN"


class MenuEntryStatus(str, Enum):
    ELIGIBLE = "ELIGIBLE"
    COMPLETED = "COMPLETED"
    LOCKED = "LOCKED"


class CellState(str, Enum):
    UNREVEALED = "UNREVEALED"
    FLAG = "FLAG"
    CLUE = "CLUE"
    HIDDEN_CLUE = "HIDDEN_CLUE"
    SECONDARY_UNDECIDED = "SECONDARY_UNDECIDED"
    SECONDARY_REJECTED = "SECONDARY_REJECTED"
    SECONDARY_LOCKED = "SECONDARY_LOCKED"
    UNKNOWN = "UNKNOWN"


class Action(str, Enum):
    REVEAL = "REVEAL"
    FLAG = "FLAG"
    SECONDARY_REJECT = "SECONDARY_REJECT"
    SECONDARY_LOCK = "SECONDARY_LOCK"


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    w: int
    h: int

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def offset(self, dx: int, dy: int) -> Rect:
        return Rect(self.x + dx, self.y + dy, self.w, self.h)


@dataclass(frozen=True)
class GridGeometry:
    rows: int
    cols: int
    x_lines: list[int]
    y_lines: list[int]

    def cell_rect(self, r: int, c: int) -> Rect:
        x0, x1 = self.x_lines[c], self.x_lines[c + 1]
        y0, y1 = self.y_lines[r], self.y_lines[r + 1]
        return Rect(x0, y0, x1 - x0, y1 - y0)

    def cell_center(self, r: int, c: int) -> tuple[int, int]:
        return self.cell_rect(r, c).center

    def offset(self, dx: int, dy: int) -> GridGeometry:
        return GridGeometry(
            rows=self.rows,
            cols=self.cols,
            x_lines=[x + dx for x in self.x_lines],
            y_lines=[y + dy for y in self.y_lines],
        )


@dataclass
class Cell:
    row: int
    col: int
    state: CellState
    clue_value: int | None = None
    raw_text: str = ""
    colored: bool = False
    dimmed: bool = False
    clue_pair: tuple[int, int] | None = None
    clue_pair_tokens: tuple[str, str] | None = None
    product_sq: int | None = None
    product_offset: int = 0
    product_tokens: tuple[str, str] | None = None
    clue_letter: str | None = None
    clue_options: tuple[str, ...] | None = None
    liar_marked: bool = False
    wall_lengths: tuple[int, ...] | None = None
    wall_tokens: tuple[str, ...] | None = None
    clue_dir: str | None = None
    cell_rule: RuleId | None = None
    cell_rules: tuple[RuleId, ...] = ()

    @property
    def effective_cell_rules(self) -> tuple[RuleId, ...]:
        if self.cell_rules:
            return self.cell_rules
        if self.cell_rule is not None:
            return (self.cell_rule,)
        return ()


@dataclass
class Board:
    rows: int
    cols: int
    cells: list[list[Cell]]
    geometry: GridGeometry | None = None
    is_checkerboard: bool = False
    cipher_row_offset: int | None = None

    def cell(self, r: int, c: int) -> Cell:
        return self.cells[r][c]

    def count_state(self, state: CellState) -> int:
        return sum(1 for row in self.cells for c in row if c.state == state)

    def to_ascii(self) -> str:
        grid_syms: list[list[str]] = []
        max_len = 0
        for r in range(self.rows):
            row_syms: list[str] = []
            for c in range(self.cols):
                cell = self.cells[r][c]
                if cell.state == CellState.UNREVEALED:
                    sym = "."
                elif cell.state == CellState.FLAG:
                    sym = "F"
                elif cell.state == CellState.HIDDEN_CLUE:
                    sym = "?"
                elif cell.state == CellState.SECONDARY_UNDECIDED:
                    sym = "."
                elif cell.state == CellState.SECONDARY_REJECTED:
                    sym = "X"
                elif cell.state == CellState.SECONDARY_LOCKED:
                    sym = "O"
                elif cell.state == CellState.CLUE:
                    if cell.wall_tokens is not None:
                        w_str = "/".join(cell.wall_tokens)
                        if cell.liar_marked:
                            base = f"{w_str}±"
                        elif cell.raw_text.endswith("?"):
                            base = f"{w_str}?"
                        else:
                            base = w_str
                    elif cell.wall_lengths is not None:
                        w_str = "/".join(str(x) for x in cell.wall_lengths)
                        if cell.liar_marked:
                            base = f"{w_str}±"
                        elif cell.raw_text.endswith("?"):
                            base = f"{w_str}?"
                        else:
                            base = w_str
                    elif cell.clue_dir == "V" and cell.clue_value is not None:
                        base = f"↕{cell.clue_value}"
                    elif cell.clue_dir == "H" and cell.clue_value is not None:
                        base = f"↔{cell.clue_value}"
                    elif cell.clue_pair_tokens is not None:
                        pair_str = "".join(cell.clue_pair_tokens)
                        if cell.liar_marked:
                            base = f"{pair_str}±"
                        elif cell.raw_text.endswith("?"):
                            base = f"{pair_str}?"
                        else:
                            base = pair_str
                    elif cell.product_tokens is not None:
                        a_tok, b_tok = cell.product_tokens
                        if b_tok == "1":
                            p_str = a_tok
                        elif a_tok == "1":
                            p_str = f"√{b_tok}"
                        else:
                            p_str = f"{a_tok}√{b_tok}"
                        if cell.liar_marked:
                            base = f"{p_str}±"
                        elif cell.raw_text.endswith("?"):
                            base = f"{p_str}?"
                        else:
                            base = p_str
                    elif cell.clue_pair is not None:
                        pair_str = f"{cell.clue_pair[0]}{cell.clue_pair[1]}"
                        if cell.liar_marked:
                            base = f"{pair_str}±"
                        elif cell.raw_text.endswith("?"):
                            base = f"{pair_str}?"
                        else:
                            base = pair_str
                    elif cell.clue_options is not None:
                        opt_str = "|".join(cell.clue_options)
                        if cell.liar_marked:
                            base = f"{opt_str}±"
                        elif cell.raw_text.endswith("?"):
                            base = f"{opt_str}?"
                        else:
                            base = opt_str
                    elif cell.liar_marked and cell.clue_value is not None:
                        base = f"{cell.clue_value}±"
                    elif cell.clue_letter:
                        if cell.liar_marked:
                            base = f"{cell.clue_letter}±"
                        elif cell.raw_text.endswith("?"):
                            base = f"{cell.clue_letter}?"
                        else:
                            base = cell.clue_letter
                    elif cell.clue_value is not None:
                        base = (
                            f"{cell.clue_value}?"
                            if cell.raw_text.endswith("?")
                            else str(cell.clue_value)
                        )
                    elif cell.raw_text:
                        base = cell.raw_text
                    else:
                        base = "C"
                    eff_rules = cell.effective_cell_rules
                    if eff_rules:
                        suffix = "".join(r.value for r in eff_rules)
                        if base.endswith(f"_{suffix}"):
                            sym = base
                        else:
                            sym = f"{base}_{suffix}"
                    else:
                        sym = base
                else:
                    sym = "*"
                if len(sym) > max_len:
                    max_len = len(sym)
                row_syms.append(sym)
            grid_syms.append(row_syms)
        col_w = 3 if max_len < 3 else max_len + 1
        return "\n".join("".join(f"{s:>{col_w}}" for s in row) for row in grid_syms)


@dataclass
class HudInfo:
    rules: list[RuleId] = field(default_factory=list)
    has_coloring: bool = False
    total_mines: int | None = None
    remaining_mines: int | None = None
    remaining_cells: int | None = None
    perfect_clears: int | None = None
    perfect_clears_target: int | None = None
    puzzle_id: str | None = None
    grid_spec: tuple[int, int] | None = None
    raw_lines: list[str] = field(default_factory=list)


@dataclass
class DialogInfo:
    kind: DialogKind = DialogKind.NONE
    header_text: str = ""
    modal_rect: Rect | None = None
    buttons: dict[str, Rect] = field(default_factory=dict)
    close_button: Rect | None = None


@dataclass
class GameState:
    status: GameStatus
    dialog: DialogInfo
    hud: HudInfo
    board: Board | None = None
    secondary_board: Board | None = None
    tertiary_board: Board | None = None
    next_button: Rect | None = None
    finish_button: Rect | None = None
    image_size: tuple[int, int] = (0, 0)
    canvas_offset: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Move:
    row: int
    col: int
    action: Action
    board_target: str = "primary"
    reason: str = ""


@dataclass(frozen=True)
class MenuEntry:
    rect: Rect
    status: MenuEntryStatus
    norm_center: tuple[float, float]
    norm_size: tuple[float, float]
    grid_pos: tuple[int, int] | None = None
    bright_border: bool = True
    fingerprint: tuple[int, ...] = ()
    selected: bool = False
    is_hashtag: bool = False
    is_grid_nav: bool = False
    has_optional_levels: bool = False
    is_double_bang_nav: bool = False
    solve_to_target: int | None = None


@dataclass
class MenuState:
    kind: MenuScreenKind
    entries: list[MenuEntry] = field(default_factory=list)
    grid_shape: tuple[int, int] | None = None
    image_size: tuple[int, int] = (0, 0)
    canvas_offset: tuple[int, int] = (0, 0)
    nav_sections: list[MenuEntry] = field(default_factory=list)
