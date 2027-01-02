"""Mocked and real-screenshot integration tests for SolverController.run_autocomplete."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from PIL import Image

from mv_solver.cli import build_parser
from mv_solver.controller import SolverController
from mv_solver.models import (
    Board,
    Cell,
    CellState,
    DialogInfo,
    DialogKind,
    GameState,
    GameStatus,
    GridGeometry,
    HudInfo,
    MenuEntry,
    MenuEntryStatus,
    MenuScreenKind,
    MenuState,
    Rect,
    RuleId,
)
from mv_solver.vision.menu import detect_exit_button, detect_menu
from mv_solver.vision.reader import ScreenReader

UX = Path(__file__).resolve().parent.parent / "ux"
RULES2 = Path(__file__).resolve().parent.parent / "rules2"

_SIMPLE_MINES = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
_SIMPLE_INIT_REV = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}


def _hit(rect: Rect, x: int, y: int) -> bool:
    return rect.x <= x <= rect.x + rect.w and rect.y <= y <= rect.y + rect.h


@dataclass
class _SectionSpec:
    entry: MenuEntry
    behavior: str  # "pass", "pass_no_yellow", "fail", "stuck", "unopenable"
    initial_clears: int = 9
    unlocks: list[str] | None = None


class _FakeAutocompleteBackend:
    START_RECT = Rect(620, 620, 120, 40)
    NEXT_RECT = Rect(350, 620, 120, 40)
    BACK_RECT = Rect(620, 620, 120, 40)
    RESTART_RECT = Rect(480, 620, 120, 40)
    EXIT_X_RECT = Rect(740, 20, 40, 40)
    MODAL_RECT = Rect(100, 100, 600, 500)

    def __init__(
        self,
        menu_kind: MenuScreenKind,
        sections: dict[str, _SectionSpec],
        initially_locked: set[str] | None = None,
        abort_on_click: int | None = None,
        nav_sections: list[MenuEntry] | None = None,
    ) -> None:
        self.menu_kind = menu_kind
        self.sections = sections
        self.locked = set(initially_locked or ())
        self.completed: set[str] = set()
        self.abort_on_click = abort_on_click
        self.nav_sections = list(nav_sections or ())
        self.screen = "menu"  # menu | rules | board | perfect | failure
        self.active_id: str | None = None
        self.revealed: set[tuple[int, int]] = set()
        self.flagged: set[tuple[int, int]] = set()
        self.perfect_clears = 0
        self.clicks: list[tuple[int, int, str]] = []
        self.selected_ids: list[str] = []
        self.restart_clicks = 0
        self.back_clicks = 0
        self.exit_x_clicks = 0
        self.start_clicks = 0
        self.frame_seq = 0
        self.geom = GridGeometry(5, 5, [100 + c * 100 for c in range(6)], [100 + r * 100 for r in range(6)])

    def capture(self) -> Image.Image:
        self.frame_seq += 1
        key = hash((
            self.screen,
            self.active_id,
            frozenset(self.revealed),
            frozenset(self.flagged),
            self.perfect_clears,
            frozenset(self.completed),
            frozenset(self.locked),
        )) & 0xFFFFFF
        return Image.new("RGB", (800, 700), (key & 0xFF, (key >> 8) & 0xFF, (key >> 16) & 0xFF))

    def menu_state(self) -> MenuState:
        if self.screen != "menu":
            return MenuState(kind=MenuScreenKind.UNKNOWN, image_size=(800, 700))
        entries: list[MenuEntry] = []
        for sid, spec in self.sections.items():
            base = spec.entry
            if sid in self.completed:
                status = MenuEntryStatus.COMPLETED
            elif sid in self.locked:
                status = MenuEntryStatus.LOCKED
            else:
                status = base.status
            entries.append(
                MenuEntry(
                    rect=base.rect,
                    status=status,
                    norm_center=base.norm_center,
                    norm_size=base.norm_size,
                    grid_pos=base.grid_pos,
                    bright_border=base.bright_border,
                    is_hashtag=base.is_hashtag,
                    is_grid_nav=base.is_grid_nav,
                    has_optional_levels=base.has_optional_levels,
                    is_double_bang_nav=base.is_double_bang_nav,
                    solve_to_target=base.solve_to_target,
                )
            )
        return MenuState(
            kind=self.menu_kind,
            entries=entries,
            grid_shape=(5, 5) if self.menu_kind == MenuScreenKind.GRID else None,
            image_size=(800, 700),
            nav_sections=list(self.nav_sections),
        )

    def game_state(self) -> GameState:
        if self.screen == "rules":
            return GameState(
                status=GameStatus.RULES_START,
                dialog=DialogInfo(
                    kind=DialogKind.RULES_START,
                    header_text="Rules",
                    modal_rect=self.MODAL_RECT,
                    buttons={"Start": self.START_RECT},
                ),
                hud=HudInfo(),
            )
        if self.screen == "failure":
            return GameState(
                status=GameStatus.FAILURE,
                dialog=DialogInfo(
                    kind=DialogKind.FAILURE,
                    header_text="You clicked a mine!",
                    modal_rect=self.MODAL_RECT,
                    buttons={"Restart": self.RESTART_RECT},
                ),
                hud=HudInfo(rules=[RuleId.R2G], total_mines=len(_SIMPLE_MINES), perfect_clears=self.perfect_clears, perfect_clears_target=10),
            )
        if self.screen == "perfect":
            return GameState(
                status=GameStatus.PERFECT_CLEAR,
                dialog=DialogInfo(
                    kind=DialogKind.PERFECT_CLEAR,
                    header_text="Perfect clear!",
                    modal_rect=self.MODAL_RECT,
                    buttons={
                        "Next Level": self.NEXT_RECT,
                        "Restart": self.RESTART_RECT,
                        "Back": self.BACK_RECT,
                    },
                ),
                hud=HudInfo(
                    rules=[RuleId.R2G],
                    total_mines=len(_SIMPLE_MINES),
                    remaining_mines=0,
                    remaining_cells=0,
                    perfect_clears=self.perfect_clears,
                    perfect_clears_target=10,
                ),
            )
        if self.screen == "board":
            assert self.active_id is not None
            spec = self.sections[self.active_id]
            if spec.behavior == "stuck":
                # Completely blank unrevealed board -> no forced moves
                cells = [[Cell(r, c, CellState.UNREVEALED) for c in range(5)] for r in range(5)]
                return GameState(
                    status=GameStatus.PLAYING,
                    dialog=DialogInfo(),
                    hud=HudInfo(
                        rules=[RuleId.V],
                        total_mines=8,
                        remaining_mines=8,
                        remaining_cells=25,
                        perfect_clears=self.perfect_clears,
                        perfect_clears_target=10,
                    ),
                    board=Board(5, 5, cells, geometry=self.geom),
                )
            cells = []
            for r in range(5):
                row = []
                for c in range(5):
                    if (r, c) in self.flagged:
                        row.append(Cell(r, c, CellState.FLAG))
                    elif (r, c) in self.revealed:
                        cnt = sum(
                            1
                            for dr in (-1, 0, 1)
                            for dc in (-1, 0, 1)
                            if (dr or dc) and (r + dr, c + dc) in _SIMPLE_MINES
                        )
                        row.append(Cell(r, c, CellState.CLUE, clue_value=cnt))
                    else:
                        row.append(Cell(r, c, CellState.UNREVEALED))
                cells.append(row)
            return GameState(
                status=GameStatus.PLAYING,
                dialog=DialogInfo(),
                hud=HudInfo(
                    rules=[RuleId.R2G],
                    total_mines=len(_SIMPLE_MINES),
                    remaining_mines=len(_SIMPLE_MINES) - len(self.flagged),
                    remaining_cells=25 - len(self.revealed) - len(self.flagged),
                    perfect_clears=self.perfect_clears,
                    perfect_clears_target=10,
                ),
                board=Board(5, 5, cells, geometry=self.geom),
            )
        return GameState(status=GameStatus.PLAYING, dialog=DialogInfo(), hud=HudInfo())

    def click(self, x: int, y: int, button: str) -> None:
        self.clicks.append((x, y, button))
        if self.screen == "menu":
            for sid, spec in self.sections.items():
                if sid in self.locked or sid in self.completed or spec.entry.status != MenuEntryStatus.ELIGIBLE:
                    continue
                if button == "left" and _hit(spec.entry.rect, x, y):
                    self.selected_ids.append(sid)
                    if spec.behavior == "unopenable":
                        return
                    self.active_id = sid
                    self.perfect_clears = spec.initial_clears
                    self.revealed = set(_SIMPLE_INIT_REV)
                    self.flagged = set()
                    self.screen = "rules"
                    return
            return
        if self.screen == "rules":
            if button == "left" and _hit(self.START_RECT, x, y):
                self.start_clicks += 1
                assert self.active_id is not None
                if self.sections[self.active_id].behavior == "fail":
                    self.screen = "failure"
                else:
                    self.screen = "board"
            return
        if self.screen == "failure":
            if button == "left" and _hit(self.RESTART_RECT, x, y):
                self.restart_clicks += 1
                self.screen = "board"
            return
        if self.screen == "perfect":
            if button == "left" and _hit(self.BACK_RECT, x, y):
                self.back_clicks += 1
                self.screen = "menu"
                self.active_id = None
            elif button == "left" and _hit(self.NEXT_RECT, x, y):
                self.revealed = set(_SIMPLE_INIT_REV)
                self.flagged = set()
                self.screen = "board"
            return
        if self.screen == "board":
            if button == "left" and _hit(self.EXIT_X_RECT, x, y):
                self.exit_x_clicks += 1
                self.screen = "menu"
                self.active_id = None
                return
            c = (x - 100) // 100
            r = (y - 100) // 100
            if 0 <= r < 5 and 0 <= c < 5:
                if button == "left":
                    if (r, c) in _SIMPLE_MINES:
                        self.screen = "failure"
                    else:
                        self.revealed.add((r, c))
                elif button == "right":
                    self.flagged.add((r, c))
                if len(self.revealed) + len(self.flagged) == 25:
                    self.perfect_clears += 1
                    self.screen = "perfect"
                    assert self.active_id is not None
                    spec = self.sections[self.active_id]
                    if spec.behavior == "pass":
                        self.completed.add(self.active_id)
                        for u in spec.unlocks or []:
                            self.locked.discard(u)

    def should_abort(self) -> bool:
        return self.abort_on_click is not None and len(self.clicks) >= self.abort_on_click


class _FakeMenuController:
    @staticmethod
    def make(backend: _FakeAutocompleteBackend) -> SolverController:
        class _R:
            def read(self, _im: Image.Image) -> GameState:
                return backend.game_state()

        return SolverController(
            backend=backend,
            reader=_R(),  # type: ignore[arg-type]
            menu_reader=lambda _im: backend.menu_state(),
            exit_button_detector=lambda _im: backend.EXIT_X_RECT,
        )


def _ll_entry(idx: int, status: MenuEntryStatus = MenuEntryStatus.ELIGIBLE) -> MenuEntry:
    x = 150 + idx * 80
    return MenuEntry(
        rect=Rect(x, 200, 50, 50),
        status=status,
        norm_center=((x + 25) / 800.0, 225 / 700.0),
        norm_size=(50 / 800.0, 50 / 700.0),
    )


def _grid_entry(
    r: int,
    c: int,
    status: MenuEntryStatus = MenuEntryStatus.ELIGIBLE,
    *,
    is_hashtag: bool = False,
    bright_border: bool = True,
    solve_to_target: int | None = None,
) -> MenuEntry:
    x = 100 + c * 60
    y = 100 + r * 60
    return MenuEntry(
        rect=Rect(x, y, 50, 50),
        status=status,
        norm_center=((x + 25) / 800.0, (y + 25) / 700.0),
        norm_size=(50 / 800.0, 50 / 700.0),
        grid_pos=(r, c),
        bright_border=bright_border,
        is_hashtag=is_hashtag,
        solve_to_target=solve_to_target,
    )


class TestAutocompleteMock(unittest.TestCase):
    def test_cli_parser_autocomplete_mutual_exclusion(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["solve", "--autocomplete"])
        self.assertTrue(args.autocomplete)
        self.assertIsNone(args.solve_count)
        self.assertIsNone(args.solve_to)

        for argv in [
            ["solve", "--autocomplete", "--solve-count", "3"],
            ["solve", "--autocomplete", "--solve-to", "10"],
        ]:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(argv)

    def test_unknown_screen_and_dry_run_make_zero_clicks(self) -> None:
        backend = _FakeAutocompleteBackend(MenuScreenKind.UNKNOWN, {})
        ctrl = _FakeMenuController.make(backend)
        res_err = ctrl.run_autocomplete(menu_transition_delay=0.0)
        self.assertEqual(res_err.outcome, "ERROR")
        self.assertEqual(len(backend.clicks), 0)

        for kind, entry in [
            (MenuScreenKind.LEVEL_LIST, _ll_entry(0)),
            (MenuScreenKind.GRID, _grid_entry(1, 1)),
        ]:
            with self.subTest(kind=kind):
                b = _FakeAutocompleteBackend(kind, {"s0": _SectionSpec(entry, "pass")})
                c = _FakeMenuController.make(b)
                res_dry = c.run_autocomplete(dry_run=True, menu_transition_delay=0.0)
                self.assertEqual(res_dry.outcome, "DRY_RUN")
                self.assertEqual(len(b.clicks), 0)

    def test_level_list_autocomplete_full_workflow(self) -> None:
        sections = {
            "yellow": _SectionSpec(_ll_entry(0, MenuEntryStatus.COMPLETED), "pass"),
            "pass_unlocks": _SectionSpec(_ll_entry(1), "pass", initial_clears=9, unlocks=["newly_unlocked"]),
            "fail_sec": _SectionSpec(_ll_entry(2), "fail", initial_clears=3),
            "no_yellow": _SectionSpec(_ll_entry(3), "pass_no_yellow", initial_clears=9),
            "stuck_sec": _SectionSpec(_ll_entry(4), "stuck", initial_clears=2),
            "newly_unlocked": _SectionSpec(_ll_entry(5), "pass", initial_clears=9),
        }
        backend = _FakeAutocompleteBackend(
            MenuScreenKind.LEVEL_LIST,
            sections,
            initially_locked={"newly_unlocked"},
        )
        ctrl = _FakeMenuController.make(backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )

        self.assertEqual(res.outcome, "AUTOCOMPLETE_DONE")
        # Every eligible section (including newly_unlocked) attempted exactly once; yellow skipped
        self.assertEqual(
            backend.selected_ids,
            ["pass_unlocks", "fail_sec", "no_yellow", "stuck_sec", "newly_unlocked"],
        )
        self.assertEqual(res.sections_attempted, 5)
        self.assertEqual(res.sections_completed, 3)  # pass_unlocks, no_yellow, newly_unlocked
        self.assertEqual(res.sections_failed, 2)  # fail_sec, stuck_sec
        self.assertEqual(backend.back_clicks, 3)
        self.assertEqual(backend.restart_clicks, 1)  # fail_sec clicked Restart before X
        self.assertEqual(backend.exit_x_clicks, 2)  # fail_sec and stuck_sec clicked X
        self.assertEqual(backend.start_clicks, 5)

    def test_grid_autocomplete_skips_completed_and_locked_and_no_retry_on_fail(self) -> None:
        sections = {
            "done": _SectionSpec(_grid_entry(1, 1, MenuEntryStatus.COMPLETED), "pass"),
            "locked": _SectionSpec(_grid_entry(1, 2), "pass"),
            "ok1": _SectionSpec(_grid_entry(1, 3), "pass", initial_clears=0),
            "fail1": _SectionSpec(_grid_entry(2, 1), "fail", initial_clears=0),
            "ok2": _SectionSpec(_grid_entry(2, 2), "pass", initial_clears=0),
        }
        backend = _FakeAutocompleteBackend(
            MenuScreenKind.GRID,
            sections,
            initially_locked={"locked"},
        )
        ctrl = _FakeMenuController.make(backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )

        self.assertEqual(res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(backend.selected_ids, ["ok1", "fail1", "ok2"])
        self.assertEqual(res.sections_attempted, 3)
        self.assertEqual(res.sections_completed, 2)
        self.assertEqual(res.sections_failed, 1)
        self.assertEqual(backend.back_clicks, 2)
        self.assertEqual(backend.restart_clicks, 1)
        self.assertEqual(backend.exit_x_clicks, 1)

    def test_grid_autocomplete_solves_primary_then_hashtag_columns(self) -> None:
        sections = {
            "p_bright": _SectionSpec(
                _grid_entry(1, 1, bright_border=True),
                "pass",
                initial_clears=0,
                unlocks=["h_unlocked"],
            ),
            "p_dim": _SectionSpec(_grid_entry(2, 1, bright_border=False), "pass", initial_clears=0),
            "h_bright": _SectionSpec(
                _grid_entry(1, 12, is_hashtag=True, bright_border=True),
                "pass",
                initial_clears=0,
            ),
            "h_unlocked": _SectionSpec(
                _grid_entry(2, 12, is_hashtag=True, bright_border=False),
                "pass",
                initial_clears=0,
            ),
            "h_prime": _SectionSpec(
                _grid_entry(1, 13, is_hashtag=True, bright_border=False),
                "pass",
                initial_clears=0,
            ),
        }
        backend = _FakeAutocompleteBackend(
            MenuScreenKind.GRID,
            sections,
            initially_locked={"h_unlocked"},
        )
        ctrl = _FakeMenuController.make(backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )

        self.assertEqual(res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(
            backend.selected_ids,
            ["p_bright", "p_dim", "h_bright", "h_unlocked", "h_prime"],
        )
        self.assertEqual(res.sections_attempted, 5)
        self.assertEqual(res.sections_completed, 5)
        self.assertEqual(res.sections_failed, 0)

    def test_grid_autocomplete_solves_solve_to_target_entries_to_10(self) -> None:
        sections = {
            "regular": _SectionSpec(
                _grid_entry(1, 1, bright_border=True),
                "pass",
                initial_clears=0,
            ),
            "hash_need3": _SectionSpec(
                _grid_entry(7, 0, is_hashtag=True, bright_border=True, solve_to_target=10),
                "pass",
                initial_clears=7,
            ),
            "hash_done": _SectionSpec(
                _grid_entry(8, 0, is_hashtag=True, bright_border=True, solve_to_target=10),
                "pass",
                initial_clears=10,
            ),
        }
        backend = _FakeAutocompleteBackend(MenuScreenKind.GRID, sections)
        ctrl = _FakeMenuController.make(backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
                level_list_target=4,
            )

        self.assertEqual(res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(backend.selected_ids, ["regular", "hash_need3", "hash_done"])
        self.assertEqual(res.sections_attempted, 3)
        self.assertEqual(res.sections_completed, 3)
        self.assertEqual(res.sections_failed, 0)
        # regular: 1 clear (solve_count=1); hash_need3: 3 clears (7 -> 8 -> 9 -> 10); hash_done: 0 clears (already at 10)
        self.assertEqual(res.puzzles_cleared, 4)
        self.assertEqual(backend.back_clicks, 2)
        self.assertEqual(backend.exit_x_clicks, 1)

    def test_double_bang_page_autocomplete_solves_once_while_other_level_lists_solve_to_10(self) -> None:
        def _nav(y: int, *, selected: bool = False, is_double_bang: bool = False) -> MenuEntry:
            r = Rect(700, y, 50, 50)
            cx, cy = r.center
            return MenuEntry(
                rect=r,
                status=MenuEntryStatus.ELIGIBLE,
                norm_center=(cx / 800.0, cy / 700.0),
                norm_size=(50 / 800.0, 50 / 700.0),
                selected=selected,
                is_double_bang_nav=is_double_bang,
            )

        # Selected "!!" page -> 1 solve per square (even starting from 0 clears with level_list_target=10)
        db_sections = {
            "sq1": _SectionSpec(_ll_entry(0), "pass", initial_clears=0),
            "sq2": _SectionSpec(_ll_entry(1), "pass", initial_clears=0),
        }
        db_nav = [
            _nav(100, selected=False, is_double_bang=False),  # "!"
            _nav(160, selected=True, is_double_bang=True),    # "!!"
        ]
        db_backend = _FakeAutocompleteBackend(
            MenuScreenKind.LEVEL_LIST, db_sections, nav_sections=db_nav
        )
        db_ctrl = _FakeMenuController.make(db_backend)
        with mock.patch.object(db_ctrl, "_sleep_abortable", return_value=False):
            db_res = db_ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
                level_list_target=10,
            )
        self.assertEqual(db_res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(db_backend.selected_ids, ["sq1", "sq2"])
        self.assertEqual(db_res.sections_completed, 2)
        self.assertEqual(db_res.puzzles_cleared, 2)  # 1 clear per square, NOT 10

        # Selected "!" page (with "!!" unselected in sidebar) -> still solves to 10
        bang_sections = {
            "sq1": _SectionSpec(_ll_entry(0), "pass", initial_clears=7),
            "sq2": _SectionSpec(_ll_entry(1), "pass", initial_clears=8),
        }
        bang_nav = [
            _nav(100, selected=True, is_double_bang=False),   # "!"
            _nav(160, selected=False, is_double_bang=True),   # "!!"
        ]
        bang_backend = _FakeAutocompleteBackend(
            MenuScreenKind.LEVEL_LIST, bang_sections, nav_sections=bang_nav
        )
        bang_ctrl = _FakeMenuController.make(bang_backend)
        with mock.patch.object(bang_ctrl, "_sleep_abortable", return_value=False):
            bang_res = bang_ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
                level_list_target=10,
            )
        self.assertEqual(bang_res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(bang_backend.selected_ids, ["sq1", "sq2"])
        self.assertEqual(bang_res.sections_completed, 2)
        self.assertEqual(bang_res.puzzles_cleared, 5)  # (10 - 7) + (10 - 8) = 5 clears

    def test_esc_abort_stops_cleanly(self) -> None:
        sections = {
            "s1": _SectionSpec(_ll_entry(0), "pass"),
            "s2": _SectionSpec(_ll_entry(1), "pass"),
        }
        backend = _FakeAutocompleteBackend(MenuScreenKind.LEVEL_LIST, sections, abort_on_click=1)
        ctrl = _FakeMenuController.make(backend)
        res = ctrl.run_autocomplete(
            mode="batch",
            click_delay=0.0,
            menu_transition_delay=0.0,
            rules_start_delay=0.0,
            next_level_delay=0.0,
        )
        self.assertEqual(res.outcome, "ABORTED")

    def test_real_screenshot_level_list_exit_flow(self) -> None:
        ll_unsolved = Image.open(UX / "level-list-unsolved.png").convert("RGB")
        ll_full = Image.open(UX / "level-list-full.png").convert("RGB")
        rules_im = Image.open(UX / "rules-start-dialog.png").convert("RGB")
        fail_im = Image.open(UX / "failure.png").convert("RGB")
        board_im = Image.open(RULES2 / "2g-board.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")

        reader = ScreenReader()
        first_elig = next(
            e for e in detect_menu(ll_unsolved).entries if e.status == MenuEntryStatus.ELIGIBLE
        )
        start_btn = reader.read(rules_im).dialog.buttons["Start"]
        restart_btn = reader.read(fail_im).dialog.buttons["Restart"]
        exit_btn = detect_exit_button(board_im)
        pc_back_btn = reader.read(pc_im).dialog.buttons["Back"]
        assert exit_btn is not None

        class _RealScreenshotBackend:
            def __init__(self) -> None:
                # menu -> rules -> failure -> board -> (X) -> menu_full
                self.phase = "menu"
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return {
                    "menu": ll_unsolved,
                    "rules": rules_im,
                    "failure": fail_im,
                    "board": board_im,
                    "menu_full": ll_full,
                    "perfect": pc_im,
                }[self.phase]

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                if self.phase == "menu" and _hit(first_elig.rect, x, y):
                    self.phase = "rules"
                elif self.phase == "rules" and _hit(start_btn, x, y):
                    self.phase = "failure"
                elif self.phase == "failure" and _hit(restart_btn, x, y):
                    self.phase = "board"
                elif self.phase == "board" and _hit(exit_btn, x, y):
                    self.phase = "menu_full"
                elif self.phase == "perfect" and _hit(pc_back_btn, x, y):
                    self.phase = "menu_full"

            def should_abort(self) -> bool:
                return False

        backend = _RealScreenshotBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )

        self.assertEqual(res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(backend.phase, "menu_full")
        self.assertEqual(res.sections_attempted, 1)
        self.assertEqual(res.sections_failed, 1)
        # Clicked: menu item -> Start -> Restart -> top-right X
        self.assertEqual(len(backend.clicks), 4)


@dataclass
class _NavSectionSpec:
    nav_id: str
    nav_rect: Rect
    menu_kind: MenuScreenKind
    sub_sections: dict[str, _SectionSpec]
    initial_status: MenuEntryStatus = MenuEntryStatus.ELIGIBLE
    initially_locked_subs: set[str] | None = None
    unlocks_nav: list[str] | None = None
    unswitchable: bool = False
    is_grid_nav: bool = False
    is_double_bang_nav: bool = False


class _FakeFullautoBackend:
    """Multi-section menu backend simulating right-hand section navigation + inner puzzle solving."""

    def __init__(
        self,
        nav_specs: list[_NavSectionSpec],
        initial_nav_id: str,
        abort_on_click: int | None = None,
    ) -> None:
        self.nav_specs = {s.nav_id: s for s in nav_specs}
        self.nav_order = [s.nav_id for s in nav_specs]
        self.nav_status: dict[str, MenuEntryStatus] = {s.nav_id: s.initial_status for s in nav_specs}
        self.sub_backends: dict[str, _FakeAutocompleteBackend] = {
            s.nav_id: _FakeAutocompleteBackend(
                s.menu_kind,
                s.sub_sections,
                initially_locked=s.initially_locked_subs,
            )
            for s in nav_specs
        }
        self.current_nav_id = initial_nav_id
        self.abort_on_click = abort_on_click
        self.clicks: list[tuple[int, int, str]] = []
        self.nav_clicks: list[str] = []
        self.entered_nav_ids: list[str] = [initial_nav_id]

    @property
    def _curr(self) -> _FakeAutocompleteBackend:
        return self.sub_backends[self.current_nav_id]

    def _sync_nav_completion(self) -> None:
        spec = self.nav_specs[self.current_nav_id]
        sub = self._curr
        if spec.sub_sections and all(
            sid in sub.completed or s.entry.status == MenuEntryStatus.COMPLETED
            for sid, s in spec.sub_sections.items()
        ):
            self.nav_status[self.current_nav_id] = MenuEntryStatus.COMPLETED
            for unlock_id in spec.unlocks_nav or []:
                if self.nav_status.get(unlock_id) == MenuEntryStatus.LOCKED:
                    self.nav_status[unlock_id] = MenuEntryStatus.ELIGIBLE

    def capture(self) -> Image.Image:
        return self._curr.capture()

    def menu_state(self) -> MenuState:
        base = self._curr.menu_state()
        if base.kind == MenuScreenKind.UNKNOWN:
            return base
        self._sync_nav_completion()
        nav_entries: list[MenuEntry] = []
        for nid in self.nav_order:
            spec = self.nav_specs[nid]
            r = spec.nav_rect
            cx, cy = r.center
            nav_entries.append(
                MenuEntry(
                    rect=r,
                    status=self.nav_status[nid],
                    norm_center=(cx / 800.0, cy / 700.0),
                    norm_size=(r.w / 800.0, r.h / 700.0),
                    selected=(nid == self.current_nav_id),
                    is_grid_nav=spec.is_grid_nav,
                    is_double_bang_nav=spec.is_double_bang_nav,
                )
            )
        base.nav_sections = nav_entries
        return base

    def game_state(self) -> GameState:
        return self._curr.game_state()

    def click(self, x: int, y: int, button: str) -> None:
        self.clicks.append((x, y, button))
        if self._curr.screen == "menu" and button == "left":
            for nid in self.nav_order:
                spec = self.nav_specs[nid]
                if _hit(spec.nav_rect, x, y):
                    self.nav_clicks.append(nid)
                    if self.nav_status[nid] == MenuEntryStatus.LOCKED or spec.unswitchable:
                        return
                    self.current_nav_id = nid
                    self.entered_nav_ids.append(nid)
                    return
        self._curr.click(x, y, button)
        self._sync_nav_completion()

    def should_abort(self) -> bool:
        return self.abort_on_click is not None and len(self.clicks) >= self.abort_on_click


def _make_fullauto_controller(backend: _FakeFullautoBackend) -> SolverController:
    class _R:
        def read(self, _im: Image.Image) -> GameState:
            return backend.game_state()

    return SolverController(
        backend=backend,  # type: ignore[arg-type]
        reader=_R(),  # type: ignore[arg-type]
        menu_reader=lambda _im: backend.menu_state(),
        exit_button_detector=lambda _im: _FakeAutocompleteBackend.EXIT_X_RECT,
    )


class TestFullautoMock(unittest.TestCase):
    def test_cli_parser_fullauto_mutual_exclusion(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["solve", "--fullauto"])
        self.assertTrue(args.fullauto)
        self.assertFalse(args.autocomplete)
        self.assertIsNone(args.solve_count)
        self.assertIsNone(args.solve_to)

        for argv in [
            ["solve", "--fullauto", "--autocomplete"],
            ["solve", "--fullauto", "--solve-count", "3"],
            ["solve", "--fullauto", "--solve-to", "10"],
        ]:
            with self.subTest(argv=argv), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parser.parse_args(argv)

    def test_fullauto_unknown_screen_and_dry_run_make_zero_clicks(self) -> None:
        backend_unknown = _FakeAutocompleteBackend(MenuScreenKind.UNKNOWN, {})
        ctrl_unknown = _FakeMenuController.make(backend_unknown)
        res_err = ctrl_unknown.run_fullauto(menu_transition_delay=0.0)
        self.assertEqual(res_err.outcome, "ERROR")
        self.assertEqual(len(backend_unknown.clicks), 0)

        for kind, entry in [
            (MenuScreenKind.LEVEL_LIST, _ll_entry(0)),
            (MenuScreenKind.GRID, _grid_entry(1, 1)),
        ]:
            with self.subTest(kind=kind):
                b = _FakeFullautoBackend(
                    [
                        _NavSectionSpec("n0", Rect(680, 100, 40, 40), kind, {"s0": _SectionSpec(entry, "pass")}),
                        _NavSectionSpec("n1", Rect(680, 150, 40, 40), MenuScreenKind.GRID, {}),
                    ],
                    initial_nav_id="n0",
                )
                c = _make_fullauto_controller(b)
                res_dry = c.run_fullauto(dry_run=True, menu_transition_delay=0.0)
                self.assertEqual(res_dry.outcome, "DRY_RUN")
                self.assertIn("2 unsolved navigation section(s)", res_dry.message)
                self.assertEqual(len(b.clicks), 0)

    def test_fullauto_multi_section_workflow(self) -> None:
        nav_specs = [
            # Already completed starting section (0 eligible items) -> immediately navigates on
            _NavSectionSpec(
                nav_id="nav0_done",
                nav_rect=Rect(680, 100, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={"y0": _SectionSpec(_ll_entry(0, MenuEntryStatus.COMPLETED), "pass")},
                initial_status=MenuEntryStatus.COMPLETED,
            ),
            # Unsolved LEVEL_LIST with 1 pass + 1 fail -> remains ELIGIBLE after finishing, must not re-enter
            _NavSectionSpec(
                nav_id="nav1_ll_mixed",
                nav_rect=Rect(680, 150, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={
                    "ll_ok": _SectionSpec(_ll_entry(0), "pass", initial_clears=9),
                    "ll_fail": _SectionSpec(_ll_entry(1), "fail", initial_clears=2),
                },
                initial_status=MenuEntryStatus.ELIGIBLE,
            ),
            # Yellow completed section -> must be skipped
            _NavSectionSpec(
                nav_id="nav2_yellow",
                nav_rect=Rect(725, 150, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={"ll_skip": _SectionSpec(_ll_entry(0), "pass")},
                initial_status=MenuEntryStatus.COMPLETED,
            ),
            # Unsolved GRID section -> tests LEVEL_LIST -> GRID switch and unlocks nav5_unlocked
            _NavSectionSpec(
                nav_id="nav3_grid",
                nav_rect=Rect(680, 200, 40, 40),
                menu_kind=MenuScreenKind.GRID,
                sub_sections={
                    "g_ok": _SectionSpec(_grid_entry(1, 1), "pass", initial_clears=0),
                },
                initial_status=MenuEntryStatus.ELIGIBLE,
                unlocks_nav=["nav5_unlocked"],
            ),
            # Unswitchable nav icon -> clicked once, skipped cleanly
            _NavSectionSpec(
                nav_id="nav4_unswitchable",
                nav_rect=Rect(725, 200, 40, 40),
                menu_kind=MenuScreenKind.GRID,
                sub_sections={"g_bad": _SectionSpec(_grid_entry(1, 1), "pass")},
                initial_status=MenuEntryStatus.ELIGIBLE,
                unswitchable=True,
            ),
            # Initially locked -> unlocked by completing nav3_grid, then navigated to and solved
            _NavSectionSpec(
                nav_id="nav5_unlocked",
                nav_rect=Rect(680, 250, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={
                    "ll_u": _SectionSpec(_ll_entry(0), "pass", initial_clears=9),
                },
                initial_status=MenuEntryStatus.LOCKED,
            ),
            # Permanently locked -> must never be clicked
            _NavSectionSpec(
                nav_id="nav6_locked",
                nav_rect=Rect(725, 250, 40, 40),
                menu_kind=MenuScreenKind.GRID,
                sub_sections={},
                initial_status=MenuEntryStatus.LOCKED,
            ),
        ]
        backend = _FakeFullautoBackend(nav_specs, initial_nav_id="nav0_done")
        ctrl = _make_fullauto_controller(backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_fullauto(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )

        self.assertEqual(res.outcome, "FULLAUTO_DONE")
        self.assertEqual(
            backend.entered_nav_ids,
            ["nav0_done", "nav1_ll_mixed", "nav3_grid", "nav5_unlocked"],
        )
        self.assertEqual(
            backend.nav_clicks,
            ["nav1_ll_mixed", "nav3_grid", "nav5_unlocked", "nav4_unswitchable"],
        )
        self.assertNotIn("nav2_yellow", backend.nav_clicks)
        self.assertNotIn("nav6_locked", backend.nav_clicks)
        self.assertEqual(res.nav_sections_visited, 4)
        self.assertEqual(res.sections_attempted, 4)  # ll_ok, ll_fail, g_ok, ll_u
        self.assertEqual(res.sections_completed, 3)  # ll_ok, g_ok, ll_u
        self.assertEqual(res.sections_failed, 1)  # ll_fail
        self.assertEqual(res.puzzles_cleared, 3)

    def test_fullauto_verifies_completed_grid_sections_after_all_pages_yellow(self) -> None:
        nav_specs = [
            # Non-grid completed starting page -> skipped on re-check
            _NavSectionSpec(
                nav_id="nav_ll_done",
                nav_rect=Rect(680, 100, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={"ll0": _SectionSpec(_ll_entry(0, MenuEntryStatus.COMPLETED), "pass")},
                initial_status=MenuEntryStatus.COMPLETED,
                is_grid_nav=False,
            ),
            # Completed non-grid nav section -> must NOT be visited in verification pass
            _NavSectionSpec(
                nav_id="nav_non_grid_yellow",
                nav_rect=Rect(725, 100, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={"ll1": _SectionSpec(_ll_entry(0), "pass")},
                initial_status=MenuEntryStatus.COMPLETED,
                is_grid_nav=False,
            ),
            # Unsolved grid section -> visited in Phase 1, must NOT be re-visited in Phase 2
            _NavSectionSpec(
                nav_id="nav_grid_elig",
                nav_rect=Rect(680, 150, 40, 40),
                menu_kind=MenuScreenKind.GRID,
                sub_sections={
                    "ge_p": _SectionSpec(_grid_entry(1, 1), "pass", initial_clears=0),
                    "ge_h": _SectionSpec(_grid_entry(1, 12, is_hashtag=True), "pass", initial_clears=0),
                },
                initial_status=MenuEntryStatus.ELIGIBLE,
                is_grid_nav=True,
            ),
            # Completed (yellow) grid section with leftover primary + hashtag squares -> verified in Phase 2
            _NavSectionSpec(
                nav_id="nav_grid_yellow_leftover",
                nav_rect=Rect(680, 200, 40, 40),
                menu_kind=MenuScreenKind.GRID,
                sub_sections={
                    "gy_done": _SectionSpec(_grid_entry(1, 1, MenuEntryStatus.COMPLETED), "pass"),
                    "gy_p": _SectionSpec(_grid_entry(1, 2), "pass", initial_clears=0),
                    "gy_h": _SectionSpec(_grid_entry(1, 12, is_hashtag=True), "pass", initial_clears=0),
                },
                initial_status=MenuEntryStatus.COMPLETED,
                is_grid_nav=True,
            ),
            # Completed (yellow) grid section already 100% yellow -> verified in Phase 2 with 0 puzzle clicks
            _NavSectionSpec(
                nav_id="nav_grid_yellow_clean",
                nav_rect=Rect(725, 200, 40, 40),
                menu_kind=MenuScreenKind.GRID,
                sub_sections={
                    "gc_done": _SectionSpec(_grid_entry(1, 1, MenuEntryStatus.COMPLETED), "pass"),
                },
                initial_status=MenuEntryStatus.COMPLETED,
                is_grid_nav=True,
            ),
            # Locked grid section -> must never be clicked
            _NavSectionSpec(
                nav_id="nav_grid_locked",
                nav_rect=Rect(725, 250, 40, 40),
                menu_kind=MenuScreenKind.GRID,
                sub_sections={},
                initial_status=MenuEntryStatus.LOCKED,
                is_grid_nav=True,
            ),
        ]
        backend = _FakeFullautoBackend(nav_specs, initial_nav_id="nav_ll_done")
        ctrl = _make_fullauto_controller(backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_fullauto(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )

        self.assertEqual(res.outcome, "FULLAUTO_DONE")
        # Phase 1: nav_grid_elig; Phase 2: nav_grid_yellow_leftover, nav_grid_yellow_clean
        self.assertEqual(
            backend.entered_nav_ids,
            ["nav_ll_done", "nav_grid_elig", "nav_grid_yellow_leftover", "nav_grid_yellow_clean"],
        )
        self.assertEqual(
            backend.nav_clicks,
            ["nav_grid_elig", "nav_grid_yellow_leftover", "nav_grid_yellow_clean"],
        )
        self.assertNotIn("nav_non_grid_yellow", backend.nav_clicks)
        self.assertNotIn("nav_grid_locked", backend.nav_clicks)
        self.assertEqual(
            backend.sub_backends["nav_grid_elig"].selected_ids,
            ["ge_p", "ge_h"],
        )
        self.assertEqual(
            backend.sub_backends["nav_grid_yellow_leftover"].selected_ids,
            ["gy_p", "gy_h"],
        )
        self.assertEqual(backend.sub_backends["nav_grid_yellow_clean"].selected_ids, [])
        self.assertEqual(res.nav_sections_visited, 4)
        self.assertEqual(res.sections_attempted, 4)
        self.assertEqual(res.sections_completed, 4)
        self.assertEqual(res.sections_failed, 0)

    def test_fullauto_esc_abort_stops_cleanly(self) -> None:
        nav_specs = [
            _NavSectionSpec(
                nav_id="n0",
                nav_rect=Rect(680, 100, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={},
                initial_status=MenuEntryStatus.COMPLETED,
            ),
            _NavSectionSpec(
                nav_id="n1",
                nav_rect=Rect(680, 150, 40, 40),
                menu_kind=MenuScreenKind.LEVEL_LIST,
                sub_sections={"s1": _SectionSpec(_ll_entry(0), "pass")},
                initial_status=MenuEntryStatus.ELIGIBLE,
            ),
        ]
        backend = _FakeFullautoBackend(nav_specs, initial_nav_id="n0", abort_on_click=1)
        ctrl = _make_fullauto_controller(backend)
        res = ctrl.run_fullauto(
            mode="batch",
            click_delay=0.0,
            menu_transition_delay=0.0,
            rules_start_delay=0.0,
            next_level_delay=0.0,
        )
        self.assertEqual(res.outcome, "ABORTED")

    def test_real_screenshot_fullauto_navigation(self) -> None:
        ll_full = Image.open(UX / "level-list-full.png").convert("RGB")
        grid_solved = Image.open(UX / "grid-solved.png").convert("RGB")
        menu_initial = detect_menu(ll_full)
        first_unsolved_idx, first_unsolved_nav = next(
            (i, s)
            for i, s in enumerate(menu_initial.nav_sections)
            if s.status == MenuEntryStatus.ELIGIBLE and not s.selected
        )
        grid_nav_idxs = [i for i, s in enumerate(menu_initial.nav_sections) if s.is_grid_nav]
        self.assertEqual(grid_nav_idxs, [4, 5, 6, 7, 10, 11])

        def _recolor_nav_sidebar(base_im: Image.Image, selected_idx: int) -> Image.Image:
            out = base_im.copy()
            px = out.load()
            assert px is not None
            base_menu = detect_menu(base_im)
            for i, s in enumerate(base_menu.nav_sections):
                r = s.rect
                pad = max(3, int(min(r.w, r.h) * 0.10))
                is_sel = i == selected_idx
                is_yellow = s.status != MenuEntryStatus.LOCKED
                for y in range(r.y + pad, r.y + r.h - pad):
                    for x in range(r.x + pad, r.x + r.w - pad):
                        pr, pg, pb = px[x, y]
                        if pr > 150 and pg > 150:
                            # Preserve glyph silhouette; mark unlocked nav labels yellow
                            if is_yellow:
                                px[x, y] = (230, 230, 0)
                        elif is_sel:
                            px[x, y] = (80, 80, 10)
                        else:
                            px[x, y] = (0, 0, 0)
            return out

        # Fully yellow grid image (every primary + hashtag cell marked completed with a yellow square)
        grid_base_menu = detect_menu(grid_solved)
        grid_all_yellow = grid_solved.copy()
        px_g = grid_all_yellow.load()
        assert px_g is not None
        for e in grid_base_menu.entries:
            if e.status != MenuEntryStatus.COMPLETED:
                r = e.rect
                cx, cy = r.center
                half = max(6, min(r.w, r.h) // 6)
                for y in range(cy - half, cy + half):
                    for x in range(cx - half, cx + half):
                        px_g[x, y] = (230, 230, 0)

        all_done_ll = _recolor_nav_sidebar(ll_full, first_unsolved_idx)
        grid_screens = {i: _recolor_nav_sidebar(grid_all_yellow, i) for i in grid_nav_idxs}
        nav_rects = [(i, s.rect) for i, s in enumerate(menu_initial.nav_sections)]

        class _RealNavBackend:
            def __init__(self) -> None:
                self.current_idx = 0
                self.switched_to_done = False
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                if not self.switched_to_done:
                    return ll_full
                if self.current_idx in grid_screens:
                    return grid_screens[self.current_idx]
                return all_done_ll

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                if button == "left":
                    for i, rect in nav_rects:
                        if _hit(rect, x, y):
                            self.current_idx = i
                            if i == first_unsolved_idx:
                                self.switched_to_done = True
                            return

            def should_abort(self) -> bool:
                return False

        backend = _RealNavBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_fullauto(
                mode="batch",
                click_delay=0.0,
                menu_transition_delay=0.0,
            )

        self.assertEqual(res.outcome, "FULLAUTO_DONE")
        self.assertTrue(backend.switched_to_done)
        # Start (0) -> first_unsolved_nav (1) -> all 6 numeric grid sections in column-major order (4, 5, 6, 7, 10, 11)
        expected_clicks = [first_unsolved_idx, *grid_nav_idxs]
        self.assertEqual(len(backend.clicks), len(expected_clicks))
        for step_i, (click, idx) in enumerate(zip(backend.clicks, expected_clicks)):
            self.assertEqual(click[2], "left")
            expected_menu = menu_initial if step_i <= 1 else grid_base_menu
            self.assertEqual(click[:2], expected_menu.nav_sections[idx].rect.center)
        self.assertEqual(res.nav_sections_visited, 1 + len(expected_clicks))
        self.assertEqual(res.sections_attempted, 0)

    def test_autocomplete_dismisses_multiple_rule_combo_dialogs_and_exits_from_rule_combo(self) -> None:
        ll_unsolved = Image.open(UX / "level-list-unsolved.png").convert("RGB")
        ll_full = Image.open(UX / "level-list-full.png").convert("RGB")
        rules_im = Image.open(UX / "rules-start-dialog.png").convert("RGB")
        combo1_im = Image.open(UX / "rules-combo-dialog.png").convert("RGB")
        combo2_im = combo1_im.copy()
        combo2_im.putpixel((200, 200), (255, 255, 255))
        board_im = Image.open(RULES2 / "2g-board.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")

        reader = ScreenReader()
        first_elig = next(
            e for e in detect_menu(ll_unsolved).entries if e.status == MenuEntryStatus.ELIGIBLE
        )
        start_btn = reader.read(rules_im).dialog.buttons["Start"]
        ok_btn = reader.read(combo1_im).dialog.buttons["OK"]
        exit_btn = detect_exit_button(board_im)
        pc_back_btn = reader.read(pc_im).dialog.buttons["Back"]
        assert exit_btn is not None

        # Test 1: menu -> rules -> combo1 -> combo2 -> perfect -> Back -> menu_full
        class _ComboAutocompleteBackend:
            def __init__(self) -> None:
                self.phase = "menu"
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return {
                    "menu": ll_unsolved,
                    "rules": rules_im,
                    "combo1": combo1_im,
                    "combo2": combo2_im,
                    "perfect": pc_im,
                    "menu_full": ll_full,
                }[self.phase]

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                if self.phase == "menu" and _hit(first_elig.rect, x, y):
                    self.phase = "rules"
                elif self.phase == "rules" and _hit(start_btn, x, y):
                    self.phase = "combo1"
                elif self.phase == "combo1" and _hit(ok_btn, x, y):
                    self.phase = "combo2"
                elif self.phase == "combo2" and _hit(ok_btn, x, y):
                    self.phase = "perfect"
                elif self.phase == "perfect" and _hit(pc_back_btn, x, y):
                    self.phase = "menu_full"

            def should_abort(self) -> bool:
                return False

        backend = _ComboAutocompleteBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                rule_combo_delay=0.0,
                next_level_delay=0.0,
                level_list_target=4,
            )
        self.assertEqual(res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(backend.phase, "menu_full")
        self.assertEqual(res.sections_completed, 1)
        # Clicked: menu item -> Start -> OK #1 -> OK #2 -> Back
        self.assertEqual(len(backend.clicks), 5)

        # Test 2: _exit_to_menu clicks OK on open rule combo dialogs before clicking X
        class _ExitFromComboBackend:
            def __init__(self) -> None:
                self.phase = "combo1"
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return {
                    "combo1": combo1_im,
                    "board": board_im,
                    "menu": ll_full,
                }[self.phase]

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                if self.phase == "combo1" and _hit(ok_btn, x, y):
                    self.phase = "board"
                elif self.phase == "board" and _hit(exit_btn, x, y):
                    self.phase = "menu"

            def should_abort(self) -> bool:
                return False

        exit_backend = _ExitFromComboBackend()
        exit_ctrl = SolverController(backend=exit_backend)
        with mock.patch.object(exit_ctrl, "_sleep_abortable", return_value=False):
            exit_res = exit_ctrl._exit_to_menu(MenuScreenKind.LEVEL_LIST, menu_transition_delay=0.0)
        self.assertEqual(exit_res, "OK")
        self.assertEqual(exit_backend.phase, "menu")
        self.assertEqual(len(exit_backend.clicks), 2)

    def test_exit_to_menu_perfect_clear_missing_back_clicks_dialog_close_x(self) -> None:
        from PIL import ImageDraw

        ll_full = Image.open(UX / "level-list-full.png").convert("RGB")
        board_im = Image.open(RULES2 / "2g-board.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")

        reader = ScreenReader()
        pc_state = reader.read(pc_im)
        assert pc_state.dialog.close_button is not None
        assert pc_state.dialog.modal_rect is not None
        dialog_close_x = pc_state.dialog.close_button
        exit_btn = detect_exit_button(board_im)
        assert exit_btn is not None
        # Ensure dialog close 'x' and puzzle top-right 'X' are distinct targets
        self.assertFalse(_hit(exit_btn, *dialog_close_x.center))

        # Mask out all bottom buttons on Perfect clear dialog so "Back" is absent
        pc_no_buttons = pc_im.copy()
        draw = ImageDraw.Draw(pc_no_buttons)
        for btn_rect in pc_state.dialog.buttons.values():
            draw.rectangle(
                (btn_rect.x - 4, btn_rect.y - 4, btn_rect.x + btn_rect.w + 4, btn_rect.y + btn_rect.h + 4),
                fill=(45, 45, 45),
            )
        st_no_btns = reader.read(pc_no_buttons)
        self.assertEqual(st_no_btns.status, GameStatus.PERFECT_CLEAR)
        self.assertNotIn("Back", st_no_btns.dialog.buttons)
        self.assertIsNotNone(st_no_btns.dialog.close_button)

        class _NoBackPerfectClearBackend:
            def __init__(self) -> None:
                self.phase = "perfect"
                self.clicks: list[tuple[int, int, str]] = []

            def capture(self) -> Image.Image:
                return {
                    "perfect": pc_no_buttons,
                    "board": board_im,
                    "menu": ll_full,
                }[self.phase]

            def click(self, x: int, y: int, button: str) -> None:
                self.clicks.append((x, y, button))
                # While modal is open, only clicking the dialog's own close 'x' dismisses it;
                # clicking the background puzzle exit X does nothing.
                if self.phase == "perfect" and _hit(dialog_close_x, x, y):
                    self.phase = "board"
                elif self.phase == "board" and _hit(exit_btn, x, y):
                    self.phase = "menu"

            def should_abort(self) -> bool:
                return False

        backend = _NoBackPerfectClearBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl._exit_to_menu(MenuScreenKind.LEVEL_LIST, menu_transition_delay=0.0)
        self.assertEqual(res, "OK")
        self.assertEqual(backend.phase, "menu")
        self.assertEqual(len(backend.clicks), 2)
        self.assertTrue(_hit(dialog_close_x, backend.clicks[0][0], backend.clicks[0][1]))
        self.assertTrue(_hit(exit_btn, backend.clicks[1][0], backend.clicks[1][1]))

    def test_real_screenshot_mv2_autocomplete_and_fullauto_navigation(self) -> None:
        mv2_l0 = Image.open(UX / "mv2-levels0.png").convert("RGB")
        mv2_l2 = Image.open(UX / "mv2-levels2.png").convert("RGB")
        mv2_grid = Image.open(UX / "mv2-grid.png").convert("RGB")
        finish_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")
        reader = ScreenReader()
        finish_btn = reader.read(finish_im).finish_button
        assert finish_btn is not None
        pc_back_btn = reader.read(pc_im).dialog.buttons["Back"]

        m_l0 = detect_menu(mv2_l0)
        m_l2 = detect_menu(mv2_l2)
        m_grid = detect_menu(mv2_grid)
        self.assertEqual(m_l0.kind, MenuScreenKind.LEVEL_LIST)
        self.assertEqual(m_l2.kind, MenuScreenKind.LEVEL_LIST)
        self.assertEqual(m_grid.kind, MenuScreenKind.GRID)
        self.assertEqual(
            [i for i, s in enumerate(m_l0.nav_sections) if s.is_grid_nav],
            [5, 6, 7, 8, 12],
        )

        # Helper to mark all menu entries yellow except a specified set of indices
        def _paint_entries_yellow(
            base_im: Image.Image,
            entries: list[MenuEntry],
            keep_indices: set[int],
        ) -> Image.Image:
            out = base_im.copy()
            px = out.load()
            assert px is not None
            for i, e in enumerate(entries):
                if i in keep_indices or e.status != MenuEntryStatus.ELIGIBLE:
                    continue
                r = e.rect
                cx, cy = r.center
                half = max(6, min(r.w, r.h) // 6)
                for y in range(cy - half, cy + half):
                    for x in range(cx - half, cx + half):
                        px[x, y] = (230, 230, 0)
            return out

        def _recolor_mv2_nav(
            base_im: Image.Image,
            nav_sections: list[MenuEntry],
            selected_idx: int,
            yellow_idxs: set[int],
        ) -> Image.Image:
            out = base_im.copy()
            px = out.load()
            assert px is not None
            for i, s in enumerate(nav_sections):
                r = s.rect
                pad = max(3, int(min(r.w, r.h) * 0.10))
                is_sel = i == selected_idx
                is_yellow = i in yellow_idxs and s.status != MenuEntryStatus.LOCKED
                for y in range(r.y + pad, r.y + r.h - pad):
                    for x in range(r.x + pad, r.x + r.w - pad):
                        pr, pg, pb = px[x, y]
                        if pr > 150 and pg > 150:
                            if is_yellow:
                                px[x, y] = (230, 230, 0)
                        elif is_sel:
                            px[x, y] = (80, 80, 10)
                        else:
                            px[x, y] = (0, 0, 0)
            return out

        # Pick 1 eligible entry on mv2-levels0, an earlier dimmed entry (EM5) + a later white entry (UEL&5) on mv2-levels2,
        # and 1 dimmed primary-rectangle + 1 bright right-rectangle (2x7) + 1 dimmed right-rectangle entry on mv2-grid.
        l0_idx = next(i for i, e in enumerate(m_l0.entries) if e.status == MenuEntryStatus.ELIGIBLE)
        l2_dim_idx = next(
            i for i, e in enumerate(m_l2.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and not e.bright_border
        )
        l2_bright_after_dim_idx = next(
            i for i, e in enumerate(m_l2.entries)
            if i > l2_dim_idx and e.status == MenuEntryStatus.ELIGIBLE and e.bright_border
        )
        grid_pri_dim_idx = next(
            i for i, e in enumerate(m_grid.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and not e.is_hashtag and not e.bright_border
        )
        grid_sec_bright_idx = next(
            i for i, e in enumerate(m_grid.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and e.is_hashtag and e.bright_border
        )
        grid_sec_dim_idx = next(
            i for i, e in enumerate(m_grid.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and e.is_hashtag and not e.bright_border
        )

        # In sidebar (column-major): mark all non-locked sections yellow EXCEPT idx 3 (&') and idx 5 (5);
        # idx 10 (&'!) is yellow + has_optional_levels and idx 12 (5+) is yellow + is_grid_nav
        # so Phase 2 must verify BOTH of them (in column-major order: 6, 7, 8, &'!=10, 5+=12).
        yellow_nav = {0, 1, 2, 4, 6, 7, 8, 9, 10, 11, 12}

        pages_base = {
            0: (mv2_l0, m_l0.entries, m_l0.nav_sections, {l0_idx}),
            3: (mv2_l2, m_l2.entries, m_l2.nav_sections, {l2_dim_idx, l2_bright_after_dim_idx}),
            5: (mv2_grid, m_grid.entries, m_grid.nav_sections, {grid_pri_dim_idx, grid_sec_bright_idx, grid_sec_dim_idx}),
            6: (mv2_grid, m_grid.entries, m_grid.nav_sections, set()),
            7: (mv2_grid, m_grid.entries, m_grid.nav_sections, set()),
            8: (mv2_grid, m_grid.entries, m_grid.nav_sections, set()),
            10: (mv2_l2, m_l2.entries, m_l2.nav_sections, {l2_dim_idx}),
            12: (mv2_grid, m_grid.entries, m_grid.nav_sections, {grid_sec_bright_idx}),
        }

        class _Mv2FullautoBackend:
            def __init__(self) -> None:
                self.current_nav = 0
                self.phase = "menu"  # menu | finish | perfect
                self.remaining: dict[int, set[int]] = {
                    k: set(v[3]) for k, v in pages_base.items()
                }
                self.clicked_entries: list[tuple[int, int]] = []
                self.nav_visited: list[int] = [0]
                self._frame_cache: dict[tuple[int, frozenset[int]], Image.Image] = {}

            def capture(self) -> Image.Image:
                if self.phase == "finish":
                    return finish_im
                if self.phase == "perfect":
                    return pc_im
                key = (self.current_nav, frozenset(self.remaining[self.current_nav]))
                cached = self._frame_cache.get(key)
                if cached is not None:
                    return cached
                base_im, entries, navs, _ = pages_base[self.current_nav]
                painted = _paint_entries_yellow(base_im, entries, self.remaining[self.current_nav])
                frame = _recolor_mv2_nav(painted, navs, self.current_nav, yellow_nav)
                self._frame_cache[key] = frame
                return frame

            def click(self, x: int, y: int, button: str) -> None:
                if button != "left":
                    return
                if self.phase == "finish":
                    if _hit(finish_btn, x, y):
                        self.phase = "perfect"
                    return
                if self.phase == "perfect":
                    if _hit(pc_back_btn, x, y):
                        self.phase = "menu"
                    return
                _base_im, entries, cur_navs, _ = pages_base[self.current_nav]
                for idx, s in enumerate(cur_navs):
                    if _hit(s.rect, x, y) and idx in pages_base:
                        self.current_nav = idx
                        self.nav_visited.append(idx)
                        return
                for idx in list(self.remaining[self.current_nav]):
                    if _hit(entries[idx].rect, x, y):
                        self.remaining[self.current_nav].remove(idx)
                        self.clicked_entries.append((self.current_nav, idx))
                        self.phase = "finish"
                        return

            def should_abort(self) -> bool:
                return False

        backend = _Mv2FullautoBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_fullauto(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
                level_list_target=4,
            )

        self.assertEqual(res.outcome, "FULLAUTO_DONE")
        # Visited (column-major): start (0) -> eligible (&'=3, 5=5) -> Phase 2 verification (6, 7, 8, &'!=10, 5+=12)
        self.assertEqual(backend.nav_visited, [0, 3, 5, 6, 7, 8, 10, 12])
        # Solved entries in expected order:
        # - mv2-levels0 entry
        # - mv2-levels2 earlier darker-grey entry before lower white entry (row-major, not skipped!)
        # - mv2-grid bright right-rectangle (2x7) before dimmed left-rectangle before dimmed right-rectangle
        # - &'! verified yellow page darker-grey entry
        # - 5+ verified grid bright right-rectangle entry
        self.assertEqual(
            backend.clicked_entries,
            [
                (0, l0_idx),
                (3, l2_dim_idx),
                (3, l2_bright_after_dim_idx),
                (5, grid_sec_bright_idx),
                (5, grid_pri_dim_idx),
                (5, grid_sec_dim_idx),
                (10, l2_dim_idx),
                (12, grid_sec_bright_idx),
            ],
        )
        self.assertEqual(res.sections_completed, 8)
        self.assertEqual(res.sections_failed, 0)

    def test_real_screenshot_mv2_grid_four_tier_bright_priority(self) -> None:
        """On mv2-grid, autocomplete solves left 7x7 bright -> right 2x7 bright -> left dim -> right dim."""
        mv2_grid = Image.open(UX / "mv2-grid.png").convert("RGB")
        finish_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")
        reader = ScreenReader()
        finish_btn = reader.read(finish_im).finish_button
        assert finish_btn is not None
        pc_back_btn = reader.read(pc_im).dialog.buttons["Back"]

        m_orig = detect_menu(mv2_grid)
        # Clear the interior of one completed bright 7x7 left-grid cell so all 4 tiers have an eligible square
        pri_bright_entry = next(e for e in m_orig.entries if not e.is_hashtag and e.bright_border)
        base_im = mv2_grid.copy()
        px = base_im.load()
        assert px is not None
        pad = max(4, int(min(pri_bright_entry.rect.w, pri_bright_entry.rect.h) * 0.16))
        for y in range(pri_bright_entry.rect.y + pad, pri_bright_entry.rect.y + pri_bright_entry.rect.h - pad):
            for x in range(pri_bright_entry.rect.x + pad, pri_bright_entry.rect.x + pri_bright_entry.rect.w - pad):
                px[x, y] = (0, 0, 0)

        m_grid = detect_menu(base_im)
        pri_bright_idx = next(
            i for i, e in enumerate(m_grid.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and not e.is_hashtag and e.bright_border
        )
        sec_bright_idx = next(
            i for i, e in enumerate(m_grid.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and e.is_hashtag and e.bright_border
        )
        pri_dim_idx = next(
            i for i, e in enumerate(m_grid.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and not e.is_hashtag and not e.bright_border
        )
        sec_dim_idx = next(
            i for i, e in enumerate(m_grid.entries)
            if e.status == MenuEntryStatus.ELIGIBLE and e.is_hashtag and not e.bright_border
        )
        keep = {pri_bright_idx, sec_bright_idx, pri_dim_idx, sec_dim_idx}

        def _paint_others_yellow(active_keep: set[int]) -> Image.Image:
            out = base_im.copy()
            opx = out.load()
            assert opx is not None
            for i, e in enumerate(m_grid.entries):
                if i in active_keep or e.status != MenuEntryStatus.ELIGIBLE:
                    continue
                cx, cy = e.rect.center
                half = max(6, min(e.rect.w, e.rect.h) // 6)
                for y in range(cy - half, cy + half):
                    for x in range(cx - half, cx + half):
                        opx[x, y] = (230, 230, 0)
            return out

        class _FourTierBackend:
            def __init__(self) -> None:
                self.phase = "menu"
                self.remaining = set(keep)
                self.clicked_order: list[int] = []

            def capture(self) -> Image.Image:
                if self.phase == "finish":
                    return finish_im
                if self.phase == "perfect":
                    return pc_im
                return _paint_others_yellow(self.remaining)

            def click(self, x: int, y: int, button: str) -> None:
                if button != "left":
                    return
                if self.phase == "finish":
                    if _hit(finish_btn, x, y):
                        self.phase = "perfect"
                    return
                if self.phase == "perfect":
                    if _hit(pc_back_btn, x, y):
                        self.phase = "menu"
                    return
                for idx in list(self.remaining):
                    if _hit(m_grid.entries[idx].rect, x, y):
                        self.remaining.remove(idx)
                        self.clicked_order.append(idx)
                        self.phase = "finish"
                        return

            def should_abort(self) -> bool:
                return False

        backend = _FourTierBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )

        self.assertEqual(res.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(
            backend.clicked_order,
            [pri_bright_idx, sec_bright_idx, pri_dim_idx, sec_dim_idx],
        )
        self.assertEqual(res.sections_completed, 4)
        self.assertEqual(res.sections_failed, 0)

    def test_real_screenshot_mv2_four_column_sidebar_navigation(self) -> None:
        mv2_l1 = Image.open(UX / "mv2-levels1.png").convert("RGB")
        mv2_l2 = Image.open(UX / "mv2-levels2.png").convert("RGB")
        mv2_grid = Image.open(UX / "mv2-grid.png").convert("RGB")
        finish_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")
        reader = ScreenReader()
        finish_btn = reader.read(finish_im).finish_button
        assert finish_btn is not None
        pc_back_btn = reader.read(pc_im).dialog.buttons["Back"]

        m_l1 = detect_menu(mv2_l1)
        m_l2 = detect_menu(mv2_l2)
        m_grid = detect_menu(mv2_grid)
        self.assertEqual(len(m_l1.nav_sections), 18)
        # 4 distinct columns in mv2-levels1 sidebar (column-major):
        # col 0: 0..8 (flag, !, +', &', ?, 5, 6, 7, 8)
        # col 1: 9..10 (!!, &'!)
        # col 2: 11..15 (Flag_1 [selected], 5+, 6+, 7+, 8+)
        # col 3: 16..17 (Flag_1!, 5+!)

        # Paint the 4-column sidebar from mv2-levels1 onto every test page so all 4 columns stay visible
        sidebar_x0 = min(s.rect.x for s in m_l1.nav_sections) - 8
        sidebar_strip = mv2_l1.crop((sidebar_x0, 0, mv2_l1.width, mv2_l1.height))

        def _with_4col_sidebar(base_im: Image.Image) -> Image.Image:
            out = Image.new("RGB", mv2_l1.size, (0, 0, 0))
            out.paste(base_im.crop((0, 0, min(base_im.width, sidebar_x0), min(base_im.height, mv2_l1.height))), (0, 0))
            out.paste(sidebar_strip, (sidebar_x0, 0))
            return out

        def _paint_entries_yellow(
            base_im: Image.Image,
            entries: list[MenuEntry],
            keep_indices: set[int],
        ) -> Image.Image:
            out = base_im.copy()
            px = out.load()
            assert px is not None
            for i, e in enumerate(entries):
                if i in keep_indices or e.status != MenuEntryStatus.ELIGIBLE:
                    continue
                r = e.rect
                cx, cy = r.center
                half = max(6, min(r.w, r.h) // 6)
                for y in range(cy - half, cy + half):
                    for x in range(cx - half, cx + half):
                        px[x, y] = (230, 230, 0)
            return out

        def _recolor_4col_nav(
            base_im: Image.Image,
            selected_idx: int,
            yellow_idxs: set[int],
        ) -> Image.Image:
            out = base_im.copy()
            px = out.load()
            assert px is not None
            for i, s in enumerate(m_l1.nav_sections):
                r = s.rect
                pad = max(3, int(min(r.w, r.h) * 0.10))
                is_sel = i == selected_idx
                is_yellow = i in yellow_idxs and s.status != MenuEntryStatus.LOCKED
                for y in range(r.y + pad, r.y + r.h - pad):
                    for x in range(r.x + pad, r.x + r.w - pad):
                        pr, pg, pb = px[x, y]
                        if pr > 150 and pg > 150:
                            if is_yellow:
                                px[x, y] = (230, 230, 0)
                        elif is_sel:
                            px[x, y] = (80, 80, 10)
                        else:
                            px[x, y] = (0, 0, 0)
            return out

        l1_elig = next(i for i, e in enumerate(m_l1.entries) if e.status == MenuEntryStatus.ELIGIBLE)
        l2_elig = next(i for i, e in enumerate(m_l2.entries) if e.status == MenuEntryStatus.ELIGIBLE)
        grid_elig = next(i for i, e in enumerate(m_grid.entries) if e.status == MenuEntryStatus.ELIGIBLE)

        # Leave one eligible section in each of the 4 columns:
        # start at idx 11 (col 2: Flag_1) -> proceed forward to idx 16 (col 3: Flag_1!)
        # -> wrap around to idx 5 (col 0: 5) -> idx 10 (col 1: &'!)
        # -> Phase 2 verifies yellow optional/grid navs starting after idx 10: idx 12 (col 2: 5+)
        # -> wrap around to idx 3 (&'), 6 (6), 7 (7), 8 (8).
        yellow_nav = {0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12}

        l2_4c = _with_4col_sidebar(mv2_l2)
        grid_4c = _with_4col_sidebar(mv2_grid)
        pages = {
            3: (l2_4c, m_l2.entries, set()),
            5: (grid_4c, m_grid.entries, {grid_elig}),
            6: (grid_4c, m_grid.entries, set()),
            7: (grid_4c, m_grid.entries, set()),
            8: (grid_4c, m_grid.entries, set()),
            10: (l2_4c, m_l2.entries, {l2_elig}),
            11: (mv2_l1, m_l1.entries, {l1_elig}),
            12: (grid_4c, m_grid.entries, set()),
            16: (mv2_l1, m_l1.entries, {l1_elig}),
        }

        class _FourColBackend:
            def __init__(self) -> None:
                self.current_nav = 11
                self.phase = "menu"
                self.remaining = {k: set(v[2]) for k, v in pages.items()}
                self.nav_visited = [11]
                self.clicked_entries: list[tuple[int, int]] = []
                self._cache: dict[tuple[int, frozenset[int]], Image.Image] = {}

            def capture(self) -> Image.Image:
                if self.phase == "finish":
                    return finish_im
                if self.phase == "perfect":
                    return pc_im
                key = (self.current_nav, frozenset(self.remaining[self.current_nav]))
                cached = self._cache.get(key)
                if cached is not None:
                    return cached
                base_im, entries, _ = pages[self.current_nav]
                painted = _paint_entries_yellow(base_im, entries, self.remaining[self.current_nav])
                frame = _recolor_4col_nav(painted, self.current_nav, yellow_nav)
                self._cache[key] = frame
                return frame

            def click(self, x: int, y: int, button: str) -> None:
                if button != "left":
                    return
                if self.phase == "finish":
                    if _hit(finish_btn, x, y):
                        self.phase = "perfect"
                    return
                if self.phase == "perfect":
                    if _hit(pc_back_btn, x, y):
                        self.phase = "menu"
                    return
                for idx, s in enumerate(m_l1.nav_sections):
                    if _hit(s.rect, x, y) and idx in pages:
                        self.current_nav = idx
                        self.nav_visited.append(idx)
                        return
                _base_im, entries, _ = pages[self.current_nav]
                for idx in list(self.remaining[self.current_nav]):
                    if _hit(entries[idx].rect, x, y):
                        self.remaining[self.current_nav].remove(idx)
                        self.clicked_entries.append((self.current_nav, idx))
                        self.phase = "finish"
                        return

            def should_abort(self) -> bool:
                return False

        backend = _FourColBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_fullauto(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
                level_list_target=4,
            )

        self.assertEqual(res.outcome, "FULLAUTO_DONE")
        # Navigated forward from current page (col 2: 11), wrapping around column-by-column:
        # start col 2 (11) -> col 3 (16) -> wrap col 0 (5) -> col 1 (10)
        # -> Phase 2 verification forward from 10: col 2 (12) -> wrap col 0 (3, 6, 7, 8)
        self.assertEqual(backend.nav_visited, [11, 16, 5, 10, 12, 3, 6, 7, 8])
        self.assertEqual(
            backend.clicked_entries,
            [(11, l1_elig), (16, l1_elig), (5, grid_elig), (10, l2_elig)],
        )
        self.assertEqual(res.sections_completed, 4)
        self.assertEqual(res.sections_failed, 0)

    def test_real_screenshot_fullauto_proceeds_to_next_page_after_current(self) -> None:
        """Fullauto proceeds to the next unsolved page after the current (yellow-highlighted) page."""
        cases = [
            # (screenshot, current_selected_idx, expected_next_idx)
            ("mv2-grid2.png", 14, 15),   # 6+ -> 7+ (not ! at idx 1)
            ("mv2-grid.png", 5, 6),      # 5 -> 6 (not Flag at idx 0)
            ("grid-solved.png", 4, 8),   # 5 -> +'! (6..8 completed, not ! at idx 1)
        ]
        for fname, exp_start_idx, exp_next_idx in cases:
            with self.subTest(file=fname):
                base_im = Image.open(UX / fname).convert("RGB")
                m_base = detect_menu(base_im)
                self.assertTrue(m_base.nav_sections[exp_start_idx].selected)
                self.assertEqual(m_base.nav_sections[exp_next_idx].status, MenuEntryStatus.ELIGIBLE)

                # Paint all grid entries yellow so current page finishes with 0 puzzle clicks and advances
                all_yellow = base_im.copy()
                px = all_yellow.load()
                assert px is not None
                for e in m_base.entries:
                    if e.status == MenuEntryStatus.ELIGIBLE:
                        cx, cy = e.rect.center
                        half = max(6, min(e.rect.w, e.rect.h) // 6)
                        for y in range(cy - half, cy + half):
                            for x in range(cx - half, cx + half):
                                px[x, y] = (230, 230, 0)

                class _NextPageBackend:
                    def __init__(self) -> None:
                        self.clicked_nav_idxs: list[int] = []

                    def capture(self) -> Image.Image:
                        return all_yellow

                    def click(self, x: int, y: int, button: str) -> None:
                        if button != "left":
                            return
                        for i, s in enumerate(m_base.nav_sections):
                            if _hit(s.rect, x, y):
                                self.clicked_nav_idxs.append(i)
                                return

                    def should_abort(self) -> bool:
                        # Stop right after recording the first navigation click
                        return len(self.clicked_nav_idxs) >= 1

                backend = _NextPageBackend()
                ctrl = SolverController(backend=backend)
                with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
                    res = ctrl.run_fullauto(
                        mode="batch",
                        click_delay=0.0,
                        menu_transition_delay=0.0,
                    )
                self.assertEqual(res.outcome, "ABORTED")
                self.assertEqual(backend.clicked_nav_idxs, [exp_next_idx])

    def test_real_screenshot_mv2_fullauto_column_by_column_order(self) -> None:
        """Starting on MV2 flag, fullauto visits col 0 (flag, !, +', &', ?, 5, 6, 7, 8) before col 1/2/3."""
        mv2_l0 = Image.open(UX / "mv2-levels0.png").convert("RGB")
        m_l0 = detect_menu(mv2_l0)
        self.assertEqual(len(m_l0.nav_sections), 14)

        # Paint every level entry yellow so each page completes in 0 puzzle clicks and immediately advances
        all_yellow_l0 = mv2_l0.copy()
        px = all_yellow_l0.load()
        assert px is not None
        for e in m_l0.entries:
            if e.status == MenuEntryStatus.ELIGIBLE:
                r = e.rect
                cx, cy = r.center
                half = max(6, min(r.w, r.h) // 6)
                for y in range(cy - half, cy + half):
                    for x in range(cx - half, cx + half):
                        px[x, y] = (230, 230, 0)

        def _with_selected_nav(selected_idx: int) -> Image.Image:
            out = all_yellow_l0.copy()
            p = out.load()
            assert p is not None
            for i, s in enumerate(m_l0.nav_sections):
                r = s.rect
                pad = max(3, int(min(r.w, r.h) * 0.10))
                is_sel = i == selected_idx
                for y in range(r.y + pad, r.y + r.h - pad):
                    for x in range(r.x + pad, r.x + r.w - pad):
                        pr, pg, _pb = p[x, y]
                        if pr > 150 and pg > 150:
                            continue
                        p[x, y] = (80, 80, 10) if is_sel else (0, 0, 0)
            return out

        frames = {i: _with_selected_nav(i) for i in range(13)}

        class _ColumnOrderBackend:
            def __init__(self) -> None:
                self.current_nav = 0
                self.visited_coords: list[tuple[int, int]] = [m_l0.nav_sections[0].rect.center]
                self.visited_idxs: list[int] = [0]

            def capture(self) -> Image.Image:
                return frames[self.current_nav]

            def click(self, x: int, y: int, button: str) -> None:
                if button != "left":
                    return
                for i, s in enumerate(m_l0.nav_sections):
                    if _hit(s.rect, x, y) and i in frames:
                        self.current_nav = i
                        self.visited_idxs.append(i)
                        self.visited_coords.append(s.rect.center)
                        return

            def should_abort(self) -> bool:
                return False

        backend = _ColumnOrderBackend()
        ctrl = SolverController(backend=backend)
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_fullauto(
                mode="batch",
                click_delay=0.0,
                menu_transition_delay=0.0,
            )

        self.assertEqual(res.outcome, "FULLAUTO_DONE")
        # All 13 unlocked tabs visited strictly column-by-column:
        # col 0: flag(0), !(1), +'(2), &'(3), ?(4), 5(5), 6(6), 7(7), 8(8)
        # col 1: !!(9), &'!(10)
        # col 2: flag_1(11), 5+(12)
        self.assertEqual(backend.visited_idxs, list(range(13)))
        # Specifically verify flag(0) -> !(1) -> +'(2) -> &'(3) all share col 0's x and descend in y
        # before flag_1(11) in col 2 is ever visited.
        xs = [c[0] for c in backend.visited_coords]
        ys = [c[1] for c in backend.visited_coords]
        for i in range(8):
            self.assertEqual(xs[i], xs[i + 1])
            self.assertLess(ys[i], ys[i + 1])
        self.assertGreater(xs[9], xs[8])
        self.assertEqual(xs[9], xs[10])
        self.assertLess(ys[9], ys[10])
        self.assertGreater(xs[11], xs[10])
        self.assertEqual(xs[11], xs[12])
        self.assertLess(ys[11], ys[12])

    def test_real_screenshot_mv2_grid2_autocomplete_and_fullauto(self) -> None:
        """Autocomplete solves all 5 blocks of mv2-grid2 (including #, E2#, L2# to count 10) and fullauto navigates 22-tab 4-col sidebar."""
        mv2_g2 = Image.open(UX / "mv2-grid2.png").convert("RGB")
        finish_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")
        reader = ScreenReader()
        finish_btn = reader.read(finish_im).finish_button
        assert finish_btn is not None
        pc_dialog = reader.read(pc_im).dialog
        pc_back_btn = pc_dialog.buttons["Back"]
        pc_next_btn = pc_dialog.buttons["Next Level"]

        m_g2 = detect_menu(mv2_g2)
        self.assertEqual(m_g2.kind, MenuScreenKind.GRID)
        self.assertEqual(len(m_g2.entries), 157)
        self.assertEqual(len(m_g2.nav_sections), 22)

        # Pick 1 eligible regular entry in each of the 5 blocks + lower-left "#" (solve_to_target=10)
        block_preds = [
            lambda e: e.grid_pos is not None and e.grid_pos[0] < 7 and e.grid_pos[1] < 7,
            lambda e: e.grid_pos is not None and e.grid_pos[0] < 7 and 7 <= e.grid_pos[1] < 14,
            lambda e: e.grid_pos is not None and e.grid_pos[0] < 7 and e.grid_pos[1] >= 14,
            lambda e: e.grid_pos == (7, -1) and e.solve_to_target == 10,
            lambda e: e.grid_pos is not None and e.grid_pos[0] >= 7 and 0 <= e.grid_pos[1] < 7,
            lambda e: e.grid_pos is not None and e.grid_pos[0] >= 7 and 7 <= e.grid_pos[1] < 14,
        ]
        chosen_idxs = [
            next(
                i
                for i, e in enumerate(m_g2.entries)
                if e.status == MenuEntryStatus.ELIGIBLE and pred(e)
            )
            for pred in block_preds
        ]
        hash_idx = chosen_idxs[3]

        def _paint_grid2(keep_indices: set[int], selected_nav: int, yellow_nav: set[int]) -> Image.Image:
            out = mv2_g2.copy()
            px = out.load()
            assert px is not None
            for i, e in enumerate(m_g2.entries):
                if i in keep_indices or e.status != MenuEntryStatus.ELIGIBLE:
                    continue
                if e.solve_to_target is not None:
                    # Repaint white glyph pixels inside #, E2#, L2# yellow
                    pad = max(3, int(min(e.rect.w, e.rect.h) * 0.10))
                    for y in range(e.rect.y + pad, e.rect.y + e.rect.h - pad):
                        for x in range(e.rect.x + pad, e.rect.x + e.rect.w - pad):
                            r, g, b = px[x, y]
                            if r > 150 and g > 150 and b > 150:
                                px[x, y] = (230, 230, 0)
                else:
                    cx, cy = e.rect.center
                    half = max(6, min(e.rect.w, e.rect.h) // 6)
                    for y in range(cy - half, cy + half):
                        for x in range(cx - half, cx + half):
                            px[x, y] = (230, 230, 0)
            for i, s in enumerate(m_g2.nav_sections):
                r = s.rect
                pad = max(3, int(min(r.w, r.h) * 0.10))
                is_sel = i == selected_nav
                is_yellow = i in yellow_nav and s.status != MenuEntryStatus.LOCKED
                for y in range(r.y + pad, r.y + r.h - pad):
                    for x in range(r.x + pad, r.x + r.w - pad):
                        pr, pg, _pb = px[x, y]
                        if pr > 150 and pg > 150:
                            if is_yellow:
                                px[x, y] = (230, 230, 0)
                        elif is_sel:
                            px[x, y] = (80, 80, 10)
                        else:
                            px[x, y] = (0, 0, 0)
            return out

        # Sidebar (22 tabs, column-major):
        # col 0: 0(flag), 1(!), 2(+'), 3(&'), 4(?), 5(5), 6(6), 7(7), 8(8)
        # col 1: 9(!!), 10(&'!), 11(?!)
        # col 2: 12(flag_1), 13(5+), 14(6+ [start]), 15(7+), 16(8+)
        # col 3: 17(flag_1!), 18(5+!), 19..21(locked)
        # Leave 14(6+, start), 15(7+), and 18(5+!) eligible; mark all other unlocked tabs yellow
        # so Phase 2 also verifies 3(&'), 5(5), 6(6), 7(7), 8(8), 10(&'!), 13(5+), 16(8+).
        yellow_nav = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17}
        pages: dict[int, set[int]] = {
            14: set(chosen_idxs),  # 6+ has 1 regular eligible cell in each of 5 blocks + lower-left "#" (solve_to=10)
            15: {chosen_idxs[2]},  # 7+ has 1 eligible cell in top-right (E2/L2)
            18: {chosen_idxs[4]},  # 5+! has 1 regular eligible cell in bottom-left (# row)
            3: set(),
            5: set(),
            6: set(),
            7: set(),
            8: set(),
            10: set(),
            13: set(),
            16: set(),
        }

        class _Mv2Grid2Backend:
            def __init__(self) -> None:
                self.current_nav = 14
                self.phase = "menu"
                self.active_entry_idx: int | None = None
                self.active_clears = 0
                self.remaining = {k: set(v) for k, v in pages.items()}
                self.nav_visited = [14]
                self.clicked_entries: list[tuple[int, int]] = []
                self.clears_by_entry: dict[tuple[int, int], int] = {}
                self._cache: dict[tuple[int, frozenset[int]], Image.Image] = {}

            def capture(self) -> Image.Image:
                if self.phase == "finish":
                    return finish_im
                if self.phase == "perfect":
                    return pc_im
                key = (self.current_nav, frozenset(self.remaining[self.current_nav]))
                cached = self._cache.get(key)
                if cached is not None:
                    return cached
                frame = _paint_grid2(self.remaining[self.current_nav], self.current_nav, yellow_nav)
                self._cache[key] = frame
                return frame

            def click(self, x: int, y: int, button: str) -> None:
                if button != "left":
                    return
                if self.phase == "finish":
                    if _hit(finish_btn, x, y):
                        self.active_clears += 1
                        assert self.active_entry_idx is not None
                        k = (self.current_nav, self.active_entry_idx)
                        self.clears_by_entry[k] = self.clears_by_entry.get(k, 0) + 1
                        self.phase = "perfect"
                    return
                if self.phase == "perfect":
                    if _hit(pc_next_btn, x, y):
                        self.phase = "finish"
                    elif _hit(pc_back_btn, x, y):
                        self.phase = "menu"
                        self.active_entry_idx = None
                    return
                for idx, s in enumerate(m_g2.nav_sections):
                    if _hit(s.rect, x, y) and idx in pages:
                        self.current_nav = idx
                        self.nav_visited.append(idx)
                        return
                for idx in list(self.remaining[self.current_nav]):
                    if _hit(m_g2.entries[idx].rect, x, y):
                        self.remaining[self.current_nav].remove(idx)
                        self.clicked_entries.append((self.current_nav, idx))
                        self.active_entry_idx = idx
                        # "#" starts at 8 clears so solve_to=10 requires 2 clears (8 -> 9 -> 10);
                        # regular grid cells start at 0 and require only 1 clear (solve_count=1).
                        self.active_clears = 8 if idx == hash_idx else 0
                        self.phase = "finish"
                        return

            def should_abort(self) -> bool:
                return False

        backend = _Mv2Grid2Backend()

        class _CounterOverrideReader:
            def read(self, im: Image.Image) -> GameState:
                st = reader.read(im)
                if backend.phase in ("finish", "perfect"):
                    st.hud.perfect_clears = backend.active_clears
                    st.hud.perfect_clears_target = 10
                return st

        ctrl = SolverController(backend=backend, reader=_CounterOverrideReader())  # type: ignore[arg-type]
        with mock.patch.object(ctrl, "_sleep_abortable", return_value=False):
            res = ctrl.run_fullauto(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
                level_list_target=4,
            )

        self.assertEqual(res.outcome, "FULLAUTO_DONE")
        # Start on 6+(14) -> Phase 1 eligible column-major: 7+(15), 5+!(18)
        # -> Phase 2 verification column-major: &'(3), 5(5), 6(6), 7(7), 8(8), &'!(10), 5+(13), 8+(16)
        self.assertEqual(backend.nav_visited, [14, 15, 18, 3, 5, 6, 7, 8, 10, 13, 16])
        self.assertEqual(
            backend.clicked_entries,
            [(14, idx) for idx in chosen_idxs] + [(15, chosen_idxs[2]), (18, chosen_idxs[4])],
        )
        # Lower-left "#" solved to count 10 (2 clears from 8 -> 10); every other cell solved once
        self.assertEqual(backend.clears_by_entry[(14, hash_idx)], 2)
        for nav_i, ent_i in backend.clicked_entries:
            if (nav_i, ent_i) != (14, hash_idx):
                self.assertEqual(backend.clears_by_entry[(nav_i, ent_i)], 1)
        self.assertEqual(res.sections_completed, 8)
        self.assertEqual(res.sections_failed, 0)
        self.assertEqual(res.puzzles_cleared, 9)

    def test_real_screenshot_double_bang_autocomplete_and_fullauto_single_vs_ten(self) -> None:
        """On real MV2 menus, only the `!!` page solves 1 per square while `!` and other non-grid pages solve to 10."""
        mv2_l0 = Image.open(UX / "mv2-levels0.png").convert("RGB")
        finish_im = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        pc_im = Image.open(UX / "perfectclear.png").convert("RGB")
        reader = ScreenReader()
        finish_btn = reader.read(finish_im).finish_button
        assert finish_btn is not None
        pc_dialog = reader.read(pc_im).dialog
        pc_back_btn = pc_dialog.buttons["Back"]
        pc_next_btn = pc_dialog.buttons["Next Level"]

        m_l0 = detect_menu(mv2_l0)
        self.assertEqual(m_l0.kind, MenuScreenKind.LEVEL_LIST)
        self.assertEqual([i for i, s in enumerate(m_l0.nav_sections) if s.is_double_bang_nav], [9])
        elig_idxs = [i for i, e in enumerate(m_l0.entries) if e.status == MenuEntryStatus.ELIGIBLE][:2]
        self.assertEqual(len(elig_idxs), 2)

        def _render_page(keep_indices: set[int], selected_nav: int, yellow_nav: set[int]) -> Image.Image:
            out = mv2_l0.copy()
            px = out.load()
            assert px is not None
            for i, e in enumerate(m_l0.entries):
                if i in keep_indices or e.status != MenuEntryStatus.ELIGIBLE:
                    continue
                cx, cy = e.rect.center
                half = max(6, min(e.rect.w, e.rect.h) // 6)
                for y in range(cy - half, cy + half):
                    for x in range(cx - half, cx + half):
                        px[x, y] = (230, 230, 0)
            for i, s in enumerate(m_l0.nav_sections):
                r = s.rect
                pad = max(3, int(min(r.w, r.h) * 0.10))
                is_sel = i == selected_nav
                is_yellow = i in yellow_nav and s.status != MenuEntryStatus.LOCKED
                for y in range(r.y + pad, r.y + r.h - pad):
                    for x in range(r.x + pad, r.x + r.w - pad):
                        pr, pg, pb = px[x, y]
                        if max(pr, pg, pb) > 150:
                            px[x, y] = (230, 230, 0) if is_yellow else (255, 255, 255)
                        else:
                            px[x, y] = (80, 80, 10) if is_sel else (0, 0, 0)
            return out

        # Leave idx 1 ("!"), idx 9 ("!!"), and idx 10 ("&'!") eligible; mark all other unlocked tabs yellow.
        # Note: idx 3 (&'), 5..8 (5..8), 12 (5+) are yellow grid/optional tabs visited in Phase 2 with 0 entries.
        yellow_nav = {0, 2, 3, 4, 5, 6, 7, 8, 11, 12}
        pages: dict[int, set[int]] = {
            1: {elig_idxs[0]},                 # "!" -> non-grid, solve to 10 (start at 8 -> 2 clears)
            9: {elig_idxs[0], elig_idxs[1]},   # "!!" -> non-grid, solve ONCE each (start at 0 -> 1 clear each)
            10: {elig_idxs[0]},                # "&'!" -> non-grid, solve to 10 (start at 7 -> 3 clears)
            3: set(),
            5: set(),
            6: set(),
            7: set(),
            8: set(),
            12: set(),
        }

        class _DoubleBangBackend:
            def __init__(self, start_nav: int, page_map: dict[int, set[int]]) -> None:
                self.current_nav = start_nav
                self.phase = "menu"
                self.active_entry_idx: int | None = None
                self.active_clears = 0
                self.remaining = {k: set(v) for k, v in page_map.items()}
                self.nav_visited = [start_nav]
                self.clears_by_entry: dict[tuple[int, int], int] = {}
                self._cache: dict[tuple[int, frozenset[int]], Image.Image] = {}

            def capture(self) -> Image.Image:
                if self.phase == "finish":
                    return finish_im
                if self.phase == "perfect":
                    return pc_im
                key = (self.current_nav, frozenset(self.remaining[self.current_nav]))
                cached = self._cache.get(key)
                if cached is not None:
                    return cached
                frame = _render_page(self.remaining[self.current_nav], self.current_nav, yellow_nav)
                self._cache[key] = frame
                return frame

            def click(self, x: int, y: int, button: str) -> None:
                if button != "left":
                    return
                if self.phase == "finish":
                    if _hit(finish_btn, x, y):
                        self.active_clears += 1
                        assert self.active_entry_idx is not None
                        k = (self.current_nav, self.active_entry_idx)
                        self.clears_by_entry[k] = self.clears_by_entry.get(k, 0) + 1
                        self.phase = "perfect"
                    return
                if self.phase == "perfect":
                    if _hit(pc_next_btn, x, y):
                        self.phase = "finish"
                    elif _hit(pc_back_btn, x, y):
                        self.phase = "menu"
                        self.active_entry_idx = None
                    return
                for idx, s in enumerate(m_l0.nav_sections):
                    if _hit(s.rect, x, y) and idx in self.remaining:
                        self.current_nav = idx
                        self.nav_visited.append(idx)
                        return
                for idx in list(self.remaining[self.current_nav]):
                    if _hit(m_l0.entries[idx].rect, x, y):
                        self.remaining[self.current_nav].remove(idx)
                        self.active_entry_idx = idx
                        if self.current_nav == 1:
                            self.active_clears = 8
                        elif self.current_nav == 10:
                            self.active_clears = 7
                        else:
                            self.active_clears = 0
                        self.phase = "finish"
                        return

            def should_abort(self) -> bool:
                return False

        def _make_ctrl(b: _DoubleBangBackend) -> SolverController:
            class _CounterReader:
                def read(self, im: Image.Image) -> GameState:
                    st = reader.read(im)
                    if b.phase in ("finish", "perfect"):
                        # Simulate "!!" having no lower-right counter (solve_count=1 does not need it),
                        # while "!" and "&'!" report perfect_clears toward 10.
                        if b.current_nav == 9:
                            st.hud.perfect_clears = None
                            st.hud.perfect_clears_target = None
                        else:
                            st.hud.perfect_clears = b.active_clears
                            st.hud.perfect_clears_target = 10
                    return st

            return SolverController(backend=b, reader=_CounterReader())  # type: ignore[arg-type]

        # 1) Direct autocomplete on "!!" solves each of its 2 squares once (even with no counter)
        b_auto_db = _DoubleBangBackend(9, {9: {elig_idxs[0], elig_idxs[1]}})
        ctrl_auto_db = _make_ctrl(b_auto_db)
        with mock.patch.object(ctrl_auto_db, "_sleep_abortable", return_value=False):
            res_auto_db = ctrl_auto_db.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )
        self.assertEqual(res_auto_db.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(b_auto_db.clears_by_entry, {(9, elig_idxs[0]): 1, (9, elig_idxs[1]): 1})
        self.assertEqual(res_auto_db.puzzles_cleared, 2)

        # 2) Direct autocomplete on "!" still solves to 10 (8 -> 10 = 2 clears)
        b_auto_bang = _DoubleBangBackend(1, {1: {elig_idxs[0]}})
        ctrl_auto_bang = _make_ctrl(b_auto_bang)
        with mock.patch.object(ctrl_auto_bang, "_sleep_abortable", return_value=False):
            res_auto_bang = ctrl_auto_bang.run_autocomplete(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )
        self.assertEqual(res_auto_bang.outcome, "AUTOCOMPLETE_DONE")
        self.assertEqual(b_auto_bang.clears_by_entry, {(1, elig_idxs[0]): 2})
        self.assertEqual(res_auto_bang.puzzles_cleared, 2)

        # 3) Fullauto starting on "!" -> visits "!!" (1 clear each) and "&'!" (3 clears from 7 -> 10)
        b_full = _DoubleBangBackend(1, pages)
        ctrl_full = _make_ctrl(b_full)
        with mock.patch.object(ctrl_full, "_sleep_abortable", return_value=False):
            res_full = ctrl_full.run_fullauto(
                mode="batch",
                click_delay=0.0,
                frame_wait_timeout=0.05,
                menu_transition_delay=0.0,
                rules_start_delay=0.0,
                next_level_delay=0.0,
            )
        self.assertEqual(res_full.outcome, "FULLAUTO_DONE")
        self.assertEqual(b_full.nav_visited[:3], [1, 9, 10])
        self.assertEqual(
            b_full.clears_by_entry,
            {
                (1, elig_idxs[0]): 2,
                (9, elig_idxs[0]): 1,
                (9, elig_idxs[1]): 1,
                (10, elig_idxs[0]): 3,
            },
        )
        self.assertEqual(res_full.sections_completed, 4)
        self.assertEqual(res_full.sections_failed, 0)
        self.assertEqual(res_full.puzzles_cleared, 7)


if __name__ == "__main__":
    unittest.main()
