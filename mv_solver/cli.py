"""Command-line interface for mv_solver (`solve`, `inspect`, `capture`)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from PIL import Image

from mv_solver.controller import SolverController, Win32Backend, board_target_qualifier
from mv_solver.models import (
    DialogKind,
    GameState,
    GameStatus,
    MenuEntryStatus,
    MenuScreenKind,
)
from mv_solver.solver.base import SolverError
from mv_solver.solver.engine import SolverEngine
from mv_solver.vision.menu import detect_menu
from mv_solver.vision.reader import ScreenReader
from mv_solver.win32.hotkey import DEFAULT_ABORT_HOTKEY, parse_hotkey
from mv_solver.win32.window import Win32Error


def _format_state(state: GameState) -> str:
    lines = [
        f"Status:   {state.status.value}",
        f"Image:    {state.image_size[0]}x{state.image_size[1]} (offset={state.canvas_offset})",
        f"Rules:    {[r.value for r in state.hud.rules]} (coloring={state.hud.has_coloring})",
        f"Mines:    total={state.hud.total_mines} rem={state.hud.remaining_mines} cells={state.hud.remaining_cells}",
    ]
    if state.hud.perfect_clears is not None:
        lines.append(
            f"Clears:   {state.hud.perfect_clears}/{state.hud.perfect_clears_target}"
        )
    if state.hud.puzzle_id:
        lines.append(f"PuzzleID: {state.hud.puzzle_id}")
    if state.finish_button is not None:
        fx, fy = state.finish_button.center
        lines.append(f"Finish:   yellow checkmark at ({fx}, {fy})")
    if state.dialog.kind.value != "NONE":
        lines.append(
            f"Dialog:   {state.dialog.kind.value} header={state.dialog.header_text!r} "
            f"buttons={list(state.dialog.buttons.keys())}"
        )
    if state.board is not None:
        lines.append(f"Board:    {state.board.rows}x{state.board.cols}")
        lines.append(state.board.to_ascii())
    if state.secondary_board is not None:
        sec_qual = board_target_qualifier("secondary", state)
        sec_suffix = f" ({sec_qual})" if sec_qual else ""
        lines.append(
            f"Secondary:{state.secondary_board.rows}x{state.secondary_board.cols}{sec_suffix}"
        )
        lines.append(state.secondary_board.to_ascii())
    if state.tertiary_board is not None:
        tert_qual = board_target_qualifier("tertiary", state)
        tert_suffix = f" ({tert_qual})" if tert_qual else ""
        lines.append(
            f"Tertiary: {state.tertiary_board.rows}x{state.tertiary_board.cols}{tert_suffix}"
        )
        lines.append(state.tertiary_board.to_ascii())
    return "\n".join(lines)


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.image)
    if not path.is_file():
        print(f"Error: file not found: {path}", file=sys.stderr)
        return 2
    im = Image.open(path)
    state = ScreenReader().read(im)
    print(_format_state(state))

    if state.dialog.kind == DialogKind.NONE:
        menu = detect_menu(im)
        if menu.kind != MenuScreenKind.UNKNOWN:
            eligible = sum(1 for e in menu.entries if e.status == MenuEntryStatus.ELIGIBLE)
            completed = sum(1 for e in menu.entries if e.status == MenuEntryStatus.COMPLETED)
            locked = sum(1 for e in menu.entries if e.status == MenuEntryStatus.LOCKED)
            hashtag_cnt = sum(1 for e in menu.entries if e.is_hashtag)
            hashtag_info = f", hashtag={hashtag_cnt}" if hashtag_cnt else ""
            shape = f" {menu.grid_shape[0]}x{menu.grid_shape[1]}" if menu.grid_shape else ""
            print(
                f"Menu:     {menu.kind.value}{shape} "
                f"(eligible={eligible}, completed={completed}, locked={locked}{hashtag_info})"
            )
            if menu.nav_sections:
                nav_elig = sum(1 for e in menu.nav_sections if e.status == MenuEntryStatus.ELIGIBLE)
                nav_comp = sum(1 for e in menu.nav_sections if e.status == MenuEntryStatus.COMPLETED)
                nav_lock = sum(1 for e in menu.nav_sections if e.status == MenuEntryStatus.LOCKED)
                nav_grid = sum(1 for e in menu.nav_sections if e.is_grid_nav)
                nav_sel = next((i for i, e in enumerate(menu.nav_sections) if e.selected), None)
                print(
                    f"Nav:      {len(menu.nav_sections)} sections "
                    f"(eligible={nav_elig}, completed={nav_comp}, locked={nav_lock}, "
                    f"grid_nav={nav_grid}, selected={nav_sel})"
                )

    if state.status == GameStatus.PLAYING and state.board is not None:
        solver = SolverEngine()
        try:
            moves = solver.find_forced_moves(state, find_all=True)
            print(f"\nForced moves ({len(moves)}):")
            for mv in moves:
                if mv.board_target == "tertiary":
                    tboard = state.tertiary_board
                    qual = board_target_qualifier("tertiary", state)
                    tag = f" [tert] ({qual})" if qual else " [tert]"
                elif mv.board_target == "secondary":
                    tboard = state.secondary_board
                    qual = board_target_qualifier("secondary", state)
                    tag = f" [sec] ({qual})" if qual else " [sec]"
                else:
                    tboard = state.board
                    tag = ""
                cx, cy = (
                    tboard.geometry.cell_center(mv.row, mv.col)
                    if tboard is not None and tboard.geometry
                    else (-1, -1)
                )
                print(
                    f"  - {mv.action.value:16s}{tag} ({mv.row}, {mv.col}) px=({cx}, {cy}) [{mv.reason}]"
                )
        except SolverError as exc:
            print(f"\nSolver: {exc}")
    return 0


def _cmd_capture(args: argparse.Namespace) -> int:
    try:
        backend = Win32Backend(
            class_name=args.window_class,
            caption=args.caption,
            game=args.game,
            abort_hotkey=None,
        )
    except Win32Error as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    im = backend.capture()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    print(f"Saved {im.size[0]}x{im.size[1]} screenshot to {out}")
    return 0


def _hotkey_spec(value: str) -> str | None:
    stripped = value.strip()
    if stripped.lower() in ("", "none", "off", "disable", "disabled"):
        return None
    try:
        parse_hotkey(stripped)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return stripped


def _bounded_int_1_20(value: str) -> int:
    try:
        ival = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer between 1 and 20, got {value!r}") from exc
    if not (1 <= ival <= 20):
        raise argparse.ArgumentTypeError(f"Value must be between 1 and 20, got {ival}")
    return ival


def _cmd_solve(args: argparse.Namespace) -> int:
    try:
        backend = Win32Backend(
            class_name=args.window_class,
            caption=args.caption,
            game=args.game,
            abort_hotkey=args.abort_hotkey,
        )
    except Win32Error as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    try:
        ctrl = SolverController(backend=backend)
        if args.fullauto:
            result = ctrl.run_fullauto(
                mode=args.mode,
                dry_run=args.dry_run,
                click_delay=args.click_delay,
                max_steps=args.max_steps,
                debug_dir=Path(args.debug_dir) if args.debug_dir else None,
            )
            print(
                f"\nResult: {result.outcome} "
                f"({result.nav_sections_visited} nav section(s), "
                f"{result.sections_attempted} attempted, {result.sections_completed} completed, "
                f"{result.sections_failed} failed, {result.puzzles_cleared} cleared) — {result.message}"
            )
            return 0 if result.outcome in ("PERFECT_CLEAR", "SOLVED", "DRY_RUN", "AUTOCOMPLETE_DONE", "FULLAUTO_DONE") else 1

        if args.autocomplete:
            result = ctrl.run_autocomplete(
                mode=args.mode,
                dry_run=args.dry_run,
                click_delay=args.click_delay,
                max_steps=args.max_steps,
                debug_dir=Path(args.debug_dir) if args.debug_dir else None,
            )
            print(
                f"\nResult: {result.outcome} "
                f"({result.sections_attempted} attempted, {result.sections_completed} completed, "
                f"{result.sections_failed} failed, {result.puzzles_cleared} cleared) — {result.message}"
            )
            return 0 if result.outcome in ("PERFECT_CLEAR", "SOLVED", "DRY_RUN", "AUTOCOMPLETE_DONE") else 1

        result = ctrl.run(
            mode=args.mode,
            dry_run=args.dry_run,
            click_delay=args.click_delay,
            max_steps=args.max_steps,
            debug_dir=Path(args.debug_dir) if args.debug_dir else None,
            solve_count=args.solve_count,
            solve_to=args.solve_to,
        )
        if result.last_state is not None:
            print(_format_state(result.last_state))
        cleared_info = f", {result.puzzles_cleared} cleared" if result.puzzles_cleared else ""
        print(f"\nResult: {result.outcome} ({result.steps} steps{cleared_info}) — {result.message}")
        if result.outcome == "DRY_RUN":
            for mv in result.moves_executed:
                if mv.board_target == "tertiary":
                    qual = board_target_qualifier("tertiary", result.last_state)
                    tag = f" [tert] ({qual})" if qual else " [tert]"
                elif mv.board_target == "secondary":
                    qual = board_target_qualifier("secondary", result.last_state)
                    tag = f" [sec] ({qual})" if qual else " [sec]"
                else:
                    tag = ""
                print(f"  - {mv.action.value:6s}{tag} ({mv.row}, {mv.col}) [{mv.reason}]")
        return 0 if result.outcome in ("PERFECT_CLEAR", "SOLVED", "DRY_RUN", "AUTOCOMPLETE_DONE") else 1
    finally:
        close_fn = getattr(backend, "close", None)
        if callable(close_fn):
            close_fn()


def _cmd_gui(_args: argparse.Namespace) -> int:
    from mv_solver.gui import main as gui_main

    return int(gui_main())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mv-solver",
        description="Deterministic solver for 14 Minesweeper Variants (1 and 2)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Analyze an offline screenshot")
    p_inspect.add_argument("image", help="Path to PNG/BMP screenshot")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_cap = sub.add_parser("capture", help="Capture a screenshot from the Windows game window")
    p_cap.add_argument("output", help="Destination PNG path")
    p_cap.add_argument("--window-class", default="Engine")
    cap_sel = p_cap.add_mutually_exclusive_group()
    cap_sel.add_argument(
        "-g",
        "--game",
        type=int,
        choices=[1, 2],
        default=None,
        help="Game version to target: 1 ('Minesweeper Variants') or 2 ('Minesweeper Variants 2'). Auto-detects if omitted.",
    )
    cap_sel.add_argument(
        "--caption",
        default=None,
        help="Explicit window caption to match (overrides auto-detection)",
    )
    p_cap.set_defaults(func=_cmd_capture)

    p_solve = sub.add_parser("solve", help="Run the live solver against the Windows game window")
    p_solve.add_argument("--dry-run", action="store_true", help="Deduce moves without clicking")
    p_solve.add_argument("--mode", choices=["single", "batch"], default="batch")
    p_solve.add_argument("--click-delay", type=float, default=0.15)
    p_solve.add_argument("--max-steps", type=int, default=200)
    p_solve.add_argument("--debug-dir", default=None)
    solve_target = p_solve.add_mutually_exclusive_group()
    solve_target.add_argument(
        "--solve-count",
        "--solve_count",
        dest="solve_count",
        type=_bounded_int_1_20,
        default=None,
        help="Perfect-clear N puzzles in a row (1..20), clicking 'Next Level' between puzzles",
    )
    solve_target.add_argument(
        "--solve-to",
        "--solve_to",
        dest="solve_to",
        type=_bounded_int_1_20,
        default=None,
        help="Keep solving until the lower-right perfect-solve counter reaches N (1..20)",
    )
    solve_target.add_argument(
        "--autocomplete",
        action="store_true",
        help="Autocomplete all eligible sections in the Level List or Grid menu",
    )
    solve_target.add_argument(
        "--fullauto",
        action="store_true",
        help="Autocomplete the current menu section, then automatically navigate to and autocomplete each remaining unsolved section",
    )
    p_solve.add_argument("--window-class", default="Engine")
    p_solve.add_argument(
        "--abort-hotkey",
        type=_hotkey_spec,
        default=DEFAULT_ABORT_HOTKEY,
        help=(
            f"Global hotkey to abort live solving even when the game window has focus "
            f"(default: {DEFAULT_ABORT_HOTKEY}; pass 'none' to disable)."
        ),
    )
    solve_sel = p_solve.add_mutually_exclusive_group()
    solve_sel.add_argument(
        "-g",
        "--game",
        type=int,
        choices=[1, 2],
        default=None,
        help="Game version to target: 1 ('Minesweeper Variants') or 2 ('Minesweeper Variants 2'). Auto-detects if omitted.",
    )
    solve_sel.add_argument(
        "--caption",
        default=None,
        help="Explicit window caption to match (overrides auto-detection)",
    )
    p_solve.set_defaults(func=_cmd_solve)

    p_gui = sub.add_parser("gui", help="Launch the Windows desktop GUI")
    p_gui.set_defaults(func=_cmd_gui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
