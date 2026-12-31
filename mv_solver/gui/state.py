"""Tk-free configuration, validation, and controller dispatch for the GUI."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from mv_solver.controller import RunResult, SolverController


class GameTarget(str, Enum):
    AUTO = "auto"
    MV1 = "1"
    MV2 = "2"

    def to_game_arg(self) -> int | None:
        if self == GameTarget.MV1:
            return 1
        if self == GameTarget.MV2:
            return 2
        return None


class RunMode(str, Enum):
    SINGLE = "single"
    SOLVE_N = "solve_n"
    SOLVE_TO_N = "solve_to_n"
    AUTOCOMPLETE = "autocomplete"
    FULLAUTO = "fullauto"


RUN_MODE_LABELS: dict[RunMode, str] = {
    RunMode.SINGLE: "Solve single puzzle",
    RunMode.SOLVE_N: "Solve N puzzles",
    RunMode.SOLVE_TO_N: "Solve to N clears",
    RunMode.AUTOCOMPLETE: "Automatically solve page (Level List / Grid)",
    RunMode.FULLAUTO: "Fully automatic (all unsolved pages)",
}

SUCCESS_OUTCOMES: frozenset[str] = frozenset(
    {"PERFECT_CLEAR", "SOLVED", "DRY_RUN", "AUTOCOMPLETE_DONE", "FULLAUTO_DONE"}
)


@dataclass(frozen=True)
class RunConfig:
    game: GameTarget = GameTarget.AUTO
    run_mode: RunMode = RunMode.SINGLE
    count: int = 5
    target_clears: int = 10
    click_mode: str = "batch"
    click_delay: float = 0.15
    max_steps: int = 200
    dry_run: bool = False
    debug_dir: Path | None = None
    window_class: str = "Engine"


def _validate_bounded_int(name: str, value: int, lo: int = 1, hi: int = 20) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise ValueError(f"{name} must be an integer between {lo} and {hi}, got {value!r}.")


def validate_config(config: RunConfig) -> None:
    """Validate a `RunConfig`, raising `ValueError` with a clear message on bad inputs."""
    if not isinstance(config.game, GameTarget):
        raise ValueError(f"Unsupported game target: {config.game!r}")
    if not isinstance(config.run_mode, RunMode):
        raise ValueError(f"Unsupported run mode: {config.run_mode!r}")
    if config.click_mode not in ("single", "batch"):
        raise ValueError(f"click_mode must be 'single' or 'batch', got {config.click_mode!r}.")
    if isinstance(config.click_delay, bool) or config.click_delay < 0:
        raise ValueError(f"click_delay must be >= 0, got {config.click_delay!r}.")
    if isinstance(config.max_steps, bool) or not isinstance(config.max_steps, int) or config.max_steps < 1:
        raise ValueError(f"max_steps must be an integer >= 1, got {config.max_steps!r}.")

    if config.run_mode == RunMode.SOLVE_N:
        _validate_bounded_int("Solve count (N)", config.count, 1, 20)
    elif config.run_mode == RunMode.SOLVE_TO_N:
        _validate_bounded_int("Target clears (N)", config.target_clears, 1, 20)


def dispatch_run(ctrl: SolverController, config: RunConfig) -> RunResult:
    """Validate `config` and invoke the corresponding `SolverController` method."""
    validate_config(config)
    common = {
        "mode": config.click_mode,
        "dry_run": config.dry_run,
        "click_delay": config.click_delay,
        "max_steps": config.max_steps,
        "debug_dir": config.debug_dir,
    }
    if config.run_mode == RunMode.FULLAUTO:
        return ctrl.run_fullauto(**common)
    if config.run_mode == RunMode.AUTOCOMPLETE:
        return ctrl.run_autocomplete(**common)
    if config.run_mode == RunMode.SOLVE_N:
        return ctrl.run(**common, solve_count=config.count, solve_to=None)
    if config.run_mode == RunMode.SOLVE_TO_N:
        return ctrl.run(**common, solve_count=None, solve_to=config.target_clears)
    return ctrl.run(**common, solve_count=None, solve_to=None)


def format_run_summary(config: RunConfig, result: RunResult) -> str:
    """Format a concise one-line summary matching CLI output conventions."""
    if config.run_mode == RunMode.FULLAUTO:
        return (
            f"Result: {result.outcome} "
            f"({result.nav_sections_visited} nav section(s), "
            f"{result.sections_attempted} attempted, {result.sections_completed} completed, "
            f"{result.sections_failed} failed, {result.puzzles_cleared} cleared) — {result.message}"
        )
    if config.run_mode == RunMode.AUTOCOMPLETE:
        return (
            f"Result: {result.outcome} "
            f"({result.sections_attempted} attempted, {result.sections_completed} completed, "
            f"{result.sections_failed} failed, {result.puzzles_cleared} cleared) — {result.message}"
        )
    cleared_info = f", {result.puzzles_cleared} cleared" if result.puzzles_cleared else ""
    return f"Result: {result.outcome} ({result.steps} steps{cleared_info}) — {result.message}"
