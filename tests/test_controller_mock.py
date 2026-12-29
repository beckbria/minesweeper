"""Mocked end-to-end SolverController tests."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from mv2_solver.controller import SolverController
from mv2_solver.models import (
    Action,
    Board,
    Cell,
    CellState,
    DialogInfo,
    DialogKind,
    GameState,
    GameStatus,
    GridGeometry,
    HudInfo,
    RuleId,
)

RULES2 = Path(__file__).resolve().parent.parent / "rules2"


class _FakeBackend:
    """In-memory game simulator with distinct images per board state."""

    def __init__(self, rows: int, cols: int, mines: set[tuple[int, int]], init_rev: set[tuple[int, int]]) -> None:
        self.rows = rows
        self.cols = cols
        self.mines = mines
        self.revealed = set(init_rev)
        self.flagged: set[tuple[int, int]] = set()
        self.failed = False
        self.clicks: list[tuple[int, int, str]] = []
        self.geom = GridGeometry(
            rows=rows,
            cols=cols,
            x_lines=[100 + c * 100 for c in range(cols + 1)],
            y_lines=[100 + r * 100 for r in range(rows + 1)],
        )

    def _frame_key(self) -> int:
        return hash((frozenset(self.revealed), frozenset(self.flagged), self.failed)) & 0xFFFFFF

    def capture(self) -> Image.Image:
        # Encode current state into a tiny RGB image so frame-diff detects changes
        key = self._frame_key()
        im = Image.new("RGB", (800, 700), (key & 0xFF, (key >> 8) & 0xFF, (key >> 16) & 0xFF))
        self._last_state = self.build_state()
        return im

    def build_state(self) -> GameState:
        if self.failed:
            return GameState(
                status=GameStatus.FAILURE,
                dialog=DialogInfo(kind=DialogKind.FAILURE, header_text="You clicked a mine!"),
                hud=HudInfo(rules=[RuleId.R2G], total_mines=len(self.mines)),
            )
        if len(self.revealed) + len(self.flagged) == self.rows * self.cols:
            return GameState(
                status=GameStatus.PERFECT_CLEAR,
                dialog=DialogInfo(kind=DialogKind.PERFECT_CLEAR, header_text="Perfect clear!"),
                hud=HudInfo(
                    rules=[RuleId.R2G],
                    total_mines=len(self.mines),
                    remaining_mines=0,
                    remaining_cells=0,
                ),
            )
        cells = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                if (r, c) in self.flagged:
                    row.append(Cell(r, c, CellState.FLAG))
                elif (r, c) in self.revealed:
                    cnt = sum(
                        1
                        for dr in (-1, 0, 1)
                        for dc in (-1, 0, 1)
                        if (dr or dc) and (r + dr, c + dc) in self.mines
                    )
                    row.append(Cell(r, c, CellState.CLUE, clue_value=cnt))
                else:
                    row.append(Cell(r, c, CellState.UNREVEALED))
            cells.append(row)
        hud = HudInfo(
            rules=[RuleId.R2G],
            total_mines=len(self.mines),
            remaining_mines=len(self.mines) - len(self.flagged),
            remaining_cells=self.rows * self.cols - len(self.revealed) - len(self.flagged),
        )
        return GameState(
            status=GameStatus.PLAYING,
            dialog=DialogInfo(),
            hud=hud,
            board=Board(self.rows, self.cols, cells, geometry=self.geom),
        )

    def click(self, x: int, y: int, button: str) -> None:
        self.clicks.append((x, y, button))
        c = (x - 100) // 100
        r = (y - 100) // 100
        if button == "left":
            if (r, c) in self.mines:
                self.failed = True
            else:
                self.revealed.add((r, c))
        elif button == "right":
            if (r, c) in self.flagged:
                self.flagged.remove((r, c))
            else:
                self.flagged.add((r, c))

    def should_abort(self) -> bool:
        return False


class _FakeReader:
    def __init__(self, backend: _FakeBackend) -> None:
        self.backend = backend

    def read(self, _im: Image.Image) -> GameState:
        return self.backend.build_state()


class TestControllerMock(unittest.TestCase):
    def test_controller_plays_2g_to_perfect_clear(self) -> None:
        mines = {(0, 1), (1, 0), (1, 1), (2, 1), (3, 2), (3, 3), (4, 2), (4, 3)}
        init_rev = {(0, 3), (2, 0), (2, 3), (4, 0), (4, 4)}
        backend = _FakeBackend(5, 5, mines, init_rev)
        ctrl = SolverController(backend=backend, reader=_FakeReader(backend))
        with self.assertLogs("mv2_solver.controller", level="INFO") as logs:
            result = ctrl.run(mode="batch", click_delay=0.0, frame_wait_timeout=0.1)
        self.assertEqual(result.outcome, "PERFECT_CLEAR")
        self.assertFalse(backend.failed)
        self.assertEqual(backend.flagged, mines)
        joined = "\n".join(logs.output)
        self.assertIn("Initial board:", joined)
        self.assertIn("Board update", joined)

    def test_controller_stops_on_failure_dialog_real_screenshot(self) -> None:
        fail_im = Image.open(RULES2 / "failure.png")

        class _StaticFailBackend:
            def __init__(self) -> None:
                self.clicks = 0

            def capture(self) -> Image.Image:
                return fail_im

            def click(self, _x: int, _y: int, _b: str) -> None:
                self.clicks += 1

            def should_abort(self) -> bool:
                return False

        backend = _StaticFailBackend()
        ctrl = SolverController(backend=backend)
        result = ctrl.run(mode="single", click_delay=0.0)
        self.assertEqual(result.outcome, "FAILURE")
        self.assertEqual(backend.clicks, 0)


if __name__ == "__main__":
    unittest.main()
