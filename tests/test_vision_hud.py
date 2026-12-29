"""HUD and puzzle-tag recognition tests across all rules2/ board screenshots."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv2_solver.models import RuleId
from mv2_solver.vision.board_detector import normalize_canvas
from mv2_solver.vision.hud import parse_hud

RULES2 = Path(__file__).resolve().parent.parent / "rules2"

# Ground-truth (rules, total_mines, remaining_mines, remaining_cells, has_coloring)
EXPECTED_HUDS: dict[str, tuple[list[RuleId], int, int, int, bool]] = {
    "2a-board.png": ([RuleId.R2A], 10, 10, 21, False),
    "2b-board.png": ([RuleId.R2B], 10, 0, 0, False),
    "2c-board.png": ([RuleId.R2C], 10, 9, 20, False),
    "2d-board.png": ([RuleId.R2D], 10, 10, 20, False),
    "2e-board.png": ([RuleId.R2E], 14, 14, 28, False),
    "2f-board.png": ([RuleId.R2F], 10, 10, 18, True),
    "2g-board.png": ([RuleId.R2G], 8, 8, 23, False),
    "2h-board.png": ([RuleId.R2H], 10, 10, 23, False),
    "2l-board.png": ([RuleId.R2L], 14, 0, 0, False),
    "2m-board.png": ([RuleId.R2M], 10, 10, 21, False),
    "2p-board.png": ([RuleId.R2P], 10, 10, 23, False),
    "2s-board.png": ([RuleId.R2S], 10, 10, 22, False),
    "2t-board.png": ([RuleId.R2T], 12, 0, 0, False),
    "2x-board.png": ([RuleId.R2X], 10, 10, 22, True),
    "plus-board.png": ([RuleId.R2H, RuleId.R2P], 10, 0, 0, False),
    "plus-board2.png": ([RuleId.R2G, RuleId.R2X], 12, 0, 0, True),
    "v-board.png": ([RuleId.V], 10, 10, 18, False),
}


class TestVisionHud(unittest.TestCase):
    def test_all_boards_native_resolution(self) -> None:
        for fname, (rules, total, rem_m, rem_c, coloring) in EXPECTED_HUDS.items():
            with self.subTest(file=fname):
                im, _, _ = normalize_canvas(Image.open(RULES2 / fname))
                hud = parse_hud(im)
                self.assertEqual(hud.rules, rules, f"raw={hud.raw_lines}")
                self.assertEqual(hud.total_mines, total, f"raw={hud.raw_lines}")
                self.assertEqual(hud.remaining_mines, rem_m, f"raw={hud.raw_lines}")
                self.assertEqual(hud.remaining_cells, rem_c, f"raw={hud.raw_lines}")
                self.assertEqual(hud.has_coloring, coloring, f"raw={hud.raw_lines}")

    def test_multiresolution_hud(self) -> None:
        files = ["2g-board.png", "plus-board.png", "plus-board2.png", "v-board.png", "2h-board.png"]
        sizes = [(1280, 720), (1920, 1080), (3840, 2160)]
        for fname in files:
            rules, total, rem_m, rem_c, coloring = EXPECTED_HUDS[fname]
            base_im = Image.open(RULES2 / fname).convert("RGB")
            for sz in sizes:
                with self.subTest(file=fname, size=sz):
                    scaled = base_im.resize(sz, Image.Resampling.LANCZOS)
                    canvas, _, _ = normalize_canvas(scaled)
                    hud = parse_hud(canvas)
                    self.assertEqual(hud.rules, rules, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.total_mines, total, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.remaining_mines, rem_m, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.remaining_cells, rem_c, f"raw={hud.raw_lines}")
                    self.assertEqual(hud.has_coloring, coloring, f"raw={hud.raw_lines}")


if __name__ == "__main__":
    unittest.main()
