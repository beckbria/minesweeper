"""HUD and puzzle-tag recognition tests across all rules2/ board screenshots."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv_solver.models import RuleId
from mv_solver.vision.board_detector import normalize_canvas
from mv_solver.vision.hud import parse_hud

RULES2 = Path(__file__).resolve().parent.parent / "rules2"
UX = Path(__file__).resolve().parent.parent / "ux"

# Ground-truth (rules, total_mines, remaining_mines, remaining_cells, has_coloring)
EXPECTED_HUDS: dict[str, tuple[list[RuleId], int, int, int, bool]] = {
    "2a-board.png": ([RuleId.R2A], 10, 10, 21, False),
    "2b-board.png": ([RuleId.R2B], 10, 0, 0, False),
    "2bprime-board.png": ([RuleId.R2B_PRIME], 10, 10, 24, True),
    "2c-board.png": ([RuleId.R2C], 10, 9, 20, False),
    "2d-board.png": ([RuleId.R2D], 10, 10, 20, False),
    "2dprime-board.png": ([RuleId.R2D_PRIME], 10, 10, 20, False),
    "2e-board.png": ([RuleId.R2E], 14, 14, 28, False),
    "2ecaret-board.png": ([RuleId.R2E_CARET], 10, 10, 16, False),
    "2el-board.png": ([RuleId.R2E, RuleId.R2L], 10, 10, 14, False),
    "2eprime-board.png": ([RuleId.R2E_PRIME], 10, 10, 16, False),
    "2f-board.png": ([RuleId.R2F], 10, 10, 18, True),
    "2g-board.png": ([RuleId.R2G], 8, 8, 23, False),
    "2gprime-board.png": ([RuleId.R2G_PRIME], 9, 9, 23, False),
    "2h-board.png": ([RuleId.R2H], 10, 10, 23, False),
    "2i-board.png": ([RuleId.R2I], 10, 10, 19, False),
    "2l-board.png": ([RuleId.R2L], 14, 0, 0, False),
    "2lprime-board.png": ([RuleId.R2L_PRIME], 10, 10, 19, False),
    "2m-board.png": ([RuleId.R2M], 10, 10, 21, False),
    "2p-board.png": ([RuleId.R2P], 10, 10, 23, False),
    "2s-board.png": ([RuleId.R2S], 10, 10, 22, False),
    "2sprime-board.png": ([RuleId.R2S_PRIME], 10, 10, 20, False),
    "2t-board.png": ([RuleId.R2T], 12, 0, 0, False),
    "2u-board.png": ([RuleId.R2U], 10, 10, 20, False),
    "2w-board.png": ([RuleId.R2U_PRIME, RuleId.R2U], 10, 10, 21, False),
    "2x-board.png": ([RuleId.R2X], 10, 10, 22, True),
    "2xprime-board.png": ([RuleId.R2X_PRIME], 10, 10, 16, True),
    "2z-board.png": ([RuleId.R2Z], 10, 10, 21, True),
    "plus-board.png": ([RuleId.R2H, RuleId.R2P], 10, 0, 0, False),
    "plus-board2.png": ([RuleId.R2G, RuleId.R2X], 12, 0, 0, True),
    "v-board.png": ([RuleId.V], 10, 10, 18, False),
}


EXPECTED_PERFECT_CLEARS: dict[str, tuple[int, int]] = {
    "2a-board.png": (3, 10),
    "2b-board.png": (3, 10),
    "2bprime-board.png": (0, 10),
    "2c-board.png": (4, 10),
    "2d-board.png": (3, 10),
    "2dprime-board.png": (0, 10),
    "2e-board.png": (2, 10),
    "2ecaret-board.png": (0, 10),
    "2el-board.png": (0, 10),
    "2eprime-board.png": (0, 10),
    "2f-board.png": (3, 10),
    "2g-board.png": (3, 10),
    "2gprime-board.png": (0, 10),
    "2h-board.png": (3, 10),
    "2i-board.png": (0, 10),
    "2l-board.png": (2, 10),
    "2lprime-board.png": (0, 10),
    "2m-board.png": (3, 10),
    "2p-board.png": (3, 10),
    "2s-board.png": (3, 10),
    "2sprime-board.png": (0, 10),
    "2t-board.png": (3, 10),
    "2u-board.png": (0, 10),
    "2w-board.png": (0, 10),
    "2x-board.png": (5, 10),
    "2xprime-board.png": (0, 10),
    "2z-board.png": (0, 10),
    "plus-board.png": (3, 10),
    "plus-board2.png": (3, 10),
    "v-board.png": (10, 10),
    "failure.png": (3, 10),
    "perfectclear.png": (4, 10),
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
                exp_pc, exp_target = EXPECTED_PERFECT_CLEARS[fname]
                self.assertEqual(hud.perfect_clears, exp_pc, f"raw={hud.raw_lines}")
                self.assertEqual(hud.perfect_clears_target, exp_target, f"raw={hud.raw_lines}")

    def test_perfect_clear_counter_dialogs_and_multiresolution(self) -> None:
        sizes = [(1280, 720), (1920, 1080), (3840, 2160)]
        for fname, (exp_pc, exp_target) in EXPECTED_PERFECT_CLEARS.items():
            img_dir = UX if fname in ("failure.png", "perfectclear.png") else RULES2
            base_im = Image.open(img_dir / fname).convert("RGB")
            with self.subTest(file=fname, size=base_im.size):
                canvas, _, _ = normalize_canvas(base_im)
                hud = parse_hud(canvas)
                self.assertEqual((hud.perfect_clears, hud.perfect_clears_target), (exp_pc, exp_target), f"raw={hud.raw_lines}")
            for sz in sizes:
                if fname not in ("2g-board.png", "2e-board.png", "2x-board.png", "v-board.png", "perfectclear.png", "failure.png"):
                    continue
                with self.subTest(file=fname, size=sz):
                    scaled = base_im.resize(sz, Image.Resampling.LANCZOS)
                    canvas, _, _ = normalize_canvas(scaled)
                    hud = parse_hud(canvas)
                    self.assertEqual((hud.perfect_clears, hud.perfect_clears_target), (exp_pc, exp_target), f"raw={hud.raw_lines}")

    def test_dimmed_yellow_perfect_clear_counter(self) -> None:
        im = Image.open(RULES2 / "v-board.png").convert("RGB")
        dimmed = im.point(lambda p: int(p * 0.60))
        for sz in [None, (1280, 720), (1920, 1080)]:
            test_im = dimmed if sz is None else dimmed.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or dimmed.size):
                hud = parse_hud(test_im)
                self.assertEqual((hud.perfect_clears, hud.perfect_clears_target), (10, 10), f"raw={hud.raw_lines}")

    def test_obstructed_perfect_clear_counter_returns_none(self) -> None:
        """A Steam achievement popup covering the lower-right corner must return perfect_clears=None."""
        from PIL import ImageDraw

        im = Image.open(RULES2 / "v-board.png").convert("RGB")
        w, h = im.size
        # Overlay a Steam-like dark-slate notification card in the lower-right corner
        ImageDraw.Draw(im).rectangle(
            (int(w * 0.76), int(h * 0.85), w, h),
            fill=(38, 44, 54),
            outline=(90, 105, 125),
            width=3,
        )
        hud = parse_hud(im)
        self.assertIsNone(hud.perfect_clears)
        self.assertIsNone(hud.perfect_clears_target)

    def test_multiresolution_hud(self) -> None:
        files = [
            "2g-board.png",
            "plus-board.png",
            "plus-board2.png",
            "v-board.png",
            "2h-board.png",
            "2xprime-board.png",
            "2i-board.png",
            "2dprime-board.png",
            "2eprime-board.png",
            "2z-board.png",
            "2gprime-board.png",
            "2sprime-board.png",
            "2bprime-board.png",
            "2ecaret-board.png",
            "2lprime-board.png",
            "2u-board.png",
            "2w-board.png",
            "2el-board.png",
        ]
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
