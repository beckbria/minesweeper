"""Tests for letterbox/pillarbox black-region filtering in normalize_canvas and vision."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image

from mv_solver.controller import SolverController
from mv_solver.models import DialogKind, GameStatus, MenuScreenKind, RuleId
from mv_solver.vision.board_detector import normalize_canvas
from mv_solver.vision.dialog import has_modal_dialog
from mv_solver.vision.menu import detect_exit_button, detect_menu
from mv_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"
UX = Path(__file__).resolve().parent.parent / "ux"


def _embed_centered_16x9(
    im: Image.Image,
    win_w: int,
    win_h: int,
) -> tuple[Image.Image, int, int, int, int]:
    """Place a 16:9-scaled copy of `im` centered inside a black `(win_w, win_h)` frame."""
    aspect = 16.0 / 9.0
    if win_w / win_h < aspect:
        vw = win_w
        vh = int(round(win_w / aspect))
    else:
        vh = win_h
        vw = int(round(win_h * aspect))
    ox = (win_w - vw) // 2
    oy = (win_h - vh) // 2
    scaled = im.convert("RGB").resize((vw, vh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (win_w, win_h), (0, 0, 0))
    canvas.paste(scaled, (ox, oy))
    return canvas, ox, oy, vw, vh


class _StaticBackend:
    """Minimal mock backend returning a fixed screenshot."""

    def __init__(self, frame: Image.Image) -> None:
        self.frame = frame
        self.clicks: list[tuple[int, int, str]] = []

    def capture(self) -> Image.Image:
        return self.frame

    def click(self, x: int, y: int, button: str) -> None:
        self.clicks.append((x, y, button))

    def should_abort(self) -> bool:
        return False


class TestCanvasAspectNormalization(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = ScreenReader()

    def test_letterbox_and_pillarbox_crop_geometry(self) -> None:
        base = Image.open(RULES2 / "2g-board.png").convert("RGB")
        window_sizes = [
            (908, 1024),   # Narrow tall half-screen window (letterboxed)
            (1024, 768),   # 4:3 (letterboxed)
            (1920, 1200),  # 16:10 (letterboxed)
            (1080, 1920),  # Portrait 9:16 (letterboxed)
            (1920, 1010),  # Maximized 1080p with taskbar/titlebar (pillarboxed)
            (2560, 1080),  # 21:9 ultrawide (pillarboxed)
            (3840, 1080),  # 32:9 super-ultrawide (pillarboxed)
        ]
        for ww, wh in window_sizes:
            with self.subTest(window=(ww, wh)):
                framed, exp_ox, exp_oy, exp_w, exp_h = _embed_centered_16x9(base, ww, wh)
                norm, ox, oy = normalize_canvas(framed)
                self.assertEqual((ox, oy), (exp_ox, exp_oy))
                self.assertEqual(norm.size, (exp_w, exp_h))

    def test_title_bar_combined_with_letterbox_and_pillarbox(self) -> None:
        base = Image.open(RULES2 / "2b-board.png").convert("RGB")
        bar_h = 36
        for ww, wh in [(908, 1024), (2560, 1080)]:
            with self.subTest(window=(ww, wh)):
                framed, exp_ox, exp_oy, exp_w, exp_h = _embed_centered_16x9(base, ww, wh)
                with_bar = Image.new("RGB", (ww, wh + bar_h), (220, 220, 220))
                with_bar.paste(framed, (0, bar_h))

                norm, ox, oy = normalize_canvas(with_bar)
                self.assertEqual(norm.size, (exp_w, exp_h))
                self.assertEqual((ox, oy), (exp_ox, bar_h + exp_oy))

                st = self.reader.read(with_bar)
                self.assertEqual(st.status, GameStatus.SOLVED)
                self.assertEqual(st.canvas_offset, (exp_ox, bar_h + exp_oy))
                self.assertEqual((st.hud.perfect_clears, st.hud.perfect_clears_target), (3, 10))
                self.assertIsNotNone(st.next_button)
                assert st.next_button is not None
                # Center of shifted Next button must lie on the yellow button in with_bar
                nx, ny = st.next_button.center
                self.assertGreaterEqual(nx, exp_ox)
                self.assertGreaterEqual(ny, bar_h + exp_oy)

    def test_non_letterboxed_and_blank_images_untouched(self) -> None:
        # Cropped non-16:9 rule image (non-black across full width) must not be cropped
        rule_im = Image.open(RULES2 / "2h-rule.png").convert("RGB")
        norm_rule, ox, oy = normalize_canvas(rule_im)
        self.assertEqual((ox, oy), (0, 0))
        self.assertEqual(norm_rule.size, rule_im.size)

        # Synthetic non-black square image (with black row 0 so title-bar trim doesn't trigger,
        # but content inside the top/bottom letterbox strips) must not be letterbox-cropped.
        filled_sq = Image.new("RGB", (600, 600), (0, 0, 0))
        filled_sq.paste(Image.new("RGB", (560, 560), (60, 60, 60)), (20, 20))
        norm_sq, ox, oy = normalize_canvas(filled_sq)
        self.assertEqual((ox, oy), (0, 0))
        self.assertEqual(norm_sq.size, (600, 600))

        # All-black non-16:9 images must remain untouched
        for sz in [(908, 1024), (2560, 1080)]:
            blank = Image.new("RGB", sz, (0, 0, 0))
            norm_b, ox, oy = normalize_canvas(blank)
            self.assertEqual((ox, oy), (0, 0))
            self.assertEqual(norm_b.size, sz)

    def test_reader_boards_hud_and_coordinates_shifted(self) -> None:
        cases = [
            ("2g-board.png", [RuleId.R2G], (3, 10), GameStatus.PLAYING, False),
            ("2e-board.png", [RuleId.R2E], (2, 10), GameStatus.PLAYING, True),
            ("2b-board.png", [RuleId.R2B], (3, 10), GameStatus.SOLVED, False),
        ]
        for fname, exp_rules, exp_pc, exp_status, has_sec in cases:
            base = Image.open(RULES2 / fname).convert("RGB")
            for ww, wh in [(908, 1024), (1920, 1200), (2560, 1080)]:
                with self.subTest(file=fname, window=(ww, wh)):
                    framed, ox, oy, vw, vh = _embed_centered_16x9(base, ww, wh)
                    sub = framed.crop((ox, oy, ox + vw, oy + vh))
                    st_sub = self.reader.read(sub)
                    st = self.reader.read(framed)

                    self.assertEqual(st.status, exp_status)
                    self.assertEqual(st.canvas_offset, (ox, oy))
                    self.assertEqual(st.image_size, (ww, wh))
                    self.assertEqual(st.hud.rules, exp_rules)
                    self.assertEqual(
                        (st.hud.perfect_clears, st.hud.perfect_clears_target),
                        exp_pc,
                    )
                    self.assertIsNotNone(st.board)
                    assert st.board is not None and st_sub.board is not None
                    assert st.board.geometry is not None and st_sub.board.geometry is not None
                    self.assertEqual(
                        st.board.geometry.cell_center(0, 0),
                        (
                            st_sub.board.geometry.cell_center(0, 0)[0] + ox,
                            st_sub.board.geometry.cell_center(0, 0)[1] + oy,
                        ),
                    )
                    if has_sec:
                        self.assertIsNotNone(st.secondary_board)
                        assert (
                            st.secondary_board is not None
                            and st.secondary_board.geometry is not None
                            and st_sub.secondary_board is not None
                            and st_sub.secondary_board.geometry is not None
                        )
                        self.assertEqual(
                            st.secondary_board.geometry.cell_center(0, 0),
                            (
                                st_sub.secondary_board.geometry.cell_center(0, 0)[0] + ox,
                                st_sub.secondary_board.geometry.cell_center(0, 0)[1] + oy,
                            ),
                        )
                    if exp_status == GameStatus.SOLVED:
                        self.assertIsNotNone(st.next_button)
                        assert st.next_button is not None and st_sub.next_button is not None
                        self.assertEqual(
                            st.next_button,
                            st_sub.next_button.offset(ox, oy),
                        )

                    # Top-right exit button must also be detected and offset accurately
                    exit_sub = detect_exit_button(sub)
                    exit_framed = detect_exit_button(framed)
                    self.assertIsNotNone(exit_sub)
                    self.assertIsNotNone(exit_framed)
                    assert exit_sub is not None and exit_framed is not None
                    self.assertEqual(exit_framed, exit_sub.offset(ox, oy))

    def test_dialogs_and_menus_shifted(self) -> None:
        dialog_cases = [
            ("perfectclear.png", GameStatus.PERFECT_CLEAR, DialogKind.PERFECT_CLEAR, "Next Level", (4, 10)),
            ("failure.png", GameStatus.FAILURE, DialogKind.FAILURE, "Undo", (3, 10)),
            ("rules-start-dialog.png", GameStatus.RULES_START, DialogKind.RULES_START, "Start", None),
            ("rules-combo-dialog.png", GameStatus.RULE_COMBO, DialogKind.RULE_COMBO, "OK", (4, 10)),
        ]
        for fname, exp_status, exp_kind, btn_name, exp_pc in dialog_cases:
            base = Image.open(UX / fname).convert("RGB")
            for ww, wh in [(908, 1024), (2560, 1080)]:
                with self.subTest(dialog=fname, window=(ww, wh)):
                    framed, ox, oy, vw, vh = _embed_centered_16x9(base, ww, wh)
                    sub = framed.crop((ox, oy, ox + vw, oy + vh))
                    st_sub = self.reader.read(sub)
                    st = self.reader.read(framed)

                    self.assertTrue(has_modal_dialog(normalize_canvas(framed)[0]))
                    self.assertEqual(st.status, exp_status)
                    self.assertEqual(st.dialog.kind, exp_kind)
                    self.assertEqual(st.canvas_offset, (ox, oy))
                    self.assertIn(btn_name, st.dialog.buttons)
                    self.assertEqual(
                        st.dialog.buttons[btn_name],
                        st_sub.dialog.buttons[btn_name].offset(ox, oy),
                    )
                    if exp_pc is not None:
                        self.assertEqual(
                            (st.hud.perfect_clears, st.hud.perfect_clears_target),
                            exp_pc,
                        )

        menu_cases = [
            ("level-list-unsolved.png", MenuScreenKind.LEVEL_LIST, 61),
            ("grid-unsolved.png", MenuScreenKind.GRID, 143),
            ("mv2-levels0.png", MenuScreenKind.LEVEL_LIST, 81),
            ("mv2-levels1.png", MenuScreenKind.LEVEL_LIST, 28),
            ("mv2-levels2.png", MenuScreenKind.LEVEL_LIST, 81),
            ("mv2-grid.png", MenuScreenKind.GRID, 209),
            ("mv2-grid2.png", MenuScreenKind.GRID, 154),
        ]
        for fname, exp_kind, exp_count in menu_cases:
            base = Image.open(UX / fname).convert("RGB")
            for ww, wh in [(908, 1024), (2560, 1080)]:
                with self.subTest(menu=fname, window=(ww, wh)):
                    framed, ox, oy, vw, vh = _embed_centered_16x9(base, ww, wh)
                    sub = framed.crop((ox, oy, ox + vw, oy + vh))
                    ms_sub = detect_menu(sub)
                    ms = detect_menu(framed)

                    self.assertEqual(ms.kind, exp_kind)
                    self.assertEqual(ms.canvas_offset, (ox, oy))
                    self.assertEqual(len(ms.entries), exp_count)
                    self.assertEqual(
                        ms.entries[0].rect,
                        ms_sub.entries[0].rect.offset(ox, oy),
                    )

    def test_solve_to_succeeds_on_letterboxed_resolution(self) -> None:
        # Reproduces the exact solve_to failure when a solved board is letterboxed to 908x1024
        base = Image.open(RULES2 / "2b-board.png").convert("RGB")
        framed, _ox, _oy, _vw, _vh = _embed_centered_16x9(base, 908, 1024)
        backend = _StaticBackend(framed)
        ctrl = SolverController(backend=backend)
        res = ctrl.run(solve_to=3)
        self.assertEqual(res.outcome, "PERFECT_CLEAR")
        self.assertIn("already at 3", res.message)
        self.assertEqual(backend.clicks, [])


if __name__ == "__main__":
    unittest.main()
