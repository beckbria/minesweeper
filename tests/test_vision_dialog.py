"""Dialog and solved-state detection tests across native and rescaled resolutions."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from mv_solver.models import DialogKind, GameStatus, MenuScreenKind
from mv_solver.vision.dialog import (
    has_modal_dialog,
    is_finish_button_yellow,
    is_next_button_yellow,
)
from mv_solver.vision.menu import detect_menu
from mv_solver.vision.reader import ScreenReader

RULES2 = Path(__file__).resolve().parent.parent / "rules2"
UX = Path(__file__).resolve().parent.parent / "ux"


class TestVisionDialog(unittest.TestCase):
    def setUp(self) -> None:
        self.reader = ScreenReader()

    def test_failure_dialog_native_and_rescaled(self) -> None:
        base = Image.open(UX / "failure.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.FAILURE)
                self.assertEqual(st.dialog.kind, DialogKind.FAILURE)
                self.assertIn("Undo", st.dialog.buttons)
                self.assertIn("Restart", st.dialog.buttons)

    def test_perfect_clear_dialog_native_and_rescaled(self) -> None:
        base = Image.open(UX / "perfectclear.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080), (3840, 2160)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.PERFECT_CLEAR)
                self.assertEqual(st.dialog.kind, DialogKind.PERFECT_CLEAR)
                self.assertIn("Next Level", st.dialog.buttons)
                self.assertIn("Restart", st.dialog.buttons)
                self.assertIn("Back", st.dialog.buttons)
                nxt = st.dialog.buttons["Next Level"]
                rst = st.dialog.buttons["Restart"]
                bck = st.dialog.buttons["Back"]
                self.assertLessEqual(abs(nxt.y - rst.y), 2)
                self.assertLessEqual(abs(nxt.h - rst.h), 2)
                self.assertLessEqual(abs(nxt.h - bck.h), 2)
                self.assertGreater(nxt.h, im.size[1] * 0.04)
                self.assertIsNotNone(st.dialog.close_button)
                assert st.dialog.close_button is not None
                assert st.dialog.modal_rect is not None
                cb_cx, cb_cy = st.dialog.close_button.center
                m = st.dialog.modal_rect
                self.assertGreaterEqual((cb_cx - m.x) / m.w, 0.94)
                self.assertLessEqual((cb_cx - m.x) / m.w, 0.99)
                self.assertGreaterEqual((cb_cy - m.y) / m.h, 0.04)
                self.assertLessEqual((cb_cy - m.y) / m.h, 0.13)

    def test_perfect_clear_modal_ignores_protruding_board_bottom_border(self) -> None:
        """Wide dual/single boards protruding below the modal must not shift bot_y or hide buttons."""
        base = Image.open(UX / "perfectclear.png").convert("RGB")
        native = self.reader.read(base)
        assert native.dialog.modal_rect is not None
        w, h = base.size

        # Case 1: Dual-board bottom border below modal (y ≈ 0.877) with >70% gray width across two halves
        dual = base.copy()
        draw = ImageDraw.Draw(dual)
        protrude_y = int(h * 0.877)
        # Left board [0.125w..0.48w] + right board [0.52w..0.875w] = 0.71w total in mid-gray 100..175
        draw.rectangle((int(w * 0.125), protrude_y - 2, int(w * 0.48), protrude_y + 2), fill=(135, 135, 135))
        draw.rectangle((int(w * 0.52), protrude_y - 2, int(w * 0.875), protrude_y + 2), fill=(135, 135, 135))
        # Case 2: Wide single-board bottom border below modal [0.12w..0.88w] (0.76w wide, narrower than modal)
        single = base.copy()
        ImageDraw.Draw(single).rectangle(
            (int(w * 0.12), protrude_y - 2, int(w * 0.88), protrude_y + 2),
            fill=(135, 135, 135),
        )

        for label, im in [("dual_board", dual), ("single_board", single)]:
            with self.subTest(case=label):
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.PERFECT_CLEAR)
                self.assertEqual(st.dialog.modal_rect, native.dialog.modal_rect)
                self.assertIn("Next Level", st.dialog.buttons)
                self.assertIn("Restart", st.dialog.buttons)
                self.assertIn("Back", st.dialog.buttons)
                self.assertIsNotNone(st.dialog.close_button)

        # Verify title-bar offset shifts close_button along with buttons and modal_rect
        bar_h = 40
        with_bar = Image.new("RGB", (w, h + bar_h), (220, 220, 220))
        with_bar.paste(dual, (0, bar_h))
        st_bar = self.reader.read(with_bar)
        assert native.dialog.close_button is not None
        assert st_bar.dialog.close_button is not None
        self.assertEqual(st_bar.dialog.close_button.y, native.dialog.close_button.y + bar_h)

    def test_rules_start_dialog_native_and_rescaled(self) -> None:
        base = Image.open(UX / "rules-start-dialog.png").convert("RGB")
        for sz in [None, (1280, 720), (1920, 1080), (3840, 2160)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.RULES_START)
                self.assertEqual(st.dialog.kind, DialogKind.RULES_START)
                self.assertIn("Start", st.dialog.buttons)
                self.assertIsNotNone(st.dialog.modal_rect)
                btn = st.dialog.buttons["Start"]
                modal = st.dialog.modal_rect
                assert modal is not None
                rel_x = (btn.x - modal.x) / max(1, modal.w)
                self.assertGreaterEqual(rel_x, 0.75)
                self.assertGreater(btn.h, im.size[1] * 0.04)

    def test_rules_start_dialog_varying_text_and_window_title_bar(self) -> None:
        base = Image.open(UX / "rules-start-dialog.png").convert("RGB")
        native = self.reader.read(base)
        self.assertEqual(native.dialog.kind, DialogKind.RULES_START)
        native_start = native.dialog.buttons["Start"]

        # Mask out the interior rules text with the modal background color
        masked = base.copy()
        draw = ImageDraw.Draw(masked)
        modal = native.dialog.modal_rect
        assert modal is not None
        draw.rectangle(
            (
                int(modal.x + modal.w * 0.03),
                int(modal.y + modal.h * 0.05),
                int(modal.x + modal.w * 0.88),
                int(modal.y + modal.h * 0.75),
            ),
            fill=(45, 45, 45),
        )
        st_masked = self.reader.read(masked)
        self.assertEqual(st_masked.status, GameStatus.RULES_START)
        self.assertEqual(st_masked.dialog.kind, DialogKind.RULES_START)
        self.assertIn("Start", st_masked.dialog.buttons)

        # Prepend a 40px bright window title bar and verify coordinate offset
        bar_h = 40
        with_bar = Image.new("RGB", (base.width, base.height + bar_h), (220, 220, 220))
        with_bar.paste(base, (0, bar_h))
        st_bar = self.reader.read(with_bar)
        self.assertEqual(st_bar.status, GameStatus.RULES_START)
        self.assertEqual(st_bar.dialog.kind, DialogKind.RULES_START)
        self.assertEqual(st_bar.canvas_offset, (0, bar_h))
        self.assertEqual(st_bar.dialog.buttons["Start"].y, native_start.y + bar_h)

    def test_rules_start_dialog_with_protruding_right_sidebar_border(self) -> None:
        """MV1 right-hand nav sidebar outside the modal must not shadow the true modal border."""
        base = Image.open(UX / "rules-start-dialog.png").convert("RGB")
        native = self.reader.read(base)
        modal = native.dialog.modal_rect
        assert modal is not None
        native_start = native.dialog.buttons["Start"]

        # Simulate MV1's two-column right sidebar protruding outside modal.x + modal.w
        # (with both gray vertical border lines at ~95% width and bright sidebar cells
        # visible behind the translucent right interior margin).
        mod = base.copy()
        draw = ImageDraw.Draw(mod)
        w, h = mod.size
        sb_x0 = modal.x + modal.w + 1
        sb_x1 = int(w * 0.948)
        sb_y0 = int(h * 0.24)
        sb_y1 = int(h * 0.76)
        draw.rectangle((sb_x0, sb_y0, sb_x1, sb_y1), outline=(145, 145, 145), width=4)
        for i in range(1, 7):
            yy = sb_y0 + (sb_y1 - sb_y0) * i // 7
            draw.line((sb_x0, yy, sb_x1, yy), fill=(240, 240, 240), width=3)
        # Tint the right interior margin where translucent yellow MV1 nav glyphs sit behind the modal
        draw.rectangle(
            (int(modal.x + modal.w * 0.95), int(modal.y + modal.h * 0.45), modal.x + modal.w - 8, int(modal.y + modal.h * 0.82)),
            fill=(78, 78, 45),
        )

        for sz in [None, (1024, 584), (1280, 720), (1920, 1080)]:
            im = mod if sz is None else mod.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or mod.size):
                self.assertTrue(has_modal_dialog(im))
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.RULES_START)
                self.assertEqual(st.dialog.kind, DialogKind.RULES_START)
                self.assertIn("Start", st.dialog.buttons)
                self.assertIsNotNone(st.dialog.close_button)
                if sz is None:
                    self.assertAlmostEqual(st.dialog.buttons["Start"].center[0], native_start.center[0], delta=4)
                    self.assertAlmostEqual(st.dialog.buttons["Start"].center[1], native_start.center[1], delta=4)

    def test_rule_combo_dialog_native_and_rescaled(self) -> None:
        base = Image.open(UX / "rules-combo-dialog.png").convert("RGB")
        self.assertEqual(detect_menu(base).kind, MenuScreenKind.UNKNOWN)
        for sz in [None, (800, 450), (1280, 720), (1920, 1080), (3840, 2160)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                self.assertTrue(has_modal_dialog(im))
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.RULE_COMBO)
                self.assertEqual(st.dialog.kind, DialogKind.RULE_COMBO)
                self.assertIn("OK", st.dialog.buttons)
                self.assertIsNone(st.dialog.close_button)
                self.assertIsNotNone(st.dialog.modal_rect)
                btn = st.dialog.buttons["OK"]
                modal = st.dialog.modal_rect
                assert modal is not None
                rel_x = (btn.x - modal.x) / max(1, modal.w)
                self.assertGreaterEqual(rel_x, 0.75)
                self.assertGreater(btn.h, im.size[1] * 0.04)

    def test_rule_combo_dialog_varying_content_fallback_and_title_bar(self) -> None:
        base = Image.open(UX / "rules-combo-dialog.png").convert("RGB")
        native = self.reader.read(base)
        self.assertEqual(native.dialog.kind, DialogKind.RULE_COMBO)
        native_ok = native.dialog.buttons["OK"]
        modal = native.dialog.modal_rect
        assert modal is not None

        # Mask out interior diagrams and rule text with black modal background
        masked_content = base.copy()
        draw = ImageDraw.Draw(masked_content)
        draw.rectangle(
            (
                int(modal.x + modal.w * 0.03),
                int(modal.y + modal.h * 0.05),
                int(modal.x + modal.w * 0.90),
                int(modal.y + modal.h * 0.82),
            ),
            fill=(0, 0, 0),
        )
        st_masked = self.reader.read(masked_content)
        self.assertEqual(st_masked.status, GameStatus.RULE_COMBO)
        self.assertEqual(st_masked.dialog.kind, DialogKind.RULE_COMBO)
        self.assertIn("OK", st_masked.dialog.buttons)

        # Also blank the "OK" button label to verify black-backdrop single-button fallback
        masked_btn = masked_content.copy()
        ImageDraw.Draw(masked_btn).rectangle(
            (native_ok.x + 2, native_ok.y + 2, native_ok.x + native_ok.w - 2, native_ok.y + native_ok.h - 2),
            fill=(88, 88, 88),
        )
        st_fallback = self.reader.read(masked_btn)
        self.assertEqual(st_fallback.status, GameStatus.RULE_COMBO)
        self.assertEqual(st_fallback.dialog.kind, DialogKind.RULE_COMBO)
        self.assertIn("OK", st_fallback.dialog.buttons)

        # Prepend a 20px bright window title bar (<5% of 586px height) and verify coordinate offset
        bar_h = 20
        with_bar = Image.new("RGB", (base.width, base.height + bar_h), (220, 220, 220))
        with_bar.paste(base, (0, bar_h))
        st_bar = self.reader.read(with_bar)
        self.assertEqual(st_bar.status, GameStatus.RULE_COMBO)
        self.assertEqual(st_bar.dialog.kind, DialogKind.RULE_COMBO)
        self.assertEqual(st_bar.canvas_offset, (0, bar_h))
        self.assertEqual(st_bar.dialog.buttons["OK"].y, native_ok.y + bar_h)

    def test_non_dialog_ux_screens(self) -> None:
        for fname in [
            "extra-levels.png",
            "grid-solved.png",
            "grid-unsolved.png",
            "level-list-full.png",
            "level-list-unsolved.png",
        ]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(UX / fname))
                self.assertEqual(st.dialog.kind, DialogKind.NONE)

    def test_solved_boards(self) -> None:
        for fname in ["plus-board.png", "plus-board2.png", "2b-board.png", "2l-board.png", "2t-board.png"]:
            with self.subTest(file=fname):
                im = Image.open(RULES2 / fname)
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.SOLVED)
                self.assertEqual(st.dialog.kind, DialogKind.NONE)
                self.assertIsNotNone(st.next_button)
                self.assertIsNone(st.finish_button)
                assert st.next_button is not None
                cx, cy = st.next_button.center
                w, h = im.size
                self.assertGreaterEqual(cx / w, 0.80)
                self.assertLessEqual(cx / w, 0.86)
                self.assertGreaterEqual(cy / h, 0.04)
                self.assertLessEqual(cy / h, 0.11)

    def test_solved_next_button_rescaled_and_title_bar(self) -> None:
        rules1 = Path(__file__).resolve().parent.parent / "rules1"
        for path in [RULES2 / "2b-board.png", rules1 / "a-board.png"]:
            base = Image.open(path).convert("RGB")
            native = self.reader.read(base)
            self.assertIsNotNone(native.next_button)
            assert native.next_button is not None
            for sz in [None, (1280, 720), (1920, 1080), (3840, 2160)]:
                im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(file=path.name, size=sz or base.size):
                    st = self.reader.read(im)
                    self.assertEqual(st.status, GameStatus.SOLVED)
                    self.assertIsNotNone(st.next_button)
                    assert st.next_button is not None
                    cx, cy = st.next_button.center
                    w, h = im.size
                    self.assertGreaterEqual(cx / w, 0.80)
                    self.assertLessEqual(cx / w, 0.86)
                    self.assertGreaterEqual(cy / h, 0.04)
                    self.assertLessEqual(cy / h, 0.11)

            bar_h = 40
            with_bar = Image.new("RGB", (base.width, base.height + bar_h), (220, 220, 220))
            with_bar.paste(base, (0, bar_h))
            st_bar = self.reader.read(with_bar)
            self.assertEqual(st_bar.status, GameStatus.SOLVED)
            self.assertEqual(st_bar.canvas_offset, (0, bar_h))
            self.assertIsNotNone(st_bar.next_button)
            assert st_bar.next_button is not None
            self.assertEqual(st_bar.next_button.y, native.next_button.y + bar_h)

    def test_playing_boards(self) -> None:
        for fname in ["2g-board.png", "v-board.png", "2a-board.png", "2c-board.png", "2d-board.png", "2f-board.png", "2h-board.png", "2m-board.png", "2s-board.png"]:
            with self.subTest(file=fname):
                st = self.reader.read(Image.open(RULES2 / fname))
                self.assertEqual(st.status, GameStatus.PLAYING)
                self.assertEqual(st.dialog.kind, DialogKind.NONE)
                self.assertIsNone(st.next_button)
                self.assertIsNone(st.finish_button)

    def test_perfect_clear_with_dimmed_yellow_next_and_masked_header(self) -> None:
        """Dimmed (178,178,0) yellow >> behind modal + unreadable header must still classify PERFECT_CLEAR."""
        base = Image.open(UX / "perfectclear.png").convert("RGB")
        native = self.reader.read(base)
        modal = native.dialog.modal_rect
        assert modal is not None

        mod = base.copy()
        w, h = mod.size
        # Dim yellow >> pixels to (178, 178, 0) as rendered under the modal overlay
        px = mod.load()
        assert px is not None
        for y in range(int(h * 0.01), int(h * 0.15)):
            for x in range(int(w * 0.76), int(w * 0.89)):
                r, g, b = px[x, y]
                if r > 180 and g > 180 and b < 60:
                    px[x, y] = (178, 178, 0)
        # Blank out header text so classification relies on button text / dimmed yellow >>
        ImageDraw.Draw(mod).rectangle(
            (int(modal.x + modal.w * 0.03), int(modal.y + modal.h * 0.05), int(modal.x + modal.w * 0.60), int(modal.y + modal.h * 0.25)),
            fill=(45, 45, 45),
        )

        st = self.reader.read(mod)
        self.assertEqual(st.status, GameStatus.PERFECT_CLEAR)
        self.assertEqual(st.dialog.kind, DialogKind.PERFECT_CLEAR)
        self.assertIn("Next Level", st.dialog.buttons)
        self.assertIsNotNone(st.next_button)
        self.assertIsNone(st.finish_button)

    def test_auto_finish_checkmark_native_rescaled_and_title_bar(self) -> None:
        base = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        native = self.reader.read(base)
        self.assertEqual(native.status, GameStatus.PLAYING)
        self.assertEqual(native.dialog.kind, DialogKind.NONE)
        self.assertIsNone(native.next_button)
        self.assertIsNotNone(native.finish_button)
        self.assertEqual(native.hud.remaining_mines, 0)
        self.assertEqual(native.hud.remaining_cells, 5)
        assert native.finish_button is not None

        for sz in [None, (800, 450), (1280, 720), (1920, 1080), (3840, 2160)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                self.assertTrue(is_finish_button_yellow(im))
                self.assertFalse(is_next_button_yellow(im))
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.PLAYING)
                self.assertIsNone(st.next_button)
                self.assertIsNotNone(st.finish_button)
                assert st.finish_button is not None
                cx, cy = st.finish_button.center
                w, h = im.size
                self.assertGreaterEqual(cx / w, 0.80)
                self.assertLessEqual(cx / w, 0.86)
                self.assertGreaterEqual(cy / h, 0.04)
                self.assertLessEqual(cy / h, 0.11)

        # Prepend a 20px bright window title bar (<5% of 589px height) and verify coordinate offset
        bar_h = 20
        with_bar = Image.new("RGB", (base.width, base.height + bar_h), (220, 220, 220))
        with_bar.paste(base, (0, bar_h))
        st_bar = self.reader.read(with_bar)
        self.assertEqual(st_bar.status, GameStatus.PLAYING)
        self.assertEqual(st_bar.canvas_offset, (0, bar_h))
        self.assertIsNone(st_bar.next_button)
        self.assertIsNotNone(st_bar.finish_button)
        assert st_bar.finish_button is not None
        self.assertEqual(st_bar.finish_button.y, native.finish_button.y + bar_h)

    def test_yellow_hint_lightbulb_not_confused_with_slot3(self) -> None:
        """A bright yellow Hint lightbulb in slot 2 must not trigger slot-3 Next or Checkmark detection."""
        base = Image.open(UX / "auto-finish-checkmark.png").convert("RGB")
        w, h = base.size
        # Keep the bright yellow Hint lightbulb in slot 2 intact, but replace slot 3 with a white >> box
        mod = base.copy()
        draw = ImageDraw.Draw(mod)
        draw.rectangle((int(w * 0.805), int(h * 0.02), int(w * 0.865), int(h * 0.13)), fill=(0, 0, 0))
        draw.rectangle((int(w * 0.812), int(h * 0.04), int(w * 0.856), int(h * 0.12)), outline=(255, 255, 255), width=2)

        self.assertFalse(is_next_button_yellow(mod))
        self.assertFalse(is_finish_button_yellow(mod))
        st = self.reader.read(mod)
        self.assertEqual(st.status, GameStatus.PLAYING)
        self.assertIsNone(st.next_button)
        self.assertIsNone(st.finish_button)

    def test_perfect_clear_dialog_over_three_grid_tracking_boards(self) -> None:
        """Wide 3-grid ([&&]) tracking boards extending to modal edges must not break modal detection."""
        base = Image.open(UX / "perfectclear.png").convert("RGB")
        native = self.reader.read(base)
        modal = native.dialog.modal_rect
        assert modal is not None
        # Paint dimmed left ([2L]) and right ([2U]) 7x7 tracking grids behind the translucent
        # modal matching real 3-grid bounds (fx≈0.014..0.312 & 0.689..0.986, fy≈0.287..0.945),
        # then restore the bottom button bar on top (as the game renders buttons above the overlay).
        mod = base.copy()
        draw = ImageDraw.Draw(mod)
        stroke = max(12, int(modal.w * 0.007))
        grid_color = (75, 75, 75)
        x_color = (78, 78, 78)
        o_color = (82, 82, 48)
        for gx0_f, gx1_f in ((0.012, 0.312), (0.688, 0.988)):
            gx0 = int(modal.x + modal.w * gx0_f)
            gx1 = int(modal.x + modal.w * gx1_f)
            gy0 = int(modal.y + modal.h * 0.265)
            gy1 = int(modal.y + modal.h * 0.945)
            cols = rows = 7
            cw = (gx1 - gx0) / cols
            ch = (gy1 - gy0) / rows
            for r in range(rows + 1):
                yy = int(gy0 + r * ch)
                draw.line((gx0, yy, gx1, yy), fill=grid_color, width=max(4, stroke // 2))
            for c in range(cols + 1):
                xx = int(gx0 + c * cw)
                draw.line((xx, gy0, xx, gy1), fill=grid_color, width=max(4, stroke // 2))
            for r in range(rows):
                for c in range(cols):
                    x0 = int(gx0 + c * cw + cw * 0.12)
                    y0 = int(gy0 + r * ch + ch * 0.12)
                    x1 = int(gx0 + (c + 1) * cw - cw * 0.12)
                    y1 = int(gy0 + (r + 1) * ch - ch * 0.12)
                    if (r, c) in ((0, 1), (1, 5), (3, 6), (5, 4), (6, 3)):
                        draw.ellipse((x0, y0, x1, y1), outline=o_color, width=stroke)
                    else:
                        draw.line((x0, y0, x1, y1), fill=x_color, width=stroke)
                        draw.line((x0, y1, x1, y0), fill=x_color, width=stroke)
        # Restore the opaque modal bottom buttons above the dimmed right grid
        for btn_rect in native.dialog.buttons.values():
            box = (btn_rect.x, btn_rect.y, btn_rect.x + btn_rect.w, btn_rect.y + btn_rect.h)
            mod.paste(base.crop(box), box)

        for sz in [None, (1024, 586), (1280, 720), (1920, 1080), (2472, 1417), (2560, 1440)]:
            im = mod if sz is None else mod.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or mod.size):
                self.assertTrue(has_modal_dialog(im))
                st = self.reader.read(im)
                self.assertEqual(st.status, GameStatus.PERFECT_CLEAR)
                self.assertEqual(st.dialog.kind, DialogKind.PERFECT_CLEAR)
                self.assertEqual(st.hud.perfect_clears, native.hud.perfect_clears)
                self.assertIn("Next Level", st.dialog.buttons)
                self.assertIn("Restart", st.dialog.buttons)
                self.assertIn("Back", st.dialog.buttons)
                self.assertIsNotNone(st.dialog.close_button)


if __name__ == "__main__":
    unittest.main()
