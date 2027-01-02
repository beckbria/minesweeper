"""Menu screen detection, entry classification, exit button, and dialog button fallback tests."""

from __future__ import annotations

import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from mv_solver.models import (
    DialogKind,
    GameStatus,
    MenuEntry,
    MenuEntryStatus,
    MenuScreenKind,
    Rect,
)
from mv_solver.vision.dialog import detect_dialog
from mv_solver.vision.menu import detect_exit_button, detect_menu, entries_match
from mv_solver.vision.reader import ScreenReader

UX = Path(__file__).resolve().parent.parent / "ux"
RULES1 = Path(__file__).resolve().parent.parent / "rules1"
RULES2 = Path(__file__).resolve().parent.parent / "rules2"


class TestVisionMenu(unittest.TestCase):
    def _counts(self, entries: list[MenuEntry]) -> dict[MenuEntryStatus, int]:
        out: dict[MenuEntryStatus, int] = {
            MenuEntryStatus.COMPLETED: 0,
            MenuEntryStatus.LOCKED: 0,
            MenuEntryStatus.ELIGIBLE: 0,
        }
        for e in entries:
            out[e.status] += 1
        return out

    def test_level_list_screens_native_and_rescaled(self) -> None:
        cases = [
            ("level-list-unsolved.png", 61, 10, 10, 41, 61),
            ("level-list-full.png", 73, 73, 0, 0, 73),
            ("extra-levels.png", 36, 9, 0, 27, 36),
            ("mv2-levels0.png", 81, 42, 0, 39, 81),
            ("mv2-levels1.png", 28, 5, 1, 22, 28),
            ("mv2-levels2.png", 81, 1, 11, 69, 60),
        ]
        for fname, total, comp, locked, elig, bright_total in cases:
            base = Image.open(UX / fname).convert("RGB")
            for sz in [None, (1920, 1080), (1280, 720), (908, 511)]:
                im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(file=fname, size=sz or base.size):
                    ms = detect_menu(im)
                    self.assertEqual(ms.kind, MenuScreenKind.LEVEL_LIST)
                    self.assertEqual(len(ms.entries), total)
                    cnts = self._counts(ms.entries)
                    self.assertEqual(cnts[MenuEntryStatus.COMPLETED], comp)
                    self.assertEqual(cnts[MenuEntryStatus.LOCKED], locked)
                    self.assertEqual(cnts[MenuEntryStatus.ELIGIBLE], elig)
                    self.assertEqual(
                        sum(1 for e in ms.entries if e.bright_border),
                        bright_total,
                    )
                    # Entries must remain in natural row-major order (darker-grey levels are not deferred)
                    if fname == "mv2-levels2.png":
                        first_dim_idx = next(i for i, e in enumerate(ms.entries) if not e.bright_border)
                        last_bright_idx = max(i for i, e in enumerate(ms.entries) if e.bright_border)
                        self.assertLess(first_dim_idx, last_bright_idx)
                    # Right sidebar (x >= 0.80 * w) must always be excluded
                    for e in ms.entries:
                        self.assertLess(e.rect.center[0], im.width * 0.80)

    def test_grid_screens_native_and_rescaled(self) -> None:
        cases = [
            ("grid-solved.png", (12, 12), 143, 57, 0, 86, 121, 50, 0, 71, 22, 7, 0, 15, 0, 0, 0.65),
            ("grid-unsolved.png", (12, 12), 143, 10, 11, 122, 121, 10, 0, 111, 22, 0, 11, 11, 39, 0, 0.65),
            ("mv2-grid.png", (12, 11), 209, 65, 0, 144, 110, 52, 0, 58, 99, 13, 0, 86, 0, 11, 0.46),
        ]
        for (
            fname,
            exp_shape,
            total_entries,
            comp,
            locked,
            elig,
            p_total,
            p_comp,
            p_locked,
            p_elig,
            h_total,
            h_comp,
            h_locked,
            h_elig,
            p_bright_elig,
            h_bright_elig,
            split_x_frac,
        ) in cases:
            base = Image.open(UX / fname).convert("RGB")
            exp_rows, exp_cols = exp_shape
            h_cols = h_total // (exp_rows - 1)
            for sz in [None, (1920, 1080), (1280, 720), (908, 511)]:
                im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(file=fname, size=sz or base.size):
                    ms = detect_menu(im)
                    self.assertEqual(ms.kind, MenuScreenKind.GRID)
                    self.assertEqual(ms.grid_shape, exp_shape)
                    self.assertEqual(len(ms.entries), total_entries)
                    cnts = self._counts(ms.entries)
                    self.assertEqual(cnts[MenuEntryStatus.COMPLETED], comp)
                    self.assertEqual(cnts[MenuEntryStatus.LOCKED], locked)
                    self.assertEqual(cnts[MenuEntryStatus.ELIGIBLE], elig)

                    primary = [e for e in ms.entries if not e.is_hashtag]
                    hashtag = [e for e in ms.entries if e.is_hashtag]
                    self.assertEqual(len(primary), p_total)
                    self.assertEqual(len(hashtag), h_total)

                    p_cnts = self._counts(primary)
                    self.assertEqual(p_cnts[MenuEntryStatus.COMPLETED], p_comp)
                    self.assertEqual(p_cnts[MenuEntryStatus.LOCKED], p_locked)
                    self.assertEqual(p_cnts[MenuEntryStatus.ELIGIBLE], p_elig)

                    h_cnts = self._counts(hashtag)
                    self.assertEqual(h_cnts[MenuEntryStatus.COMPLETED], h_comp)
                    self.assertEqual(h_cnts[MenuEntryStatus.LOCKED], h_locked)
                    self.assertEqual(h_cnts[MenuEntryStatus.ELIGIBLE], h_elig)

                    # Classic single-band boxed-header grids never emit solve_to_target entries
                    self.assertTrue(all(e.solve_to_target is None for e in ms.entries))

                    # Entries must be ordered in 4 priority tiers:
                    # primary bright -> secondary bright -> primary dim -> secondary dim
                    tiers = [(not e.bright_border, e.is_hashtag) for e in ms.entries]
                    self.assertEqual(tiers, sorted(tiers))

                    if fname == "mv2-grid.png":
                        self.assertEqual(
                            {e.grid_pos for e in ms.entries[:49]},
                            {(r, c) for r in range(1, 8) for c in range(1, 8)},
                        )
                        self.assertTrue(all(e.bright_border and not e.is_hashtag for e in ms.entries[:49]))
                        self.assertEqual(
                            {e.grid_pos for e in ms.entries[49:63]},
                            {(r, c) for r in range(1, 8) for c in (11, 12)},
                        )
                        self.assertTrue(all(e.bright_border and e.is_hashtag for e in ms.entries[49:63]))
                        self.assertTrue(all(not e.bright_border and not e.is_hashtag for e in ms.entries[63:124]))
                        self.assertTrue(all(not e.bright_border and e.is_hashtag for e in ms.entries[124:]))

                    # Header row 0 and primary col 0 must be excluded
                    for e in primary:
                        assert e.grid_pos is not None
                        self.assertTrue(1 <= e.grid_pos[0] <= exp_rows - 1)
                        self.assertTrue(1 <= e.grid_pos[1] <= exp_cols - 1)
                        self.assertLess(e.rect.center[0], im.width * split_x_frac)

                    # Right-rectangle header row 0 must be excluded; cols are disjoint
                    for e in hashtag:
                        assert e.grid_pos is not None
                        self.assertTrue(1 <= e.grid_pos[0] <= exp_rows - 1)
                        self.assertTrue(exp_cols <= e.grid_pos[1] <= exp_cols + h_cols - 1)
                        self.assertGreaterEqual(e.rect.center[0], im.width * split_x_frac)
                        self.assertLess(e.rect.center[0], im.width * 0.80)

                    # Every cell across both rectangles must have a unique grid_pos
                    positions = [e.grid_pos for e in ms.entries]
                    self.assertEqual(len(positions), len(set(positions)))

                    self.assertEqual(
                        sum(
                            1
                            for e in primary
                            if e.status == MenuEntryStatus.ELIGIBLE and e.bright_border
                        ),
                        p_bright_elig,
                    )
                    self.assertEqual(
                        sum(
                            1
                            for e in hashtag
                            if e.status == MenuEntryStatus.ELIGIBLE and e.bright_border
                        ),
                        h_bright_elig,
                    )

                    # Bright-bordered entries must be sorted before dimmed ones within each group
                    for group in (primary, hashtag):
                        seen_dim = False
                        for e in group:
                            if not e.bright_border:
                                seen_dim = True
                            else:
                                self.assertFalse(seen_dim)

    def test_mv2_crossover_multi_block_grid_screen(self) -> None:
        base = Image.open(UX / "mv2-grid2.png").convert("RGB")
        for sz in [None, (1920, 1080), (1280, 720), (908, 511)]:
            im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or base.size):
                ms = detect_menu(im)
                self.assertEqual(ms.kind, MenuScreenKind.GRID)
                self.assertEqual(ms.grid_shape, (7, 7))
                self.assertEqual(len(ms.entries), 157)
                cnts = self._counts(ms.entries)
                self.assertEqual(cnts[MenuEntryStatus.COMPLETED], 36)
                self.assertEqual(cnts[MenuEntryStatus.ELIGIBLE], 121)
                self.assertEqual(cnts[MenuEntryStatus.LOCKED], 0)

                # Unique grid_pos across all 5 blocks; primary (top-left 7x7) precedes secondary blocks
                positions = [e.grid_pos for e in ms.entries]
                self.assertEqual(len(positions), len(set(positions)))
                seen_secondary = False
                for e in ms.entries:
                    assert e.grid_pos is not None
                    if e.is_hashtag:
                        seen_secondary = True
                    else:
                        self.assertFalse(seen_secondary)
                    self.assertGreater(e.rect.center[0], im.width * 0.06)
                    self.assertLess(e.rect.center[0], im.width * 0.80)

                # Lower-left boxed #, E2#, L2# squares are clickable entries solved to count 10
                solve10 = [e for e in ms.entries if e.solve_to_target == 10]
                regular = [e for e in ms.entries if e.solve_to_target is None]
                self.assertEqual(len(solve10), 3)
                self.assertEqual(len(regular), 154)
                self.assertEqual([e.grid_pos for e in solve10], [(7, -1), (8, -1), (9, -1)])
                for e in solve10:
                    self.assertEqual(e.status, MenuEntryStatus.ELIGIBLE)
                    self.assertTrue(e.is_hashtag)
                    self.assertTrue(e.bright_border)
                    self.assertLess(e.rect.center[0], im.width * 0.115)
                for e in regular:
                    self.assertGreater(e.rect.center[0], im.width * 0.105)

                # Exact block-by-block counts:
                # top-left (49), top-mid (49), top-right (14), bot-left (24 = 3 solve10 + 21), bot-mid (21)
                top_left = [e for e in ms.entries if e.grid_pos is not None and e.grid_pos[0] < 7 and e.grid_pos[1] < 7]
                top_mid = [e for e in ms.entries if e.grid_pos is not None and e.grid_pos[0] < 7 and 7 <= e.grid_pos[1] < 14]
                top_right = [e for e in ms.entries if e.grid_pos is not None and e.grid_pos[0] < 7 and e.grid_pos[1] >= 14]
                bot_left = [e for e in ms.entries if e.grid_pos is not None and e.grid_pos[0] >= 7 and e.grid_pos[1] < 7]
                bot_mid = [e for e in ms.entries if e.grid_pos is not None and e.grid_pos[0] >= 7 and 7 <= e.grid_pos[1] < 14]
                self.assertEqual(len(top_left), 49)
                self.assertEqual(self._counts(top_left)[MenuEntryStatus.COMPLETED], 10)
                self.assertEqual(len(top_mid), 49)
                self.assertEqual(self._counts(top_mid)[MenuEntryStatus.COMPLETED], 10)
                self.assertEqual(len(top_right), 14)
                self.assertEqual(self._counts(top_right)[MenuEntryStatus.COMPLETED], 10)
                self.assertEqual(len(bot_left), 24)
                self.assertEqual(self._counts(bot_left)[MenuEntryStatus.COMPLETED], 2)
                self.assertEqual(len(bot_mid), 21)
                self.assertEqual(self._counts(bot_mid)[MenuEntryStatus.COMPLETED], 4)

        # Edge cases:
        # 1) All 154 regular squares yellow while #, E2#, L2# remain white -> 154 completed, 3 eligible (solve_to_target=10)
        native_ms = detect_menu(base)
        reg_yellow = base.copy()
        px = reg_yellow.load()
        assert px is not None
        for e in native_ms.entries:
            if e.solve_to_target is None and e.status != MenuEntryStatus.COMPLETED:
                cx, cy = e.rect.center
                half = max(6, min(e.rect.w, e.rect.h) // 6)
                for y in range(cy - half, cy + half):
                    for x in range(cx - half, cx + half):
                        px[x, y] = (230, 230, 0)
        ms_reg_y = detect_menu(reg_yellow)
        self.assertEqual(ms_reg_y.kind, MenuScreenKind.GRID)
        self.assertEqual(len(ms_reg_y.entries), 157)
        self.assertEqual(self._counts(ms_reg_y.entries)[MenuEntryStatus.COMPLETED], 154)
        self.assertEqual(self._counts(ms_reg_y.entries)[MenuEntryStatus.ELIGIBLE], 3)
        self.assertEqual(
            [e.grid_pos for e in ms_reg_y.entries if e.status == MenuEntryStatus.ELIGIBLE],
            [(7, -1), (8, -1), (9, -1)],
        )

        # 2) Painting #, E2#, L2# glyphs yellow marks all 157 entries completed
        all_yellow = reg_yellow.copy()
        px_all = all_yellow.load()
        assert px_all is not None
        for y in range(1006, 1252):
            for x in range(183, 260):
                r, g, b = px_all[x, y]
                if r > 150 and g > 150 and b > 150:
                    px_all[x, y] = (230, 230, 0)
        ms_all_y = detect_menu(all_yellow)
        self.assertEqual(ms_all_y.kind, MenuScreenKind.GRID)
        self.assertEqual(len(ms_all_y.entries), 157)
        self.assertEqual(self._counts(ms_all_y.entries)[MenuEntryStatus.COMPLETED], 157)
        self.assertEqual(self._counts(ms_all_y.entries)[MenuEntryStatus.ELIGIBLE], 0)
        self.assertEqual(sum(1 for e in ms_all_y.entries if e.solve_to_target == 10), 3)

        # 3) A lock icon pasted over E2# classifies it as LOCKED while keeping solve_to_target=10
        ll_im = Image.open(UX / "level-list-unsolved.png").convert("RGB")
        lock_entry = next(e for e in detect_menu(ll_im).entries if e.status == MenuEntryStatus.LOCKED)
        lpad = max(3, int(min(lock_entry.rect.w, lock_entry.rect.h) * 0.14))
        lock_crop = ll_im.crop((
            lock_entry.rect.x + lpad,
            lock_entry.rect.y + lpad,
            lock_entry.rect.x + lock_entry.rect.w - lpad,
            lock_entry.rect.y + lock_entry.rect.h - lpad,
        ))
        e2_hash = next(e for e in native_ms.entries if e.grid_pos == (8, -1))
        with_lock = base.copy()
        draw = ImageDraw.Draw(with_lock)
        tp = max(3, int(min(e2_hash.rect.w, e2_hash.rect.h) * 0.16))
        draw.rectangle(
            (e2_hash.rect.x + tp, e2_hash.rect.y + tp, e2_hash.rect.x + e2_hash.rect.w - tp, e2_hash.rect.y + e2_hash.rect.h - tp),
            fill=(0, 0, 0),
        )
        with_lock.paste(
            lock_crop.resize((e2_hash.rect.w - 2 * tp, e2_hash.rect.h - 2 * tp), Image.Resampling.LANCZOS),
            (e2_hash.rect.x + tp, e2_hash.rect.y + tp),
        )
        ms_lock = detect_menu(with_lock)
        e2_after = next(e for e in ms_lock.entries if e.grid_pos == (8, -1))
        self.assertEqual(e2_after.status, MenuEntryStatus.LOCKED)
        self.assertEqual(e2_after.solve_to_target, 10)

    def test_title_bar_offset_shifts_menu_rects(self) -> None:
        bar_h = 40
        for fname, expected_kind in [
            ("level-list-unsolved.png", MenuScreenKind.LEVEL_LIST),
            ("grid-unsolved.png", MenuScreenKind.GRID),
            ("mv2-levels1.png", MenuScreenKind.LEVEL_LIST),
            ("mv2-levels2.png", MenuScreenKind.LEVEL_LIST),
            ("mv2-grid.png", MenuScreenKind.GRID),
            ("mv2-grid2.png", MenuScreenKind.GRID),
        ]:
            with self.subTest(file=fname):
                base = Image.open(UX / fname).convert("RGB")
                native = detect_menu(base)
                with_bar = Image.new("RGB", (base.width, base.height + bar_h), (220, 220, 220))
                with_bar.paste(base, (0, bar_h))
                shifted = detect_menu(with_bar)
                self.assertEqual(shifted.kind, expected_kind)
                self.assertEqual(shifted.canvas_offset, (0, bar_h))
                self.assertEqual(len(shifted.entries), len(native.entries))
                self.assertEqual(shifted.entries[0].rect.y, native.entries[0].rect.y + bar_h)
                self.assertEqual(
                    [e.is_hashtag for e in shifted.entries],
                    [e.is_hashtag for e in native.entries],
                )
                self.assertEqual(
                    [e.solve_to_target for e in shifted.entries],
                    [e.solve_to_target for e in native.entries],
                )
                self.assertEqual(len(shifted.nav_sections), len(native.nav_sections))
                self.assertEqual(
                    shifted.nav_sections[0].rect.y, native.nav_sections[0].rect.y + bar_h
                )
                self.assertEqual(
                    [s.is_grid_nav for s in shifted.nav_sections],
                    [s.is_grid_nav for s in native.nav_sections],
                )
                self.assertEqual(
                    [s.has_optional_levels for s in shifted.nav_sections],
                    [s.has_optional_levels for s in native.nav_sections],
                )
                self.assertEqual(
                    [s.is_double_bang_nav for s in shifted.nav_sections],
                    [s.is_double_bang_nav for s in native.nav_sections],
                )

    def test_section_navigation_sidebar_detection(self) -> None:
        cases = [
            ("level-list-full.png", 14, 5, 2, 7, 0, [4, 5, 6, 7, 10, 11], [], [], 2),
            ("level-list-unsolved.png", 9, 0, 7, 2, 0, [], [], [], 2),
            ("extra-levels.png", 14, 5, 2, 7, 3, [4, 5, 6, 7, 10, 11], [], [], 2),
            ("grid-unsolved.png", 14, 5, 2, 7, 10, [4, 5, 6, 7, 10, 11], [], [], 2),
            ("grid-solved.png", 14, 5, 2, 7, 4, [4, 5, 6, 7, 10, 11], [], [], 2),
            ("mv2-levels0.png", 14, 0, 1, 13, 0, [5, 6, 7, 8, 12], [3, 10], [9], 3),
            ("mv2-levels1.png", 18, 0, 4, 14, 11, [5, 6, 7, 8, 12], [3, 10], [9], 4),
            ("mv2-levels2.png", 14, 0, 1, 13, 3, [5, 6, 7, 8, 12], [3, 10], [9], 3),
            ("mv2-grid.png", 14, 0, 1, 13, 5, [5, 6, 7, 8, 12], [3, 10], [9], 3),
            ("mv2-grid2.png", 22, 3, 3, 16, 14, [5, 6, 7, 8, 13, 14, 15, 16, 18], [3, 10], [9], 4),
        ]
        for fname, total, comp, locked, elig, sel_idx, grid_nav_idxs, opt_nav_idxs, double_bang_idxs, exp_cols in cases:
            base = Image.open(UX / fname).convert("RGB")
            for sz in [None, (1920, 1080), (1280, 720), (908, 511)]:
                im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(file=fname, size=sz or base.size):
                    ms = detect_menu(im)
                    self.assertEqual(len(ms.nav_sections), total)
                    cnts = self._counts(ms.nav_sections)
                    self.assertEqual(cnts[MenuEntryStatus.COMPLETED], comp)
                    self.assertEqual(cnts[MenuEntryStatus.LOCKED], locked)
                    self.assertEqual(cnts[MenuEntryStatus.ELIGIBLE], elig)
                    selected_indices = [i for i, s in enumerate(ms.nav_sections) if s.selected]
                    self.assertEqual(selected_indices, [sel_idx])
                    actual_grid_nav = [i for i, s in enumerate(ms.nav_sections) if s.is_grid_nav]
                    self.assertEqual(actual_grid_nav, grid_nav_idxs)
                    actual_opt_nav = [i for i, s in enumerate(ms.nav_sections) if s.has_optional_levels]
                    self.assertEqual(actual_opt_nav, opt_nav_idxs)
                    actual_db_nav = [i for i, s in enumerate(ms.nav_sections) if s.is_double_bang_nav]
                    self.assertEqual(actual_db_nav, double_bang_idxs)
                    # Verify distinct sidebar x-columns are all detected in strict column-major order
                    col_centers: list[float] = []
                    prev_col_idx = -1
                    prev_cy = -1.0
                    for s in ms.nav_sections:
                        self.assertGreaterEqual(s.rect.center[0], im.width * 0.80)
                        cx, cy = s.norm_center
                        col_idx = next(
                            (ci for ci, prev in enumerate(col_centers) if abs(cx - prev) < 0.015),
                            None,
                        )
                        if col_idx is None:
                            col_idx = len(col_centers)
                            col_centers.append(cx)
                        self.assertGreaterEqual(col_idx, prev_col_idx)
                        if col_idx == prev_col_idx:
                            self.assertGreater(cy, prev_cy)
                        prev_col_idx = col_idx
                        prev_cy = cy
                    self.assertEqual(len(col_centers), exp_cols)

    def test_synthetic_col3_five_plus_bang_grid_nav(self) -> None:
        base = Image.open(UX / "mv2-levels1.png").convert("RGB")
        ms = detect_menu(base)
        r_5plus = ms.nav_sections[12].rect
        r_bang = ms.nav_sections[1].rect
        r_slot = ms.nav_sections[17].rect  # 4th-column locked slot next to 5+

        c_5p = base.crop((r_5plus.x + 10, r_5plus.y + 10, r_5plus.x + r_5plus.w - 10, r_5plus.y + r_5plus.h - 10))
        c_b = base.crop((r_bang.x + 28, r_bang.y + 10, r_bang.x + r_bang.w - 28, r_bang.y + r_bang.h - 10))
        s5p = c_5p.resize((int(c_5p.width * 0.70), int(c_5p.height * 0.70)), Image.Resampling.LANCZOS)
        sb = c_b.resize((int(c_b.width * 0.70), int(c_b.height * 0.70)), Image.Resampling.LANCZOS)

        patched = base.copy()
        draw = ImageDraw.Draw(patched)
        draw.rectangle((r_slot.x + 5, r_slot.y + 5, r_slot.x + r_slot.w - 5, r_slot.y + r_slot.h - 5), fill=(0, 0, 0))
        cy = r_slot.y + (r_slot.h - s5p.height) // 2
        patched.paste(s5p, (r_slot.x + 8, cy))
        patched.paste(sb, (r_slot.x + 8 + s5p.width + 2, cy))

        for sz in [None, (1920, 1080), (1280, 720), (908, 511)]:
            im = patched if sz is None else patched.resize(sz, Image.Resampling.LANCZOS)
            with self.subTest(size=sz or patched.size):
                m = detect_menu(im)
                self.assertEqual(len(m.nav_sections), 18)
                s17 = m.nav_sections[17]
                self.assertEqual(s17.status, MenuEntryStatus.ELIGIBLE)
                self.assertTrue(s17.is_grid_nav)
                self.assertFalse(s17.is_double_bang_nav)

    def test_double_bang_nav_selected_and_completed_variants(self) -> None:
        base = Image.open(UX / "mv2-levels0.png").convert("RGB")
        ms0 = detect_menu(base)

        def _recolor_nav(selected_idx: int, yellow_idxs: set[int]) -> Image.Image:
            out = base.copy()
            px = out.load()
            assert px is not None
            for i, s in enumerate(ms0.nav_sections):
                r = s.rect
                pad = max(3, int(min(r.w, r.h) * 0.10))
                is_sel = i == selected_idx
                is_yellow = i in yellow_idxs and s.status != MenuEntryStatus.LOCKED
                for y in range(r.y + pad, r.y + r.h - pad):
                    for x in range(r.x + pad, r.x + r.w - pad):
                        pr, pg, pb = px[x, y]
                        if max(pr, pg, pb) > 150:
                            px[x, y] = (230, 230, 0) if is_yellow else (255, 255, 255)
                        else:
                            px[x, y] = (80, 80, 10) if is_sel else (0, 0, 0)
            return out

        variants = [
            ("selected_eligible_double_bang", 9, set(), MenuEntryStatus.ELIGIBLE),
            ("selected_completed_double_bang", 9, {9}, MenuEntryStatus.COMPLETED),
            ("selected_single_bang", 1, {9}, MenuEntryStatus.COMPLETED),
        ]
        for label, sel_idx, yellow_idxs, exp_db_status in variants:
            patched = _recolor_nav(sel_idx, yellow_idxs)
            for sz in [None, (1920, 1080), (1280, 720), (908, 511)]:
                im = patched if sz is None else patched.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(variant=label, size=sz or patched.size):
                    ms = detect_menu(im)
                    self.assertEqual([i for i, s in enumerate(ms.nav_sections) if s.selected], [sel_idx])
                    self.assertEqual([i for i, s in enumerate(ms.nav_sections) if s.is_double_bang_nav], [9])
                    self.assertEqual(ms.nav_sections[9].status, exp_db_status)
                    self.assertFalse(ms.nav_sections[1].is_double_bang_nav)

    def test_synthetic_locked_cell_in_grid(self) -> None:
        base = Image.open(UX / "grid-unsolved.png").convert("RGB")
        # Grab a real lock icon crop from level-list-unsolved.png
        ll_im = Image.open(UX / "level-list-unsolved.png").convert("RGB")
        ll_state = detect_menu(ll_im)
        lock_entry = next(e for e in ll_state.entries if e.status == MenuEntryStatus.LOCKED)
        pad = max(3, int(min(lock_entry.rect.w, lock_entry.rect.h) * 0.14))
        lock_crop = ll_im.crop((
            lock_entry.rect.x + pad,
            lock_entry.rect.y + pad,
            lock_entry.rect.x + lock_entry.rect.w - pad,
            lock_entry.rect.y + lock_entry.rect.h - pad,
        ))

        grid_before = detect_menu(base)
        target = next(
            e for e in grid_before.entries if e.status == MenuEntryStatus.ELIGIBLE and e.bright_border
        )
        patched = base.copy()
        tp = max(3, int(min(target.rect.w, target.rect.h) * 0.16))
        resized_lock = lock_crop.resize(
            (target.rect.w - 2 * tp, target.rect.h - 2 * tp),
            Image.Resampling.LANCZOS,
        )
        patched.paste(resized_lock, (target.rect.x + tp, target.rect.y + tp))

        grid_after = detect_menu(patched)
        after_cell = next(e for e in grid_after.entries if e.grid_pos == target.grid_pos)
        self.assertEqual(after_cell.status, MenuEntryStatus.LOCKED)
        cnts_before = self._counts(grid_before.entries)
        cnts_after = self._counts(grid_after.entries)
        self.assertEqual(cnts_after[MenuEntryStatus.LOCKED], cnts_before[MenuEntryStatus.LOCKED] + 1)
        self.assertEqual(cnts_after[MenuEntryStatus.ELIGIBLE], cnts_before[MenuEntryStatus.ELIGIBLE] - 1)

    def test_synthetic_white_non_lock_cell_in_grid_is_eligible(self) -> None:
        base = Image.open(UX / "grid-unsolved.png").convert("RGB")
        grid_before = detect_menu(base)
        target = next(
            e for e in grid_before.entries if e.status == MenuEntryStatus.ELIGIBLE and e.bright_border
        )
        patched = base.copy()
        draw = ImageDraw.Draw(patched)
        cx, cy = target.rect.center
        hw = max(6, target.rect.w // 4)
        hh = max(2, target.rect.h // 10)
        draw.rectangle((cx - hw, cy - hh, cx + hw, cy + hh), fill=(255, 255, 255))

        grid_after = detect_menu(patched)
        after_cell = next(e for e in grid_after.entries if e.grid_pos == target.grid_pos)
        self.assertEqual(after_cell.status, MenuEntryStatus.ELIGIBLE)

    def test_unknown_on_non_menu_screens(self) -> None:
        non_menus = [
            UX / "rules-start-dialog.png",
            UX / "failure.png",
            UX / "perfectclear.png",
            RULES2 / "2g-board.png",
            RULES1 / "a-board.png",
        ]
        for path in non_menus:
            with self.subTest(file=path.name):
                ms = detect_menu(Image.open(path).convert("RGB"))
                self.assertEqual(ms.kind, MenuScreenKind.UNKNOWN)

        blank = Image.new("RGB", (1280, 720), (0, 0, 0))
        self.assertEqual(detect_menu(blank).kind, MenuScreenKind.UNKNOWN)

    def test_exit_button_detection_and_offset(self) -> None:
        puzzle_paths = [
            RULES2 / "2g-board.png",
            RULES2 / "2e-board.png",
            UX / "failure.png",
            UX / "perfectclear.png",
            RULES1 / "a-board.png",
            RULES1 / "hash-plus-board.png",
        ]
        for path in puzzle_paths:
            base = Image.open(path).convert("RGB")
            for sz in [None, (1920, 1080), (1280, 720)]:
                im = base if sz is None else base.resize(sz, Image.Resampling.LANCZOS)
                with self.subTest(file=path.name, size=sz or base.size):
                    rect = detect_exit_button(im)
                    self.assertIsNotNone(rect)
                    assert rect is not None
                    self.assertGreater(rect.center[0], im.width * 0.92)
                    self.assertLess(rect.center[1], im.height * 0.15)
                    self.assertAlmostEqual(rect.w / rect.h, 1.0, delta=0.25)

            # With a 40px window title bar
            bar_h = 40
            native_rect = detect_exit_button(base)
            assert native_rect is not None
            with_bar = Image.new("RGB", (base.width, base.height + bar_h), (220, 220, 220))
            with_bar.paste(base, (0, bar_h))
            bar_rect = detect_exit_button(with_bar)
            self.assertIsNotNone(bar_rect)
            assert bar_rect is not None
            self.assertEqual(bar_rect.y, native_rect.y + bar_h)

        # Menu screens have no top-right X exit button
        for fname in [
            "level-list-unsolved.png",
            "level-list-full.png",
            "extra-levels.png",
            "grid-solved.png",
            "grid-unsolved.png",
            "mv2-levels0.png",
            "mv2-levels1.png",
            "mv2-levels2.png",
            "mv2-grid.png",
            "mv2-grid2.png",
        ]:
            with self.subTest(menu=fname):
                self.assertIsNone(detect_exit_button(Image.open(UX / fname).convert("RGB")))

    def test_entries_match(self) -> None:
        a_grid = MenuEntry(Rect(10, 10, 50, 50), MenuEntryStatus.ELIGIBLE, (0.1, 0.1), (0.05, 0.05), grid_pos=(2, 3))
        b_grid = MenuEntry(Rect(90, 90, 50, 50), MenuEntryStatus.COMPLETED, (0.9, 0.9), (0.05, 0.05), grid_pos=(2, 3))
        c_grid = MenuEntry(Rect(10, 10, 50, 50), MenuEntryStatus.ELIGIBLE, (0.1, 0.1), (0.05, 0.05), grid_pos=(2, 4))
        self.assertTrue(entries_match(a_grid, b_grid))
        self.assertFalse(entries_match(a_grid, c_grid))

        # Level list matching by normalized center
        fp1 = tuple([1] * 128 + [0] * 128)
        fp2 = tuple([0] * 128 + [1] * 128)
        ll_a = MenuEntry(Rect(100, 100, 80, 80), MenuEntryStatus.ELIGIBLE, (0.40, 0.30), (0.04, 0.06), fingerprint=fp1)
        ll_b = MenuEntry(Rect(105, 102, 80, 80), MenuEntryStatus.ELIGIBLE, (0.405, 0.305), (0.04, 0.06), fingerprint=fp2)
        ll_c = MenuEntry(Rect(300, 300, 80, 80), MenuEntryStatus.ELIGIBLE, (0.60, 0.50), (0.04, 0.06), fingerprint=fp1)
        self.assertTrue(entries_match(ll_a, ll_b))
        # Same scale -> no fingerprint fallback
        self.assertFalse(entries_match(ll_a, ll_c))
        # Significant scale change -> fingerprint IoU fallback matches identical glyph
        ll_scaled = MenuEntry(Rect(300, 300, 120, 120), MenuEntryStatus.ELIGIBLE, (0.60, 0.50), (0.06, 0.09), fingerprint=fp1)
        self.assertTrue(entries_match(ll_a, ll_scaled))

    def test_perfect_clear_dialog_two_buttons_ocr_fallback(self) -> None:
        base = Image.open(UX / "perfectclear.png").convert("RGB")
        st_orig = ScreenReader().read(base)
        self.assertEqual(st_orig.status, GameStatus.PERFECT_CLEAR)
        nxt = st_orig.dialog.buttons["Next Level"]
        # Mask out the "Next Level" button with modal background color (45, 45, 45)
        masked = base.copy()
        draw = ImageDraw.Draw(masked)
        draw.rectangle((nxt.x - 4, nxt.y - 4, nxt.x + nxt.w + 4, nxt.y + nxt.h + 4), fill=(45, 45, 45))

        dlg, _yellow_next = detect_dialog(masked)
        self.assertEqual(dlg.kind, DialogKind.PERFECT_CLEAR)
        self.assertIn("Restart", dlg.buttons)
        self.assertIn("Back", dlg.buttons)
        self.assertNotIn("Next Level", dlg.buttons)


if __name__ == "__main__":
    unittest.main()
