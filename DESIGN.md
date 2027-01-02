# Architecture & Design: `14 Minesweeper Variants 2` Windows Solver

## 1. Goals & Requirements

`mv_solver` is a pure-Python Windows desktop automation and deterministic constraint-satisfaction solver for **14 Minesweeper Variants 2**.

Core requirements:
1. Locate the game window (`Class="Engine"`, `Caption="Minesweeper Variants 2"`).
2. Capture client-area screenshots cleanly across arbitrary resolutions and DPI scaling factors.
3. Parse the upper-left HUD (active rules, total mines, remaining mines, remaining unrevealed cells) and lower-left puzzle tag (`[RULE]...NxM-T-SEED`).
4. Detect single boards (`5x5`–`8x8`), dual-board layouts (primary + secondary boards such as `2E`, `2E^`, `2L`, `2L'`, `2U`, `2U'`), and 3-grid layouts (such as `[2EL&]` and `2W` = `[2U][2U'][&&]`).
5. Detect end-of-level modal dialogs (**failure** `"You clicked a mine!"` and **perfect clear** `"Perfect clear!"`) and solved state (yellow `>>` button with `0/0` remaining).
6. Compute **only deterministically provable** moves (never guess).
7. Inject mouse inputs cleanly (right-click = flag/lock, left-click = reveal/reject) and re-capture after moving.
8. Support composable rule combinations (e.g., `[2G][2X]`, `[2H][2P]`), delivered in phases starting with **Phase 1: Core Pipeline + `[R]` + `[V]` + `[2G]`**.

---

## 2. Technology Choices

- **Language**: Python 3.10+
- **Imaging & OCR**: `Pillow` + pure-Python scale-invariant template matching (`mv_solver/vision/glyph_templates.json`) with topological hole counting. Zero external OCR binaries (no Tesseract install required).
- **Win32 Integration**: Pure `ctypes` (`user32`, `gdi32`, `shcore`) — no `pywin32` dependency, safe to import on Linux/macOS for offline testing.
- **Solver Engine**: Trail-based backtracking constraint solver with composable `RuleConstraint` plugins and fixpoint unit propagation (zero external dependencies). Designed so an optional OR-Tools CP-SAT backend can plug into the same interface for Phase 3/4 hard multi-rule puzzles.
- **Packaging**: Can be distributed as a standalone Windows `.exe` via PyInstaller (`--onefile --add-data "mv_solver/vision/glyph_templates.json;mv_solver/vision"`).

---

## 3. System Architecture & Data Flow

```text
+------------------------------------------------------------------------+
|                        Win32 Automation Layer                          |
|  window.py (FindWindowW/EnumWindows, DPI v2)                           |
|  capture.py (PrintWindow PW_CLIENTONLY|PW_RENDERFULLCONTENT / BitBlt)  |
|  input_driver.py (SendInput virtual desktop, cursor parking, ESC stop) |
+----------------------------------+-------------------------------------+
                                   | PIL.Image (RGB client area)
                                   v
+------------------------------------------------------------------------+
|                     Resolution-Independent Vision                      |
|  board_detector.py  -> normalize_canvas() + single/dual grid detection |
|  dialog.py          -> modal box, button rects, yellow >> check        |
|  hud.py             -> underline strip + template OCR for HUD & tag    |
|  cell_classifier.py -> relative luminance fg/bg, flags, ?, clues       |
|  glyphs.py          -> 16x16 NCC + aspect ratio + hole count           |
+----------------------------------+-------------------------------------+
                                   | GameState
                                   v
+------------------------------------------------------------------------+
|                     Composable Constraint Solver                       |
|  base.py   -> SolverState (O(1) trail undo) + RuleConstraint ABC       |
|  rules/    -> GlobalMineCount [R], Vanilla [V], Group [2G], ...        |
|  engine.py -> witness + assumption refutation (never guesses on TO)    |
+----------------------------------+-------------------------------------+
                                   | list[Move]
                                   v
+------------------------------------------------------------------------+
|                       Controller & CLI Loop                            |
|  controller.py -> consistency retry, single/batch mode, frame diff     |
|  cli.py        -> solve | inspect | capture                            |
+------------------------------------------------------------------------+
```

---

## 4. Win32 Integration & DPI Handling

1. **DPI Awareness**: On startup on Windows, `enable_dpi_awareness()` calls `SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)` (`-4`), falling back to `shcore.SetProcessDpiAwareness(2)`, then `user32.SetProcessDPIAware()`.
2. **Window Lookup**: `find_game_window(class_name="Engine", caption="Minesweeper Variants 2")` tries `FindWindowW` first and falls back to `EnumWindows` matching exact class `"Engine"` and caption prefix `"Minesweeper Variants 2"`.
3. **Capture**: `capture_client_area(hwnd)` allocates a 32-bit top-down BGRA DIB section (`CreateDIBSection`) and calls `PrintWindow(hwnd, mem_dc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)`. If `PrintWindow` fails or returns an all-black frame (`getbbox() is None`), it falls back to desktop `BitBlt` from the window's screen-space client origin. All GDI handles are released in `finally`.
4. **Input Injection**: `click_client(hwnd, cx, cy, button)` converts client coordinates via `ClientToScreen`, maps them into normalized virtual-desktop coordinates `[0..65535]` using `GetSystemMetrics(SM_XVIRTUALSCREEN / SM_YVIRTUALSCREEN / SM_CXVIRTUALSCREEN / SM_CYVIRTUALSCREEN)`, and sends properly sized 64-bit `INPUT` structs (`MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK`). After clicking, the cursor parks at a neutral location `(0.5 * w, 0.12 * h)` so the cell hover highlight does not alter the next screenshot.
5. **Emergency Abort**: `GetAsyncKeyState(VK_ESCAPE)` is polled before every action and iteration.

---

## 5. Resolution-Independent Vision Pipeline

All thresholds and search windows are expressed as fractions of image width/height or relative luminance against local cell backgrounds:

1. **Canvas Normalization (`board_detector.normalize_canvas`)**:
   - Detects non-black top window title bars (e.g., `2h-board.png`'s green bar) by scanning the top 5% of rows for high brightness/saturation and records `(offset_x, offset_y)`.
   - All returned `GridGeometry` and `Rect` coordinates are shifted back into original screenshot/client-area coordinates so clicks always hit the exact target.
2. **Dialog & Completion Detection (`dialog.py`)**:
   - **Yellow Next-Level Button**: Scans the top-right `>>` icon (`x ∈ [0.76w, 0.89w]`, `y ∈ [0.01h, 0.15h]`) for saturated yellow pixels (`R>180, G>180, B<60`) above area ratio `0.0003`.
   - **Modal Overlay Box**: Checks interior neutral dark-gray background (`32 ≤ R,G,B ≤ 62`, low chroma) at multiple non-text corners plus horizontal medium-gray borders (`110..170`) spanning `> 70%` of width.
   - **Classification**:
     - `PERFECT_CLEAR`: Header matches `"perfect"`/`"clear"` (or yellow `>>` with 1 header line and 3 buttons). Buttons mapped to `Next Level`, `Restart`, `Back`.
     - `FAILURE`: Header matches `"clicked"`/`"mine"`/`"undo"` (or non-yellow `>>` with `≥ 2` header lines). Buttons mapped to `Why?`, `Hint`, `Restart`, `Undo`.
3. **HUD & Puzzle Tag Parsing (`hud.py`)**:
   - Upper-left HUD region (`x ∈ [0.01w, 0.67w]`, `y ∈ [0.015h, 0.22h]`): splits horizontal text lines, strips thin white underlines under labels like `[R] Mine Count` / `[2G] Group` (clearing bottom-20% rows that contain horizontal runs wider than `2.0 * line_height`), and recognizes characters via template NCC.
   - Lower-left tag region (`x ∈ [0.045w, 0.52w]`, `y ∈ [0.90h, 0.99h]`): parses `[2G][2X][@c]6x6-12-819 (Expert Mode)` to cross-check rules, checkerboard coloring (`[@c]`), dimensions, and total mine count.
4. **Grid Detection (`board_detector.detect_grids`)**:
   - Scans horizontal bright lines (`lum > 190`) in `[0.18h, 0.88h]` and verifies uniform spacing for `5..8` rows (`6..9` lines).
   - Scans vertical lines restricted strictly to the detected `[y0, y1]` band (`≥ 85%` bright coverage).
   - If vertical lines split across a horizontal gap `> 1.3 * cell_h`, returns `(primary_grid, secondary_grid)` for dual-board rules (`2E`, `2L`).
5. **Cell Classification (`cell_classifier.py`)**:
   - Crops inner cell inset by 11% to exclude grid borders and slight sub-pixel rounding at non-native resolutions.
   - Estimates `bg_lum` from the median luminance of the 2px inset perimeter ring.
   - `colored`: `45 ≤ bg_lum ≤ 105` when coloring is active (`[@c]`, `2F`, `2X`).
   - `FLAG`: yellow pixel fraction (`R>160, G>160, B<70`) `> 0.005`.
   - `UNREVEALED`: foreground pixel (`lum > bg_lum + 35`) fraction `< 0.004`.
   - `CLUE` / `HIDDEN_CLUE`: tight foreground crop checked for `dimmed = (peak_lum < 190)` and recognized via `glyphs.recognize_board_glyph()` (16x16 NCC + aspect ratio + 4-connected hole count + `?` two-component detector).

---

## 6. Composable Solver Design

Rules are factored into two orthogonal categories registered in `mv_solver/solver/rules/`:

- **Global / Mine-Structure Constraints** (`is_clue_rule = False`): restrict valid mine patterns independent of how clue numbers are computed. All active structural rules are stacked simultaneously.
- **Clue-Interpretation Constraints** (`is_clue_rule = True`): interpret revealed clue values on the board. If no alternate clue rule is active, `[V]` (Vanilla 8-neighbor count) is used automatically.

### Sound Proof Algorithm (`SolverEngine.find_forced_moves`)

1. Initialize `SolverState` from `GameState` (`FLAG -> 1`, `CLUE`/`HIDDEN_CLUE -> 0`, `UNREVEALED -> -1`).
2. Run fixpoint propagation across all active constraints.
3. Solve for an initial witness assignment `S_0` using trail-based backtracking + MRV/frontier/rule-priority branching.
4. Initialize candidate sets from `S_0`: `cand_mine = {u : S_0[u] == 1}`, `cand_safe = {u : S_0[u] == 0}`.
5. For each candidate cell `u` (prioritizing frontier cells adjacent to clues/flags):
   - Query feasibility under the opposite assumption (`u = 0` or `u = 1`).
   - If a counterexample witness `S_k` exists, intersect **both** `cand_mine` and `cand_safe` with `S_k` immediately (eliminating many candidates per search).
   - If proven UNSAT (and **not** timed out), `u` is deterministically forced (`FLAG` or `REVEAL`).
   - If a query hits `node_limit`, it is **never** treated as UNSAT, preserving 100% soundness.

---

## 7. Complete Rule Specifications (from `rules2/`)

| Code | Name | Category | Exact Rule Specification | Secondary Board / UI Notes |
|---|---|---|---|---|
| `R` | Mine Count | Global | Total mines on the board equals `total_mines` (from HUD `[R] Mine Count: T`). | HUD displays `(Remaining mines/cells: m/c)`. |
| `V` | Vanilla | Clue | Each clue equals the number of mines in its 8 surrounding cells. `?` hides the clue value (cell is still provably safe). | Default clue rule when no variant clue rule is active. |
| `2A` | Area | Clue | Each clue equals the **sum of areas** of all distinct 4-connected mine regions orthogonally adjacent to the clue cell. (A single connected region adjacent via multiple sides is counted once.) | Note: `2a-rule.png` confirms orthogonal adjacency to clue cell. |
| `2B` | Bridge | Global | Mines form 2 chains from left edge to right edge (3 chains on `7x7` or larger). A chain connects left and right sides via horizontally or diagonally adjacent mines. | See `2b-rule.png`. |
| `2B'` | Bridge' | Global + `[@c]` | Mines form chains from left edge to right edge connected **only diagonally**. | Checkerboard `[@c]` highlights diagonal parity; chains may cross. See `2bprime-rule.png` & `2bprime-rule2.png`. |
| `2C` | Connected | Global | (1) Every 4-connected mine region is a solid axis-aligned rectangle; (2) all mine regions together form a single 8-connected (diagonally connected) component. | See `2c-rule.png`. |
| `2D` | Deviation | Clue | Each clue equals the number of mines in the `3x3` area centered on the cell directly **above** it (`(r-1, c)`). | Top-row clues still center on `(-1, c)` clipped to the board. |
| `2D'` | Deviation' | Clue | Each clue equals the number of mines in the surrounding `3x3` area **excluding the bottom row**. | Counts up to 5 neighbors (`(r-1, c±1)`, `(r-1, c)`, `(r, c±1)`). See `2dprime-rule.png`. |
| `2E` | Encrypted | Clue | Clue digits `0..K-1` are substituted bijectively with letters `A..` (each letter ↔ unique number). | **Secondary board** (`K x K`): Left-click rejects `L=d`, right-click locks `L=d`. |
| `2E^` | Encrypted^ | Clue | Each letter corresponds to **2 possible numbers**, and each number corresponds to **2 letters** (two clues with the same letter independently pick from that letter's 2 numbers). | **Secondary board** (`K x K`, 2-regular): exact 2 `O`s per row and per column. See `2ecaret-rule.png`. |
| `2E'` | Self-Referential | Clue | If a letter clue `X` sees `N` mines in the neighboring 8 cells, then the board cell marked `X=N` (row `N`, column `X`) is a mine. | Single board; unrevealed cells show dim `X=N` labels. Counts `N ≥ rows` are invalid for letter clues. See `2eprime-rule*.png`. |
| `2F` | Flowers | Global + `[@c]` | Checkerboard coloring (`[@c]`): every **colored-cell** mine has **exactly 1** mine among its 4 orthogonally adjacent cells. | Checkerboard cells have dark-gray background (`rgb ~ 76,76,76`). |
| `2G` | Group | Global | Every 4-connected (orthogonally connected) mine region has **exact size 4**. Diagonal adjacency between separate groups is permitted. | **Implemented in Phase 1.** Implies `total_mines % 4 == 0`. |
| `2G'` | Group' | Global | Every 4-connected (orthogonally connected) mine region has **exact size 3**. Diagonal adjacency between separate groups is permitted. | Implies `total_mines % 3 == 0`. See `2gprime-rule.png`. |
| `2H` | Horizontal | Global | Every mine must have at least one horizontally adjacent mine (`(r, c-1)` or `(r, c+1)`). | See `2h-rule.png`. |
| `2I` | Incompleteness | Clue | Each clue equals the number of mines in **7 of the surrounding 8 cells**; the same 7 relative positions are shared by all clues. | **Secondary `3x3` board** with `7` in center `(1,1)`: 7 outer cells `O` (`SECONDARY_LOCKED`), 1 excluded cell `X` (`SECONDARY_REJECTED`). See `2i-rule.png`. |
| `2L` | Liar | Clue | A liar clue is either `actual + 1` or `actual - 1` (never equal). Each row and each column contains **exact 1** liar. | **Secondary board** marks liar cell positions (`O`/`X`); liar clues show `±`. |
| `2L'` | Liar' | Clue | A liar clue is either `actual + 1` or `actual - 1`. Each row and each column contains **exact 1 non-liar** only. | **Secondary board** marks **non-liar** positions as `O` and liars/mines/`?` as `X`; liar clues show `±`. See `2lprime-rule.png`. |
| `2E`+`2L` (`[2E][2L]` / `[2EL&]`) | Encrypted + Liar | Clue (2-Grid or 3-Grid) | Combined Encrypted (`[2E]`/`[2E^]`) and Liar (`[2L]`/`[2L']`): truth clues equal `cipher(L)`, liar clues equal `cipher(L) ± 1`. | **2-grid shared layout** (no `[&&]`): single `k x k` `secondary_board` simultaneously encodes letter-to-digit cipher `(d, l_col)` and primary liar/non-liar position `(r, c)`. **3-grid `[&&]` layout**: left = liar matrix (`tertiary_board`), center = primary board (`A?`/`B±`), right = cipher matrix (`secondary_board`). See `2el-board.png`. |
| `2M` | Modulo | Clue | Each clue equals `(mines in 8 surrounding cells) mod 3`. | Values in `{0, 1, 2}`. |
| `2P` | Product | Clue | Each clue equals the product of Euclidean distances from the clue cell to its **nearest two** mines. | Displayed with radicals like `√2`, `√5`, `√10`, `2√2`, `2√5`. |
| `2S` | Segment | Global | Each row contains **exactly one** non-empty consecutive horizontal segment of mines. | Every row has `≥ 1` mine in a single contiguous run. |
| `2S'` | Segment' | Global | No two **consecutive** mine segments in the same row have the same length (wrapping circularly so the first and last segments in a row also differ when there are `≥ 2` segments). | Empty rows are permitted. See `2sprime-rule.png`. |
| `2T` | Triplet | Global | Neither mines nor non-mines may form 3 consecutive cells in any row or column. | Standard `XXX`/`OOO` forbidden constraint. |
| `2U` | Unbalanced | Global | Each column on the primary board contains a **different number of mines**. | **Secondary/tertiary board** (`cols x cols` or `(rows+1) x cols`): `A..` = columns `0..cols-1`, `0..` = column mine count. Shares the single `k x k` secondary tracking board with `[2E]` in `[2U][2E]` (2-grid), `[2U][2E][2L]`/`[2U][2U'][2E]` (3-grid), and with `[2L]`/`[2L']` in 2-grid `[2U][2L]`/`[2U][2L']` (no `[&&]`); uses the tertiary board in 3-grid `[2U][2L][&&]` / `[2I]` / `[2E^]`. See `2u-rule.png`. |
| `2U'` | Unbalanced' | Global | Each row on the primary board contains a **different number of mines**. | **Tertiary/secondary board** (`rows x rows` or `rows x (cols+1)`): rows `0..rows-1` match the row labels (`V..Z`, etc.) to the left of the primary grid, columns `0..` = row mine count. Shares the single `k x k` secondary board with `[2L]`/`[2L']` in 2-grid `[2U'][2L]`/`[2U'][2L']` (no `[&&]`), and pairs with `[2U]` in the 3-grid `2W` (`[2U][2U'][&&]`) variant (left = `[2U']` tertiary, center = primary, right = `[2U]` secondary). See `2w-board.png`. |
| `2X` | Cross | Clue + `[@c]` | Each clue displays two unordered digits `(a, b)` = mine counts in the colored cells and non-colored cells among the 8 surrounding cells. | Requires checkerboard `[@c]` + two-digit cell parser. |
| `2X'` | Cross' | Clue + `[@c]` | Each single-digit clue equals the number of mines in the colored cells **or** the non-colored cells among the 8 surrounding cells. | Requires checkerboard `[@c]`. See `2xprime-rule.png`. |
| `2Z` | Zero-sum | Global + `[@c]` | Each row has the same number of mines in colored and uncolored cells. | Requires checkerboard `[@c]`; implies even total mines. See `2z-rule.png`. |

---

## 8. Phased Implementation Roadmap

- **Phase 1 (Complete)**: Core Win32 + Vision + Controller + CLI + Composable Solver framework, with **`[R]`, `[V]`, and `[2G]`** implemented and fuzz-tested.
- **Phase 2 (Complete)**: Added **`[2H]`, `[2T]`, `[2S]`, `[2F]`, `[2D]`, `[2M]`**, and hardened two-digit parser + **`[2X]`** (enabling multi-rule `[2G][2X]` from `plus-board2.png`).
- **Phase 3 (Complete)**: Added **`[2A]`** (Area, incl. multi-digit clues), **`[2B]`** (Bridge, exact forward-backward arc consistency), **`[2C]`** (Connected, 2×2 rectangle + articulation-point 8-connectivity), and radical OCR (`√`) + **`[2P]`** (Product, enabling `[2H][2P]` from `plus-board.png`).
- **Phase 4 (Complete)**: Added uppercase letter templates (`A`–`H`), `±` liar superscript detection, secondary-board `O`/`X` classification, unified trail-undoable secondary variables in `SolverState`, shared exact bipartite-matching (AllDifferent) propagator, **`[2E]`** (Encrypted), **`[2L]`** (Liar), and secondary-board action injection (`SECONDARY_REJECT`, `SECONDARY_LOCK`). **All 16 MV2 rules implemented!**
- **MV1 Support (Complete)**: Added full support for **14 Minesweeper Variants** (`"Minesweeper Variants"`, class `"Engine"`).

---

## 9. 14 Minesweeper Variants (MV1) Support

### Window Auto-Detection (`mv_solver/win32/window.py`)
- `_select_game_window(candidates, class_name, caption, game)` enumerates all visible `Engine` windows without short-circuiting so multiple-window detection is exact.
- Explicitly guards against the prefix collision where `"Minesweeper Variants 2".startswith("Minesweeper Variants")`.
- Default behavior (no `--game` / `--caption`): auto-selects a single MV1 or MV2 window, or raises `Win32Error` (exit code `2`) if multiple matching windows are found.
- CLI flags `-g`/`--game {1,2}` and `--caption` are mutually exclusive on both `solve` and `capture`.

### Vision & `[#]` Hashtag Parsing
- `board_detector.py`: extends `y_hi` to `0.920` (MV1 8x8 boards span `y ∈ [0.218, 0.908]`) and upgrades `_select_best_uniform_run()` to arithmetic-progression subsequence search so the `[#]` legend box horizontal border does not break grid detection.
- `glyph_templates.json`: adds MV1 HUD glyphs (`#`, `'`, `K`, `N`, `O`, `Q`, `W`, `U`, `!`), real game-rendered board `8` samples, and the `hash_subscripts` bank (`E`, `L`, `M`, `N`, `P`, `V`, `W`, `X`).
- `hud.py`: disambiguates MV1 rules by rule name/description (handling prime OCR confusions and lower-resolution broken brackets), shifts BL tag crop to `y0_frac=0.914`, and ignores `!` difficulty markers when selecting rules (preserving `!` in `puzzle_id`).
- `cell_classifier.py`: parses `[W]` Wall (1–2 rows, validated against the 22 exact `VALID_WALL_TUPLES`), `[E']` Eyesight' (`↔`/`↕`/`0`, checked before `?`), multi-digit `[E]`/`[M]`, and `[#]` per-cell subscript tags (`V, M, L, W, N, X, P, E`) with asymmetric bottom padding + inset `bg_lum` ring so thin `L` strokes survive 1280x720 downscaling.

### MV1 Rule Specifications (from `rules1/`)

| Code | Name | Category | Exact Rule Specification |
|---|---|---|---|
| `A` | Anti-knight | Global | No two mines are a knight's move apart. |
| `B` | Balance | Global | Equal number of mines in every row and every column. |
| `C` | Connected | Global | All mines form a single 8-connected component (no rectangle rule). |
| `D` | Dual | Global | Every 4-connected mine region has exact size 2 (diagonal touching allowed). |
| `D'` | Battleship | Global | Straight 1x1–1x4 blocks; no diagonal touching, no 5-in-a-row H/V. |
| `H` | Horizontal | Global | No two mines touch horizontally (with row packing upper bound). |
| `O` | Outside | Global | All non-mines are 4-connected; all mines 4-connect to the board border. |
| `Q` | Quad | Global | Every 2x2 area contains at least 1 mine. |
| `S` | Snake | Global | All mines form a single non-self-touching 4-connected simple path. |
| `T` | Triplet | Global | No 3 mines in a row horizontally, vertically, or diagonally. |
| `T'` | Triplet' | Global | Every mine belongs to a 3-in-a-row horizontally, vertically, or diagonally. |
| `U` | Unary | Global | No two mines touch orthogonally (diagonal touching allowed). |
| `E` | Eyesight | Clue | Non-mines visible in 4 orthogonal directions including self (mines block). |
| `E'` | Eyesight' | Clue | Signed difference `(U + D) - (L + R)` of visible non-mines (`↕`, `↔`, `0`). |
| `K` | Knight | Clue | Number of mines within a knight's move. |
| `L` | Liar | Clue | Every clue is `actual + 1` or `actual - 1` (no secondary board). |
| `M` | Multiple | Clue + `[@c]` | Each mine in a colored cell counts as 2 in `neigh8` (mine count unaffected). |
| `N` | Negation | Clue + `[@c]` | Absolute difference `|colored_mines - uncolored_mines|` in `neigh8`. |
| `P` | Partition | Clue | Number of consecutive mine runs on the cyclic 8-neighbor ring. |
| `W` | Wall | Clue | Sorted lengths of consecutive mine runs on the cyclic 8-neighbor ring. |
| `W'` | Longest Wall | Clue | Maximum consecutive mine run length on the cyclic 8-neighbor ring. |
| `X` | Cross | Clue | Mines in orthogonal cross within Manhattan distance 2. |
| `X'` | Mini Cross | Clue | Mines in 4 orthogonal neighbors (distance 1). |
| `#` | Hashtag | Clue + `[@c]` | Per-cell clue rule indicated by bottom-right subscript (`V, M, L, W, N, X, P, E`). Stacks freely with global rules (`+#`). |
