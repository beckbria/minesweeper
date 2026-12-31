# `mv_solver` — 14 Minesweeper Variants (1 & 2) Solver

Pure-Python Windows automation and deterministic constraint-satisfaction solver for **14 Minesweeper Variants (MV1)** and **14 Minesweeper Variants 2 (MV2)**.

Currently implements the full Win32 capture/input pipeline (with automatic window detection across both games), resolution-independent vision engine, modal dialog detection, composable solver framework, dual-board secondary interaction (`SECONDARY_REJECT` / `SECONDARY_LOCK`), and **all rules for both games**:
- **Shared**: `[R]`, `[V]`
- **MV1 (24 rules)**: `[A]`, `[B]`, `[C]`, `[D]`, `[D']`, `[E]`, `[E']`, `[H]`, `[K]`, `[L]`, `[M]`, `[N]`, `[O]`, `[P]`, `[Q]`, `[S]`, `[T]`, `[T']`, `[U]`, `[W]`, `[W']`, `[X]`, `[X']`, `[#]` (including `+` multi-rule, `#` per-cell rule, `+#` combined, and `!` harder-difficulty puzzles)
- **MV2 (22 rules)**: `[2A]`, `[2B]`, `[2B']`, `[2C]`, `[2D]`, `[2D']`, `[2E]`, `[2E']`, `[2F]`, `[2G]`, `[2G']`, `[2H]`, `[2I]`, `[2L]`, `[2M]`, `[2P]`, `[2S]`, `[2S']`, `[2T]`, `[2X]`, `[2X']`, `[2Z]` (including multi-rule combinations such as `[2G][2X]` and `[2H][2P]`)

See [DESIGN.md](DESIGN.md) for the complete architecture and rule specifications.

## Installation (Windows / Linux)

```bash
pip install -r requirements.txt
pip install -e .
```

## CLI Usage

### Inspect an offline screenshot (works on Linux/macOS/Windows)

```bash
python -m mv_solver inspect rules1/hash-plus-board.png
python -m mv_solver inspect rules2/2g-board.png
python -m mv_solver inspect ux/failure.png
python -m mv_solver inspect ux/perfectclear.png
```

### Solve live on Windows

Open **14 Minesweeper Variants** (`"Minesweeper Variants"`, class `"Engine"`) or **14 Minesweeper Variants 2** (`"Minesweeper Variants 2"`, class `"Engine"`) to a supported board, then run:

```bash
# Auto-detects whichever game window is open (errors if both are open)
python -m mv_solver solve --dry-run

# Explicitly select MV1 (--game 1) or MV2 (--game 2) when both windows are open
python -m mv_solver solve --game 1 --mode batch
python -m mv_solver solve --game 2 --mode batch

# Or target a window by explicit caption (mutually exclusive with --game)
python -m mv_solver solve --caption "Minesweeper Variants" --dry-run

# Single-move mode (clicks one safe move at a time, then re-reads)
python -m mv_solver solve --mode single

# Batch mode (default; executes all currently provable moves per screenshot)
python -m mv_solver solve --mode batch --click-delay 0.15 --debug-dir debug_caps

# Perfect-clear 3 puzzles in a row (clicks "Next Level" and waits 2s between puzzles)
python -m mv_solver solve --mode batch --solve-count 3

# Keep solving until the lower-right perfect-solve counter reaches 10
python -m mv_solver solve --mode batch --solve-to 10

# Autocomplete every eligible section in a Level List or Grid menu
python -m mv_solver solve --mode batch --autocomplete

# Autocomplete the current section, then navigate to and autocomplete every remaining unsolved section
python -m mv_solver solve --mode batch --fullauto
```

Press **`Ctrl+Alt+Shift+Q`** (global hotkey — works even when the game window has focus; customize or disable with `--abort-hotkey`) or **`ESC`** at any time during live solving to abort cleanly.

### Capture a diagnostic screenshot on Windows

```bash
python -m mv_solver capture snapshot.png
python -m mv_solver capture mv1.png --game 1
```

## GUI Usage (Windows)

Launch the desktop GUI (with game selector, mode selector, Start/Stop buttons, global **`Ctrl+Alt+Shift+Q`** stop hotkey, and live output log):

```bash
python -m mv_solver.gui
# or
mv-solver gui
# or (console-less script installed via pip)
mv-solver-gui
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Bundling as a Windows `.exe`

```bash
pip install pyinstaller
# CLI executable
pyinstaller --onefile --name mv-solver --add-data "mv_solver/vision/glyph_templates.json;mv_solver/vision" -m mv_solver
# Console-less GUI executable
pyinstaller --onefile --windowed --name mv-solver-gui --add-data "mv_solver/vision/glyph_templates.json;mv_solver/vision" mv_solver/gui/__main__.py
```
