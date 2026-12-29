# `mv2_solver` — 14 Minesweeper Variants 2 Solver

Pure-Python Windows automation and deterministic constraint-satisfaction solver for **14 Minesweeper Variants 2**.

Currently implements the full Win32 capture/input pipeline, resolution-independent vision engine, modal dialog detection, composable solver framework, dual-board secondary interaction (`SECONDARY_REJECT` / `SECONDARY_LOCK`), and **all 16 rules: `[R]`, `[V]`, `[2A]`, `[2B]`, `[2C]`, `[2D]`, `[2E]`, `[2F]`, `[2G]`, `[2H]`, `[2L]`, `[2M]`, `[2P]`, `[2S]`, `[2T]`, `[2X]`** (including multi-rule combinations such as `[2G][2X]` and `[2H][2P]`).

See [DESIGN.md](DESIGN.md) for the complete architecture and specifications for all 15 rules.

## Installation (Windows / Linux)

```bash
pip install -r requirements.txt
pip install -e .
```

## CLI Usage

### Inspect an offline screenshot (works on Linux/macOS/Windows)

```bash
python -m mv2_solver inspect rules2/2g-board.png
python -m mv2_solver inspect rules2/failure.png
python -m mv2_solver inspect rules2/perfectclear.png
```

### Solve live on Windows

Open **14 Minesweeper Variants 2** to a supported board (`[V]` or `[2G]`), then run:

```bash
# Dry-run: read screen and print deduced moves without clicking
python -m mv2_solver solve --dry-run

# Single-move mode (clicks one safe move at a time, then re-reads)
python -m mv2_solver solve --mode single

# Batch mode (executes all currently provable moves per screenshot)
python -m mv2_solver solve --mode batch --click-delay 0.15 --debug-dir debug_caps

# Perfect-clear 3 puzzles in a row (clicks "Next Level" and waits 2s between puzzles)
python -m mv2_solver solve --mode batch --solve-count 3

# Keep solving until the lower-right perfect-solve counter reaches 10
python -m mv2_solver solve --mode batch --solve-to 10
```

Press **`ESC`** at any time during live solving to abort cleanly.

### Capture a diagnostic screenshot on Windows

```bash
python -m mv2_solver capture snapshot.png
```

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## Bundling as a Windows `.exe`

```bash
pip install pyinstaller
pyinstaller --onefile --name mv2-solver --add-data "mv2_solver/vision/glyph_templates.json;mv2_solver/vision" -m mv2_solver
```
