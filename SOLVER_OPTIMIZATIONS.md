# Minesweeper Variants Solver: Architecture, Optimizations & Codebase Audit

This document traces the design and evolution of `mv_solver` — the automated solver for **14 Minesweeper Variants (MV1)** and **14 Minesweeper Variants 2 (MV2)** — across all 54 commits in the repository and 31 prior project conversations. It explains how the solver is put together in plain English, walks through every major class of optimization added as harder puzzle combinations were encountered, and audits where those same techniques should be applied next across the remaining rules and variations.

> [!IMPORTANT]
> **The Golden Rule of Minesweeper Variants:** Unlike classic Minesweeper, both games forbid guessing. Every single click must be **100% logically forced** by the clues and active rules. If the solver runs out of search budget on a square, it skips that square rather than taking a chance.

---

## 1. System Architecture & Initial Algorithms

### How the Code Is Organized

The solver is organized as a four-stage assembly line inside `mv_solver/`, with zero external OCR binaries or third-party solver libraries (only Python and `Pillow`):

```mermaid
flowchart LR
    A["1. Win32 Desktop Layer"] --> B["2. Vision & OCR Layer"]
    B --> C["3. Constraint Solver Layer"]
    C --> D["4. Controller, CLI & GUI"]
    D -->|"Clicks & Re-captures"| A
```

1. **Win32 Desktop Layer (`mv_solver/win32/`)** — *Eyes, hands, and emergency brake.*
   - `window.py` finds the running game window (auto-detecting MV1 vs. MV2 while avoiding title-prefix collisions) and enables per-monitor DPI scaling so pixel coordinates are sharp.
   - `capture.py` takes clean screenshots of the game's inner area.
   - `input_driver.py` left-clicks safe squares and right-clicks mines, anchoring mouse coordinates carefully and parking the cursor afterward in a neutral blank spot so hover highlights do not taint the next screenshot.
   - `hotkey.py` listens globally for `Ctrl+Alt+Shift+Q` (alongside `ESC`) so a live run can be stopped instantly even while the game window has focus.

2. **Resolution-Independent Vision Layer (`mv_solver/vision/`)** — *Turning pixels into a structured board.*
   - `board_detector.py` trims window title bars and black letterbox/pillarbox margins, then finds the grid lines for single boards (`5x5` to `8x8`), side-by-side 2-grid layouts (such as cipher tables in `[2E]`/`[2E^]`, liar/non-liar grids in `[2L]`/`[2L']`, and column/row-count tables in `[2U]`/`[2U']`), and side-by-side **3-grid layouts** (`detect_all_grids`, such as `[2EL&]` where the `[2L]` liar matrix sits on the left, the primary board sits in the center, and the `[2E]` cipher table sits on the right, or `2W` = `[2U][2U'][&&]` where the `[2U']` row-count table sits on the left next to the primary row labels `V..Z` and the `[2U]` column-count table sits on the right).
   - `dialog.py` and `menu.py` detect intro rule popups, failure/clear dialogs, top-right fast-forward (`>>`) and auto-finish checkmark (`✓`) buttons, and level-selection menus (including MV2 multi-block level lists with darker-grey optional rows selected in natural row-major order, both classic boxed-header dual-rectangle grids and MV2 multi-band unboxed-header crossover grids like `6+` with connected-component block clustering, boxed `#`/`E2#`/`L2#` lower-left entries treated as clickable `solve_to=10` sections (while classic single-band grids keep their boxed headers excluded), and 4-tier bright-border prioritization — primary bright 7x7, then secondary bright such as MV2's right 2x7 or MV1's `#` 1x7, then primary dimmed, then secondary dimmed — and column-by-column 4-column sidebar navigation proceeding forward from the currently highlighted page and wrapping around, with `+`/`+!`-suffixed grid tabs, `&'`/`&'!` Phase-2 verification, and `!!` sidebar tab detection so `--autocomplete` and `--fullauto` solve each square on the `!!` page once (`solve_count=1`) while keeping all other non-grid pages including `!` at `solve_to=10`).
   - `hud.py`, `cell_classifier.py`, `glyphs.py`, and `reader.py` read the active rules (including `^`, `'`, `&`, MV2's `1`-prefixed MV1 crossover tags like `[1M]`, `[1W]`, `[1E']`, `[1#]`, and `1+2#` mixed-game Hashtag `[1#][2#]` with merged-bracket HUD re-segmentation), remaining mine count, checkerboard cell shading (`[@c]`), flags, hidden `?` squares, digits (including unencrypted multi-digit/out-of-cipher numbers in `[2E][1M]`/`[2E][1E]` and `[2L][1M]`/`[2L][1E]`), encrypted letters, `[2E^]` pipe-separated half/fully-decoded clues (`1|D`, `0|1`, `3|4`), encrypted Wall tuples (`wall_tokens`), square-root expressions (`2√2`, `3√10`, `6√2`, with adaptive per-cell left/right grid-border measurement, square-free radicand validation, dropped-glyph guards, and confidence-scored multi-threshold selection), directional arrows (`↔`, `↕`, including encrypted/liar `[1E']`), liar superscripts (`±`, `?` — including on encrypted letter clues like `A?` and `B±` in `[2EL&]` and surgically peeled in `[2L]`+Hashtag cells so nearby digits stay intact), dim tracking-grid hints (`A=0`), and per-cell Hashtag subscripts (`[#]`, `[#']`, `[2#]`, and game-prefixed `[1#][2#]` tags like `V`, `1M`, `1W`, `2M`, `2X`, `2P` with adaptive right/bottom border trimming on compact cells, plus unannotated 2-row 3- and 4-segment `[W]`/`[1W]` clues in both 2-over-1 (`1 1 / 2`), 1-over-2 (`1 / 1 1` under `[2L]` superscripts), and 2-over-2 (`1 1 / 1 1`) layouts, including ±1 liar Wall tuples under `[2L]`) using built-in template matching (`glyph_templates.json`).

3. **Composable Constraint Solver Layer (`mv_solver/solver/`)** — *Pure logical deduction.*
   - `models.py` hands a clean `GameState` snapshot (`board`, `secondary_board`, and optional `tertiary_board`) to `engine.py`, `base.py`, `symmetry.py`, and the plug-in rule modules under `mv_solver/solver/rules/`.
   - Rules split cleanly into two plug-and-play families:
     - **Global / Structural Rules** (`is_clue_rule = False`): Rules about what shapes or distributions mines are allowed to form across the whole board — for example, *"mines always come in groups of 4"* (`[2G]`), *"each column / each row has a different number of mines"* (`[2U]` Unbalanced / `[2U']` Unbalanced', combined in `2W`), *"mines form a single non-touching snake"* (`[S]`), *"every 2x2 block has a mine"* (`[Q]`), or *"total mines = 26"* (`[R]`). Any number of structural rules can be stacked together.
     - **Clue-Interpretation Rules** (`is_clue_rule = True`): Rules about what a revealed clue means — such as classic 8-neighbor count (`[V]`), shifted 3x3 window (`[2D]`), orthogonal region area (`[2A]`), distance product (`[2P]`), 1-to-1 or 2-to-2 letter ciphers (`[2E]`, `[2E^]`), row/column liars or non-liars (`[2L]`, `[2L']`), 2-grid shared and 3-grid combined Encrypted+Liar (`[2E][2L]` / `[2EL&]`), MV2 + MV1 **`2+1&` crossover** combinations (`crossover_2_1.py`, pairing `[2E]`, `[2E^]`, `[2L]`, `[2L']`, or `[2I]` with MV1 clue rules `[1K]`, `[1X]`, `[1X']`, `[1M]`, `[1N]`, `[1L]`, `[1P]`, `[1W]`, `[1W']`, `[1E]`, `[1E']`, or `[1#]`), or per-cell rule tags (`[#]`, `[2#]`, and mixed-game `1+2#` `[1#][2#]`).

4. **Controller, CLI & GUI Layer (`mv_solver/controller.py`, `mv_solver/cli.py`, `mv_solver/gui/`)** — *Running puzzles and full campaigns.*
   - Coordinates screen reading, consistency retries (so mid-animation frames are ignored), move execution, multi-puzzle loops (`--solve-count`, `--solve-to`), menu/grid progression (`--autocomplete`, `--fullauto`), structured failure diagnostics, and the Windows `tkinter` desktop app (`mv_solver/gui/app.py`).

---

### The Initial (Basic) Solver Algorithms

When the solver was first built in commit `e364a5c`, it relied on three foundational ideas that still underpin every solve today:

#### 1. Trail-Based Scratchpad (`SolverState`)
Think of `SolverState` (`mv_solver/solver/base.py`) as a scratchpad where each square is `UNKNOWN (-1)`, `SAFE (0)`, or `MINE (1)`. Whenever the solver tentatively marks a square during a "what-if" search, it appends that square's index to a simple undo stack called the **trail**.
- Instead of copying the entire board before every guess (which creates thousands of memory allocations per second), the solver just remembers the current length of the trail (`mark = len(trail)`).
- Backing out of a dead end (`undo_to(mark)`) simply pops indices off the end of the trail and resets them to `UNKNOWN` in instant constant time per square.
- When secondary boards (`[2E]`, `[2L]`, `[2I]`) were added in Phase 4 (`cce2248`), secondary squares were stored on the **exact same trail** as negative numbers (`~sidx`), keeping undo completely unified and zero-allocation. In 2-grid shared variants without `[&&]` — `[2U][2E]` (`[2U]` column mine counts + `[2E]` letter cipher), `[2E][2L]`/`[2E][2L']` (`[2E]` letter cipher + `[2L]`/`[2L']` liar matrix), `[2U][2L]`/`[2U][2L']` (`[2U]` column mine counts + `[2L]`/`[2L']` liar matrix), and `[2U'][2L]`/`[2U'][2L']` (`[2U']` row mine counts + `[2L]`/`[2L']` liar matrix) — both rules share that single `k x k` secondary tracking board so every deduction on one rule immediately propagates to the other. In 3-grid `[&&]` puzzles (`[2EL&]`, `2W` = `[2U][2U'][&&]`, `[2U][2L][&&]`, `[2U'][2L][&&]`, `[2I]+[2U]`/`[2U']`, non-shared `[2E^]+[2U]`/`[2U']`, or `[2U][2E][2L][&&]` / `[2U][2U'][2E]`), tertiary squares join the exact same integer trail via a fixed offset (`~(TERT_TRAIL_OFFSET + tidx)`), preserving instant zero-allocation `O(1)` undo across all three boards.

#### 2. Fixpoint Unit Propagation ("Domino Deductions")
Before making any guesses, the engine loops through every active rule constraint and calls `propagate(state)`:
- In **Vanilla `[V]`**, if a `3` clue already touches 3 flags, all of its remaining unknown neighbors are immediately marked `SAFE`. If it touches 1 flag and only has 2 unknown neighbors left, both must be `MINE`.
- In **Mine Count `[R]`**, if all mines are already placed, every remaining square on the board is marked `SAFE`.
- Marking one square often triggers another rule on the next square, like falling dominoes. `_propagate_all` repeats the loop over all active rules until a complete pass produces **zero** new markings (a state called a **fixpoint**) or hits an impossible contradiction.

#### 3. Proof by Contradiction with Witness Intersection
Domino propagation alone cannot solve multi-clue interactions or global shape puzzles, so `SolverEngine.find_forced_moves` uses **assumption refutation** accelerated by **witness intersection**:

```mermaid
flowchart TD
    A["1. Run initial fixpoint propagation"] --> B["2. Harvest any immediately forced moves"]
    B --> C["3. Search for ONE complete valid board (Witness 0)"]
    C --> D["4. Split unknowns into Candidate Mines vs. Candidate Safes from Witness 0"]
    D --> E["5. Pick next candidate square u (near clues first)"]
    E --> F["6. Search for a valid board with the OPPOSITE value at u"]
    F -->|"Found valid counterexample board"| G["Cross off u AND every other candidate that changed in the counterexample"]
    F -->|"Exhaustively proven IMPOSSIBLE (no timeout)"| H["u is 100% FORCED! Record move"]
    F -->|"Hit 200,000-node limit"| I["Inconclusive — skip u safely (never guess)"]
    G --> E
    H --> E
    I --> E
```

- **Why Witness Intersection Is So Effective:** Suppose a board has 40 unknown squares. Finding just **one** valid complete mine layout (`witness0`) immediately cuts every square's possibilities in half: if square `A` was safe in `witness0`, `A` can *never* be a forced mine (we already have proof it can be safe!), so `A` only needs to be tested as a candidate safe square. Even better, whenever a later "what-if" test finds a *different* valid layout (`alt_witness`), the solver compares `alt_witness` against all remaining candidates at once and crosses off every square that took both values across the two layouts — often eliminating 10 to 25 squares from a single search!

---

## 2. Classes of Optimizations Added

As the solver expanded to all 24 MV1 rules, 23+ MV2 rules, `8x8` boards, and multi-rule combinations (`+`, `&`, `#`, `#'`, `2#`), several combinations hit severe combinatorial walls — taking tens of seconds or minutes, or hitting the 200,000-node safety limit and stalling. Across commits `f8228d0` through `7c4387c`, nine distinct classes of optimization were introduced.

---

### Optimization Class 1: 64-Bit Board Bitmasks & Bitwise Flood-Fills

- **Introduced in:** `f8228d0`, expanded in `6c84685`, `858240d`, and `7c4387c`
- **Key files:** `mv_solver/solver/base.py`, `mv_solver/solver/rules/bijection.py`, `mv_solver/solver/rules/liar_2l.py`, `mv_solver/solver/rules/encrypted_liar_2el.py`, `mv_solver/solver/rules/crossover_2_1.py`, `mv_solver/solver/rules/mv1_eyesight.py`, `mv_solver/solver/rules/unbalanced_2u.py`, `mv_solver/solver/rules/segment_2s.py`, `mv_solver/solver/rules/zerosum_2z.py`, `mv_solver/solver/rules/mv1_local_global.py`, `mv_solver/solver/rules/mv1_connectivity.py`, `mv_solver/solver/rules/mv1_snake.py`, `mv_solver/solver/rules/group_2g.py`, `mv_solver/solver/rules/connected_2c.py`, `mv_solver/solver/rules/triplet_2t.py`, `mv_solver/solver/rules/vanilla.py`, `mv_solver/solver/rules/area_2a.py`

#### How It Works
Because Minesweeper Variants boards are at most `8x8` (64 squares), the entire board's mine positions fit inside a single 64-bit integer (`mine_mask`), and known safe positions fit inside a second integer (`safe_mask`), updated in one bitwise instruction during `assign()` and `undo_to()`. Secondary and tertiary tracking grids maintain matching bitmasks (`sec_mine_mask`/`sec_safe_mask` and `tert_mine_mask`/`tert_safe_mask`), updated in `O(1)` inside `assign_sec()`, `assign_tert()`, and `undo_to()`.
- **Parallel Pattern Checks:** Instead of looping through 49 `2x2` blocks in `[Q]` Quad or 168 three-square lines in `[T]` Triplet in Python, shifting the board integer right by `1`, `cols`, and `cols + 1` checks **every 2x2 block or 3-in-a-row line on the board simultaneously** in four integer operations.
- **Bitwise Flood-Fill (`flood4`, `flood8`, `expand4`, `expand8`):** Spreading reachability across connected squares uses bit-shifts masked against `not_col0_mask` and `not_col_last_mask` (so bits on the right edge don't wrap onto the next row). One `while` loop iteration expands an entire frontier wave across the whole board at C speed.
- **Tracking-Grid Bitmasks & Allocation-Free `[2L]`/`[2EL&]` Hot Paths:** Both `propagate_bijection` and `propagate_biregular2` run row/column unit cleanup, augmenting paths/residual flow, and Tarjan SCC directly on per-row integer bitmasks; `propagate_liar_exclusivity_and_slots` checks mine/liar exclusivity across all five `[2L]`/`[2L']` constraints with a single bitwise AND (`mine_mask & liar_mine_mask`); `Unbalanced2UConstraint`, `UnbalancedPrime2UConstraint`, `BalanceBConstraint`, `Segment2SConstraint`, `SegmentPrime2SConstraint`, and `ZeroSum2ZConstraint` use 64-bit line masks (plus `bit_length()` domain extraction in `[2U]`/`[2U']`); and non-modulo `Liar2LConstraint` and `EncryptedLiar2E2LConstraint` compute truth/liar count intervals with inline integer comparisons (zero list/set/`sorted()` allocations).
- **Exact Bitmask Ray-Mask Convolution & Safe-Stopper Shrinking for Eyesight (`[1E]`, `[1E']`, `[2E]`/`[2E^]`/`[2L]`/`[2L']` + `[1E]`):** Along an Eyesight ray containing a revealed safe square past an unknown (such as `[unknown, safe, unknown]`), sight cannot stop *at* that revealed safe square — the ray's achievable sight lengths have a gap (`{0, 2, 3}`, skipping `1`). `mv1_eyesight.py` computes an exact integer bitmask `_ray_achievable_mask` per ray, convolves all 4 rays with bit shifts (`_convolve_mask` and `_propagate_four_ray_sum`) to drop impossible gap sums and derive exact per-ray `[lo, hi]` bounds, and shrinks `hi` past any already-safe cell in `_apply_ray_bounds`. Paired with `val_offset` support in `EncryptedMV1EyesightConstraint` (defaulting to 1-based `1..k` for standalone `[2E]`/`[2E^]` + `[1E]`, keeping 0-based `0..k-1` inside mixed `[1#]`/`[2#]` Hashtag boards, and reading `cipher_row_offset` directly from secondary-board dim `X=N` labels in vision), `[2E][1E]5x10-10-590` immediately proves `D ∈ {4, 5}` (`D != 1, 2, 3`) and `FLAG (2, 3)` during root propagation (**0 DFS nodes**).

#### What Scenarios It Helps
- Increases raw search throughput (nodes explored per second) by **5× to 15×** across deep backtracking searches.
- Directly eliminated inner-loop Python overhead in `[Q]` Quad, `[T]` Triplet, `[2T]` Triplet, `[O]` Outside, `[C]`/`[2C]` Connected (2x2 rectangle shifts + `flood8` completion), `[S]` Snake, `[U]` Unary, `[A]` Anti-Knight, `[B]` Balance, `[D']` Battleship, `[2G]`/`[2G']`/`[D]` Group/Dual components & pockets, `[2S]`/`[2S']` Segment, `[2Z]` Zero-Sum, `[V]`/`[2D]`/`[2E]`/`[2E^]`/`[2EL&]` neighbor counting (`(nb_mask & mine_mask).bit_count()`), `[2L]`/`[2L']` exclusivity and clue intervals, `[2U]`/`[2U']` Unbalanced column/row counting and tracking-board updates, `propagate_bijection` / `propagate_biregular2`, `[1E]`/`[1E']` Eyesight exact ray-gap propagation, and `[2A]` Area component/pocket construction.

#### Where It's Appropriate
- Ideal for grid reachability, neighbor counting (`popcount`), and uniform local 2D patterns (blocks, lines, adjacency).
- Less suited to rules whose per-square logic relies on irregular arithmetic or multi-way branching rather than binary set membership.

---

### Optimization Class 2: Single-Pass Tarjan Graph Algorithms & Change-Sequence Caching

- **Introduced in:** `f8228d0` and `7c4387c`
- **Key files:** `mv_solver/solver/rules/mv1_connectivity.py`, `mv_solver/solver/rules/mv1_snake.py`, `mv_solver/solver/rules/connected_2c.py`, `mv_solver/solver/rules/bijection.py`

#### How It Works
Two different parts of the solver originally used "brute-force deletion" to find forced graph bottlenecks:
1. **Board Chokepoints (Articulation Points) in `[O]`, `[C]`, `[2C]`, `[S]`:** To keep all safe squares connected (or all mines connected to the border in `[O]`, or all mines connected into a single snake in `[S]`), if there is only a single unknown "bridge" square connecting two islands, that bridge square *must* be claimed. Originally, the solver tested this by temporarily deleting **one unknown square at a time** and running a full board search — repeating up to 60 searches at *every single node* of the backtracking tree.
   - **Fix:** First, a fast bitmask `flood4`/`flood8` checks whether the known squares are already connected into one piece; if so, no chokepoints can exist and it exits immediately! Otherwise, **Tarjan's articulation-point algorithm** walks the board **once** (treating the entire outer border as a single virtual "super-node" for `[O]`) and finds **every** forced chokepoint square in a single pass. `SnakeSConstraint` (`[S]`) now delegates its pocket and cut-vertex pass directly to `_propagate_single_component`, uses bitmask edge counting for `O(1)` cycle detection, and marks `is_expensive = True`.
2. **1-to-1 and 2-to-2 Tracking Grids (Régin's AllDifferent / Residual Flow + Tarjan SCC + Change-Sequence Cache) in `[2E]`, `[2E^]`, `[2L]`, `[2L']`, `[2U]`, `[2U']`, and `[2EL&]`:** On a `k x k` cipher, liar/non-liar, or square column/row-count board, each row and column gets exact one `O` (or exact **two** `O`s in `[2E^]` Encrypted^). Originally, `propagate_bijection` tested whether an undecided cell `(r, c)` was secretly impossible by deleting `(r, c)` and re-running bipartite matching up to `k^2` times (`64` matchings on `8x8`) — and in `[2E][2#]`, multiple per-cell constraints re-ran this on every pass even when the secondary grid hadn't changed at all!
   - **Fix (1-to-1 grids):** Replaced edge-deletion matching with bitmask row/column single-option cleanup followed by **Régin's AllDifferent algorithm**: **one** bitmask maximum matching + **one** Tarjan Strongly Connected Components (SCC) pass restricted solely to the `F` still-unlocked rows prunes every impossible cell across the entire `k x k` secondary or tertiary table at once. When `F <= 3` after unit cleanup, every row and column has degree ≥ 2 so the remaining submatrix is mathematically guaranteed matchable with zero prunable edges, letting the solver skip Kuhn + Tarjan completely! Similarly, when Tarjan finds a single SCC (`scc_cnt == 1`), the edge-pruning pass is skipped in one comparison.
   - **Fix (2-to-2 `[2E^]` grids):** `propagate_biregular2` generalizes the exact same idea to degree-2 tracking matrices using per-row/per-column bitmasks: after bitmask row/column unit cleanup, it finds **one** saturating `{0, 1}` residual flow for the remaining row/column demands (`2 - locked`) and runs **one** active-vertex Tarjan SCC pass on the residual graph — simultaneously forcing mandatory `O`s (`flow == 1` across distinct SCCs) and rejecting impossible `X`s (`flow == 0` across distinct SCCs) in a single pass, paired with 2-element hitting-set column pruning (`propagate_2hitting_set_col`) across all clues sharing a letter.
   - **Change-Sequence Caching:** `SolverState` tracks counters (`sec_change_seq` and `tert_change_seq`) that tick only when a secondary or tertiary cell is assigned or undone; if the counter hasn't changed, `propagate_bijection`, `propagate_biregular2`, and non-square injective `[2U]`/`[2U']` matching all return `True` in **one integer comparison**.

#### What Scenarios It Helps
- Cut `[O][Q]` per-node time by >5× (part of reducing `[O][Q]8x8-26-11510` from minutes/timeout to **1.2s**).
- Cut `propagate_bijection` on `[2E][2#][@c]8x16-26-436` from **6.26 seconds (333,071 calls)** down to **0.019 seconds (~330× faster)**.

#### Where It's Appropriate
- Any global connectivity rule (where islands must merge through unknown squares) and any 1-to-1 matching / permutation matrix constraint.

---

### Optimization Class 3: Two-Tier Propagation Scheduling & Incremental Proof Assertion

- **Introduced in:** `f8228d0`, extended to `[2A]` in `7c4387c`
- **Key files:** `mv_solver/solver/engine.py`, `mv_solver/solver/base.py`

#### How It Works
1. **Cheap Rules First, Expensive Rules Last (`_propagate_split`):** Constraints are tagged with `is_expensive = False` (fast local arithmetic/bitmask rules) or `is_expensive = True` (`[O]`, `[C]`, `[2C]`, `[S]`, `MinePackingBound`, `[2A]`). Inside every propagation loop, the engine runs **all cheap rules to complete fixpoint first** before calling any expensive rule once. Most bad guesses contradict a local clue or 2x2 block immediately, so the expensive graph/area passes are skipped completely on dead branches.
2. **Incremental Proof Assertion (`assert_proven_and_harvest`):** Originally, when `find_forced_moves` proved by contradiction that square `u` had to be a mine, it added `FLAG u` to its output list — *without* marking `u = MINE` on `SolverState`. Every remaining candidate square had to re-discover `u = MINE` from scratch! Now, every proven move is immediately written onto `SolverState` and propagated:
   - Any neighbor moves triggered by domino propagation are harvested **for free** (zero extra searches).
   - Every subsequent refutation starts from a tighter, smaller board.

#### What Scenarios It Helps
- Multi-rule boards pairing cheap local rules with heavy structural/region rules (`[O][Q]`, `[2C][2X]`, `[2E][2#]` with `[2A]` clues), and boards where proving one key square triggers a chain reaction of 5–15 forced moves.

#### Where It's Appropriate
- Always appropriate in deterministic constraint solvers: prioritizing fast propagators and committing proven facts (`UNSAT` without timeout) never sacrifices soundness.

---

### Optimization Class 4: Pairwise Overlapping-Clue Subset & Difference Deductions

- **Introduced in:** `f8228d0` (`[V]` Vanilla), extended in `7c4387c` (`[2D]`, `[2D']`, `[2E]`, and merged linear `[2E][2#]` clues), and Finding 3 (MV1 `[K]`, `[X]`, `[X']`, merged MV1 `[#]`/`[#']`, `[2L]`/`[2L']`, and single-offset `[2I]`)
- **Key files:** `mv_solver/solver/rules/vanilla.py`, `mv_solver/solver/rules/deviation_2d.py`, `mv_solver/solver/rules/encrypted_2e.py`, `mv_solver/solver/rules/encrypted_liar_2el.py`, `mv_solver/solver/rules/crossover_2_1.py`, `mv_solver/solver/rules/mv1_neighborhood_clues.py`, `mv_solver/solver/rules/mv1_local_global.py`, `mv_solver/solver/rules/liar_2l.py`, `mv_solver/solver/rules/incompleteness_2i.py`, `mv_solver/solver/rules/unbalanced_2u.py`, `mv_solver/solver/rules/__init__.py`

#### How It Works
Single-clue propagation only looks at one number at a time. **Pairwise difference propagation** automates the classic human Minesweeper `1–2` deduction across every pair of clues that share unknown neighbors:
- Suppose Clue A and Clue B overlap. Using bitmasks, the squares unique to A are `diff_AB = mask_A & ~mask_B` and the squares unique to B are `diff_BA = mask_B & ~mask_A`.
- If A needs **2 more mines** than B (`rem_A - rem_B == 2`), and A only has **2 unknown squares outside B** (`diff_AB.bit_count() == 2`), then:
  1. Both squares in `diff_AB` **must be mines**, and
  2. Every square in `diff_BA` **must be safe**!
- **Encrypted & 3-Grid Interval Cancellation (`[2E]`, `[2E^]`, `[2EL&]`, and `2+1&` `[2E]`/`[2E^]` + `[1M]`/`[1K]`/`[1X]`/`[1X']`):** Commit `7c4387c` extended this even to *undecoded letters*! If two overlapping `[2E]` clues both show the letter `H`, you may have no idea whether `H` means `1` or `5` — **but `H - H` is guaranteed to be `0`!** And when an undecoded letter overlaps a known number (like `H` next to `2`), the overlap bounds immediately cross out impossible digits for `H` on the secondary cipher board. In `[2E^]` (where two clues with the same letter can independently pick either of that letter's 2 numbers) and 3-grid `[2EL&]`, pairwise interval differences (`[lo_i, hi_i]` vs. `[lo_j, hi_j]`) still tighten per-clue digit masks and force mine/safe splits across overlapping neighborhoods. In `2+1&` crossover mode, `Encrypted2EConstraint` / `EncryptedCaret2ECaretConstraint` / `Liar2LConstraint` / `EncryptedLiar2E2LConstraint` accept MV1 neighborhood shapes (`[1K]`, `[1X]`, `[1X']`) directly in their bitmask Pass-2 pipelines, and `EncryptedMV1LinearConstraint` runs **weighted** pairwise difference cancellation for `[2E]`/`[2E^]` + `[1M]` Multiple (including slack-1 colored-cell forcing where a weight-2 colored cell cannot flip without violating a slack-1 difference bound — immediately proving `REVEAL (2, 0)`, `REVEAL (2, 1)`, and `B != 4` on `[2E][1M][@c]5x10-10-332` in **0 DFS nodes**).
- **Cross-Rule Merging in `[#]`/`[#']`, `[1#][2#]` & `[2E][2#]`/`[2E^][2#]`:** `_build_mv2_hash_constraints` merges Vanilla `[V]`, Deviation `[2D]`, and Deviation' `[2D']` clues into a single `Encrypted2EConstraint` / `EncryptedCaret2ECaretConstraint(use_cell_rules=True)` so overlapping clues with *different* neighborhood shapes still cancel against each other, while stripping `[2E]`/`[2E^]` overhead from already-decoded non-linear clues. Likewise, `_build_hash_constraints` merges MV1 `[V]`, `[X]`, `[X']`, and `[K]` clues into a single `LinearMaskClueConstraint` whenever two or more linear shapes coexist on an MV1 `[#]`/`[#']` board, `_build_mixed_hash_constraints` extends that same cross-shape merge across *both* games (`[V]`, `[1X]`, `[1X']`, `[1K]`, `[2D]`, `[2D']`) on `1+2#` (`[1#][2#]`) boards (and merges all six into `Encrypted2EConstraint` / `EncryptedCaret2ECaretConstraint(use_cell_rules=True)` when paired with `[2E]`/`[2E^]`), and standalone non-modulo `[2L]`/`[2L']`, double-shifted `[2L]`/`[2L']` + `[1L]` (`LiarMV1LinearConstraint`, supporting `[2L][1L]`, `[2L][1#]`, and `[2L][1#][2#]` with single-unknown parity forcing), and single-offset `[2I]` clues run bitmask Pass-2 pairwise interval/subset difference propagation (with `[2L]`/`[2L']` also tightening undecided truth/liar flags from neighbor overlap bounds).
- **Linear Clue ↔ `[2U]`/`[2U']` & MV1 `[B]` Balance Row/Column Overlap Bounds (`unbalanced_2u.py`, `mv1_local_global.py`):** Comparing each linear clue — `[V]`, `[2D]`, `[2D']`, non-modulo `[2L]`/`[2L']`, `[2X]` total sums (`a + b`), `[2E]`/`[2E^]`/`[2EL&]` letter digit intervals, `[2I]` exact/8-neighbor `[t, t+1]` bounds, and linear per-cell `[2#]` / `[1#][2#]` / `[1#]` clues for `[2U]`/`[2U']`, plus `[V]`/`[X]`/`[X']`/`[K]`/`[L]`/`[#]` for MV1 `[B]` Balance — against every overlapping column or row using the exact same bitmask difference math immediately tightens per-line count bounds (`min_line >= line_m + clue_lo - n_clue_outside` and `max_line <= line_m + clue_hi + n_line_outside`) and forces exact mine/safe splits on `diff_clue` / `diff_line` whenever the narrowed bounds meet a clue's overlap slack. For example, a `7?` clue touching 3 squares in column H immediately proves `H >= 2` (rejecting `H = 0` and `H = 1` at root), a truth-teller `1` touching 3 squares in column F immediately caps `F <= 5` (rejecting `F = 6` at root), and on `6x6` `[B]` Balance (`2` mines/row), a `1` clue touching 3 cells of row 0 when only 1 unknown remains outside its scope immediately forces that cell to `MINE` and the clue's 5 neighbors outside row 0 to `SAFE` in **0 DFS nodes**.
- **Shared 2-Grid Liar Board Coupling (`[2E][2L]`, `[2U][2L]`, `[2U'][2L]` without `[&&]`):**
  - In 2-grid `[2E][2L]`/`[2E][2L']`, `EncryptedLiar2E2LConstraint(shared_secondary=True)` links each clue at `(r, c)` with letter `l_col` directly to the shared secondary bijection: testing candidate digit `d` (`sec[d, l_col] = O`) forces `(r, c)` to be the row/column `'O'` when `(d, l_col) == (r, c)`, or forces `(r, c)` to be `'X'` whenever `d == r` xor `l_col == c`. On `[2E][2L]5x10-10-681`, this immediately proves `C != 3`, `D != 2/3/4`, and `(0, 4) = FLAG` at root propagation (0 DFS nodes).
  - In 2-grid `[2U][2L]`/`[2U][2L']` and `[2U'][2L]`/`[2U'][2L']`, `Unbalanced2UConstraint` and `UnbalancedPrime2UConstraint` share `state.sec_vals` directly with the liar constraint and additionally reject `d = m + u` whenever primary cell `(d, c)` (or `(r, d)`) is still `UNKNOWN`, because locking `sec[d, c] = O` would force primary `(d, c)` to be `SAFE` and drop that line's maximum mine count below `m + u`.

#### What Scenarios It Helps
- Resolves classic `1–2` and subset patterns inside propagation (0 search nodes) instead of exponential branching. On Step 23 of `[2E][2#][@c]8x16-26-436`, pairing `H_V` against adjacent decoded `2_V` immediately deduced 4 moves in **0 DFS nodes**.
- Cut hard sparse `8x8` `[2U][2L]` refutations where a clue overlaps a low/high column (such as `seed=12`) from **10.44s → < 0.30s (>35× faster)** and resolved `D != 6` and `F != 6` on `[2U][2L][&&]8x24-28-593` in **0 DFS nodes**.

#### Where It's Appropriate
- Any rule where clues count a **linear sum** of mines over a known set of squares (`[V]`, `[2D]`, `[2D']`, `[2E]`, and other fixed-neighborhood count rules). Not directly applicable to non-linear rules like Modulo (`[2M]`), Product (`[2P]`), or Wall (`[W]`).

---

### Optimization Class 5: Global Mine-Budget & Disjoint Packing Bounds

- **Introduced in:** `e364a5c` (`[2G]` pocket packing), `94fcd89` (`[H]` row packing), `565d2d3`/`8ce5ca9` (`[2S]`/`[2S']`/`[2Z]` cross-row bounds), `f8228d0` (`MinePackingBoundConstraint` for `[Q]`+`[O]`+`[V]`), `ff1a25d` (`[2F]` Flowers safe-cell loss bound), and Finding 6 (generalized `MinePackingBoundConstraint` + `[2T]`/`[U]`/`[D']` disjoint capacity bounds)
- **Key files:** `mv_solver/solver/rules/mv1_local_global.py`, `mv_solver/solver/rules/triplet_2t.py`, `mv_solver/solver/rules/flowers_2f.py`, `mv_solver/solver/rules/group_2g.py`, `mv_solver/solver/rules/segment_2s.py`, `mv_solver/solver/rules/zerosum_2z.py`, `mv_solver/solver/rules/unbalanced_2u.py`, `mv_solver/solver/rules/bijection.py`

#### How It Works
Without global budget lookahead, a backtracking search can spend 50,000 steps arranging mines in the top half of the board when simple pigeonhole math already guarantees the bottom half cannot hold enough (or few enough) mines to hit `[R]`'s total mine count. Two complementary packing bounds catch this early:
1. **Minimum-Mine Packing (`MinePackingBoundConstraint` & `[2T]`):** Greedily picks **non-overlapping** groups of unknown squares that each require at least `k` mines — unsatisfied `2x2` `[Q]` blocks (≥ 1 mine), unsatisfied 3-windows in `[2T]` (≥ 1 mine), escape borders around stranded interior `[O]` mines (≥ 1 mine), incomplete `[2G]`/`[2G']`/`[D]` pockets (`k - (mines % k)` mines), and unfinished exact linear clues (`[V]`, `[X]`, `[X']`, `[K]`, `[2D]`, `[2D']`, merged `[#]`/`[#']`).
   - If their summed minimum exceeds `remaining_mines`, the branch is impossible → **backtrack immediately**.
   - If their summed minimum *equals* `remaining_mines`, zero mines are left for the rest of the board → **every unknown square outside those groups is forced `SAFE`!**
2. **Maximum-Mine Capacity / Safe-Cell Loss (`[2F]`, `[2T]`, `[U]`, `[D']`, `[2G]`, `[H]`, `[2S]`, `[2Z]`):**
   - In **`[2F]` Flowers**, every colored mine can touch only 1 mine neighbor. If a colored mine currently has 3 unknown neighbors and 0 mine neighbors, at least **2** of those 3 neighbors *must* end up safe ("loss ≥ 2"). Similarly, an unknown colored square next to an existing mine cannot *both* be a mine with its other unknown neighbor ("loss ≥ 1"). Summing disjoint forced losses across the board tells us the maximum mines that can possibly still fit; if `loss > slack`, backtrack immediately; if `loss == slack`, every non-packed unknown must be a `MINE`.
   - In **`[U]` Unary** (no orthogonal neighbors) and **`[D']` Battleship** (no diagonal neighbors), `_propagate_disjoint_pair_capacity` greedily matches degree-1 leaves and remaining disjoint adjacent pairs inside `um` (each pair forces ≥ 1 SAFE cell), pruning when `pairs > slack` and forcing all unmatched unknowns to `MINE` when `pairs == slack`. In **`[2T]` Triplet**, disjoint unsatisfied `no-MMM` 3-windows similarly bound remaining safe cells (`lb_s <= rem_s`) and force outside unknowns to `MINE` on equality.
   - In **`[2G]`/`[2G']`/`[D]`**, an isolated non-safe pocket of size `7` can hold at most `4 * (7 // 4) = 4` mines (and a pocket of size `< 4` holds `0` mines). In **`[H]`**, a horizontal run of `L` non-safe squares holds at most `(L + 1) // 2` mines. In **`[2S]`/`[2S']`/`[2Z]`**, summing per-row min/max mine counts tightens every individual row against `total_mines`. In **`[2U]`/`[2U']` Unbalanced**, summing per-column or per-row count intervals `[lo_i, hi_i]` against `total_mines` rejects out-of-range tracking counts (skipping this redundant loop when `t_rows == cols` and `total_mines == k * (k - 1) // 2`, where Régin's AllDifferent is strictly stronger, and immediately rejecting the single omitted count `k * (k + 1) // 2 - total_mines` when `t_rows == cols + 1` or `t_cols == rows + 1`).
   - In **`[2L]`/`[2L']` + `[R]` (`propagate_liar_exclusivity_and_slots`)**, every row or column whose currently known `SAFE` cells are all already rejected (`X`) on the liar grid must claim at least 1 `UNKNOWN` primary cell as `SAFE` for its mandatory liar/non-liar (`O`). Comparing `rem_safe` against `max(rows_need, cols_need)` prunes impossible branches early, and on equality (`rem_safe == rows_need` or `cols_need`) immediately forces all unknowns outside those rows/columns — plus any unknown already rejected (`X`) on the liar grid inside them — to `MINE` across all `[2L]`/`[2L']` constraint classes (`Liar2L`, `LiarArea2L2A`, `LiarCross2L2X`, `LiarProduct2L2P`, `EncryptedLiar2E2L`, `LiarMV1Linear`, `LiarMV1Ring`, and `LiarMV1Eyesight`).

#### What Scenarios It Helps
- Prunes impossible mine-budget subtrees 10–20 levels higher in the search tree on `8x8` boards (`[O][Q]`, `[2F][2L][2P]`, `[2G]`, `[H]`, `[2S]`).

#### Where It's Appropriate
- Whenever `total_mines` (`[R]`) is active alongside rules that enforce minimum local mines (like `[Q]` or `[2S]`) or cap maximum mine density (like `[2F]`, `[H]`, or `[2G]`).

---

### Optimization Class 6: Geometric, Topological & Cross-Rule Domain Shortcuts

- **Introduced in:** `aaa1a97` (`[2F][2A]`), `858240d` (`[O]` planar 2x2), `90e2b75` (`[2A]` upper bounds), `ff1a25d` (`[2P]` ring truncation), and Finding 4 (`[2A]` exact component-size caps for `[2G]`/`[2G']`/`[D]`/`[U]` + `[2F]` per-neighbor subset caps)
- **Key files:** `mv_solver/solver/rules/mv1_connectivity.py`, `mv_solver/solver/rules/area_2a.py`, `mv_solver/solver/rules/product_2p.py`, `mv_solver/solver/rules/unbalanced_2u.py`, `mv_solver/solver/rules/segment_2s.py`, `mv_solver/solver/rules/zerosum_2z.py`, `mv_solver/solver/rules/bridge_2b.py`, `mv_solver/solver/rules/__init__.py`

#### How It Works
Some global or region clues look completely unconstrained locally until a human notices a geometric shortcut:
1. **Planar 2x2 Checkerboard Ban in `[O]` Outside (`858240d`):** In `[O]`, all safe cells form one 4-connected island, and all mines 4-connect to the outer wall. On a flat 2D grid, a `2x2` checkerboard pattern (`Safe-Mine / Mine-Safe`) is **geometrically impossible**: for the two diagonal safe squares to connect without stepping on the mines, their path would have to loop around one of the mines, trapping that mine away from the outer wall! Checking all `2x2` blocks in `O(1)` bit-shifts turns a 50-step board-winding contradiction into an instant 1-step rule (`S, S, M -> force 4th square S`; `M, M, S -> force 4th square M`).
2. **Cross-Rule `[2F]`-Aware Reachability & Exact Component-Size Caps in `[2A]` Area (`aaa1a97` + Finding 4):** An Area clue like `7` checks how large its touching mine regions could possibly grow. Plain flood-fill walks across the entire `8x8` board (`max_possible = 26`), thinking `7` is easily reachable everywhere. When `[2F]` Flowers is also in play, however, every colored mine has **degree 1** — it is a dead-end petal, never a pass-through hallway! Teaching `[2A]`'s reachability walk (and per-neighbor singleton caps `_reachability_from_seed` inside `_tighten_clue_upper_bound`) to stop at colored squares immediately shrinks `max_possible` to the true local cluster size. Similarly, when `[2A]` (including `[2E][2A]` and `[2L][2A]`) stacks with exact component-size rules (`[2G]` = 4, `[2G']` = 3, `[D]` = 2, `[U]` = 1), `exact_component_size` caps every component and singleton neighbor at `k`, caps pockets at `k * (size // k)`, filters valid sums to multiples of `k`, rejects non-multiple cipher digits in `[2E][2A]`, and immediately identifies liars vs. truth-tellers in `[2L][2A]` at root propagation.
3. **Component Caps, Cross-Clue Caps & 16-Subset Cover DP in `[2A]` Area (`90e2b75`):** If an Area `8` clue touches a mine group that *also* touches a `6` clue, that group can never grow bigger than `6`. And if its remaining neighbors are shared with a `2` clue that already has another mine next to it, those neighbors can contribute at most `2 - 1 = 1` more mine (`6 + 1 = 7 < 8` → contradiction!). `_compute_comp_upper_bounds` (using a slack-bounded 0-1 BFS) and `_tighten_clue_upper_bound` combine pocket caps, existing-group caps, and neighbor-clue caps across all `2^4 = 16` subsets of a clue's 4 orthogonal neighbors.
4. **Concentric Distance-Ring Truncation in `[2P]` Product (`ff1a25d`):** `[2P]` clues only depend on the **nearest two mines**. An `8x8` board has ~30 concentric distance rings around each clue (all 63 other squares), but a clue like `√2` (distances `1` and `√2`) can never involve mines past ring 2. Truncating each clue's `rings` list at startup to the farthest achievable ring (`max_k + 1`) avoids scanning irrelevant far-away squares at every search node.
5. **Cross-Rule `[2L]`/`[2L']` Safe-Slot Coupling (`[2U]`/`[2U']`, `[2S]`/`[2S']`, `[2Z]`, `[2B]`/`[2B']`):** Because every column and row in `[2L]`/`[2L']` must contain exact 1 liar/non-liar (`O`) and that cell must be `SAFE`, any row or column whose currently known `SAFE` cells are all already marked `X` on the liar grid (for example, hidden `?` clues) must reserve at least 1 `UNKNOWN` primary cell as `SAFE`:
   - In **`[2U]` / `[2U']` Unbalanced**, `extra_safe = 1` (one bitwise test `(line_mask & safe_mask & ~liar_safe_mask) == 0`) lowers that line's maximum mine count by 1 (`hi = m + u - 1`) before tracking-board bijection runs, and on exact slack (`m + u - 1 == lo_dom`) forces every unknown in that line already marked `X` on the liar grid to `MINE`. On `[2U][2L][&&]8x24-28-593`, this immediately rejects `F = 7` and `H = 7` at root, locking `A = 7`, all 7 column-A mines, `(4, 0)` as row 4's liar, `(4, 1)` as `SAFE`, and `E != 5` in **0 DFS nodes**.
   - In **`[2S]` / `[2S']` Segment** and **`[2B]` / `[2B']` Bridge**, candidate row segments/masks and column chain masks are filtered directly by `((full_mask ^ mine_mask) & can_be_liar_line) != 0` so no line can cover all remaining eligible liar slots.
   - In **`[2Z]` Zero-Sum**, `extra_safe = 1` caps each row's per-color count at `((c_m + c_u + u_m + u_u - 1) // 2)` (dropping an even-parity row's max total mines by 2 whenever no known safe can hold the liar, and tightening the colored/uncolored side specifically when all eligible liar unknowns share one color, plus exact-slack mine forcing).

#### What Scenarios It Helps
- `[O]8x8-26-12362!`: **200,000-node stall → 0.03 seconds** (8 forced moves).
- `[2F][2A][@c]8x8-26-771`: **>13s timeout → 0.020 seconds**.
- `[2A]8x8-26-887`: **24.1s timeout → 0.039 seconds** (0 DFS nodes — proven purely by root propagation!).
- `[2U][2L][&&]8x24-28-593`: **minutes-long stall → 0.09 seconds** (38 forced moves, 37 deduced at 0 DFS nodes; 20 random sparse `8x8` `[2U][2L]` boards averaged **0.15s** with **0.31s** worst-case and zero timeouts).

#### Where It's Appropriate
- Rules with non-local geometry (`[O]`, `[2A]`, `[2P]`), especially when combined with degree-limiting or component-sizing structural rules.

---

### Optimization Class 7: Board Symmetry (`D4`) Orbit Reduction & Sweep-Line Witness Seeding

- **Introduced in:** `6c84685`, extended in Finding 7 (coupled dual-board `D4` symmetry for `[2L]`/`[2L']`/`[2I]` and full `D4` `[E']` axis swapping)
- **Key files:** `mv_solver/solver/symmetry.py`, `mv_solver/solver/engine.py`

#### How It Works
Empty or mostly-empty `8x8` starting grids have up to 64 unknown squares and almost no clues to guide early pruning:
1. **Exact Symmetry Subgroup (`D4`, Single- & Dual-Board):** A square board has up to 8 geometric symmetries (4 rotations + 4 mirror flips). `compute_coupled_symmetries` (wrapped by `compute_board_symmetries`) finds the exact set of `(primary_perm, sec_perm)` symmetries preserved simultaneously by:
   - Every active rule (all 8 transforms for isotropic rules like `[O]`, `[T]`, `[Q]`, `[2G]`, `[2C]`, `[E']` with `↕`/`↔` swapped on 90°/diagonal transforms, `[2L]`/`[2L']` with 1-to-1 aligned `N x N` secondary liar matrices, and `[2I]` with `3 x 3` spatial direction grids; 4 H/V flips for axis rules like `[2B]`, `[2H]`, `[H]`, `[2S]`, `[2Z]`; left-right mirror only for `[2D]`/`[2D']`, where clues look upward),
   - Cell coloring (`[@c]`), and
   - Currently revealed clues, flags, and spatial secondary-board markings.
2. **Free Witness Multiplication & Orbit Collapsing:**
   - Every valid witness board found is rotated and flipped through all active symmetries (across both primary and spatial secondary boards) and intersected with the candidate sets — eliminating symmetric non-forced squares with **zero extra searches**.
   - Equivalent squares are grouped into **orbits** (collapsing 64 squares on an empty `8x8` board down to just **10 orbits**). Refuting one square proves (and asserts) all squares in its primary or secondary orbit at once.
3. **Sweep-Line Diverse Witness Seeding:** Even when 1 or 2 asymmetric clues break rotational symmetry, 90% of a sparse `8x8` board is still unconstrained. Before testing individual candidate squares, the engine runs up to 4 tiny (`<= 200`-node) searches sweeping from opposite corners and transposed axes (skipping directions already covered by symmetry). Finding 2–3 diverse valid layouts upfront crosses off 80%–95% of non-forced squares in milliseconds. *(Crucially, profiling showed axis-aligned sweeps outperform radial expansion because connectivity and `2x2` rules propagate cleanly along straight sweep lines.)*

#### What Scenarios It Helps
- Empty `[O][T]` `8x8` (`m=28`): **17.37s → 0.017s (1,022× speedup)**.
- Empty `[2G]` `8x8` (`m=24`): **2.44s → 0.002s (1,220× speedup)**.
- Sparse asymmetric 2-clue `[O][T]` `8x8`: **1.24s → 0.009s (138× speedup)**.

#### Where It's Appropriate
- Symmetry reduction applies whenever active rules and board state share at least one mirror or rotational symmetry (most impactful on early-game boards).
- Diverse witness seeding applies on **any** sparse board with ≥ 8 candidate squares, symmetric or not.

---

### Optimization Class 8: Search-Tree Branching & Variable-Ordering Heuristics

- **Introduced in:** `f8228d0` (`prefer_safe_branching`), `6c84685` (refutation polarity fix + multi-hop BFS frontier), `aaa1a97` (`[2A]` component-frontier branching), `ff1a25d` (primary-before-secondary in `[2L][2P]`), `7c4387c` (global MRV + `branch_priority_penalty` + absent-letter deferral in `[2E]`), Finding 1 (`choose_liar_clue_branch` + cross-board MRV comparison), and Finding 5 (calibrated `branch_priority_penalty` + ray-slack scoring for loose MV1/MV2 clue rules)
- **Key files:** `mv_solver/solver/engine.py`, `mv_solver/solver/base.py`, `mv_solver/solver/rules/bijection.py`, `mv_solver/solver/rules/liar_2l.py`, `mv_solver/solver/rules/cross_2x.py`, `mv_solver/solver/rules/area_2a.py`, `mv_solver/solver/rules/encrypted_liar_2el.py`, `mv_solver/solver/rules/crossover_2_1.py`, `mv_solver/solver/rules/product_2p.py`, `mv_solver/solver/rules/mv1_eyesight.py`, `mv_solver/solver/rules/mv1_neighborhood_clues.py`, `mv_solver/solver/rules/mv1_ring_clues.py`

#### How It Works
In backtracking search, **which question you guess first** and **which answer (`MINE` vs. `SAFE`) you try first** determines whether a proof takes 20 nodes or 2,000,000 nodes:
1. **Rule-Aligned Branching Polarity (`init_prefer_val`):** Most Minesweeper rules fail fastest when guessing `MINE` first (mines consume budget, saturate clues, and trigger triplet/flower bans). `[Q]` Quad is the reverse: guessing `MINE` passively satisfies `2x2` blocks without forcing anything, whereas guessing `SAFE` forces neighbors to become mines (`prefer_safe_branching = True`, cutting initial witness search from 5,246+ nodes to 25). Commit `6c84685` also fixed a subtle trap where refutation flipped global polarity to match the assumed value (`alt_val`), which caused `[O][T]` to try `SAFE` everywhere when refuting a mine and time out (`>2.6s` → `0.006s`).
2. **Deferring Unreferenced Secondary/Tertiary Variables (`k!` Blowup Elimination) & Cross-Board MRV:**
   - In `[2E]` and `[2E^]` Encrypted (including `2+1&` `[2E]`/`[2E^]` + MV1 crossover rules) on an `8x8` board, letters `A..H` map to `0..7`, even if only 5 letters appear on the board so far. Branching on the 3 *absent* letters while primary squares were still unknown multiplied every dead-end primary search by `3! = 6×`! Passing `priority_only = (state.unknown_count > 0)` restricts cipher branching to letters currently visible on the board.
   - In `[2L]`/`[2L']` (`Liar2LConstraint`, `LiarCross2L2XConstraint`, `LiarArea2L2AConstraint`, `LiarMV1LinearConstraint`, `LiarMV1RingConstraint`, `LiarMV1EyesightConstraint`) and 3-grid `[2EL&]` (`EncryptedLiar2E2LConstraint`), `choose_liar_clue_branch` restricts liar-matrix branching while `state.unknown_count > 0` exclusively to undecided revealed clue coordinates (placed first in their tighter row/column domain), deferring all non-clue liar rows/columns until `state.unknown_count == 0`.
   - In `[2L][2P]` / `[2L'][2P]` (Liar + Product) and `[2U]` / `[2U']` (Unbalanced / Unbalanced'), branching on auxiliary tracking grids *before* resolving primary cells similarly multiplied primary subtrees by irrelevant permutations; deferring auxiliary branching until `state.unknown_count == 0` eliminated the blowup.
   - In `_choose_branch_var`, secondary/tertiary domain size (`best_aux_len`) is now compared directly against the tightest primary clue MRV score (`len(unks) + branch_priority_penalty`) while primary cells remain unknown, so an 8-way tracking row does not preempt a tight 2-way primary clue.
3. **Global Minimum-Remaining-Values (MRV) with Tightness Penalties (`branch_priority_penalty` & `branch_priority_score`):** Originally, `_choose_branch_var` took the *first* constraint in its list that returned candidates. On `[2E][2#]` Hashtag boards, constraints were sorted alphabetically — putting `Area [2A]` first, so the solver branched 6–8 ways on loose Area clues while ignoring 2-way `Vanilla [V]` and `Product [2P]` clues! `_choose_branch_var` now evaluates **all** secondary and tertiary hints and **all** clue constraints globally, picking the smallest candidate score (`branch_priority_score`, defaulting to `len(unks) + branch_priority_penalty`), penalizing loose rules (`+2` for `[2X']`, `[L]`, `[N]`, `[P]`, `[W']`, and liar `[M]`; `+3` for Modulo `[2M]` and Eyesight `[E]`/`[E']` plus ray slack; `+4` for liar `[N]`/`[P]`/`[W']`; `+5` for liar `[E]` and modulo `[2X']`; `+6` for Area `[2A]`).
4. **Component-Frontier Branching for `[2A]` & Active-Ring Filtering for `[2P]`:** `[2A]` now branches on the open outer perimeter of mine groups touching an unresolved clue (not just the clue's 4 immediate neighbors), and `[2P]` skips already-satisfied clues so DFS never wanders into random board corners mid-constraint.
5. **Multi-Hop BFS Frontier Ordering & Tiered Far-Field Node Budget (`_build_frontier_distances`):** Orders candidate squares for refutation by 8-connected hop distance from revealed clues/flags (tie-broken by how many known squares they touch), proving close-in moves first so `assert_proven_and_harvest` shrinks the problem before distant interior squares are tested. Once at least one forced primary `REVEAL` move is already proven on a board with a clue frontier, refutations for distant interior cells (BFS distance ≥ 3) automatically scale down to `min(eff_limit, max(200, eff_limit // 20))` nodes, bounding worst-case turn latency without sacrificing soundness or determinism.

#### What Scenarios It Helps
- `[2E][2#][@c]8x16-26-436`: **minutes-long hangs → 0.27s (initial, 42 forced moves) and 0.16s (Step 23, 12 forced moves)** in under 850 DFS nodes.
- `[2F][2L][2P][@c]8x16-26-19`: **multi-minute stall → 0.46s** (12 forced moves).

#### Where It's Appropriate
- Essential whenever multiple clue types (`[#]`, `[#']`, `[2#]`) or auxiliary secondary grids (`[2E]`, `[2L]`) share a search tree.

---

### Optimization Class 9: Controller Batch Pruning & Auto-Finish Checkmark Gating

- **Introduced in:** `1c7a3ad` (batch default), `e383710` (per-click frame sync), `4543eaa` (secondary click pruning), `35a7cc9` & `ad44076` (auto-finish checkmark)
- **Key files:** `mv_solver/controller.py`, `mv_solver/vision/dialog.py`

#### How It Works
End-to-end puzzle solving speed isn't just CPU time — each mouse click requires ~140–180ms of Windows input settle delay and frame-change verification:
1. **Synchronized Batch Execution:** Instead of re-running full board OCR and solver refutation after every single click (`single` mode), `batch` mode executes all provable moves from one snapshot, polling for a visual pixel update after each click and stopping the batch early only if a modal dialog pops up or a click causes no change.
2. **Pruning Auto-Marked Secondary & Tertiary Clicks (`_prune_redundant_batch_moves` & `_is_secondary_cell_marked`):**
   - In 1-lock tracking grids (`[2E]`, `[2L]`, `[2L']`, `[2U]`, `[2U']`, and both grids of 3-grid `[2EL&]` and `2W` = `[2U][2U']`), right-clicking a locked match `O` (`SECONDARY_LOCK`) causes the game UI to **automatically fill `X`s** across the rest of that row and column.
   - In 2-lock **`[2E^]` Encrypted^**, the game auto-fills `X`s across the rest of a row or column as soon as its **2nd** `O` is locked (counting both pre-existing `O`s on the board and `SECONDARY_LOCK` moves in the current batch).
   - In **`[2L]` / `[2L']`**, flagging a primary mine at `(r, c)` also automatically marks `X` at `(r, c)` on the liar tracking grid (`"tertiary"` on 3-grid `[2EL&]`, `"secondary"` on 2-grid `[2L]`/`[2L']`).
   - In **`[2I]` Incompleteness**, rejecting the single excluded offset (`'X'`, `SECONDARY_REJECT`) on the `3 x 3` direction grid makes the 7 `SECONDARY_LOCK` clicks redundant in the same batch (pruning 8 secondary clicks down to 1; if any `'O'` isn't auto-marked, the next frame has no `SECONDARY_REJECT` in the batch and clicks them cleanly).
   - Pruning those implied `SECONDARY_REJECT` moves upfront per target board — and verifying live secondary/tertiary cell state with per-grid rule context before clicking — eliminates dozens of wasted clicks per multi-board puzzle (for example, turning 43 auxiliary moves on `2el-board.png` into just **10 right-clicks** across the cipher and liar grids!).
3. **Yellow Checkmark Auto-Finish with Count-Gated Mid-Batch Polling:** Near the end of a puzzle, when every remaining unrevealed square is purely mines or purely safe, the game turns the top-right fast-forward icon into a yellow checkmark (`✓`). Clicking `✓` finishes the puzzle in **one click** instead of 10–30 individual cell clicks. To avoid running image-detection checks after every mid-game click, `ad44076` gates the mid-batch checkmark scan so it **only runs when the running count of remaining mines hits `0` or equals remaining unrevealed cells**.

#### What Scenarios It Helps
- Cuts wall-clock solve time per puzzle by **2× to 5×** during live `--autocomplete` and `--fullauto` runs, particularly on dual-board (`[2E]`, `[2L]`) and endgame boards.

#### Where It's Appropriate
- Live UI automation where game auto-completions can be predicted from active rules without sacrificing accuracy (any skipped move that wasn't auto-marked is simply caught on the next screenshot).

---

## 3. Codebase-Wide Optimization Audit

Auditing every module under `mv_solver/solver/` and `mv_solver/controller.py` against the nine optimization classes above identified **seven concrete opportunities** — all seven have now been implemented, tested in `tests/test_solver_optimizations.py`, and folded into the Section 2 optimization classes above.

> [!TIP]
> The findings below are ordered from **highest algorithmic impact** (preventing exponential `k!` search blowups and `O(V^2)` inner loops) to **medium/low wall-clock polish** (bitmask vectorization and batch-click pruning).

### Summary Matrix of Audit Findings

| Priority | Optimization Class | Where It Already Exists | Where It Should Be Applied Next | Expected Impact |
|---|---|---|---|---|
| **1 (High)** *(Resolved)* | Primary-first / `priority_only` secondary branching | `[2L]`/`[2L']`, `[2L][2X]`, `[2L][2A]`, `[2L][2P]`, `[2U]`/`[2U']`, `[2EL&]`, all `[2E]`/`[2E^]` constraints + `_choose_branch_var` MRV | Implemented via `choose_liar_clue_branch` and cross-board MRV comparison (see Class 8) | Eliminates `k!` blowup on sparse `8x8` `[2L]`/`[2L']` boards |
| **2 (High)** *(Resolved)* | Single-pass Tarjan cut vertices + `is_expensive = True` + bitmask pockets | `[O]`, `[C]`, `[2C]`, `[S]`, `[2G]`/`[2G']`/`[D]` | Implemented in `SnakeSConstraint` and `Group2GConstraint` (see Classes 1–3) | Replaces `O(V^2)` per-node Python DFS in `[S]` with `O(V + E)` Tarjan + bitmasks |
| **3 (High)** *(Resolved)* | Bitmask + pairwise overlapping-clue subset/difference deductions | `[V]`, `[2D]`, `[2D']`, `[2E]`, `[2E^]`, `[2EL&]`, `[K]`, `[X]`, `[X']`, merged MV1 `[#]`/`[#']`, `[2L]`/`[2L']`, `[2I]` | Implemented across `_NeighborhoodCountConstraint`, `LinearMaskClueConstraint`, `Liar2LConstraint`, and `Incompleteness2IConstraint` (see Class 4) | 0-node propagation of overlapping `1–2` and cross-shape subset deductions |
| **4 (Med-High)** *(Resolved)* | Cross-rule Area `[2A]` component caps & reachability | `[2F][2A]`, `[2A]` + `[2G]`/`[2G']`/`[D]`/`[U]` across `Area2A*` | Implemented via `exact_component_size` and `_reachability_from_seed` (see Class 6) | Instant root-level pruning, cipher filtering, and liar detection |
| **5 (Medium)** *(Resolved)* | Branching tightness penalties (`branch_priority_penalty`) | `[2M]` (`+3`), `[2A]` (`+6`), `[E]`/`[E']` (`+3` + ray slack), `[L]`/`[N]`/`[P]`/`[W']`/`[2X']` (`+2`) | Implemented via `branch_priority_penalty` and `branch_priority_score` (see Class 8) | Prevents loose multi-way clues from hijacking MRV branching on `[#]`, `[#']`, and `[2#]` boards |
| **6 (Medium)** *(Resolved)* | Disjoint mine-packing & local stencil bitmasks | `MinePackingBound` (`[Q]`/`[2T]`/`[O]`/`[2G]`/`[2G']`/`[D]` + linear clues), `[2F]`/`[U]`/`[D']`/`[2T]` capacity bounds, `[2C]`/`[2T]`/`[U]`/`[A]`/`[D']` bitmasks | Implemented across `mv1_local_global.py`, `connected_2c.py`, `triplet_2t.py`, and `rules/__init__.py` (see Classes 1 & 5) | Earlier mine-budget pruning and O(1) stencil propagation |
| **7 (Low-Med)** *(Resolved)* | Symmetry & controller batch-click extensions + tiered far-field budget | Coupled `D4` symmetry (`[2L]`/`[2L']`/`[2I]` + `[E']`), `[2I]` batch click pruning, tiered far-field node budget | Implemented in `symmetry.py`, `engine.py`, and `controller.py` (see Classes 7–9) | Faster symmetric `[2L]`/`[2I]`/`[E']` starts, 7 fewer clicks per `[2I]` board, bounded turn latency |

---

### Detailed Audit Findings

#### Finding 1: *(Resolved — see Optimization Class 8)*
- Applied `choose_liar_clue_branch` across `Liar2LConstraint`, `LiarCross2L2XConstraint`, `LiarArea2L2AConstraint`, and `EncryptedLiar2E2LConstraint`, restricting secondary/tertiary liar branching to undecided revealed clue coordinates while primary cells remain unknown, and updated `SolverEngine._choose_branch_var` to compare auxiliary domain size against primary clue MRV score. (Also fixed `[2L'][2A]` Pass-2 `truth_val`/`liar_val` handling in `LiarArea2L2AConstraint`.)

#### Finding 2: *(Resolved — see Optimization Classes 1, 2 & 3)*
- Set `is_expensive = True` on `SnakeSConstraint`, converted its degree, cycle, endpoint, and frontier checks to 64-bit bitmasks, and replaced its `O(V^2)` articulation-point loop with `_propagate_single_component`'s single-pass `O(V + E)` Tarjan DFS. Converted `Group2GConstraint` (`[2G]`, `[2G']`, `[D]`) component, closure, reachability, dead-pocket, completion, and branching passes to `state.flood4`/`state.expand4` bitmasks.

#### Finding 3: *(Resolved — see Optimization Class 4)*
- Upgraded `_NeighborhoodCountConstraint` (`[K]`, `[X]`, `[X']`) to precomputed bitmasks and `_overlap_pairs` subset/difference propagation, added `LinearMaskClueConstraint` to merge multi-shape `[V]`/`[X]`/`[X']`/`[K]` clues on MV1 `[#]`/`[#']` boards, and added bitmask Pass-2 pairwise interval/subset propagation to non-modulo `Liar2LConstraint` (`[2L]`/`[2L']`) and single-offset `Incompleteness2IConstraint` (`[2I]`).

#### Finding 4: *(Resolved — see Optimization Class 6)*
- Added `exact_component_size` (`4` for `[2G]`, `3` for `[2G']`, `2` for `[D]`, `1` for `[U]`) across `Area2AConstraint`, `EncryptedArea2E2AConstraint`, and `LiarArea2L2AConstraint` to enforce exact divisibility, pocket/component/singleton caps, cipher-digit rejection, and instant liar/truth deduction, plus `_reachability_from_seed` per-neighbor `[2F]` subset caps inside `_tighten_clue_upper_bound`.

#### Finding 5: *(Resolved — see Optimization Class 8)*
- Added calibrated `branch_priority_penalty` across `EyesightEConstraint` (`+3`, `+5` with liar), `EyesightPrimeEConstraint` (`+3`), `LiarLConstraint` (`+2`), `NegationNConstraint` (`+2`, `+4` with liar), `PartitionPConstraint` (`+2`, `+4` with liar), `LongestWallWPrimeConstraint` (`+2`, `+4` with liar), liar `MultipleMConstraint` (`+2`), and `CrossPrime2XConstraint` (`+2`, `+5` with modulo), plus ray-slack-weighted `branch_priority_score` for `[E]`/`[E']`.

#### Finding 6: *(Resolved — see Optimization Classes 1 & 5)*
- Vectorized `[2C]`'s 2x2 rectangle check and `flood8` completion, `[2T]`'s `MMM`/`SSS` stencil checks, `[U]`'s `expand4` check, `[A]`'s knight bitmask check, and `[D']`'s diagonal + 5-in-a-row bitmask checks. Generalized `MinePackingBoundConstraint` to jointly pack `[Q]`, `[2T]`, `[O]`, `[2G]`/`[2G']`/`[D]` incomplete pockets, and all exact linear clues (`[V]`, `[X]`, `[X']`, `[K]`, `[2D]`, `[2D']`, merged `[#]`), and added disjoint-pair safe-cell capacity bounds for `[U]` and `[D']` plus dual mine/safe 3-window packing for `[2T]`.

#### Finding 7: *(Resolved — see Optimization Classes 7, 8 & 9)*
- Added `compute_coupled_symmetries` for spatial dual-board `D4` symmetry on `[2L]`, `[2L']`, and `[2I]` (wired into `SolverEngine.find_forced_moves` for coupled witness intersection and primary/secondary orbit refutation) and upgraded `[E']` Eyesight' to full `D4` with automatic `V`/`H` axis swapping. Extended `_prune_redundant_batch_moves` to prune redundant `[2I]` `SECONDARY_LOCK` clicks when `SECONDARY_REJECT` is in the batch, and added a tiered far-field node budget (`min(eff_limit, max(200, eff_limit // 20))`) for unknowns at BFS distance ≥ 3 once a frontier `REVEAL` is proven.
