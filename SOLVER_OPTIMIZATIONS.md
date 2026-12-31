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
   - `board_detector.py` trims window title bars and black letterbox/pillarbox margins, then finds the grid lines for single boards (`5x5` to `8x8`), side-by-side 2-grid layouts (such as cipher tables in `[2E]`/`[2E^]`, liar/non-liar grids in `[2L]`/`[2L']`, and column-count tables in `[2U]`), and side-by-side **3-grid layouts** (`detect_all_grids`, such as `[2EL&]` where the `[2L]` liar matrix sits on the left, the primary board sits in the center, and the `[2E]` cipher table sits on the right).
   - `dialog.py` and `menu.py` detect intro rule popups, failure/clear dialogs, top-right fast-forward (`>>`) and auto-finish checkmark (`✓`) buttons, and level-selection menus.
   - `hud.py`, `cell_classifier.py`, `glyphs.py`, and `reader.py` read the active rules (including `^`, `'`, and `&` glyphs), remaining mine count, checkerboard cell shading (`[@c]`), flags, hidden `?` squares, digits, encrypted letters, square-root expressions (`2√2`), directional arrows (`↔`, `↕`), liar superscripts (`±`, `?` — including on encrypted letter clues like `A?` and `B±` in `[2EL&]`), dim tracking-grid hints (`A=0`), and per-cell Hashtag subscripts (`[#]`, `[#']`, `[2#]`) using built-in template matching (`glyph_templates.json`).

3. **Composable Constraint Solver Layer (`mv_solver/solver/`)** — *Pure logical deduction.*
   - `models.py` hands a clean `GameState` snapshot (`board`, `secondary_board`, and optional `tertiary_board`) to `engine.py`, `base.py`, `symmetry.py`, and the plug-in rule modules under `mv_solver/solver/rules/`.
   - Rules split cleanly into two plug-and-play families:
     - **Global / Structural Rules** (`is_clue_rule = False`): Rules about what shapes or distributions mines are allowed to form across the whole board — for example, *"mines always come in groups of 4"* (`[2G]`), *"each column has a different number of mines"* (`[2U]` Unbalanced), *"mines form a single non-touching snake"* (`[S]`), *"every 2x2 block has a mine"* (`[Q]`), or *"total mines = 26"* (`[R]`). Any number of structural rules can be stacked together.
     - **Clue-Interpretation Rules** (`is_clue_rule = True`): Rules about what a revealed clue means — such as classic 8-neighbor count (`[V]`), shifted 3x3 window (`[2D]`), orthogonal region area (`[2A]`), distance product (`[2P]`), 1-to-1 or 2-to-2 letter ciphers (`[2E]`, `[2E^]`), row/column liars or non-liars (`[2L]`, `[2L']`), 3-grid combined Encrypted+Liar (`[2EL&]`), or per-cell rule tags (`[#]`, `[2#]`).

4. **Controller, CLI & GUI Layer (`mv_solver/controller.py`, `mv_solver/cli.py`, `mv_solver/gui/`)** — *Running puzzles and full campaigns.*
   - Coordinates screen reading, consistency retries (so mid-animation frames are ignored), move execution, multi-puzzle loops (`--solve-count`, `--solve-to`), menu/grid progression (`--autocomplete`, `--fullauto`), structured failure diagnostics, and the Windows `tkinter` desktop app (`mv_solver/gui/app.py`).

---

### The Initial (Basic) Solver Algorithms

When the solver was first built in commit `e364a5c`, it relied on three foundational ideas that still underpin every solve today:

#### 1. Trail-Based Scratchpad (`SolverState`)
Think of `SolverState` (`mv_solver/solver/base.py`) as a scratchpad where each square is `UNKNOWN (-1)`, `SAFE (0)`, or `MINE (1)`. Whenever the solver tentatively marks a square during a "what-if" search, it appends that square's index to a simple undo stack called the **trail**.
- Instead of copying the entire board before every guess (which creates thousands of memory allocations per second), the solver just remembers the current length of the trail (`mark = len(trail)`).
- Backing out of a dead end (`undo_to(mark)`) simply pops indices off the end of the trail and resets them to `UNKNOWN` in instant constant time per square.
- When secondary boards (`[2E]`, `[2L]`, `[2I]`) were added in Phase 4 (`cce2248`), secondary squares were stored on the **exact same trail** as negative numbers (`~sidx`), keeping undo completely unified and zero-allocation. When 3-grid puzzles (`[2EL&]`, `[2E]+[2U]`, `[2L]+[2U]`) were added, tertiary squares joined the exact same integer trail via a fixed offset (`~(TERT_TRAIL_OFFSET + tidx)`), preserving instant zero-allocation `O(1)` undo across all three boards.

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
- **Key files:** `mv_solver/solver/base.py`, `mv_solver/solver/rules/mv1_local_global.py`, `mv_solver/solver/rules/mv1_connectivity.py`, `mv_solver/solver/rules/vanilla.py`, `mv_solver/solver/rules/area_2a.py`

#### How It Works
Because Minesweeper Variants boards are at most `8x8` (64 squares), the entire board's mine positions fit inside a single 64-bit integer (`mine_mask`), and known safe positions fit inside a second integer (`safe_mask`), updated in one bitwise instruction during `assign()` and `undo_to()`.
- **Parallel Pattern Checks:** Instead of looping through 49 `2x2` blocks in `[Q]` Quad or 168 three-square lines in `[T]` Triplet in Python, shifting the board integer right by `1`, `cols`, and `cols + 1` checks **every 2x2 block or 3-in-a-row line on the board simultaneously** in four integer operations.
- **Bitwise Flood-Fill (`flood4`, `flood8`, `expand4`, `expand8`):** Spreading reachability across connected squares uses bit-shifts masked against `not_col0_mask` and `not_col_last_mask` (so bits on the right edge don't wrap onto the next row). One `while` loop iteration expands an entire frontier wave across the whole board at C speed.

#### What Scenarios It Helps
- Increases raw search throughput (nodes explored per second) by **5× to 15×** across deep backtracking searches.
- Directly eliminated inner-loop Python overhead in `[Q]` Quad, `[T]` Triplet, `[O]` Outside, `[C]`/`[2C]` Connected, `[V]`/`[2D]`/`[2E]`/`[2E^]`/`[2EL&]` neighbor counting (`(nb_mask & mine_mask).bit_count()`), `[2U]` Unbalanced column counting (`(col_mask & mine_mask).bit_count()`), and `[2A]` Area component/pocket construction.

#### Where It's Appropriate
- Ideal for grid reachability, neighbor counting (`popcount`), and uniform local 2D patterns (blocks, lines, adjacency).
- Less suited to rules whose per-square logic relies on irregular arithmetic or multi-way branching rather than binary set membership.

---

### Optimization Class 2: Single-Pass Tarjan Graph Algorithms & Change-Sequence Caching

- **Introduced in:** `f8228d0` and `7c4387c`
- **Key files:** `mv_solver/solver/rules/mv1_connectivity.py`, `mv_solver/solver/rules/connected_2c.py`, `mv_solver/solver/rules/bijection.py`

#### How It Works
Two different parts of the solver originally used "brute-force deletion" to find forced graph bottlenecks:
1. **Board Chokepoints (Articulation Points) in `[O]`, `[C]`, `[2C]`:** To keep all safe squares connected (or all mines connected to the border in `[O]`), if there is only a single unknown "bridge" square connecting two islands, that bridge square *must* be claimed. Originally, the solver tested this by temporarily deleting **one unknown square at a time** and running a full board search — repeating up to 60 searches at *every single node* of the backtracking tree.
   - **Fix:** First, a fast bitmask `flood4`/`flood8` checks whether the known squares are already connected into one piece; if so, no chokepoints can exist and it exits immediately! Otherwise, **Tarjan's articulation-point algorithm** walks the board **once** (treating the entire outer border as a single virtual "super-node" for `[O]`) and finds **every** forced chokepoint square in a single pass.
2. **1-to-1 and 2-to-2 Tracking Grids (Régin's AllDifferent / Residual Flow + Tarjan SCC + Change-Sequence Cache) in `[2E]`, `[2E^]`, `[2L]`, `[2L']`, `[2U]`, and `[2EL&]`:** On a `k x k` cipher, liar/non-liar, or square column-count board, each row and column gets exact one `O` (or exact **two** `O`s in `[2E^]` Encrypted^). Originally, `propagate_bijection` tested whether an undecided cell `(r, c)` was secretly impossible by deleting `(r, c)` and re-running bipartite matching up to `k^2` times (`64` matchings on `8x8`) — and in `[2E][2#]`, multiple per-cell constraints re-ran this on every pass even when the secondary grid hadn't changed at all!
   - **Fix (1-to-1 grids):** Replaced edge-deletion matching with fast row/column single-option cleanup followed by **Régin's AllDifferent algorithm**: **one** maximum matching + **one** Tarjan Strongly Connected Components (SCC) pass prunes every impossible cell across the entire `k x k` secondary or tertiary table at once.
   - **Fix (2-to-2 `[2E^]` grids):** `propagate_biregular2` generalizes the exact same idea to degree-2 tracking matrices: after row/column unit cleanup, it finds **one** saturating `{0, 1}` residual flow for the remaining row/column demands (`2 - locked`) and runs **one** `2k`-vertex Tarjan SCC pass on the residual graph — simultaneously forcing mandatory `O`s (`flow == 1` across distinct SCCs) and rejecting impossible `X`s (`flow == 0` across distinct SCCs) in a single pass, paired with 2-element hitting-set column pruning (`propagate_2hitting_set_col`) across all clues sharing a letter.
   - **Change-Sequence Caching:** `SolverState` tracks counters (`sec_change_seq` and `tert_change_seq`) that tick only when a secondary or tertiary cell is assigned or undone; if the counter hasn't changed, both `propagate_bijection` and `propagate_biregular2` return `True` in **one integer comparison**.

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
1. **Cheap Rules First, Expensive Rules Last (`_propagate_split`):** Constraints are tagged with `is_expensive = False` (fast local arithmetic/bitmask rules) or `is_expensive = True` (`[O]`, `[C]`, `[2C]`, `MinePackingBound`, `[2A]`). Inside every propagation loop, the engine runs **all cheap rules to complete fixpoint first** before calling any expensive rule once. Most bad guesses contradict a local clue or 2x2 block immediately, so the expensive graph/area passes are skipped completely on dead branches.
2. **Incremental Proof Assertion (`assert_proven_and_harvest`):** Originally, when `find_forced_moves` proved by contradiction that square `u` had to be a mine, it added `FLAG u` to its output list — *without* marking `u = MINE` on `SolverState`. Every remaining candidate square had to re-discover `u = MINE` from scratch! Now, every proven move is immediately written onto `SolverState` and propagated:
   - Any neighbor moves triggered by domino propagation are harvested **for free** (zero extra searches).
   - Every subsequent refutation starts from a tighter, smaller board.

#### What Scenarios It Helps
- Multi-rule boards pairing cheap local rules with heavy structural/region rules (`[O][Q]`, `[2C][2X]`, `[2E][2#]` with `[2A]` clues), and boards where proving one key square triggers a chain reaction of 5–15 forced moves.

#### Where It's Appropriate
- Always appropriate in deterministic constraint solvers: prioritizing fast propagators and committing proven facts (`UNSAT` without timeout) never sacrifices soundness.

---

### Optimization Class 4: Pairwise Overlapping-Clue Subset & Difference Deductions

- **Introduced in:** `f8228d0` (`[V]` Vanilla), extended in `7c4387c` (`[2D]`, `[2D']`, `[2E]`, and merged linear `[2E][2#]` clues)
- **Key files:** `mv_solver/solver/rules/vanilla.py`, `mv_solver/solver/rules/deviation_2d.py`, `mv_solver/solver/rules/encrypted_2e.py`, `mv_solver/solver/rules/encrypted_liar_2el.py`, `mv_solver/solver/rules/__init__.py`

#### How It Works
Single-clue propagation only looks at one number at a time. **Pairwise difference propagation** automates the classic human Minesweeper `1–2` deduction across every pair of clues that share unknown neighbors:
- Suppose Clue A and Clue B overlap. Using bitmasks, the squares unique to A are `diff_AB = mask_A & ~mask_B` and the squares unique to B are `diff_BA = mask_B & ~mask_A`.
- If A needs **2 more mines** than B (`rem_A - rem_B == 2`), and A only has **2 unknown squares outside B** (`diff_AB.bit_count() == 2`), then:
  1. Both squares in `diff_AB` **must be mines**, and
  2. Every square in `diff_BA` **must be safe**!
- **Encrypted & 3-Grid Interval Cancellation (`[2E]`, `[2E^]`, `[2EL&]`):** Commit `7c4387c` extended this even to *undecoded letters*! If two overlapping `[2E]` clues both show the letter `H`, you may have no idea whether `H` means `1` or `5` — **but `H - H` is guaranteed to be `0`!** And when an undecoded letter overlaps a known number (like `H` next to `2`), the overlap bounds immediately cross out impossible digits for `H` on the secondary cipher board. In `[2E^]` (where two clues with the same letter can independently pick either of that letter's 2 numbers) and 3-grid `[2EL&]`, pairwise interval differences (`[lo_i, hi_i]` vs. `[lo_j, hi_j]`) still tighten per-clue digit masks and force mine/safe splits across overlapping neighborhoods.
- **Cross-Rule Merging in `[2E][2#]` & `[2E^][2#]`:** `_build_mv2_hash_constraints` merges Vanilla `[V]`, Deviation `[2D]`, and Deviation' `[2D']` clues into a single `Encrypted2EConstraint` / `EncryptedCaret2ECaretConstraint(use_cell_rules=True)` so overlapping clues with *different* neighborhood shapes still cancel against each other, while stripping `[2E]`/`[2E^]` overhead from already-decoded non-linear clues.

#### What Scenarios It Helps
- Resolves classic `1–2` and subset patterns inside propagation (0 search nodes) instead of exponential branching. On Step 23 of `[2E][2#][@c]8x16-26-436`, pairing `H_V` against adjacent decoded `2_V` immediately deduced 4 moves in **0 DFS nodes**.

#### Where It's Appropriate
- Any rule where clues count a **linear sum** of mines over a known set of squares (`[V]`, `[2D]`, `[2D']`, `[2E]`, and other fixed-neighborhood count rules). Not directly applicable to non-linear rules like Modulo (`[2M]`), Product (`[2P]`), or Wall (`[W]`).

---

### Optimization Class 5: Global Mine-Budget & Disjoint Packing Bounds

- **Introduced in:** `e364a5c` (`[2G]` pocket packing), `94fcd89` (`[H]` row packing), `565d2d3`/`8ce5ca9` (`[2S]`/`[2S']`/`[2Z]` cross-row bounds), `f8228d0` (`MinePackingBoundConstraint` for `[Q]`+`[O]`+`[V]`), and `ff1a25d` (`[2F]` Flowers safe-cell loss bound)
- **Key files:** `mv_solver/solver/rules/mv1_local_global.py`, `mv_solver/solver/rules/flowers_2f.py`, `mv_solver/solver/rules/group_2g.py`, `mv_solver/solver/rules/segment_2s.py`, `mv_solver/solver/rules/zerosum_2z.py`, `mv_solver/solver/rules/unbalanced_2u.py`

#### How It Works
Without global budget lookahead, a backtracking search can spend 50,000 steps arranging mines in the top half of the board when simple pigeonhole math already guarantees the bottom half cannot hold enough (or few enough) mines to hit `[R]`'s total mine count. Two complementary packing bounds catch this early:
1. **Minimum-Mine Packing (`MinePackingBoundConstraint`):** Greedily picks **non-overlapping** groups of unknown squares that each require at least `k` mines — unsatisfied `2x2` `[Q]` blocks (≥ 1 mine), escape borders around stranded interior `[O]` mines (≥ 1 mine), and unfinished `[V]` clues (≥ `need` mines).
   - If their summed minimum exceeds `remaining_mines`, the branch is impossible → **backtrack immediately**.
   - If their summed minimum *equals* `remaining_mines`, zero mines are left for the rest of the board → **every unknown square outside those groups is forced `SAFE`!**
2. **Maximum-Mine Capacity / Safe-Cell Loss (`[2F]`, `[2G]`, `[H]`, `[2S]`, `[2Z]`):**
   - In **`[2F]` Flowers**, every colored mine can touch only 1 mine neighbor. If a colored mine currently has 3 unknown neighbors and 0 mine neighbors, at least **2** of those 3 neighbors *must* end up safe ("loss ≥ 2"). Similarly, an unknown colored square next to an existing mine cannot *both* be a mine with its other unknown neighbor ("loss ≥ 1"). Summing disjoint forced losses across the board tells us the maximum mines that can possibly still fit; if `loss > slack`, backtrack immediately; if `loss == slack`, every non-packed unknown must be a `MINE`.
   - In **`[2G]`/`[2G']`/`[D]`**, an isolated non-safe pocket of size `7` can hold at most `4 * (7 // 4) = 4` mines (and a pocket of size `< 4` holds `0` mines). In **`[H]`**, a horizontal run of `L` non-safe squares holds at most `(L + 1) // 2` mines. In **`[2S]`/`[2S']`/`[2Z]`**, summing per-row min/max mine counts tightens every individual row against `total_mines`. In **`[2U]` Unbalanced**, summing per-column count intervals `[lo_c, hi_c]` against `total_mines` immediately rejects tracking-board counts outside `[total_mines - (sum_hi - hi_c), total_mines - (sum_lo - lo_c)]` and forces full columns safe or mine when a column hits its narrowed bound.

#### What Scenarios It Helps
- Prunes impossible mine-budget subtrees 10–20 levels higher in the search tree on `8x8` boards (`[O][Q]`, `[2F][2L][2P]`, `[2G]`, `[H]`, `[2S]`).

#### Where It's Appropriate
- Whenever `total_mines` (`[R]`) is active alongside rules that enforce minimum local mines (like `[Q]` or `[2S]`) or cap maximum mine density (like `[2F]`, `[H]`, or `[2G]`).

---

### Optimization Class 6: Geometric, Topological & Cross-Rule Domain Shortcuts

- **Introduced in:** `aaa1a97` (`[2F][2A]`), `858240d` (`[O]` planar 2x2), `90e2b75` (`[2A]` upper bounds), and `ff1a25d` (`[2P]` ring truncation)
- **Key files:** `mv_solver/solver/rules/mv1_connectivity.py`, `mv_solver/solver/rules/area_2a.py`, `mv_solver/solver/rules/product_2p.py`

#### How It Works
Some global or region clues look completely unconstrained locally until a human notices a geometric shortcut:
1. **Planar 2x2 Checkerboard Ban in `[O]` Outside (`858240d`):** In `[O]`, all safe cells form one 4-connected island, and all mines 4-connect to the outer wall. On a flat 2D grid, a `2x2` checkerboard pattern (`Safe-Mine / Mine-Safe`) is **geometrically impossible**: for the two diagonal safe squares to connect without stepping on the mines, their path would have to loop around one of the mines, trapping that mine away from the outer wall! Checking all `2x2` blocks in `O(1)` bit-shifts turns a 50-step board-winding contradiction into an instant 1-step rule (`S, S, M -> force 4th square S`; `M, M, S -> force 4th square M`).
2. **Cross-Rule `[2F]`-Aware Reachability in `[2A]` Area (`aaa1a97`):** An Area clue like `7` checks how large its touching mine regions could possibly grow. Plain flood-fill walks across the entire `8x8` board (`max_possible = 26`), thinking `7` is easily reachable everywhere. When `[2F]` Flowers is also in play, however, every colored mine has **degree 1** — it is a dead-end petal, never a pass-through hallway! Teaching `[2A]`'s reachability walk to stop at colored squares immediately shrinks `max_possible` to the true local cluster size.
3. **Component Caps, Cross-Clue Caps & 16-Subset Cover DP in `[2A]` Area (`90e2b75`):** If an Area `8` clue touches a mine group that *also* touches a `6` clue, that group can never grow bigger than `6`. And if its remaining neighbors are shared with a `2` clue that already has another mine next to it, those neighbors can contribute at most `2 - 1 = 1` more mine (`6 + 1 = 7 < 8` → contradiction!). `_compute_comp_upper_bounds` (using a slack-bounded 0-1 BFS) and `_tighten_clue_upper_bound` combine pocket caps, existing-group caps, and neighbor-clue caps across all `2^4 = 16` subsets of a clue's 4 orthogonal neighbors.
4. **Concentric Distance-Ring Truncation in `[2P]` Product (`ff1a25d`):** `[2P]` clues only depend on the **nearest two mines**. An `8x8` board has ~30 concentric distance rings around each clue (all 63 other squares), but a clue like `√2` (distances `1` and `√2`) can never involve mines past ring 2. Truncating each clue's `rings` list at startup to the farthest achievable ring (`max_k + 1`) avoids scanning irrelevant far-away squares at every search node.

#### What Scenarios It Helps
- `[O]8x8-26-12362!`: **200,000-node stall → 0.03 seconds** (8 forced moves).
- `[2F][2A][@c]8x8-26-771`: **>13s timeout → 0.020 seconds**.
- `[2A]8x8-26-887`: **24.1s timeout → 0.039 seconds** (0 DFS nodes — proven purely by root propagation!).

#### Where It's Appropriate
- Rules with non-local geometry (`[O]`, `[2A]`, `[2P]`), especially when combined with degree-limiting or component-sizing structural rules.

---

### Optimization Class 7: Board Symmetry (`D4`) Orbit Reduction & Sweep-Line Witness Seeding

- **Introduced in:** `6c84685`
- **Key files:** `mv_solver/solver/symmetry.py`, `mv_solver/solver/engine.py`

#### How It Works
Empty or mostly-empty `8x8` starting grids have up to 64 unknown squares and almost no clues to guide early pruning:
1. **Exact Symmetry Subgroup (`D4`):** A square board has up to 8 geometric symmetries (4 rotations + 4 mirror flips). `compute_board_symmetries` finds the exact set of symmetries preserved simultaneously by:
   - Every active rule (all 8 transforms for isotropic rules like `[O]`, `[T]`, `[Q]`, `[2G]`, `[2C]`; 4 H/V flips for axis rules like `[2B]`, `[2H]`, `[H]`, `[2S]`, `[2Z]`; left-right mirror only for `[2D]`/`[2D']`, where clues look upward),
   - Cell coloring (`[@c]`), and
   - Currently revealed clues and flags.
2. **Free Witness Multiplication & Orbit Collapsing:**
   - Every valid witness board found is rotated and flipped through all active symmetries and intersected with the candidate sets — eliminating symmetric non-forced squares with **zero extra searches**.
   - Equivalent squares are grouped into **orbits** (collapsing 64 squares on an empty `8x8` board down to just **10 orbits**). Refuting one square proves (and asserts) all squares in its orbit at once.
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

- **Introduced in:** `f8228d0` (`prefer_safe_branching`), `6c84685` (refutation polarity fix + multi-hop BFS frontier), `aaa1a97` (`[2A]` component-frontier branching), `ff1a25d` (primary-before-secondary in `[2L][2P]`), and `7c4387c` (global MRV + `branch_priority_penalty` + absent-letter deferral in `[2E]`)
- **Key files:** `mv_solver/solver/engine.py`, `mv_solver/solver/rules/bijection.py`, `mv_solver/solver/rules/area_2a.py`, `mv_solver/solver/rules/product_2p.py`

#### How It Works
In backtracking search, **which question you guess first** and **which answer (`MINE` vs. `SAFE`) you try first** determines whether a proof takes 20 nodes or 2,000,000 nodes:
1. **Rule-Aligned Branching Polarity (`init_prefer_val`):** Most Minesweeper rules fail fastest when guessing `MINE` first (mines consume budget, saturate clues, and trigger triplet/flower bans). `[Q]` Quad is the reverse: guessing `MINE` passively satisfies `2x2` blocks without forcing anything, whereas guessing `SAFE` forces neighbors to become mines (`prefer_safe_branching = True`, cutting initial witness search from 5,246+ nodes to 25). Commit `6c84685` also fixed a subtle trap where refutation flipped global polarity to match the assumed value (`alt_val`), which caused `[O][T]` to try `SAFE` everywhere when refuting a mine and time out (`>2.6s` → `0.006s`).
2. **Deferring Unreferenced Secondary/Tertiary Variables (`k!` Blowup Elimination):**
   - In `[2E]` and `[2E^]` Encrypted on an `8x8` board, letters `A..H` map to `0..7`, even if only 5 letters appear on the board so far. Branching on the 3 *absent* letters while primary squares were still unknown multiplied every dead-end primary search by `3! = 6×`! Passing `priority_only = (state.unknown_count > 0)` restricts cipher branching to letters currently visible on the board (and in 3-grid `[2EL&]`, restricts tertiary liar branching to rows and columns containing revealed clues).
   - In `[2L][2P]` / `[2L'][2P]` (Liar + Product) and `[2U]` (Unbalanced), branching on auxiliary tracking grids *before* resolving primary cells similarly multiplied primary subtrees by irrelevant permutations; deferring auxiliary branching until `state.unknown_count == 0` eliminated the blowup.
3. **Global Minimum-Remaining-Values (MRV) with Tightness Penalties (`branch_priority_penalty`):** Originally, `_choose_branch_var` took the *first* constraint in its list that returned candidates. On `[2E][2#]` Hashtag boards, constraints were sorted alphabetically — putting `Area [2A]` first, so the solver branched 6–8 ways on loose Area clues while ignoring 2-way `Vanilla [V]` and `Product [2P]` clues! `_choose_branch_var` now evaluates **all** secondary and tertiary hints and **all** clue constraints globally, picking the smallest candidate list (`len(unks) + branch_priority_penalty`), penalizing loose rules (`+3` for Modulo `[2M]`, `+6` for Area `[2A]`).
4. **Component-Frontier Branching for `[2A]` & Active-Ring Filtering for `[2P]`:** `[2A]` now branches on the open outer perimeter of mine groups touching an unresolved clue (not just the clue's 4 immediate neighbors), and `[2P]` skips already-satisfied clues so DFS never wanders into random board corners mid-constraint.
5. **Multi-Hop BFS Frontier Ordering (`_build_frontier_distances`):** Orders candidate squares for refutation by 8-connected hop distance from revealed clues/flags (tie-broken by how many known squares they touch), proving close-in moves first so `assert_proven_and_harvest` shrinks the problem before distant interior squares are tested.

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
   - In 1-lock tracking grids (`[2E]`, `[2L]`, `[2L']`, `[2U]`, and both grids of 3-grid `[2EL&]`), right-clicking a locked match `O` (`SECONDARY_LOCK`) causes the game UI to **automatically fill `X`s** across the rest of that row and column.
   - In 2-lock **`[2E^]` Encrypted^**, the game auto-fills `X`s across the rest of a row or column as soon as its **2nd** `O` is locked (counting both pre-existing `O`s on the board and `SECONDARY_LOCK` moves in the current batch).
   - In **`[2L]` / `[2L']`**, flagging a primary mine at `(r, c)` also automatically marks `X` at `(r, c)` on the liar tracking grid (`"tertiary"` on 3-grid `[2EL&]`, `"secondary"` on 2-grid `[2L]`/`[2L']`).
   - Pruning those implied `SECONDARY_REJECT` moves upfront per target board — and verifying live secondary/tertiary cell state with per-grid rule context before clicking — eliminates dozens of wasted clicks per multi-board puzzle (for example, turning 43 auxiliary moves on `2el-board.png` into just **10 right-clicks** across the cipher and liar grids!).
3. **Yellow Checkmark Auto-Finish with Count-Gated Mid-Batch Polling:** Near the end of a puzzle, when every remaining unrevealed square is purely mines or purely safe, the game turns the top-right fast-forward icon into a yellow checkmark (`✓`). Clicking `✓` finishes the puzzle in **one click** instead of 10–30 individual cell clicks. To avoid running image-detection checks after every mid-game click, `ad44076` gates the mid-batch checkmark scan so it **only runs when the running count of remaining mines hits `0` or equals remaining unrevealed cells**.

#### What Scenarios It Helps
- Cuts wall-clock solve time per puzzle by **2× to 5×** during live `--autocomplete` and `--fullauto` runs, particularly on dual-board (`[2E]`, `[2L]`) and endgame boards.

#### Where It's Appropriate
- Live UI automation where game auto-completions can be predicted from active rules without sacrificing accuracy (any skipped move that wasn't auto-marked is simply caught on the next screenshot).

---

## 3. Codebase-Wide Optimization Audit

Auditing every module under `mv_solver/solver/` and `mv_solver/controller.py` against the nine optimization classes above reveals **seven concrete opportunities** where optimizations built for one rule or bug report have not yet been applied to sibling rules or variations.

> [!TIP]
> The findings below are ordered from **highest algorithmic impact** (preventing exponential `k!` search blowups and `O(V^2)` inner loops) to **medium/low wall-clock polish** (bitmask vectorization and batch-click pruning).

### Summary Matrix of Audit Findings

| Priority | Optimization Class | Where It Already Exists | Where It Should Be Applied Next | Expected Impact |
|---|---|---|---|---|
| **1 (High)** | Primary-first / `priority_only` secondary branching | `[2L][2P]`/`[2L'][2P]`, `[2U]`, `[2EL&]`, all `[2E]`/`[2E^]` constraints | `Liar2LConstraint` (`[2L]`/`[2L']`), `LiarCross2L2XConstraint`, `LiarArea2L2AConstraint` (+ `_choose_branch_var` MRV comparison) | Eliminates up to `k!` search blowup on sparse `8x8` `[2L]`/`[2L']`, `[2L][2X]`, `[2L][2A]`, and `[2L][2#]` boards |
| **2 (High)** | Single-pass Tarjan cut vertices + `is_expensive = True` + bitmask pockets | `[O]`, `[C]`, `[2C]` | `SnakeSConstraint` (`[S]`), plus bitmask components/pockets in `Group2GConstraint` (`[2G]`, `[2G']`, `[D]`) | Replaces `O(V^2)` per-node Python DFS loop in `[S]` with `O(V + E)` Tarjan + cheap-first scheduling |
| **3 (High)** | Bitmask + pairwise overlapping-clue subset/difference deductions | `[V]`, `[2D]`, `[2D']`, `[2E]`, `[2E^]`, `[2EL&]` | MV1 `[K]`, `[X]`, `[X']` (and cross-rule merging in MV1 `[#]`/`[#']`), standalone `[2L]`/`[2L']` clues, single-offset `[2I]` clues | 0-node propagation of overlapping `1–2` and cross-shape subset deductions (e.g., `[X']` inside `[V]`) |
| **4 (Med-High)** | Cross-rule Area `[2A]` component caps & reachability | `[2F][2A]` (`flowers_colored_mask`) | `[2A]` stacked with `[2G]` (cap=4), `[2G']` (cap=3), MV1 `[U]` (cap=1), and `[2F][2A]` subset caps | Instant root-level pruning and liar detection when `[2A]` stacks with group-size rules |
| **5 (Medium)** | Branching tightness penalties (`branch_priority_penalty`) | `[2M]` (`+3`), `[2A]` (`+6`) | MV1 `[E]`/`[E']` (ray-front illusion), `[L]`, `[N]`, `[P]`, `[W']`, and MV2 `[2X']` | Prevents loose multi-way clues from hijacking MRV branching on `[#]`, `[#']`, and `[2#]` boards |
| **6 (Medium)** | Disjoint mine-packing & local stencil bitmasks | `MinePackingBound` (`[Q]` only), `[2F]` loss, `[2U]` column budget, `[T]`/`[Q]` bitmasks | Generalize lower-bound packing beyond `[Q]`; add `[U]`/`[2T]`/`[D']` density bounds; bitmask `[2C]` 2x2 pass, `[2T]`, `[U]`, `[D']`, `[A]` | Earlier mine-budget pruning on dense `8x8` MV1/MV2 boards and faster inner-loop propagation |
| **7 (Low-Med)** | Symmetry & controller batch-click extensions + tiered far-field budget | Single-board `D4` symmetry; `[2E]`/`[2E^]`/`[2L]`/`[2L']`/`[2U]`/`[2EL&]` click pruning | Joint primary+secondary `D4` symmetry for `[2L]`/`[2L']` & `[2I]`; `[2I]` batch click pruning; adaptive node cap on far-field unknowns | Faster empty/symmetric `[2L]`/`[2I]` starts, 7 fewer clicks per `[2I]` board, and bounded worst-case turn latency |

---

### Detailed Audit Findings

#### Finding 1: Three `[2L]` Liar Constraints Still Branch on Non-Clue Secondary Rows/Columns First (`k!` Blowup Risk)
- **Where:** `mv_solver/solver/rules/liar_2l.py` (`Liar2LConstraint.priority_sec_branch_candidates`), `mv_solver/solver/rules/cross_2x.py` (`LiarCross2L2XConstraint.priority_sec_branch_candidates`), `mv_solver/solver/rules/area_2a.py` (`LiarArea2L2AConstraint.priority_sec_branch_candidates`), and `mv_solver/solver/engine.py` (`_choose_branch_var`).
- **What we found:**
  - When `[2F][2L][2P]` stalled in commit `ff1a25d`, `LiarProduct2L2PConstraint.priority_sec_branch_candidates` was updated to return `[]` while `state.unknown_count > 0`, and when `[2E][2#]` stalled in commit `7c4387c`, all four `[2E]` constraints were updated to pass `priority_only = state.unknown_count > 0` into `choose_bijection_branch`.
  - However, `Liar2LConstraint`, `LiarCross2L2XConstraint`, and `LiarArea2L2AConstraint` **still call `choose_bijection_branch` with `priority_only=False`**! Because `_choose_branch_var` unconditionally checks secondary candidates (Step 1) *before* primary clue candidates (Step 2), on a sparse `8x8` `[2L]`, `[2L][2X]`, `[2L][2A]`, or `[2L][2#]` board with only 3 revealed clues, the solver branches across all 8 secondary liar rows and columns — including the 5 empty rows/columns that have no clues at all — multiplying every primary dead-end subtree by up to `5! = 120×`!
- **Recommendation:** Pass `priority_only = state.unknown_count > 0` (restricting secondary liar branching to active `clue_rows`/`clue_cols`, or specifically to undecided secondary cells *at revealed clue coordinates* `[idx for idx, *_ in self.clues if sec[idx] == UNKNOWN]`, deferring non-clue liar placements until `state.unknown_count == 0` — already wired in for `[2E^]`, `[2U]`, and 3-grid `[2EL&]`), and let `_choose_branch_var` compare secondary domain size against primary clue MRV rather than blindly picking an 8-way secondary row ahead of a 2-way primary clue.

#### Finding 2: `SnakeSConstraint` (`[S]`) Still Runs an `O(V^2)` Brute-Force Articulation-Point Loop Without `is_expensive = True`
- **Where:** `mv_solver/solver/rules/mv1_snake.py` and `mv_solver/solver/rules/group_2g.py`.
- **What we found:**
  - In `mv1_snake.py` (lines 187–207), whenever two or more partial snake segments exist inside the viable pocket, `SnakeSConstraint.propagate` loops over **every unknown cell `u`** in the pocket and runs a Python `set`/stack DFS from `anchor0` to test whether deleting `u` disconnects the snake segments — the exact `O(V^2)` pattern that caused `[O][Q]` to crawl at 430 nodes/sec before commit `f8228d0`! Furthermore, `SnakeSConstraint` leaves `is_expensive = False`, so it runs inside the inner cheap-constraint fixpoint loop before fast clue rules finish.
  - Similarly, `Group2GConstraint` (`group_2g.py`, shared by `[2G]`, `[2G']`, and MV1 `[D]`) still runs three separate Python list/stack flood-fills per `propagate()` call instead of `state.flood4` + `state.expand4`.
- **Recommendation:** Set `is_expensive = True` on `SnakeSConstraint`, replace its pocket and component scans with `state.flood4`, and replace lines 187–207 with the single-pass `O(V + E)` Tarjan articulation-point pass from `mv1_connectivity.py`. Convert `Group2GConstraint` component, reachability, and dead-pocket passes to `state.flood4` / `state.expand4` bitmasks.

#### Finding 3: MV1 Linear Neighborhood Clues (`[K]`, `[X]`, `[X']`) and Resolved `[2L]`/`[2I]` Clues Lack Pairwise Subset/Difference Propagation
- **Where:** `mv_solver/solver/rules/mv1_neighborhood_clues.py`, `mv_solver/solver/rules/__init__.py`, `mv_solver/solver/rules/liar_2l.py`, and `mv_solver/solver/rules/incompleteness_2i.py`.
- **What we found:**
  - `KnightKConstraint` (`[K]`), `CrossXConstraint` (`[X]`), and `MiniCrossXPrimeConstraint` (`[X']`) are exact linear mine-sum clues over fixed cell sets — mathematically identical to `VanillaClueConstraint` (`[V]`) and `Deviation2DConstraint` (`[2D]`) — yet `_NeighborhoodCountConstraint` still runs a plain single-clue Python loop with no bitmasks and no `_overlap_pairs` difference deductions.
  - Even better: on MV1 `[#]` and `[#']` Hashtag boards, `[V]`, `[X]`, `[X']`, and `[K]` clues are currently instantiated as four *separate* constraint objects (`rules/__init__.py`, lines 301–317), preventing cross-rule cancellation! For instance, a `MiniCross [X']` clue (4 orthogonal neighbors) sitting on the *same* or *adjacent* region as a `Vanilla [V]` clue (8 neighbors) forms an exact subset whose difference immediately constrains the 4 corners.
  - Likewise, in standalone `Liar2LConstraint` (`[2L]`/`[2L']`, for non-modulo clues, especially once `sec[idx]` is resolved or via `[lo_i, hi_i]` interval differences just like `EncryptedLiar2E2LConstraint` Step 4) and `Incompleteness2IConstraint` (once the single excluded offset `e_only` is known), clues reduce to overlapping linear sums without pairwise difference propagation.
- **Recommendation:** Upgrade `_NeighborhoodCountConstraint` to the bitmask + `_overlap_pairs` engine from `Deviation2DConstraint`, merge single-rule `[V]`, `[X]`, `[X']`, and `[K]` clues on MV1 `[#]`/`[#']` boards into one shared linear-mask constraint, and add Pass-2 pairwise interval difference propagation to non-modulo `Liar2LConstraint` and single-offset `Incompleteness2IConstraint`.

#### Finding 4: Cross-Rule Component-Size Caps for `[2A]` Area Stacked with `[2G]` and `[2G']`
- **Where:** `mv_solver/solver/rules/area_2a.py` and `mv_solver/solver/rules/__init__.py`.
- **What we found:**
  - `Area2AConstraint`, `EncryptedArea2E2AConstraint`, and `LiarArea2L2AConstraint` accept `flowers_colored_mask` when `[2F]` is active, **but** ignore other global rules that tightly cap 4-connected mine component sizes:
    - Under **`[2G]` Group**, *every* 4-connected mine region has **exact size 4**. That means `comp_max[cid] = 4` for every component, every non-modulo Area clue must be a multiple of `4` (`0, 4, 8, 12, 16`), any `[2E][2A][2G]` letter clue can immediately reject cipher digits not divisible by `4`, and any `[2L][2A][2G]` clue not divisible by `4` is **instantly proven to be a liar** (`clue ± 1` must be divisible by `4`) in 0 DFS nodes!
    - Under **`[2G']` Group'**, every region has **exact size 3** (divisibility by `3` and `comp_max[cid] = 3`).
  - Additionally, when `[2F]` *is* active (`fmask != 0`), `Area2A*.propagate` disables `pocket_id`/`pocket_caps` (`None`), whereas `[2F]`-bounded per-neighbor reachability masks could still tighten `_tighten_clue_upper_bound`.
- **Recommendation:** Pass `exact_component_size: int | None` (`4` for `[2G]`, `3` for `[2G']`) into all three `Area2A*` classes to enforce exact divisibility and `comp_max = exact_component_size`.

#### Finding 5: Missing `branch_priority_penalty` on Loose MV1/MV2 Clue Rules (Especially Eyesight `[E]`/`[E']` Ray Fronts)
- **Where:** `mv_solver/solver/rules/mv1_eyesight.py`, `mv_solver/solver/rules/mv1_neighborhood_clues.py`, `mv_solver/solver/rules/mv1_ring_clues.py`, and `mv_solver/solver/rules/cross_2x.py`.
- **What we found:**
  - In `_choose_branch_var` (`engine.py`, lines 191–207), all active clue constraints compete on `score = len(unks) + cons.branch_priority_penalty`.
  - In `EyesightEConstraint` and `EyesightPrimeEConstraint`, `priority_branch_candidates` returns only the first unknown cell along each of the 4 orthogonal rays (`len(front) <= 4`) with `branch_priority_penalty = 0`. On an MV1 `[#]`/`[#']` Hashtag board, an Eyesight clue with 10 squares of ray slack reports `len(unks) = 2..4` (`score = 2..4`), **beating** a tight 5-neighbor `Vanilla [V]` or `Multiple [M]` clue and causing DFS to branch along long open corridors!
  - Similarly, `LiarLConstraint` (`[L]`), `NegationNConstraint` (`[N]`), `PartitionPConstraint` (`[P]`), `LongestWallWPrimeConstraint` (`[W']`), and unresolved two-sided `CrossPrime2XConstraint` (`[2X']`) have `branch_priority_penalty = 0` despite allowing multiple target interpretations per clue.
- **Recommendation:** Add `branch_priority_penalty` calibrated by ambiguity (`+2` for `[2X']`, `[L]`, `[N]`, `[P]`, `[W']`; `+3` or ray-slack-weighted candidate scoring for `[E]` and `[E']`) so mixed `[#]`, `[#']`, and `[2#]` boards always resolve exact local clues first.

#### Finding 6: Generalizing Mine-Budget Packing & Bitmask Vectorization to Remaining Local Pattern Rules
- **Where:** `mv_solver/solver/rules/mv1_local_global.py`, `mv_solver/solver/rules/__init__.py`, `mv_solver/solver/rules/connected_2c.py`, and `mv_solver/solver/rules/triplet_2t.py`.
- **What we found:**
  1. **Broader Lower- & Upper-Bound Packing:** `MinePackingBoundConstraint` is currently only attached when `[Q]` is active and only packs `[V]` clues. Disjoint lower-bound packing is equally sound for `[2T]` (every horizontal/vertical 3-window needs ≥ 1 mine *and* ≥ 1 safe square!), `[O]` interior mine exits paired with `[X]`/`[K]`/`[#]` linear clues, and `[2G]`/`[2G']`/`[D]` incomplete mine components (each component of size `s < k` needs at least `k - s` mines in its reachable pocket). On the upper-bound side, MV1 `[U]` Unary caps every `2x2` non-safe block at ≤ 2 mines (and every orthogonal pair of unknowns with an adjacent constraint at ≤ 1 mine), just like `[2F]`'s safe-cell loss bound.
  2. **Remaining Tuple-Loop Stencils:** While `[Q]`, `[T]`, and `[O]`'s 2x2 check use `O(1)` bit-shifts, `Connected2CConstraint` Step 1 (`connected_2c.py`, lines 38–60 — forbidding 3-mine `2x2` blocks, plus its Python-set `check_complete` on lines 74–92), `Triplet2TConstraint` (`triplet_2t.py` — 96 Python 3-tuples for `MMM` and `SSS`), `UnaryUConstraint` (`state.expand4(mine_mask)`), `AntiKnightAConstraint`, and `BattleshipDPrimeConstraint` still iterate cell-by-cell in Python on every fixpoint pass.
- **Recommendation:** Vectorize `[2C]`'s 2x2 rectangle check, `[2T]`, `[U]`, `[A]`, and `[D']` into precomputed bitmask shifts, and extend disjoint mine-capacity bounds to MV1 `[U]` and `[2T]`.

#### Finding 7: Extending Symmetry Orbit Reduction & Batch Click Pruning to `[2L]` and `[2I]` (+ Adaptive Far-Field Node Budgets)
- **Where:** `mv_solver/solver/symmetry.py`, `mv_solver/solver/engine.py`, and `mv_solver/controller.py`.
- **What we found:**
  1. **Dual-Board Spatial Symmetry (`[2L]`, `[2L']`, & `[2I]`):** `compute_board_symmetries` currently returns `[identity]` whenever *any* secondary or tertiary board is present. While `[2E]`/`[2E^]`'s cipher columns represent fixed letters `A..H` (and `[2U]`'s tracking columns represent fixed board columns `A..`), **`[2L]` and `[2L']`'s secondary boards are `N x N` spatial grids aligned 1-to-1 with the primary board** (a 1-per-row/1-per-col liar or non-liar matrix remains valid under every `D4` rotation and reflection!), and **`[2I]`'s secondary board is a `3 x 3` spatial direction grid** that rotates/flips under the exact same `D4` transform as the primary board! Enabling coupled `(primary_perm, sec_perm)` symmetries unlocks full orbit reduction on symmetric/sparse `[2L]`, `[2L']`, and `[2I]` boards. (Similarly, `[E']` Eyesight' is restricted to `_D2_HV`, whereas empty `[E']` boards or boards whose `↕`/`↔` clues map into each other under 90° rotation preserve full `D4`.)
  2. **Batch Click Pruning for `[2I]`:** `_prune_redundant_batch_moves` now prunes auto-completed secondary and tertiary moves across `[2E]`, `[2E^]`, `[2L]`, `[2L']`, `[2U]`, and 3-grid `[2EL&]`, leaving only `[2I]`, where locking/rejecting the single excluded offset on the `3 x 3` grid makes 7 of the 8 secondary clicks redundant if the game auto-completes the complement.
  3. **Tiered Far-Field Node Budget:** In `SolverEngine.find_forced_moves(find_all=True)`, if the solver has *already* proven one or more forced `REVEAL` moves on the clue frontier, it still spends the full `200,000`-node budget trying to refute every surviving unknown deep in the unrevealed interior — risking multiple sequential timeouts on a single turn when revealing the already-proven frontier squares will immediately expose new clues on the next frame. Scaling down the node limit (e.g. `node_limit // 20`) for cells at BFS frontier distance ≥ 3 once at least one `REVEAL` move is in hand bounds worst-case turn latency while remaining 100% deterministic and sound.
