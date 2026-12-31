# Agent Guidelines

## Keeping `SOLVER_OPTIMIZATIONS.md` Up to Date

Whenever you make changes that affect the solver's architecture, performance, heuristics, or supported variations, update `SOLVER_OPTIMIZATIONS.md` as part of the same task:

1. **Architecture & Core Algorithms (Section 1):** Update if modules, data flows, board representations (such as multi-grid support), or core solving loops change.
2. **Optimization Classes (Section 2):**
   - When adding a **new class of optimization** (in the solver engine, rule propagators, vision pipeline, or controller execution loop), add a section explaining in plain, everyday English:
     - **How it works**
     - **What scenarios it helps** (including concrete before/after timings or node counts when available)
     - **Where it's appropriate**
   - When **extending an existing optimization** to additional rules or variations, update that optimization's file list and coverage notes.
3. **Codebase-Wide Optimization Audit (Section 3):**
   - When implementing an item from the audit, remove or mark it resolved in Section 3 and fold it into the corresponding Section 2 entry.
   - When implementing **new puzzle rules or variations**, check whether existing optimization classes (bitmasks, Tarjan connectivity/bijection, `is_expensive` scheduling, pairwise linear-clue differences, packing bounds, cross-rule caps, `D4` symmetry, primary-first/`priority_only` branching, `branch_priority_penalty`, and batch secondary-click pruning) apply—either wire them in directly or record any deferred gaps in Section 3.
4. **Plain-English Style:** Keep explanations accessible and written in as close to common English as possible, avoiding unnecessary jargon or raw LaTeX math when plain prose, backticks, and concrete examples work.
