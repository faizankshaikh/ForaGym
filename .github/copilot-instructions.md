# ForaGym — Copilot Agent Instructions

## Reference Docs
- Project conventions, branching, evaluation standards: `docs/spec.md`
- Current sprint tasks and deferred items: `docs/planning.md`
- Read both before starting any sprint work.

---

## Environment
- OS: Linux. Always use `.venv/bin/python`, `.venv/bin/pip`, `.venv/bin/pytest` — never bare commands.

---

## Non-Obvious Gotchas (will cause silent failures if ignored)

**Notebook cell insertion — direct JSON only.**
`edit_notebook_file` insert operations silently fail: the tool returns success but the cell is absent on the next read. The only reliable method for inserting, deleting, or changing cell type is a short Python terminal script manipulating the `.ipynb` JSON directly.

**Cross-reference before any `scripts/` change.**
Before modifying a function signature, hyperparameter, or return type in `scripts/`, grep all notebooks for usages. Update all call sites in the same commit or confirm no change is needed.

**Self-verify after every change.**
Run the directly affected tests and re-execute changed notebook cells before marking a task done. Do not defer verification to a later phase.

**`pytest tests/ -v` before every commit.**

**BC and GAIL training must be silent.**
Use `imit_logger.configure(format_strs=[])` — default output is hundreds of log lines.

**All policies must implement `predict(obs: dict) -> int`.**
Use `evaluate_policy` (rolling-window convergence) for all algorithms — never `sb3_evaluate_policy` with a fixed episode count.
