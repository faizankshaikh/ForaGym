# ForaGym — Copilot Agent Instructions

These rules apply to every task in this workspace. Read them before starting any work.

---

## Environment

- OS: Linux. Use `.venv/bin/python`, `.venv/bin/pip`, `.venv/bin/pytest` — never bare `python`, `pip`, or `pytest`.
- Working directory is always `/home/faizan/workspace/ForaGym`.
- Source the venv or prefix commands: `.venv/bin/pytest tests/ -v`.

---

## Mandatory Workflow Rules

### Self-verification
After every code change, immediately run the directly affected tests and, if a notebook cell was changed, re-execute that cell. Never mark a task done without confirmed output. A Phase 7.1-style correctness audit is a failure of in-progress verification, not a planned step.

### Notebook cell insertion — direct JSON only
`edit_notebook_file` insert operations silently fail: the tool returns success but the cell is absent on the next read. The **only** reliable method for inserting, deleting, or changing the type of a notebook cell is a short Python terminal script that manipulates the `.ipynb` JSON directly. Never attempt `edit_notebook_file` for structural notebook changes.

### Cross-reference before any `scripts/` change
Before modifying a function signature, hyperparameter, or return type in `scripts/`, grep all notebooks for usages (`grep -r "function_name" notebooks/`). Either confirm the change is consistent or update all call sites in the same commit. The `train_sklearn_tree` out-of-sync failure is the canonical example to avoid.

### Run pytest before every commit
`pytest tests/ -v` must pass before any `git commit`. Never defer test runs to sprint end.

### Sprint branch at planning time
Create the sprint branch from `dev` when the planning doc is committed — not at merge time. All sprint work goes on that branch from the start.

### Acceptance criteria per task
Every task in `docs/planning.md` must include one measurable acceptance condition (e.g., "survival rate ≥ X%", "all N tests pass", "notebook runs end-to-end without warnings"). Done is only unambiguous when the criterion is met.

### Spec reviewed at sprint start
`docs/spec.md` must be read and, if needed, updated before implementation begins. Any scope change or deferral decided mid-sprint must be committed to `docs/spec.md` in that same sprint — not deferred to the retrospective.

---

## Project Conventions

### `predict(obs: dict) -> int`
All policy classes must implement this exact interface. No exceptions.

### Evaluation
Use `evaluate_policy` with rolling-window convergence for all algorithms — not `sb3_evaluate_policy` with a fixed episode count. This ensures a consistent comparison baseline.

### Visualization
All plots use the style and palette defined in `scripts/style.py`. Takeaway titles (bold), gray subtitles, `sns.despine()`, and `plt.tight_layout()` are required on every figure. Wait = `PALETTE[3]` (#0077B6), Forage = `#E76F51`.

### Imports
Notebooks import from `scripts/` only — no inline algorithm logic in notebook cells. All reusable logic lives in `scripts/policies/`, `scripts/evaluation.py`, or `scripts/visualization.py`.

### Silence
BC and GAIL training must use `imit_logger.configure(format_strs=[])` to suppress verbose output. No cell should produce hundreds of log lines.

---

## Project Structure Reference

```
scripts/
  policies/         # All policy classes (VI, PPO, BC, GAIL, DT, RF, HBM, heuristics)
  evaluation.py     # evaluate_policy — rolling-window convergence
  visualization.py  # All plot functions for notebook 3
  style.py          # apply_style(), PALETTE
notebooks/
  1_foraging_environment.ipynb
  2_threat_environment.ipynb
  3_data_analysis.ipynb
  4_human_likeness.ipynb      # planned final sprint
foragym/            # Gymnasium environment package
tests/              # pytest suite (must all pass before every commit)
docs/
  spec.md           # Living spec — update at sprint start
  planning.md       # Current sprint planning
  retrospectives/   # One file per sprint
  archive/          # Completed planning docs
  templates/        # planning_template.md, retrospective_template.md
data/               # git-ignored — raw human data and rollout logs
```

---

## Key Results (as of Sprint 6)

| Algorithm | Survival Rate | Type |
|---|---|---|
| Value Iteration | 24.1% | Dynamic Programming |
| PPO | 21.8% | Deep RL |
| BC (Synthetic) | 20.6% | Imitation (Synthetic) |
| GAIL (Synthetic) | 19.7% | Imitation (Synthetic) |
| DT (Human) | 18.9% | Imitation (Human) |
| BC (Human) | 17.0% | Imitation (Human) |
| Hail Mary | 15.1% | Heuristic |
| Always Forage | 11.5% | Heuristic |
| Random | 10.8% | Heuristic |
| Always Wait | 0.0% | Heuristic |

Central hypothesis for Sprint 7: DT outperforming BC on human data suggests model simplicity generalises better than neural capacity on this dataset.

---

## Deferred Items (carry into Sprint 7 planning)

- GAIL (Human Expert) in notebook 2
- RF (Human Expert) in notebook 2 — `train_sklearn_rf` already exists
- HBM policy — requires `pymc`; see https://github.com/SAEG64/fora02 for original implementation
- Notebook 4 (human-likeness): Phase A = action agreement rate; Phase B = Wasserstein-1 rollout distribution distance; output = 2D behavioral fidelity vs survival scatter
- README redesign: replication study framing, researcher/developer split, citation block for https://doi.org/10.31234/osf.io/76qdy_v2
- Exploratory experiments archive: https://drive.google.com/drive/folders/18GcgCzWF4-cvsjeaObZo6Kid2kLy1uj4
- UI/UX deferred indefinitely — notebook interface is the primary research artifact
