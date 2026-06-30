# Sprint 6 Retrospective

## Goal
Elevate scientific rigour of evaluation, establish a coherent `scripts/` architecture, standardise all visual and written communication, and make both notebooks runnable end-to-end without environment logic changes.

---

## What Went Well

- **Evaluation framework held up.** The rolling-window `evaluate_policy` (converge when |mean(last 500) - mean(prev 500)| ≤ 0.001) produced stable, reproducible results across all 10 algorithms. Episode counts varied naturally (1,000–1,500) rather than being fixed, which is more honest.

- **Algorithm comparison produced a genuine insight.** DT (Human Expert) at 18.9% outperformed BC (Human Expert) at 17.0%, suggesting that on this dataset model simplicity generalises better than neural capacity. This was not anticipated and gives the next sprint a concrete hypothesis to test.

- **`scripts/` restructuring was clean.** Migrating from the flat `agents/` directory to `scripts/policies/` with proper `__init__.py` exports and 32 passing tests left no regressions. The refactor held up under the Phase 7.1 audit.

- **Visualization redesign was high-leverage.** One rewrite of `visualization.py` — takeaway titles, 100% stacked action bars, box+mean-diamond replacing violins, state-space heatmap replacing broken-axis chart — eliminated the "default seaborn notebook" feel completely.

- **Test coverage caught regressions immediately.** The `tests/test_visualization.py` suite caught the seaborn `FutureWarning` the moment it was introduced. Tests also confirmed `train_sklearn_tree` hyperparameter changes did not break the function contract.

---

## What Went Wrong

- **Low-cost agent introduced several silent correctness bugs that required a full Phase 7.1 audit.** Root cause: the agent was not running or checking its own outputs.
  - `ValueIterationPolicy` v1 allocated a policy table of shape `[num_states, nA+1]` instead of `[num_days * num_life_points, nA+1]` — indexing into a table 3× too large.
  - `HailMaryPolicy` threshold was LP==1 (10.2% survival) instead of a meaningful threshold — LP≤3 raised survival to 15.1%.
  - `sb3_evaluate_policy` was used for PPO/BC/GAIL with a fixed 1,000 episodes while all other algorithms used the rolling-window method — inconsistent comparison.
  - BC/GAIL training printed hundreds of verbose log lines by default, making notebooks unusable.

- **`edit_notebook_file` insert operations silently failed to persist.** When inserting cells via the notebook tool, cells appeared to succeed (tool returned success) but were absent on the next `copilot_getNotebookSummary` call. Root cause unclear — likely a VS Code file-sync conflict. Workaround: direct JSON manipulation via a Python terminal script. This added significant friction throughout Phase 7.2 and is the largest workflow bottleneck to resolve.

- **Notebook 2 had three markdown cells stored as `code` type.** Cells 4, 6, and 8 required manual VS Code UI conversion (Esc → M). `edit_notebook_file` does not expose `cell_type` as an editable field, and no programmatic fix was possible.

- **`train_sklearn_tree` hyperparameters were out of sync with notebook 3 at time of integration.** Caught only when user explicitly requested alignment — no automated cross-reference check existed.

- **README still felt text-heavy and undifferentiated** despite the Phase 7.2 rewrite. It does not visually communicate the research impact of the game, and it mixes developer-facing content (installation, requirements) with researcher-facing content (algorithms, results) without clear separation.

- **Notebooks 1 and 2 are not fully self-contained narratives.** Notebook 1's final cell shows raw reward rather than survival rate. Neither notebook has consistent section-level explanations tying each section to a research question.

---

## Deferred Items

- **GAIL (Human Expert) in notebook 2.** Train GAIL on `rollouts_human`. Rationale for deferral: the "human-likeness" design question was unresolved; deferred until Notebook 4 framing is clearer.

- **Notebook 4 — Human-Likeness Behavioral Fidelity Analysis.** Scientific question: which algorithm best replicates human decision-making, independent of survival rate? Includes: DT (Human), RF (Human), GAIL (Human), and HBM (Human). Two phases: (1) action agreement rate on held-out human trajectories (local, per-step metric); (2) Wasserstein-1 distance between rollout state-action distributions (global, sequence-level metric). Output: 2D scatter of behavioral fidelity vs survival rate. Combining both metrics captures what action agreement alone misses — temporal and distributional structure.

- **Random Forest (Human Expert).** `train_sklearn_rf` already exists in `imitation_learning.py`. Needs a `RFHumanWrapper` and evaluation in notebook 2 and notebook 4.

- **Hierarchical Bayesian Model (HBM) policy.** Original author's implementation (https://github.com/SAEG64/fora02) uses PyMC with hierarchical logistic regression: group-level hyperpriors on intercept and slopes, per-subject random effects. As a ForaGym policy, inference uses the group-level posterior mean `P(forage | state) = sigmoid(α_group + β_group · features)`. Requires `pymc` as a new dependency. Scientifically significant — directly comparable to the original study's model.

- **UI/UX deferred indefinitely.** After reviewing the project trajectory, the notebook-based interface is the most useful artifact for researchers. A game UI is not a priority for the current research goals. `docs/spec.md` should be updated to reflect this decision.

- **Notebook 4 is the planned final sprint** until a new research direction is identified. After notebook 4, the project enters maintenance mode.

- **Exploratory experiments archive.** Independent experiments are stored at https://drive.google.com/drive/folders/18GcgCzWF4-cvsjeaObZo6Kid2kLy1uj4 — review during Sprint 7 planning to identify ideas worth formalising into tasks.

---

## Action Items for Next Sprint

- [x] Resolve `edit_notebook_file` insert persistence issue: documented as permanent workaround in `.github/copilot-instructions.md` — always use direct JSON via terminal Python script.
- [x] Update `docs/spec.md`: formally deferred UI/UX, updated vision to replication study framing, corrected architecture (`agents/` → `scripts/`), added Deferred Items section.
- [ ] Streamline notebook 1: replace final raw-reward cell with a survival rate evaluation using `evaluate_policy`. Add section-level markdown explaining the scientific question each section answers.
- [ ] Streamline notebook 2: add section-level markdown for sections that currently lack a clear scientific framing. Confirm all sections flow as a cohesive narrative.
- [ ] Redesign README: (a) add a visual header — screenshot or diagram of the game — above the fold; (b) split into two clear sections: **For Researchers** (environments, algorithms, results, citation) and **For Developers** (installation, requirements, project structure, contributing); (c) make the opening hook lead with the research question, not a product description; (d) frame this project as a replication study — it reimplements the original paper (https://doi.org/10.31234/osf.io/76qdy_v2, Golowin, Duncan, Shaikh, Korn) in standardised libraries (Gymnasium, Stable-Baselines3, scikit-learn, imitation), starting from scratch, whereas the original implementation (https://github.com/SAEG64/fora02) is what the publication itself relies on; include a citation block and a link to both.
- [ ] Add RF (Human Expert) to notebook 2: use existing `train_sklearn_rf`, create `RFHumanWrapper`, evaluate with `evaluate_policy`, add to Section 10 comparison table.
- [ ] Add GAIL (Human Expert) to notebook 2: train on `rollouts_human` via `train_gail_model`, evaluate, add to comparison table.
- [ ] Add `pymc` to `requirements.txt` and implement `HierarchicalBayesianPolicy` in `scripts/policies/`: fit group-level HBM on human demonstrations, use posterior mean for inference.
- [ ] Create `notebooks/4_human_likeness.ipynb` in two phases: **Phase A** — load held-out human trajectories, compute per-step action agreement rate for DT, RF, GAIL, and HBM Human policies; **Phase B** — compute Wasserstein-1 distance between N rollout state-action distributions for each algorithm and the human distribution; produce 2D scatter of behavioral fidelity vs survival rate combining both metrics.
- [ ] Archive `docs/planning.md` to `docs/archive/sprint_6_planning.md`.
- [ ] Archive `docs/sprint_6_research_findings.md` to `docs/archive/sprint_6_research_findings.md`.
- [ ] Create `docs/planning.md` for Sprint 7 using `docs/templates/planning_template.md`.

---

## Workflow Improvements for Sprint 7

Based on accumulated experience across six sprints, the following process changes should be adopted permanently.

- **Self-verification is mandatory.** After every code change, run the directly affected tests and notebook cells before marking a task done. A full Phase 7.1-style correctness audit should never be necessary if the agent verifies its own outputs in real time.

- **Notebook cell insertion via direct JSON only.** `edit_notebook_file` insert operations silently fail to persist — the tool returns success but the cell is absent on the next read. The canonical approach is a short Python terminal script manipulating the `.ipynb` JSON directly. Never attempt `edit_notebook_file` for structural notebook changes (insertion, deletion, cell type).

- **Cross-reference check before any `scripts/` function change.** Before modifying a function signature, hyperparameter, or return type in `scripts/`, grep all notebooks for usages. Confirm the change is consistent or explicitly update all call sites in the same commit. The `train_sklearn_tree` sync failure is the template for what to avoid.

- **`pytest tests/ -v` before every commit, not just at sprint end.** If a commit breaks a test, it should fail immediately — not surface during a later sprint review.

- **Sprint branch created in Phase 1 (planning), not at merge time.** Branch from `dev` when the planning doc is committed. This keeps the working tree clean, makes rollback trivial, and ensures all sprint work is isolated.

- **Acceptance criteria per planning task.** Every task in `docs/planning.md` should include a single measurable acceptance condition (e.g., "survival rate ≥ X%", "all 32 tests pass", "notebook runs end-to-end without warnings") so "done" is unambiguous and does not require interpretation.

- **`docs/spec.md` reviewed and updated at sprint start.** The spec should reflect actual scope before implementation begins, not only corrected at retrospective time. Any deferral or scope change decided during a sprint should be committed to spec.md in that same sprint.
