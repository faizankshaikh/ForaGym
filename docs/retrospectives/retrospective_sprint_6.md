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

- **Notebook 4 — Human-Likeness Behavioral Fidelity Analysis.** Scientific question: which algorithm best replicates human decision-making, independent of survival rate? Includes: DT (Human), RF (Human), GAIL (Human), and HBM (Human). Metric: action agreement rate on held-out human trajectories. Output: 2D scatter of behavioral fidelity vs survival rate.

- **Random Forest (Human Expert).** `train_sklearn_rf` already exists in `imitation_learning.py`. Needs a `RFHumanWrapper` and evaluation in notebook 2 and notebook 4.

- **Hierarchical Bayesian Model (HBM) policy.** Original author's implementation (https://github.com/SAEG64/fora02) uses PyMC with hierarchical logistic regression: group-level hyperpriors on intercept and slopes, per-subject random effects. As a ForaGym policy, inference uses the group-level posterior mean `P(forage | state) = sigmoid(α_group + β_group · features)`. Requires `pymc` as a new dependency. Scientifically significant — directly comparable to the original study's model.

- **UI/UX deferred indefinitely.** After reviewing the project trajectory, the notebook-based interface is the most useful artifact for researchers. A game UI is not a priority for the current research goals. `docs/spec.md` should be updated to reflect this decision.

- **Notebook 4 is the planned final sprint** until a new research direction is identified. After notebook 4, the project enters maintenance mode.

---

## Action Items for Next Sprint

- [ ] Resolve `edit_notebook_file` insert persistence issue: document root cause, establish a reliable cell-insertion workflow (e.g., always use direct JSON via terminal Python script, or identify the VS Code sync conflict).
- [ ] Update `docs/spec.md`: formally defer UI/UX, state that notebook 4 is the last planned sprint, add HBM and RF as new algorithm entries.
- [ ] Streamline notebook 1: replace final raw-reward cell with a survival rate evaluation using `evaluate_policy`. Add section-level markdown explaining the scientific question each section answers.
- [ ] Streamline notebook 2: add section-level markdown for sections that currently lack a clear scientific framing. Confirm all sections flow as a cohesive narrative.
- [ ] Redesign README: (a) add a visual header — screenshot or diagram of the game — above the fold; (b) split into two clear sections: **For Researchers** (environments, algorithms, results, citation) and **For Developers** (installation, requirements, project structure, contributing); (c) make the opening hook lead with the research question, not a product description.
- [ ] Add RF (Human Expert) to notebook 2: use existing `train_sklearn_rf`, create `RFHumanWrapper`, evaluate with `evaluate_policy`, add to Section 10 comparison table.
- [ ] Add GAIL (Human Expert) to notebook 2: train on `rollouts_human` via `train_gail_model`, evaluate, add to comparison table.
- [ ] Add `pymc` to `requirements.txt` and implement `HierarchicalBayesianPolicy` in `scripts/policies/`: fit group-level HBM on human demonstrations, use posterior mean for inference.
- [ ] Create `notebooks/4_human_likeness.ipynb`: load held-out human trajectories, compute action agreement rate for DT, RF, GAIL, and HBM Human policies, produce 2D fidelity vs survival scatter plot.
- [ ] Archive `docs/planning.md` to `docs/archive/sprint_6_planning.md`.
- [ ] Archive `docs/sprint_6_research_findings.md` to `docs/archive/sprint_6_research_findings.md`.
- [ ] Create `docs/planning.md` for Sprint 7 using `docs/templates/planning_template.md`.
