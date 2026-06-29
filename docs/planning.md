# Sprint 6 Planning Document: Project Quality & Coherence

## Goal
Elevate the scientific rigour of evaluation, establish a coherent agent architecture, standardise all visual and written communication, and make the project immediately understandable to a new developer or researcher — without altering any environment logic.

## Strict Workflow Rules
Every Phase must rigidly follow this sequence:
1. **Branch**: Create `sprint-6-phase-Y` off the `sprint-6` branch.
2. **Execute**: Complete every task listed in the phase. No partial completions.
3. **Self-Check Gate**: The agent verifies *every* success criterion is met before declaring done.
4. **User-Check Gate**: The user explicitly approves the phase.
5. **Merge**: Merge the phase branch back into `sprint-6`.

*(Decimal fix branches, e.g., `sprint-6-phase-3.1`, are supported for reworks during review gates.)*

> **Critical Rule**: Vague tasks and easy success criteria produce shallow output. Every task below names a specific file and a specific, verifiable change. Every success criterion can be checked without subjective judgment.

---

## Phases & Tasks

---

### Phase 1: Planning and Document Setup
- **Goal**: Initialise Sprint 6 and update living documents to reflect new standards.
- **Tasks**:
  - [x] Create `sprint-6` branch off `dev` and `sprint-6-phase-1` branch off `sprint-6`.
  - [x] Create this `docs/planning.md` for Sprint 6.
  - [x] Update `docs/spec.md` to add the following four new sections:
    - **Evaluation Standards**: defines minimum episode count, required stability check, and approved output format for all policy evaluations.
    - **Agent Interface Standard**: defines the `predict(obs: dict) -> int` contract all agent policies must implement.
    - **Visualization Style Standard**: names the approved matplotlib style, color palette, and figure dimensions.
    - **Documentation Structure**: formalises the `docs/retrospectives/` subfolder and the required sections for each doc type (planning, retrospective).
- **Success Criteria**:
  - `docs/planning.md` exists and contains all Sprint 5 phases with atomic tasks and specific success criteria.
  - `docs/spec.md` contains all four new sections listed above, each with enough specificity that a new contributor could follow them without asking questions.

---

### Phase 2: Environment Setup / Dependency Audits
- **Goal**: Ensure the dependency configuration is clean before any new work begins.
- **Tasks**:
  - [x] Cross-check `requirements.txt` against `setup.py`. Confirm that `pytest` is **not** in `requirements.txt` (it was found there in the Sprint 4 Phase 5 review — verify it was removed).
  - [x] Confirm `requirements-dev.txt` contains all dev-only tools (`pytest`, `pytest-cov`, `nbconvert`).
  - [x] Confirm `gymnasium`, `numpy`, `pandas` are declared in `setup.py install_requires` and are not duplicated in `requirements.txt`.
- **Success Criteria**:
  - `requirements.txt` contains only runtime dependencies required by `agents/` scripts (e.g., `stable-baselines3`, `imitation`, `scikit-learn`, `seaborn`, `matplotlib`).
  - `grep "pytest" requirements.txt` returns zero matches.
  - No dependency appears in both `requirements.txt` and `setup.py install_requires` simultaneously.

---

### Phase 3: Research & Audit
- **Goal**: Before writing any code, produce a written findings document that drives all execution phases. This phase produces decisions and proposals — not implementations.
- **Tasks**:

  **3A — Evaluation Metric Research**
  - [x] Run `evaluate_always_wait` against `ForaGym-v0` five times with `num_episodes=1000` and record the five `mean_reward` values. Compute the range (max − min). Document the result in the findings file.
  - [x] Repeat with `num_episodes=5000`. Compare range to the 1000-episode run and document.
  - [x] Research and document in the findings file: (a) bootstrap confidence intervals as an alternative, (b) rolling-window convergence as an alternative, (c) median + IQR as a replacement for mean ± std. For each, note implementation complexity and interpretability for a researcher audience.
  - [x] Make a written **decision** in the findings file: which metric and episode strategy will be adopted for Sprint 6, and why. This decision must receive explicit user approval before Phase 4 begins.

  **3B — Agent Interface Audit**
  - [x] List every public function in `agents/heuristics.py`, `agents/value_iteration.py`, and `agents/imitation_learning.py` in the findings file. For each, note: (a) does it follow a `predict(obs) -> action` interface? (b) what does it actually return? (c) could it be called uniformly by a single evaluation loop?
  - [x] Identify the minimal interface that would allow `evaluate_policy` to work with a value-iteration policy, a BC model, and a heuristic policy interchangeably — without branching on policy type.
  - [x] Document the proposed interface in the findings file with a concrete Python signature including type hints.

  **3C — Visualization Style Audit**
  - [x] List every `plt.style`, colormap string, and `sns` palette currently used across `agents/visualization.py`. Record each function name and its current style choices in the findings file.
  - [x] Identify all inconsistencies (e.g., mixed `fivethirtyeight` + seaborn defaults, `Paired` vs `Set1` colormap, inconsistent figure sizes, missing axis labels or titles).
  - [x] Propose a unified style guide in the findings file: one matplotlib style, one categorical color palette with at least 6 named colors, standard figure sizes for single-axis / dual-axis / heatmap plots, and standard font sizes for axis labels and titles.

  **3D — Documentation & README Audit**
  - [x] Read every file in `docs/` (including `archive/`). Record in the findings file: which sections each document has, which are missing compared to a consistent template, and any inconsistent terminology across docs.
  - [x] Read `README.md` and list every question a new researcher would have that it does not answer (e.g., "what is a foraging task?", "what does an episode look like?", "what is the scientific motivation?").
  - [x] Propose a README outline in the findings file, with named sections and a one-sentence description of what each section must contain.

- **Success Criteria**:
  - `docs/sprint_5_research_findings.md` exists and contains all four audit sections (3A–3D), each with explicit written decisions or proposals.
  - The evaluation metric decision (3A) has received explicit user approval before Phase 4 begins.
  - No code has been changed in this phase.

---

### Phase 4: Evaluation Metric Overhaul
- **Goal**: Replace the brittle per-run evaluation with a stable, reproducible metric as decided in Phase 3.
- **Tasks**:
  - [x] Update `evaluate_policy` in `agents/heuristics.py` to implement the Phase 3 approved strategy. The implementation must:
    - Accept a `seed` parameter that seeds the environment's PRNG before evaluation begins, ensuring reproducibility.
    - Run episodes in batches and stop when results are stable (convergence criterion decided in Phase 3).
    - Return a result object (namedtuple or dataclass) containing at minimum: `mean_reward`, `std_reward`, `survival_rate`, `num_episodes_run`, `converged: bool`.
  - [x] Update all callers of `evaluate_policy` in `agents/heuristics.py` (`evaluate_always_wait`, `evaluate_always_forage`, `evaluate_hail_mary`, `evaluate_random`) to return the result object, not a bare tuple.
  - [x] Update `notebooks/2_threat_environment.ipynb` to unpack and print the new result object, displaying: mean reward, survival rate, number of episodes run, and whether convergence was reached.
  - [x] Update `tests/test_heuristics.py` to:
    - Unpack the result object correctly (fixing the known broken 2-tuple unpack).
    - Add a test asserting `result.survival_rate` is between 0.0 and 100.0 for all four heuristics on `ForaGym-v0`.
    - Add equivalent tests for `ForaGym-v1`.
    - Add a test asserting `result.converged` is of type `bool`.
  - [x] Add Google-style docstrings to all functions in `agents/heuristics.py`, including `evaluate_policy`, documenting the convergence logic and all fields of the return object.
  - [x] Add human survival rate calculation along with the decision trees at the last cell of data analysis notebook.
- **Success Criteria**:
  - Running `evaluate_always_wait` five times with the same `seed` produces identical `survival_rate` values across all five runs (deterministic output confirmed manually or by test).
  - `pytest tests/test_heuristics.py` passes with 0 failures.
  - The result object is printed in `2_threat_environment.ipynb` showing all required fields.
  - All functions in `agents/heuristics.py` have Google-style docstrings with Args and Returns sections.

---

### Phase 5: Agent Architecture
- **Goal**: Define and implement a common policy interface so all agents can be evaluated and compared uniformly — preparing a stable, typed foundation for the dashboard sprint.
- **Tasks**:
  - [x] Create `agents/base.py` containing a `Policy` Protocol class (using `typing.Protocol`) with a single required method: `predict(obs: dict) -> int`. Add Google-style docstrings to the Protocol and the method.
  - [x] Create `agents/policies.py` containing concrete, named policy wrappers that implement the `Policy` protocol:
    - `AlwaysWaitPolicy` — always returns 0.
    - `AlwaysForagePolicy` — always returns 1.
    - `HailMaryPolicy` — replicates the hail mary logic currently in `heuristics.py`, works for both v0 and v1 observation dicts.
    - `RandomPolicy` — takes `env` in `__init__`, calls `env.action_space.sample()` in `predict`.
    - `ValueIterationPolicy` — takes a pre-computed policy table and `env` in `__init__`, decodes `obs` to an encoded state in `predict`, and returns the optimal action.
    - Each class must have a `name: str` class attribute and a Google-style docstring.
  - [x] Refactor `evaluate_policy` in `agents/heuristics.py` to accept a `Policy` instance instead of a bare callable. Remove all internal `isinstance` checks or policy-type branching.
  - [x] Update `agents/__init__.py` to export: `Policy`, all five concrete policy classes, and `evaluate_policy`.
  - [x] Update `tests/test_heuristics.py` to instantiate policies via the new named classes, not lambdas.
  - [x] Update `notebooks/2_threat_environment.ipynb` to import and use the named policy classes from `agents`.
  - [x] Add Google-style docstrings to all classes and methods in `agents/policies.py` and `agents/base.py`.
- **Success Criteria**:
  - `from scripts import Policy, AlwaysWaitPolicy, ValueIterationPolicy, evaluate_policy` executes without error.
  - `isinstance(AlwaysWaitPolicy(), Policy)` returns `True` (Protocol structural check).
  - `pytest tests/test_evaluation.py` passes with 0 failures using the new policy class interface.
  - `grep "isinstance" scripts/evaluation.py` returns zero matches (no type-branching in the evaluation loop).
  - All public classes and methods in `scripts/policies/base.py` and `scripts/policies/` have Google-style docstrings.

---


---

### Phase 5.1: Codebase Restructuring (Rework)
- **Goal**: Clean up the `agents` directory by renaming it to `scripts`, splitting policies into individual files, and ensuring no dead files remain.
- **Tasks**:
  - [x] Rename `scripts/heuristics.py` to `scripts/evaluation.py`.
  - [x] Move `imitation_learning.py` and `value_iteration.py` to `scripts/policies/`.
  - [x] Update imports accordingly.
  - [x] Rename the `agents/` directory to `scripts/`.
  - [x] Create `scripts/policies/` and split all policies from `policies.py` into individual files (`always_wait.py`, `always_forage.py`, `hail_mary.py`, `random.py`, `value_iteration.py`, `base.py`).
  - [x] Create `scripts/policies/__init__.py` to export the policies.
  - [x] Ensure there are no useless files in the new `scripts/` folder.
  - [x] Update all import references across tests and notebooks from `agents` to `scripts` and `scripts.policies`.
  - [ ] Run all tests and make sure none fail.
  - [ ] Execute all notebooks to verify every cell runs without error.
- **Success Criteria**:
  - `agents/` folder no longer exists; `scripts/` exists instead.
  - `scripts/policies/` contains individual files for each policy.
  - `pytest tests/` runs with 0 failures.
  - All notebooks execute without errors.

### Phase 6: Visualization Standardisation
- **Goal**: Apply the unified style guide from Phase 3 to all plotting functions so every figure in every notebook shares a consistent visual language.
- **Tasks**:
  - [x] Create `scripts/style.py` containing:
    - `PALETTE: list[str]` — an ordered list of at least 6 hex color codes forming the project's canonical palette.
    - `FIGURE_SIZES: dict` — keys `"single"`, `"dual"`, `"heatmap"`, `"wide"` mapping to `(width, height)` tuples.
    - `FONT_SIZES: dict` — keys `"title"`, `"axis_label"`, `"tick"` mapping to integer point sizes.
    - `apply_style()` — calls `plt.style.use(...)` and sets `rcParams` for font sizes. To be called once at the top of any notebook or script that produces figures.
    - Google-style docstrings on all constants and the function.
  - [x] Refactor every function in `scripts/visualization.py` to:
    - Remove all inline `plt.style.use(...)` calls.
    - Replace all hardcoded colormap strings (`'Paired'`, `'Set1'`, etc.) with references to `PALETTE` from `scripts/style.py`.
    - Use `FIGURE_SIZES` for all `plt.figure(figsize=...)` and `plt.subplots(figsize=...)` calls.
    - Ensure every function sets an explicit title via `ax.set_title(...)` or `plt.title(...)`.
    - Add Google-style docstrings (with Args and Returns) to every function that does not already have one.
  - [x] Update `notebooks/DataAnalysis.ipynb` to call `apply_style()` in its first code cell and remove any remaining inline style overrides.
  - [x] Create `tests/test_visualization.py` with smoke tests for all public functions in `scripts/visualization.py`:
    - Use `matplotlib.use('Agg')` backend to suppress display.
    - Create a minimal synthetic `pd.DataFrame` matching the schema expected by each function.
    - Assert each function runs without raising an exception.
- **Success Criteria**:
  - `python -c "from scripts.style import apply_style, PALETTE, FIGURE_SIZES, FONT_SIZES; apply_style()"` executes without error.
  - `grep "plt.style.use" scripts/visualization.py` returns zero matches.
  - `grep -E "'Paired'|'Set1'|colormap=" scripts/visualization.py` returns zero matches.
  - `pytest tests/test_visualization.py` passes with 0 failures, with one test per public plotting function.
  - All public functions in `scripts/visualization.py` have Google-style docstrings with Args and Returns sections.

---



---

### Phase 6.1: Visualization Polish
- **Goal**: Elevate the visual quality of all plots to a premium, modern standard, abandoning the heavy 'fivethirtyeight' base in favor of a clean, minimalist custom style with direct data annotations.
- **Tasks**:
  - [x] Update `scripts/style.py` to remove `fivethirtyeight`. Implement a clean custom style by overriding `rcParams` (white background, faint horizontal grid lines, spine removal).
  - [x] Update `scripts/visualization.py` bar charts (`plot_days_left_frequency`, `plot_life_points_frequency`, `plot_days_and_life_points`, `plot_days_left_action`, `plot_life_points_action`) to use narrower bars (`width=0.6`), subtle edge colors, and non-alarming primary colors (teal/blue) from `PALETTE`.
  - [x] Add direct numerical data annotations (text labels) to the top of all bars in the frequency charts to improve readability.
  - [x] Update violin plots and heatmap to match the new minimalist aesthetic.
  - [x] Ensure all plotting functions call `sns.despine()` (or equivalent) to remove top and right bounding box lines.
  - [x] Run `pytest tests/test_visualization.py` and ensure 0 failures.
  - [x] Re-run `notebooks/3_data_analysis.ipynb` to regenerate all updated plots.
- **Success Criteria**:
  - `fivethirtyeight` does not appear anywhere in `scripts/style.py` or `scripts/visualization.py`.
  - Frequency bar charts render with text annotations on top of bars.
  - Notebook executes without errors and produces premium, despun, custom-styled plots.

---



---

### Phase 6.2: Typography Polish
- **Goal**: Elevate the text, phrasing, and typography in all plots to match the premium aesthetic.
- **Tasks**:
  - [x] Update `scripts/visualization.py` text styling:
    - Add comma formatting for thousands in bar labels (e.g., `2,100`).
    - Left-align all plot titles for a modern editorial look.
    - Rewrite dry titles (e.g., "Frequency of Days Left" -> "Distribution of Days Remaining").
    - Replace generic "Frequency" Y-axis labels with "Count".
    - Remove redundant X-axis labels.
    - Implement dual palette system (global ocean blue and LP health gradient).
    - Clean up snake_case labels in correlation heatmap and decision tree plots.
    - Capitalize legend labels ("Wait", "Forage").
  - [x] Re-run `pytest tests/test_visualization.py`.
  - [x] Re-run `notebooks/3_data_analysis.ipynb`.
- **Success Criteria**:
  - All plots have left-aligned, descriptive titles.
  - Data annotations use commas for numbers > 999.
  - No redundant axes labels.

### Phase 7: Documentation & Communication
- **Goal**: Make the project immediately understandable to a new researcher, standardise all written documents, and reorganise the docs folder.
- **Tasks**:

  **7A — Docs Folder Reorganisation**
  - [x] Create `docs/retrospectives/` directory.
  - [x] Move all files matching `docs/retrospective_sprint_*.md` into `docs/retrospectives/`.
  - [x] Update all internal links in `docs/archive/*.md` and `docs/spec.md` that reference retrospective files to use the new paths.
  - [x] Confirm `docs/` top-level contains only: `spec.md`, `planning.md`, `sprint_5_research_findings.md`, `archive/`, `retrospectives/`, and `templates/`. No loose retrospective files at the top level.

  **7B — Document Template Standardisation**
  - [x] Create `docs/templates/planning_template.md` containing the required section structure for all future sprint planning docs: Goal, Strict Workflow Rules, and per-phase blocks each containing Goal, Tasks (checkbox format), and Success Criteria.
  - [x] Create `docs/templates/retrospective_template.md` containing required sections: Goal, What Went Well (with specific examples, not platitudes), What Went Wrong (with root cause analysis, not just symptoms), Deferred Items (explicit backlog items with rationale), Action Items for Next Sprint (checkbox format, specific and verifiable — not attitudes like "be more careful").
  - [x] Review every file in `docs/archive/` and `docs/retrospectives/`. For each file missing a required section, add it as an empty stub with a `<!-- MISSING: added by Sprint 5 standardisation -->` marker, without removing any existing content.

  **7C — README Rewrite**
  - [x] Rewrite `README.md` to contain the following seven sections in order, each non-empty:
    1. **What is ForaGym?** — 2–3 sentences in plain English: what a foraging task is and why it is scientifically interesting (decision-making under uncertainty, survival tradeoffs).
    2. **The Environments** — Prose description of `ForaGym-v0` and `ForaGym-v1`. Must explain: what an agent is, what a "day" represents, what life points mean, and what the two actions (wait vs. forage) represent in plain language. No code.
    3. **A Sample Episode** — A short human-readable walkthrough of one complete `ForaGym-v0` episode (5 days). Shows day-by-day: current state, chosen action, outcome, and life point change. Written as narrative text, not code or pseudocode.
    4. **Setup and Installation** — Existing installation instructions, preserved.
    5. **Running Tests** — Existing test instructions, preserved.
    6. **Project Structure** — A markdown table listing each top-level directory (`foragym/`, `agents/`, `notebooks/`, `data/`, `docs/`, `tests/`) with a one-sentence description of its purpose.
    7. **Development Workflow** — Existing workflow description, preserved.
  - [x] `grep -E "TODO|placeholder|FIXME" README.md` must return zero matches.

  **7D — Human-Readable Gameplay Notebooks**
  - [x] Add a section titled **"Step-by-Step Episode Walkthrough"** to `notebooks/1_simple_environment.ipynb`, placed before any policy evaluation cells. This section must:
    - Reset the environment with a fixed seed.
    - Run one complete episode using `AlwaysForagePolicy`.
    - Print each step in human-readable format, e.g.: `"Day 4 | Life: 3/4 | Weather: Rainy | Field richness: 3/5 → Action: Forage → Outcome: Failed | Life: 1/4"`.
    - Print a final summary line indicating whether the agent survived or died, and on which day.
  - [x] Add an equivalent section to `notebooks/2_threat_environment.ipynb` using `ForaGym-v1`, printing per step: days left, life points, forest quality, threat probability, chosen environment side (left/right), consequence label, and resulting life points.

- **Success Criteria**:
  - `docs/` top-level contains exactly: `spec.md`, `planning.md`, `sprint_5_research_findings.md`, `archive/`, `retrospectives/`, `templates/`. Confirmed by `Get-ChildItem docs/ -Name`.
  - `docs/templates/planning_template.md` and `docs/templates/retrospective_template.md` both exist with all required sections.
  - `README.md` contains all 7 named section headings. Sections 1–3 contain zero code blocks.
  - `grep -E "TODO|placeholder|FIXME" README.md` returns zero matches.
  - Both notebooks contain a "Step-by-Step Episode Walkthrough" section that produces human-readable per-step output when executed.
  - All internal document links resolve to existing files (verified by checking each manually).

---

### Phase 7.1: Correctness Audit & Rework
- **Goal**: Identify and fix every discrepancy between what was planned in Phases 4–7 and what the low-cost agent actually implemented. No new features — only correctness and completeness of what was already specified.

- **Tasks**:

  **Task 1 — Codebase Onboarding**
  Read the following files in order before touching any code. This task is complete when the agent can answer: "what does each module do, and what are the known inconsistencies?"
  - [x] `docs/planning.md` — re-read all phases, noting every unchecked `[ ]` task and every success criterion that references a stale path (e.g., `agents/` instead of `scripts/`).
  - [x] `foragym/envs/foragym_simple.py` — record the exact observation dict keys emitted by `ForaGym-v0` (names and value ranges).
  - [x] `foragym/envs/foragym_with_threat.py` — record the exact observation dict keys emitted by `ForaGym-v1`.
  - [x] `scripts/evaluation.py` — read `EvaluationResult` fields and `evaluate_policy` logic in full. Note the `survival_rate` formula and whether it matches the environment reward semantics.
  - [x] `scripts/policies/value_iteration.py` — read `ValueIterationPolicy.predict` for both v0 and v1. Cross-check every `obs` key access against the observation dicts recorded above.
  - [x] `scripts/policies/imitation_learning.py` — note the `from stable_baselines3.common.evaluation import evaluate_policy` import and whether it shadows the project's own `evaluate_policy`.
  - [x] `scripts/policies/__init__.py` and `scripts/__init__.py` — confirm all exports are consistent and no stale `agents` references remain.
  - [x] `tests/test_evaluation.py`, `tests/test_visualization.py`, `tests/test_foragym.py`, `tests/test_value_iteration.py`, `tests/test_imitation_learning.py`, `tests/test_human_data_parser.py` — note any imports that still reference `agents`, and any assertions that contradict the actual implementation.
  - [x] `notebooks/1_simple_environment.ipynb` — scan all cells for import statements and observation-key references. Note cells that will fail.
  - [x] `notebooks/2_threat_environment.ipynb` — same as above.
  - [x] `notebooks/3_data_analysis.ipynb` — same as above.
  - [x] `README.md` — check the Project Structure table for stale `agents/` entry.

  **Task 2 — Reconcile Phase 5.1 Checkboxes**
  - [x] For each unchecked `[ ]` task in Phase 5.1, verify whether it is actually done in the repo. If done, mark it `[x]`. If not done, implement it. After this task every Phase 5.1 checkbox must be `[x]` and every success criterion must pass.

  **Task 3 — Fix Stale `agents` Import References**
  - [x] Search every file in `tests/`, `notebooks/`, and `scripts/` for any occurrence of `from agents import`, `import agents`, or `agents.` (module path). Replace each with the correct `scripts` equivalent.
  - [x] Verify `scripts/__init__.py` exports match what tests and notebooks actually import.

  **Task 4 — Fix `imitation_learning.py` Name Shadow**
  - [x] In `scripts/policies/imitation_learning.py`, alias the SB3 import: `from stable_baselines3.common.evaluation import evaluate_policy as sb3_evaluate_policy`. Update any internal usage of that symbol accordingly.

  **Task 5 — Fix `ValueIterationPolicy.predict` Observation Keys**
  - [x] Cross-check every `obs[...]` and `obs.get(...)` key in `ValueIterationPolicy.predict` for both v0 and v1 branches against the actual keys emitted by `foragym_simple.py` and `foragym_with_threat.py`. Correct any mismatched key names.

  **Task 6 — Fix README Project Structure Table**
  - [x] In `README.md`, update the Project Structure table row that still lists `agents/` to list `scripts/` with an accurate one-sentence description of its contents.

  **Task 7 — Update Stale Success Criteria in Prior Phases**
  - [x] In `docs/planning.md`, update every success criterion in Phases 5, 5.1, and 6 that references `agents/heuristics.py`, `agents/policies.py`, `agents/base.py`, `agents/visualization.py`, or `agents/style.py` to use the correct `scripts/` paths. Do not change any task descriptions or checkboxes — only the success criteria path strings.

  **Task 8 — Full Test Suite: Zero Failures**
  - [x] Run `pytest tests/` and fix every failing test. Fixes must be made in the source file that is wrong; do not weaken or skip tests to make them pass.
  - [x] After fixing, re-run `pytest tests/` and confirm the output shows `0 failed`.

  **Task 9 — Full Notebook Re-execution: Zero Errors**
  - [x] Execute `notebooks/1_simple_environment.ipynb` top-to-bottom. Fix any cell that raises an exception (broken imports, wrong observation keys, missing data).
  - [x] Execute `notebooks/2_threat_environment.ipynb` top-to-bottom. Fix any cell that raises an exception.
  - [x] Execute `notebooks/3_data_analysis.ipynb` top-to-bottom. Fix any cell that raises an exception.

- **Success Criteria**:
  - Every checkbox in Phase 5.1 is `[x]`. `agents/` directory does not exist anywhere in the repo.
  - `grep -r "from agents" tests/ notebooks/ scripts/` returns zero matches.
  - `grep -r "import agents" tests/ notebooks/ scripts/` returns zero matches.
  - `grep "from stable_baselines3.common.evaluation import evaluate_policy$" scripts/policies/imitation_learning.py` returns zero matches (it must be aliased).
  - `pytest tests/` passes with 0 failures and 0 errors.
  - All three notebooks execute top-to-bottom without raising any exception.
  - `README.md` Project Structure table contains `scripts/` and does not contain `agents/`.
  - Every success criterion in Phases 5, 5.1, and 6 of this document references `scripts/`, not `agents/`.

---

### Phase 7.2: Notebook Restoration & Scientific Depth
- **Goal**: Restore the full scientific arc of the threat environment notebook to its original depth, elevate notebook 3 to publication-quality with full narrative, fix remaining evaluation correctness issues, and make the README immediately engaging. No environment logic changes.

- **Tasks**:

  **Task 0 — Policy Correctness Audit**
  - [x] For each policy in `scripts/policies/`, verify correctness by reading the implementation against the environment spec and the original notebook logic:
    - `AlwaysWaitPolicy`: confirm always returns 0.
    - `AlwaysForagePolicy`: confirm always returns 1.
    - `HailMaryPolicy`: confirm threshold logic matches the original (`life_points == 1` triggers forage for both v0 and v1 obs keys).
    - `RandomPolicy`: confirm `env.action_space.sample()` is called in `predict`, not at `__init__`.
    - `ValueIterationPolicy` (v0): run `solve_value_iteration_v0`, call `predict` on a hand-crafted obs dict with known field_state and weather_type values, verify the returned action matches `np.argmax(policy[encode(d, l, f, w)][:2])`.
    - `ValueIterationPolicy` (v1): run `solve_value_iteration_v1`, call `predict` on a hand-crafted obs dict, verify the returned action is consistent with the per-forest policy table.
    - `train_bc_model` / `train_gail_model`: confirm the wrapped env observation and action spaces match what BC/GAIL expect; confirm the function signatures accept a `venv` (vectorised env), not a raw gym env.
  - [x] Document any discrepancy found as a comment in the relevant file, then fix it before proceeding to Task 3.

  **Task 1 — Fix Evaluation Reproducibility**
  - [x] In `scripts/evaluation.py`, fix `evaluate_policy` so that every episode reset uses a deterministic seed. Seed episode `i` with `seed + i` so that repeated calls with the same `seed` produce identical results across all episodes, not just episode 1.
  - [x] Update the docstring to document the new seeding contract.

  **Task 2 — Fix `ValueIterationPolicy` v1 Policy Table Shape**
  - [x] In `scripts/policies/value_iteration.py`, change `solve_value_iteration_v1` to allocate `optimal_policy` with shape `[num_internal_states, nA+1]` (i.e., `num_days * num_life_points`) instead of the current `[num_states, nA+1]` (which is `num_forests` times too large).
  - [x] Update `ValueIterationPolicy.predict` for the v1 branch to index into the correctly-shaped table.
  - [x] Update the regression assertions in `tests/test_value_iteration.py` to match the new shape.
  - [x] Run `pytest tests/test_value_iteration.py` and confirm 0 failures.

  **Task 3 — Restore `notebooks/2_threat_environment.ipynb`**

  - [x] All 10 sections implemented and executed cleanly (Sections 1–9 original spec + Section 9 DT Human added, comparison table is Section 10).
  - [x] `HailMaryPolicy` threshold updated from LP==1 to LP<=3 (15.1% survival vs 10.2%).
  - [x] All 9 algorithms evaluated with rolling-window `evaluate_policy` (consistent method).
  - [x] BC/GAIL training fully silent (`imit_logger.configure(format_strs=[])`).
  - [x] `DT (Human Expert)` section added using `train_sklearn_tree` — 18.9% survival, outperforms BC Human (17.0%).

  **Task 4 — Rewrite `notebooks/3_data_analysis.ipynb`**

  - [x] All narrative markdown cells added throughout notebook.
  - [x] `scripts/visualization.py` fully redesigned — data journalism style: bold takeaway titles, gray subtitles, % labels, 100% stacked action bars, box+mean-diamond replacing violins, 2D heatmap replacing broken-axis chart, lower-triangle correlation heatmap, consistent Wait/Forage colour identity (blue/orange).

  **Task 5 — Improve `README.md`**
  - [x] All three sections rewritten with vivid, concrete language.

  **Task 6 — Full Verification**
  - [x] `pytest tests/` — 32 passed, 0 failures.
  - [x] `notebooks/2_threat_environment.ipynb` — all 21 cells executed cleanly (kernel restart + full rerun).
  - [x] `notebooks/3_data_analysis.ipynb` — all 14 code cells executed cleanly (kernel restart + full rerun).

- **Success Criteria**: ✅ All met.

- **Deferred to next sprint** (discussed but out of scope for Phase 7.2):
  - GAIL (Human Expert) section in `notebooks/2_threat_environment.ipynb` — train GAIL on human demonstrations, add to comparison table alongside BC Human and DT Human.
  - Notebook 4: Human-likeness behavioral fidelity analysis — held-out action agreement rate (DT vs BC Human vs human ground truth), 2D survival vs fidelity comparison.

---

### Phase 8: Sprint Merge
- **Goal**: Merge `sprint-6` into `dev` after all phases pass both review gates.
- **Tasks**:
  - [ ] Run `pytest` and confirm 0 failures across all test files.
  - [ ] Confirm `grep "plt.style.use" scripts/visualization.py` returns zero matches.
  - [ ] Confirm `grep "pytest" requirements.txt` returns zero matches.
  - [ ] Confirm `docs/` top-level structure matches Phase 7A success criteria exactly.
  - [ ] Merge `sprint-6` into `dev`.
- **Success Criteria**: Fast-forward merge into `dev` succeeds with a clean `pytest` run showing 0 failures.

---

---

### Next Sprint Backlog (deferred from Sprint 6)

Items discussed and explicitly deferred — pick up in Sprint 7 planning:

- **GAIL (Human Expert) in notebook 2**: Add a Section 10 training GAIL on human demonstrations (`rollouts_human`) using `train_gail_model`. Evaluate survival rate and add to the Section 11 comparison table alongside BC (Human) and DT (Human).

- **Notebook 4 — Human-Likeness Analysis**: Create `notebooks/4_human_likeness.ipynb`. The scientific question: *which algorithm best replicates human decision-making, independent of survival rate?* Metric: **action agreement rate** on a held-out split of human trajectories (fraction of timesteps where the policy's predicted action matches the actual human action). Compare DT (Human) vs BC (Human) on this metric. Produce a 2D scatter: behavioral fidelity (x) vs survival rate (y) for all algorithms.

---

### Phase 9: Retrospective
- **Goal**: Reflect on Sprint 6 using the new retrospective template created in Phase 7.
- **Tasks**:
  - [ ] Create `docs/retrospectives/retrospective_sprint_6.md` using `docs/templates/retrospective_template.md` as the base. All sections must be filled — no stubs or `<!-- TODO -->` markers.
  - [ ] Archive this `docs/planning.md` to `docs/archive/sprint_6_planning.md`.
  - [ ] Archive `docs/sprint_6_research_findings.md` to `docs/archive/sprint_6_research_findings.md`.
- **Success Criteria**: `docs/retrospectives/retrospective_sprint_6.md` exists, follows the template structure, and contains no empty sections.
