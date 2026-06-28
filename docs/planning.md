# Sprint 5 Planning Document: Completion Sprint

## Goal
Close every concrete implementation gap that was explicitly deferred or incompletely finished across Sprints 1–4. This sprint contains zero new features. Every task below maps directly to a specific file, function, or test that was previously identified as a deficiency. The sprint ends when all of those deficiencies are resolved and verified.

## Strict Workflow Rules
1. Every phase is executed on a dedicated branch (e.g., `sprint-5-phase-1`). Decimal fix branches (e.g., `sprint-5-phase-3.1`) are used for rework before a phase is merged.
2. Every phase must pass a **Self-Check Gate** (agent verifies each success criterion point-by-point) before triggering the **User-Check Gate**.
3. No phase may be merged until both gates are cleared and the user has given explicit written approval.
4. If a task reveals unexpected scope, the work stops, the blocker is documented inline, and the phase is re-scoped before continuing.

---

## Pre-Sprint Audit: Exact Gaps Found Per File

The following deficiencies were found by reading every source file against the retrospective notes from Sprints 1–4. Each one maps to at least one planned-but-missed item from an earlier sprint document.

### README.md
- Still references the deleted `examples/` directory and `ExampleForagym.ipynb` as the starting point. (Sprint 4 deleted `examples/`; Sprint 3 renamed the notebooks; neither sprint updated the README.)
- The `agents/` package is never mentioned.
- The top-level `data/` directory and its `.gitignore` constraints are not described.

### foragym/data/README.md
- Lists `data.npz` and `data_preproc.npz` as residing in `foragym/data/`. Sprint 4 moved them to the top-level `data/` folder. The README was never updated.

### setup.py
- Missing `description`, `author`, `url`, and `python_requires` fields. Sprint 1 established that this file is part of the production-ready packaging contract.

### agents/heuristics.py
- `evaluate_policy()` has an informal comment block instead of a Google-style docstring.
- `evaluate_always_wait()`, `evaluate_always_forage()`, `evaluate_hail_mary()`, and `evaluate_random()` have no docstrings at all. Sprint 1 established Google-style docstrings as the project standard; Sprint 4 explicitly called out missing docstrings in `visualization.py` as a violation.

### agents/human_data_parser.py
- `extract_human_data()` has a one-line comment docstring with no `Args` or `Returns` section.

### agents/imitation_learning.py
- `train_sklearn_rf()` applies max-scaling to the test split independently of the train split. The `max_val` for each feature is computed from `X_test[:, i]` after the split, meaning test statistics contaminate the normalization — a data leakage bug that was introduced during Sprint 3 extraction and never caught.

### agents/visualization.py (11 warnings currently in pytest output)
- Every plot function calls `plt.show()` unconditionally. When tests run with the Agg backend, this produces a `UserWarning: FigureCanvasAgg is non-interactive` warning for each of the 9 plot functions. These 9 warnings originate from project-controlled source code and must be eliminated.
- `plot_correlation_heatmap()` calls `set_axis(..., copy=False)` twice. This triggers `Pandas4Warning: The copy keyword is deprecated` twice. These 2 warnings also originate from project source and must be eliminated.

### tests/test_value_iteration.py (8 warnings currently in pytest output)
- `env.NUM_STATES` and `env.NUM_ACTIONS` are accessed directly on the wrapped environment. Gymnasium has deprecated this pattern and will raise a `DeprecationWarning` on every use. The same applies to `env.num_forests`, `env.num_days`, `env.num_life_points`, `env.nS`, and `env.nA` in the v1 test. None of these have been updated to `env.unwrapped.*`. Sprint 4 retrospective explicitly called out this debt.

### tests/test_foragym.py — four deferred tests from Sprint 2 Phase 5.1
Sprint 2 explicitly listed these four items and marked them as deferred:
1. **Death condition for `ForaGym_with_threat`**: `test_death_condition` only tests the simple environment. There is no test that forces `life_points_left=1`, calls `step(0)` (wait), and asserts `terminated=True, reward=−1.0` on the threat environment.
2. **Post-termination step guard**: `foragym_with_threat.py` contains a guard at the top of `step()` that early-returns when `days_left <= 0`. That guard references `self.reward`, which is **not initialized in `__init__` or `_init_episode()`**. Calling `step()` on a freshly constructed (never-stepped) environment whose `days_left` was manually set to 0 would raise `AttributeError`. There is no test exercising this guard, and the latent initialization bug has never been fixed.
3. **`items_with_threat.csv` schema test**: No test verifies that the CSV loaded by `ForaGym_with_threat` has the expected six columns, the correct number of forest types, and that quality and threat probability values fall within `[0, 1]`.
4. **`test_deterministic_reset` forest type check**: The existing `test_deterministic_reset` resets the threat environment twice with the same seed and checks `days_left`, `life_points_left`, and the `environment` observation array. It does not verify that `env.forest_type` is identical after both resets, which was the specific requirement called out in Sprint 2.

### tests/test_heuristics.py
- Both tests only assert `isinstance(mean, float)`. There are no assertions on value ranges, survival rate bounds (`0 ≤ survival_rate ≤ 100`), or relative behavior (e.g., always-wait must have a non-positive mean reward). The Sprint 2 retrospective identified underspecified success criteria as a root cause of test quality failures.

### tests/test_human_data_parser.py
- Only the empty-directory edge case is tested. There is no test that loads actual data from `data/raw_human/` to verify that the parser produces arrays with the correct shape, dtype, and value constraints when real CSV files are present.

### pytest.ini
- No `filterwarnings` section. The `DeprecationWarning: The environment foragym/ForaGym-v0 is out of date` warning from `gymnasium.envs.registration` appears on every test run that uses ForaGym-v0. This warning is expected and cannot be eliminated from our side, so it must be explicitly suppressed in pytest configuration to keep the output clean.

---

## Phases & Tasks

### Phase 1: Planning and Document Setup
- **Goal**: Initialize the sprint, get the planning document approved, and verify the audit baseline.
- **Tasks**:
  - [x] Create `sprint-5` branch and `sprint-5-phase-1` branch.
  - [x] Create this `docs/planning.md` document and get user sign-off.
- **Success Criteria**:
  - This planning document is reviewed line-by-line and approved by the user before any code work begins.

---

### Phase 2: Documentation and Packaging Hygiene
- **Goal**: Bring `README.md`, `foragym/data/README.md`, and `setup.py` into agreement with the current repository structure. No code logic changes in this phase.
- **Tasks**:
  - [x] **README.md — remove obsolete references**: Delete every mention of the `examples/` directory and `ExampleForagym.ipynb`. Update the Usage section to reference the three current notebooks: `1_simple_environment.ipynb`, `2_threat_environment.ipynb`, and `DataAnalysis.ipynb` (the latter marked as requiring private data).
  - [x] **README.md — add missing components**: Add a description of the `agents/` package and its four modules. Add a description of the top-level `data/` directory, noting that `raw_human/` and `DATA.zip` are git-ignored.
  - [x] **foragym/data/README.md — fix inaccurate paths**: Update the entry for `data.npz` and `data_preproc.npz` to state that those files live in the top-level `data/` folder, not in `foragym/data/`.
  - [x] **setup.py — add minimal metadata**: Add `description`, `author`, `url`, and `python_requires=">=3.13"` to the `setup()` call.
- **Success Criteria**:
  - `README.md` contains no references to `examples/`, `ExampleForagym.ipynb`, `trial1_foragymSimple.ipynb`, or `trial1_foragymWithThreat.ipynb`. Verified by a `grep -r "examples/" README.md` returning zero matches.
  - `foragym/data/README.md` accurately describes only the files that actually exist in that directory (`items_with_threat.csv`). The two `.npz` files are described with their correct top-level `data/` location.
  - `setup.py` contains non-empty values for `description`, `author`, `url`, and `python_requires`. Verified by reading the file.
  - `pytest` still reports 28 passing tests with no new failures introduced.

---

### Phase 3: Test Gap Completion
- **Goal**: Add the six specific tests that were explicitly deferred or identified as missing, and configure pytest to suppress known external warnings cleanly.
- **Tasks**:
  - [ ] **`pytest.ini` — add `filterwarnings`**: Add a `filterwarnings = ignore::DeprecationWarning:gymnasium` entry to suppress the `foragym/ForaGym-v0 is out of date` warning from `gymnasium.envs.registration`. This warning is external, expected, and not actionable from our side.
  - [ ] **`tests/test_foragym.py` — death condition for threat env**: Add `test_death_condition_threat_env`. Reset the threat environment, then directly set `threat_env.life_points_left = 1`. Call `step(0)` (wait subtracts 1 LP). Assert `terminated is True` and `reward == -1.0`.
  - [ ] **`foragym/envs/foragym_with_threat.py` — fix `self.reward` initialization bug**: In `_init_episode()`, add `self.reward = 0` so that `self.reward` is always defined before `step()` is first called. Without this fix, the post-termination guard in `step()` will raise `AttributeError` on a freshly constructed environment whose `days_left` has been manually set to 0.
  - [ ] **`tests/test_foragym.py` — post-termination step guard**: Add `test_post_termination_step_guard_threat_env`. After the bug fix above is in place: construct a fresh threat environment, set `threat_env.days_left = 0` (without calling `reset()`), and call `step(0)`. Assert that the return value is a 5-tuple, `terminated is True`, and no exception is raised.
  - [ ] **`tests/test_foragym.py` — CSV schema test**: Add `test_items_csv_schema`. Load `items_with_threat.csv` using `importlib.resources` (the same path used by the environment itself). Assert that the DataFrame has exactly the six expected columns: `forest_type`, `forest_quality_left`, `threat_encounter_left`, `nutritional_quality_left`, `forest_quality_right`, `threat_encounter_right`, `nutritional_quality_right`. Assert that the row count equals `threat_env.num_forests`. Assert that all `forest_quality_*` and `threat_encounter_*` values are in the closed interval `[0, 1]`.
  - [ ] **`tests/test_foragym.py` — deterministic reset forest type**: Extend `test_deterministic_reset` to also assert that `threat_env.forest_type` is identical after two resets with the same seed.
  - [ ] **`tests/test_heuristics.py` — value assertions**: In both `test_heuristics_v0` and `test_heuristics_v1`, run each heuristic for at least 200 episodes and add: (a) `0.0 <= surv <= 100.0` for every heuristic's survival rate; (b) `-1.0 <= mean <= 0.0` for every mean reward; (c) `std >= 0.0`.
  - [ ] **`tests/test_human_data_parser.py` — real-data loading test**: Add `test_load_and_preprocess_real_data`. The test is marked with `pytest.mark.skipif(not os.path.isdir("data/raw_human"), reason="Private data not available")`. When the directory exists: call `load_and_preprocess_human_data("data/raw_human")` and assert `X.shape[1] == 6`, `X_OP.shape[1] == 1`, `y.ndim == 1`, `len(np.unique(y)) <= 2`, and all y values are in `{0, 1}`.
- **Success Criteria**:
  - `pytest -q` reports **at least 35 passing tests** (28 existing + the 6 new tests listed above, with the deterministic reset extension counted as a modification not a new test case).
  - Zero test failures.
  - The `DeprecationWarning: WARN: The environment foragym/ForaGym-v0 is out of date` warning no longer appears in `pytest -q` output. Verified by running `pytest -q` and confirming the line is absent.
  - `test_post_termination_step_guard_threat_env` passes without any `AttributeError`.
  - `test_items_csv_schema` verifies all seven column names and the row-count assertion holds.

---

### Phase 4: Code Quality and Docstring Completion
- **Goal**: Eliminate all warnings that originate from project-controlled source files, add the missing Google-style docstrings, and fix the data leakage bug in `train_sklearn_rf`. No new behavior is introduced.
- **Tasks**:
  - [ ] **`agents/visualization.py` — remove unconditional `plt.show()` calls**: Replace every bare `plt.show()` call with the pattern `if save_path: plt.savefig(save_path); plt.close()`. Remove `plt.show()` entirely from the module. The caller is responsible for display. This eliminates 9 `FigureCanvasAgg is non-interactive` warnings from project source.
  - [ ] **`agents/visualization.py` — fix deprecated `copy=False`**: In `plot_correlation_heatmap()`, replace both `set_axis(..., copy=False)` calls with `set_axis(...)` (drop the `copy` keyword). This eliminates 2 `Pandas4Warning` entries from project source.
  - [ ] **`tests/test_visualization.py` — align with `plt.show()` removal**: Verify that the 9 existing visualization tests still pass after the above change. The tests already save to `tmp_path` and assert file existence, so no logic changes are expected. If any test relied on `plt.show()` side effects, fix it.
  - [ ] **`tests/test_value_iteration.py` — fix Gymnasium deprecation warnings**: Replace `env.NUM_STATES` → `env.unwrapped.NUM_STATES`, `env.NUM_ACTIONS` → `env.unwrapped.NUM_ACTIONS`, `env.num_forests` → `env.unwrapped.num_forests`, `env.num_days` → `env.unwrapped.num_days`, `env.num_life_points` → `env.unwrapped.num_life_points`, `env.nS` → `env.unwrapped.nS`, `env.nA` → `env.unwrapped.nA`. This eliminates 8 `DeprecationWarning` entries from the test suite.
  - [ ] **`agents/heuristics.py` — add Google-style docstrings**: Add a proper Google-style docstring (with `Args:` and `Returns:` sections) to `evaluate_policy()`, `evaluate_always_wait()`, `evaluate_always_forage()`, `evaluate_hail_mary()`, and `evaluate_random()`.
  - [ ] **`agents/human_data_parser.py` — fix `extract_human_data` docstring**: Replace the one-line comment with a Google-style docstring that includes `Args:` (`zip_path`, `extract_dir`) and `Returns:` (None, with a note on side effects).
  - [ ] **`agents/imitation_learning.py` — fix `train_sklearn_rf` data leakage**: After the train/test split, compute `max_val` for each feature only from `X_train`. Apply that same `max_val` to normalize the corresponding column in `X_test`. A feature with `max_val == 0` from the training set must leave both columns unchanged.
- **Success Criteria**:
  - `pytest -q` output contains **zero warnings that cite a file under `foragym/`, `agents/`, or `tests/`** as the source. The only remaining warnings are from third-party libraries (`imitation`, `seaborn`, `gymnasium.envs.registration` if not filtered, etc.).
  - Specifically: the lines `agents/visualization.py:27: UserWarning: FigureCanvasAgg is non-interactive` and `agents/visualization.py:186: Pandas4Warning: The copy keyword is deprecated` are absent from `pytest -q` output.
  - All 8 lines of the form `tests/test_value_iteration.py::... UserWarning: WARN: env.<attr> to get variables from other wrappers is deprecated` are absent from `pytest -q` output.
  - Every public function (name does not start with `_`) in `agents/heuristics.py`, `agents/human_data_parser.py` has a docstring containing at least an `Args:` section. Verified by reading each function.
  - `train_sklearn_rf` normalizes `X_test` using the `max_val` computed from `X_train`. Verified by reading the function and confirming the test split scaling loop only uses `X_train` statistics.
  - Full test suite still reports the same or greater number of passing tests as at the end of Phase 3 with zero failures.

---

### Phase 5: Notebook Execution Verification
- **Goal**: Execute all three main notebooks end-to-end from the repository root and fix any cell that fails. A notebook that requires private data (`DataAnalysis.ipynb`) must be fixed to handle the missing-data case gracefully rather than crashing.
- **Tasks**:
  - [ ] **`notebooks/1_simple_environment.ipynb`**: Run `jupyter nbconvert --to notebook --execute notebooks/1_simple_environment.ipynb --output notebooks/1_simple_environment.ipynb` from the repository root. Fix every cell that raises an exception.
  - [ ] **`notebooks/2_threat_environment.ipynb`**: Run the same command for `2_threat_environment.ipynb`. Fix every failing cell.
  - [ ] **`notebooks/DataAnalysis.ipynb`**: Run the same command. If the notebook fails because `data/raw_human/` is absent, add a guard cell at the top of the data-loading section that checks for the directory and skips the analysis with a printed message if it is not present. The notebook must execute to completion either way.
  - [ ] Verify that each notebook's executed output cells are readable and consistent (no raw numpy array dumps in comparison tables, no uncaught Python tracebacks visible in output cells).
- **Success Criteria**:
  - `jupyter nbconvert --to notebook --execute notebooks/1_simple_environment.ipynb` exits with code 0. Verified by running the command and checking `$LASTEXITCODE`.
  - `jupyter nbconvert --to notebook --execute notebooks/2_threat_environment.ipynb` exits with code 0.
  - `jupyter nbconvert --to notebook --execute notebooks/DataAnalysis.ipynb` exits with code 0, whether or not `data/raw_human/` is present.
  - `pytest -q` still reports the same number of passing tests after the notebook changes with zero failures.

---

### Phase 6: Sprint Merge
- **Goal**: Merge Sprint 5 into `dev`.
- **Tasks**:
  - [ ] Run `pytest -q` one final time and confirm: total passing tests ≥ 35, total warnings from project source = 0.
  - [ ] Request final user review with the test output as evidence.
  - [ ] Merge `sprint-5` into `dev`.
- **Success Criteria**:
  - Final `pytest -q` output is attached to the review and shows ≥ 35 tests passing, 0 failures, and 0 warnings from project-owned files.
  - User has given explicit written approval.

---

### Phase 7: Retrospective
- **Goal**: Document learnings and archive this planning document.
- **Tasks**:
  - [ ] Create `docs/retrospective_sprint_5.md`.
  - [ ] Archive this document to `docs/archive/sprint_5_planning.md`.
- **Success Criteria**:
  - Retrospective document is created and reviewed.

---

## Out of Scope for This Sprint
The following items appeared in earlier retrospectives but are explicitly deferred to Sprint 6 because they represent new capability rather than completion of existing commitments:
- UI/UX dashboard (Streamlit, Dash, or Next.js).
- CI/CD automation (GitHub Actions or tox).
- Algorithmic improvements to `value_iteration.py` (noted in Sprint 3 future debt).
- Base-class or unified interface abstraction for agents (noted in Sprint 3 future debt).
