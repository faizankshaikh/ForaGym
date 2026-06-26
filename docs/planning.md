# Sprint 2: Code Refactoring

**Goal**: Refactor the legacy environment implementations to be robust, clean, and fully compliant with modern Gymnasium APIs based on a systematic audit.

## Phase 1: Planning and Document Setup
- **Goal**: Establish the scope and phases for Sprint 2.
- **Tasks**:
  - [x] Run `grep` to catch legacy `import gym` usages. *(Findings: Legacy imports found in notebooks)*.
  - [x] Update `docs/spec.md` with docstring standards (Google Style) and UI/UX targets.
  - [x] Create this `docs/planning.md` document for Sprint 2 based on the 7-phase structure.
- **Success Criteria**: Sprint 2 structure is defined and approved by the product owner.

## Phase 2: Codebase Research & Audit
- **Goal**: Systematically audit the codebase to uncover API non-compliance, duplication, and hardcoded dependencies.
- **Tasks**:
  - [x] Audit `foragym_simple.py` and `foragym_with_threat.py` against Gymnasium v0.26+ API.
  - [x] Map out code duplication and performance bottlenecks in transition matrix generation.
  - [x] Identify hardcoded paths (e.g., CSV loads) and dependency issues.
- **Findings**:
  - `step()` in `foragym_simple.py` returns 4 values instead of 5 (`truncated` missing). `reset()` returns 1 value instead of `(obs, info)`.
  - `_get_transition_matrix()` in `foragym_with_threat.py` calls `pandas.DataFrame.loc` inside a deeply nested loop, creating a massive bottleneck.
  - Hardcoded path `foragym/data/items_with_threat.csv` prevents running the env outside the repo root.
- **Success Criteria**: Atomic tasks added to Phase 4.

## Phase 3: Dependency Audit
- **Goal**: Ensure the virtual environment configuration is minimal and robust.
- **Tasks**:
  - [x] Review `requirements.txt` against `setup.py` to ensure parity.
- **Success Criteria**: Dependencies are verified and manually curated.

## Phase 4: Refactoring Execution
- **Goal**: Execute atomic tasks derived from the Phase 2 research findings.
- **Tasks**:
  - [x] **API Compliance**: Update `foragym_simple.py` `step()` to return `(obs, reward, terminated, truncated, info)` and `reset()` to return `(obs, info)` with the correct signature.
  - [x] **Performance**: Refactor `foragym_with_threat.py` `_get_transition_matrix()` to extract forest data into a local dictionary before the loops.
  - [x] **Portability**: Replace hardcoded `self.items_path = "foragym/data/items_with_threat.csv"` with `pathlib` relative to `__file__`.
  - [x] **Docstrings**: Add Google-style docstrings to `encode()` and `decode()` in both files.
  - [x] **Notebooks**: Update `examples/*.ipynb` to `import gymnasium as gym`.
- **Success Criteria**: All atomic tasks are completed and code runs without deprecation warnings.

## Phase 5: Testing Setup
- **Goal**: Establish a comprehensive automated testing strategy covering core features.
- **Tasks**:
  - [ ] Add `pytest` to `requirements-dev.txt` and document usage in `README.md`.
  - [ ] Add `pytest.ini` with `testpaths = tests`.
  - [ ] Create `tests/conftest.py` with env fixtures for both environments.
  - [ ] Test: `reset()` returns correct observation keys and types (both envs).
  - [ ] Test: `step()` returns 5-tuple with correct types (both envs).
  - [ ] Test: Wait action decrements `days_left` AND `life_points` by 1.
  - [ ] Test: reward is -1.0 when `life_points` reaches 0.
  - [ ] Test: `terminated=True` when `life_points` reaches 0.
  - [ ] Test: `terminated=True` when `days_left` reaches 0.
  - [ ] Test: `encode`/`decode` round-trip is lossless for both envs.
  - [ ] Test: transition matrix probabilities sum to ≤ 1 per state-action pair.
  - [ ] Test: `ForaGym_with_threat` consequence logic for at least forage success/failure/threat cases.
- **Success Criteria**: A `pytest` run covers: API contract compliance, reward correctness on death and survival, termination conditions, transition probability validity, and `encode`/`decode` round-trip integrity for both environments.

## Phase 6: Sprint Merge
- **Goal**: Merge Sprint 2 branch into `dev`.
- **Tasks**:
  - [ ] Ensure all code changes pass tests and docstring linting.
  - [ ] Merge `sprint-2` into `dev`.
- **Success Criteria**: Code is successfully merged into the `dev` branch.

## Phase 7: Retrospective
- **Goal**: Reflect on Sprint 2 and document learnings.
- **Tasks**:
  - [ ] Create `docs/retrospective_sprint_2.md`.
  - [ ] Archive Sprint 2 planning document to `docs/archive/`.
- **Success Criteria**: Retrospective document is completed and reviewed.
