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
- **Goal**: Establish an automated testing strategy.
- **Tasks**:
  - [x] Integrate `pytest` into the development environment.
  - [x] Write tests verifying core transition logic and Gymnasium API compliance.
- **Success Criteria**: Running `pytest` validates the core environment features successfully.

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
