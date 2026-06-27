# Sprint 3: Examples Folder Refactor and Testing

**Goal**: Refactor and thoroughly test the contents of the `examples/` folder. Extract complex logic from notebooks into reusable Python scripts, ensure data reuse from the main `foragym/data` folder, and establish strict automated testing for all scripts and notebooks.

## Phase 1: Planning and Document Setup
- **Goal**: Scaffold Sprint 3 and define rigorous success criteria.
- **Tasks**:
  - [x] Create `sprint-3` branch.
  - [x] Create `docs/planning.md` using the 7-phase structure.
  - [x] Get user approval on the Sprint 3 planning document.
- **Success Criteria**: `docs/planning.md` is approved by the user, with no ambiguity in subsequent phases.

## Phase 2: Codebase Research & Audit
- **Goal**: Deep dive into the `examples/` folder to map out exactly what logic exists, what data is used, and how it should be refactored.
- **Tasks**:
  - [x] Audit `examples/trial1_foragymSimple.ipynb` and `examples/trial1_foragymWithThreat.ipynb`.
  - [x] Identify hardcoded data paths in the notebooks and map them to the canonical `foragym/data/` files.
  - [x] Identify complex logic (e.g., training loops, custom RL policies, plotting functions) that must be extracted into reusable Python scripts (e.g., in an `examples/scripts/` directory).
- **Success Criteria**: A comprehensive list of specific Python scripts to extract is generated and added as tasks to Phase 4. Clear data-mapping strategies are defined.

## Phase 3: Dependency Audit
- **Goal**: Ensure any dependencies required by the examples (e.g., `matplotlib`, `stable-baselines3`, `imitation`, `jupyter`) are properly documented and segregated, adhering to Sprint 1 learnings.
- **Tasks**:
  - [ ] Audit imports across all notebooks in the examples folder.
  - [ ] Update `requirements-dev.txt` (or create a specific `requirements-examples.txt`) to support running the notebooks without bloating the core package requirements.
  - [ ] Ensure manual curation without brittle version pinning (Sprint 1 Retro learning).
- **Success Criteria**: Dependencies are explicitly documented, manually curated, and the virtual environment can run all examples without `ModuleNotFoundError`.

## Phase 4: Script Extraction & Verification
- **Goal**: Extract heavy procedural logic into reusable Python scripts and write automated tests for them *simultaneously* to ensure tight feedback loops.
- **Tasks**:
  - [ ] Create `examples/scripts/value_iteration.py` for Dynamic Programming optimal policy calculation.
  - [ ] Create `examples/scripts/heuristics.py` to evaluate simple heuristic baselines (always wait, always forage, hail mary, random).
  - [ ] Create `examples/scripts/imitation_learning.py` for BC/GAIL and supervised learning models (Decision Trees).
  - [ ] Archive/Delete the unused `examples/trial1_foragymSimple.m` file.
  - [ ] Add `pytest` test cases for all newly extracted reusable scripts immediately upon extraction.
- **Success Criteria**: All heavy procedural logic is isolated in Python scripts and these scripts achieve > 90% test coverage.

## Phase 5: Notebook Refactoring & End-to-End Verification
- **Goal**: Clean up the notebooks to use the newly extracted scripts and ensure they run successfully top-to-bottom.
- **Tasks**:
  - [ ] Refactor notebooks to import and use the extracted reusable scripts, keeping the notebook cells clean and presentation-focused.
  - [ ] Update all data loading in the notebooks to use the canonical `foragym/data/` files, removing duplicate datasets.
  - [ ] Setup a mechanism (e.g., `nbmake` or custom script) to automatically test that the example notebooks execute end-to-end without crashing.
- **Success Criteria**: Notebooks consist primarily of markdown and high-level API calls, and automated tests verify that they execute from top to bottom without errors.

## Phase 6: Sprint Merge
- **Goal**: Merge Sprint 3 branch into `dev`.
- **Tasks**:
  - [ ] Ensure all code changes pass tests and docstring linting.
  - [ ] Support decimal "fix" branches (e.g., `sprint-3-phase-Y.1`) if immediate rework is needed before merging (Sprint 1 Retro learning).
  - [ ] Request final user review.
  - [ ] Merge `sprint-3` into `dev`.
- **Success Criteria**: Code is successfully merged into the `dev` branch.

## Phase 7: Retrospective
- **Goal**: Reflect on Sprint 3 and document learnings.
- **Tasks**:
  - [ ] Create `docs/retrospective_sprint_3.md`.
  - [ ] Archive Sprint 3 planning document to `docs/archive/`.
- **Success Criteria**: Retrospective document is completed and reviewed.
