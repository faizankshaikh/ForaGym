# Sprint 3: Examples Refactoring & Testing

## Workflow Rules (Sprint 3 & Beyond)
- **Review Gates**: Every phase requires a self-check against Success Criteria AND an explicit user review. Do NOT merge a phase branch until both are complete.
- **Dependencies**: Examples are part of the core pipeline. Maintain a **single** `requirements.txt` file (no separate `requirements-examples.txt`).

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
- **Goal**: Ensure the dependencies required by the example notebooks and new scripts are properly captured without brittle version pinning.
- **Tasks**:
  - [ ] Audit imports across all notebooks and newly planned scripts in the `examples/` folder (e.g., `stable-baselines3`, `imitation`, `shap`, `sklearn`).
  - [ ] Add the identified dependencies to the single top-level `requirements.txt` file (or `requirements-dev.txt` if currently unified there), ensuring examples remain part of the core pipeline.
  - [ ] Ensure manual curation without brittle version pinning (Sprint 1 Retro learning).
- **Success Criteria**: All required packages for running the examples are documented in the main requirements file without strict versions.

## Phase 4: Script Extraction & Verification
- **Goal**: Extract heavy procedural logic into reusable Python scripts and write automated tests for them *simultaneously* to ensure tight feedback loops.
- **Tasks**:
  - [ ] Create `examples/scripts/value_iteration.py`: Implement the Bellman equation solver to compute optimal policy and state values. Must take an `env` object as input and handle state decoding.
  - [ ] Create `examples/scripts/heuristics.py`: Implement an `evaluate_policy` function and baselines (always wait, always forage, hail mary, random).
  - [ ] Create `examples/scripts/imitation_learning.py`: Implement Behavior Cloning (BC), GAIL (from `imitation` library), and supervised Decision Trees (from `sklearn`).
  - [ ] Archive/Delete the unused `examples/trial1_foragymSimple.m` file.
  - [ ] Add `pytest` test cases for all newly extracted reusable scripts immediately upon extraction, ensuring > 90% test coverage.
- **Success Criteria**: All heavy procedural logic is isolated in Python scripts and these scripts achieve > 90% test coverage.

## Phase 5: Notebook Refactoring & Verification
- **Goal**: Clean up the original Jupyter notebooks so they only contain high-level orchestration, visual outputs, and explanatory text.
- **Tasks**:
  - [ ] Refactor `examples/trial1_foragymSimple.ipynb`: Replace raw loops with imports from `value_iteration.py` and `heuristics.py`.
  - [ ] Refactor `examples/trial1_foragymWithThreat.ipynb`: Remove the hardcoded `items_path` parameter from `gym.make()`, relying on the environment's default canonical path.
  - [ ] Refactor `examples/trial1_foragymWithThreat.ipynb`: Replace internal logic with imports from `value_iteration.py`, `heuristics.py`, and `imitation_learning.py`.
  - [ ] Verify both notebooks execute end-to-end (Cell -> Run All) without any errors.
- **Success Criteria**: Notebooks are vastly simplified, using imported scripts for heavy lifting, and execute end-to-end flawlessly.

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
