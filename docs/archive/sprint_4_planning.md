# Sprint 4 Planning Document: Project Restructuring & Data Architecture

## Goal
Clean up technical debt, establish a secure data architecture pipeline, and restructure the repository's folders to prepare for the upcoming UI/UX dashboard. We will focus purely on file management, securing private data, and consolidating legacy notebooks without altering complex algorithmic logic.

## Strict Workflow Rules
To prevent skipping critical steps, every Phase must rigidly follow this sequence:
1. **Branch**: Create `sprint-X-phase-Y` off the sprint branch.
2. **Execute**: Complete the tasks listed in the phase.
3. **Self-Check Gate**: The agent verifies the phase's Success Criteria are met.
4. **User-Check Gate**: The user explicitly approves the phase.
5. **Merge**: Merge the phase branch back into the sprint branch.
*(Note: We formally support decimal fix branches, e.g., `sprint-4-phase-2.1`, for reworks during the review gates).*

---

## Phases & Tasks

### Phase 1: Planning and Document Setup
- **Tasks**:
  - [x] Create `sprint-4` and `sprint-4-phase-1` branches.
  - [x] Create this `docs/planning.md` document with strict phases and success criteria.
  - [x] Update `docs/spec.md` to formally reflect the new Project Architecture.
- **Success Criteria**: The `docs/planning.md` is initialized and tracks all upcoming sprint tasks.

### Phase 2: Environment Setup / Dependency Audits
- **Tasks**:
  - [x] Create `sprint-4-phase-2` branch.
  - [x] Cross-check `requirements.txt` against `setup.py` to ensure minimal, curated dependencies.
- **Success Criteria**: `requirements.txt` is verified clean and the local environment is stable.

### Phase 3: Folder Restructuring
- **Tasks**:
  - [x] Create `sprint-4-phase-3` branch.
  - [x] Move `examples/1_simple_environment.ipynb` and `examples/2_threat_environment.ipynb` into `notebooks/`.
  - [x] Delete `examples/` directory.
  - [x] Rename `scripts/` to `agents/`.
  - [x] Update all Python imports across the `tests/` and `notebooks/` to reflect the new `agents/` path.
- **Success Criteria**: Folder structure is simplified (no `examples/` or `scripts/`) and all `pytest` tests pass.

### Phase 4: Data Architecture
- **Tasks**:
  - [x] Create `sprint-4-phase-4` branch.
  - [x] Create a top-level `data/` directory.
  - [x] Move `foragym/data/data.npz` and `foragym/data/data_preproc.npz` to the top-level `data/` folder.
  - [x] Update `.gitignore` to strictly ignore `data/DATA.zip`, `data/raw_human/`, and any other local experimental data folders to protect privacy.
  - [x] Refactor `foragym/envs/threat_environment.py` to load `items_with_threat.csv` dynamically using `importlib.resources`.
- **Success Criteria**: Data files are secured via `.gitignore` and the Gym environment loads assets flawlessly via `importlib.resources`.

### Phase 5: Data/Viz Pipeline Extraction
- **Tasks**:
  - [x] Create `sprint-4-phase-5` branch.
  - [x] Update `agents/heuristics.py` to calculate and return survival rate `(1 + mean_reward) * 100`, and update `2_threat_environment.ipynb` to print it.
  - [x] Create `notebooks/archive/` and move `ExampleForagym.ipynb` into it instead of deleting it.
  - [x] Create `agents/human_data_parser.py` to handle local unzipping and pandas parsing of `DATA.zip` (bypassing Google Colab logic).
  - [x] Create `agents/visualization.py` to centralize all matplotlib/seaborn logic extracted from the notebooks.
  - [x] Refactor `DataAnalysis.ipynb` to use the new local parser and visualization agents, stripping out raw procedural loops.
- **Success Criteria**: Legacy notebooks are lean, human data is parsed locally without Google Colab mounts, and survival rate is actively evaluated.

### Phase 5.1: Phase 5 Review Fixes
- **Tasks**:
  - [x] Fix tuple unpacking in `test_heuristics.py` and add `ForaGym-v1` testing.
  - [x] Remove hardcoded paths from `test_value_iteration.py`.
  - [x] Move `pytest` and `jupyter` to `requirements-dev.txt`.
  - [x] Verify `data/DATA.zip` is git-ignored.
  - [x] Add Google-style docstrings and unit tests (using Agg backend) for `visualization.py`.
  - [x] Add edge-case (empty directory) tests for `human_data_parser.py`.
- **Success Criteria**: All fixes pass `pytest` with 100% success rate.

### Phase 6: Sprint Merge
- **Tasks**:
  - [x] Conduct final user review.
  - [x] Merge `sprint-4` into `dev`.
- **Success Criteria**: Clean fast-forward merge into `dev`.

### Phase 7: Retrospective
- **Tasks**:
  - [ ] Create `docs/retrospectives/retrospective_sprint_4.md` documenting learnings.
  - [ ] Archive this `docs/planning.md` to `docs/archive/`.
- **Success Criteria**: Retrospective document is created and reviewed.
