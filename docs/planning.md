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
  - [ ] Create `sprint-4-phase-2` branch.
  - [ ] Cross-check `requirements.txt` against `setup.py` to ensure minimal, curated dependencies.
- **Success Criteria**: `requirements.txt` is verified clean and the local environment is stable.

### Phase 3: Folder Restructuring
- **Tasks**:
  - [ ] Create `sprint-4-phase-3` branch.
  - [ ] Move `examples/1_simple_environment.ipynb` and `examples/2_threat_environment.ipynb` into `notebooks/`.
  - [ ] Delete `examples/` directory.
  - [ ] Rename `scripts/` to `agents/`.
  - [ ] Update all Python imports across the `tests/` and `notebooks/` to reflect the new `agents/` path.
- **Success Criteria**: Folder structure is simplified (no `examples/` or `scripts/`) and all `pytest` tests pass.

### Phase 4: Data Architecture
- **Tasks**:
  - [ ] Create `sprint-4-phase-4` branch.
  - [ ] Create a top-level `data/` directory.
  - [ ] Move `foragym/data/data.npz` and `foragym/data/data_preproc.npz` to the top-level `data/` folder.
  - [ ] Update `.gitignore` to strictly ignore `data/DATA.zip`, `data/raw_human/`, and any other local experimental data folders to protect privacy.
  - [ ] Refactor `foragym/envs/threat_environment.py` to load `items_with_threat.csv` dynamically using `importlib.resources`.
- **Success Criteria**: Data files are secured via `.gitignore` and the Gym environment loads assets flawlessly via `importlib.resources`.

### Phase 5: Data/Viz Pipeline Extraction
- **Tasks**:
  - [ ] Create `sprint-4-phase-5` branch.
  - [ ] Create `agents/human_data_parser.py` and extract Google Drive unzip and pandas CSV processing logic from `notebooks/DataAnalysis.ipynb`.
  - [ ] Create `agents/visualization.py` and extract all matplotlib plotting logic from the legacy notebooks into reusable functions.
  - [ ] Strip out heavy procedural code from `DataAnalysis.ipynb` and `ExampleForagym.ipynb` so they simply orchestrate functions.
- **Success Criteria**: Legacy notebooks are lean and `human_data_parser.py` successfully parses the private human data locally.

### Phase 6: Sprint Merge
- **Tasks**:
  - [ ] Conduct final user review.
  - [ ] Merge `sprint-4` into `dev`.
- **Success Criteria**: Clean fast-forward merge into `dev`.

### Phase 7: Retrospective
- **Tasks**:
  - [ ] Create `docs/retrospective_sprint_4.md` documenting learnings.
  - [ ] Archive this `docs/planning.md` to `docs/archive/`.
- **Success Criteria**: Retrospective document is created and reviewed.
