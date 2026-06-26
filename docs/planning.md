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
  - [ ] Audit `foragym_simple.py` and `foragym_with_threat.py` against Gymnasium v0.26+ API.
  - [ ] Map out code duplication and performance bottlenecks in transition matrix generation.
  - [ ] Identify hardcoded paths (e.g., CSV loads) and dependency issues.
- **Success Criteria**: A concrete `implementation_plan.md` artifact (Findings Document) is generated detailing the exact, atomic tasks required for Phase 4.

## Phase 3: Dependency Audit
- **Goal**: Ensure the virtual environment configuration is minimal and robust.
- **Tasks**:
  - [ ] Review `requirements.txt` against `setup.py` to ensure parity.
- **Success Criteria**: Dependencies are verified and manually curated.

## Phase 4: Refactoring Execution
- **Goal**: Execute atomic tasks derived from the Phase 2 research findings.
- **Tasks**:
  - *(To be populated based on Phase 2 output. Expected areas: Gymnasium API alignment, resolving hardcoded file paths, optimizing pandas reads, adding Google docstrings)*.
- **Success Criteria**: All atomic tasks are completed and code runs without deprecation warnings.

## Phase 5: Testing Setup
- **Goal**: Establish an automated testing strategy.
- **Tasks**:
  - [ ] Integrate `pytest` into the development environment.
  - [ ] Write tests verifying core transition logic and Gymnasium API compliance.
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
