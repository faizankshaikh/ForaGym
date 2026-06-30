# ForaGym Specification Document

## Project Vision
Make the current codebase production-ready with a proper UI/UX. This is a long-term project executed via incremental changes.

## Technology Stack
- **Language**: Python (v3.13.14 - pinned via `.python-version`)
- **Environment**: Virtual Environment (`venv`)
- **Analysis/Prototyping**: Jupyter Notebooks
- **Version Control**: Git
## Project Architecture
To maintain a clean and secure repository, we enforce the following folder structure:
- **`data/`**: Top-level directory for raw experimental data (e.g., human trials) and logged agent trajectories. This folder must be strictly git-ignored to prevent data privacy leaks.
- **`agents/`**: Core directory for all reusable Python logic (e.g., RL algorithms, DP solvers, parsing scripts). This ensures notebooks remain lean and logic is reusable.
- **`notebooks/`**: The single consolidated location for all Jupyter notebooks.
- **`foragym/`**: The core, installable Gymnasium environment package.

## Workflow Structure
The project workflow is strictly hierarchical: **Sprints -> Phases -> Tasks**.

- **Sprint**: A timeboxed iteration focusing on a major milestone (e.g., Setup, Code Refactoring, UI/UX Buildup).
- **Phase**: A logical grouping of work within a sprint. Each phase has specific **Success Criteria**.
- **Task**: An individual, actionable item within a phase.

## Branching Strategy
- Base development occurs off the `dev` branch.
- Each sprint has its own branch (e.g., `sprint-1`), branched from `dev`.
- Every phase within a sprint is a new branch off the sprint branch (e.g., `sprint-1-phase-1`).
- **Review Reworks**: We formally support decimal "fix" branches (e.g., `sprint-1-phase-1.1`) to isolate and incorporate review feedback or immediate reworks prior to merging a phase.
- **Review Gates**: Before a phase branch can be merged, it must pass **TWO** review gates:
  1. A self-check by the agent against the phase's Success Criteria.
  2. A formal review and explicit approval by the user.
  *Never merge the phase branch before both reviews are successfully completed.*
- Phases are merged back into the sprint branch only after a successful review against success criteria.
- At the end of the sprint, the sprint branch is merged into `dev`.

## Documentation & Archiving
- This `spec.md` is a living document and will be updated over time as requirements evolve.
- The `planning.md` document tracks the current sprint's phases and tasks.
- Completed sprint planning documents will be archived to `docs/archive/`.
- **Retrospective**: The final phase of every sprint is a retrospective. Findings (what went well, what went wrong, and learnings) will be documented in a separate document and applied to the subsequent sprint.

## Sprint Structure Rules
- **Phase 1: Planning and Document Setup** - Define tasks and update the spec.
- **Phase 2: Environment Setup / Dependency Audits** - Ensure virtual environments and dependencies are clean. **Rule:** Always manually curate top-level dependencies in `requirements.txt` and cross-reference with `setup.py` to avoid brittle, polluted configurations.
- **Phase 3+: Execution** - Code development, documentation, and specific sprint goals.

## Coding Standards & UX
- **Docstrings**: We standardize on **Google Style** docstrings for all Python methods and classes.
- **Testing**: Automated tests (using `pytest`) will be introduced to validate environment dynamics and logic.
- **UI/UX Target**: The final deliverable will feature a modern, interactive dashboard (e.g., Streamlit, Dash, or Next.js) that visualizes the agent's foraging patterns and life point trajectories in real time for researchers.

## Evaluation Standards
- **Episode Count**: Policy evaluations must be run with a sufficient number of episodes to ensure statistical significance, or evaluated until a stability/convergence criteria is met.
- **Stability Check**: Policy evaluations must measure the convergence of metrics (mean reward, survival rate) to ensure reproducible and reliable results.
- **Output Format**: All evaluation functions must return a structured result object (e.g., namedtuple or dataclass) containing at minimum: `mean_reward`, `std_reward`, `survival_rate`, `num_episodes_run`, and `converged` flag.

## Agent Interface Standard
- **Contract**: All agent policies must implement a unified `predict(obs: dict) -> int` method, allowing them to be evaluated interchangeably.

## Visualization Style Standard
- **Styling**: All plots must adhere to a unified style guide defined within the project. This includes a single approved matplotlib style, a canonical categorical color palette, and standard figure dimensions for different plot types (single, dual, heatmap).

## Documentation Structure
- **Retrospectives**: All retrospective documents must be stored in `docs/retrospectives/`.
- **Templates**: Standardized templates (e.g., planning, retrospective) must be used to ensure consistency. Planning documents must include goals, strict workflow rules, and phases with concrete tasks and success criteria. Retrospectives must include what went well, what went wrong (with root cause analysis), deferred items, and specific action items.
