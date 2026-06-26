# ForaGym Specification Document

## Project Vision
Make the current codebase production-ready with a proper UI/UX. This is a long-term project executed via incremental changes.

## Technology Stack
- **Language**: Python (v3.13.14 - pinned via `.python-version`)
- **Environment**: Virtual Environment (`venv`)
- **Analysis/Prototyping**: Jupyter Notebooks
- **Version Control**: Git
- **Architecture Principle**: Most of the code will reside in Python scripts to keep Jupyter notebooks lean.

## Workflow Structure
The project workflow is strictly hierarchical: **Sprints -> Phases -> Tasks**.

- **Sprint**: A timeboxed iteration focusing on a major milestone (e.g., Setup, Code Refactoring, UI/UX Buildup).
- **Phase**: A logical grouping of work within a sprint. Each phase has specific **Success Criteria**.
- **Task**: An individual, actionable item within a phase.

## Version Control Strategy
- **Base Branch**: `dev`
- **Sprint Branches**: Created from `dev` at the beginning of each sprint (e.g., `sprint-1`).
- **Phase Branches**: Created from the sprint branch for each phase (e.g., `sprint-1-phase-1`).
- **Review & Merge**: 
  - Phase branches are merged into the sprint branch only after completing success criteria and receiving a **green light (approval) from the reviewer** (i.e., the user/product owner reviewing the changes against the success criteria).
  - A dedicated phase at the end of the sprint handles the merge of the sprint branch into `dev`.

## Documentation & Archiving
- This `spec.md` is a living document and will be updated over time as requirements evolve.
- The `planning.md` document tracks the current sprint's phases and tasks.
- Completed sprint planning documents will be archived to `docs/archive/`.
- **Retrospective**: The final phase of every sprint is a retrospective. Findings (what went well, what went wrong, and learnings) will be documented in a separate document and applied to the subsequent sprint.
