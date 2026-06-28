# Sprint 1 Retrospective

## Goal
Reflect on Sprint 1 (Codebase Setup and Documentation) and document learnings to carry forward into future sprints.

## What Went Well
- **Branch-per-Phase Strategy:** This was highly effective in practice. Creating isolated branches for each phase prevented us from polluting the main `dev` branch with the brittle `requirements.txt` issues we encountered in Phase 2.
- **Spec Documents as Guardrails:** Having explicit success criteria in the planning doc proved valuable; it served as a strict checklist that immediately highlighted our failure to document the internal methods during Phase 3.

## What Went Wrong (Learnings)
- **Dependency Pinning Pitfalls:** An initial attempt to auto-generate `requirements.txt` via `pip freeze` resulted in a polluted, brittle dependencies file containing environment-specific paths (e.g., `-e git+...`). We learned that manually curating the top-level dependencies is crucial for clean onboarding.
- **Legacy Code Debt:** We encountered a typo in `setup.py` (`install_requirements` instead of `install_requires`) and referenced a non-existent version of Gymnasium (`0.26.0`). We also had to fix namespace shadowing (`notebooks` vs `foragym`) for `setuptools`.
- **The "Phase 3.1" Extension:** We missed hidden complexities in the environment classes (like undocumented transition matrices and outdated API imports). This triggered a mid-sprint "Phase 3.1" rework based on user feedback. To accommodate this in the future, our workflow will formally support decimal "fix" branches (e.g., `sprint-X-phase-Y.1`) for immediate rework prior to merging a phase.

## Deferred Items (Scope Adjustments)
The following topics were identified during the sprint but explicitly deferred to maintain lean momentum. They will be added to the Sprint 2 backlog:
- Formalization of docstring standards (e.g., Google vs NumPy style).
- Establishing an automated testing strategy for the environment logic.
- Definition of clear UI/UX targets for the final product.

## Action Items for Sprint 2
- [ ] **Dependency Audits:** Review `requirements.txt` against `setup.py` at the end of every Phase 2 going forward to ensure parity and minimal pinning.
- [ ] **Legacy API Checks:** Run a grep search for `import gym` at the very start of Sprint 2 Phase 1 to catch any remaining legacy imports before they propagate.
- [ ] **Code Refactoring Focus:** Base the upcoming Sprint 2 planning document heavily on refactoring the legacy environment implementations we documented in Sprint 1.

---
*Reference: The original Sprint 1 planning document has been archived to [docs/archive/sprint_1_planning.md](file:///c:/Users/faiza/workspace/testForaGym/docs/archive/sprint_1_planning.md).*

## Action Items for Next Sprint
<!-- MISSING: added by Sprint 5 standardisation -->
