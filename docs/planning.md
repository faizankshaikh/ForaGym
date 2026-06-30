# Sprint 7 Planning Document: Human Policies, Behavioral Fidelity & Project Polish

## Goal
Complete the human-policy suite (RF, GAIL, HBM), polish notebooks 1–2 into self-contained scientific narratives, redesign the README as a replication study landing page, and deliver notebook 4 — the final planned research artifact — measuring behavioral fidelity of all human-trained policies against actual human decision-making.

## Strict Workflow Rules
Every Phase must rigidly follow this sequence:
1. **Branch**: Create `sprint-7-phase-Y` off the `sprint-7` branch.
2. **Execute**: Complete every task listed in the phase. No partial completions.
3. **Self-Check Gate**: The agent verifies *every* success criterion is met before declaring done.
4. **User-Check Gate**: The user explicitly approves the phase.
5. **Merge**: Merge the phase branch back into `sprint-7`.

*(Decimal fix branches, e.g., `sprint-7-phase-3.1`, are supported for reworks during review gates.)*

> **Critical Rule**: Every task names a specific file and a specific, verifiable change. Every success criterion can be checked without subjective judgment.

---

## Phases & Tasks

---

### Phase 1: Planning and Document Setup
- **Goal**: Initialise Sprint 7, archive Sprint 6 artefacts, update living documents.
- **Tasks**:
  - [x] Create `sprint-7` branch off `dev` and `sprint-7-phase-1` branch off `sprint-7`.
  - [x] Archive `docs/planning.md` → `docs/archive/sprint_6_planning.md`.
  - [x] Archive `docs/sprint_6_research_findings.md` → `docs/archive/sprint_6_research_findings.md`.
  - [x] Create this `docs/planning.md` for Sprint 7.
  - [x] Update `docs/spec.md`: vision rewritten as replication study, architecture corrected (`agents/` → `scripts/`), UI/UX deferred, Deferred Items section added.
  - [x] Create `.github/copilot-instructions.md` with non-obvious gotchas; fix `.agents/AGENTS.md` (Linux paths).
- **Success Criteria**:
  - `docs/planning.md` exists with all Sprint 7 phases, atomic tasks, and acceptance criteria.
  - `docs/archive/` contains `sprint_6_planning.md` and `sprint_6_research_findings.md`.
  - `docs/spec.md` reflects current project state (replication study, `scripts/` architecture, deferred items).
  - `.github/copilot-instructions.md` exists and is under 40 lines.

---

### Phase 2: Notebook Polish
- **Goal**: Make notebooks 1 and 2 self-contained scientific narratives that flow coherently from research question to result.
- **Tasks**:
  - [ ] **Notebook 1**: Replace the final raw-reward cell with a survival rate evaluation using `evaluate_policy`. Add a brief section-level markdown before each section explaining the scientific question it addresses.
  - [ ] **Notebook 2**: Audit all sections — add section-level markdown where missing. Confirm each section opens with a research question and closes with a quantitative result. Sections currently lacking narrative framing: BC Human, DT Human.
- **Success Criteria**:
  - Notebook 1 runs end-to-end without warnings; final output shows survival rate, not raw reward.
  - Notebook 2 runs end-to-end without warnings; every section (1–10) has an opening markdown cell with a research question.
  - `pytest tests/ -v` — all tests pass.

---

### Phase 3: README Redesign
- **Goal**: Reframe the README as the public-facing landing page for a replication study.
- **Tasks**:
  - [ ] Rewrite the opening section: lead with the research question ("How do humans make sequential foraging decisions under threat?"), not a product description.
  - [ ] Frame the project explicitly as a replication study: reimplements Golowin, Duncan, Shaikh & Korn (2025) from scratch in standardised libraries (Gymnasium, Stable-Baselines3, scikit-learn, imitation). Note that the original implementation at https://github.com/SAEG64/fora02 is what the publication relies on.
  - [ ] Split into two sections: **For Researchers** (environments, algorithms, results table, citation) and **For Developers** (installation, requirements, project structure, contributing).
  - [ ] Add a citation block for the paper: Golowin, Duncan, Shaikh & Korn (2025), DOI https://doi.org/10.31234/osf.io/76qdy_v2, with links to both the preprint and the original implementation.
  - [ ] Add current results table (Sprint 6 final, 10 algorithms).
- **Success Criteria**:
  - README opens with the research question within the first 3 lines.
  - "For Researchers" and "For Developers" sections are clearly delineated.
  - Citation block is present with correct DOI and both repository links.
  - Results table is present with all 10 algorithms and survival rates.

---

### Phase 4: New Human Policies in Notebook 2
- **Goal**: Add RF (Human Expert) and GAIL (Human Expert) to the comparison, completing the human-policy suite in notebook 2.
- **Tasks**:
  - [ ] **RF Human**: Use existing `train_sklearn_rf` from `imitation_learning.py`. Create `RFHumanWrapper` (same pattern as `DTHumanWrapper`). Evaluate with `evaluate_policy`. Add to Section 10 comparison table.
  - [ ] **GAIL Human**: Call `train_gail_model(venv, rollouts_human, ...)`. Create `GAILHumanWrapper`. Evaluate with `evaluate_policy`. Add to Section 10 comparison table.
  - [ ] Add section-level markdown for both new sections (open with research question, close with result).
- **Success Criteria**:
  - Notebook 2 runs end-to-end without warnings; final comparison table contains 12 algorithms.
  - RF Human and GAIL Human survival rates are printed with episode count and convergence flag.
  - `pytest tests/ -v` — all tests pass.

---

### Phase 5: Hierarchical Bayesian Model Policy
- **Goal**: Implement the HBM policy from the original study as a ForaGym-compatible policy and evaluate it.
- **Tasks**:
  - [ ] Add `pymc` to `requirements.txt`.
  - [ ] Implement `HierarchicalBayesianPolicy` in `scripts/policies/hierarchical_bayesian.py`: fit group-level hierarchical logistic regression on human demonstration features; use group-level posterior mean for inference (`P(forage | state) = sigmoid(α_group + β_group · features)`).
  - [ ] Export `HierarchicalBayesianPolicy` from `scripts/policies/__init__.py`.
  - [ ] Add HBM section to notebook 2: train on human demonstrations, evaluate with `evaluate_policy`, add to Section 10 comparison table.
  - [ ] Add a test in `tests/test_imitation_learning.py` (or a new file) covering `HierarchicalBayesianPolicy` instantiation and the `predict` contract.
- **Success Criteria**:
  - `HierarchicalBayesianPolicy.predict(obs)` returns an `int` in `{0, 1}` for any valid ForaGym-v1 observation.
  - Notebook 2 comparison table contains 13 algorithms including HBM Human.
  - `pytest tests/ -v` — all tests pass.

---

### Phase 6: Notebook 4 — Human-Likeness Behavioral Fidelity
- **Goal**: Measure which human-trained policy best replicates actual human decision-making, independent of survival rate.
- **Tasks**:
  - **Phase A — Action Agreement Rate**
    - [ ] Create `notebooks/4_human_likeness.ipynb`.
    - [ ] Load held-out human trajectories (not used in training). For each of DT Human, RF Human, GAIL Human, HBM Human: compute per-step action agreement rate — the fraction of states where the policy's action matches the human's action.
    - [ ] Produce a ranked bar chart of action agreement rate across the four policies.
  - **Phase B — Wasserstein-1 Rollout Distribution Distance**
    - [ ] For each policy: roll out N episodes, collect `(state, action)` pairs. Compute Wasserstein-1 distance between the algorithm's empirical state-action distribution and the human's empirical distribution.
    - [ ] Produce a 2D scatter: x-axis = survival rate (from notebook 2), y-axis = Wasserstein-1 distance from human distribution (lower = more human-like). Each algorithm is one dot; human baseline plotted at distance = 0.
- **Success Criteria**:
  - Notebook 4 runs end-to-end without warnings.
  - Both charts (action agreement bar, fidelity vs survival scatter) are produced with takeaway titles and consistent style.
  - `pytest tests/ -v` — all tests pass.

---

### Phase 7: Sprint Retrospective
- **Goal**: Document Sprint 7 findings and prepare the project for maintenance mode.
- **Tasks**:
  - [ ] Write `docs/retrospectives/retrospective_sprint_7.md` using `docs/templates/retrospective_template.md`.
  - [ ] Update `docs/spec.md` if any scope changes occurred during the sprint.
  - [ ] Merge `sprint-7` into `dev` with `--no-ff`.
- **Success Criteria**:
  - Retrospective exists with all required sections (goal, went well, went wrong, deferred, action items).
  - `dev` branch contains all Sprint 7 work.
  - `git log --oneline dev` shows the merge commit.
