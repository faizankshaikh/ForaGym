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

### Phase 2: New Human Policies in Notebook 2
- **Goal**: Add RF (Human Expert) and GAIL (Human Expert) to notebook 2 — prerequisite for a meaningful notebook 4 comparison.
- **Tasks**:
  - [x] **RF Human**: Use existing `train_sklearn_rf` from `imitation_learning.py`. Create `RFHumanWrapper` (same pattern as `DTHumanWrapper`). Evaluate with `evaluate_policy`. Add to Section 10 comparison table.
  - [x] **GAIL Human**: Call `train_gail_model(venv, rollouts_human, ...)`. Create `GAILHumanWrapper`. Evaluate with `evaluate_policy`. Add to Section 10 comparison table.
  - [x] Add section-level markdown for both new sections (open with research question, close with result).
- **Success Criteria**:
  - Notebook 2 runs end-to-end without warnings; final comparison table contains 12 algorithms.
  - RF Human and GAIL Human survival rates are printed with episode count and convergence flag.
  - `pytest tests/ -v` — all tests pass.

---

### Phase 3: Notebook 4 — Human-Likeness Behavioral Fidelity
- **Goal**: Measure which human-trained policy best replicates actual human decision-making, independent of survival rate. Initial version covers DT, RF, and GAIL Human; HBM is added in Phase 4.
- **Tasks**:
  - **Phase A — Action Agreement Rate**
    - [x] Create `notebooks/4_human_likeness.ipynb`.
    - [x] Load held-out human trajectories (not used in training). For each of DT Human, RF Human, BC Human, GAIL Human: compute per-step action agreement rate — the fraction of states where the policy's action matches the human's action.
    - [x] Produce a ranked bar chart of action agreement rate across all policies.
  - **Phase B — Per-State Conditional Deviation**
    - [x] For each policy: roll out 500 episodes, collect `(state, action)` pairs. Compute mean |P_policy(forage|bucket) − P_human(forage|bucket)| across `(days_left, life_points_left)` buckets. W-1 was evaluated and discarded — confounded by policy quality (higher-surviving policies visit different state distributions).
    - [x] Produce a 2D scatter: x-axis = survival rate, y-axis = conditional deviation (lower = more human-like). Human baseline at (19.0%, 0.0).
- **Success Criteria**:
  - [x] Notebook 4 runs end-to-end without warnings with DT, RF, BC, and GAIL Human.
  - [x] Both charts (action agreement bar, fidelity vs survival scatter) are produced.
  - [x] `pytest tests/ -v` — all 32 tests pass.

---

### Phase 4: Hierarchical Bayesian Model Policy
- **Goal**: Port the HBM from the original study (https://github.com/SAEG64/fora02) into a ForaGym-compatible policy; add it to notebook 2 and notebook 4.
- **Tasks**:
  - [x] Add `pymc` (and `arviz`) to `requirements.txt`.
  - [x] Read the original implementation (`mixture_model.py`, `model_comparison_hierarchical.py` in https://github.com/SAEG64/fora02). Reuse the model structure directly: group-level hierarchical logistic regression, non-centred parameterisation, per-subject random effects, Bernoulli likelihood with logit link. Adapt only the data-loading and inference call to work with our `X_human` feature matrix.
  - [x] Implement `HierarchicalBayesianPolicy` in `scripts/policies/hierarchical_bayesian.py`. Inference uses the group-level posterior mean: `P(forage | state) = sigmoid(α_group + β_group · features)`. Wrap in the standard `predict(obs: dict) -> int` interface. **Documented limitation**: `data_preproc.npz` has no subject IDs, so groups are per-episode, not per-subject (see Phase 5 task below to fix this properly).
  - [x] Export `HierarchicalBayesianPolicy` (and `train_hierarchical_bayesian`) from `scripts/policies/__init__.py`.
  - [x] Add HBM section to notebook 2: fit on human demonstrations, evaluate with `evaluate_policy`, add to comparison table (13 algorithms total). Ran end-to-end, no errors (HBM Human survival rate 16.0%).
  - [x] Add HBM Human to notebook 4: action agreement rate bar chart and conditional-deviation scatter updated to include HBM. (Fixed a `KeyError` bug in the process: `HierarchicalBayesianPolicy.name` is `"HBM Human"` in `scripts/`, but notebook 4's `survival`/`cond_dev` dicts and downstream guards used the short key `"HBM"` like the other wrappers — fixed by overriding `hbm_policy.name = "HBM"` after instantiation, matching the DT/RF/BC/GAIL wrapper convention.)
  - [x] Add a test covering `HierarchicalBayesianPolicy` instantiation and the `predict` contract (`tests/test_hierarchical_bayesian.py`, 2 tests).
  - **Scope creep, tackled in this phase (approved by user)**:
    - [x] **Early stopping for long training runs** (moved up from Phase 5 deferred list — GAIL's 2×50k-timestep runs in notebooks 2/4 are the main iteration-speed bottleneck):
      - [x] BC: `on_epoch_end` loss callback, stop when validation/training loss plateaus.
      - [x] PPO (synthetic-expert section, notebook 2): SB3 `StopTrainingOnNoModelImprovement` via `EvalCallback`.
      - [x] GAIL: chunked training loop (round-based `callback(round_num)`, evaluate discriminator loss between rounds, stop when no improvement for N rounds).
      - Validated via full notebook 2 re-run (zero errors): PPO 18.7s (survival 21.7%), GAIL synthetic 26.3s (16.8%), GAIL human 45.2s (16.1%), BC synthetic 0.6s (20.7%), BC human 4.5s (17.0%) — all comparable survival rates to prior full-budget runs, with GAIL runtime cut from ~4 min to well under 1 min each.
      - GAIL cell in notebook 4 re-enabled (previously suppressed via `if False` for iteration speed) now that it completes in 48.0s. Full notebook 4 re-run (zero errors): GAIL survival 17.5%, agreement rate 63.5%, conditional deviation 0.2387 — correctly included alongside DT/RF/BC/HBM in both charts.
    - [x] **Wall-clock timing instrumentation** (approved by user — avoids blind terminal polling while long cells run): added `time.time()` start/elapsed prints around every long-running training step in notebooks 2 and 4 (PPO, BC synthetic/human, GAIL synthetic/human, HBM sampling).
    - [x] Downloaded the original paper (Golowin, Duncan, Shaikh & Korn, 2025) PDF and cloned https://github.com/SAEG64/fora02 into `docs/reference/` for local reference; added `docs/reference/` to `.gitignore` (not to be committed — copyrighted/third-party material).
- **Success Criteria**:
  - `HierarchicalBayesianPolicy.predict(obs)` returns an `int` in `{0, 1}` for any valid ForaGym-v1 observation.
  - Notebook 2 comparison table contains 13 algorithms including HBM Human.
  - Notebook 4 runs end-to-end with all five policies (DT, RF, BC, GAIL, HBM Human).
  - BC/PPO/GAIL training runs stop early on convergence/plateau instead of always running the full fixed timestep/epoch budget. **Validated.**
  - `pytest tests/ -v` — all tests pass. **36/36 passed.**

---

### Phase 5: Notebook Polish
- **Goal**: Make notebooks 1 and 2 self-contained scientific narratives with consistent structure: environment intro, section-level framing, and quantitative conclusions.
- **Tasks**:
  - [ ] **Both notebooks — environment introduction**: Add an environment overview cell near the top of each notebook. Tone: developer-speak but researcher-friendly (state space, action space, reward structure, episode mechanics). This is not public-facing prose — it is a technical orientation for anyone reading the code.
  - [ ] **Both notebooks — progress logging**: Add a `log(msg)` helper to the imports cell that appends timestamped lines to `logs/nb_progress.log`. Call it at the end of each slow cell (PPO, BC, GAIL training). Allows `tail -f logs/nb_progress.log` to monitor execution in real time.
  - [ ] **Both notebooks — code cell hiding**: Set `"jupyter": {"source_hidden": true}` in the metadata of infrastructure cells (imports, wrapper classes, helper functions) that readers don't need to see. Keeps output visible while collapsing boilerplate.
  - [ ] **Notebook 1 — sections**: Add section-level markdown before each algorithm section explaining the research question it addresses and how it relates to the environment. Note: notebook 1 covers the same environment as notebook 2 but without human trajectory data, so only heuristics, VI, and PPO apply.
  - [ ] **Notebook 1 — final cell**: Replace the raw-reward output cell with a survival rate evaluation using `evaluate_policy`.
  - [ ] **Notebook 2 — sections**: Audit all sections — add section-level markdown where missing (currently: BC Human, DT Human, RF Human, GAIL Human, HBM Human). Confirm each section opens with a research question and closes with a quantitative result.
  - [ ] **Notebook 4 — train/test split audit & subject-ID recovery**: Verify that the current random 80/20 episode split does not leak subject-level data across splits. Each file in `data/raw_human/` is one participant's full trajectory; the npz has 1080 episodes from 29 participants (~37 episodes each). If episodes from the same participant appear in both train and test, the agreement and conditional deviation scores are inflated. Fix: split by participant index, not by episode index. Confirmed: raw CSVs contain a `Subject_ID` column and `miniblock.thisRepN` (episode boundary marker) directly — no filename parsing needed. There is no script in the repo that generated `data_preproc.npz` (its generation logic is lost), so this requires rebuilding it from the raw CSVs: reconstruct the 5-feature normalized trajectories (obs/acts/rews/terminal/indices) plus a new per-episode `subject_ids` array, and validate against the current file's stats (1080 episodes, 4588 transitions, same forage rate) before trusting it. Once available, retrofit `HierarchicalBayesianPolicy` (Phase 4) to group by true subject instead of by episode.
- **Success Criteria**:
  - Both notebooks have an environment overview cell within the first 3 cells.
  - Notebook 1 runs end-to-end without warnings; final output shows survival rate, not raw reward; every algorithm section has an opening markdown cell.
  - Notebook 2 runs end-to-end without warnings; every section has an opening markdown cell with a research question.
  - `pytest tests/ -v` — all tests pass.

---

### Phase 6: README Redesign
- **Goal**: Reframe the README as the public-facing landing page for a replication study.
- **Tasks**:
  - [ ] Rewrite the opening section: lead with the research question ("How do humans make sequential foraging decisions under threat?"), not a product description.
  - [ ] Frame the project explicitly as a replication study: reimplements Golowin, Duncan, Shaikh & Korn (2025) from scratch in standardised libraries (Gymnasium, Stable-Baselines3, scikit-learn, imitation). Note that the original implementation at https://github.com/SAEG64/fora02 is what the publication relies on.
  - [ ] Split into two sections: **For Researchers** (environments, algorithms, results table, citation) and **For Developers** (installation, requirements, project structure, contributing).
  - [ ] Add a citation block: Golowin, Duncan, Shaikh & Korn (2025), DOI https://doi.org/10.31234/osf.io/76qdy_v2, with links to both the preprint and the original implementation.
  - [ ] Add final results table (all algorithms with survival rates, updated after Phase 4).
- **Success Criteria**:
  - README opens with the research question within the first 3 lines.
  - "For Researchers" and "For Developers" sections are clearly delineated.
  - Citation block is present with correct DOI and both repository links.
  - Results table is present with all 13 algorithms and survival rates.

---

### Phase 7: Retrospective and Sprint Merge
- **Goal**: Document Sprint 7 findings, update living documents, and merge into `dev`.
- **Tasks**:
  - [ ] Write `docs/retrospectives/retrospective_sprint_7.md` using `docs/templates/retrospective_template.md`.
  - [ ] Update `docs/spec.md` `## Deferred Items` to reflect any scope changes from this sprint.
  - [ ] Merge `sprint-7` into `dev` with `--no-ff`.
- **Success Criteria**:
  - Retrospective exists with all required sections (goal, went well, went wrong, deferred, guidance for next sprint).
  - `dev` branch contains all Sprint 7 work.
  - `git log --oneline dev` shows the merge commit.
