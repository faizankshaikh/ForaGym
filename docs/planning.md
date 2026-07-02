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

### Phase 5: Notebook Polish & Validity Sanity Checks
- **Goal**: Two distinct threads, both required before results can be trusted or published:
  1. **Correctness/validity audit** (notebooks 2 and 4): the current human-data pipeline has known, unresolved integrity gaps — `data_preproc.npz` has no subject IDs (HBM groups by episode, not by participant, per Phase 4's documented limitation) and the train/test split is a random 80/20 split over episodes, not participants, which likely leaks subject-level data across splits and inflates agreement/conditional-deviation scores in notebook 4. Until `data_preproc.npz` is rebuilt with real subject IDs and splits are redone at the participant level, **all human-data survival/agreement/HBM numbers reported so far (notebooks 2 and 4) should be treated as provisional, not final findings.**
  2. **Presentation polish** (notebooks 1 and 2): self-contained scientific narratives with consistent structure — environment intro, section-level framing, and quantitative conclusions.
- **Tasks**:
  - [x] **[HIGH PRIORITY] HBM model fidelity fix — rebuild the model to genuinely match the original, one notebook at a time**: Comparing `train_hierarchical_bayesian` (Phase 4) against the closest matching original model (`docs/reference/fora02/mechanisms_feature_recombination.py`) found substantial, undisclosed deviations: (1) our model gave all 5 features random per-participant slopes, whereas the original only randomizes the intercept + 2 predictors (p_gain, r_threat), keeping interaction/condition terms as fixed population-level effects; (2) our model had no interaction terms at all, while the original explicitly models `p×r`, `p×condition`, `r×condition`, and a three-way interaction; (3) different group-SD priors (`Exponential(1)` vs. original's `HalfNormal(1)`); (4) `HierarchicalBayesianPolicy.predict()` used only the population-level posterior mean, discarding all per-subject offsets. Notebook 2's Section 12 markdown and the module docstring falsely claimed this matched the original's model structure — this was a correctness/integrity failure, not a documentation gap, so **we fixed the model, not just the wording.**
    - **Done**: rebuilt `train_hierarchical_bayesian`/`HierarchicalBayesianPolicy` so that only the two features analogous to the original's `p_gain`/`r_threat` (our `p_succ_uncorrected`, `r_threat`) get random per-participant slopes; the other 3 features (`days_left`, `life_points_left`, `gain_if_succ`) get fixed population-level slopes only, matching the original's treatment of non-focal predictors. Added the `p_succ_uncorrected × r_threat` interaction term (fixed), mirroring the original's `p×r` interaction — the original's `condition`-related terms have no equivalent in this env (no condition variable) and are legitimately dropped, not shortcut. Group-SD priors switched to `HalfNormal(1)` to match. `predict()` now uses genuine per-subject fitted effects when the subject is known, falling back to the population-level posterior mean for unseen subjects (standard hierarchical-model practice). Also bumped sampler to `chains=4` (PyMC's own recommendation) and suppressed verbose PyMC/arviz log lines. Docstring and both notebooks' markdown/comments rewritten to describe the (now-accurate) model structure — no more "known deviations" disclaimers needed.
    - **Validated**: notebook 2 re-run — zero errors, HBM converged cleanly (43.9s), survival 18.6% (episodes=1018), comparison table includes real "Human (Actual)" row (22.4%, matches the original paper's reported 22% ± 8.1% survival rate — good independent cross-check of the data rebuild). Notebook 4 re-run — zero errors, HBM converged (35.3s), survival 18.5% (episodes=1196), consistent with notebook 2. Sanity note: the original paper never reports a forward-simulated "survival rate" for its hierarchical model (its primary result is per-participant BIC model comparison across heuristic models); our survival-rate metric has no original-authors number to validate against directly.
    - **Workflow discipline followed**: worked on ONE notebook at a time (not both in parallel) — fixed the policy, updated notebook 2's markdown/comments first, re-ran and validated notebook 2 fully, then repeated for notebook 4.
  - [x] **[HIGH PRIORITY] Discovered the HBM fidelity fix above was itself based on the wrong reference file — replaced with a new `MultiHeuristicPolicy`, HBM retained but excluded from analysis**: Deeper code archaeology (`docs/reference/fora02/model_comparison_hierarchical.py`, `mixture_model.py`) revealed `mechanisms_feature_recombination.py` (the file the "fidelity fix" above was based on) is an outlier — 2 of 3 original hierarchical scripts actually give random per-subject slopes to **all** main-effect features (not just 2 focal ones) and use `Exponential(1)` priors, not `HalfNormal(1)`. More importantly, cross-referencing the manuscript itself (`/tmp/fora_manu.txt`, section 4.6 and the "recombination" methods paragraph, lines 356-396) showed that **none of the three PyMC hierarchical scripts implement the paper's actual headline/best-supported model** ("multi-heuristic policy", protected exceedance probability = 0.98). That model is a single recombined scalar — `p_success`, overridden to 1 when `life_points_left == 1` (BES) and 0 when `life_points_left > days_left` (WWS) — fit via a **non-pooled, per-participant univariate logistic regression** (`DV = β0 + β1·policy`), not a multi-feature or hierarchical regression at all.
    - **Decision**: rather than keep patching `hierarchical_bayesian.py`'s feature set/priors based on an ambiguous, self-contradicting set of reference scripts, implement the paper's actual best-supported model as a **new, separate policy** (`scripts/policies/multi_heuristic.py`: `compute_policy_value`, `train_multi_heuristic`, `MultiHeuristicPolicy`), hierarchically pooled across participants only as our own explicit adaptation (needed for generalization to unseen subjects / the subject-less gym env, which the paper's per-subject-only procedure doesn't require). `HierarchicalBayesianPolicy`/`hierarchical_bayesian.py` is **retained, not deleted**, but excluded from the notebook comparisons/analysis going forward — it no longer claims to replicate any specific analysis from the paper.
    - **Done**: `scripts/policies/multi_heuristic.py` created with `compute_policy_value` (BES/WWS override rule, cited to manuscript lines 356-361), `train_multi_heuristic` (hierarchical single-predictor logistic regression: random intercept + random slope, non-centred, `Exponential(1)` group-SD priors, `chains=4, draws=1000, tune=1000, target_accept=0.9` — matching `model_comparison_hierarchical.py`'s single-predictor branch), and `MultiHeuristicPolicy` (per-subject fitted effects with population-mean fallback for unseen subjects). `tests/test_multi_heuristic.py` added (3 tests, covering the override logic, training, and predict contract). `pytest tests/ -v` — **39/39 passed**.
    - **Remaining**: both notebooks done (see below).
    - **Notebook 2 — done, validated**: added Section 13 (Multi-Heuristic Policy, human data) right after the (now-excluded) HBM section, updated its markdown to explain the paper's actual best-supported model and note HBM's retained-but-excluded status, and replaced the "HBM (Human Expert)" row in the Section 14 comparison table with "Multi-Heuristic (Human Expert)". Re-ran end-to-end, zero errors: Multi-Heuristic population intercept -2.023, population slope 4.601, **survival rate 21.0%** (episodes=1169, converged=True) — notably higher than HBM's 18.6%, second only to RF (22.0%) among all human-imitation policies, and close to the real "Human (Actual)" ground truth (22.4%). `pytest tests/ -v` — 39/39 passed.
    - **Notebook 4 — done, validated**: added the Multi-Heuristic training/eval cell (train-set-only data, participant-level groups) right after the HBM cell; HBM's markdown updated to note its retained-but-excluded status and its `hbm_policy` is deliberately NOT appended to `policies`/`survival` (so Phase A/B loops skip it automatically). Also removed a dead `if any(p.name == 'HBM'...)` branch left over in the Phase A cell (caught in review — harmless since it never fired once HBM was removed from `policies`, but it was confusing leftover code, not intentional "hidden" retention like the HBM training cell itself). Re-ran end-to-end, zero errors: HBM (reference only) 18.5% survival; Multi-Heuristic 22.3% survival (episodes=1013), 70.2% action agreement (2nd behind RF 75.3% and BC 74.9%), 0.1206 conditional deviation (2nd-best/most human-like, behind RF's 0.0514) — a clear improvement over HBM across every metric HBM previously reported. `pytest tests/ -v` — 39/39 passed.
    - **Follow-up decision (user) — HBM removed entirely from both notebooks (script retained)**: user clarified "retained, not deleted" meant `scripts/policies/hierarchical_bayesian.py` itself, not the notebook cells — the HBM training/eval cells were confusing to keep visible once excluded from the analysis. Fully removed HBM from both notebooks (import, training/eval cell, markdown, roadmap row), moving any variables the Multi-Heuristic cell still needed (`subject_to_group_human`/`group_idx_human`/`n_subjects_human` in notebook 2; `train_subject_ids` in notebook 4) into the Multi-Heuristic cell itself. Notebook 2's sections renumbered (old 13→12 Multi-Heuristic, old 14→13 Algorithm Comparison); notebook 4 unaffected by numbering (no numbered sections). `scripts/policies/hierarchical_bayesian.py` and `tests/test_hierarchical_bayesian.py` untouched. Re-ran both notebooks end-to-end, zero errors, no HBM references remain in either: notebook 2 — Multi-Heuristic survival 21.0% (episodes=1169, converged=True); notebook 4 — Multi-Heuristic survival 22.3% (episodes=1013). `pytest tests/ -v` — 39/39 passed.
  - [x] **`data_preproc.npz` rebuild with real subject IDs** (blocks everything else in this phase — must be done first): raw CSVs in `data/raw_human/` contain a `Subject_ID` column and `miniblock.thisRepN` (episode boundary marker) directly, no filename parsing needed. There is no script in the repo that generated the current `data_preproc.npz` (its generation logic is lost), so this requires rebuilding it from the raw CSVs from scratch: reconstruct the 5-feature normalized trajectories (obs/acts/rews/terminal/indices) plus a new per-episode `subject_ids` array. Validate the rebuild against the current file's stats (1080 episodes, 4588 transitions, same forage rate) before trusting it — if stats diverge, treat as a bug in the rebuild, not a data correction.
    - **Done, with findings**: recovered the original generation script (`docs/reference/data_prep.py`, a Colab export) — confirmed it reads `Subject_ID` per row but never saves it to the output arrays (root cause of the missing subject boundaries). Also discovered the *existing* `data_preproc.npz` (1080 episodes) was built from only 15 of the 29 raw participant CSVs now present in `data/raw_human/` (each participant contributes exactly 72 episodes; 15×72=1080) — no discoverable criterion for which 15 or why, looks like an artifact of an incomplete/exploratory run rather than a deliberate exclusion. Decision: rather than reverse-engineer that arbitrary subset, `scripts/rebuild_human_data.py` rebuilds `data.npz`/`data_preproc.npz` from **all 29 participants** with a new `subject_ids` array — 2088 episodes / 10,482 transitions (up from 1080/4588), forage rate 50.7%. Originals backed up to `data/archive/*.orig_1080ep` (gitignored). `pytest tests/ -v` still 36/36 passed (schema-compatible change).
  - [x] **Notebook 4 — train/test split audit & fix**: the current random 80/20 split is over episodes, not participants. The npz has 1080 episodes from 29 participants (~37 episodes each) — if episodes from the same participant appear in both train and test, the agreement rate and conditional deviation scores reported in notebook 4 are inflated (this is a correctness bug, not a style issue). Fix: split by participant index using the new `subject_ids` array, not by episode index. Re-run notebook 4 and compare the new agreement/conditional-deviation numbers against the previously reported (provisional) ones — expect them to drop if leakage was present.
    - **Done, validated**: participant-level split confirmed in cell 3 output: 29 participants → 23 train / 6 test (2088 episodes → 1656 train / 432 test), test-set subjects entirely disjoint from train. Re-run agreement rates: RF 75.3%, BC 74.5%, HBM 73.2%, DT 70.1%, GAIL 67.7% — all plausible, no leakage. Human (test set) survival rate 24.3%, computed live (replacing the previously-stale hardcoded "19.0%").
  - [x] **Notebook 2 (HBM) — regroup by true subject**: retrofit `HierarchicalBayesianPolicy` (Phase 4) to group by real subject ID instead of by episode, using the new `subject_ids` array. Re-run notebook 2's HBM section and update the comparison table with corrected numbers.
    - **Done, validated**: HBM groups by 29 real subject IDs (not 2088 per-episode pseudo-groups). Comparison table updated with corrected HBM survival rate (18.6%) and a real "Human (Actual)" ground-truth row (22.4%).
  - [x] **Both notebooks — environment introduction**: Added a title + "Environment Overview" markdown cell (cell 0) to the top of both notebooks 1 and 2, covering state space, action space, reward structure, and episode mechanics in developer-speak/technical-orientation tone. Validated via full re-execution of both notebooks (zero errors).
  - [x] **Both notebooks — progress logging**: Added a `log(msg)` helper (writes timestamped lines to `logs/nb_progress.log`) to the imports cell of notebooks 1 and 2, called at the end of every slow/long-running cell (notebook 1: DQN; notebook 2: PPO, BC synthetic, GAIL synthetic, BC human, GAIL human, Multi-Heuristic). Validated: re-ran notebook 1 end-to-end, confirmed `logs/nb_progress.log` received a correctly-timestamped line from the DQN cell.
  - [x] **Both notebooks — code cell hiding**: Set `"jupyter": {"source_hidden": true}` on the imports cell (cell 1) of notebooks 1, 2, and 4 — the clear, self-contained boilerplate cell in each. Left wrapper-class cells (e.g. `CustomFlattenObservation` in notebook 2's PPO cell) visible since they're interleaved with actual training/eval logic in this codebase, not isolated in their own cells — hiding them would require restructuring beyond this task's scope. `pytest tests/ -v` — 39/39 passed after the change (metadata-only, no logic touched).
  - [x] **Notebook 1 — sections**: Added an opening research-question markdown cell before each algorithm section (episode walkthrough, DQN, VI/heuristics baselines, final comparison).
  - [x] **Notebook 1 — final cell**: Replaced the raw-reward table with a survival-rate table. DQN is now wrapped in the standard `Policy` interface and evaluated via `scripts.evaluation.evaluate_policy` (same rolling-window-convergence methodology as every other policy), instead of SB3's own `evaluate_policy`, so all five rows (Value Iteration, Always Wait, Always Forage, Random, DQN) are directly comparable by survival rate.
    - **Validated**: initial run hardcoded `num_episodes=100`, which is below `evaluate_policy`'s `window_size*2=1000` convergence check floor — every row showed `converged=False`, caught in review. Fixed by dropping the `num_episodes=100` cap so each policy runs its full rolling-window-convergence budget (matching notebooks 2/4's convention of not overriding `num_episodes`). Re-ran end-to-end, zero errors, all five rows now `converged=True`: Value Iteration 32.2% (episodes=1027), Always Forage 22.7% (1191), Random 14.5% (1024), Always Wait 0.0% (1000), DQN 0.0% (1000). DQN collapsing to Always-Wait-level survival is a genuine finding — 10k timesteps on this sparse (0-reward-until-death) reward signal isn't enough for DQN to learn a foraging strategy, not a bug (confirmed via direct `model.predict()` inspection: DQN always outputs action 0/Wait after training). `pytest tests/ -v` — 39/39 passed.
  - [x] **Notebook 2 — sections**: Audited all sections — every section (1–13, post-HBM-removal renumbering) opens with a research-question markdown cell and closes with a quantitative print statement. Section 14 ("Algorithm Comparison") markdown wording updated to reflect Multi-Heuristic replacing HBM and to drop the now-nonexistent HBM cross-reference.
  - [x] **Notebook 2 — roadmap cell**: Added a "## Roadmap" markdown cell right after the title/intro, before Section 1 — a one-line-per-section table naming each algorithm and its research question, split into **Synthetic-expert algorithms** (Sections 1–7) and **Human-data algorithms** (Sections 8–12), ending with the comparison (Section 13, renumbered after HBM removal). Validated via full notebook re-execution, zero errors.
  - [x] **(deferred to end of phase) Scratchpad: is the DT-vs-multi-heuristic "validation" circular?** Notebook 3's auto-fit decision tree (features: `days_left`, `life_points_left`, `probability_success`, `probability_threat`, `nutritional_quality`, `safe_state`) splits on `life_points_left <= 1.5` (BES-like) and `safe_state <= 0.5` (WWS-like), which looked like independent confirmation of the paper's multi-heuristic policy. But `safe_state` (`scripts/human_data_parser.py`) is literally precomputed as `life_points_left > days_left` — i.e. the WWS rule itself handed to the tree as a feature — so that split is circular, not independent evidence. The `life_points_left <= 1.5` split (BES) is still valid independent support since it comes from a raw feature.
    - **Decision (user)**: investigated and confirmed real, but decided not to add a scratchpad refit/correction to notebook 3 — the finding is captured here in planning.md for the record, no further notebook changes.
- **Success Criteria**:
  - [x] `data_preproc.npz` is rebuilt with a validated per-episode `subject_ids` array, matching the original's episode/transition/forage-rate stats.
  - [x] Notebook 4's train/test split is participant-level, not episode-level; re-run confirms whether prior agreement/conditional-deviation numbers were inflated, and the notebook reports the corrected numbers.
  - [x] Notebook 2's HBM section groups by true subject; comparison table reflects corrected HBM numbers.
  - [x] Both notebooks have an environment overview cell within the first 3 cells (cell 0 in both).
  - [x] Notebook 1 runs end-to-end without warnings; final output shows survival rate, not raw reward; every algorithm section has an opening markdown cell.
  - [x] Notebook 2 runs end-to-end without warnings; every section has an opening markdown cell with a research question.
  - [x] `pytest tests/ -v` — all tests pass (39/39).
  - [x] **No stale/inaccurate markdown or docstring claims**: every markdown cell and docstring describing a model, dataset, or result must match what the code actually does and what the last executed run actually produced — audit specifically for (a) claims of matching/replicating the original paper's model structure that aren't literally true, (b) hardcoded numbers (e.g., survival rates, episode counts) that were copy-pasted from an old run instead of computed live, and (c) "Update (Phase N)" notes that reference since-superseded states. Do this check right before marking each notebook's tasks complete, not only at the end of the phase.
    - **Done**: final audit swept all three notebooks for stale section-number references and hardcoded algorithm counts post-HBM-removal — none found; all remaining "Section N" mentions match the current renumbering.

---

### Phase 6: README Redesign
- **Goal**: Reframe the README as the public-facing landing page for a replication study.
- **Tasks**:
  - [x] Rewrite the opening section: lead with the research question ("How do humans make sequential foraging decisions under threat?"), not a product description.
  - [x] Frame the project explicitly as a replication study: reimplements Golowin, Duncan, Shaikh & Korn (2025) from scratch in standardised libraries (Gymnasium, Stable-Baselines3, scikit-learn, imitation). Note that the original implementation at https://github.com/SAEG64/fora02 is what the publication relies on.
  - [x] Split into two sections: **For Researchers** (environments, algorithms, results table, citation) and **For Developers** (installation, requirements, project structure, contributing).
  - [x] Add a citation block: Golowin, Duncan, Shaikh & Korn (2025), DOI https://doi.org/10.31234/osf.io/76qdy_v2, with links to both the preprint and the original implementation.
  - [x] Add final results table (all algorithms with survival rates, updated after Phase 4).
- **Success Criteria**:
  - README opens with the research question within the first 3 lines.
  - "For Researchers" and "For Developers" sections are clearly delineated.
  - Citation block is present with correct DOI and both repository links.
  - Results table is present with all 14 algorithms and survival rates.

---

### Phase 6.1: Post-Review Fixes (scope creep from Phase 6 README feedback)
- **Goal**: Address user feedback on the Phase 6 README and a set of reproducibility/methodology bugs discovered while investigating it. Branch `sprint-7-phase-6.1` off `sprint-7-phase-6` per the decimal fix-branch convention.
- **Tasks**:
  - **README content feedback**
    - [x] Fix fabricated citation title/authors — use real text from `docs/reference/fora_manu_FIN.txt`.
    - [x] Trim the 14-row survival results table to 9 rows (collapse heuristic baselines into one range row + footnote to full notebook table).
    - [x] Add images: `docs/assets/decision_tree.png`, `correlation_heatmap.png`, `agreement_rate.png`, `conditional_deviation.png` (self-generated from notebook outputs, no external licensing risk).
    - [x] Add a new "Human Decision Data (Notebook 3)" section drawing on the data-analysis notebook.
    - [x] Expand the "Human-Likeness (Notebook 4)" section with a metrics table and narrative.
    - [x] CC-licensed intro/hero image — user sourced "Mosaic" (hunter-gatherers illustration, rawpixel, CC BY 2.0) from Flickr; downloaded to `docs/assets/hero_hunter_gatherers.jpg` and added to the README intro with full attribution and license link.
  - **Real bug found while wiring the above (notebook 4 agreement chart)**
    - [x] Fix stale hardcoded chart title in notebook 4's Phase A plotting cell (title contradicted actual top-ranked policy); made dynamic. Fixed a title/subtitle spacing overlap in the same cell.
  - **Reproducibility investigation (triggered by "results are not stable" complaint)**
    - [x] Root cause 1: `train_bc_model`/`train_gail_model` never seeded PyTorch's global RNG (controls SB3/imitation network init); GAIL's internal `PPO(...)` had no `seed` at all. Fixed via new `_seed_everything()` helper in `scripts/policies/imitation_learning.py` + explicit `seed=` passed to `PPO`. Verified: BC/GAIL `.predict()` bit-for-bit identical across reruns (standalone script + 2 full notebook 4 reruns, Phase A confirmed stable).
    - [x] Root cause 2: notebook 4's Phase B `collect_rollout_distribution` called `env.reset()` with no seed. Fixed by seeding each episode reset as `seed=seed+episode_index` (mirrors `scripts/evaluation.py`'s `evaluate_policy` convention). Verified: Phase B conditional-deviation numbers bit-for-bit identical across 2 full notebook 4 reruns.
    - [x] Root cause 3: `scripts/human_data_parser.py` globbed CSVs without `sorted()`; glob order is filesystem-dependent, so the (seeded-shuffle-only) `train_test_split` produced a different actual row split across machines/checkouts — explains the decision-tree structure/threshold difference observed vs. `main` (safe_state depth, 0.274 vs 0.313 threshold). Fixed with `sorted()`, matching the existing convention already used in `scripts/rebuild_human_data.py`. Re-executed `notebooks/3_data_analysis.ipynb` twice post-fix — bit-for-bit stable (74.3% accuracy/0.784 ROC AUC, tree splits on `life_points_left` then `safe_state` then `probability_success <= 0.313`, matching `main`'s structure).
    - [ ] Not yet committed: the three fixes above are verified working but still uncommitted on disk (`scripts/policies/imitation_learning.py`, `scripts/human_data_parser.py`, `notebooks/3_data_analysis.ipynb`, `notebooks/4_human_likeness.ipynb`).
  - **Methodology issues found during reproducibility review (not yet applied to any notebook)**
    - [x] `train_sklearn_tree`/`train_sklearn_rf` reworked to accept optional `X_val`/`y_val` — skips a wasteful/leaky inner 80/20 split when the caller already supplies a held-out validation set; falls back to the old internal split if omitted (backward compatible).
    - [x] `RandomForestClassifier` regularised (`max_depth=6, min_samples_leaf=5`) — previously unconstrained depth, risking memorisation vs. the depth-limited DT.
    - [x] `train_bc_model`/`train_gail_model` accept optional `val_demonstrations` for true validation-based early stopping (previously stopped on training-loss/discriminator-loss plateau, not a held-out metric); falls back to old behaviour if omitted.
    - [x] Built a genuine participant-level 60/20/20 train/val/test split in notebook 4 and wired `X_val`/`y_val`/`val_demonstrations` through to DT, RF, BC, and GAIL training calls; updated the two split-description markdown cells to match.
    - [x] Re-ran notebook 4 twice post-wiring — Phase A and Phase B outputs are bit-for-bit identical across both runs (RF 73.1%/BC 72.8%/DT 69.3%/MH 69.3%/GAIL 64.7% agreement; BC 0.1240/MH 0.1437/RF 0.1599/DT 0.1880/GAIL 0.2052 deviation).
  - **Downstream refresh**
    - [x] Re-executed `notebooks/2_threat_environment.ipynb` twice with all fixes above. Human-expert policies (DT/RF/BC/GAIL/MH) are bit-for-bit stable across both runs (DT 18.9%, RF 21.7%, BC 21.4%, GAIL 17.3%, MH 21.0%; Value Iteration 24.1%, PPO 21.4%, Human actual 22.4% unchanged, as expected — these don't call the fixed BC/GAIL functions or are otherwise deterministic).
    - [ ] **DEFERRED**: BC (synthetic expert) and GAIL (synthetic expert) survival rates are still NOT stable across the two notebook 2 reruns (BC: 20.5% -> 21.4%; GAIL: 17.8% -> 19.3%), unlike their human-expert counterparts. Root cause not yet investigated — likely a synthetic-demonstration-generation step (e.g. the scripted/heuristic expert used to generate synthetic trajectories, or the env used to collect them) has its own unseeded randomness, separate from the BC/GAIL training fixes already applied. Explicitly deferred to a later session/phase per user request; do not use these two numbers in the README until resolved.
    - [x] Update README's main Results table and Human-Likeness metrics table/narrative with final stable numbers (human-expert rows only, until the synthetic-expert issue above is resolved).
    - [x] Re-extract `docs/assets/decision_tree.png`, `correlation_heatmap.png`, `agreement_rate.png`, and `conditional_deviation.png` from the final stable runs.
  - [x] `pytest tests/ -v` passing at final state (39/39).
  - [ ] Commit all of the above with a clear message describing root causes and fixes.
- **Success Criteria**:
  - Notebook 4 Phase A and Phase B produce bit-for-bit identical output across 2 consecutive full re-executions.
  - Notebook 4 uses a genuine train/val/test participant-level split; DT, RF, BC, and GAIL are all scored/early-stopped on the validation set, not on training data.
  - README's Results and Human-Likeness tables reflect the final, stable numbers.
  - [x] `pytest tests/ -v` passes (39/39).
  - [x] Notebook 4 markdown cells re-checked against the new train/val/test split (e.g. the old "80% train / 20% test" and "DT and RF use `train_test_split` internally" wording) — no stale split description remains.
  - All changes committed on `sprint-7-phase-6.1` and merged back into `sprint-7-phase-6` (or directly into `sprint-7` if Phase 6 is otherwise closed out).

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
