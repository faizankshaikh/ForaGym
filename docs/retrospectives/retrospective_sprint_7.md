# Sprint 7 Retrospective

## Goal
Complete the human-policy suite (RF, GAIL, HBM), polish notebooks 1–2 into self-contained scientific narratives, redesign the README as a replication study landing page, and deliver notebook 4 — the final planned research artifact — measuring behavioral fidelity of all human-trained policies against actual human decision-making.

---

## What Went Well

- **Notebook 4 (Human-Likeness) shipped as designed.** Both phases — action agreement rate and per-state conditional deviation vs. survival rate — were implemented, validated, and iterated on twice (participant-level split audit in Phase 5, then again with a genuine train/val/test split in Phase 6.1). The final metric produced a real finding: BC has the lowest (best) conditional deviation (0.124) despite RF having a slightly higher agreement rate, reversing an earlier provisional conclusion.

- **The Phase 5 correctness audit caught a genuinely serious data bug before it shipped.** `data_preproc.npz` turned out to be built from only 15 of 29 available participant CSVs, with no discoverable rationale, and had no subject-ID field at all — meaning notebook 4's original 80/20 split could leak a participant's episodes across train/test. Rebuilding the dataset from all 29 raw CSVs with real `subject_ids` and re-splitting at the participant level was the single highest-leverage fix of the sprint, and it was caught by deliberately treating "provisional" results as provisional rather than shipping them.

- **The HBM saga was handled with intellectual honesty rather than silently patched.** When the Phase 5 "fidelity fix" to `HierarchicalBayesianPolicy` was itself discovered to be based on the wrong reference script, and the actual manuscript-supported model turned out to be a completely different (non-hierarchical-regression, override-rule-based) "multi-heuristic" model, the agent did not keep patching the wrong abstraction — it implemented the real model as a new policy (`multi_heuristic.py`) and left `hierarchical_bayesian.py` in place but excluded from analysis, with the reasoning documented in `docs/planning.md` rather than hidden.

- **The reproducibility investigation in Phase 6.1 found three independent, non-obvious root causes** (unseeded PyTorch RNG in BC/GAIL, unseeded `env.reset()` in Phase B rollout collection, unsorted `glob()` feeding a shuffle-only-seeded `train_test_split`) triggered by a single user complaint ("results are not stable"). All three were fixed and verified via repeated bit-for-bit reruns rather than a single spot-check.

- **User-driven methodology critique produced real improvements, not just documentation changes.** Three sharp user questions in one message ("why split twice in tree models", "aren't 1k trees overfitting", "shouldn't early stopping be on val data") each led to a genuine code fix (`X_val`/`y_val` params, RF regularization, `val_demonstrations`-based early stopping) rather than a defensive explanation.

---

## What Went Wrong

- **Low-cost/earlier-phase work again required a dedicated audit phase to catch silent correctness bugs**, echoing Sprint 6's retrospective note. Root causes this time: an undiscoverable data-subsetting decision baked into `data_preproc.npz`, a model-fidelity claim in notebook 2's markdown that wasn't actually true of the code, and a circular "independent validation" (the decision tree's `safe_state` feature was itself precomputed from the WWS rule it was said to confirm). None of these were caught until a dedicated review pass — they should ideally be caught at the moment a docstring/markdown claim is written, by checking it against the code same-session.

- **Reproducibility across reruns was never verified until a user complained about it, well after Phase 4–6 had already reported specific numbers.** BC/GAIL survival rates and the decision tree structure differed from `main` for three independent unseeded-RNG reasons that had been present since early in the sprint. Bit-for-bit rerun verification should have been a standing habit from the first notebook re-execution, not introduced reactively in Phase 6.1.

- **A known instability (synthetic-expert BC/GAIL in notebook 2) remains unresolved and was explicitly deferred.** The human-expert counterparts of the same functions are stable, so the bug is specific to synthetic-demonstration generation, not the already-fixed training code — but the root cause was never investigated this sprint due to time/priority tradeoffs.

- **Scope crept substantially past the original Phase 6 (README redesign) plan.** What was meant to be a README polish pass turned into a full Phase 6.1 covering three reproducibility root causes, four methodology fixes, and a participant-level train/val/test split rebuild. The planning doc was not updated in real time as this scope crept in, leading the user to explicitly ask to "pause and take a step back" mid-sprint to get a clear picture of outstanding work — this should have been kept current incrementally instead of requiring a manual reorganization request.

- **The sprint's branch-per-phase discipline broke down slightly at the end.** Phase 6.1 was originally planned as its own branch off `sprint-7-phase-6` per the decimal-branch convention, but was ultimately committed directly onto `sprint-7-phase-6` on the user's explicit instruction ("we can commit directly in this branch, don't need to create 6.1") — a reasonable call given the single-session, single-reviewer nature of the work, but a deviation from the documented workflow that should be an explicit, intentional exception rather than a norm.

---

## Deferred Items

- **BC (synthetic expert) and GAIL (synthetic expert) survival rate instability in notebook 2.** Not reproducible bit-for-bit across reruns (BC: 20.5% → 21.4%; GAIL: 17.8% → 19.3%), unlike their now-fixed human-expert counterparts. Root cause not investigated — likely unseeded randomness in synthetic-demonstration generation (scripted/heuristic expert or the collection env), separate from the BC/GAIL training-seed fixes already applied. Do not use these two numbers in any published table until resolved.

- **`HierarchicalBayesianPolicy` (`scripts/policies/hierarchical_bayesian.py`) retained but unused.** Excluded from both notebooks' analysis after the multi-heuristic model was identified as the paper's actual best-supported model. Not deleted in case a future sprint wants a genuine hierarchical-regression comparison point, but it should not be presented as replicating any specific published result.

- **Exploratory experiments archive** — https://drive.google.com/drive/folders/18GcgCzWF4-cvsjeaObZo6Kid2kLy1uj4 — still unreviewed; carried forward from Sprint 6.

- **UI/UX** — deferred indefinitely (reaffirmed this sprint; the notebook suite remains the primary research artifact).

- **Project status: entering maintenance mode.** Notebook 4 was the last planned research artifact per the Sprint 6 retrospective. Absent a new research question, Sprint 8 (if any) should focus on resolving the deferred synthetic-expert instability and routine maintenance rather than new features.

---

## Guidance for Next Sprint

- If a new sprint starts, its first task should be investigating the deferred synthetic-expert BC/GAIL instability in notebook 2 — it's a known bug with a narrow, already-diagnosed scope (synthetic demonstration generation), making it a good low-risk starting point.
- Adopt bit-for-bit rerun verification as a standing habit for any notebook touching a trained model or a random split, from the first execution rather than only after a user-reported instability.
- Update `docs/planning.md` incrementally as scope creeps in-session, rather than deferring the reorganization until the user has to explicitly ask for a status recap.
- When a markdown cell or docstring claims a result matches or replicates an external model/paper, verify that claim line-by-line against the actual code in the same session it's written, not in a later dedicated audit phase.
- Treat "provisional" results (i.e. anything computed before a known data-integrity issue is resolved) as blocking for downstream tables and reports — don't let provisional numbers propagate into a README or comparison table until the underlying data issue is closed out.
