import logging

import numpy as np
import pymc as pm

# Feature order used throughout this codebase (see data_preproc.npz / notebook cells):
#   0: days_left, 1: life_points_left, 2: p_succ_uncorrected, 3: r_threat, 4: gain_if_succ
# Focal features get genuine per-participant random slopes, matching the two focal
# predictors (p_gain, r_threat) randomized in the original replication study
# (Golowin, Duncan, Shaikh & Korn, 2025; https://github.com/SAEG64/fora02,
# `mechanisms_feature_recombination.py`). The remaining features are fixed
# (population-level only), matching how the original treats its non-focal predictors.
FOCAL_FEATURE_IDX = (2, 3)   # p_succ_uncorrected, r_threat
FIXED_FEATURE_IDX = (0, 1, 4)  # days_left, life_points_left, gain_if_succ


def train_hierarchical_bayesian(
    X, y, group_idx,
    draws=500, tune=500, chains=4, target_accept=0.9, random_seed=42,
):
    """
    Fits a hierarchical (multilevel) Bayesian logistic regression matching the structure
    of the original replication study (Golowin, Duncan, Shaikh & Korn, 2025;
    https://github.com/SAEG64/fora02, `mechanisms_feature_recombination.py`):
      - Group-level (per-participant) random intercept.
      - Random per-participant slopes ONLY for the two focal features analogous to the
        original's `p_gain`/`r_threat` (see `FOCAL_FEATURE_IDX`); non-focal features get
        a single fixed (population-level) slope each, matching the original's treatment
        of non-focal predictors.
      - A fixed `p_succ_uncorrected x r_threat` interaction term, mirroring the original's
        `p x r` interaction. (The original also models a `condition` factor and its
        interactions; this environment has no equivalent `condition` variable, so those
        terms are legitimately absent rather than approximated.)
      - Non-centred parameterisation, `HalfNormal(1)` group-SD priors (matching the
        original), and a Bernoulli likelihood with a logit link.

    `group_idx` should index genuine participants (see `data/data_preproc.npz`'s
    `subject_ids` array, recovered in Sprint 7 Phase 5).

    Defaults use 4 chains (PyMC's own recommendation for reliable rhat/ESS diagnostics)
    -- affordable since groups are per-participant (~29 groups).

    Args:
        X (np.ndarray): Feature matrix, shape (n_samples, 5), columns ordered
            [days_left, life_points_left, p_succ_uncorrected, r_threat, gain_if_succ].
        y (np.ndarray): Binary action labels, shape (n_samples,).
        group_idx (np.ndarray): Integer subject index per sample, shape (n_samples,).
        draws, tune, chains, target_accept, random_seed: PyMC sampling settings.

    Returns:
        idata (arviz.InferenceData): The fitted posterior trace.
        params (dict): Fitted parameters needed by `HierarchicalBayesianPolicy`:
            - 'alpha_mean' (float): population-level intercept posterior mean.
            - 'alpha_by_group' (np.ndarray, shape (n_groups,)): per-subject intercepts.
            - 'beta_focal_mean' (np.ndarray, shape (2,)): population-level focal slopes.
            - 'beta_focal_by_group' (np.ndarray, shape (n_groups, 2)): per-subject focal slopes.
            - 'beta_fixed' (np.ndarray, shape (3,)): fixed (population-only) slopes.
            - 'beta_interaction' (float): fixed p_succ_uncorrected x r_threat interaction.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    group_idx = np.asarray(group_idx, dtype=np.int64)
    n_groups = int(group_idx.max()) + 1

    focal_idx = list(FOCAL_FEATURE_IDX)
    fixed_idx = list(FIXED_FEATURE_IDX)
    X_focal = X[:, focal_idx]
    X_fixed = X[:, fixed_idx]
    interaction = X[:, focal_idx[0]] * X[:, focal_idx[1]]

    # Suppress PyMC/arviz's verbose sampling-progress and convergence-diagnostic
    # log lines (duplicated as both plain prints and logging.INFO/ERROR records).
    # These are otherwise unconditionally emitted by pm.sample() regardless of
    # progressbar=False.
    for logger_name in ("pymc", "pymc.sampling.mcmc", "pymc.stats.convergence"):
        logging.getLogger(logger_name).setLevel(logging.CRITICAL)

    with pm.Model():
        # --- Random intercept ---
        mu_alpha = pm.Normal('mu_alpha', mu=0, sigma=1)
        sigma_alpha = pm.HalfNormal('sigma_alpha', sigma=1)
        alpha_offset = pm.Normal('alpha_offset', mu=0, sigma=1, shape=n_groups)
        alpha = pm.Deterministic('alpha', mu_alpha + sigma_alpha * alpha_offset)

        # --- Random focal-feature slopes (p_succ_uncorrected, r_threat) ---
        mu_beta_focal = pm.Normal('mu_beta_focal', mu=0, sigma=1, shape=2)
        sigma_beta_focal = pm.HalfNormal('sigma_beta_focal', sigma=1, shape=2)
        beta_focal_offset = pm.Normal('beta_focal_offset', mu=0, sigma=1, shape=(n_groups, 2))
        beta_focal = pm.Deterministic(
            'beta_focal', mu_beta_focal[np.newaxis, :] + sigma_beta_focal[np.newaxis, :] * beta_focal_offset
        )

        # --- Fixed (population-only) non-focal slopes + interaction ---
        beta_fixed = pm.Normal('beta_fixed', mu=0, sigma=1, shape=3)
        beta_interaction = pm.Normal('beta_interaction', mu=0, sigma=1)

        eta = (
            alpha[group_idx]
            + pm.math.sum(beta_focal[group_idx] * X_focal, axis=1)
            + pm.math.dot(X_fixed, beta_fixed)
            + beta_interaction * interaction
        )
        pm.Bernoulli('y_obs', logit_p=eta, observed=y)

        idata = pm.sample(
            draws=draws, tune=tune, chains=chains, cores=chains,
            target_accept=target_accept, random_seed=random_seed,
            progressbar=False,
        )

    post = idata.posterior
    params = {
        'alpha_mean': float(post['mu_alpha'].mean()),
        'alpha_by_group': post['alpha'].mean(dim=('chain', 'draw')).values,
        'beta_focal_mean': post['mu_beta_focal'].mean(dim=('chain', 'draw')).values,
        'beta_focal_by_group': post['beta_focal'].mean(dim=('chain', 'draw')).values,
        'beta_fixed': post['beta_fixed'].mean(dim=('chain', 'draw')).values,
        'beta_interaction': float(post['beta_interaction'].mean()),
    }

    return idata, params


class HierarchicalBayesianPolicy:
    """
    Policy wrapping a fitted hierarchical Bayesian logistic regression (see
    `train_hierarchical_bayesian`).

    If a `subject_id` is supplied in `obs` and is a subject the model was trained on,
    prediction uses that subject's genuine fitted per-participant intercept/focal-slopes
    (matching the original study's per-participant fitted predictions). Otherwise
    (subject unknown or not supplied -- e.g. when evaluating in the synthetic gym
    environment, which has no subject concept), prediction falls back to the
    population-level posterior mean, the standard hierarchical-model treatment of a
    new/unseen group.
    """
    name = "HBM Human"

    def __init__(self, params, subject_to_group=None):
        self.params = params
        self.subject_to_group = subject_to_group or {}

    def _logit(self, features, group):
        p = self.params
        if group is not None:
            alpha = p['alpha_by_group'][group]
            beta_focal = p['beta_focal_by_group'][group]
        else:
            alpha = p['alpha_mean']
            beta_focal = p['beta_focal_mean']
        focal = features[list(FOCAL_FEATURE_IDX)]
        fixed = features[list(FIXED_FEATURE_IDX)]
        interaction = features[FOCAL_FEATURE_IDX[0]] * features[FOCAL_FEATURE_IDX[1]]
        return (
            alpha
            + np.dot(beta_focal, focal)
            + np.dot(p['beta_fixed'], fixed)
            + p['beta_interaction'] * interaction
        )

    def predict(self, obs: dict) -> int:
        features = np.array([
            obs['days_left'] / 8.0,
            obs['life_points_left'] / 7.0,
            obs['environment'][0],
            obs['environment'][1],
            obs['environment'][2] / 2.0,
        ], dtype=np.float64)
        group = self.subject_to_group.get(obs.get('subject_id'))
        logit = self._logit(features, group)
        prob = 1.0 / (1.0 + np.exp(-logit))
        return int(prob >= 0.5)
