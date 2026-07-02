import logging

import numpy as np
import pymc as pm


def compute_policy_value(p_success, life_points_left, days_left):
    """
    Computes the original paper's "multi-heuristic policy" scalar (Golowin, Duncan,
    Shaikh & Korn, 2025; manuscript lines 356-361): `p_success` (our
    `p_succ_uncorrected`), overridden in states that "obviate the task's trade-off":
      - If `life_points_left == 1`: forced to 1 (binary energy state, BES -- must forage).
      - If `life_points_left > days_left`: forced to 0 (wait-when-safe, WWS -- can
        survive on remaining days alone, so it's safe to wait).

    This is the paper's best-supported behavioural model (Bayesian model comparison,
    protected exceedance probability = 0.98 vs. 9 other candidate heuristics/policies).
    Unlike our (retained but unused) `HierarchicalBayesianPolicy`, this is a single
    scalar predictor, not a multi-feature regression -- matching how the paper
    explicitly avoided a multivariate model here ("we created a single model based on
    multivariate considerations and used only univariate logistic regression").

    Args:
        p_success, life_points_left, days_left: array-like or scalar, same shape.

    Returns:
        np.ndarray (or scalar): the multi-heuristic policy value(s), same shape as input.
    """
    policy_value = np.array(p_success, dtype=np.float64, copy=True)
    life_points_left = np.asarray(life_points_left)
    days_left = np.asarray(days_left)
    policy_value = np.where(life_points_left == 1, 1.0, policy_value)          # BES
    policy_value = np.where(life_points_left > days_left, 0.0, policy_value)   # WWS
    return policy_value


def train_multi_heuristic(
    policy_value, y, group_idx,
    draws=1000, tune=1000, chains=4, target_accept=0.9, random_seed=42,
):
    """
    Fits a hierarchical (partial-pooling) Bayesian logistic regression on the single
    `compute_policy_value` scalar as its only predictor.

    The paper's own headline model-comparison procedure (manuscript section 4.6) fits
    this scalar via a *separate, non-pooled* univariate logistic regression per
    participant, then aggregates model evidence across participants via
    Bayes-factor/PEP -- it is not a hierarchical regression at all. We deliberately
    adapt it into a hierarchical model instead (partial pooling across participants),
    because our policy needs to generalise: it must produce sensible predictions for
    held-out/unseen participants and for the synthetic gym environment (which has no
    subject concept), neither of which the paper's per-subject-only procedure supports.

    The hierarchical structure itself (random intercept, random slope for the single
    predictor, non-centred parameterisation, `Exponential(1)` group-SD priors,
    `chains=4, draws=1000, tune=1000, target_accept=0.9`) mirrors the single-predictor
    (`n_features == 1`) branch of the original codebase's
    `docs/reference/fora02/model_comparison_hierarchical.py` -- the same code pattern
    that repository uses for every single-scalar-predictor model in its comparison.

    Args:
        policy_value (np.ndarray): Output of `compute_policy_value`, shape (n_samples,).
        y (np.ndarray): Binary action labels, shape (n_samples,).
        group_idx (np.ndarray): Integer subject index per sample, shape (n_samples,).
        draws, tune, chains, target_accept, random_seed: PyMC sampling settings.

    Returns:
        idata (arviz.InferenceData): The fitted posterior trace.
        params (dict): Fitted parameters needed by `MultiHeuristicPolicy`:
            - 'alpha_mean' (float): population-level intercept posterior mean.
            - 'alpha_by_group' (np.ndarray, shape (n_groups,)): per-subject intercepts.
            - 'beta_mean' (float): population-level slope posterior mean.
            - 'beta_by_group' (np.ndarray, shape (n_groups,)): per-subject slopes.
    """
    policy_value = np.asarray(policy_value, dtype=np.float64)
    y = np.asarray(y)
    group_idx = np.asarray(group_idx, dtype=np.int64)
    n_groups = int(group_idx.max()) + 1

    # Suppress PyMC/arviz's verbose sampling-progress and convergence-diagnostic log
    # lines (see hierarchical_bayesian.py for the same pattern).
    for logger_name in ("pymc", "pymc.sampling.mcmc", "pymc.stats.convergence"):
        logging.getLogger(logger_name).setLevel(logging.CRITICAL)

    with pm.Model():
        mu_alpha = pm.Normal('mu_alpha', mu=0, sigma=1)
        sigma_alpha = pm.Exponential('sigma_alpha', 1)
        alpha_offset = pm.Normal('alpha_offset', mu=0, sigma=1, shape=n_groups)
        alpha = pm.Deterministic('alpha', mu_alpha + sigma_alpha * alpha_offset)

        mu_beta = pm.Normal('mu_beta', mu=0, sigma=1)
        sigma_beta = pm.Exponential('sigma_beta', 1)
        beta_offset = pm.Normal('beta_offset', mu=0, sigma=1, shape=n_groups)
        beta = pm.Deterministic('beta', mu_beta + sigma_beta * beta_offset)

        eta = alpha[group_idx] + beta[group_idx] * policy_value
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
        'beta_mean': float(post['mu_beta'].mean()),
        'beta_by_group': post['beta'].mean(dim=('chain', 'draw')).values,
    }

    return idata, params


class MultiHeuristicPolicy:
    """
    Policy wrapping a fitted hierarchical Bayesian logistic regression over the
    original paper's "multi-heuristic policy" scalar (see `compute_policy_value`,
    `train_multi_heuristic`).

    If a `subject_id` is supplied in `obs` and is a subject the model was trained on,
    prediction uses that subject's fitted per-participant intercept/slope. Otherwise
    (unknown/unseen subject, or no subject concept -- e.g. the synthetic gym
    environment), prediction falls back to the population-level posterior mean.
    """
    name = "Multi-Heuristic (Human)"

    def __init__(self, params, subject_to_group=None):
        self.params = params
        self.subject_to_group = subject_to_group or {}

    def predict(self, obs: dict) -> int:
        policy_value = compute_policy_value(
            obs["environment"][0], obs["life_points_left"], obs["days_left"],
        )
        group = self.subject_to_group.get(obs.get("subject_id"))
        p = self.params
        if group is not None:
            alpha = p['alpha_by_group'][group]
            beta = p['beta_by_group'][group]
        else:
            alpha = p['alpha_mean']
            beta = p['beta_mean']
        logit = alpha + beta * policy_value
        prob = 1.0 / (1.0 + np.exp(-logit))
        return int(prob >= 0.5)
