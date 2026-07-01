import numpy as np
import pymc as pm


def train_hierarchical_bayesian(
    X, y, group_idx,
    draws=300, tune=300, chains=2, target_accept=0.9, random_seed=42,
):
    """
    Fits a hierarchical (multilevel) Bayesian logistic regression, following the
    group-level logistic-regression structure used in the original replication study
    (Golowin, Duncan, Shaikh & Korn, 2025; https://github.com/SAEG64/fora02,
    `model_comparison_hierarchical.py`): non-centred group-level intercept/slopes with
    per-group random offsets, and a Bernoulli likelihood with a logit link.

    NOTE (documented limitation): `data/data_preproc.npz` does not preserve per-subject
    IDs (see docs/planning.md Phase 5, "train/test split audit"), so genuine per-subject
    random effects cannot be fit here. As a pragmatic stand-in, `group_idx` groups
    samples by *episode* rather than by participant. This still yields a valid
    multilevel model (partial pooling across episodes), but is not literally
    "per-subject" as in the original paper. Revisit once subject boundaries are
    recovered in Phase 5.

    Args:
        X (np.ndarray): Feature matrix, shape (n_samples, n_features).
        y (np.ndarray): Binary action labels, shape (n_samples,).
        group_idx (np.ndarray): Integer group (episode) index per sample, shape (n_samples,).
        draws, tune, chains, target_accept, random_seed: PyMC sampling settings.

    Returns:
        idata (arviz.InferenceData): The fitted posterior trace.
        alpha_mean (float): Posterior mean of the group-level intercept (mu_alpha).
        beta_mean (np.ndarray): Posterior mean of the group-level slopes (mu_beta_feat),
            shape (n_features,).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    group_idx = np.asarray(group_idx, dtype=np.int64)
    n_features = X.shape[1]
    n_groups = int(group_idx.max()) + 1

    with pm.Model():
        mu_alpha = pm.Normal('mu_alpha', mu=0, sigma=1)
        sigma_alpha = pm.Exponential('sigma_alpha', 1)
        alpha_offset = pm.Normal('alpha_offset', mu=0, sigma=1, shape=n_groups)
        alpha = mu_alpha + sigma_alpha * alpha_offset

        mu_beta_feat = pm.Normal('mu_beta_feat', mu=0, sigma=1, shape=n_features)
        sigma_beta_feat = pm.Exponential('sigma_beta_feat', 1, shape=n_features)
        beta_offset = pm.Normal('beta_offset', mu=0, sigma=1, shape=(n_groups, n_features))
        beta = mu_beta_feat[np.newaxis, :] + sigma_beta_feat[np.newaxis, :] * beta_offset

        eta = alpha[group_idx] + pm.math.sum(beta[group_idx] * X, axis=1)
        pm.Bernoulli('y_obs', logit_p=eta, observed=y)

        idata = pm.sample(
            draws=draws, tune=tune, chains=chains, cores=chains,
            target_accept=target_accept, random_seed=random_seed,
            progressbar=False,
        )

    alpha_mean = float(idata.posterior['mu_alpha'].mean())
    beta_mean = idata.posterior['mu_beta_feat'].mean(dim=('chain', 'draw')).values

    return idata, alpha_mean, beta_mean


class HierarchicalBayesianPolicy:
    """
    Policy wrapping a fitted hierarchical Bayesian logistic regression.

    Predicts using the group-level posterior mean:
        P(forage | state) = sigmoid(alpha + beta . features)
    i.e. the population-level (mu_alpha, mu_beta_feat) parameters, ignoring
    per-group (per-episode) random offsets at inference time.
    """
    name = "HBM Human"

    def __init__(self, alpha, beta):
        self.alpha = alpha
        self.beta = np.asarray(beta)

    def predict(self, obs: dict) -> int:
        features = np.array([
            obs['days_left'] / 8.0,
            obs['life_points_left'] / 7.0,
            obs['environment'][0],
            obs['environment'][1],
            obs['environment'][2] / 2.0,
        ], dtype=np.float64)
        logit = self.alpha + np.dot(self.beta, features)
        prob = 1.0 / (1.0 + np.exp(-logit))
        return int(prob >= 0.5)
