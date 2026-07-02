import pytest
import numpy as np

from scripts.policies.hierarchical_bayesian import (
    train_hierarchical_bayesian,
    HierarchicalBayesianPolicy,
)


@pytest.fixture
def dummy_data():
    rng = np.random.default_rng(42)
    n_samples, n_features, n_groups = 60, 5, 6
    X = rng.random((n_samples, n_features))
    y = rng.integers(0, 2, size=n_samples)
    group_idx = rng.integers(0, n_groups, size=n_samples)
    return X, y, group_idx


def test_train_hierarchical_bayesian_runs(dummy_data):
    X, y, group_idx = dummy_data
    idata, params = train_hierarchical_bayesian(
        X, y, group_idx, draws=20, tune=20, chains=1, random_seed=42,
    )
    n_groups = int(group_idx.max()) + 1
    assert idata is not None
    assert isinstance(params['alpha_mean'], float)
    assert params['alpha_by_group'].shape == (n_groups,)
    assert params['beta_focal_mean'].shape == (2,)
    assert params['beta_focal_by_group'].shape == (n_groups, 2)
    assert params['beta_fixed'].shape == (3,)
    assert isinstance(params['beta_interaction'], float)


def test_hierarchical_bayesian_policy_predict_contract():
    params = {
        'alpha_mean': 0.1,
        'alpha_by_group': np.array([0.1, 0.2]),
        'beta_focal_mean': np.array([0.5, -0.5]),
        'beta_focal_by_group': np.array([[0.5, -0.5], [0.4, -0.6]]),
        'beta_fixed': np.array([0.2, 0.1, -0.1]),
        'beta_interaction': 0.05,
    }
    policy = HierarchicalBayesianPolicy(params, subject_to_group={'subj_a': 0})
    obs = {
        "days_left": 4,
        "life_points_left": 3,
        "environment": np.array([0.5, 0.5, 1.0]),
    }
    action = policy.predict(obs)
    assert isinstance(action, int)
    assert action in (0, 1)

    # Known subject should use per-group fitted effects, not the population mean.
    obs_known = dict(obs, subject_id='subj_a')
    action_known = policy.predict(obs_known)
    assert action_known in (0, 1)
