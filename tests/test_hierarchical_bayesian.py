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
    idata, alpha_mean, beta_mean = train_hierarchical_bayesian(
        X, y, group_idx, draws=20, tune=20, chains=1, random_seed=42,
    )
    assert idata is not None
    assert isinstance(alpha_mean, float)
    assert beta_mean.shape == (X.shape[1],)


def test_hierarchical_bayesian_policy_predict_contract():
    policy = HierarchicalBayesianPolicy(alpha=0.1, beta=np.array([0.5, -0.5, 0.2, 0.1, -0.1]))
    obs = {
        "days_left": 4,
        "life_points_left": 3,
        "environment": np.array([0.5, 0.5, 1.0]),
    }
    action = policy.predict(obs)
    assert isinstance(action, int)
    assert action in (0, 1)
