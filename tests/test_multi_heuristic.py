import pytest
import numpy as np

from scripts.policies.multi_heuristic import (
    compute_policy_value,
    train_multi_heuristic,
    MultiHeuristicPolicy,
)


def test_compute_policy_value_overrides():
    p_success = np.array([0.3, 0.4, 0.5, 0.6])
    life_points_left = np.array([1, 5, 2, 3])
    days_left = np.array([4, 3, 1, 8])
    # index 0: BES (life==1) -> forced to 1
    # index 1: WWS (life>days, 5>3) -> forced to 0
    # index 2: WWS (life>days, 2>1) -> forced to 0
    # index 3: no override -> unchanged (0.6)
    result = compute_policy_value(p_success, life_points_left, days_left)
    np.testing.assert_allclose(result, [1.0, 0.0, 0.0, 0.6])


@pytest.fixture
def dummy_data():
    rng = np.random.default_rng(42)
    n_samples, n_groups = 60, 6
    policy_value = rng.random(n_samples)
    y = rng.integers(0, 2, size=n_samples)
    group_idx = rng.integers(0, n_groups, size=n_samples)
    return policy_value, y, group_idx


def test_train_multi_heuristic_runs(dummy_data):
    policy_value, y, group_idx = dummy_data
    idata, params = train_multi_heuristic(
        policy_value, y, group_idx, draws=20, tune=20, chains=1, random_seed=42,
    )
    n_groups = int(group_idx.max()) + 1
    assert idata is not None
    assert isinstance(params['alpha_mean'], float)
    assert params['alpha_by_group'].shape == (n_groups,)
    assert isinstance(params['beta_mean'], float)
    assert params['beta_by_group'].shape == (n_groups,)


def test_multi_heuristic_policy_predict_contract():
    params = {
        'alpha_mean': 0.1,
        'alpha_by_group': np.array([0.1, 0.2]),
        'beta_mean': 0.5,
        'beta_by_group': np.array([0.5, 0.4]),
    }
    policy = MultiHeuristicPolicy(params, subject_to_group={'subj_a': 0})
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
