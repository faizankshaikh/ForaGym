import pytest
import gymnasium as gym
import numpy as np
import foragym
import os

from agents.value_iteration import solve_value_iteration_v0, solve_value_iteration_v1

def test_solve_value_iteration_v0():
    env = gym.make("foragym:foragym/ForaGym-v0")
    V, policy = solve_value_iteration_v0(env)
    
    # Basic assertions
    assert V is not None
    assert policy is not None
    assert len(V) == env.NUM_STATES
    assert policy.shape == (env.NUM_STATES, env.NUM_ACTIONS + 1)
    
    # Policy Regression Assertions
    # Ensure optimal policy matches original extracted mathematical output exactly
    assert np.mean(V) == pytest.approx(-0.35555559375)
    assert np.sum(policy) == pytest.approx(200.0)
    
def test_solve_value_iteration_v1():
    env = gym.make("foragym:foragym/ForaGym-v1", render_mode=None)
    V_list, policy_list = solve_value_iteration_v1(env)
    
    assert len(V_list) == env.num_forests
    assert len(policy_list) == env.num_forests
    
    for V, policy in zip(V_list, policy_list):
        assert len(V) == env.num_days * env.num_life_points
        assert policy.shape == (env.nS, env.nA + 1)
        
    # Policy Regression Assertions for the first forest
    assert np.mean(V_list[0]) == pytest.approx(-0.5633758002892989)
    assert np.sum(policy_list[0]) == pytest.approx(48.0)
