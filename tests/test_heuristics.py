import pytest
import gymnasium as gym
import foragym

from agents.heuristics import (
    evaluate_always_wait, 
    evaluate_always_forage, 
    evaluate_hail_mary, 
    evaluate_random
)

@pytest.fixture
def env_v0():
    return gym.make("foragym:foragym/ForaGym-v0")

@pytest.fixture
def env_v1():
    return gym.make("foragym:foragym/ForaGym-v1", render_mode=None)

def _assert_heuristic_stats(res):
    assert isinstance(res.mean_reward, float)
    assert isinstance(res.std_reward, float)
    assert isinstance(res.survival_rate, float)
    assert -1.0 <= res.mean_reward <= 0.0
    assert res.std_reward >= 0.0
    assert 0.0 <= res.survival_rate <= 100.0
    assert isinstance(res.num_episodes_run, int)
    assert isinstance(res.converged, bool)

def test_heuristics_v0(env_v0):
    res = evaluate_always_wait(env_v0, num_episodes=200)
    _assert_heuristic_stats(res)
    
    res = evaluate_always_forage(env_v0, num_episodes=200)
    _assert_heuristic_stats(res)
    
    res = evaluate_hail_mary(env_v0, num_episodes=200)
    _assert_heuristic_stats(res)
    
    res = evaluate_random(env_v0, num_episodes=200)
    _assert_heuristic_stats(res)

def test_heuristics_v1(env_v1):
    res = evaluate_always_wait(env_v1, num_episodes=200)
    _assert_heuristic_stats(res)
    
    res = evaluate_always_forage(env_v1, num_episodes=200)
    _assert_heuristic_stats(res)
    
    res = evaluate_hail_mary(env_v1, num_episodes=200)
    _assert_heuristic_stats(res)
    
    res = evaluate_random(env_v1, num_episodes=200)
    _assert_heuristic_stats(res)
