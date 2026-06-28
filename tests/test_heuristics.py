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

def _assert_heuristic_stats(mean, std, surv):
    assert isinstance(mean, float)
    assert isinstance(std, float)
    assert isinstance(surv, float)
    assert -1.0 <= mean <= 0.0
    assert std >= 0.0
    assert 0.0 <= surv <= 100.0

def test_heuristics_v0(env_v0):
    mean, std, surv = evaluate_always_wait(env_v0, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)
    
    mean, std, surv = evaluate_always_forage(env_v0, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)
    
    mean, std, surv = evaluate_hail_mary(env_v0, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)
    
    mean, std, surv = evaluate_random(env_v0, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)

def test_heuristics_v1(env_v1):
    mean, std, surv = evaluate_always_wait(env_v1, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)
    
    mean, std, surv = evaluate_always_forage(env_v1, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)
    
    mean, std, surv = evaluate_hail_mary(env_v1, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)
    
    mean, std, surv = evaluate_random(env_v1, num_episodes=200)
    _assert_heuristic_stats(mean, std, surv)
