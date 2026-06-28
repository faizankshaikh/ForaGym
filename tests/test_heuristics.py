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

def test_heuristics_v0(env_v0):
    # Just run 2 episodes to verify they don't crash and return valid types
    mean, std, surv = evaluate_always_wait(env_v0, num_episodes=2)
    assert isinstance(mean, float)
    assert isinstance(std, float)
    assert isinstance(surv, float)
    
    mean, std, surv = evaluate_always_forage(env_v0, num_episodes=2)
    assert isinstance(mean, float)
    
    mean, std, surv = evaluate_hail_mary(env_v0, num_episodes=2)
    assert isinstance(mean, float)
    
    mean, std, surv = evaluate_random(env_v0, num_episodes=2)
    assert isinstance(mean, float)

def test_heuristics_v1(env_v1):
    # Verify heuristics work on the threat environment
    mean, std, surv = evaluate_always_wait(env_v1, num_episodes=2)
    assert isinstance(mean, float)
    assert isinstance(std, float)
    assert isinstance(surv, float)
    
    mean, std, surv = evaluate_always_forage(env_v1, num_episodes=2)
    assert isinstance(mean, float)
    
    mean, std, surv = evaluate_hail_mary(env_v1, num_episodes=2)
    assert isinstance(mean, float)
    
    mean, std, surv = evaluate_random(env_v1, num_episodes=2)
    assert isinstance(mean, float)
