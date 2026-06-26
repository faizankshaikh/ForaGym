import pytest
import numpy as np
from foragym.envs.foragym_simple import ForaGym
from foragym.envs.foragym_with_threat import ForaGym_with_threat

def test_foragym_simple_api():
    env = ForaGym()
    obs, info = env.reset()
    
    assert isinstance(obs, dict)
    assert isinstance(info, dict)
    assert "days_left" in obs
    assert "life_points" in obs
    assert "field_state" in obs
    assert "weather_type" in obs
    
    obs, reward, terminated, truncated, info = env.step(0)
    
    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

def test_foragym_threat_api():
    env = ForaGym_with_threat()
    obs, info = env.reset()
    
    assert isinstance(obs, dict)
    assert isinstance(info, dict)
    assert "days_left" in obs
    assert "life_points_left" in obs
    assert "environment" in obs
    
    obs, reward, terminated, truncated, info = env.step(0)
    
    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

def test_foragym_simple_logic():
    env = ForaGym()
    obs, _ = env.reset()
    
    initial_days = obs["days_left"]
    
    # Wait action
    new_obs, _, _, _, _ = env.step(0)
    
    # Waiting should decrement days left by 1
    assert new_obs["days_left"] == initial_days - 1
