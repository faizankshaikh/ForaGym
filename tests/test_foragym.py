import pytest
import numpy as np

# API Tests
def test_foragym_simple_api(simple_env):
    obs, info = simple_env.reset()
    assert isinstance(obs, dict)
    assert isinstance(info, dict)
    assert set(obs.keys()) == {"days_left", "life_points", "field_state", "weather_type"}
    
    obs, reward, terminated, truncated, info = simple_env.step(0)
    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

def test_foragym_threat_api(threat_env):
    obs, info = threat_env.reset()
    assert isinstance(obs, dict)
    assert isinstance(info, dict)
    assert set(obs.keys()) == {"days_left", "life_points_left", "environment"}
    
    obs, reward, terminated, truncated, info = threat_env.step(0)
    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

# Logic Tests: Wait Action
def test_wait_decrements_days_and_life(simple_env, threat_env):
    # Simple env
    obs, _ = simple_env.reset()
    initial_days = obs["days_left"]
    initial_life = obs["life_points"]
    new_obs, _, _, _, _ = simple_env.step(0) # 0 = wait
    assert new_obs["days_left"] == initial_days - 1
    assert new_obs["life_points"] == initial_life - 1

    # Threat env
    obs, _ = threat_env.reset()
    initial_days = obs["days_left"]
    initial_life = obs["life_points_left"]
    new_obs, _, _, _, _ = threat_env.step(0) # 0 = wait
    assert new_obs["days_left"] == initial_days - 1
    assert new_obs["life_points_left"] == initial_life - 1

# Logic Tests: Death and Time Exhaustion
def test_death_condition(simple_env):
    simple_env.reset()
    simple_env.life_points = 1
    simple_env.days_left = 5
    _, reward, terminated, _, _ = simple_env.step(0) # Wait reduces life by 1 to 0
    assert terminated is True
    assert reward == -1.0

def test_days_exhausted_condition(simple_env):
    simple_env.reset()
    simple_env.life_points = 3
    simple_env.days_left = 1
    _, reward, terminated, _, _ = simple_env.step(0) # Wait reduces days by 1 to 0
    assert terminated is True
    assert reward == 0.0

# Encode/Decode Lossless Roundtrip
def test_encode_decode_roundtrip_simple(simple_env):
    for d in range(6):
        for lp in range(5):
            for f in range(6):
                for w in range(2):
                    enc = simple_env.encode(d, lp, f, w)
                    dec = simple_env.decode(enc)
                    assert dec == [d, lp, f, w]

def test_encode_decode_roundtrip_threat(threat_env):
    for d in range(9):
        for lp in range(7):
            for f in range(threat_env.num_forests):
                enc = threat_env.encode(d, lp, f)
                dec = threat_env.decode(enc)
                assert dec == [d, lp, f]

# Transition Matrix Validity
def test_transition_probabilities_sum(simple_env, threat_env):
    # Simple env
    for state, actions in simple_env.P.items():
        for action, transitions in actions.items():
            prob_sum = sum(t[0] for t in transitions)
            assert prob_sum <= 1.0 + 1e-6

    # Threat env
    for state, actions in threat_env.P.items():
        for action, transitions in actions.items():
            prob_sum = sum(t[0] for t in transitions)
            assert prob_sum <= 1.0 + 1e-6

# Threat Env Consequence Logic
def test_threat_consequence_logic(threat_env):
    # We construct a mock payload for consequence 0 (Left environment, Forage failed, No threat)
    payload = {
        "days_left": 5,
        "life_points_left": 5,
        "forest_type": 0,
        "forest_quality_left": 0.2,
        "threat_encounter_left": 0.1,
        "nutritional_quality_left": 1.0,
        "forest_quality_right": 0.8,
        "threat_encounter_right": 0.5,
        "nutritional_quality_right": 1.0,
        "action": 1,
        "consequence_id": 0 # Left env, fail, no threat
    }
    
    result = threat_env._get_consequences(payload)
    prob, new_state, reward, done = result
    
    # Probability = (1 - forest_quality_left) * (1 - threat_encounter_left) / 2
    expected_prob = ((1 - 0.2) * (1 - 0.1)) / 2.0
    assert pytest.approx(prob) == expected_prob
    
    # New state decoding
    d, lp, f = threat_env.decode(new_state)
    assert d == 4 # days_left - 1
    assert lp == 3 # life_points_left - 2 (Forage fail costs 2 life points)
    assert not done

    # Consequence 2 (Left env, Forage Success, No threat)
    payload["consequence_id"] = 2
    result = threat_env._get_consequences(payload)
    prob, new_state, reward, done = result
    
    expected_prob = (0.2 * (1 - 0.1)) / 2.0
    assert pytest.approx(prob) == expected_prob
    
    d, lp, f = threat_env.decode(new_state)
    assert d == 4
    assert lp == 6 # life_points_left + nutrition (5 + 1)
    
    # Consequence 4 (Left env, Forage Fail, Threat Encountered)
    payload["consequence_id"] = 4
    result = threat_env._get_consequences(payload)
    prob, new_state, reward, done = result
    
    expected_prob = 0.1 / 2.0
    assert pytest.approx(prob) == expected_prob
    
    d, lp, f = threat_env.decode(new_state)
    assert d == 4
    assert lp == 2 # life_points_left - 3 (Threat encounter costs 3 life points)

def test_deterministic_reset(simple_env, threat_env):
    obs1, _ = simple_env.reset(seed=42)
    obs2, _ = simple_env.reset(seed=42)
    
    assert obs1["days_left"] == obs2["days_left"]
    assert obs1["life_points"] == obs2["life_points"]
    assert obs1["weather_type"] == obs2["weather_type"]
    np.testing.assert_array_equal(obs1["field_state"], obs2["field_state"])
    
    obs1, _ = threat_env.reset(seed=42)
    forest_type1 = threat_env.forest_type
    obs2, _ = threat_env.reset(seed=42)
    forest_type2 = threat_env.forest_type
    
    assert obs1["days_left"] == obs2["days_left"]
    assert obs1["life_points_left"] == obs2["life_points_left"]
    np.testing.assert_array_equal(obs1["environment"], obs2["environment"])
    assert forest_type1 == forest_type2

def test_death_condition_threat_env(threat_env):
    threat_env.reset()
    threat_env.life_points_left = 1
    _, reward, terminated, _, _ = threat_env.step(0)
    assert terminated is True
    assert reward == -1.0

def test_post_termination_step_guard_threat_env(threat_env):
    threat_env.days_left = 0
    # Before the fix, step(0) would raise AttributeError because self.reward was not initialized
    obs, reward, terminated, truncated, info = threat_env.step(0)
    assert terminated is True
    assert isinstance(obs, dict)
    assert isinstance(reward, float)
    assert isinstance(info, dict)

def test_items_csv_schema(threat_env):
    import importlib.resources
    import pandas as pd
    items_path = str(importlib.resources.files("foragym.data").joinpath("items_with_threat.csv"))
    df = pd.read_csv(items_path)
    expected_columns = [
        "forest_type", "forest_quality_left", "nutritional_quality_left", 
        "threat_encounter_left", "forest_quality_right", 
        "nutritional_quality_right", "threat_encounter_right"
    ]
    assert list(df.columns) == expected_columns
    assert len(df) == threat_env.num_forests
    for col in expected_columns:
        if "forest_quality" in col or "threat_encounter" in col:
            assert df[col].min() >= 0.0
            assert df[col].max() <= 1.0
