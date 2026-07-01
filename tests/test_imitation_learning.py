import pytest
import numpy as np
import gymnasium as gym
import foragym

from stable_baselines3.common.vec_env import DummyVecEnv
from imitation.data.types import Trajectory
from imitation.data.wrappers import RolloutInfoWrapper

from scripts.policies.imitation_learning import (
    train_bc_model,
    train_gail_model,
    train_ppo_model,
    train_sklearn_tree,
    train_sklearn_rf
)

@pytest.fixture
def dummy_venv():
    # Use a simple environment for quick testing
    def make_env():
        env = gym.make("foragym:foragym/ForaGym-v0")
        env = gym.wrappers.FlattenObservation(env)
        return RolloutInfoWrapper(env)
    return DummyVecEnv([make_env])

@pytest.fixture
def dummy_trajectories(dummy_venv):
    # Create 2 tiny mock trajectories
    obs_dim = dummy_venv.observation_space.shape
    act_dim = dummy_venv.action_space.shape
    
    # Just generic mock obs and acts matching the space
    obs1 = np.array([dummy_venv.observation_space.sample() for _ in range(5)])
    acts1 = np.array([dummy_venv.action_space.sample() for _ in range(4)])
    
    obs2 = np.array([dummy_venv.observation_space.sample() for _ in range(5)])
    acts2 = np.array([dummy_venv.action_space.sample() for _ in range(4)])
    
    traj1 = Trajectory(obs=obs1, acts=acts1, infos=[{}]*4, terminal=True)
    traj2 = Trajectory(obs=obs2, acts=acts2, infos=[{}]*4, terminal=True)
    return [traj1, traj2]

@pytest.fixture
def dummy_xy():
    X = np.random.rand(100, 5)
    y = np.random.randint(0, 2, size=(100,))
    return X, y

def test_train_bc_model(dummy_venv, dummy_trajectories):
    # Train for just 1 epoch to verify it runs without errors
    bc_trainer = train_bc_model(dummy_venv, dummy_trajectories, n_epochs=1, batch_size=2)
    assert bc_trainer is not None

def test_train_bc_model_early_stopping(dummy_venv, dummy_trajectories):
    # With an aggressive patience of 1, training on a tiny fixed dataset should
    # stop well before the full epoch budget without raising.
    bc_trainer = train_bc_model(
        dummy_venv, dummy_trajectories, n_epochs=50, batch_size=2,
        early_stopping=True, patience=1,
    )
    assert bc_trainer is not None

def test_train_gail_model(dummy_venv, dummy_trajectories):
    # Train for one round (2048 timesteps default)
    gail_trainer, learner = train_gail_model(
        dummy_venv, 
        dummy_trajectories, 
        total_timesteps=2048, 
        demo_batch_size=2,
        gen_replay_buffer_capacity=2048,
        early_stopping=False,
    )
    assert gail_trainer is not None
    assert learner is not None

def test_train_ppo_model(dummy_venv):
    model = train_ppo_model(dummy_venv, total_timesteps=256, early_stopping=False)
    assert model is not None

def test_train_sklearn_tree(dummy_xy):
    X, y = dummy_xy
    model, X_test, y_test = train_sklearn_tree(X, y)
    assert model is not None
    assert len(X_test) > 0
    
def test_train_sklearn_rf(dummy_xy):
    X, y = dummy_xy
    model, X_test, y_test = train_sklearn_rf(X, y, n_estimators=2)
    assert model is not None
    assert len(X_test) > 0
