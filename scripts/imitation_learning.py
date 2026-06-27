import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.ppo import MlpPolicy
from stable_baselines3.common.evaluation import evaluate_policy
from imitation.algorithms import bc
from imitation.algorithms.adversarial.gail import GAIL
from imitation.rewards.reward_nets import BasicRewardNet
from imitation.util.networks import RunningNorm
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def train_bc_model(venv, demonstrations, n_epochs=1000, batch_size=32, custom_logger=None):
    """
    Trains a Behavioral Cloning (BC) model using demonstrations.
    Returns the trained bc_trainer object.
    """
    rng = np.random.default_rng(0)
    bc_trainer = bc.BC(
        observation_space=venv.observation_space,
        action_space=venv.action_space,
        demonstrations=demonstrations,
        batch_size=batch_size,
        custom_logger=custom_logger,
        rng=rng,
    )
    # The progress_bar parameter is optional; omit or set depending on imitation version.
    bc_trainer.train(n_epochs=n_epochs)
    return bc_trainer


def train_gail_model(venv, demonstrations, total_timesteps=10000, demo_batch_size=64, gen_replay_buffer_capacity=2048, custom_logger=None):
    """
    Trains a Generative Adversarial Imitation Learning (GAIL) model using demonstrations.
    Returns the trained GAIL trainer and the underlying PPO learner.
    """
    learner = PPO(env=venv, policy=MlpPolicy, learning_rate=0.0003)
    reward_net = BasicRewardNet(
        venv.observation_space, venv.action_space, normalize_input_layer=RunningNorm
    )
    
    gail_trainer = GAIL(
        demonstrations=demonstrations,
        demo_batch_size=demo_batch_size,
        gen_replay_buffer_capacity=gen_replay_buffer_capacity,
        n_disc_updates_per_round=4,
        venv=venv,
        gen_algo=learner,
        reward_net=reward_net,
        allow_variable_horizon=True,
        custom_logger=custom_logger,
    )
    
    gail_trainer.train(total_timesteps)
    return gail_trainer, learner


def train_sklearn_tree(X, y, max_depth=3):
    """
    Trains a simple Decision Tree Classifier.
    Returns the fitted model.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    clf = DecisionTreeClassifier(random_state=42, max_depth=max_depth, criterion="entropy")
    model = clf.fit(X_train, y_train)
    return model, X_test, y_test

def train_sklearn_rf(X, y, n_estimators=1000):
    """
    Trains a Random Forest Classifier after normalizing features.
    Returns the fitted model.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Simple max scaling (assuming positive features, which days_left etc are)
    for i in range(X_train.shape[1]):
        max_val = X_train[:, i].max()
        if max_val > 0:
            X_train[:, i] = X_train[:, i] / max_val
            
    for i in range(X_test.shape[1]):
        max_val = X_test[:, i].max()
        if max_val > 0:
            X_test[:, i] = X_test[:, i] / max_val
            
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model = rf.fit(X_train, y_train)
    return model, X_test, y_test
