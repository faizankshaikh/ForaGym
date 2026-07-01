import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.ppo import MlpPolicy
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnNoModelImprovement
from imitation.algorithms import bc
from imitation.algorithms.adversarial.gail import GAIL
from imitation.rewards.reward_nets import BasicRewardNet
from imitation.util.networks import RunningNorm
from imitation.util import logger as imit_logger
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class _EarlyStop(Exception):
    """Internal signal used to break out of a training loop early."""


def _capture_logger_values(logger):
    """
    Wraps `logger.record` so recorded values are also stashed in a plain dict,
    letting us read the latest metrics for early-stopping checks without
    depending on when/whether the logger's output formatters flush them.
    Returns the dict that will be kept up to date.
    """
    captured = {}
    orig_record = logger.record

    def _record_and_capture(key, val, exclude=None):
        captured[key] = val
        orig_record(key, val, exclude)

    logger.record = _record_and_capture
    return captured


def train_bc_model(
    venv, demonstrations, n_epochs=1000, batch_size=32, custom_logger=None,
    early_stopping=True, patience=10, min_delta=1e-4,
):
    """
    Trains a Behavioral Cloning (BC) model using demonstrations.

    If `early_stopping` is True (default), training stops once `bc/loss` fails to
    improve by at least `min_delta` for `patience` consecutive epochs, instead of
    always running the full `n_epochs` budget.

    Returns the trained bc_trainer object.
    """
    rng = np.random.default_rng(0)
    logger = custom_logger or imit_logger.configure(format_strs=[])
    bc_trainer = bc.BC(
        observation_space=venv.observation_space,
        action_space=venv.action_space,
        demonstrations=demonstrations,
        batch_size=batch_size,
        custom_logger=logger,
        rng=rng,
    )

    if not early_stopping:
        bc_trainer.train(n_epochs=n_epochs, progress_bar=False)
        return bc_trainer

    captured = _capture_logger_values(logger)
    best_loss = float("inf")
    epochs_without_improvement = 0

    def _on_epoch_end():
        nonlocal best_loss, epochs_without_improvement
        loss = captured.get("bc/loss")
        if loss is None:
            return
        if loss < best_loss - min_delta:
            best_loss = loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                raise _EarlyStop()

    try:
        bc_trainer.train(
            n_epochs=n_epochs, on_epoch_end=_on_epoch_end, log_interval=1, progress_bar=False,
        )
    except _EarlyStop:
        pass

    return bc_trainer


def train_ppo_model(
    venv, total_timesteps=50000, learning_rate=0.001, seed=42, eval_env=None,
    early_stopping=True, eval_freq=2000, patience=5, min_evals=5,
):
    """
    Trains a PPO model. If `early_stopping` is True (default) and `eval_env` is
    provided, training stops once mean evaluation reward fails to improve for
    `patience` consecutive evaluations (spaced `eval_freq` steps apart), instead
    of always running the full `total_timesteps` budget.

    Returns the trained PPO model.
    """
    model = PPO(policy=MlpPolicy, env=venv, learning_rate=learning_rate, seed=seed, verbose=0)

    callback = None
    if early_stopping and eval_env is not None:
        stop_callback = StopTrainingOnNoModelImprovement(
            max_no_improvement_evals=patience, min_evals=min_evals, verbose=0,
        )
        callback = EvalCallback(
            eval_env, callback_after_eval=stop_callback,
            eval_freq=eval_freq, n_eval_episodes=20, verbose=0,
        )

    model.learn(total_timesteps=total_timesteps, callback=callback)
    return model


def train_gail_model(
    venv, demonstrations, total_timesteps=10000, demo_batch_size=64, gen_replay_buffer_capacity=2048,
    custom_logger=None, early_stopping=True, patience=5, min_delta=1e-3,
):
    """
    Trains a Generative Adversarial Imitation Learning (GAIL) model using demonstrations.

    If `early_stopping` is True (default), training stops once the discriminator loss
    (`disc_loss`) fails to improve by at least `min_delta` for `patience` consecutive
    rounds, instead of always running the full `total_timesteps` budget.

    Returns the trained GAIL trainer and the underlying PPO learner.
    """
    learner = PPO(env=venv, policy=MlpPolicy, learning_rate=0.0003)
    reward_net = BasicRewardNet(
        venv.observation_space, venv.action_space, normalize_input_layer=RunningNorm
    )
    logger = custom_logger or imit_logger.configure(format_strs=[])
    gail_trainer = GAIL(
        demonstrations=demonstrations,
        demo_batch_size=demo_batch_size,
        gen_replay_buffer_capacity=gen_replay_buffer_capacity,
        n_disc_updates_per_round=4,
        venv=venv,
        gen_algo=learner,
        reward_net=reward_net,
        allow_variable_horizon=True,
        custom_logger=logger,
    )

    if not early_stopping:
        gail_trainer.train(total_timesteps)
        return gail_trainer, learner

    captured = _capture_logger_values(logger)
    best_loss = float("inf")
    rounds_without_improvement = 0

    def _round_callback(round_num):
        nonlocal best_loss, rounds_without_improvement
        loss = next((v for k, v in captured.items() if k.endswith("disc_loss")), None)
        if loss is None:
            return
        if loss < best_loss - min_delta:
            best_loss = loss
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1
            if rounds_without_improvement >= patience:
                raise _EarlyStop()

    try:
        gail_trainer.train(total_timesteps, callback=_round_callback)
    except _EarlyStop:
        pass

    return gail_trainer, learner



def train_sklearn_tree(X, y, max_depth=5):
    """
    Trains a Decision Tree Classifier using the same hyperparameters as notebook 3.
    Uses a stratified 80/20 train-test split.
    Returns the fitted model, X_test, and y_test.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion="entropy",
        min_weight_fraction_leaf=0.05,
        min_impurity_decrease=0.02,
        random_state=42,
    )
    model = clf.fit(X_train, y_train)
    return model, X_test, y_test

def train_sklearn_rf(X, y, n_estimators=1000):
    """
    Trains a Random Forest Classifier on pre-normalised features.
    Expects X to already be normalised (e.g. via CustomFlattenObservation with_scaling=True).
    Returns the fitted model, test features, and test labels.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model = rf.fit(X_train, y_train)
    return model, X_test, y_test
