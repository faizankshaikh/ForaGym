import random

import numpy as np
import torch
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


def _seed_everything(seed):
    """Seeds Python's, NumPy's, and PyTorch's global RNGs.

    SB3/`imitation` policy networks are initialised from PyTorch's global RNG,
    not from any `rng` argument passed to BC/GAIL -- so without this, BC and
    GAIL results are non-reproducible across reruns even with a fixed data
    split and fixed sklearn `random_state`.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    early_stopping=True, patience=10, min_delta=1e-4, seed=42,
    val_demonstrations=None,
):
    """
    Trains a Behavioral Cloning (BC) model using demonstrations.

    If `early_stopping` is True (default), training stops once a monitored metric
    fails to improve by at least `min_delta` for `patience` consecutive epochs,
    instead of always running the full `n_epochs` budget. If `val_demonstrations`
    is given (a held-out, flattened trajectories object with `.obs`/`.acts`,
    disjoint from `demonstrations`), the monitored metric is validation action
    agreement -- true validation-based early stopping. If omitted, falls back to
    monitoring the training-batch `bc/loss` (a train-loss-plateau heuristic, not
    a guard against overfitting).

    `seed` fixes Python/NumPy/PyTorch RNGs before the policy network is built,
    so repeated calls with the same data produce the same trained policy.

    Returns the trained bc_trainer object.
    """
    _seed_everything(seed)
    rng = np.random.default_rng(seed)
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

    if val_demonstrations is not None:
        val_obs, val_acts = val_demonstrations.obs, val_demonstrations.acts
        best_metric = -float("inf")
        epochs_without_improvement = 0

        def _on_epoch_end():
            nonlocal best_metric, epochs_without_improvement
            preds = bc_trainer.policy.predict(val_obs, deterministic=True)[0]
            val_acc = (preds == val_acts).mean()
            if val_acc > best_metric + min_delta:
                best_metric = val_acc
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    raise _EarlyStop()
    else:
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
    custom_logger=None, early_stopping=True, patience=5, min_delta=1e-3, seed=42,
    val_demonstrations=None,
):
    """
    Trains a Generative Adversarial Imitation Learning (GAIL) model using demonstrations.

    If `early_stopping` is True (default), training stops once a monitored metric
    fails to improve by at least `min_delta` for `patience` consecutive rounds,
    instead of always running the full `total_timesteps` budget. If
    `val_demonstrations` is given (a held-out, flattened trajectories object with
    `.obs`/`.acts`, disjoint from `demonstrations`), the monitored metric is
    validation action agreement of the generator policy -- true validation-based
    early stopping. If omitted, falls back to monitoring the discriminator loss
    (`disc_loss`), which is an adversarial-training heuristic, not a guard
    against overfitting.

    `seed` fixes Python/NumPy/PyTorch RNGs before the generator/discriminator
    networks are built and is also passed to the underlying PPO learner, so
    repeated calls with the same data produce the same trained policy.

    Returns the trained GAIL trainer and the underlying PPO learner.
    """
    _seed_everything(seed)
    learner = PPO(env=venv, policy=MlpPolicy, learning_rate=0.0003, seed=seed)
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

    if val_demonstrations is not None:
        val_obs, val_acts = val_demonstrations.obs, val_demonstrations.acts
        best_metric = -float("inf")
        rounds_without_improvement = 0

        def _round_callback(round_num):
            nonlocal best_metric, rounds_without_improvement
            preds = learner.predict(val_obs, deterministic=True)[0]
            val_acc = (preds == val_acts).mean()
            if val_acc > best_metric + min_delta:
                best_metric = val_acc
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1
                if rounds_without_improvement >= patience:
                    raise _EarlyStop()
    else:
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



def train_sklearn_tree(X, y, X_val=None, y_val=None, max_depth=5):
    """
    Trains a Decision Tree Classifier using the same hyperparameters as notebook 3.

    If `X_val`/`y_val` are provided (a held-out split disjoint from X/y, e.g. from
    the caller's own participant-level split), fits on the *full* X/y and simply
    returns them unchanged for the caller to score -- this avoids training on a
    reduced subset of the data and avoids an extra, ungrouped train/test split
    stacked on top of the caller's own split. If omitted, falls back to an
    internal stratified 80/20 split (previous behaviour).

    Returns the fitted model, X_val, and y_val.
    """
    if X_val is None or y_val is None:
        X, X_val, y, y_val = train_test_split(
            X, y, stratify=y, test_size=0.2, random_state=42
        )
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        criterion="entropy",
        min_weight_fraction_leaf=0.05,
        min_impurity_decrease=0.02,
        random_state=42,
    )
    model = clf.fit(X, y)
    return model, X_val, y_val

def train_sklearn_rf(X, y, X_val=None, y_val=None, n_estimators=1000, max_depth=6, min_samples_leaf=5):
    """
    Trains a Random Forest Classifier on pre-normalised features.
    Expects X to already be normalised (e.g. via CustomFlattenObservation with_scaling=True).

    `max_depth`/`min_samples_leaf` regularise each tree in the ensemble (bagging
    more trees via `n_estimators` doesn't itself increase overfitting risk, but
    unconstrained-depth trees on a small dataset can still memorise it).

    If `X_val`/`y_val` are provided, fits on the full X/y (see `train_sklearn_tree`
    docstring for rationale) and returns them unchanged. If omitted, falls back
    to an internal stratified 80/20 split (previous behaviour).

    Returns the fitted model, X_val, and y_val.
    """
    if X_val is None or y_val is None:
        X, X_val, y, y_val = train_test_split(
            X, y, stratify=y, test_size=0.2, random_state=42
        )
    rf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, random_state=42,
    )
    model = rf.fit(X, y)
    return model, X_val, y_val
