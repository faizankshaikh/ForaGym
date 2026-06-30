import numpy as np
from dataclasses import dataclass
from scripts.policies.base import Policy

@dataclass
class EvaluationResult:
    """
    Result of a policy evaluation.

    Attributes:
        mean_reward (float): The average reward across all episodes.
        std_reward (float): The standard deviation of the reward.
        survival_rate (float): The survival percentage (0.0 to 100.0).
        num_episodes_run (int): The number of episodes the evaluation ran for.
        converged (bool): True if rolling-window convergence was achieved, False otherwise.
    """
    mean_reward: float
    std_reward: float
    survival_rate: float
    num_episodes_run: int
    converged: bool

def evaluate_policy(env, policy: Policy, num_episodes=10000, seed=42):
    """
    Generic evaluation loop for a policy function using Rolling-Window Convergence.
    
    Args:
        env (gym.Env): The gymnasium environment to evaluate on.
        policy (Policy): A Policy instance that implements predict(obs).
        num_episodes (int, optional): The maximum number of episodes to run. Defaults to 10000.
        seed (int, optional): Base seed for deterministic evaluation. Episode i is seeded
            with seed+i so that repeated calls with the same seed produce identical results
            across every episode, not just the first. Pass None to disable seeding. Defaults to 42.
        
    Returns:
        EvaluationResult: An object containing mean_reward, std_reward, survival_rate, num_episodes_run, and converged.
    """
    if seed is not None:
        np.random.seed(seed)
        
    episode_rewards = []
    window_size = 500
    tolerance = 0.001
    converged = False
    
    for episode in range(1, num_episodes + 1):
        done = False
        if seed is not None:
            obs = env.reset(seed=seed + episode)
        else:
            obs = env.reset()
            
        if isinstance(obs, tuple) and len(obs) == 2 and isinstance(obs[1], dict):
            obs = obs[0]
            
        total_reward = 0
        while not done:
            action = policy.predict(obs)
            step_result = env.step(action)
            
            if len(step_result) == 5:
                obs, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                obs, reward, done, info = step_result
                
            total_reward += reward
            
        episode_rewards.append(total_reward)
        
        if episode >= window_size * 2:
            current_window_mean = np.mean(episode_rewards[-window_size:])
            previous_window_mean = np.mean(episode_rewards[-window_size*2:-window_size])
            diff = abs(current_window_mean - previous_window_mean)
            if diff <= tolerance:
                converged = True
                break
        
    mean_reward = float(np.mean(episode_rewards))
    std_reward = float(np.std(episode_rewards))
    survival_rate = (1.0 + mean_reward) * 100.0
    
    return EvaluationResult(
        mean_reward=mean_reward,
        std_reward=std_reward,
        survival_rate=survival_rate,
        num_episodes_run=len(episode_rewards),
        converged=converged
    )

