import numpy as np
from dataclasses import dataclass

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

def evaluate_policy(env, policy_func, num_episodes=10000, seed=42):
    """
    Generic evaluation loop for a policy function using Rolling-Window Convergence.
    
    Args:
        env (gym.Env): The gymnasium environment to evaluate on.
        policy_func (callable): A function that takes an observation dictionary and returns an integer action.
        num_episodes (int, optional): The maximum number of episodes to run. Defaults to 10000.
        seed (int, optional): An optional seed for environment reset. Defaults to 42.
        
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
        if seed is not None and episode == 1:
            obs = env.reset(seed=seed)
        else:
            obs = env.reset()
            
        if isinstance(obs, tuple) and len(obs) == 2 and isinstance(obs[1], dict):
            obs = obs[0]
            
        total_reward = 0
        while not done:
            action = policy_func(obs)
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

def evaluate_always_wait(env, num_episodes=10000):
    """
    Evaluates a policy that always selects the 'wait' action (0).
    
    Args:
        env (gym.Env): The gymnasium environment to evaluate on.
        num_episodes (int, optional): The maximum number of episodes to run. Defaults to 10000.
        
    Returns:
        EvaluationResult: The results of the evaluation.
    """
    return evaluate_policy(env, lambda obs: 0, num_episodes)

def evaluate_always_forage(env, num_episodes=10000):
    """
    Evaluates a policy that always selects the 'forage' action (1).
    
    Args:
        env (gym.Env): The gymnasium environment to evaluate on.
        num_episodes (int, optional): The maximum number of episodes to run. Defaults to 10000.
        
    Returns:
        EvaluationResult: The results of the evaluation.
    """
    return evaluate_policy(env, lambda obs: 1, num_episodes)

def evaluate_hail_mary(env, num_episodes=10000):
    """
    Evaluates a policy that waits unless life points are exactly 1, in which case it forages.
    
    Args:
        env (gym.Env): The gymnasium environment to evaluate on.
        num_episodes (int, optional): The maximum number of episodes to run. Defaults to 10000.
        
    Returns:
        EvaluationResult: The results of the evaluation.
    """
    def hail_mary_policy(obs):
        if "life_points" in obs:
            return 1 if obs["life_points"] == 1 else 0
        elif "life_points_left" in obs:
            return 1 if obs["life_points_left"] == 1 else 0
        return 0
    return evaluate_policy(env, hail_mary_policy, num_episodes)

def evaluate_random(env, num_episodes=10000):
    """
    Evaluates a policy that selects random actions from the environment's action space.
    
    Args:
        env (gym.Env): The gymnasium environment to evaluate on.
        num_episodes (int, optional): The maximum number of episodes to run. Defaults to 10000.
        
    Returns:
        EvaluationResult: The results of the evaluation.
    """
    return evaluate_policy(env, lambda obs: env.action_space.sample(), num_episodes)

