import numpy as np

def evaluate_policy(env, policy_func, num_episodes=1000, seed=None):
    """
    Generic evaluation loop for a policy function.
    `policy_func` takes an observation and returns an action.
    """
    episode_rewards = []
    
    for episode in range(num_episodes):
        done = False
        obs = env.reset()
        
        # In newer gym, reset() might return (obs, info)
        if isinstance(obs, tuple) and len(obs) == 2 and isinstance(obs[1], dict):
            obs = obs[0]
            
        total_reward = 0
        while not done:
            action = policy_func(obs)
            step_result = env.step(action)
            
            # handle gym 0.26+ (obs, reward, terminated, truncated, info) vs old (obs, reward, done, info)
            if len(step_result) == 5:
                obs, reward, terminated, truncated, info = step_result
                done = terminated or truncated
            else:
                obs, reward, done, info = step_result
                
            total_reward += reward
            
        episode_rewards.append(total_reward)
        
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    
    # Calculate survival rate: since survival = 0 and death = -1, (1 + mean_reward) * 100 gives survival %
    survival_rate = (1 + mean_reward) * 100
    
    return mean_reward, std_reward, survival_rate

def evaluate_always_wait(env, num_episodes=1000):
    return evaluate_policy(env, lambda obs: 0, num_episodes)

def evaluate_always_forage(env, num_episodes=1000):
    return evaluate_policy(env, lambda obs: 1, num_episodes)

def evaluate_hail_mary(env, num_episodes=1000):
    # Hail mary: action 1 if life_points == 1 else 0
    # Works for both v0 and v1 assuming life_points or life_points_left is in the dict
    def hail_mary_policy(obs):
        if "life_points" in obs:
            return 1 if obs["life_points"] == 1 else 0
        elif "life_points_left" in obs:
            return 1 if obs["life_points_left"] == 1 else 0
        return 0
    return evaluate_policy(env, hail_mary_policy, num_episodes)

def evaluate_random(env, num_episodes=1000):
    return evaluate_policy(env, lambda obs: env.action_space.sample(), num_episodes)
