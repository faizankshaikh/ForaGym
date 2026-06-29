import numpy as np
from .base import Policy

class ValueIterationPolicy:
    """
    A policy that acts optimally according to a pre-computed value iteration table.
    """
    name = "Value Iteration (Optimal)"

    def __init__(self, policy_table, env):
        """
        Args:
            policy_table (np.ndarray or list[np.ndarray]): The optimal policy table computed by DP.
                For ForaGym-v0, this is a single 2D array.
                For ForaGym-v1, this is a list of 2D arrays, one for each forest type.
            env (gym.Env): The environment instance.
        """
        self.policy_table = policy_table
        self.env = env

    def predict(self, obs: dict) -> int:
        """
        Decodes the observation and looks up the optimal action in the policy table.
        
        Args:
            obs (dict): The current environment observation.
            
        Returns:
            int: The chosen action.
        """
        if isinstance(self.policy_table, list):
            # ForaGym-v1 logic
            ft = self.env.unwrapped.forest_type
            policy = self.policy_table[ft]
            days = int(obs["days_left"])
            life = int(obs["life_points_left"])
            num_lp = self.env.unwrapped.num_life_points
            state_idx = days * num_lp + life
        else:
            # ForaGym-v0 logic
            policy = self.policy_table
            days = int(obs.get("days_left", 0))
            life = int(obs.get("life_points", 0))
            field = int(sum(obs.get("field_state", [0])))
            weather = int(obs.get("weather_type", 0))
            state_idx = self.env.unwrapped.encode(days, life, field, weather)

        action_probs = policy[state_idx]
        return 0 if action_probs[2] == 1.0 else int(np.argmax(action_probs[:2]))


def solve_value_iteration_v0(env):
    """
    Solves value iteration for ForaGym-v0 (simple).
    Returns the Value table (V) and the optimal policy.
    """
    num_states = env.unwrapped.NUM_STATES
    num_actions = env.unwrapped.NUM_ACTIONS

    V = np.zeros(num_states)
    for state in range(num_states):
        _, life_points, _, _ = env.unwrapped.decode(state)
        if life_points == 0:
            V[state] = -1

    optimal_policy = np.zeros([num_states, num_actions + 1])
    for days_left in range(1, env.unwrapped.NUM_DAYS_LEFT):
        for life_point in range(1, env.unwrapped.NUM_LIFE_POINTS):
            for field in range(1, env.unwrapped.NUM_FIELDS + 1):
                for weather in range(env.unwrapped.NUM_WEATHER_TYPES):
                    enc_state = env.unwrapped.encode(days_left, life_point, field, weather)
                    actions_s = np.zeros(num_actions)

                    for action in range(env.unwrapped.NUM_ACTIONS):
                        for transition_prob, next_state, reward, done in env.unwrapped.P[enc_state][action]:
                            if done:
                                actions_s[action] += transition_prob * reward
                            else:
                                actions_s[action] += transition_prob * (reward + V[next_state])

                    V[enc_state] = actions_s.max()
                    # 0=Wait, 1=Forage, 2=Indifference (equal values)
                    if actions_s[0] != actions_s[1]:
                        optimal_policy[enc_state, np.argmax(actions_s)] = 1.0
                    else:
                        optimal_policy[enc_state, 2] = 1.0

    return V, optimal_policy


def solve_value_iteration_v1(env):
    """
    Solves value iteration for ForaGym-v1 (with threat).
    Returns V_list and policy_list separated by forest type.
    """
    num_actions = env.unwrapped.nA
    num_states = env.unwrapped.nS
    num_internal_states = env.unwrapped.num_days * env.unwrapped.num_life_points

    V_list = []
    policy_list = []
    
    # Init values
    for forest_type in range(0, env.unwrapped.num_forests):
        V = np.zeros(num_internal_states)
        optimal_policy = np.zeros([num_internal_states, num_actions + 1])
        for days_left in range(env.unwrapped.num_days):
            for life_points_left in range(env.unwrapped.num_life_points):
                if life_points_left == 0:
                    V[days_left * env.unwrapped.num_life_points] = -1
        V_list.append(V)
        policy_list.append(optimal_policy)
        
    # Run DP
    for forest_type in range(0, env.unwrapped.num_forests):
        V = V_list[forest_type]
        optimal_policy = policy_list[forest_type]
        
        for days_left in range(1, env.unwrapped.num_days):
            for life_points_left in range(1, env.unwrapped.num_life_points):
                curr_internal_state = (days_left * env.unwrapped.num_life_points) + life_points_left
                enc_state = env.unwrapped.encode(days_left, life_points_left, forest_type)
                actions_s = np.zeros(num_actions)
                
                for action in range(env.unwrapped.nA):
                    for transition_prob, next_enc_state, reward, done in env.unwrapped.P[enc_state][action]:
                        next_days_left, next_life_points_left, _ = env.unwrapped.decode(next_enc_state)
                        next_state = int((next_days_left * env.unwrapped.num_life_points) + next_life_points_left)
                        
                        if done:
                            actions_s[action] += transition_prob * reward
                        else:
                            actions_s[action] += transition_prob * (reward + V[next_state])
                            
                V[curr_internal_state] = actions_s.max()
                if actions_s[0] != actions_s[1]:
                    optimal_policy[curr_internal_state, np.argmax(actions_s)] = 1.0
                else:
                    optimal_policy[curr_internal_state, 2] = 1.0
                    
    return V_list, policy_list
