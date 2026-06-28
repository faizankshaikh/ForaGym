import numpy as np
from .base import Policy

class AlwaysWaitPolicy:
    """
    A policy that always selects the 'wait' action.
    """
    name = "Always Wait"

    def predict(self, obs: dict) -> int:
        """
        Always returns 0 (wait).
        
        Args:
            obs (dict): The current environment observation.
            
        Returns:
            int: 0
        """
        return 0

class AlwaysForagePolicy:
    """
    A policy that always selects the 'forage' action.
    """
    name = "Always Forage"

    def predict(self, obs: dict) -> int:
        """
        Always returns 1 (forage).
        
        Args:
            obs (dict): The current environment observation.
            
        Returns:
            int: 1
        """
        return 1

class HailMaryPolicy:
    """
    A policy that waits unless life points are critically low (exactly 1).
    """
    name = "Hail Mary"

    def predict(self, obs: dict) -> int:
        """
        Returns 1 (forage) if life points are exactly 1, else returns 0 (wait).
        Supports both ForaGym-v0 and ForaGym-v1 observation keys.
        
        Args:
            obs (dict): The current environment observation.
            
        Returns:
            int: The chosen action.
        """
        if "life_points" in obs:
            return 1 if obs["life_points"] == 1 else 0
        elif "life_points_left" in obs:
            return 1 if obs["life_points_left"] == 1 else 0
        return 0

class RandomPolicy:
    """
    A policy that selects random actions from the environment's action space.
    """
    name = "Random"

    def __init__(self, env):
        """
        Args:
            env (gym.Env): The gymnasium environment to sample actions from.
        """
        self.env = env

    def predict(self, obs: dict) -> int:
        """
        Returns a randomly sampled action.
        
        Args:
            obs (dict): The current environment observation.
            
        Returns:
            int: The chosen action.
        """
        return int(self.env.action_space.sample())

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
            field = int(obs.get("field_status", 0))
            weather = int(obs.get("weather", 0))
            state_idx = self.env.unwrapped.encode(days, life, field, weather)

        action_probs = policy[state_idx]
        # Action 0 = Wait, 1 = Forage, 2 = Indifference. Default to 0 if indifference.
        return 0 if action_probs[2] == 1.0 else int(np.argmax(action_probs[:2]))
