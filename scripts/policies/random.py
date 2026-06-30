import numpy as np
from .base import Policy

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
