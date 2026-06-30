from .base import Policy

class HailMaryPolicy:
    """
    A policy that forages when life points are 3 or below, otherwise waits.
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
            return 1 if obs["life_points"] <= 3 else 0
        elif "life_points_left" in obs:
            return 1 if obs["life_points_left"] <= 3 else 0
        return 0
