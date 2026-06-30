from .base import Policy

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
