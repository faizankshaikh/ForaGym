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
