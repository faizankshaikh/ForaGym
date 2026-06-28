from typing import Protocol

class Policy(Protocol):
    """
    A unified Protocol for all agent policies in the ForaGym environment.
    
    Any class implementing this Protocol can be evaluated cleanly without type-checking.
    """
    name: str

    def predict(self, obs: dict) -> int:
        """
        Takes an environment observation dictionary and returns an integer action.
        
        Args:
            obs (dict): The current environment observation.
            
        Returns:
            int: The chosen action (e.g., 0 for wait, 1 for forage).
        """
        ...
