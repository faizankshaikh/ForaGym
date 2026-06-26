import pytest
from foragym.envs.foragym_simple import ForaGym
from foragym.envs.foragym_with_threat import ForaGym_with_threat

@pytest.fixture
def simple_env():
    """Returns a fresh instance of ForaGym."""
    return ForaGym()

@pytest.fixture
def threat_env():
    """Returns a fresh instance of ForaGym_with_threat."""
    return ForaGym_with_threat()
