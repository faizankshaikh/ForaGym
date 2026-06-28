import pytest
import os
import numpy as np
from scripts.human_data_parser import load_and_preprocess_human_data

def test_load_and_preprocess_empty_dir(tmp_path):
    """
    Test that the parser gracefully handles an empty directory
    by returning empty numpy arrays.
    """
    empty_dir = str(tmp_path)
    X, X_OP, y, feature_names, target_names = load_and_preprocess_human_data(empty_dir)
    
    assert isinstance(X, np.ndarray)
    assert isinstance(X_OP, np.ndarray)
    assert isinstance(y, np.ndarray)
    
    assert X.shape == (0, 6)
    assert X_OP.shape == (0, 1)
    assert y.shape == (0,)
    
    assert feature_names != []
    assert target_names != []

@pytest.mark.skipif(not os.path.isdir("data/raw_human"), reason="Private data not available")
def test_load_and_preprocess_real_data():
    X, X_OP, y, feature_names, target_names = load_and_preprocess_human_data("data/raw_human")
    
    assert X.shape[1] == 6
    assert X_OP.shape[1] == 1
    assert y.ndim == 1
    assert len(np.unique(y)) <= 2
    for val in np.unique(y):
        assert val in {0, 1}
