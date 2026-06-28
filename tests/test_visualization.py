import pytest
import pandas as pd
import numpy as np
import matplotlib
import os

# Use Agg backend for testing to prevent window popups
matplotlib.use('Agg')

from scripts.visualization import (
    plot_days_left_frequency,
    plot_life_points_frequency,
    plot_days_and_life_points,
    plot_days_left_action,
    plot_life_points_action,
    plot_prob_success_action,
    plot_prob_threat_action,
    plot_correlation_heatmap,
    plot_decision_tree
)
from sklearn.tree import DecisionTreeClassifier

@pytest.fixture
def mock_df():
    """Returns a mock DataFrame mimicking human dataset schema."""
    data = {
        "days_left": [3, 4, 1, 8, 2],
        "life_points_left": [2, 1, 6, 3, 2],
        "probability_success": [0.8, 0.2, 0.5, 0.9, 0.1],
        "probability_threat": [0.1, 0.8, 0.5, 0.1, 0.9],
        "safe_state": [1, 0, 0, 1, 0],
        "action": [0, 1, 0, 0, 1]
    }
    return pd.DataFrame(data)

def test_plot_days_left_frequency(mock_df, tmp_path):
    save_path = tmp_path / "test.png"
    plot_days_left_frequency(mock_df, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_life_points_frequency(mock_df, tmp_path):
    save_path = tmp_path / "test.png"
    plot_life_points_frequency(mock_df, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_days_and_life_points(mock_df, tmp_path):
    save_path = tmp_path / "test.png"
    plot_days_and_life_points(mock_df, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_days_left_action(mock_df, tmp_path):
    save_path = tmp_path / "test.png"
    plot_days_left_action(mock_df, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_life_points_action(mock_df, tmp_path):
    save_path = tmp_path / "test.png"
    plot_life_points_action(mock_df, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_prob_success_action(mock_df, tmp_path):
    save_path = tmp_path / "test.png"
    plot_prob_success_action(mock_df, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_prob_threat_action(mock_df, tmp_path):
    save_path = tmp_path / "test.png"
    plot_prob_threat_action(mock_df, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_correlation_heatmap(mock_df, tmp_path):
    names = ["Days", "LP", "Prob Success", "Prob Threat", "Safe"]
    save_path = tmp_path / "test.png"
    plot_correlation_heatmap(mock_df, names, save_path=str(save_path))
    assert os.path.exists(save_path)

def test_plot_decision_tree(mock_df, tmp_path):
    X = mock_df.drop("action", axis=1)
    y = mock_df["action"]
    clf = DecisionTreeClassifier(max_depth=2).fit(X, y)
    
    save_path = tmp_path / "test.png"
    feature_names = list(X.columns)
    target_names = ["wait", "forage"]
    
    plot_decision_tree(clf, feature_names, target_names, save_path=str(save_path))
    assert os.path.exists(save_path)
