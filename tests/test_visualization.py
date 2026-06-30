import pandas as pd
import numpy as np
import matplotlib
import pytest
from sklearn.tree import DecisionTreeClassifier

# Use Agg backend for headless testing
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

@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "days_left": np.random.randint(1, 9, 100),
        "life_points_left": np.random.randint(1, 7, 100),
        "action": np.random.choice([0, 1], 100),
        "probability_success": np.random.rand(100),
        "probability_threat": np.random.rand(100),
        "feature1": np.random.rand(100),
        "feature2": np.random.rand(100),
    })

def test_plot_days_left_frequency(sample_df):
    plot_days_left_frequency(sample_df)

def test_plot_life_points_frequency(sample_df):
    plot_life_points_frequency(sample_df)

def test_plot_days_and_life_points(sample_df):
    plot_days_and_life_points(sample_df)

def test_plot_days_left_action(sample_df):
    plot_days_left_action(sample_df)

def test_plot_life_points_action(sample_df):
    plot_life_points_action(sample_df)

def test_plot_prob_success_action(sample_df):
    plot_prob_success_action(sample_df)

def test_plot_prob_threat_action(sample_df):
    plot_prob_threat_action(sample_df)

def test_plot_correlation_heatmap(sample_df):
    plot_correlation_heatmap(sample_df, names=["days_left", "life_points_left", "probability_success", "probability_threat", "feature1", "feature2"])

def test_plot_decision_tree():
    clf = DecisionTreeClassifier(max_depth=2)
    X = np.random.rand(100, 3)
    y = np.random.choice([0, 1], 100)
    clf.fit(X, y)
    plot_decision_tree(clf, feature_names=["f1", "f2", "f3"], target_names=["class0", "class1"])
