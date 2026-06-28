"""
Style standards for ForaGym visualizations.

This module provides a unified style guide for all plots in the project,
ensuring consistent colors, figure sizes, and typography across notebooks.
"""

import matplotlib.pyplot as plt

#: Canonical color palette for the project (6 hex colors)
PALETTE: list[str] = [
    "#E63946",  # Red
    "#F1FAEE",  # Off-white / light cyan
    "#A8DADC",  # Light blue
    "#457B9D",  # Medium blue
    "#1D3557",  # Dark blue
    "#2A9D8F"   # Teal
]

#: Standard figure sizes for various types of plots
FIGURE_SIZES: dict[str, tuple[int, int]] = {
    "single": (8, 6),
    "dual": (12, 5),
    "heatmap": (10, 8),
    "wide": (14, 6)
}

#: Standard font sizes for plotting elements
FONT_SIZES: dict[str, int] = {
    "title": 16,
    "axis_label": 14,
    "tick": 12
}

def apply_style() -> None:
    """
    Applies the global style settings to matplotlib.
    
    This function sets the underlying matplotlib style sheet and overrides
    rcParams to enforce consistent typography across all figures. It should be
    called once at the top of any notebook or script that produces plots.
    """
    import seaborn as sns
    sns.set_style("whitegrid")
    
    plt.rcParams.update({
        'axes.titlesize': FONT_SIZES['title'],
        'axes.labelsize': FONT_SIZES['axis_label'],
        'xtick.labelsize': FONT_SIZES['tick'],
        'ytick.labelsize': FONT_SIZES['tick'],
        'figure.titlesize': FONT_SIZES['title'],
        'axes.titleweight': 'bold',
        'axes.labelweight': 'normal',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'grid.color': '#E5E5E5',
        'grid.linestyle': '-',
        'grid.linewidth': 1.0,
        'axes.grid.axis': 'y',
        'axes.facecolor': '#FFFFFF',
        'figure.facecolor': '#FFFFFF'
    })
