"""
Style standards for ForaGym visualizations.

This module provides a unified style guide for all plots in the project,
ensuring consistent colors, figure sizes, and typography across notebooks.
"""

import matplotlib.pyplot as plt

#: Unified ForaGym Color Palette (Ocean Blue - Global)
PALETTE: list[str] = [
    "#CAF0F8",  # 0: Very Light Blue
    "#90E0EF",  # 1: Light Blue
    "#00B4D8",  # 2: Vibrant Blue
    "#0077B6",  # 3: Medium Blue
    "#023E8A",  # 4: Dark Blue
    "#03045E",  # 5: Navy
]

#: Health Gradient Palette for Life Points
HEALTH_PALETTE: list[str] = [
    "#D62828",  # 1 LP: Deep Red
    "#F77F00",  # 2 LP: Bright Orange
    "#FCBF49",  # 3 LP: Golden Yellow
    "#90BE6D",  # 4 LP: Light Green
    "#43AA8B",  # 5 LP: Emerald Green
    "#1B4332",  # 6 LP: Deep Forest Green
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
