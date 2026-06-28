import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import tree
from .style import PALETTE, FIGURE_SIZES

def _add_bar_labels(ax):
    for container in ax.containers:
        ax.bar_label(container, fmt='%d', padding=3, color='#444444', fontsize=10)

def plot_days_left_frequency(df: pd.DataFrame, save_path: str = None):
    """
    Plots a bar chart showing the frequency of the number of days left.

    Args:
        df (pd.DataFrame): The DataFrame containing the human data with a 'days_left' column.
        save_path (str, optional): The path to save the SVG/PNG plot. Defaults to None.
    """
    counts = df["days_left"].value_counts(sort=False)
    custom_counts = counts.reindex(list(range(8, 0, -1)), fill_value=0)
    
    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=PALETTE[3], width=0.6, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Number of days left")
    ax.set_title("Frequency of Days Left")
    ax.tick_params(axis='x', rotation=0)
    
    _add_bar_labels(ax)
    sns.despine()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_life_points_frequency(df: pd.DataFrame, save_path: str = None):
    """
    Plots a bar chart showing the frequency of the number of life points left.

    Args:
        df (pd.DataFrame): The DataFrame containing the human data with a 'life_points_left' column.
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    counts = df["life_points_left"].value_counts(sort=False)
    custom_counts = counts.reindex(list(range(6, 0, -1)), fill_value=0)
    
    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=PALETTE[3], width=0.6, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Number of life points left")
    ax.set_title("Frequency of Life Points Left")
    ax.tick_params(axis='x', rotation=0)
    
    _add_bar_labels(ax)
    sns.despine()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_days_and_life_points(df: pd.DataFrame, save_path: str = None):
    """
    Plots a clustered bar chart displaying the joint frequency of days left and life points left.

    Args:
        df (pd.DataFrame): The DataFrame containing 'days_left' and 'life_points_left' columns.
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    counts = df.value_counts(["days_left", "life_points_left"], sort=False).unstack(fill_value=0)
    custom_counts = counts.reindex(index=list(range(8, 0, -1)), columns=list(range(6, 0, -1)), fill_value=0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIGURE_SIZES["dual"], sharex=True, gridspec_kw={'height_ratios': [1, 5]})

    colors = PALETTE[:6]
    custom_counts.plot(kind="bar", ax=ax1, legend=False, color=colors, edgecolor="#333333", linewidth=0.5)
    ax1.set_ylim(970, 1000)
    ax1.tick_params(axis='x', bottom=False)
    ax1.set_title("Joint Frequency of Days Left and Life Points")

    custom_counts.plot(kind="bar", ax=ax2, legend=True, color=colors, edgecolor="#333333", linewidth=0.5)
    ax2.set_ylim(0, 650)
    ax2.set_ylabel("Frequency")
    ax2.legend(title="Life points left", loc="upper right")

    plt.xlabel("Number of days left")
    plt.subplots_adjust(hspace=0.05)

    d = .008  
    kwargs = dict(transform=ax1.transAxes, color='k', clip_on=False, zorder=100)
    ax1.plot((-d, +d), (-d, +d), **kwargs)        
    ax1.plot((1 - d, 1 + d), (-d, +d), **kwargs)  

    kwargs.update(transform=ax2.transAxes)  
    ax2.plot((-d, +d), (1 - d, 1 + d), **kwargs)  
    ax2.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)  

    ax2.tick_params(axis='x', rotation=0)
    sns.despine(ax=ax1)
    sns.despine(ax=ax2)

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_days_left_action(df: pd.DataFrame, save_path: str = None):
    """
    Plots the frequency of actions taken depending on the number of days left.

    Args:
        df (pd.DataFrame): The DataFrame containing 'days_left' and 'action' columns.
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    counts = df.value_counts(["days_left", "action"], sort=False).unstack(fill_value=0)
    custom_counts = counts.reindex(index=list(range(8, 0, -1)), columns=[0, 1], fill_value=0)
    custom_counts.columns = ["wait", "forage"]

    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=[PALETTE[3], PALETTE[5]], edgecolor="#333333", linewidth=0.5)
    ax.set_title("Action Frequency by Days Left")
    ax.set_xlabel("Number of days left")
    ax.set_ylabel("Frequency")
    ax.legend(title="Action", loc="upper right")
    ax.tick_params(axis='x', rotation=0)
    
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_life_points_action(df: pd.DataFrame, save_path: str = None):
    """
    Plots the frequency of actions taken depending on the number of life points left.

    Args:
        df (pd.DataFrame): The DataFrame containing 'life_points_left' and 'action' columns.
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    counts = df.value_counts(["life_points_left", "action"], sort=False).unstack(fill_value=0)
    custom_counts = counts.reindex(index=list(range(6, 0, -1)), columns=[0, 1], fill_value=0)
    custom_counts.columns = ["wait", "forage"]

    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=[PALETTE[3], PALETTE[5]], edgecolor="#333333", linewidth=0.5)
    ax.set_title("Action Frequency by Life Points Left")
    ax.set_xlabel("Number of life points left")
    ax.set_ylabel("Frequency")
    ax.legend(title="Action", loc="upper left")
    ax.tick_params(axis='x', rotation=0)
    
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_prob_success_action(df: pd.DataFrame, save_path: str = None):
    """
    Plots a violin plot of the probability of success for each action.

    Args:
        df (pd.DataFrame): The DataFrame containing 'probability_success' and 'action' columns.
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    plt.figure(figsize=FIGURE_SIZES["single"])
    sns.violinplot(x="action", y="probability_success", data=df, palette=[PALETTE[3], PALETTE[5]], inner="quartile")
    plt.title("Action by Probability of Success")
    plt.xlabel("Action")
    plt.ylabel("Probability of Success")
    plt.xticks(ticks=[0, 1], labels=["wait", "forage"])
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_prob_threat_action(df: pd.DataFrame, save_path: str = None):
    """
    Plots a violin plot of the probability of encountering a threat for each action.

    Args:
        df (pd.DataFrame): The DataFrame containing 'probability_threat' and 'action' columns.
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    plt.figure(figsize=FIGURE_SIZES["single"])
    sns.violinplot(x="action", y="probability_threat", data=df, palette=[PALETTE[3], PALETTE[5]], inner="quartile")
    plt.title("Action by Probability of Threat")
    plt.xlabel("Action")
    plt.ylabel("Probability of Threat")
    plt.xticks(ticks=[0, 1], labels=["wait", "forage"])
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_correlation_heatmap(df: pd.DataFrame, names: list, save_path: str = None):
    """
    Plots a correlation heatmap for the specified features.

    Args:
        df (pd.DataFrame): The DataFrame containing the features.
        names (list): A list of names to label the axes (must match the number of non-action features).
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    corr = df.drop("action", axis=1).corr()
    corr = corr.set_axis(names, axis='columns')
    corr = corr.set_axis(names, axis='index')

    plt.figure(figsize=FIGURE_SIZES["heatmap"])
    plt.title("Feature Correlation Heatmap")
    
    # Use a cleaner diverging palette without aggressive colors
    sns.heatmap(
        corr,
        annot=True,
        vmin=-1,
        vmax=1,
        center=0,
        cmap="vlag",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": .8}
    )

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_decision_tree(clf, feature_names: list, target_names: list, save_path: str = None):
    """
    Plots the structure of a trained Decision Tree Classifier.

    Args:
        clf (DecisionTreeClassifier): The scikit-learn DecisionTreeClassifier instance to visualize.
        feature_names (list): A list of feature names used for training.
        target_names (list): A list of target class names.
        save_path (str, optional): The path to save the plot. Defaults to None.
    """
    fig = plt.figure(figsize=FIGURE_SIZES["heatmap"])
    plt.title("Decision Tree Structure")
    _ = tree.plot_tree(
        clf,
        feature_names=feature_names,
        class_names=target_names,
        impurity=False,
        label="root",
        proportion=True,
        filled=True,
        rounded=True,
        fontsize=10
    )

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    custom_legend = [plt.Line2D([], [], color=colors[i], marker='o', markersize=10, label=label)
                     for i, label in enumerate(target_names)]
    plt.legend(handles=custom_legend, loc='upper right')

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
