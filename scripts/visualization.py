import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import tree
from .style import PALETTE, HEALTH_PALETTE, FIGURE_SIZES

def _add_bar_labels(ax):
    for container in ax.containers:
        # Generate formatted labels with commas
        labels = [f'{x:,.0f}' for x in container.datavalues]
        ax.bar_label(container, labels=labels, padding=3, color='#444444', fontsize=10)

def plot_days_left_frequency(df: pd.DataFrame, save_path: str = None):
    counts = df["days_left"].value_counts(sort=False)
    custom_counts = counts.reindex(list(range(8, 0, -1)), fill_value=0)
    
    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=PALETTE[3], width=0.6, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Count")
    ax.set_xlabel("Days Remaining") 
    ax.set_title("Distribution of Days Remaining", loc="left")
    ax.tick_params(axis='x', rotation=0)
    
    _add_bar_labels(ax)
    sns.despine()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_life_points_frequency(df: pd.DataFrame, save_path: str = None):
    counts = df["life_points_left"].value_counts(sort=False)
    custom_counts = counts.reindex(list(range(1, 7)), fill_value=0)
    
    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=HEALTH_PALETTE, width=0.6, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Count")
    ax.set_xlabel("Life Points Remaining")
    ax.set_title("Distribution of Life Points Remaining", loc="left")
    ax.tick_params(axis='x', rotation=0)
    
    _add_bar_labels(ax)
    sns.despine()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_days_and_life_points(df: pd.DataFrame, save_path: str = None):
    counts = df.value_counts(["days_left", "life_points_left"], sort=False).unstack(fill_value=0)
    custom_counts = counts.reindex(index=list(range(8, 0, -1)), columns=list(range(1, 7)), fill_value=0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=FIGURE_SIZES["dual"], sharex=True, gridspec_kw={'height_ratios': [1, 5]})

    colors = HEALTH_PALETTE
    custom_counts.plot(kind="bar", ax=ax1, legend=False, color=colors, edgecolor="#333333", linewidth=0.5)
    ax1.set_ylim(970, 1000)
    ax1.tick_params(axis='x', bottom=False)
    ax1.set_title("Joint Distribution of Days and Life Points", loc="left")

    custom_counts.plot(kind="bar", ax=ax2, legend=True, color=colors, edgecolor="#333333", linewidth=0.5)
    ax2.set_ylim(0, 650)
    ax2.set_ylabel("Count")
    ax2.legend(title="Life Points Remaining", loc="upper right")

    plt.xlabel("Days Remaining")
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
    counts = df.value_counts(["days_left", "action"], sort=False).unstack(fill_value=0)
    custom_counts = counts.reindex(index=list(range(8, 0, -1)), columns=[0, 1], fill_value=0)
    custom_counts.columns = ["Wait", "Forage"]

    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=[PALETTE[2], PALETTE[4]], edgecolor="#333333", linewidth=0.5)
    ax.set_title("Action Choices by Days Remaining", loc="left")
    ax.set_xlabel("Days Remaining")
    ax.set_ylabel("Count")
    ax.legend(title="Action", loc="upper right")
    ax.tick_params(axis='x', rotation=0)
    
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_life_points_action(df: pd.DataFrame, save_path: str = None):
    counts = df.value_counts(["life_points_left", "action"], sort=False).unstack(fill_value=0)
    custom_counts = counts.reindex(index=list(range(1, 7)), columns=[0, 1], fill_value=0)
    custom_counts.columns = ["Wait", "Forage"]

    plt.figure(figsize=FIGURE_SIZES["single"])
    ax = custom_counts.plot(kind="bar", color=[PALETTE[2], PALETTE[4]], edgecolor="#333333", linewidth=0.5)
    ax.set_title("Action Choices by Life Points Remaining", loc="left")
    ax.set_xlabel("Life Points Remaining")
    ax.set_ylabel("Count")
    ax.legend(title="Action", loc="upper left")
    ax.tick_params(axis='x', rotation=0)
    
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_prob_success_action(df: pd.DataFrame, save_path: str = None):
    plt.figure(figsize=FIGURE_SIZES["single"])
    sns.violinplot(x="action", y="probability_success", data=df, palette=[PALETTE[2], PALETTE[4]], inner="quartile")
    plt.title("Probability of Success by Action Choice", loc="left")
    plt.xlabel("")
    plt.ylabel("Probability of Success")
    plt.xticks(ticks=[0, 1], labels=["Wait", "Forage"])
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_prob_threat_action(df: pd.DataFrame, save_path: str = None):
    plt.figure(figsize=FIGURE_SIZES["single"])
    sns.violinplot(x="action", y="probability_threat", data=df, palette=[PALETTE[2], PALETTE[4]], inner="quartile")
    plt.title("Probability of Threat by Action Choice", loc="left")
    plt.xlabel("")
    plt.ylabel("Probability of Threat")
    plt.xticks(ticks=[0, 1], labels=["Wait", "Forage"])
    sns.despine()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

def plot_correlation_heatmap(df: pd.DataFrame, names: list, save_path: str = None):
    corr = df.drop("action", axis=1).corr()
    clean_names = [n.replace("_", " ").title() for n in names]
    corr = corr.set_axis(clean_names, axis='columns')
    corr = corr.set_axis(clean_names, axis='index')

    plt.figure(figsize=FIGURE_SIZES["heatmap"])
    plt.title("Feature Correlation Matrix", loc="left")
    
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
    fig = plt.figure(figsize=FIGURE_SIZES["heatmap"])
    plt.title("Decision Tree Structure", loc="left")
    clean_feature_names = [n.replace("_", " ").title() for n in feature_names]
    clean_target_names = [n.title() for n in target_names]

    _ = tree.plot_tree(
        clf,
        feature_names=clean_feature_names,
        class_names=clean_target_names,
        impurity=False,
        label="root",
        proportion=True,
        filled=True,
        rounded=True,
        fontsize=10
    )

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    custom_legend = [plt.Line2D([], [], color=colors[i], marker='o', markersize=10, label=label)
                     for i, label in enumerate(clean_target_names)]
    plt.legend(handles=custom_legend, loc='upper right')

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
