import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import tree

def plot_days_left_frequency(df: pd.DataFrame, save_path: str = None):
    counts = df["days_left"].value_counts(sort=False).sort_index(ascending=False)
    custom_counts = pd.Series(counts.values, index=list(range(8, 0, -1)))
    
    plt.figure()
    ax = custom_counts.plot(kind="bar", colormap='Paired')
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Number of days left")
    ax.tick_params(axis='x', rotation=0)
    plt.style.use("fivethirtyeight")
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_life_points_frequency(df: pd.DataFrame, save_path: str = None):
    counts = df["life_points_left"].value_counts(sort=False).sort_index(ascending=False)
    custom_counts = pd.Series(counts.values, index=list(range(6, 0, -1)))
    
    plt.figure()
    ax = custom_counts.plot(kind="bar", colormap='Paired')
    ax.set_ylabel("Frequency")
    ax.set_xlabel("Number of life points left")
    ax.tick_params(axis='x', rotation=0)
    plt.style.use("fivethirtyeight")
    
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_days_and_life_points(df: pd.DataFrame, save_path: str = None):
    counts = df.value_counts(["days_left", "life_points_left"], sort=False).unstack().sort_index(ascending=False)
    custom_counts = pd.DataFrame(counts.values, index=list(range(8, 0, -1)), columns=list(range(6, 0, -1)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True, gridspec_kw={'height_ratios': [1, 5]})

    custom_counts.plot(kind="bar", ax=ax1, legend=False, colormap='Paired')
    ax1.set_ylim(970, 1000)
    ax1.tick_params(axis='x', bottom=False)

    custom_counts.plot(kind="bar", ax=ax2, legend=True, colormap='Paired')
    ax2.set_ylim(0, 650)
    ax2.set_ylabel("Frequency")
    ax2.legend(title="Number of life points left", loc="upper right")

    plt.xlabel("Number of days left")
    plt.style.use("fivethirtyeight")
    plt.subplots_adjust(hspace=0.05)

    d = .008  
    kwargs = dict(transform=ax1.transAxes, color='k', clip_on=False, zorder=100)
    ax1.plot((-d, +d), (-d, +d), **kwargs)        
    ax1.plot((1 - d, 1 + d), (-d, +d), **kwargs)  

    kwargs.update(transform=ax2.transAxes)  
    ax2.plot((-d, +d), (1 - d, 1 + d), **kwargs)  
    ax2.plot((1 - d, 1 + d), (1 - d, 1 + d), **kwargs)  

    ax2.tick_params(axis='x', rotation=0)

    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_days_left_action(df: pd.DataFrame, save_path: str = None):
    counts = df.value_counts(["days_left", "action"], sort=False).unstack().sort_index(ascending=False)
    custom_counts = pd.DataFrame(counts.values, index=list(range(8, 0, -1)), columns=["wait", "forage"])

    plt.figure()
    color = plt.get_cmap("Set1").colors[:2][::-1]
    ax = custom_counts.plot(kind="bar", color=color)
    ax.set_xlabel("Number of days left")
    ax.set_ylabel("Frequency")
    ax.legend(title="Action", loc="upper right")
    ax.tick_params(axis='x', rotation=0)

    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_life_points_action(df: pd.DataFrame, save_path: str = None):
    counts = df.value_counts(["life_points_left", "action"], sort=False).unstack().sort_index(ascending=False)
    custom_counts = pd.DataFrame(counts.values, index=list(range(6, 0, -1)), columns=["wait", "forage"])

    plt.figure()
    color = plt.get_cmap("Set1").colors[:2][::-1]
    ax = custom_counts.plot(kind="bar", color=color)
    ax.set_xlabel("Number of life points left")
    ax.set_ylabel("Frequency")
    ax.legend(title="Action", loc="upper left")
    ax.tick_params(axis='x', rotation=0)

    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_prob_success_action(df: pd.DataFrame, save_path: str = None):
    plt.figure()
    sns.violinplot(x="action", y="probability_success", data=df)
    plt.xlabel("Action")
    plt.ylabel("Probability of Success")
    plt.xticks(ticks=[0, 1], labels=["wait", "forage"])

    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_prob_threat_action(df: pd.DataFrame, save_path: str = None):
    plt.figure()
    sns.violinplot(x="action", y="probability_threat", data=df)
    plt.xlabel("Action")
    plt.ylabel("Probability of Threat")
    plt.xticks(ticks=[0, 1], labels=["wait", "forage"])

    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_correlation_heatmap(df: pd.DataFrame, names: list, save_path: str = None):
    corr = df.drop("action", axis=1).corr()
    corr = corr.set_axis(names, axis='columns', copy=False)
    corr = corr.set_axis(names, axis='index', copy=False)

    plt.figure(figsize=(15,10))
    sns.heatmap(
        corr,
        annot=True,
        vmin=-1,
        vmax=1,
        center=0,
        cmap=sns.diverging_palette(20, 220, n=200)
    )

    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_decision_tree(clf, feature_names: list, target_names: list, save_path: str = None):
    fig = plt.figure(figsize=(10, 10))
    _ = tree.plot_tree(
        clf,
        feature_names=feature_names,
        class_names=target_names,
        impurity=False,
        label="root",
        proportion=True,
        filled=True
    )

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    custom_legend = [plt.Line2D([], [], color=colors[i], marker='o', markersize=10, label=label)
                     for i, label in enumerate(target_names)]
    plt.legend(handles=custom_legend, loc='upper right')

    if save_path:
        plt.savefig(save_path)
    plt.show()
