import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn import tree
from .style import PALETTE, HEALTH_PALETTE, FIGURE_SIZES

# ── Semantic colour constants ─────────────────────────────────────────────────
_WAIT_COLOR   = PALETTE[3]    # "#0077B6"  cool blue  → calm / passive
_FORAGE_COLOR = "#E76F51"     # warm orange-red → action / risk
_NEUTRAL      = "#888888"
_TEXT         = "#2D2D2D"


def _title(ax, bold_text, subtitle=None):
    """Left-aligned bold title with an optional gray subtitle line."""
    ax.set_title(bold_text, loc="left", fontweight="bold",
                 color=_TEXT, fontsize=14, pad=20 if subtitle else 6)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes,
                fontsize=10, color=_NEUTRAL, va="bottom")


def plot_days_left_frequency(df: pd.DataFrame, save_path: str = None):
    """Bar chart of decision frequency by days remaining with % labels."""
    counts = df["days_left"].value_counts().reindex(range(8, 0, -1), fill_value=0)
    n = len(df)

    fig, ax = plt.subplots(figsize=FIGURE_SIZES["single"])
    bars = ax.bar(range(8), counts.values, color=PALETTE[2], width=0.65,
                  edgecolor="white", linewidth=0.8, zorder=3)

    # Highlight the peak bar
    peak_i = int(counts.values.argmax())
    bars[peak_i].set_color(PALETTE[4])

    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + n * 0.003,
                f"{100 * v / n:.1f}%", ha="center", va="bottom",
                fontsize=9, color=_TEXT)

    ax.set_xticks(range(8))
    ax.set_xticklabels(range(8, 0, -1))
    ax.set_xlabel("Days Remaining")
    ax.set_ylabel("Decisions")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_axisbelow(True)
    _title(ax, "Most decisions happen mid-game (days 5–7)",
           f"N = {n:,} decisions · darkest bar = most frequent state")
    sns.despine(left=True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_life_points_frequency(df: pd.DataFrame, save_path: str = None):
    """Bar chart of decision frequency by life points with health-gradient colours."""
    counts = df["life_points_left"].value_counts().reindex(range(1, 7), fill_value=0)
    n = len(df)

    fig, ax = plt.subplots(figsize=FIGURE_SIZES["single"])
    bars = ax.bar(range(6), counts.values, color=HEALTH_PALETTE, width=0.65,
                  edgecolor="white", linewidth=0.8, zorder=3)

    for bar, v in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + n * 0.003,
                f"{100 * v / n:.1f}%", ha="center", va="bottom",
                fontsize=9, color=_TEXT)

    ax.set_xticks(range(6))
    ax.set_xticklabels(range(1, 7))
    ax.set_xlabel("Life Points Remaining")
    ax.set_ylabel("Decisions")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.set_axisbelow(True)
    _title(ax, "Humans routinely play at low health",
           f"N = {n:,} decisions · colour = health level (red = critical)")
    sns.despine(left=True)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_days_and_life_points(df: pd.DataFrame, save_path: str = None):
    """2-D heatmap of decision density across the (days, LP) state space."""
    ct = pd.crosstab(df["days_left"], df["life_points_left"])
    ct = ct.reindex(index=range(8, 0, -1), columns=range(1, 7), fill_value=0)

    fig, ax = plt.subplots(figsize=FIGURE_SIZES["heatmap"])
    sns.heatmap(
        ct, annot=True, fmt="d",
        cmap="Blues", linewidths=0.4, linecolor="white",
        cbar_kws={"label": "Number of decisions", "shrink": 0.75},
        ax=ax,
    )
    ax.set_xlabel("Life Points Remaining")
    ax.set_ylabel("Days Remaining")
    ax.tick_params(axis="both", rotation=0)
    _title(ax, "State space coverage: which (day, health) pairs do humans visit?",
           "Cell value = number of human decisions recorded in that game state")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def _stacked_action_bar(ax, props, x_labels, x_label_text):
    """Shared helper: draw 100% stacked bars for Wait vs Forage proportions."""
    props[["Wait", "Forage"]].plot(
        kind="bar", stacked=True,
        color=[_WAIT_COLOR, _FORAGE_COLOR],
        edgecolor="white", linewidth=0.5, ax=ax,
    )
    ax.axhline(50, color=_NEUTRAL, linewidth=1.2, linestyle="--", zorder=5)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))

    for i, (_, row) in enumerate(props.iterrows()):
        if row["Forage"] > 8:
            ax.text(i, row["Wait"] + row["Forage"] / 2,
                    f"{row['Forage']:.0f}%",
                    ha="center", va="center",
                    fontsize=9, color="white", fontweight="bold")

    wait_patch   = mpatches.Patch(color=_WAIT_COLOR,   label="Wait")
    forage_patch = mpatches.Patch(color=_FORAGE_COLOR, label="Forage")
    ax.legend(handles=[wait_patch, forage_patch], loc="lower right", frameon=False)
    ax.set_xticklabels(x_labels, rotation=0)
    ax.set_xlabel(x_label_text)
    ax.set_ylabel("Share of decisions")
    sns.despine()


def plot_days_left_action(df: pd.DataFrame, save_path: str = None):
    """100% stacked bar: forage rate by days remaining."""
    ct = df.groupby(["days_left", "action"]).size().unstack(fill_value=0)
    ct.columns = ["Wait", "Forage"]
    ct = ct.reindex(range(8, 0, -1))
    props = ct.div(ct.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=FIGURE_SIZES["single"])
    _stacked_action_bar(ax, props, list(range(8, 0, -1)), "Days Remaining")
    _title(ax, "Foraging rate is remarkably stable across days remaining",
           "Each bar = 100% of decisions at that days_left value · dashed line = 50%")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_life_points_action(df: pd.DataFrame, save_path: str = None):
    """100% stacked bar: forage rate by life points — key behavioural signal."""
    ct = df.groupby(["life_points_left", "action"]).size().unstack(fill_value=0)
    ct.columns = ["Wait", "Forage"]
    ct = ct.reindex(range(1, 7))
    props = ct.div(ct.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=FIGURE_SIZES["single"])
    _stacked_action_bar(ax, props, list(range(1, 7)), "Life Points Remaining")
    _title(ax, "Low health drives foraging — a clear survival instinct",
           "Each bar = 100% of decisions at that life-points value · dashed line = 50%")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def _box_action(ax, df, col, ylabel):
    """Shared helper: box + mean-diamond per action group for a continuous feature."""
    groups = [
        df.loc[df["action"] == 0, col].values,
        df.loc[df["action"] == 1, col].values,
    ]
    bp = ax.boxplot(
        groups, patch_artist=True, widths=0.45,
        medianprops=dict(color="white", linewidth=2.0),
        whiskerprops=dict(linewidth=1.2, color=_NEUTRAL),
        capprops=dict(linewidth=1.2, color=_NEUTRAL),
        flierprops=dict(marker=".", markersize=2, alpha=0.25, color=_NEUTRAL),
    )
    for patch, c in zip(bp["boxes"], [_WAIT_COLOR, _FORAGE_COLOR]):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
        patch.set_linewidth(0)

    # Mean diamonds
    for i, g in enumerate(groups):
        ax.scatter(i + 1, g.mean(), color="white", s=55, zorder=6, marker="D",
                   edgecolors=_TEXT, linewidths=0.6)

    ymax = ax.get_ylim()[1]
    for i, g in enumerate(groups):
        ax.text(i + 1, ymax * 0.97,
                f"mean = {g.mean():.2f}", ha="center", fontsize=9,
                color=_TEXT, va="top")

    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Wait", "Forage"])
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    sns.despine(left=True)


def plot_prob_success_action(df: pd.DataFrame, save_path: str = None):
    """Box + mean diamond: P(success) by action."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZES["single"])
    _box_action(ax, df, "probability_success", "Probability of Success")
    _title(ax, "Humans forage in higher-success environments",
           "Diamond = mean · box = IQR · whiskers = 1.5×IQR")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_prob_threat_action(df: pd.DataFrame, save_path: str = None):
    """Box + mean diamond: P(threat) by action."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZES["single"])
    _box_action(ax, df, "probability_threat", "Probability of Threat")
    _title(ax, "Threat level does not strongly deter foraging",
           "Diamond = mean · box = IQR · whiskers = 1.5×IQR")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_correlation_heatmap(df: pd.DataFrame, names: list, save_path: str = None):
    """Lower-triangle correlation heatmap with readable annotations."""
    corr = df.drop("action", axis=1).corr()
    clean_names = [n.replace("_", " ").title() for n in names]
    corr.columns = clean_names
    corr.index   = clean_names

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=FIGURE_SIZES["heatmap"])
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        vmin=-1, vmax=1, center=0, cmap="RdBu_r",
        linewidths=0.5, linecolor="white",
        annot_kws={"size": 11},
        cbar_kws={"shrink": 0.7, "label": "Pearson r"},
        ax=ax,
    )
    ax.tick_params(axis="x", rotation=30, labelsize=10)
    ax.tick_params(axis="y", rotation=0,  labelsize=10)
    _title(ax, "Feature correlations — most predictors are weakly correlated",
           "Lower triangle only · red = positive, blue = negative")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_decision_tree(clf, feature_names: list, target_names: list,
                       save_path: str = None):
    """Decision tree structure visualisation."""
    fig = plt.figure(figsize=FIGURE_SIZES["heatmap"])
    clean_feature_names = [n.replace("_", " ").title() for n in feature_names]
    clean_target_names  = [n.title() for n in target_names]

    tree.plot_tree(
        clf,
        feature_names=clean_feature_names,
        class_names=clean_target_names,
        impurity=False,
        label="root",
        proportion=True,
        filled=True,
        rounded=True,
        fontsize=10,
    )

    fig.suptitle("Decision Tree: Extracted Human Foraging Policy",
                 x=0.01, y=1.00, ha="left",
                 fontweight="bold", fontsize=14, color=_TEXT)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    legend_handles = [
        plt.Line2D([], [], color=colors[i], marker="o", markersize=10,
                   linestyle="", label=label)
        for i, label in enumerate(clean_target_names)
    ]
    fig.legend(handles=legend_handles, loc="upper right")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
