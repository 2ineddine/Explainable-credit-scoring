"""Figures of the results report, in the colours of the dashboard.

Each function takes plain data and returns a matplotlib Figure; the report step saves it.
Style: thin lines, light horizontal grid, a legend for two series or more, and a few
direct labels on the values the text discusses.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # files only, no window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# One colour per model, the same as on the dashboard (validated for colour blindness)
COLORS = {
    "scorecard": "#257de0",
    "lightgbm": "#f47230",
    "xgboost": "#00b894",
    "catboost": "#f2a600",
    "blend": "#ee7fac",
    "neural_net": "#008a17",
    "tabm": "#6a4ce2",
    "ebm": "#ec4647",
}
NAMES = {
    "scorecard": "Scorecard",
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "blend": "Blend",
    "neural_net": "Neural net",
    "tabm": "TabM",
    "ebm": "EBM",
}
EPOCHS = ("neural_net", "tabm")  # models trained by epochs, not trees
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REPAID, DEFAULTED = "#8a8a8a", INK  # outcome groups: context grey, and ink (red is the EBM)
WIDTH = 6.5  # inches: the text width of the report

plt.rcParams.update(
    {
        "font.family": ["Linux Biolinum O", "DejaVu Sans"],  # the sans of the report's font
        "font.size": 8.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "lines.linewidth": 1.5,
        "legend.frameon": False,
        "figure.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def _title(ax, letter: str, text: str) -> None:
    ax.set_title(f"{letter}   {text}", loc="left", fontsize=9, fontweight="bold", color=INK, pad=10)


def _percent(ax, axis: str = "y", digits: int | None = None) -> None:
    formatter = matplotlib.ticker.PercentFormatter(1.0, decimals=digits)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(formatter)


# ============================================================================
# 1. Decision view: approval trade-off and calibration
# ============================================================================
def decision_figure(
    approval_rates: np.ndarray,
    bad_rates: dict[str, np.ndarray],
    calibration: dict[str, pd.DataFrame],
    mark: float,
) -> plt.Figure:
    """a) default rate among the approved, by approval rate; b) predicted against observed PD."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.6), gridspec_kw={"wspace": 0.28})

    # a) Approval trade-off, with the values at the marked approval rate
    i = int(np.argmin(np.abs(approval_rates - mark)))
    left.axvline(mark, color=AXIS, linewidth=0.8, zorder=0)
    highest = max(bad_rates, key=lambda name: bad_rates[name][i])
    for name, rates in bad_rates.items():
        left.plot(approval_rates, rates, color=COLORS[name], label=NAMES[name])
        left.plot(approval_rates[i], rates[i], "o", color=COLORS[name], markersize=4.5, mec="white", mew=1)
        above = name == highest  # the higher value is labelled above its line, the other below
        left.annotate(
            f"{rates[i]:.2%}",
            (approval_rates[i], rates[i]),
            xytext=(-5, 5 if above else -5),
            textcoords="offset points",
            ha="right",
            va="bottom" if above else "top",
            fontsize=8,
        )
    _percent(left, "x", 0)
    _percent(left, "y")
    left.set_xlabel("Applicants approved (lowest PD first)")
    left.set_ylim(bottom=0)
    _title(left, "a", "Default rate among approved applicants")

    # b) Calibration: deciles of predicted PD
    top = max(max(t["mean_pd"].max(), t["default_rate"].max()) for t in calibration.values()) * 1.08
    right.plot([0, top], [0, top], color=AXIS, linewidth=0.9, linestyle=(0, (4, 3)), zorder=0)
    right.annotate(  # above the middle of the diagonal, where no decile lies
        "perfect calibration",
        (top * 0.45, top * 0.45),
        xytext=(-6, 6),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=MUTED,
    )
    for name, table in calibration.items():
        right.plot(
            table["mean_pd"],
            table["default_rate"],
            "-o",
            color=COLORS[name],
            markersize=3.5,
            mec="white",
            mew=0.8,
            linewidth=1.2,
            label=NAMES[name],
        )
    right.set_xlim(0, top)
    right.set_ylim(0, top)
    _percent(right, "x", 0)
    _percent(right, "y", 0)
    right.set_xlabel("Mean predicted PD (decile of applicants)")
    right.set_ylabel("Observed default rate")
    _title(right, "b", "Calibration on the test split")

    handles, labels = left.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper right", ncol=len(labels), bbox_to_anchor=(0.98, 1.08), fontsize=8.5
    )
    return fig


# ============================================================================
# 2. Training: validation log loss as the models grow
# ============================================================================
def learning_curves_figure(curves: dict[str, pd.DataFrame], kept: dict[str, int]) -> plt.Figure:
    """a) boosting models by number of trees; b) the network(s) by epoch.

    curves: model -> DataFrame(iteration, logloss); kept: model -> iteration kept by early stopping.
    """
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.4), gridspec_kw={"wspace": 0.25, "width_ratios": [1.6, 1]}
    )
    networks = [m for m in curves if m in EPOCHS]
    panels = {left: [m for m in curves if m not in EPOCHS], right: networks}

    for ax, models in panels.items():
        for name in models:
            curve = curves[name]
            ax.plot(curve["iteration"], curve["logloss"], color=COLORS[name], label=NAMES[name])
            best = curve.iloc[int(np.argmin(np.abs(curve["iteration"] - kept[name])))]
            ax.plot(
                best["iteration"],
                best["logloss"],
                "o",
                color=COLORS[name],
                markersize=4.5,
                mec="white",
                mew=1,
            )
        ax.set_ylabel("Validation log loss")

    # The first trees start far above: zoom on the range where early stopping decides
    lowest = min(curves[name]["logloss"].min() for name in panels[left])
    left.set_ylim(lowest - 0.002, lowest + 0.022)
    left.set_xlabel("Number of trees")
    left.legend(loc="upper right", fontsize=8)
    _title(left, "a", "Boosting models")
    right.set_xlabel("Epoch")
    right.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    if len(networks) > 1:
        right.legend(loc="upper right", fontsize=8)
    _title(right, "b", NAMES[networks[0]] if len(networks) == 1 else "Neural networks")
    return fig


# ============================================================================
# 3. The scorecard: points by outcome, and its characteristics
# ============================================================================
def scorecard_figure(scores: np.ndarray, defaulted: np.ndarray, ks: float, iv: pd.Series) -> plt.Figure:
    """a) score distribution of repaid and defaulted loans; b) Information Value of the characteristics."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.7), gridspec_kw={"wspace": 0.75, "width_ratios": [1.15, 1]}
    )

    # a) Score distributions (shares of each group per 10-point band)
    edges = np.arange(np.floor(scores.min() / 10) * 10, np.ceil(scores.max() / 10) * 10 + 10, 10)
    highest = 0.0
    for group, color, label in [(~defaulted, REPAID, "Repaid"), (defaulted, DEFAULTED, "Defaulted")]:
        share, _ = np.histogram(scores[group], bins=edges)
        left.stairs(share / share.sum(), edges, color=color, linewidth=1.5, label=label)
        highest = max(highest, (share / share.sum()).max())
    left.set_ylim(0, highest * 1.3)  # headroom for the legend
    left.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    _percent(left, digits=0)
    left.set_xlabel("Scorecard points (higher = safer)")
    left.set_ylabel("Share of the group")
    left.legend(loc="upper left", fontsize=8)
    left.text(0.98, 0.95, f"KS = {ks:.2f}", transform=left.transAxes, ha="right", va="top", color=INK)
    _title(left, "a", "Points of repaid and defaulted loans")

    # b) Information Value, strongest at the top
    top = iv.head(10)[::-1]
    right.barh(range(len(top)), top.to_numpy(), height=0.62, color=COLORS["scorecard"])
    right.set_yticks(range(len(top)), top.index, fontsize=7.5)
    for y, value in enumerate(top.to_numpy()):
        right.text(value, y, f" {value:.2f}", va="center", fontsize=7.5, color=INK)
    right.grid(False)
    right.spines["left"].set_visible(False)
    right.set_xticks([])
    right.spines["bottom"].set_visible(False)
    _title(right, "b", "Information Value (top 10)")
    return fig


def save(fig: plt.Figure, path_without_suffix) -> None:
    """PDF for the LaTeX report, PNG for the README."""
    for suffix in (".pdf", ".png"):
        fig.savefig(f"{path_without_suffix}{suffix}")
    plt.close(fig)
