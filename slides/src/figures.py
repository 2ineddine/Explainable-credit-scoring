"""Figures and numbers of the slide decks, from the saved models (slides/src/generated/).

    python slides/src/figures.py      # after make report: it reads the report's numbers too
    make slides                       # this, then slides/src/build.py

1. Load what the pipeline saved: splits, models, test PDs, reasons (steps 5 to 7).
2. One function per deck: its figures (PDF) and its numbers, \\R{s.<deck>.<name>} in LaTeX.
   Every figure is drawn from our data or our models; the few teaching examples that are
   not (toy tables) are written by hand in the decks and say so.
3. Write generated/slide-numbers.tex.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import catboost
import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from credit_scoring.config import PROJECT_ROOT, get_paths, load_config
from credit_scoring.datasets import load_splits
from credit_scoring.evaluation import figures as style  # the report's colours and matplotlib style
from credit_scoring.evaluation.metrics import approval_curve, approved, bootstrap_auc
from credit_scoring.explain.shap_values import (
    BACKGROUND,
    REFERENCES,
    STEPS,
    reference_applicants,
    tabm_log_odds,
)
from credit_scoring.models.blend import blended_pd, fit_weights, to_log_odds
from credit_scoring.pipeline.step7_report import reason_tables

plt = style.plt
# Constrained layout keeps every label inside the figure size, so a figure is shown at the size
# it was drawn: its fonts stay at 7.5 to 9 pt on the slide.
plt.rcParams.update(
    {"font.size": 9, "axes.titlesize": 9, "figure.constrained_layout.use": True, "savefig.bbox": "standard"}
)  # the PDF is exactly the slot (the report trims it)
OUT = Path(__file__).resolve().parent / "generated"
COLORS, NAMES, INK, MUTED = style.COLORS, style.NAMES, style.INK, style.MUTED
GREY = "#8a8a8a"
# Size of each figure in inches: its width is the slide column it sits in (the text width is
# 5.51 in, so a 0.52 column is 2.87 in); its height is what the slide leaves for it.
SLOT = {
    "ov_auc": (3.03, 2.05),
    "ov_pd": (2.42, 1.65),
    "sc_bins": (2.75, 1.7),
    "sc_scores": (2.75, 1.75),
    "xgb_boosting": (3.03, 1.85),
    "xgboost_curve": (2.87, 1.75),
    "xgb_importance": (3.03, 1.95),
    "lgb_histogram": (3.03, 1.9),
    "lgb_depths": (3.03, 1.75),
    "lgb_curves": (3.03, 1.85),
    "lgb_importance": (2.87, 2.1),
    "cb_categories": (2.87, 1.85),
    "cb_gaps": (2.87, 1.75),
    "ebm_curves": (5.51, 1.35),
    "ebm_pair": (2.53, 1.95),
    "ebm_applicant": (3.2, 2.2),
    "tabm_rankgauss": (5.51, 1.3),
    "tabm_members": (3.03, 2.0),
    "tabm_curve": (2.87, 1.75),
    "blend_corr": (2.59, 2.2),
    "blend_weights": (2.75, 1.85),
    "blend_approval": (2.87, 1.85),
    "rc_applicant": (2.87, 2.0),
    "rc_first": (3.03, 1.95),
    "rc_path": (2.53, 1.6),
}
ARCHIVE = PROJECT_ROOT / "artifacts/archive/v3_ebm_unregularised"  # the EBM before reg_lambda
CUT: list[str] = []  # figures with text past their edge (save), reported at the end (main)


# ============================================================================
# 1. What the pipeline saved
# ============================================================================
class Saved:
    """Splits, models, PDs and reasons of the last pipeline run, loaded once."""

    def __init__(self):
        self.cfg = load_config()
        self.paths = get_paths(self.cfg)
        self.metrics = json.loads((self.paths.reports / "training_metrics.json").read_text())
        self.weights = self.metrics["blend"]["weights"]
        self.X, self.y = load_splits(self.cfg)
        self.models = {name: joblib.load(self.paths.models / f"{name}.joblib") for name in self.weights}
        self.pds = {name: model.predict_proba(self.X["test"]) for name, model in self.models.items()}
        self.pds["blend"] = blended_pd(self.pds, self.weights)
        self.report = report_numbers(self.paths.latex / "generated" / "numbers.tex")
        self.example = int(self.report["example.id"])  # the applicant the report follows
        self.card = self.models["scorecard"]

    def curve(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.paths.reports / f"curve_{name}.csv")

    def importance(self, name: str) -> pd.Series:
        return pd.read_csv(self.paths.reports / f"importance_{name}.csv", index_col=0).iloc[:, 0]


def report_numbers(file: Path) -> dict[str, str]:
    """The report's \\R{} numbers, as written by step 7."""
    pattern = r"\\csname r@(.+?)\\endcsname\{(.*)\}$"
    return dict(re.findall(pattern, file.read_text(), flags=re.MULTILINE))


# ============================================================================
# 2. Helpers
# ============================================================================
def save(fig, name: str) -> None:
    # The PDF is cut at the figure's edge (savefig.bbox standard): note any text drawn past it,
    # for main() to report, rather than lose it silently.
    fig.canvas.draw()
    drawn = fig.get_tightbbox(fig.canvas.get_renderer())  # in inches, like the figure size
    width, height = fig.get_size_inches()
    past = max(-drawn.x0, -drawn.y0, drawn.x1 - width, drawn.y1 - height)
    if past > 0.01:
        CUT.append(f"{name} ({past:.2f} in)")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


def tex(name: str) -> str:
    """A feature name in LaTeX text: underscores escaped, breakable after them."""
    return name.replace("_", r"\_\allowbreak{}")


def num(x: float, digits: int = 0) -> str:
    """1,234.5 with a true minus sign."""
    text = f"{x:,.{digits}f}"
    return text.replace("-", "$-$") if x < 0 and float(text.replace(",", "")) != 0 else text.lstrip("-")


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}\\%"


def feature_value(value) -> str:
    if pd.isna(value):
        return "missing"
    if isinstance(value, str):
        return tex(value)
    return num(value, 0) if abs(value) >= 100 else f"{value:.3g}".replace("-", "$-$")


def label_bars(ax, bars, values, fmt, inside=False) -> None:
    for bar, value in zip(bars, values, strict=True):
        x = bar.get_width()
        ax.annotate(
            fmt(value),
            (x, bar.get_y() + bar.get_height() / 2),
            xytext=(3 if x >= 0 else -3, 0),
            textcoords="offset points",
            va="center",
            ha="left" if x >= 0 else "right",
            fontsize=8,
            color=INK,
        )


def importance_bars(series: pd.Series, color: str, name: str, n: int = 10) -> float:
    """The n strongest features by share of gain; returns the share the n carry together."""
    top = series.head(n)[::-1]
    fig, ax = plt.subplots(figsize=SLOT[name])
    bars = ax.barh(range(len(top)), top.values, color=color, height=0.65)
    ax.set_yticks(range(len(top)), top.index, fontsize=7.5)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("share of the total gain")
    label_bars(ax, bars, top.values, lambda v: f"{100 * v:.1f}%")
    ax.set_xlim(0, top.max() * 1.25)
    save(fig, name)
    return float(top.sum())


def compact(value: float, _=None) -> str:
    """An axis tick: 1.5M, 250k, 0.25."""
    for size, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(value) >= size:
            return f"{value / size:g}{suffix}"
    return f"{value:g}"


def line_legend(ax, groups) -> None:
    """Legend above the plot, with lines (a step histogram's own legend shows boxes)."""
    handles = [plt.matplotlib.lines.Line2D([], [], color=color, lw=1.5) for _, _, color in groups]
    ax.legend(
        handles,
        [label for label, _, _ in groups],
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=len(groups),
        frameon=False,
        fontsize=8,
        borderaxespad=0.2,
    )


def gradient_stats(x: np.ndarray, y: np.ndarray, cuts: np.ndarray, p0: float):
    """G and H per bin at the root, every applicant at the base PD p0 (log loss)."""
    g = p0 - y  # gradient of the log loss in log-odds
    h = np.full_like(g, p0 * (1 - p0), dtype=float)  # hessian
    present = ~np.isnan(x)
    bins = np.searchsorted(cuts, x[present], side="left")  # bin b: (cuts[b-1], cuts[b]]
    G = np.bincount(bins, g[present], minlength=len(cuts) + 1)
    H = np.bincount(bins, h[present], minlength=len(cuts) + 1)
    return G, H, g[~present].sum(), h[~present].sum()


def split_gain(GL, HL, GR, HR, lam=1.0):
    """XGBoost's gain: 1/2 [GL^2/(HL+l) + GR^2/(HR+l) - G^2/(H+l)]."""
    return 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - (GL + GR) ** 2 / (HL + HR + lam))


def best_split(G, H, G_missing, H_missing, lam=1.0):
    """Best threshold, trying the missing values on each side (XGBoost's default direction)."""
    GL, HL = np.cumsum(G)[:-1], np.cumsum(H)[:-1]
    G_all, H_all = G.sum() + G_missing, H.sum() + H_missing
    left = split_gain(GL + G_missing, HL + H_missing, G_all - GL - G_missing, H_all - HL - H_missing, lam)
    right = split_gain(GL, HL, G_all - GL, H_all - HL, lam)
    gain = np.maximum(left, right)
    return gain, int(gain.argmax()), bool(left[gain.argmax()] >= right[gain.argmax()])


# ============================================================================
# 3. Decks
# ============================================================================
def overview(s: Saved, n: dict) -> None:
    y_test = s.y["test"].to_numpy()
    # AUC of every model with its bootstrap interval (same resamples and seed as the report)
    aucs = bootstrap_auc(y_test, s.pds, 1000, s.cfg["seed"])
    order = sorted(s.pds, key=lambda m: roc_auc_score(y_test, s.pds[m]))
    fig, ax = plt.subplots(figsize=SLOT["ov_auc"])
    for i, name in enumerate(order):
        low, high = np.percentile(aucs[name], [2.5, 97.5])
        auc = roc_auc_score(y_test, s.pds[name])
        ax.plot([low, high], [i, i], color=COLORS[name], lw=2, solid_capstyle="round")
        ax.plot(auc, i, "o", color=COLORS[name], ms=6, mec="white", mew=1.2)
        ax.annotate(
            f"{auc:.3f}", (high, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8
        )
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    ax.set_xlabel("test AUC, with its 95% bootstrap interval")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(0.735, 0.815)
    save(fig, "ov_auc")

    # Blend PD of repaid and defaulted applicants, and the PD cut-off at 80% approval
    pd_ = s.pds["blend"]
    rate = s.cfg["approval_rate"]
    cutoff = np.sort(pd_)[int(round(rate * len(pd_))) - 1]
    bins = np.logspace(np.log10(0.003), np.log10(0.8), 60)
    fig, ax = plt.subplots(figsize=SLOT["ov_pd"])
    groups = (("repaid", y_test == 0, GREY), ("defaulted", y_test == 1, INK))
    for _, mask, color in groups:  # share of each group per bin (bins are log-spaced)
        weights = np.full(mask.sum(), 1 / mask.sum())
        ax.hist(pd_[mask], bins=bins, weights=weights, histtype="step", lw=1.5, color=color)
    ax.axvline(cutoff, color=COLORS["blend"], lw=1.5)
    ax.annotate(
        f"cut-off\n{cutoff:.1%}",
        (cutoff, ax.get_ylim()[1] * 0.75),
        xytext=(4, 0),
        textcoords="offset points",
        bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"},  # legible over the curves
        fontsize=8,
        color=INK,
        va="top",
    )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["0.5%", "1%", "2%", "5%", "10%", "20%", "50%"])
    ax.set_yticks([])
    ax.set_xlabel("blend PD (log scale)")
    line_legend(ax, groups)
    save(fig, "ov_pd")
    n["s.ov.cutoff"] = pct(cutoff)
    n["s.ov.applications"] = num(sum(len(v) for v in s.y.values()))
    n["s.ov.base_log_odds"] = num(logit(s.y["train"].mean()), 2)


def scorecard(s: Saved, n: dict) -> None:
    card, X, y = s.card, s.X["train"], s.y["train"].to_numpy()
    feature = "EXT_SOURCE_MEAN"
    bins = card.binner_.bins_[feature]
    table = card.points_table_[card.points_table_["feature"] == feature]

    # 1. Fine classes (20 quantile bins) and the coarse classes the card keeps
    x = X[feature].to_numpy()
    present = ~np.isnan(x)
    fine = pd.qcut(x[present], 20, duplicates="drop")
    fine_rate = pd.Series(y[present]).groupby(fine, observed=True).mean()
    fine_mid = pd.Series(x[present]).groupby(fine, observed=True).median()
    fig, ax = plt.subplots(figsize=SLOT["sc_bins"])
    ax.plot(fine_mid, fine_rate, "o", color=GREY, ms=4, label="20 fine classes")
    lo, hi = np.nanpercentile(x, [0.5, 99.5])
    edges = np.concatenate([[lo], bins.edges[np.isfinite(bins.edges)], [hi]])
    rates = bins.events / bins.n
    for i in range(len(rates)):
        ax.plot(
            edges[i : i + 2],
            [rates[i]] * 2,
            color=COLORS["scorecard"],
            lw=2.5,
            solid_capstyle="butt",
            label="6 coarse classes" if i == 0 else None,
        )
    ax.axhline(y.mean(), color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.annotate(
        f"average {y.mean():.1%}",
        (lo, y.mean()),
        xytext=(2, -3),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8,
        color=MUTED,
    )
    style._percent(ax)
    ax.set_xlabel("mean of the three external credit scores")
    ax.set_ylabel("default rate")
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "sc_bins")

    # 2. The coarse-classing table of that characteristic, as on the card
    rows = []
    for _, r in table.iterrows():
        label = re.sub(r"-?inf", lambda m: rf"${m[0][:-3]}\infty$", str(r["bin"]))  # -inf, inf
        label = label.replace(" or Missing", ", or missing")
        rows.append(
            f"{label} & {pct(r['share'], 0)} & {pct(r['event_rate'])} & {num(r['woe'], 2)} & "
            f"{r['iv_contribution']:.3f} & {int(r['points'])} \\\\"
        )
    n["ScWoeRows"] = "\n".join(rows)
    n["s.sc.iv"] = f"{card.iv_[feature]:.2f}"

    # 3. Selection funnel: IV filter, correlation filter (capped at max_features), sign check
    candidates = card._filter_by_iv()
    kept = card._drop_correlated(card.binner_.transform(X[candidates]), candidates)
    examined = candidates.index(kept[-1]) + 1  # the walk stops when max_features are kept
    dropped = [f for f in kept if f not in card.features_]
    n["s.sc.all"] = str(len(card.iv_))
    n["s.sc.iv_kept"] = str(len(candidates))
    n["s.sc.corr_kept"] = str(len(kept))
    n["s.sc.examined"] = str(examined)
    n["s.sc.correlated"] = str(examined - len(kept))
    n["s.sc.final"] = str(len(card.features_))
    escaped = [f.replace("_", r"\_") for f in dropped]  # in running text: no break inside a name
    n["s.sc.dropped"] = " and ".join(rf"\mbox{{\texttt{{{f}}}}}" for f in escaped)
    n["s.sc.seconds"] = num(s.metrics["scorecard"]["seconds"], 0)  # the report rounds it to minutes
    n["s.sc.factor"] = num(card.factor, 2)
    n["s.sc.offset"] = num(card.offset, 1)
    n["s.sc.intercept"] = num(card.model_.intercept_[0], 3)
    n["s.sc.coef_ext"] = num(card.coef_[feature], 3)

    # 4. The card of the example applicant: points per characteristic, total, PD
    applicant = s.X["test"].loc[[s.example]]
    points = card.points(applicant).iloc[0]
    rows = [
        f"{tex(f)} & {feature_value(applicant[f].iloc[0])} & {int(points[f])} \\\\" for f in card.features_
    ]
    n["ScCardRows"] = "\n".join(rows)
    score = int(points.sum())
    n["s.sc.example_score"] = str(score)
    n["s.sc.example_pd"] = pct(card.predict_proba(applicant)[0])
    n["s.sc.example_pd_from_score"] = pct(1 / (1 + np.exp((score - card.offset) / card.factor)))
    n["s.sc.ext_bin_points"] = str(int(points[feature]))
    n["s.sc.score_600_pd"] = pct(1 / 51)

    # 5. Scores of repaid and defaulted test applicants
    scores = card.score(s.X["test"])
    y_test = s.y["test"].to_numpy()
    fig, ax = plt.subplots(figsize=SLOT["sc_scores"])
    bands = np.arange(np.floor(scores.min() / 10) * 10, scores.max() + 10, 10)
    groups = (("repaid", y_test == 0, GREY), ("defaulted", y_test == 1, INK))
    for _, mask, color in groups:
        ax.hist(scores[mask], bins=bands, density=True, histtype="step", lw=1.5, color=color)
    ax.set_yticks([])
    ax.set_xlabel("scorecard points (higher = safer), 10-point bands")
    line_legend(ax, groups)
    save(fig, "sc_scores")
    n["s.sc.median_repaid"] = str(int(np.median(scores[y_test == 0])))
    n["s.sc.median_defaulted"] = str(int(np.median(scores[y_test == 1])))


def xgboost_deck(s: Saved, n: dict) -> None:
    X, y = s.X["train"], s.y["train"].to_numpy()
    p0 = y.mean()

    # 1. A depth-2 tree on our data (scikit-learn CART, the building block)
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=2000, random_state=s.cfg["seed"])
    tree.fit(X[numeric], y)
    t = tree.tree_
    leaf = pd.Series(tree.apply(X[numeric]))
    rate, size = pd.Series(y).groupby(leaf).mean(), leaf.value_counts()
    node = {"root": 0, "left": t.children_left[0], "right": t.children_right[0]}
    for side in ("left", "right"):
        i = node[side]
        node[f"{side}left"], node[f"{side}right"] = t.children_left[i], t.children_right[i]
    for name in ("root", "left", "right"):
        i = node[name]
        n[f"s.xgb.tree.{name}.feature"] = tex(numeric[t.feature[i]])
        n[f"s.xgb.tree.{name}.threshold"] = f"{t.threshold[i]:.3g}"
        n[f"s.xgb.tree.{name}.missing"] = "yes" if t.missing_go_to_left[i] else "no"
    for name in ("leftleft", "leftright", "rightleft", "rightright"):
        i = node[name]
        n[f"s.xgb.tree.{name}.n"] = num(size[i])
        n[f"s.xgb.tree.{name}.rate"] = pct(rate[i])

    # 2. Boosting on one feature: the model after 1, 3, 10 and 100 trees
    feature = "EXT_SOURCE_MEAN"
    one = xgb.XGBClassifier(
        n_estimators=100, max_depth=2, learning_rate=0.3, tree_method="hist", random_state=s.cfg["seed"]
    ).fit(X[[feature]], y)
    x = X[feature].to_numpy()
    lo, hi = np.nanpercentile(x, [0.5, 99.5])
    grid = pd.DataFrame({feature: np.linspace(lo, hi, 300)})
    present = ~np.isnan(x)
    groups = pd.qcut(x[present], 40)
    fig, ax = plt.subplots(figsize=SLOT["xgb_boosting"])
    ax.plot(
        pd.Series(x[present]).groupby(groups, observed=True).median(),
        pd.Series(y[present]).groupby(groups, observed=True).mean(),
        "o",
        ms=3.5,
        color=GREY,
        label="observed (40 groups)",
    )
    shades = ["#b3ebe0", "#5fd3bb", "#00a383", "#005c4a"]  # one hue, light to dark: more trees
    for trees, color in zip((1, 3, 10, 100), shades, strict=True):
        ax.plot(
            grid[feature],
            one.predict_proba(grid, iteration_range=(0, trees))[:, 1],
            color=color,
            lw=1.8,
            label=f"after {trees} tree{'s' if trees > 1 else ''}",
        )
    style._percent(ax)
    ax.set_xlabel("mean of the three external credit scores")
    ax.set_ylabel("PD")
    ax.legend(loc="upper right", fontsize=7.5)
    save(fig, "xgb_boosting")

    # 3. The first split, worked out: G, H, leaf values and gain at the root
    cuts = np.unique(np.nanquantile(x, np.linspace(0, 1, 257)[1:-1]))  # XGBoost's hist: up to 256 bins
    G, H, Gm, Hm = gradient_stats(x, y, cuts, p0)
    gain, b, missing_left = best_split(G, H, Gm, Hm)
    GL, HL = G[: b + 1].sum() + (Gm if missing_left else 0), H[: b + 1].sum() + (Hm if missing_left else 0)
    GR, HR = G.sum() + Gm - GL, H.sum() + Hm - HL
    nL = int(np.sum(x <= cuts[b]) + (np.isnan(x).sum() if missing_left else 0))
    n["s.xgb.p0"] = pct(p0)
    n["s.xgb.g_bad"] = num(p0 - 1, 3)
    n["s.xgb.g_good"] = num(p0, 3)
    n["s.xgb.h"] = num(p0 * (1 - p0), 4)
    n["s.xgb.split"] = f"{cuts[b]:.3f}"
    n["s.xgb.split_missing"] = "left (riskier side)" if missing_left else "right"
    for side, (Gs, Hs, ns) in {"L": (GL, HL, nL), "R": (GR, HR, len(x) - nL)}.items():
        n[f"s.xgb.n{side}"] = num(ns)
        n[f"s.xgb.G{side}"] = num(Gs, 0)
        n[f"s.xgb.H{side}"] = num(Hs, 0)
        n[f"s.xgb.w{side}"] = num(-Gs / (Hs + 1), 3)
        n[f"s.xgb.pd{side}"] = pct(expit(logit(p0) - Gs / (Hs + 1)))
    n["s.xgb.gain"] = num(gain[b], 0)
    n["s.xgb.mcw_applicants"] = num(30 / (p0 * (1 - p0)))

    # 4. Training curve and importance of the real model
    learning_curve("xgboost", s, n)
    n["s.xgb.top10"] = pct(importance_bars(s.importance("xgboost"), COLORS["xgboost"], "xgb_importance"), 0)
    seconds = s.metrics["xgboost"]["seconds"]
    trained = s.metrics["xgboost"]["best_iteration"] + s.cfg["early_stopping_rounds"]
    n["s.xgb.trained"] = num(trained)
    n["s.xgb.seconds_per_tree"] = num(seconds / trained, 2)


def learning_curve(name: str, s: Saved, n: dict) -> None:
    """Validation log loss as trees are added; the kept tree count and the patience window."""
    curve, best = s.curve(name), s.metrics[name]["best_iteration"]
    fig, ax = plt.subplots(figsize=SLOT[f"{name}_curve"])
    ax.plot(curve["iteration"], curve["logloss"], color=COLORS[name], lw=1.6)
    best_loss = s.metrics[name]["valid"]["log_loss"]
    ax.axvspan(best, curve["iteration"].max(), color="#efefef", lw=0)
    ax.plot(best, best_loss, "o", color=COLORS[name], mec="white", mew=1.2, ms=6)
    ax.annotate(
        f"kept: {best:,} trees",
        (best, best_loss),
        xytext=(-6, 9),
        textcoords="offset points",
        ha="right",
        fontsize=8,
    )
    ax.annotate(
        "patience:\n200 more trees",
        (curve["iteration"].max(), ax.get_ylim()[1]),
        xytext=(-3, -3),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=7.5,
        color=MUTED,
    )
    ax.set_ylim(best_loss - 0.002, best_loss + 0.012)
    ax.set_xlabel("trees")
    ax.set_ylabel("validation log loss")
    save(fig, f"{name}_curve")


def lightgbm_deck(s: Saved, n: dict) -> None:
    X, y = s.X["train"], s.y["train"].to_numpy()
    p0 = y.mean()
    feature = "EXT_SOURCE_MEAN"
    x = X[feature].to_numpy()

    # 1. Histogram split finding at the root: G per bin, then the gain of each threshold
    cuts = np.unique(np.nanquantile(x, np.linspace(0, 1, 65)[1:-1]))  # 64 bins shown (LightGBM: 255)
    G, H, Gm, Hm = gradient_stats(x, y, cuts, p0)
    gain, b, _ = best_split(G, H, Gm, Hm)
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=SLOT["lgb_histogram"], sharex=True, gridspec_kw={"hspace": 0.25}
    )
    centres = np.arange(len(G))
    top.bar(centres, G, color=[COLORS["lightgbm"] if g < 0 else GREY for g in G], width=0.8)
    top.axhline(0, color=MUTED, lw=0.6)
    top.set_ylabel("sum of\ngradients G", fontsize=8)
    bottom.plot(centres[:-1] + 0.5, gain / gain.max(), color=INK, lw=1.4)
    bottom.plot(b + 0.5, 1, "o", color=COLORS["lightgbm"], mec="white", ms=6)
    bottom.annotate(
        f"best: ≤ {cuts[b]:.2f}",
        (b + 0.5, 1),
        xytext=(6, -4),
        textcoords="offset points",
        fontsize=8,
        va="top",
    )
    bottom.set_ylabel("gain\n(best = 1)", fontsize=8)
    bottom.set_xlabel(f"bins of {feature} (64 of up to 255)")
    bottom.set_xticks([])
    save(fig, "lgb_histogram")

    # 2. Leaf depths: leaf-wise trees (LightGBM) against depth-wise ones (XGBoost)
    booster = s.models["lightgbm"].model_.booster_
    dump = booster.dump_model(num_iteration=s.metrics["lightgbm"]["best_iteration"])["tree_info"]
    lgb_depths = [d for tree in dump for d in leaf_depths(tree["tree_structure"])]
    xgb_dump = s.models["xgboost"].model_.get_booster().get_dump()[: s.metrics["xgboost"]["best_iteration"]]
    xgb_depths = [
        len(line) - len(line.lstrip("\t"))
        for tree in xgb_dump
        for line in tree.splitlines()
        if "leaf=" in line
    ]
    fig, ax = plt.subplots(figsize=SLOT["lgb_depths"])
    top_depth = max(lgb_depths)
    edges = np.arange(0.5, top_depth + 1.5)
    for name, depths in (("lightgbm", lgb_depths), ("xgboost", xgb_depths)):
        ax.hist(
            depths, bins=edges, density=True, histtype="step", lw=1.6, color=COLORS[name], label=NAMES[name]
        )
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("depth of a leaf")
    ax.set_ylabel("share of leaves")
    ax.legend()
    save(fig, "lgb_depths")
    leaves = [tree["num_leaves"] for tree in dump]
    n["s.lgb.max_depth"] = str(top_depth)
    n["s.lgb.mean_depth"] = num(np.mean(lgb_depths), 1)
    n["s.lgb.xgb_mean_depth"] = num(np.mean(xgb_depths), 1)
    n["s.lgb.xgb_max_depth"] = str(max(xgb_depths))
    limit = s.cfg["boosting"]["xgboost"]["max_depth"]
    n["s.lgb.xgb_at_limit"] = pct(
        np.mean(np.array(xgb_depths) == limit), 0
    )  # XGBoost leaves at its max depth
    n["s.lgb.beyond_limit"] = pct(
        np.mean(np.array(lgb_depths) > limit), 0
    )  # LightGBM leaves deeper than that
    n["s.lgb.full_trees"] = pct(np.mean(np.array(leaves) == 31), 0)
    n["s.lgb.mean_leaves"] = num(np.mean(leaves), 1)
    n["s.lgb.xgb_mean_leaves"] = num(
        np.mean([sum("leaf=" in line for line in t.splitlines()) for t in xgb_dump]), 1
    )

    # 3. The three boosters' training curves, and seconds per tree
    fig, ax = plt.subplots(figsize=SLOT["lgb_curves"])
    for name in style.BOOSTING:
        curve, best = s.curve(name), s.metrics[name]["best_iteration"]
        ax.plot(curve["iteration"], curve["logloss"], color=COLORS[name], lw=1.5, label=NAMES[name])
        ax.plot(best, s.metrics[name]["valid"]["log_loss"], "o", color=COLORS[name], mec="white", ms=6)
    ax.set_ylim(0.2335, 0.2440)
    ax.set_xlabel("trees")
    ax.set_ylabel("validation log loss")
    ax.legend()
    save(fig, "lgb_curves")
    for name in style.BOOSTING:
        trained = s.metrics[name]["best_iteration"] + s.cfg["early_stopping_rounds"]
        n[f"s.{name}.per_tree"] = num(s.metrics[name]["seconds"] / trained, 2)
    n["s.lgb.top10"] = pct(importance_bars(s.importance("lightgbm"), COLORS["lightgbm"], "lgb_importance"), 0)


def leaf_depths(node: dict, depth: int = 0) -> list[int]:
    if "left_child" not in node:
        return [depth]
    return leaf_depths(node["left_child"], depth + 1) + leaf_depths(node["right_child"], depth + 1)


def catboost_deck(s: Saved, n: dict) -> None:
    model = s.models["catboost"]
    X, y = s.X["train"], s.y["train"]

    # 1. A categorical feature: small categories have noisy default rates
    feature = "ORGANIZATION_TYPE"
    stats = y.groupby(X[feature].astype(str)).agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=SLOT["cb_categories"])
    ax.scatter(
        stats["size"], stats["mean"], s=14, color=COLORS["catboost"], edgecolor="white", lw=0.6, zorder=3
    )
    ax.axhline(y.mean(), color=MUTED, lw=0.8, ls=(0, (3, 3)))
    ax.set_xscale("log")
    style._percent(ax)
    ax.set_xlabel(f"applicants per {feature} value (log)", fontsize=8)
    ax.set_ylabel("default rate")
    save(fig, "cb_categories")
    n["s.cb.org_categories"] = str(len(stats))
    n["s.cb.org_small"] = str(int((stats["size"] < 1000).sum()))
    n["s.cb.org_min_rate"] = pct(stats["mean"].min())
    n["s.cb.org_max_rate"] = pct(stats["mean"].max())

    # 2. Categorical features of the model
    cardinality = {c: len(v) for c, v in model.categories_.items()}
    n["s.cb.n_cat"] = str(len(cardinality))
    n["s.cb.n_binary"] = str(sum(v <= 2 for v in cardinality.values()))
    n["s.cb.max_card"] = str(max(cardinality.values()))
    n["s.cb.max_card_name"] = tex(max(cardinality, key=cardinality.get))

    # 3. The first tree: six questions, the same at every node of a level
    pool = catboost.Pool(model.prepare(s.X["valid"].head(5)), cat_features=list(model.categories_))
    splits = model.model_._get_tree_splits(0, pool)
    rows = [f"{depth + 1} & {split_text(text)} \\\\" for depth, text in enumerate(splits)]
    n["CbSplitRows"] = "\n".join(rows)
    n["s.cb.leaves"] = str(2 ** len(splits))

    # 4. Overfitting: train AUC minus validation AUC of every model
    gaps = {m: s.metrics[m]["train"]["auc"] - s.metrics[m]["valid"]["auc"] for m in s.weights}
    order = sorted(gaps, key=gaps.get)
    fig, ax = plt.subplots(figsize=SLOT["cb_gaps"])
    bars = ax.barh(range(len(order)), [gaps[m] for m in order], color=[COLORS[m] for m in order], height=0.6)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    label_bars(ax, bars, [gaps[m] for m in order], lambda v: f"{v:.3f}")
    ax.set_xlim(0, max(gaps.values()) * 1.2)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("train AUC − validation AUC (overfitting)")
    save(fig, "cb_gaps")


def split_text(text: str) -> str:
    """CatBoost's split description, readable: 'EXT_SOURCE_3, border=0.4' -> 'EXT_SOURCE_3 > 0.4'."""
    match = re.match(r"^(.*?), (?:bin|border)=(.*)$", text)
    if match:
        return rf"\texttt{{{tex(match.group(1))}}} $>$ {feature_value(float(match.group(2)))}"
    return rf"\texttt{{{tex(text)}}}"


def ebm_deck(s: Saved, n: dict) -> None:
    ebm = s.models["ebm"].model_
    X = s.X["train"]
    importance = pd.Series(ebm.term_importances(), index=ebm.term_names_).sort_values(ascending=False)
    numeric = [i for i, t in enumerate(ebm.feature_types_in_) if t == "continuous"]
    mains = [ebm.term_names_[i] for i, f in enumerate(ebm.term_features_) if len(f) == 1 and f[0] in numeric]
    pairs = [name for name in importance.index if " & " in name]

    # 1. The four strongest numeric curves, with their spread over the 8 bags
    top = [name for name in importance.index if name in mains][:4]
    fig, axes = plt.subplots(1, 4, figsize=SLOT["ebm_curves"], gridspec_kw={"wspace": 0.35})
    for ax, name in zip(axes, top, strict=True):
        t = ebm.term_names_.index(name)
        f = ebm.term_features_[t][0]
        cuts = ebm.bins_[f][0]
        scores, sd = ebm.term_scores_[t][1:-1], ebm.standard_deviations_[t][1:-1]  # drop missing, unknown
        lo, hi = np.nanpercentile(X[name], [1, 99])
        xs = np.concatenate([[lo], cuts, [hi]])
        keep = (xs[:-1] < hi) & (xs[1:] > lo)
        steps_x = np.clip(np.repeat(xs, 2)[1:-1], lo, hi).reshape(-1, 2)[keep].ravel()
        steps_y = np.repeat(scores, 2).reshape(-1, 2)[keep].ravel()
        band = np.repeat(sd, 2).reshape(-1, 2)[keep].ravel()
        ax.fill_between(steps_x, steps_y - band, steps_y + band, color=COLORS["ebm"], alpha=0.18, lw=0)
        ax.plot(steps_x, steps_y, color=COLORS["ebm"], lw=1.3)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(name, fontsize=7.5, loc="left", color=INK)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(compact))  # 500k, not 0.5 x 1e6
        ax.locator_params(axis="x", nbins=3)
    axes[0].set_ylabel("log-odds added", fontsize=8)
    save(fig, "ebm_curves")
    n["s.ebm.terms"] = str(len(ebm.term_names_))
    n["s.ebm.pairs"] = str(len(pairs))
    unbroken = {f: f.replace("_", r"\_") for p in pairs[:3] for f in p.split(" & ")}  # never split a name
    n["s.ebm.top_pairs"] = ", ".join(
        r" $\times$ ".join(rf"\mbox{{\texttt{{{unbroken[f]}}}}}" for f in p.split(" & ")) for p in pairs[:3]
    )
    n["s.ebm.intercept"] = num(float(np.ravel(ebm.intercept_)[0]), 2)
    n["s.ebm.max_bins_used"] = num(max(len(ebm.bins_[f][0]) + 1 for f in numeric))

    # 2. The strongest numeric pair, as a heat map over its 2-D bins
    pair = next(
        p
        for p in pairs
        if all(ebm.feature_types_in_[f] == "continuous" for f in ebm.term_features_[ebm.term_names_.index(p)])
    )
    t = ebm.term_names_.index(pair)
    fa, fb = ebm.term_features_[t]
    scores = ebm.term_scores_[t][1:-1, 1:-1]
    limit = np.abs(scores).max()
    fig, ax = plt.subplots(figsize=SLOT["ebm_pair"])
    mesh = ax.pcolormesh(scores.T, cmap="RdBu_r", vmin=-limit, vmax=limit)
    for f, ticks in ((fa, ax.set_xticks), (fb, ax.set_yticks)):
        cuts = ebm.bins_[f][-1]
        positions = np.linspace(0, len(cuts), 4).round().astype(int)[1:-1]
        ticks(positions, [f"{cuts[p - 1]:.3g}" for p in positions], fontsize=7)
    ax.set_xlabel(ebm.feature_names_in_[fa], fontsize=8)
    ax.set_ylabel(ebm.feature_names_in_[fb], fontsize=8)
    ax.grid(False)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.03)
    bar.set_label("log-odds added", fontsize=7.5)
    bar.ax.tick_params(labelsize=7)
    save(fig, "ebm_pair")
    n["s.ebm.pair"] = (
        rf"\texttt{{{tex(ebm.feature_names_in_[fa])}}} $\times$ \texttt{{{tex(ebm.feature_names_in_[fb])}}}"
    )

    # 3. One applicant, term by term: intercept + terms = log-odds, exactly
    applicant = s.X["test"].loc[[s.example], s.models["ebm"].features_]
    terms = pd.Series(ebm.eval_terms(applicant)[0], index=ebm.term_names_)
    base = float(np.ravel(ebm.intercept_)[0])
    shown = terms.reindex(terms.abs().sort_values(ascending=False).index[:7])
    rest = terms.sum() - shown.sum()
    labels = ["intercept", *shown.index, f"other {len(terms) - len(shown)} terms"]
    values = [base, *shown.values, rest]
    fig, ax = plt.subplots(figsize=SLOT["ebm_applicant"])
    start = 0.0
    for i, value in enumerate(values):
        color = MUTED if i == 0 else (INK if value > 0 else "#b9b9b9")
        ax.barh(i, value, left=start, color=color, height=0.62)
        ax.annotate(
            f"{value:+.2f}",
            (start + value if value > 0 else start, i),
            xytext=(3, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
        )
        start += value
    ax.axvline(start, color=COLORS["ebm"], lw=1.4)
    ax.set_title(
        f"sum (green line): log-odds {start:.2f}, PD {expit(start):.1%}", fontsize=8, loc="right", color=INK
    )
    ax.set_yticks(range(len(labels)), [lab.replace(" & ", " × ") for lab in labels], fontsize=7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("log-odds of default")
    save(fig, "ebm_applicant")
    n["s.ebm.example_pd"] = pct(s.pds["ebm"][s.X["test"].index.get_loc(s.example)])
    n["s.ebm.example_log_odds"] = num(start, 2)

    # 4. The missing-annuity bins before and after the L2 step penalty (reg_lambda)
    before = joblib.load(ARCHIVE / "ebm.joblib").model_
    rows = []
    for name in ("ANNUITY_TO_CREDIT", "AMT_ANNUITY", "ANNUITY_TO_INCOME", "TOTAL_ANNUITY_TO_INCOME"):
        old, new = (m.term_scores_[m.term_names_.index(name)][0] for m in (before, ebm))
        missing, unbroken = X[name].isna(), name.replace("_", r"\_")
        rows.append(
            f"\\texttt{{{unbroken}}} & {missing.sum()} & {int(s.y['train'][missing].sum())} & "
            f"{num(old, 1)} & {num(new, 2)} \\\\"
        )
    n["EbmMissingRows"] = "\n".join(rows)
    old_auc = pd.read_csv(ARCHIVE / "model_comparison.csv", index_col=0)
    n["s.ebm.auc_before"] = f"{old_auc.loc['ebm', 'test_auc']:.4f}"
    n["s.ebm.auc_after"] = f"{s.metrics['ebm']['test']['auc']:.4f}"
    n["s.ebm.lambda"] = str(s.cfg["ebm"]["reg_lambda"])
    n["s.ebm.missing_h"] = num(9 * s.y["train"].mean() * (1 - s.y["train"].mean()), 2)


def tabm_deck(s: Saved, n: dict) -> None:
    tabm = s.models["tabm"]
    prepared, network = tabm.inputs_, tabm.model_.eval()
    X = s.X["train"]

    # 1. Rank-gauss: a skewed amount becomes a normal input
    feature = "AMT_INCOME_TOTAL"
    sample = X.sample(20_000, random_state=s.cfg["seed"])
    after = prepared.rank_gauss_.transform(sample[prepared.numeric_])[:, prepared.numeric_.index(feature)]
    before = sample[feature].to_numpy()
    fig, (left, right) = plt.subplots(1, 2, figsize=SLOT["tabm_rankgauss"], gridspec_kw={"wspace": 0.25})
    left.hist(before[before < np.nanpercentile(before, 99.5)] / 1000, bins=60, color=GREY)
    left.set_xlabel(f"{feature} (thousands)")
    left.text(
        0.98,
        0.95,
        "top 0.5% not shown",
        transform=left.transAxes,
        ha="right",
        va="top",
        fontsize=7,
        color=MUTED,
    )
    right.hist(after, bins=60, color=COLORS["tabm"])
    right.set_xlabel("after rank-gauss: Φ⁻¹(rank)")
    for ax in (left, right):
        ax.set_yticks([])
    save(fig, "tabm_rankgauss")

    # 2. Inputs and parameters: shared weights against per-member ones
    n_numeric, n_flags = len(prepared.numeric_), len(prepared.missing_flags_)
    n_inputs = prepared.transform(X.head(1)).shape[1]
    shared = sum(
        p.numel()
        for name, p in network.named_parameters()
        if name.endswith("weight") and p.ndim == 2 and not name.startswith("output")
    )
    total = sum(p.numel() for p in network.parameters())
    k = s.cfg["tabm"]["k"]
    one_member = shared + (total - shared) / k  # the shared matrices plus one member's own parameters
    n["s.tabm.numeric"] = str(n_numeric)
    n["s.tabm.flags"] = str(n_flags)
    n["s.tabm.inputs"] = str(n_inputs)
    n["s.tabm.onehot"] = str(n_inputs - n_numeric - n_flags)
    n["s.tabm.params"] = num(total)
    n["s.tabm.shared"] = num(shared)
    n["s.tabm.own"] = num((total - shared) / k)
    n["s.tabm.separate"] = num(k * one_member)
    n["s.tabm.saving"] = f"{k * one_member / total:.0f}"

    # 3. The 16 members disagree: their PDs for eight test applicants of rising risk
    pds = s.pds["tabm"]
    order = np.argsort(pds)
    chosen = s.X["test"].iloc[order[(np.linspace(0.05, 0.995, 8) * len(order)).astype(int)]]
    with torch.no_grad():
        members = torch.sigmoid(network(torch.from_numpy(prepared.transform(chosen))).squeeze(-1)).numpy()
    fig, ax = plt.subplots(figsize=SLOT["tabm_members"])
    for i, row in enumerate(members):
        ax.plot(row, np.full(len(row), i), "o", ms=4, color=COLORS["tabm"], alpha=0.45, mew=0)
        ax.plot(row.mean(), i, "|", ms=13, mew=2.2, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5], ["1%", "2%", "5%", "10%", "20%", "50%"])
    ax.set_yticks(range(len(chosen)), [f"#{i}" for i in chosen.index])
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("PD of each member (dots) and their mean (bar)")
    save(fig, "tabm_members")
    spread = members.max(axis=1) / members.min(axis=1)
    n["s.tabm.spread_max"] = f"{spread.max():.1f}"
    n["s.tabm.spread_median"] = f"{np.median(spread):.1f}"

    # 4. Epochs: validation log loss and AUC, and the epoch kept
    curve, best = s.curve("tabm"), s.metrics["tabm"]["best_iteration"]
    fig, ax = plt.subplots(figsize=SLOT["tabm_curve"])
    ax.plot(curve["iteration"], curve["logloss"], "-o", ms=3, color=COLORS["tabm"], lw=1.4)
    ax.plot(
        best,
        curve.set_index("iteration").loc[best, "logloss"],
        "o",
        ms=7,
        color=COLORS["tabm"],
        mec=INK,
        mew=1.2,
    )
    ax.annotate(
        f"kept: epoch {best}",
        (best, curve.set_index("iteration").loc[best, "logloss"]),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        fontsize=8,
    )
    low, high = curve["logloss"].min(), curve["logloss"].max()
    ax.set_ylim(low - 0.35 * (high - low), high + 0.05 * (high - low))  # room for the label under the dot
    ax.set_xlabel("epoch (one pass over the training applicants)")
    ax.set_ylabel("validation log loss")
    save(fig, "tabm_curve")
    n["s.tabm.epochs"] = str(int(curve["iteration"].max()))
    n["s.tabm.seconds_per_epoch"] = num(s.metrics["tabm"]["seconds"] / curve["iteration"].max())
    n["s.tabm.batches"] = num(np.ceil(len(X) / s.cfg["tabm"]["batch_size"]))


def blend_deck(s: Saved, n: dict) -> None:
    names = list(s.weights)
    y_test, y_valid = s.y["test"].to_numpy(), s.y["valid"].to_numpy()

    # 1. How alike are the models? Correlation of their test log-odds
    logits = pd.DataFrame({NAMES[m]: to_log_odds(s.pds[m]) for m in names})
    corr = logits.corr()
    fig, ax = plt.subplots(figsize=SLOT["blend_corr"])
    ax.imshow(corr, cmap="Purples", vmin=0.7, vmax=1.0)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 0.93 else INK,
            )
    ax.set_xticks(range(len(corr)), corr.columns, rotation=40, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(corr)), corr.index, fontsize=7.5)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    save(fig, "blend_corr")
    challengers = [m for m in names if m != "scorecard"]
    pairs = [(a, b) for i, a in enumerate(challengers) for b in challengers[i + 1 :]]
    least = min(pairs, key=lambda p: corr.loc[NAMES[p[0]], NAMES[p[1]]])
    n["s.blend.least_pair"] = f"{NAMES[least[0]]} and {NAMES[least[1]]}"
    n["s.blend.least_corr"] = f"{corr.loc[NAMES[least[0]], NAMES[least[1]]]:.2f}"
    trees = [corr.loc[NAMES[a], NAMES[b]] for a, b in pairs if a in style.BOOSTING and b in style.BOOSTING]
    n["s.blend.trees_corr"] = f"{min(trees):.2f}"

    # 2. The weights, signed
    order = sorted(names, key=lambda m: s.weights[m])
    fig, ax = plt.subplots(figsize=SLOT["blend_weights"])
    bars = ax.barh(
        range(len(order)), [s.weights[m] for m in order], color=[COLORS[m] for m in order], height=0.6
    )
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(order)), [NAMES[m] for m in order])
    label_bars(ax, bars, [s.weights[m] for m in order], lambda v: f"{v:+.2f}")
    ax.set_xlim(min(s.weights.values()) - 0.08, max(s.weights.values()) + 0.09)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("weight on the model's log-odds")
    save(fig, "blend_weights")

    # 3. Blending methods compared on the test split (each fitted on validation)
    valid = {m: s.models[m].predict_proba(s.X["valid"]) for m in names}
    best_single = max(challengers, key=lambda m: s.metrics[m]["valid"]["auc"])
    methods = {
        f"Best single model ({NAMES[best_single]})": s.pds[best_single],
        "Mean of the five challengers' PDs": np.mean([s.pds[m] for m in challengers], axis=0),
        "Mean of their log-odds": expit(np.mean([to_log_odds(s.pds[m]) for m in challengers], axis=0)),
        "Stacking, five challengers": blended_pd(
            s.pds, fit_weights({m: valid[m] for m in challengers}, y_valid)
        ),
        "Stacking, with the scorecard (ours)": s.pds["blend"],
    }
    rows = [
        f"{label} & {roc_auc_score(y_test, p):.4f} & {log_loss(y_test, p):.5f} \\\\"
        for label, p in methods.items()
    ]
    n["BlendMethodRows"] = "\n".join(rows)

    # 4. The decision: default rate among the approved, by approval rate
    rates = np.linspace(0.5, 1.0, 51)
    fig, ax = plt.subplots(figsize=SLOT["blend_approval"])
    for m in ("scorecard", "ebm", "blend"):
        ax.plot(rates, approval_curve(y_test, s.pds[m], rates), color=COLORS[m], lw=1.6, label=NAMES[m])
    mark = s.cfg["approval_rate"]
    ax.axvline(mark, color=MUTED, lw=0.8, ls=(0, (3, 3)))
    style._percent(ax)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("applicants approved (lowest PD first)")
    ax.set_ylabel("default rate of the approved")
    ax.legend(loc="upper left")
    save(fig, "blend_approval")
    n["s.blend.weight_sum"] = num(sum(s.weights.values()), 2)


def reasons_deck(s: Saved, n: dict) -> None:
    card = s.card
    checks = json.loads((s.paths.reports / "explain_checks.json").read_text())
    reasons = {
        m: pd.read_parquet(s.paths.reports / f"reasons_{m}.parquet") for m in ("scorecard", "ebm", "blend")
    }

    # 1. The example applicant: the blend's 16 reasons in scorecard points
    row = reasons["blend"].loc[s.example].astype(float) * card.factor
    order = row.sort_values()
    top4 = row[row > 0].sort_values(ascending=False).index[:4]
    fig, ax = plt.subplots(figsize=SLOT["rc_applicant"])
    colors = [INK if r in top4 else ("#b9b9b9" if v < 0 else GREY) for r, v in order.items()]
    bars = ax.barh(range(len(order)), order.values, color=colors, height=0.68)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(range(len(order)), order.index, fontsize=7)
    label_bars(ax, bars, order.values, lambda v: f"{v:+.0f}")
    ax.set_xlim(order.min() - 6, order.max() + 7)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("points (+ raises the PD)")
    save(fig, "rc_applicant")
    base = checks["blend"]["base"]
    n["s.rc.base_pd"] = pct(expit(base))
    n["s.rc.base_points"] = num(base * card.factor, 0)
    n["s.rc.example_total"] = num(row.sum(), 0)
    n["s.rc.example_pd"] = pct(s.pds["blend"][s.X["test"].index.get_loc(s.example)])
    n["s.rc.example_ig_pd"] = pct(expit(base + row.sum() / card.factor))

    # 2. First reason of each model's refusals
    refused = {m: ~approved(s.pds[m], s.cfg["approval_rate"]) for m in reasons}
    _, first = reason_tables(reasons, refused, card.factor)
    top = first.sort_values("blend", ascending=False).head(6)[::-1]
    fig, ax = plt.subplots(figsize=SLOT["rc_first"])
    height = 0.26
    for i, m in enumerate(("scorecard", "ebm", "blend")):
        ax.barh(
            np.arange(len(top)) + (i - 1) * height,
            top[m],
            height=height,
            color=COLORS[m],
            label=NAMES[m],
            edgecolor="white",
            lw=0.5,
        )
    ax.set_yticks(range(len(top)), top.index, fontsize=7.5)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("share of refusals: first reason")
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "rc_first")

    # 3. Integrated gradients on TabM: the path from a reference applicant to the example
    tabm = s.models["tabm"]
    background = s.X["train"].sample(BACKGROUND, random_state=s.cfg["seed"])
    references = reference_applicants(tabm, background, REFERENCES, s.cfg["seed"])
    reference = references.iloc[[REFERENCES // 2]]
    a, b = (torch.from_numpy(tabm.inputs_.transform(d)) for d in (reference, s.X["test"].loc[[s.example]]))
    network = tabm.model_.eval()
    alphas = np.linspace(0, 1, 101)
    midpoints = (np.arange(STEPS) + 0.5) / STEPS
    with torch.no_grad():
        path = [float(tabm_log_odds(network, a + float(t) * (b - a))) for t in alphas]
        points = [float(tabm_log_odds(network, a + float(t) * (b - a))) for t in midpoints]
    fig, ax = plt.subplots(figsize=SLOT["rc_path"])
    ax.plot(alphas, path, color=COLORS["tabm"], lw=1.6)
    ax.plot(midpoints, points, "o", color=INK, ms=4)
    ax.set_xlabel("α (0: reference, 1: applicant)")
    ax.set_ylabel("TabM log-odds")
    save(fig, "rc_path")
    n["s.rc.path_start"] = num(path[0], 2)
    n["s.rc.path_end"] = num(path[-1], 2)
    n["s.rc.tabm_error"] = num(checks["tabm"]["mean_error"], 3)
    n["s.rc.blend_error"] = num(checks["blend"]["mean_error"], 4)
    n["s.rc.exact_error"] = f"{max(checks[m]['max_error'] for m in checks if m not in ('tabm', 'blend')):.0e}"
    n["s.rc.tabm_seconds"] = num(checks["tabm"]["seconds"] / 60, 0)


# ============================================================================
# 4. Run every deck, write the numbers
# ============================================================================
def write_numbers(numbers: dict[str, str]) -> None:
    lines = ["% Written by slides/src/figures.py: do not edit."]
    for key, value in numbers.items():
        if key[0].isupper():  # table rows: a command, \ScWoeRows
            lines.append(f"\\newcommand{{\\{key}}}{{%\n{value}}}")
        else:
            lines.append(f"\\expandafter\\def\\csname r@{key}\\endcsname{{{value}}}")
    (OUT / "slide-numbers.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    s = Saved()
    numbers: dict[str, str] = {}
    for deck in (
        overview,
        scorecard,
        xgboost_deck,
        lightgbm_deck,
        catboost_deck,
        ebm_deck,
        tabm_deck,
        blend_deck,
        reasons_deck,
    ):
        deck(s, numbers)
        print(f"{deck.__name__}: done")
    write_numbers(numbers)
    print(f"{len(numbers)} numbers, {len(list(OUT.glob('*.pdf')))} figures in {OUT}")
    if CUT:
        raise SystemExit(f"Text cut at the figure's edge, shorten it or widen the slot: {', '.join(CUT)}")


if __name__ == "__main__":
    main()
