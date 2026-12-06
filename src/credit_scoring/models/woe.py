"""Weight of Evidence (WoE) binning and Information Value (IV), as used in bank scorecards.

    bad = default (TARGET = 1), good = no default
    WoE of a bin = ln(%good / %bad)        > 0: safer than average, < 0: riskier
    IV           = sum over the bins of (%good - %bad) * WoE
    IV < 0.02 useless | 0.02-0.1 weak | 0.1-0.3 medium | 0.3-0.5 strong | > 0.5 check for leakage

How one characteristic is binned
1. Fine classing: about 20 quantile bins (numbers) or one bin per category (text);
   rare categories are pooled into OTHER.
2. Coarse classing: merge neighbouring bins until
   a) every bin holds at least `min_bin_share` of the applicants,
   b) the bad rate only rises or only falls (numbers only: the card must make sense),
   c) at most `max_bins` remain.
3. Missing values: their own bin if frequent enough, else pooled with the closest bin.

    binner = WoEBinner().fit(X, y)
    binner.iv_                           # IV of every column, strongest first
    binner.bins_["AGE_YEARS"].table()    # the coarse-classing table an analyst reviews
    X_woe = binner.transform(X)          # each value replaced by the WoE of its bin
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OTHER = "__OTHER__"  # pooled rare categories; also receives categories unseen in training


# ============================================================================
# 1. Result: the bins of one characteristic
# ============================================================================
@dataclass
class FeatureBins:
    """Bins, counts and WoE of one characteristic (the missing bin is kept apart)."""

    feature: str
    kind: str  # "numeric" | "categorical"
    edges: np.ndarray = field(default_factory=lambda: np.array([]))  # numeric: bin i = (edge[i-1], edge[i]]
    groups: list = field(default_factory=list)  # categorical: the categories of each bin
    n: np.ndarray = field(default_factory=lambda: np.array([]))  # applicants per bin
    events: np.ndarray = field(default_factory=lambda: np.array([]))  # defaults per bin
    woe: np.ndarray = field(default_factory=lambda: np.array([]))
    missing_n: int = 0
    missing_events: int = 0
    missing_woe: float = 0.0
    missing_merged_into: int | None = None  # bin that took the missing values, if any
    iv: float = 0.0

    @property
    def n_bins(self) -> int:
        """Number of bins, the missing bin aside."""
        return len(self.n)

    @property
    def has_missing_bin(self) -> bool:
        return self.missing_n > 0 and self.missing_merged_into is None

    def labels(self) -> list[str]:
        """Readable bin names: "(0.2, 0.45]" or "Cash loans, Revolving loans"."""
        if self.kind == "categorical":
            return [", ".join(group) for group in self.groups]
        bounds = [-np.inf, *self.edges, np.inf]
        return [f"({low:.4g}, {high:.4g}]" for low, high in zip(bounds[:-1], bounds[1:], strict=True)]

    def table(self) -> pd.DataFrame:
        """One row per bin: the coarse-classing table a risk analyst reviews."""
        labels = self.labels()
        n, events, woe = list(self.n), list(self.events), list(self.woe)
        if self.has_missing_bin:
            labels.append("Missing")
            n.append(self.missing_n)
            events.append(self.missing_events)
            woe.append(self.missing_woe)
        elif self.missing_merged_into is not None:
            labels[self.missing_merged_into] += " or Missing"

        t = pd.DataFrame({"feature": self.feature, "bin": labels, "n": n, "events": events, "woe": woe})
        t[["n", "events"]] = t[["n", "events"]].astype(int)
        good = t["n"] - t["events"]
        t["share"] = t["n"] / t["n"].sum()
        t["event_rate"] = t["events"] / t["n"]
        t["iv_contribution"] = (good / good.sum() - t["events"] / t["events"].sum()) * t["woe"]
        return t


# ============================================================================
# 2. Coarse classing: merging neighbouring bins
# ============================================================================
@dataclass
class Bins:
    """Ordered bins during coarse classing.

    keys[i] lists what bin i holds: quantile edges (numbers) or categories (text).
    """

    n: np.ndarray  # applicants per bin
    events: np.ndarray  # defaults per bin
    keys: list[list]

    def __post_init__(self):
        self.n = np.asarray(self.n, dtype=float)
        self.events = np.asarray(self.events, dtype=float)

    def __len__(self) -> int:
        return len(self.n)

    @property
    def bad_rate(self) -> np.ndarray:
        return self.events / np.maximum(self.n, 1)

    def merge(self, i: int) -> Bins:
        """New bins where bin i and bin i + 1 are one."""
        n = np.delete(self.n, i + 1)
        events = np.delete(self.events, i + 1)
        n[i] += self.n[i + 1]
        events[i] += self.events[i + 1]
        keys = self.keys[:i] + [self.keys[i] + self.keys[i + 1]] + self.keys[i + 2 :]
        return Bins(n, events, keys)


def coarse_class(bins: Bins, min_count: float, max_bins: int, monotonic: bool) -> Bins:
    """Apply the three merging rules, in order."""
    bins = merge_small_bins(bins, min_count)  # a)
    if monotonic:
        bins = make_monotonic(bins)  # b)
    return merge_similar_bins(bins, max_bins)  # c)


def merge_small_bins(bins: Bins, min_count: float) -> Bins:
    """a) Merge the smallest bin into the neighbour with the closest bad rate,
    until every bin holds at least min_count applicants."""
    while len(bins) > 1 and bins.n.min() < min_count:
        i = int(np.argmin(bins.n))
        rate = bins.bad_rate
        if i == len(bins) - 1:
            merge_left = True  # the last bin has no right neighbour
        elif i == 0:
            merge_left = False  # the first bin has no left neighbour
        else:
            merge_left = abs(rate[i] - rate[i - 1]) <= abs(rate[i] - rate[i + 1])
        bins = bins.merge(i - 1 if merge_left else i)
    return bins


def make_monotonic(bins: Bins) -> Bins:
    """b) Merge where the bad rate goes against the overall trend, smallest break first."""
    if len(bins) <= 2:
        return bins
    # Overall trend: slope of the bad rate across the bins, big bins weighing more
    slope = np.polyfit(np.arange(len(bins)), bins.bad_rate, deg=1, w=np.sqrt(bins.n))[0]
    direction = 1 if slope >= 0 else -1

    while len(bins) > 1:
        steps = np.diff(bins.bad_rate) * direction  # a negative step goes against the trend
        breaks = np.where(steps < 0)[0]
        if len(breaks) == 0:
            break
        smallest_break = breaks[np.argmax(steps[breaks])]  # the step closest to zero
        bins = bins.merge(int(smallest_break))
    return bins


def merge_similar_bins(bins: Bins, max_bins: int) -> Bins:
    """c) Merge the two neighbours whose bad rates differ least, until max_bins remain."""
    while len(bins) > max_bins:
        bins = bins.merge(int(np.argmin(neighbour_chi2(bins))))
    return bins


def neighbour_chi2(bins: Bins) -> np.ndarray:
    """Chi-square statistic of each pair of neighbours: low = same bad rate, safe to merge."""
    n1, n2 = bins.n[:-1], bins.n[1:]
    e1, e2 = bins.events[:-1], bins.events[1:]
    pooled_rate = (e1 + e2) / (n1 + n2)
    observed_vs_expected = [
        (e1, n1 * pooled_rate),  # defaults, left bin
        (e2, n2 * pooled_rate),  # defaults, right bin
        (n1 - e1, n1 * (1 - pooled_rate)),  # non-defaults, left bin
        (n2 - e2, n2 * (1 - pooled_rate)),  # non-defaults, right bin
    ]
    return sum((obs - exp) ** 2 / np.maximum(exp, 1e-12) for obs, exp in observed_vs_expected)


# ============================================================================
# 3. The binner
# ============================================================================
class WoEBinner:
    """Fit WoE bins on every column of a DataFrame, then replace values by their WoE."""

    def __init__(
        self,
        max_initial_bins: int = 20,
        max_bins: int = 6,
        min_bin_share: float = 0.05,
        min_category_share: float = 0.005,
        smoothing: float = 0.5,
        monotonic: bool = True,
    ):
        self.max_initial_bins = max_initial_bins  # fine classing: quantile bins
        self.max_bins = max_bins  # coarse classing: final bins
        self.min_bin_share = min_bin_share  # smallest bin, as a share of applicants
        self.min_category_share = min_category_share  # rarer categories go to OTHER
        self.smoothing = smoothing  # added to the counts so that WoE stays finite
        self.monotonic = monotonic
        self.bins_: dict[str, FeatureBins] = {}

    # ---- Fitting ---------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y, on_progress=None) -> WoEBinner:
        """Bin every column. on_progress(done, total) is called after each column."""
        y = np.asarray(y, dtype=float)
        if not set(np.unique(y)) <= {0.0, 1.0}:
            raise ValueError("target must be binary 0/1")
        self.min_count_ = self.min_bin_share * len(y)

        for i, col in enumerate(X.columns, start=1):
            x = X[col]
            is_number = pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x)
            if is_number:
                fb = self._fit_numeric(col, x.to_numpy(float), y)
            else:
                fb = self._fit_categorical(col, x, y)
            self._place_missing(fb)
            self._compute_woe(fb)
            self.bins_[col] = fb
            if on_progress:
                on_progress(i, X.shape[1])
        return self

    def _fit_numeric(self, col: str, x: np.ndarray, y: np.ndarray) -> FeatureBins:
        missing = np.isnan(x)
        fb = FeatureBins(col, "numeric", missing_n=int(missing.sum()), missing_events=int(y[missing].sum()))
        x, y = x[~missing], y[~missing]
        if len(x) == 0:
            return fb

        # 1. Fine classing: quantile edges, right-closed bins (edge[i-1], edge[i]]
        quantiles = np.linspace(0, 1, self.max_initial_bins + 1)[1:-1]
        edges = np.unique(np.quantile(x, quantiles, method="lower"))
        edges = edges[edges < x.max()]  # a cut at the maximum would leave the last bin empty
        bin_of = np.searchsorted(edges, x, side="left")
        n_fine = len(edges) + 1
        fine = Bins(
            n=np.bincount(bin_of, minlength=n_fine),
            events=np.bincount(bin_of, weights=y, minlength=n_fine),
            keys=[[edge] for edge in edges] + [[np.inf]],
        )

        # 2. Coarse classing; a merged bin ends at its largest edge
        coarse = coarse_class(fine, self.min_count_, self.max_bins, self.monotonic)
        fb.edges = np.array([max(key) for key in coarse.keys[:-1]])
        fb.n, fb.events = coarse.n, coarse.events
        return fb

    def _fit_categorical(self, col: str, x: pd.Series, y: np.ndarray) -> FeatureBins:
        missing = x.isna().to_numpy()
        fb = FeatureBins(
            col, "categorical", missing_n=int(missing.sum()), missing_events=int(y[missing].sum())
        )
        if missing.all():
            return fb

        # 1. Fine classing: one bin per category, rare categories pooled into OTHER
        known = pd.DataFrame({"category": x[~missing].astype(str).to_numpy(), "y": y[~missing]})
        counts = known.groupby("category")["y"].agg(["size", "sum"])
        rare = counts["size"] < self.min_category_share * len(y)
        if rare.any():
            pooled = counts[rare].sum()
            counts = counts[~rare].copy()
            counts.loc[OTHER] = pooled
        # Sorted by bad rate, the categories form a scale where neighbours have similar risk
        counts = counts.assign(rate=counts["sum"] / counts["size"]).sort_values("rate")
        fine = Bins(n=counts["size"], events=counts["sum"], keys=[[c] for c in counts.index])

        # 2. Coarse classing (no monotonic rule: the order already is the bad rate)
        coarse = coarse_class(fine, self.min_count_, self.max_bins, monotonic=False)
        fb.groups = [sorted(map(str, key)) for key in coarse.keys]
        fb.n, fb.events = coarse.n, coarse.events
        return fb

    def _place_missing(self, fb: FeatureBins) -> None:
        """3. Missing values too rare for their own bin join the bin with the closest bad rate."""
        if not (0 < fb.missing_n < self.min_count_ and fb.n_bins):
            return
        missing_rate = fb.missing_events / fb.missing_n
        closest = int(np.argmin(np.abs(fb.events / fb.n - missing_rate)))
        fb.missing_merged_into = closest
        fb.n = fb.n.copy()
        fb.events = fb.events.copy()
        fb.n[closest] += fb.missing_n
        fb.events[closest] += fb.missing_events

    def _compute_woe(self, fb: FeatureBins) -> None:
        """WoE of each bin and IV of the characteristic, smoothed so that no log of 0 occurs."""
        n, bad = fb.n, fb.events
        if fb.has_missing_bin:
            n = np.append(n, fb.missing_n)
            bad = np.append(bad, fb.missing_events)
        good = n - bad
        s = self.smoothing
        pct_good = (good + s) / (good.sum() + s * len(n))
        pct_bad = (bad + s) / (bad.sum() + s * len(n))
        woe = np.log(pct_good / pct_bad)

        fb.iv = float(np.sum((pct_good - pct_bad) * woe))
        fb.woe = woe[: fb.n_bins]
        if fb.has_missing_bin:
            fb.missing_woe = float(woe[-1])
        elif fb.missing_merged_into is not None:
            fb.missing_woe = float(fb.woe[fb.missing_merged_into])
        # else: never missing in training, so a missing value later gets WoE 0 (neutral)

    # ---- Applying --------------------------------------------------------------
    def bin_index(self, col: str, x: pd.Series) -> np.ndarray:
        """Bin of each value; -1 = missing (or a new category when there is no OTHER bin)."""
        fb = self.bins_[col]
        if fb.kind == "numeric":
            values = pd.to_numeric(x, errors="coerce").to_numpy(float)
            return np.where(np.isnan(values), -1, np.searchsorted(fb.edges, values, side="left"))
        bin_of_category = {category: i for i, group in enumerate(fb.groups) for category in group}
        unseen = bin_of_category.get(OTHER, -1)
        idx = np.array([bin_of_category.get(str(v), unseen) for v in x.astype("object")])
        return np.where(x.isna().to_numpy(), -1, idx)

    def transform(self, X: pd.DataFrame, dtype=np.float32) -> pd.DataFrame:
        """Each value replaced by the WoE of its bin."""
        out = {}
        for col in X.columns:
            fb = self.bins_[col]
            idx = self.bin_index(col, X[col])
            woe = np.full(len(idx), fb.missing_woe, dtype=dtype)
            if fb.n_bins:
                in_a_bin = idx >= 0
                woe[in_a_bin] = fb.woe[idx[in_a_bin]]
            out[col] = woe
        return pd.DataFrame(out, index=X.index)

    @property
    def iv_(self) -> pd.Series:
        """Information Value of every fitted column, strongest first."""
        iv = pd.Series({col: fb.iv for col, fb in self.bins_.items()}, name="iv")
        return iv.sort_values(ascending=False)

    def summary(self) -> pd.DataFrame:
        """The coarse-classing tables of all columns, one after the other."""
        return pd.concat([fb.table() for fb in self.bins_.values()], ignore_index=True)
