"""Synthetic applicants shared by the model tests: a skewed number, a category, noise."""

import numpy as np
import pandas as pd


def make_data(n: int, seed: int):
    """X (x, noise, region) and y, the default flag; x is missing for 10% of the rows."""
    rng = np.random.default_rng(seed)
    x = rng.lognormal(size=n)  # skewed, like an income: rank-gauss straightens it
    region = rng.choice(["north", "south", "east"], size=n)
    logit = -2 + 1.5 * np.log(x) + np.where(region == "south", 1.0, 0.0)
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "region": region})
    X.loc[rng.random(n) < 0.1, "x"] = np.nan
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
