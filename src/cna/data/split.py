"""Stratified train/val/test split.

Written by hand instead of sklearn's train_test_split because some all-labels classes
have only 1-3 notes, which sklearn's stratify refuses. Per class we shuffle with a
fixed seed and take ~15% for test and ~15% for val; tiny classes may get 0 test notes,
and the Phase 2 report states that openly.
"""

import numpy as np
import pandas as pd

VAL_FRAC = 0.15
TEST_FRAC = 0.15


def stratified_split(labels: pd.Series, seed: int) -> pd.Series:
    """Return a Series (same index as `labels`) with values 'train', 'val' or 'test'."""
    rng = np.random.default_rng(seed)
    split = pd.Series("train", index=labels.index)
    for label in sorted(labels.unique()):  # sorted -> same result on every run
        idx = rng.permutation(labels.index[labels == label].to_numpy())
        n_test = round(len(idx) * TEST_FRAC)
        n_val = round(len(idx) * VAL_FRAC)
        split.loc[idx[:n_test]] = "test"
        split.loc[idx[n_test : n_test + n_val]] = "val"
    return split
