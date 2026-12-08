"""Stratified train/val/test split -- pure, testable logic.

Splits each language independently at the same proportions, so the overall
train/val/test ratio holds *per language*, not just in aggregate (a plain
random split on a multi-language dataframe would not guarantee this if
language counts differ).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def stratified_split(
    df: pd.DataFrame,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """split `df` into train/val/test, each language split independently
    at the given fractions. test absorbs any rounding remainder, so every
    row ends up in exactly one split."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-9:
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0")

    rng = np.random.default_rng(seed)
    train_parts, val_parts, test_parts = [], [], []

    for _, group in df.groupby("lang", observed=True):
        n = len(group)
        n_train = round(n * train_frac)
        n_val = round(n * val_frac)

        idx = rng.permutation(group.index)
        train_parts.append(group.loc[idx[:n_train]])
        val_parts.append(group.loc[idx[n_train : n_train + n_val]])
        test_parts.append(group.loc[idx[n_train + n_val :]])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, val_df, test_df
