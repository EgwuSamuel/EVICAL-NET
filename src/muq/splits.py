"""Leakage-safe splitting.

The cardinal rule of malaria microscopy ML: **never let cells from the same
slide/patient appear in both train and test** — it silently inflates accuracy by
5-15 points and is the reason many published numbers do not survive deployment.

We therefore split on `patient_id` groups, while keeping the label prevalence
balanced across splits (stratified-by-group).

Two protocols:
  * in-domain  : train/val/test on ONE dataset, grouped + stratified.
  * lodo       : train on the union of `train_on` datasets, evaluate on each
                 held-out dataset (the external-validation engine).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .utils import get_logger

log = get_logger()


def in_domain_split(df: pd.DataFrame, *, dataset: str, fractions: dict,
                    group_key: str = "patient_id", stratify_by: str = "label",
                    seed: int = 0) -> pd.DataFrame:
    """Assign a `split` column (train/val/test) on one dataset, grouped by patient.

    Strategy: a stratified GROUP k-fold gives us patient-disjoint folds that keep
    label balance; we then pool folds to hit the requested fractions as closely
    as group boundaries allow (exact fractions are impossible with hard groups).
    """
    sub = df[(df.dataset == dataset) & (df.level == "cell")].copy()
    if sub.empty:
        raise ValueError(f"no cell-level rows for dataset={dataset}")

    y = sub[stratify_by].values
    groups = sub[group_key].values

    # 10 folds -> ~10% granularity; map folds to train/val/test by target sizes.
    n_folds = 10
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_id = np.empty(len(sub), dtype=int)
    for k, (_, test_idx) in enumerate(sgkf.split(sub, y, groups)):
        fold_id[test_idx] = k

    n_test = round(fractions["test"] * n_folds)
    n_val = round(fractions["val"] * n_folds)
    test_folds = set(range(n_test))
    val_folds = set(range(n_test, n_test + n_val))

    split = np.where(np.isin(fold_id, list(test_folds)), "test",
             np.where(np.isin(fold_id, list(val_folds)), "val", "train"))
    sub["split"] = split

    _assert_no_group_leak(sub, group_key)
    _report(sub, dataset)
    df = df.merge(sub[["uid", "split"]], on="uid", how="left")
    return df


def lodo_folds(df: pd.DataFrame, *, train_on: list[str], hold_out: list[str]
               ) -> pd.DataFrame:
    """Add a `lodo_role` column: 'train' for train_on datasets, else the dataset
    name when it is a held-out external test set."""
    role = np.where(df.dataset.isin(train_on), "train",
             np.where(df.dataset.isin(hold_out), "external:" + df.dataset, "unused"))
    out = df.copy()
    out["lodo_role"] = role
    present = [d for d in hold_out if d in set(df.dataset)]
    log.info("LODO: train_on=%s ; external folds present=%s", train_on, present)
    return out


def _assert_no_group_leak(sub: pd.DataFrame, group_key: str) -> None:
    """Hard guarantee: every patient group lives in exactly one split."""
    per_group = sub.groupby(group_key)["split"].nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise AssertionError(
            f"LEAKAGE: {len(leaked)} patient group(s) span multiple splits — "
            f"e.g. {list(leaked.index[:3])}")
    log.info("leakage check passed: %d patient groups, all split-disjoint",
             len(per_group))


def _report(sub: pd.DataFrame, dataset: str) -> None:
    tab = (sub.groupby("split")
              .agg(n=("uid", "size"),
                   prevalence=("label_int", "mean"),
                   patients=("patient_id", "nunique")))
    log.info("in-domain split for %s:\n%s", dataset, tab.round(3).to_string())
