"""Statistical validation (Phase 7): bootstrap CIs + paired significance tests.

We report 95% bootstrap confidence intervals on every metric, and *paired*
bootstrap tests on the difference between our method and the best baseline (same
resampled indices for both, so the test respects the pairing). Reported for AUC
(discrimination) and ECE (calibration) — the two claims we make.
"""
from __future__ import annotations

import numpy as np

from .metrics import calibration, discrimination


def _ece(probs, y):
    return calibration(probs, y)["ece"]


def _auc(probs, y):
    return discrimination(probs, y)["auc"]


def _acc(probs, y):
    return discrimination(probs, y)["accuracy"]


METRIC_FNS = {"ece": _ece, "auc": _auc, "accuracy": _acc}


def bootstrap_ci(probs, y, metric: str, n_boot: int = 2000, seed: int = 0):
    """Point estimate + 95% percentile bootstrap CI for one method/metric."""
    fn = METRIC_FNS[metric]
    rng = np.random.default_rng(seed)
    y = np.asarray(y); probs = np.asarray(probs)
    n = len(y)
    point = fn(probs, y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = fn(probs[idx], y[idx])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def paired_diff(probs_a, probs_b, y, metric: str, n_boot: int = 2000, seed: int = 0):
    """Paired bootstrap of metric(A) - metric(B) on the SAME resampled indices.

    Returns the observed difference, its 95% CI, and a two-sided bootstrap
    p-value (via the proportion of resamples on the opposite side of 0).
    """
    fn = METRIC_FNS[metric]
    rng = np.random.default_rng(seed)
    y = np.asarray(y); pa = np.asarray(probs_a); pb = np.asarray(probs_b)
    n = len(y)
    obs = fn(pa, y) - fn(pb, y)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        diffs[b] = fn(pa[idx], yy) - fn(pb[idx], yy)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided p: how often the bootstrap crosses 0 relative to the observed sign
    if obs >= 0:
        p = 2.0 * np.mean(diffs <= 0)
    else:
        p = 2.0 * np.mean(diffs >= 0)
    return {"diff": float(obs), "lo": float(lo), "hi": float(hi),
            "p_value": float(min(1.0, p))}
