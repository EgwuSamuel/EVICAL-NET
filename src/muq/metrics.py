"""Discrimination + calibration metrics (numpy only — no torch dependency).

Calibration is the study's headline, so these are implemented explicitly and
documented rather than pulled from a black-box:

  ECE  expected calibration error  = sum_b (n_b/N) |acc_b - conf_b|
  MCE  maximum  calibration error  = max_b |acc_b - conf_b|
  reliability_curve                = per-bin (conf, acc, count) for diagrams

Uncertainty (used from Phase 2 with MC-dropout / evidential outputs):
  predictive_entropy               = H[mean_t p_t]
  mutual_information               = H[mean_t p_t] - mean_t H[p_t]   (epistemic)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def _as2d(probs: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    return probs.reshape(-1, 1) if probs.ndim == 1 else probs


def discrimination(probs: np.ndarray, labels: np.ndarray,
                   positive: int = 1, threshold: float = 0.5) -> dict:
    """Accuracy, AUC, sensitivity, specificity for binary tasks."""
    probs = _as2d(probs)
    p_pos = probs[:, positive] if probs.shape[1] > 1 else probs[:, 0]
    y = np.asarray(labels).astype(int)
    pred = (p_pos >= threshold).astype(int)

    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(1, len(y))
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    try:
        auc = roc_auc_score(y, p_pos) if len(np.unique(y)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")
    return {"accuracy": acc, "auc": auc, "sensitivity": sens,
            "specificity": spec, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def reliability_curve(confidences: np.ndarray, correct: np.ndarray,
                      n_bins: int = 10) -> dict:
    """Per-bin confidence vs accuracy (equal-width bins on [0,1])."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    bins = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        bins.append({
            "lo": float(edges[b]), "hi": float(edges[b + 1]), "count": n,
            "confidence": float(conf[m].mean()) if n else 0.0,
            "accuracy": float(corr[m].mean()) if n else 0.0,
        })
    return {"bins": bins, "n_bins": n_bins}


def calibration(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    """ECE and MCE from top-1 confidence (standard multiclass calibration)."""
    probs = _as2d(probs)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    y = np.asarray(labels).astype(int)
    correct = (pred == y).astype(np.float64)

    rc = reliability_curve(conf, correct, n_bins)
    N = len(y)
    ece = sum(b["count"] / N * abs(b["accuracy"] - b["confidence"])
              for b in rc["bins"] if b["count"])
    mce = max((abs(b["accuracy"] - b["confidence"])
               for b in rc["bins"] if b["count"]), default=0.0)
    return {"ece": float(ece), "mce": float(mce), "reliability": rc}


def _entropy(p: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(p, eps, 1.0)
    return -(p * np.log(p)).sum(axis=axis)


def uncertainty_from_samples(prob_samples: np.ndarray) -> dict:
    """From stochastic forward passes of shape (T, N, C):
    predictive entropy (total) and mutual information (epistemic), per sample.
    """
    ps = np.asarray(prob_samples, dtype=np.float64)          # (T, N, C)
    mean_p = ps.mean(axis=0)                                  # (N, C)
    pred_entropy = _entropy(mean_p, axis=1)                   # (N,)
    exp_entropy = _entropy(ps, axis=2).mean(axis=0)           # (N,)
    mutual_info = pred_entropy - exp_entropy                  # (N,)
    return {"mean_prob": mean_p, "predictive_entropy": pred_entropy,
            "mutual_information": mutual_info}


def summary(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict:
    """One call -> the full row of numbers we report per experiment."""
    d = discrimination(probs, labels)
    c = calibration(probs, labels, n_bins)
    return {**{k: d[k] for k in ("accuracy", "auc", "sensitivity", "specificity")},
            "ece": c["ece"], "mce": c["mce"], "_reliability": c["reliability"],
            "_confusion": {k: d[k] for k in ("tp", "tn", "fp", "fn")}}
