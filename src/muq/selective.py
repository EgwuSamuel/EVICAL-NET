"""Selective prediction / defer-to-expert (Phase 5).

Turns uncertainty into a clinical decision: auto-decide the most-certain cases,
defer the rest to a microscopist. A risk-coverage curve shows the error among
retained cases as coverage shrinks; a good uncertainty ranking makes risk fall
fast, so high accuracy/sensitivity is retained at high autonomous coverage.
"""
from __future__ import annotations

import numpy as np


def predictive_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def risk_coverage(probs: np.ndarray, y: np.ndarray, uncertainty: np.ndarray,
                  n_points: int = 50):
    """Sort by ascending uncertainty; sweep coverage from 100% down.

    Returns dict of arrays: coverage, risk (error), sensitivity, specificity.
    """
    probs = np.asarray(probs); y = np.asarray(y).astype(int)
    pred = probs.argmax(1)
    order = np.argsort(uncertainty)                  # most-certain first
    pred, y = pred[order], y[order]
    n = len(y)
    covs = np.linspace(1.0, 0.1, n_points)
    cov, risk, sens, spec = [], [], [], []
    for c in covs:
        k = max(1, int(round(c * n)))
        pk, yk = pred[:k], y[:k]
        err = np.mean(pk != yk)
        tp = np.sum((pk == 1) & (yk == 1)); fn = np.sum((pk == 0) & (yk == 1))
        tn = np.sum((pk == 0) & (yk == 0)); fp = np.sum((pk == 1) & (yk == 0))
        cov.append(k / n); risk.append(float(err))
        sens.append(tp / max(1, tp + fn)); spec.append(tn / max(1, tn + fp))
    return {"coverage": np.array(cov), "risk": np.array(risk),
            "sensitivity": np.array(sens), "specificity": np.array(spec)}


def at_coverage(rc: dict, target: float = 0.8) -> dict:
    """Interpolate metrics at a target coverage (e.g. 80% auto-decided)."""
    c = rc["coverage"]
    order = np.argsort(c)
    c = c[order]
    out = {"coverage": target}
    for key in ("risk", "sensitivity", "specificity"):
        out[key] = float(np.interp(target, c, rc[key][order]))
    return out
