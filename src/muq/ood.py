"""Out-of-distribution detection (Phase 4).

Tests whether an uncertainty signal rises on out-of-domain inputs: we score
in-domain (NIH) and external (BBBC041 / other) samples and ask how well the
score separates them (AUROC of in=0 vs out=1). A good epistemic signal (EDL
vacuity) should separate them; raw softmax confidence typically cannot.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def confidence(probs: np.ndarray) -> np.ndarray:
    """Uncertainty = 1 - max softmax prob (higher = more uncertain)."""
    return 1.0 - np.asarray(probs).max(axis=1)


def entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, np.float64), eps, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def ood_auroc(in_scores: np.ndarray, out_scores: np.ndarray) -> float:
    """AUROC of separating out-of-domain (label 1) from in-domain (label 0)
    using an uncertainty score (higher score => more likely OOD)."""
    y = np.concatenate([np.zeros(len(in_scores)), np.ones(len(out_scores))])
    s = np.concatenate([in_scores, out_scores])
    return float(roc_auc_score(y, s))
