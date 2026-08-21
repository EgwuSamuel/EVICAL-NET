"""Evidential Reasoning (ER) rule fusion  (Yang & Xu, 2013).

Combines several probabilistic predictions ("evidence sources") into one, where
each source j carries a weight w_j (importance) and a reliability r_j (how much
we trust it). Unreliable evidence is *discounted*, not discarded: its belief is
moved to an ignorance term rather than forced onto a class. This is the fusion
stage of our EDL(+)ER method.

Per source, with probabilities p_{n,j} over N classes (Yang & Xu discounting):
    m_hat_{n,j} = w_j * p_{n,j} / (1 + w_j - r_j)      # weighted class mass
    m_P_j       = (1 - r_j)     / (1 + w_j - r_j)      # ignorance (unreliability)
(These satisfy  sum_n m_hat_{n,j} + m_P_j = 1  when sum_n p_{n,j} = 1.)

Two sources combine (orthogonal-sum style):
    m_n = m_hat_{n,1} m_hat_{n,2} + m_hat_{n,1} m_P_2 + m_P_1 m_hat_{n,2}
    m_P = m_P_1 m_P_2
then renormalise so sum_n m_n + m_P = 1. Fold this over all sources; the final
class distribution redistributes residual ignorance:  p_n = m_n / (1 - m_P).

All ops are vectorised over a batch of samples.
"""
from __future__ import annotations

import numpy as np


def _discount(probs: np.ndarray, w: np.ndarray, r: np.ndarray):
    """probs (N,C); w,r (N,) -> (m_hat (N,C), m_P (N,))."""
    denom = (1.0 + w - r)[:, None]                      # (N,1)
    m_hat = (w[:, None] * probs) / denom                # (N,C)
    m_P = (1.0 - r) / (1.0 + w - r)                     # (N,)
    return m_hat, m_P


def _combine(m1, mP1, m2, mP2, eps: float = 1e-12):
    """Combine two discounted sources; renormalise. Shapes (N,C),(N,),(N,C),(N,)."""
    m = m1 * m2 + m1 * mP2[:, None] + mP1[:, None] * m2   # (N,C)
    mP = mP1 * mP2                                         # (N,)
    z = m.sum(axis=1) + mP + eps                           # (N,)
    return m / z[:, None], mP / z


def er_fuse(prob_sources: np.ndarray,
            reliabilities: np.ndarray | None = None,
            weights: np.ndarray | None = None,
            return_ignorance: bool = False):
    """Fuse S evidence sources with the ER rule.

    prob_sources : (S, N, C) probability vectors per source, sample, class.
    reliabilities: (S, N) or (S,) in [0,1]; default all 1.0 (fully reliable).
    weights      : (S, N) or (S,) >= 0; default all 1.0.
    returns      : fused probs (N, C); plus ignorance (N,) if requested.
    """
    ps = np.asarray(prob_sources, dtype=np.float64)
    S, N, C = ps.shape

    def _broadcast(v, default):
        if v is None:
            return np.full((S, N), default, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        return np.repeat(v[:, None], N, axis=1) if v.ndim == 1 else v

    r = np.clip(_broadcast(reliabilities, 1.0), 0.0, 1.0 - 1e-9)  # avoid /0 at r=1,w=0
    w = np.maximum(_broadcast(weights, 1.0), 0.0)

    m_acc, mP_acc = _discount(ps[0], w[0], r[0])
    for j in range(1, S):
        m_j, mP_j = _discount(ps[j], w[j], r[j])
        m_acc, mP_acc = _combine(m_acc, mP_acc, m_j, mP_j)

    fused = m_acc / (1.0 - mP_acc[:, None] + 1e-12)     # redistribute ignorance
    fused = fused / fused.sum(axis=1, keepdims=True)     # numerical safety
    return (fused, mP_acc) if return_ignorance else fused


def averaging_fuse(prob_sources: np.ndarray) -> np.ndarray:
    """Baseline fusion #1: plain mean of source probabilities."""
    return np.asarray(prob_sources, dtype=np.float64).mean(axis=0)


def weighted_fuse(prob_sources: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Baseline fusion #2: weighted mean (e.g. emphasise the original image)."""
    ps = np.asarray(prob_sources, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64).reshape(-1, 1, 1)
    return (ps * w).sum(axis=0) / w.sum()
