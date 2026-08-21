"""Multi-scale evidential fusion: cell -> field/patient (EVICAL-Net's scale axis).

Evidential deep learning represents predictions as Dirichlet *evidence*, which is
additive. We exploit this to aggregate cell-level evidence into a field- or
patient-level decision by reliability-weighted accumulation:

    field_evidence[c] = sum_over_cells  reliability_i * cell_evidence_i[c]
    field_alpha       = field_evidence + 1
    p_field           = field_alpha / field_alpha.sum()
    field_uncertainty = K / field_alpha.sum()   (vacuity)

Because evidence for the "parasitized" class accumulates, a field with even a few
high-evidence parasitized cells is confidently called infected, while a field of
uninfected cells stays uninfected -- the clinically correct behaviour, and one
plain probability-averaging cannot express. Reliability (evidential certainty,
optionally shift-aware) down-weights untrustworthy cells before accumulation.
"""
from __future__ import annotations

import numpy as np


def aggregate_field(cell_prob: np.ndarray, group_ids: np.ndarray,
                    reliability: np.ndarray | None = None,
                    positive: int = 1, gate: float = 0.5):
    """Reliability-weighted, confidence-gated evidential OR (cell -> field).

    A field is infected if it contains ANY trustworthy parasitized cell, so we
    accumulate *only* cells whose parasite probability exceeds `gate` (uninfected
    cells cannot vote infection), combined by a reliability-weighted noisy-OR:

        P(field infected) = 1 - prod_{gated cells} (1 - reliability_i * p_i)

    This detects a few real parasites among many uninfected cells -- which naive
    evidence summation or probability averaging dilute away.

    cell_prob : (N, C) per-cell class probabilities (EDL Dirichlet mean).
    group_ids : (N,) field/patient id per cell.
    reliability: (N,) per-cell weight in [0,1] (EDL certainty; optionally shift-aware).
    Returns dict: group -> {p_infected, n_cells, n_gated}.
    """
    p = np.asarray(cell_prob, dtype=np.float64)[:, positive]
    r = (np.ones(len(p)) if reliability is None
         else np.clip(np.asarray(reliability, dtype=np.float64), 0, 1))
    out = {}
    for g in np.unique(group_ids):
        m = group_ids == g
        pg, rg = p[m], r[m]
        gated = pg > gate
        contrib = 1.0 - rg[gated] * pg[gated]        # per-cell "not infected" prob
        p_inf = 1.0 - float(np.prod(contrib)) if gated.any() else 0.0
        out[g] = {"p_infected": p_inf, "n_cells": int(m.sum()),
                  "n_gated": int(gated.sum())}
    return out


def field_predictions(agg: dict):
    """Flatten -> (group_ids, p_infected)."""
    gids = list(agg.keys())
    return np.array(gids), np.array([agg[g]["p_infected"] for g in gids])


def group_predictions(agg: dict, positive: int = 1):
    """Flatten aggregate dict -> (group_ids, p_positive, uncertainty)."""
    gids = list(agg.keys())
    p = np.array([agg[g]["prob"][positive] for g in gids])
    u = np.array([agg[g]["uncertainty"] for g in gids])
    return np.array(gids), p, u
