"""Cell -> field aggregation for BBBC041 (field-level evaluation).

A field is called infected if it contains any confidently parasitised cell. Cells whose
parasite probability exceeds `gate` are combined by a reliability-weighted noisy-OR,

    P(field infected) = 1 - prod_{gated cells} (1 - reliability_i * p_i)

Note: on BBBC041 this rule (and every cell-level model tested) performs poorly at field level,
because at natural prevalence many uninfected cells exceed the gate. See the README.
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

