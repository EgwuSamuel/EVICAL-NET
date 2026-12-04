"""Shift-aware typicality for EVICAL-Net's reliability.

The novel piece: standard evidential reliability (1 - vacuity) still fires on
out-of-distribution inputs. We modulate it by how *typical* the input is w.r.t.
the training distribution, measured by Mahalanobis distance in the backbone
embedding. Typicality is 1.0 for in-domain inputs (no penalty, so in-domain
calibration is untouched) and decays only once an input falls outside the
training embedding support -- driving the ER rule toward ignorance under shift.

    reliability_shift_aware = (1 - vacuity) * typicality(embedding)
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def _early_features(model, x: torch.Tensor) -> np.ndarray:
    """Global-avg-pooled first-conv-block features (B, 32).

    We use EARLY features, not the final embedding: the residual shift after
    extraction-harmonisation is colour/stain, which lives in low-level features.
    The semantic FC embedding is too shift-invariant to flag it (verified).
    """
    f = model.backbone.features[:3](x)              # conv1 -> relu -> maxpool
    return f.mean(dim=(2, 3)).cpu().numpy()


@torch.no_grad()
def _embeddings(model, loader, device: str) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        out.append(_early_features(model, x.to(device)))
    return np.concatenate(out)


def fit(model, loader, device: str = "cpu", reg: float = 1e-2,
        q: float = 95.0) -> dict:
    """Fit training-embedding statistics -> Mahalanobis params + a decay scale.

    q sets the in-domain 'support' percentile below which typicality stays 1.0.
    """
    Z = _embeddings(model, loader, device)
    mu = Z.mean(0)
    cov = np.cov(Z - mu, rowvar=False) + reg * np.eye(Z.shape[1])
    prec = np.linalg.inv(cov)
    d2 = np.einsum("ni,ij,nj->n", Z - mu, prec, Z - mu)
    q_val = float(np.percentile(d2, q))
    scale = float(np.percentile(d2, 99) - q_val + 1e-6)
    return {"mu": mu, "prec": prec, "q": q_val, "scale": scale,
            "train_d2_median": float(np.median(d2))}


def typicality_from_embedding(z: np.ndarray, params: dict) -> np.ndarray:
    """z: (N,32) early-conv features -> typicality in (0,1]; 1.0 inside the in-domain support."""
    zc = z - params["mu"]
    d2 = np.einsum("ni,ij,nj->n", zc, params["prec"], zc)
    excess = np.maximum(0.0, d2 - params["q"])
    return np.exp(-excess / params["scale"])


@torch.no_grad()
def typicality(model, x: torch.Tensor, params: dict, device: str = "cpu") -> np.ndarray:
    z = _early_features(model, x.to(device))
    return typicality_from_embedding(z, params)
