"""Uncertainty-aware inference: test-time augmentation, MC-dropout, reliability.

Produces the multiple "evidence sources" (one per TTA variant) and their
per-sample reliabilities that the ER rule then fuses. Supports two reliability
signals:

  * MC-dropout agreement: fraction of stochastic forward passes whose argmax
    matches the deterministic prediction;
  * EDL certainty: 1 - vacuity, a single-pass epistemic signal (our method).

TTA uses the exact dihedral transforms (flips + 90-deg rotations) so no
interpolation artefacts are introduced; all ops are pure torch (no torchvision).
"""
from __future__ import annotations

import numpy as np
import torch

from . import edl as edl_mod
from .models import enable_mc_dropout


# --- Test-time augmentation: 6 label-preserving views ----------------------- #
def tta_views(x: torch.Tensor) -> list[torch.Tensor]:
    """x: (B,C,H,W) -> list of 6 transformed batches (incl. the original)."""
    return [
        x,                              # original
        torch.flip(x, dims=[3]),        # horizontal flip
        torch.flip(x, dims=[2]),        # vertical flip
        torch.rot90(x, 1, dims=[2, 3]), # 90
        torch.rot90(x, 2, dims=[2, 3]), # 180
        torch.rot90(x, 3, dims=[2, 3]), # 270
    ]


@torch.no_grad()
def _forward_prob(model, x, device, evidential):
    out = model(x.to(device))
    if evidential:
        _, _, p = edl_mod.dirichlet_from_evidence(out)
        return p.cpu().numpy()
    return torch.softmax(out, dim=1).cpu().numpy()


@torch.no_grad()
def tta_sources(model, loader, device="cpu", evidential=False):
    """Return per-TTA-view probabilities: (S=6, N, C) and labels (N,)."""
    model.eval()
    per_view, ys = None, []
    for x, y in loader:
        views = tta_views(x)
        batch = [ _forward_prob(model, v, device, evidential) for v in views ]
        batch = np.stack(batch, axis=0)                 # (S, b, C)
        per_view = batch if per_view is None else np.concatenate([per_view, batch], axis=1)
        ys.append(y.numpy())
    return per_view, np.concatenate(ys)


@torch.no_grad()
def mc_dropout_samples(model, loader, T=10, device="cpu"):
    """Return (T, N, C) softmax probs with dropout active (Monte-Carlo)."""
    model.eval(); enable_mc_dropout(model)
    all_pass = []
    for t in range(T):
        probs, = _collect(model, loader, device)
        all_pass.append(probs)
    return np.stack(all_pass, axis=0)


@torch.no_grad()
def _collect(model, loader, device):
    probs = []
    for x, _ in loader:
        probs.append(torch.softmax(model(x.to(device)), dim=1).cpu().numpy())
    return (np.concatenate(probs),)


def reliability_mc_agreement(prob_samples: np.ndarray,
                             deterministic_pred: np.ndarray) -> np.ndarray:
    """MC-dropout reliability: fraction of MC passes matching the det. prediction."""
    preds = prob_samples.argmax(axis=2)                 # (T, N)
    return (preds == deterministic_pred[None, :]).mean(axis=0)   # (N,)


@torch.no_grad()
def edl_certainty(model, loader, device="cpu") -> np.ndarray:
    """Per-sample EDL reliability = 1 - vacuity, for the original (untransformed) view."""
    model.eval()
    cert = []
    for x, _ in loader:
        ev = model(x.to(device))
        u = edl_mod.dirichlet_uncertainty(ev).cpu().numpy()
        cert.append(1.0 - u)
    return np.concatenate(cert)


# --- Composite source builders for ER fusion -------------------------------- #
@torch.no_grad()
def tta_mc_sources(model, loader, T: int = 10, device: str = "cpu"):
    """MC-dropout reliability-fusion sources: per TTA view, MC-dropout mean prob + reliability.

    For each of the 6 views: reliability = fraction of T dropout passes whose
    argmax matches the deterministic (dropout-off) prediction.
    Returns sources (6,N,C), reliabilities (6,N), labels (N,).
    """
    src, rel, ys = [[] for _ in range(6)], [[] for _ in range(6)], []
    for x, y in loader:
        views = tta_views(x)
        ys.append(y.numpy())
        for v, xv in enumerate(views):
            xv = xv.to(device)
            model.eval()
            det = torch.softmax(model(xv), dim=1)             # dropout OFF
            det_pred = det.argmax(1).cpu().numpy()
            enable_mc_dropout(model)                          # dropout ON
            passes = [torch.softmax(model(xv), dim=1).cpu().numpy() for _ in range(T)]
            passes = np.stack(passes, 0)                      # (T,b,C)
            src[v].append(passes.mean(0))
            agree = (passes.argmax(2) == det_pred[None, :]).mean(0)
            rel[v].append(agree)
    sources = np.stack([np.concatenate(s) for s in src], 0)    # (6,N,C)
    reliab = np.stack([np.concatenate(r) for r in rel], 0)     # (6,N)
    return sources, reliab, np.concatenate(ys)


@torch.no_grad()
def tta_edl_sources(model, loader, device: str = "cpu"):
    """Novel-method sources: per TTA view, EDL Dirichlet-mean prob + reliability.

    reliability = 1 - vacuity of that view (single forward pass; no MC needed).
    Returns sources (6,N,C), reliabilities (6,N), labels (N,).
    """
    model.eval()
    src, rel, ys = [[] for _ in range(6)], [[] for _ in range(6)], []
    for x, y in loader:
        views = tta_views(x)
        ys.append(y.numpy())
        for v, xv in enumerate(views):
            ev = model(xv.to(device))
            _, _, p = edl_mod.dirichlet_from_evidence(ev)
            u = edl_mod.dirichlet_uncertainty(ev).cpu().numpy()
            src[v].append(p.cpu().numpy())
            rel[v].append(1.0 - u)
    sources = np.stack([np.concatenate(s) for s in src], 0)
    reliab = np.stack([np.concatenate(r) for r in rel], 0)
    return sources, reliab, np.concatenate(ys)


@torch.no_grad()
def tta_evical_sources(model, loader, typ_params, device: str = "cpu"):
    """EVICAL-Net sources: per TTA view, EDL Dirichlet prob + SHIFT-AWARE reliability.

    reliability = (1 - vacuity) * typicality(early-conv embedding). Typicality is
    ~1 in-domain (no penalty) and decays on out-of-distribution inputs, so the ER
    rule routes belief to ignorance under shift -> calibration is preserved.
    Returns sources (6,N,C), reliabilities (6,N), labels (N,).
    """
    from . import typicality as typ
    model.eval()
    src, rel, ys = [[] for _ in range(6)], [[] for _ in range(6)], []
    for x, y in loader:
        views = tta_views(x)
        ys.append(y.numpy())
        for v, xv in enumerate(views):
            xv = xv.to(device)
            ev = model(xv)
            _, _, p = edl_mod.dirichlet_from_evidence(ev)
            u = edl_mod.dirichlet_uncertainty(ev).cpu().numpy()
            tau = typ.typicality(model, xv, typ_params, device)
            src[v].append(p.cpu().numpy())
            rel[v].append((1.0 - u) * tau)
    sources = np.stack([np.concatenate(s) for s in src], 0)
    reliab = np.stack([np.concatenate(r) for r in rel], 0)
    return sources, reliab, np.concatenate(ys)
