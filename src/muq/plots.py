"""Publication figures for the study. Each function writes one figure to results/.

Figures map directly onto the study's argument:
  training curves     - Phase 1/2: models converge, val calibration behaviour
  reliability diagram - calibration made visual (confidence vs accuracy)
  ece_by_fold         - THE HEADLINE: calibration in-domain vs under shift, per method
  risk_coverage       - Phase 5: clinical defer-to-expert utility
  ood_separation      - Phase 4: uncertainty separates in- vs out-of-domain
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colour-blind-safe palette, consistent across all figures.
C = {"softmax": "#4C78A8", "mc_dropout": "#72B7B2", "edl": "#F58518",
     "avg_fusion": "#B279A2", "weighted_fusion": "#9D755D",
     "rel_fusion": "#E45756", "edl_er_ours": "#FF9DA6", "evical_net": "#54A24B"}
NICE = {"softmax": "Softmax", "mc_dropout": "MC-dropout", "edl": "EDL",
        "avg_fusion": "Avg fusion", "weighted_fusion": "Weighted fusion",
        "rel_fusion": "MC-dropout + ER fusion", "edl_er_ours": "EDL + ER (ablation)",
        "evical_net": "EVICAL-Net (ours)"}


def _save(fig, out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)


def training_curves(history_json: Path, out: Path, title: str):
    hist = json.loads(Path(history_json).read_text())
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].plot(ep, [h["val_acc"] for h in hist], "-o", label="val acc", color="#4C78A8")
    ax[0].plot(ep, [h["val_auc"] for h in hist], "-s", label="val AUC", color="#54A24B")
    ax[0].set_xlabel("epoch"); ax[0].set_ylim(0.85, 1.0); ax[0].legend(); ax[0].set_title("Discrimination")
    ax[1].plot(ep, [h["val_ece"] for h in hist], "-o", color="#E45756")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val ECE"); ax[1].set_title("Calibration (lower=better)")
    fig.suptitle(title)
    _save(fig, out)


def reliability_diagram(reliability: dict, out: Path, title: str):
    """reliability = metrics.calibration(...)['reliability'] dict."""
    bins = reliability["bins"]
    conf = [b["confidence"] for b in bins if b["count"]]
    acc = [b["accuracy"] for b in bins if b["count"]]
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
    ax.plot(conf, acc, "-o", color="#4C78A8", label="model")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend()
    _save(fig, out)


def ece_by_fold(lodo_csv: Path, out: Path):
    """Grouped bars: ECE per method, grouped by fold. The headline figure."""
    df = pd.read_csv(lodo_csv)
    folds = list(df["fold"].unique())
    methods = [m for m in NICE if m in set(df["method"])]
    x = np.arange(len(folds)); w = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(1.8 * len(folds) + 3, 4.2))
    for i, m in enumerate(methods):
        vals = [df[(df.fold == f) & (df.method == m)]["ece"].values[0] for f in folds]
        ax.bar(x + i * w, vals, w, label=NICE[m], color=C.get(m, "#888"))
    ax.set_xticks(x + w * (len(methods) - 1) / 2)
    ax.set_xticklabels(folds, rotation=15)
    ax.set_ylabel("ECE (lower = better)")
    ax.set_title("Calibration by fold: in-domain vs under domain shift")
    ax.legend(fontsize=8, ncol=2)
    _save(fig, out)


def metric_by_fold(lodo_csv: Path, out: Path, metric: str = "accuracy"):
    df = pd.read_csv(lodo_csv)
    folds = list(df["fold"].unique())
    methods = [m for m in NICE if m in set(df["method"])]
    x = np.arange(len(folds)); w = 0.8 / max(1, len(methods))
    fig, ax = plt.subplots(figsize=(1.8 * len(folds) + 3, 4.2))
    for i, m in enumerate(methods):
        vals = [df[(df.fold == f) & (df.method == m)][metric].values[0] for f in folds]
        ax.bar(x + i * w, vals, w, label=NICE[m], color=C.get(m, "#888"))
    ax.set_xticks(x + w * (len(methods) - 1) / 2); ax.set_xticklabels(folds, rotation=15)
    ax.set_ylabel(metric); ax.set_title(f"{metric} by fold"); ax.legend(fontsize=8, ncol=2)
    _save(fig, out)


def risk_coverage(coverage: np.ndarray, risk: np.ndarray, out: Path,
                  label: str = "EDL+ER"):
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.plot(coverage, risk, "-o", color="#54A24B", label=label)
    ax.set_xlabel("coverage (fraction auto-decided)")
    ax.set_ylabel("selective risk (error)")
    ax.set_title("Risk–coverage (defer-to-expert)")
    ax.legend()
    _save(fig, out)


def ood_hist(in_scores: np.ndarray, out_scores: np.ndarray, out: Path,
             xlabel: str = "uncertainty"):
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    ax.hist(in_scores, bins=30, alpha=0.6, label="in-domain", color="#4C78A8", density=True)
    ax.hist(out_scores, bins=30, alpha=0.6, label="out-of-domain", color="#E45756", density=True)
    ax.set_xlabel(xlabel); ax.set_ylabel("density")
    ax.set_title("Uncertainty separates in- vs out-of-domain"); ax.legend()
    _save(fig, out)
