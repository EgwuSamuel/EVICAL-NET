"""Evidential Deep Learning (Sensoy et al., 2018).

Instead of a softmax, the network outputs non-negative *evidence* e_n per class.
This parameterises a Dirichlet(alpha), alpha_n = e_n + 1, over the class
probabilities themselves, giving single-forward-pass uncertainty:

    S = sum_n alpha_n                      (Dirichlet strength)
    p_n = alpha_n / S                      (expected class probability)
    u   = K / S                            (vacuity: total lack of evidence, in [0,1])

`u` is high when the model has little evidence (e.g. out-of-distribution inputs),
which is exactly the signal we later feed as a *reliability* into the ER rule
(reliability = 1 - u) and use for OOD detection and defer-to-expert decisions.

Training uses the Brier-score Bayes risk under the Dirichlet plus an annealed KL
term that drives evidence for WRONG classes toward zero.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import MalariaCNN


class EvidentialCNN(nn.Module):
    """Same conv backbone as the baseline, with an evidence (softplus) head.

    Keeping the backbone identical to MalariaCNN makes EDL-vs-softmax a clean
    ablation of the *output/uncertainty head*, not of feature extraction.
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.3,
                 input_size: int = 96):
        super().__init__()
        self.backbone = MalariaCNN(num_classes=num_classes, dropout=dropout,
                                   input_size=input_size)
        # reuse everything up to the head; replace head semantics with evidence
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)              # reuse backbone.head as evidence logits
        return F.softplus(logits)              # evidence >= 0


def dirichlet_from_evidence(evidence: torch.Tensor):
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    prob = alpha / S
    return alpha, S, prob


def dirichlet_uncertainty(evidence: torch.Tensor) -> torch.Tensor:
    """Vacuity u = K/S in [0,1]; 1 = no evidence, 0 = infinite evidence."""
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    return (evidence.shape[1] / S).squeeze(1)


def _kl_to_uniform_dirichlet(alpha: torch.Tensor) -> torch.Tensor:
    """KL( Dir(alpha) || Dir(1,...,1) ), per sample."""
    K = alpha.shape[1]
    ones = torch.ones_like(alpha)
    S = alpha.sum(dim=1, keepdim=True)
    S1 = ones.sum(dim=1, keepdim=True)
    term = (torch.lgamma(S) - torch.lgamma(alpha).sum(1, keepdim=True)
            + torch.lgamma(ones).sum(1, keepdim=True) - torch.lgamma(S1))
    digamma = torch.digamma(alpha) - torch.digamma(S)
    term = term + ((alpha - ones) * digamma).sum(1, keepdim=True)
    return term.squeeze(1)


def edl_loss(evidence: torch.Tensor, targets: torch.Tensor, epoch: int,
             anneal_epochs: int = 10) -> torch.Tensor:
    """Brier-risk EDL loss + annealed KL regulariser (Sensoy 2018)."""
    alpha = evidence + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S
    y = F.one_hot(targets, num_classes=evidence.shape[1]).float()

    err = ((y - p) ** 2).sum(dim=1)                          # squared bias
    var = (alpha * (S - alpha) / (S * S * (S + 1.0))).sum(dim=1)  # variance
    loss = err + var

    lam = min(1.0, (epoch + 1) / float(anneal_epochs))       # anneal 0 -> 1
    alpha_tilde = y + (1.0 - y) * alpha                       # keep evidence only on wrong classes
    kl = _kl_to_uniform_dirichlet(alpha_tilde)
    return (loss + lam * kl).mean()
