"""Model backbone.

`MalariaCNN` is a compact CNN (3 conv blocks 32/64/128, a 128-unit dense layer,
dropout 0.3 before a 2-logit head) so that:
  * it serves as the Phase-1 softmax baseline,
  * it is the exact backbone we later fit with an evidential (Dirichlet) head,
  * MC-dropout is available by keeping dropout active at inference.

Keeping the architecture identical across methods makes the Phase-2 comparison a
clean ablation of the *uncertainty mechanism*, not of the feature extractor.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MalariaCNN(nn.Module):
    def __init__(self, in_ch: int = 3, num_classes: int = 2,
                 dropout: float = 0.3, input_size: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),    nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),   nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        feat = 128 * (input_size // 8) * (input_size // 8)
        self.fc = nn.Linear(feat, 128)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(128, num_classes)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.dropout(self.act(self.fc(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embed(x))          # logits


def enable_mc_dropout(model: nn.Module) -> None:
    """Put ONLY dropout layers into train mode (for Monte-Carlo dropout at test)."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
