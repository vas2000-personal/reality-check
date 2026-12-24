"""v1 network: torchvision MobileNetV3-Large (ImageNet) with a 2-way linear head.

The head is global-average-pool -> dropout -> linear (no hidden layer) so
the exported NumPy graph can produce an exact class activation map.
Output index 0 = ai, 1 = real (same as v0's manifest labels).
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

LABELS = ["ai", "real"]


class Detector(nn.Module):
    def __init__(self, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        base = mobilenet_v3_large(weights=weights)
        self.features = base.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(960, len(LABELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(self.features(x)).flatten(1)
        return self.head(self.dropout(x))


def set_backbone_trainable(model: Detector, trainable: bool, keep_bn_frozen: bool = False) -> None:
    for p in model.features.parameters():
        p.requires_grad = trainable
    if keep_bn_frozen:
        for m in model.features.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for p in m.parameters():
                    p.requires_grad = False


def param_groups(model: Detector, lr_backbone: float, lr_head: float, wd: float) -> list[dict]:
    decay, no_decay = [], []
    for p in model.features.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [
        {"params": decay, "lr": lr_backbone, "weight_decay": wd},
        {"params": no_decay, "lr": lr_backbone, "weight_decay": 0.0},
        {"params": list(model.head.parameters()), "lr": lr_head, "weight_decay": wd},
    ]
