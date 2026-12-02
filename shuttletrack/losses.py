"""Heatmap losses.

The shuttle occupies a handful of pixels in a ~150k-pixel heatmap, so plain
BCE is dominated by easy background pixels. TrackNetV2 introduced a weighted
BCE that down-weights confident pixels::

    L = -[ (1 - p)^2 * y * log(p)  +  p^2 * (1 - y) * log(1 - p) ]

which is a focal-style loss with ``gamma = 2``. :class:`HeatmapLoss`
implements the general form: ``gamma = 0`` gives (positively weighted) BCE,
``gamma = 2`` gives the TrackNetV2 loss.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class HeatmapLoss(nn.Module):
    """Focal / weighted binary cross-entropy on heatmap logits.

    Args:
        gamma: Focusing exponent; 0 disables focusing.
        pos_weight: Extra weight on the positive (``y``) term.
    """

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Mean loss over all pixels; computed in float32 for AMP stability."""
        logits = logits.float()
        target = target.float()
        p = torch.sigmoid(logits)
        log_p = F.logsigmoid(logits)
        log_not_p = F.logsigmoid(-logits)
        pos = self.pos_weight * (1.0 - p).pow(self.gamma) * target * log_p
        neg = p.pow(self.gamma) * (1.0 - target) * log_not_p
        return -(pos + neg).mean()
