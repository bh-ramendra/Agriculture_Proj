"""Logit-prototype memory bank (LPMB), Zhan et al. Eqs. (14)-(16)."""

from __future__ import annotations

import torch
import torch.nn as nn


class LogitPrototypeMemory(nn.Module):
    """External per-class logit prototypes with momentum update.

    p_i <- m * p_i + (1 - m) * mean(logits of class i)
    Paper default m = 0.99.
    """

    def __init__(self, num_classes: int, momentum: float = 0.99):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.register_buffer("prototypes", torch.zeros(num_classes, num_classes))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        logits = logits.detach()
        for class_id in labels.unique().tolist():
            class_logits = logits[labels == class_id].mean(dim=0)
            if not bool(self.initialized[class_id]):
                self.prototypes[class_id] = class_logits
                self.initialized[class_id] = True
            else:
                self.prototypes[class_id] = (
                    self.momentum * self.prototypes[class_id]
                    + (1.0 - self.momentum) * class_logits
                )

    def active_prototypes(self) -> torch.Tensor:
        return self.prototypes
