"""Losses for DG-PLDR.

Paper Eq. (5): L_cls = -Y · log(Pred)
Paper Eq. (17): L_lpcl logit-prototype contrastive loss
Paper Eq. (18): L = L_cls + lambda * L_lpcl
  (typeset as L_seg in the PDF; context and CE definition imply classification)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def classification_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, labels)


def logit_prototype_contrastive_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """L_lpcl = -sum_i y_i log softmax(p_i · c / tau)."""
    if prototypes.numel() == 0:
        return logits.sum() * 0.0
    sims = torch.matmul(logits, prototypes.detach().t()) / temperature
    return F.cross_entropy(sims, labels)
