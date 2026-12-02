"""Style-sensitive distillation (SSD) from Zhan et al., EAAI 2025, Section 4.2.

Paper equations (6)-(13). Documented deviations required for a runnable
implementation (also noted in README):

* Applied to the last ResNet stage feature map only (early maps are too large
  for HW x HW relations at batch size 128).
* Tokens L2-normalized before the relation product so relations stay bounded.
* Softmax in Eq. (8) is row-wise over HW (full HW*HW softmax collapses).
* Hard threshold in Eq. (9) is a steep sigmoid so thr receives gradient.
* Eq. (12)/(13) implemented as Z + (R_hat @ Z) / HW for dimensional validity.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class StyleSensitiveDistillation(nn.Module):
    def __init__(self, init_threshold: float = 0.5, gate_sharpness: float = 20.0):
        super().__init__()
        initial = torch.logit(torch.tensor(float(init_threshold)))
        self.threshold = nn.Parameter(initial)
        self.gate_sharpness = gate_sharpness

    def _tokens(self, feat: torch.Tensor) -> torch.Tensor:
        tokens = feat.flatten(2).transpose(1, 2)  # B, HW, C
        return F.normalize(tokens, dim=-1)

    def forward(self, feat: torch.Tensor, feat_aug: torch.Tensor):
        z = self._tokens(feat)
        z_aug = self._tokens(feat_aug)
        relation = torch.matmul(z, z.transpose(1, 2))
        relation_aug = torch.matmul(z_aug, z_aug.transpose(1, 2))
        difference = (relation - relation_aug).abs()
        insensitive = 1.0 - torch.softmax(difference, dim=-1)
        threshold = torch.sigmoid(self.threshold)
        mask = torch.sigmoid(self.gate_sharpness * (insensitive - threshold))
        relation_hat = relation * mask
        relation_hat_aug = relation_aug * mask
        hw = z.shape[1]
        z_hat = z + torch.matmul(relation_hat, z) / hw
        z_hat_aug = z_aug + torch.matmul(relation_hat_aug, z_aug) / hw
        return self._to_map(z_hat, feat.shape), self._to_map(z_hat_aug, feat_aug.shape)

    @staticmethod
    def _to_map(tokens: torch.Tensor, spatial_shape: torch.Size) -> torch.Tensor:
        batch, channels, height, width = spatial_shape
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)
