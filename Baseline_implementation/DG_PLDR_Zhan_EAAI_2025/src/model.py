"""ResNet-50 encoder + classifier with optional SSD (Zhan et al.)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from .ssd import StyleSensitiveDistillation


class ResNet50DGPLDR(nn.Module):
    def __init__(self, num_classes: int, pretrained: bool = True, use_ssd: bool = True, freeze_backbone: bool = False):
        super().__init__()
        weights = None
        try:
            backbone = models.resnet50(pretrained=pretrained)
        except TypeError:
            backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.pool = backbone.avgpool
        feat_dim = backbone.fc.in_features
        self.fc = nn.Linear(feat_dim, num_classes)
        self.use_ssd = use_ssd
        self.ssd = StyleSensitiveDistillation() if use_ssd else None

        if freeze_backbone:
            for p in list(self.stem.parameters()) + list(self.layer1.parameters()) + list(self.layer2.parameters()) + list(self.layer3.parameters()) + list(self.layer4.parameters()):
                p.requires_grad = False

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

    def classify_from_feat(self, feat: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(feat).flatten(1)
        return self.fc(pooled)

    def forward(self, x: torch.Tensor, x_aug: torch.Tensor | None = None):
        feat = self.encode(x)
        if self.use_ssd and x_aug is not None and self.training:
            feat_aug = self.encode(x_aug)
            feat, feat_aug = self.ssd(feat, feat_aug)
            logits = self.classify_from_feat(feat)
            logits_aug = self.classify_from_feat(feat_aug)
            return {
                "logits": logits,
                "logits_aug": logits_aug,
                "feat": feat,
                "feat_aug": feat_aug,
            }
        logits = self.classify_from_feat(feat)
        return {"logits": logits, "feat": feat}
