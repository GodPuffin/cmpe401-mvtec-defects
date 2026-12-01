"""Frozen ImageNet backbones that return intermediate feature maps."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models
from torchvision.models.feature_extraction import create_feature_extractor

# IMAGENET1K_V1 are the weights used in the PatchCore and PaDiM papers.
BACKBONES = {
    "wide_resnet50_2": (models.wide_resnet50_2, models.Wide_ResNet50_2_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}


class FeatureExtractor(nn.Module):
    """forward(x) returns {layer name: feature map}."""

    def __init__(self, backbone: str = "wide_resnet50_2", layers: tuple[str, ...] = ("layer2", "layer3")) -> None:
        super().__init__()
        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}; choose from {list(BACKBONES)}")
        builder, weights = BACKBONES[backbone]
        net = builder(weights=weights)
        self.layers = list(layers)
        self.body = create_feature_extractor(net, return_nodes={name: name for name in self.layers})
        self.body.eval()
        for p in self.body.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "FeatureExtractor":  # keep BatchNorm in eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.body(x)
