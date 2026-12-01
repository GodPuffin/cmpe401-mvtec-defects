"""Shared interface and post-processing for anomaly models."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

# config keys used by the run (data, loader, seed) rather than the model
RUN_KEYS = {"image_size", "crop_size", "batch_size", "workers", "num_train", "seed"}


class AnomalyModel:
    """fit() on defect-free images, then predict() image scores and anomaly maps.

    input_normalization is the dataset normalisation the model expects ("imagenet" or "none").
    """

    input_normalization = "imagenet"

    def __init__(self, device: torch.device, blur_sigma: float = 4.0, **run_cfg) -> None:
        unknown = set(run_cfg) - RUN_KEYS
        if unknown:
            raise TypeError(f"{type(self).__name__} got unknown config keys: {sorted(unknown)}")
        self.device = device
        self.blur_sigma = blur_sigma
        self.seed = run_cfg.get("seed", 0)

    def fit(self, loader: DataLoader) -> dict:
        """Learn what normal looks like. Returns fit statistics."""
        raise NotImplementedError

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B,3,H,W) images to (B,) image scores and (B,H,W) maps. Higher is more anomalous."""
        raise NotImplementedError

    def info(self) -> dict:
        """Model details saved with the results."""
        return {}

    def to_anomaly_map(self, scores: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Upsample (B,1,h,w) patch scores to (B,H,W) and apply a Gaussian blur."""
        out = F.interpolate(scores, size=size, mode="bilinear", align_corners=False)
        if self.blur_sigma > 0:
            k = 2 * int(4 * self.blur_sigma + 0.5) + 1
            out = TF.gaussian_blur(out, [k, k], [self.blur_sigma, self.blur_sigma])
        return out[:, 0]
