"""PaDiM (Defard et al., "PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection
and Localization", ICPR Workshops 2021).

Features from layer1 to layer3 of a frozen ImageNet CNN are concatenated on the layer1 grid and
reduced to `n_features` random channels. Each patch position gets one Gaussian fitted to the
training features, and a test patch scores its Mahalanobis distance to that Gaussian.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..features import FeatureExtractor
from .base import AnomalyModel


class PaDiM(AnomalyModel):
    def __init__(
        self,
        device: torch.device,
        backbone: str = "resnet18",
        layers: tuple[str, ...] | list[str] = ("layer1", "layer2", "layer3"),
        n_features: int | None = 100,
        epsilon: float = 0.01,
        position_chunk: int = 256,
        blur_sigma: float = 4.0,
        **run_cfg,
    ) -> None:
        super().__init__(device, blur_sigma=blur_sigma, **run_cfg)
        self.layers = list(layers)
        self.extractor = FeatureExtractor(backbone, tuple(self.layers)).to(device)
        self.n_features = n_features
        self.epsilon = epsilon
        self.position_chunk = position_chunk
        self.channel_idx: torch.Tensor | None = None
        self.mean: torch.Tensor | None = None      # (P, d)
        self.inv_cov: torch.Tensor | None = None   # (P, d, d), on CPU
        self.grid: tuple[int, int] | None = None

    def embed(self, images: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) -> (B, d, h, w) at layer1 resolution, random channel subset."""
        feats = self.extractor(images.to(self.device))
        maps = [feats[name] for name in self.layers]
        h, w = maps[0].shape[-2:]
        maps = [m if m.shape[-2:] == (h, w) else F.interpolate(m, size=(h, w), mode="nearest") for m in maps]
        emb = torch.cat(maps, 1)
        if self.channel_idx is None:
            total = emb.shape[1]
            gen = torch.Generator().manual_seed(self.seed)
            d = total if self.n_features is None else min(self.n_features, total)
            self.channel_idx = torch.randperm(total, generator=gen)[:d].sort().values
        return emb[:, self.channel_idx.to(emb.device)]

    def fit(self, loader: DataLoader) -> dict:
        embs = []
        for batch in tqdm(loader, desc="embed train", leave=False):
            embs.append(self.embed(batch["image"]).cpu())
        embs = torch.cat(embs)  # (N, d, h, w)
        n, d, h, w = embs.shape
        self.grid = (h, w)
        x = embs.view(n, d, h * w).permute(2, 0, 1)  # (P, N, d)
        self.mean = x.mean(1)  # (P, d)
        self.inv_cov = torch.empty(h * w, d, d)
        eye = torch.eye(d, device=self.device, dtype=torch.float64)
        for start in tqdm(range(0, h * w, self.position_chunk), desc="covariance", leave=False):
            xc = x[start : start + self.position_chunk].to(self.device, torch.float64)
            xc = xc - xc.mean(1, keepdim=True)
            cov = xc.transpose(1, 2) @ xc / max(n - 1, 1) + self.epsilon * eye
            self.inv_cov[start : start + self.position_chunk] = torch.linalg.inv(cov).float().cpu()
        self.mean = self.mean.to(self.device)
        if self.inv_cov.numel() * 4 < 1.5 * 2**30:  # keep on the GPU if under 1.5 GB
            self.inv_cov = self.inv_cov.to(self.device)
        return {"positions": h * w, "n_features": d, "train_images": n}

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(images)
        b, d, h, w = emb.shape
        delta = emb.view(b, d, h * w).permute(2, 0, 1) - self.mean[:, None, :]  # (P, B, d)
        dist = torch.empty(h * w, b, device=self.device)
        for start in range(0, h * w, self.position_chunk):
            inv = self.inv_cov[start : start + self.position_chunk].to(self.device)
            dc = delta[start : start + self.position_chunk]
            dist[start : start + self.position_chunk] = torch.einsum("pbi,pij,pbj->pb", dc, inv, dc)
        scores = dist.clamp_min(0).sqrt().T.reshape(b, 1, h, w)
        maps = self.to_anomaly_map(scores, tuple(images.shape[-2:]))
        return maps.flatten(1).amax(1), maps

    def info(self) -> dict:
        d = 0 if self.channel_idx is None else int(self.channel_idx.numel())
        positions = 0 if self.grid is None else self.grid[0] * self.grid[1]
        return {"n_features": d, "positions": positions, "inv_cov_mb": round(positions * d * d * 4 / 2**20, 1)}
