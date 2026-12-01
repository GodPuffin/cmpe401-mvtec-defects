"""PatchCore (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022).

Patch features from layer2 and layer3 of a frozen ImageNet CNN, averaged over 3x3 neighbourhoods,
form a memory bank of normal patches. A greedy k-center coreset keeps a fraction of it. A test
patch scores its distance to the nearest patch in the bank, and the image score is the highest
patch score, re-weighted by how dense the bank is around its neighbour.

Written from the paper. Reference code: github.com/amazon-science/patchcore-inspection.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..features import FeatureExtractor
from .base import AnomalyModel


def nearest_neighbours(query: torch.Tensor, bank: torch.Tensor, k: int = 1, chunk: int | None = None):
    """Euclidean k-NN of each query row in bank, as (distances, indices) of shape (Q, k).

    Queries go in chunks so the distance matrix stays under about 1 GB with the full bank.
    """
    if chunk is None:
        chunk = max(64, min(4096, (1 << 28) // max(bank.shape[0], 1)))
    dists, idxs = [], []
    for start in range(0, query.shape[0], chunk):
        d = torch.cdist(query[start : start + chunk], bank)
        v, i = d.topk(k, dim=1, largest=False)
        dists.append(v)
        idxs.append(i)
    return torch.cat(dists), torch.cat(idxs)


def greedy_coreset(features: torch.Tensor, ratio: float, projection_dim: int | None, device, seed: int = 0):
    """Indices of a greedy k-center coreset: repeatedly add the point farthest from the set.

    As in the paper, distances use a random projection to `projection_dim` dimensions.
    """
    n = features.shape[0]
    k = max(1, int(math.ceil(n * ratio)))
    if ratio >= 1.0 or k >= n:
        return torch.arange(n)
    gen = torch.Generator().manual_seed(seed)
    if projection_dim and projection_dim < features.shape[1]:
        proj = torch.randn(features.shape[1], projection_dim, generator=gen) / math.sqrt(projection_dim)
        proj = proj.to(device)
        reduced = torch.cat([features[i : i + 65536].to(device) @ proj for i in range(0, n, 65536)])
    else:
        reduced = features.to(device)

    selected = torch.empty(k, dtype=torch.long)
    min_dist = torch.full((n,), float("inf"), device=device)
    idx = int(torch.randint(n, (1,), generator=gen))
    for i in tqdm(range(k), desc="coreset", leave=False, mininterval=2.0):
        selected[i] = idx
        d = (reduced - reduced[idx]).pow(2).sum(1)
        min_dist = torch.minimum(min_dist, d)
        idx = int(torch.argmax(min_dist))
    return selected


class PatchCore(AnomalyModel):
    def __init__(
        self,
        device: torch.device,
        backbone: str = "wide_resnet50_2",
        layers: tuple[str, ...] | list[str] = ("layer2", "layer3"),
        patch_size: int = 3,
        embed_dim: int | None = 1024,
        coreset_ratio: float = 0.1,
        projection_dim: int | None = 128,
        num_neighbors: int = 9,
        blur_sigma: float = 4.0,
        **run_cfg,
    ) -> None:
        super().__init__(device, blur_sigma=blur_sigma, **run_cfg)
        self.layers = list(layers)
        self.extractor = FeatureExtractor(backbone, tuple(self.layers)).to(device)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.coreset_ratio = coreset_ratio
        self.projection_dim = projection_dim
        self.num_neighbors = num_neighbors
        self.memory_bank: torch.Tensor | None = None
        self._bank_full_size = 0

    def embed(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        """(B,3,H,W) images to (B*h*w, D) patch embeddings on the first layer's grid."""
        feats = self.extractor(images.to(self.device))
        maps = [feats[name] for name in self.layers]
        p = self.patch_size
        maps = [F.avg_pool2d(m, kernel_size=p, stride=1, padding=p // 2) if p > 1 else m for m in maps]
        h, w = maps[0].shape[-2:]
        maps = [m if m.shape[-2:] == (h, w) else F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False) for m in maps]
        per_layer = [m.permute(0, 2, 3, 1).reshape(-1, m.shape[1]) for m in maps]
        if self.embed_dim is None:
            return torch.cat(per_layer, 1), (h, w)
        # as in the official code: pool each layer's channels to embed_dim, stack, pool again
        pooled = [F.adaptive_avg_pool1d(x[:, None, :], self.embed_dim)[:, 0] for x in per_layer]
        stacked = torch.cat(pooled, 1)
        return F.adaptive_avg_pool1d(stacked[:, None, :], self.embed_dim)[:, 0], (h, w)

    def fit(self, loader: DataLoader) -> dict:
        bank = []
        for batch in tqdm(loader, desc="embed train", leave=False):
            emb, _ = self.embed(batch["image"])
            bank.append(emb.cpu())
        bank = torch.cat(bank)
        self._bank_full_size = bank.shape[0]
        keep = greedy_coreset(bank, self.coreset_ratio, self.projection_dim, self.device, self.seed)
        self.memory_bank = bank[keep].to(self.device)
        return {"memory_bank_full": self._bank_full_size, "memory_bank": int(self.memory_bank.shape[0])}

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = images.shape[0]
        emb, (h, w) = self.embed(images)
        dist, loc = nearest_neighbours(emb, self.memory_bank, k=1)
        patch_scores = dist[:, 0].view(b, h * w)
        image_scores = self._image_scores(patch_scores, loc[:, 0].view(b, h * w), emb.view(b, h * w, -1))
        maps = self.to_anomaly_map(patch_scores.view(b, 1, h, w), tuple(images.shape[-2:]))
        return image_scores, maps

    def _image_scores(self, patch_scores, locations, emb) -> torch.Tensor:
        """Max patch score, re-weighted by the local density of the memory bank (paper, Eq. 7)."""
        if self.num_neighbors <= 1:
            return patch_scores.amax(1)
        rows = torch.arange(patch_scores.shape[0], device=patch_scores.device)
        worst = patch_scores.argmax(1)
        score = patch_scores[rows, worst]
        query = emb[rows, worst]
        nn_feat = self.memory_bank[locations[rows, worst]]
        k = min(self.num_neighbors, self.memory_bank.shape[0])
        _, support = nearest_neighbours(nn_feat, self.memory_bank, k=k)
        d = torch.linalg.norm(query[:, None, :] - self.memory_bank[support], dim=-1)
        weight = 1 - torch.softmax(d, dim=1)[:, 0]
        return weight * score

    def info(self) -> dict:
        return {
            "memory_bank_full": self._bank_full_size,
            "memory_bank": int(self.memory_bank.shape[0]) if self.memory_bank is not None else 0,
            "embed_dim": int(self.memory_bank.shape[1]) if self.memory_bank is not None else None,
        }
