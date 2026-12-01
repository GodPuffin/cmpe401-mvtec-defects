"""Convolutional autoencoder baseline, trained from scratch to reconstruct defect-free images.

The anomaly map is the reconstruction error (1 - SSIM as in Bergmann et al., VISAPP 2019, or
squared error) and the image score is its maximum.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .base import AnomalyModel


def _gaussian_window(size: int, sigma: float, channels: int, device) -> torch.Tensor:
    x = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-(x**2) / (2 * sigma**2))
    g = g / g.sum()
    w = g[:, None] @ g[None, :]
    return w.expand(channels, 1, size, size).contiguous()


def ssim_map(x: torch.Tensor, y: torch.Tensor, window: int = 11, sigma: float = 1.5) -> torch.Tensor:
    """Per-pixel SSIM between images in [0, 1], shape (B,C,H,W)."""
    c = x.shape[1]
    w = _gaussian_window(window, sigma, c, x.device)
    pad = window // 2
    mu_x = F.conv2d(x, w, padding=pad, groups=c)
    mu_y = F.conv2d(y, w, padding=pad, groups=c)
    sxx = F.conv2d(x * x, w, padding=pad, groups=c) - mu_x**2
    syy = F.conv2d(y * y, w, padding=pad, groups=c) - mu_y**2
    sxy = F.conv2d(x * y, w, padding=pad, groups=c) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    return ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sxx + syy + c2))


def _down(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True))


def _up(cin, cout):
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.LeakyReLU(0.2, inplace=True))


class ConvAE(nn.Module):
    """Five stride-2 stages each way: 224 x 224 x 3 to 7 x 7 x latent_channels and back."""

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 256, 256), latent_channels: int = 32) -> None:
        super().__init__()
        enc, cin = [], 3
        for c in channels:
            enc.append(_down(cin, c))
            cin = c
        enc.append(nn.Conv2d(cin, latent_channels, 1))
        self.encoder = nn.Sequential(*enc)

        dec = [nn.Conv2d(latent_channels, channels[-1], 1), nn.LeakyReLU(0.2, inplace=True)]
        rev = list(channels[::-1])
        for cin, cout in zip(rev, rev[1:]):
            dec.append(_up(cin, cout))
        dec += [nn.ConvTranspose2d(rev[-1], 3, 4, 2, 1), nn.Sigmoid()]
        self.decoder = nn.Sequential(*dec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class AutoencoderModel(AnomalyModel):
    input_normalization = "none"

    def __init__(
        self,
        device: torch.device,
        channels: tuple[int, ...] | list[int] = (32, 64, 128, 256, 256),
        latent_channels: int = 32,
        epochs: int = 200,
        lr: float = 2e-4,
        weight_decay: float = 1e-5,
        loss: str = "ssim",  # "ssim" or "mse"
        residual: str = "ssim",  # anomaly map: "ssim" (1 - SSIM) or "l2"
        augment: bool = True,  # random flips
        val_fraction: float = 0.1,
        blur_sigma: float = 4.0,
        **run_cfg,
    ) -> None:
        super().__init__(device, blur_sigma=blur_sigma, **run_cfg)
        torch.manual_seed(self.seed)
        self.net = ConvAE(tuple(channels), latent_channels).to(device)
        self.epochs, self.lr, self.weight_decay = epochs, lr, weight_decay
        self.loss_name, self.residual, self.augment = loss, residual, augment
        self.val_fraction = val_fraction

    def _loss(self, x, y):
        if self.loss_name == "mse":
            return F.mse_loss(y, x)
        if self.loss_name == "ssim":
            return 1 - ssim_map(x, y).mean()
        raise ValueError(f"unknown loss {self.loss_name!r}")

    def _augment(self, x):
        if not self.augment:
            return x
        flip_h = torch.rand(x.shape[0], device=x.device) < 0.5
        flip_v = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip_h[:, None, None, None], x.flip(-1), x)
        return torch.where(flip_v[:, None, None, None], x.flip(-2), x)

    def fit(self, loader: DataLoader) -> dict:
        dataset = loader.dataset
        n = len(dataset)
        n_val = int(round(n * self.val_fraction)) if n > 10 else 0
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed)).tolist()
        # the training set is small (60 to 391 images), so decode it once and keep it on the GPU
        stack = DataLoader(dataset, batch_size=loader.batch_size, num_workers=loader.num_workers, shuffle=False)
        images = torch.cat([b["image"] for b in stack]).to(self.device)
        train_x, val_x = images[perm[n_val:]], images[perm[:n_val]]
        bs = loader.batch_size
        order_gen = torch.Generator().manual_seed(self.seed + 1)

        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        history = []
        for epoch in tqdm(range(1, self.epochs + 1), desc="train AE", leave=False, mininterval=5.0):
            self.net.train()
            total, count = 0.0, 0
            order = torch.randperm(len(train_x), generator=order_gen).to(self.device)
            for start in range(0, len(order), bs):
                x = self._augment(train_x[order[start : start + bs]])
                loss = self._loss(x, self.net(x))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += loss.item() * x.shape[0]
                count += x.shape[0]
            sched.step()
            row = {"epoch": epoch, "train_loss": total / max(count, 1), "lr": sched.get_last_lr()[0]}
            if n_val:
                self.net.eval()
                vt = 0.0
                with torch.no_grad():
                    for start in range(0, n_val, bs):
                        x = val_x[start : start + bs]
                        vt += self._loss(x, self.net(x)).item() * x.shape[0]
                row["val_loss"] = vt / n_val
            history.append(row)
        self.net.eval()
        return {"history": history, "train_images": n - n_val, "val_images": n_val}

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.net.eval()
        x = images.to(self.device)
        y = self.net(x)
        if self.residual == "ssim":
            err = (1 - ssim_map(x, y)).mean(1, keepdim=True)
        elif self.residual == "l2":
            err = (x - y).pow(2).mean(1, keepdim=True)
        else:
            raise ValueError(f"unknown residual {self.residual!r}")
        maps = self.to_anomaly_map(err, tuple(images.shape[-2:]))
        return maps.flatten(1).amax(1), maps

    def info(self) -> dict:
        params = sum(p.numel() for p in self.net.parameters())
        return {"parameters": params, "latent_channels": int(self.net.encoder[-1].out_channels)}
