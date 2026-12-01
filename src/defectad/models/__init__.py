"""Anomaly detection models with a shared fit / predict interface."""

from __future__ import annotations

import torch

from .autoencoder import AutoencoderModel
from .base import AnomalyModel
from .padim import PaDiM
from .patchcore import PatchCore

METHODS = {"patchcore": PatchCore, "padim": PaDiM, "autoencoder": AutoencoderModel}


def build_model(cfg: dict, device: torch.device) -> AnomalyModel:
    cfg = dict(cfg)
    method = cfg.pop("method")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {list(METHODS)}")
    return METHODS[method](device=device, **cfg)


__all__ = ["AnomalyModel", "AutoencoderModel", "PaDiM", "PatchCore", "METHODS", "build_model"]
