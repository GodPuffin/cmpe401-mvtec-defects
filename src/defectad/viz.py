"""Example figures for one category: input, ground truth, anomaly map and overlay."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def pick_examples(labels: np.ndarray, scores: np.ndarray, defect_types: list[str], n: int = 6) -> list[int]:
    """The highest-scoring image of each defect type, then the highest-scoring good image."""
    picks = []
    for defect in sorted(set(defect_types) - {"good"}):
        idx = [i for i, t in enumerate(defect_types) if t == defect]
        picks.append(max(idx, key=lambda i: scores[i]))
    good = [i for i, t in enumerate(defect_types) if t == "good"]
    picks = picks[: max(n - 1, 1)]
    if good:
        picks.append(max(good, key=lambda i: scores[i]))
    return picks[:n]


def save_examples(
    path: str | Path,
    images: list[np.ndarray],
    masks: list[np.ndarray],
    maps: list[np.ndarray],
    titles: list[str],
    vmin: float,
    vmax: float,
) -> None:
    """One row per example, with the ground-truth outline in white on the overlay."""
    rows = len(images)
    fig, axes = plt.subplots(rows, 4, figsize=(9, 2.3 * rows), squeeze=False)
    for r in range(rows):
        ax = axes[r]
        ax[0].imshow(images[r])
        ax[0].set_ylabel(titles[r], fontsize=8)
        ax[1].imshow(masks[r], cmap="gray", vmin=0, vmax=1)
        ax[2].imshow(maps[r], cmap="jet", vmin=vmin, vmax=vmax)
        ax[3].imshow(images[r])
        ax[3].imshow(maps[r], cmap="jet", vmin=vmin, vmax=vmax, alpha=0.45)
        if masks[r].any():
            ax[3].contour(masks[r], levels=[0.5], colors="white", linewidths=0.8)
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
    for a, t in zip(axes[0], ["input", "ground truth", "anomaly map", "overlay"]):
        a.set_title(t, fontsize=9)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
