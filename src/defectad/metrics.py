"""Image-level (AUROC, F1-max) and pixel-level (AUROC, AU-PRO) metrics.

AU-PRO follows the official MVTec AD evaluation (Bergmann et al., IJCV 2021): 8-connected defect
regions, PRO integrated over false-positive rates up to 0.3 and divided by 0.3.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label as connected_components
from sklearn.metrics import precision_recall_curve, roc_auc_score


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(labels, scores))


def image_f1_max(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Best F1 over all thresholds, and that threshold."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return float(f1[best]), float(thresholds[best]) if len(thresholds) else float("nan")


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float:
    masks = masks.astype(bool).ravel()
    if masks.all() or not masks.any():
        return float("nan")
    return float(roc_auc_score(masks, maps.ravel()))


def au_pro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3) -> float:
    """Normalised area under the PRO curve up to `fpr_limit`. masks and maps are (N, H, W)."""
    masks = masks.astype(bool)
    structure = np.ones((3, 3), dtype=int)
    region_weight = np.zeros(masks.shape, dtype=np.float64)
    n_regions = 0
    for i in range(masks.shape[0]):
        if not masks[i].any():
            continue
        labelled, n = connected_components(masks[i], structure=structure)
        sizes = np.bincount(labelled.ravel())
        weights = np.zeros_like(sizes, dtype=np.float64)
        weights[1:] = 1.0 / sizes[1:]
        region_weight[i] = weights[labelled]
        n_regions += n
    if n_regions == 0:
        return float("nan")

    scores = maps.ravel()
    order = np.argsort(scores, kind="stable")[::-1]
    scores = scores[order]
    normal = (~masks).ravel()[order]
    fpr = np.cumsum(normal, dtype=np.float64) / normal.sum()
    pro = np.cumsum(region_weight.ravel()[order]) / n_regions

    # one point per distinct threshold
    last = np.r_[scores[1:] != scores[:-1], True]
    fpr = np.r_[0.0, fpr[last]]
    pro = np.r_[0.0, pro[last]]

    cut = np.searchsorted(fpr, fpr_limit, side="right")
    x = np.r_[fpr[:cut], fpr_limit]
    y = np.r_[pro[:cut], np.interp(fpr_limit, fpr, pro)]
    return float(np.trapezoid(y, x) / fpr_limit)


def evaluate(labels: np.ndarray, scores: np.ndarray, masks: np.ndarray, maps: np.ndarray) -> dict:
    """All metrics for one category, in percent."""
    f1, threshold = image_f1_max(labels, scores)
    out = {
        "image_auroc": image_auroc(labels, scores),
        "image_f1_max": f1,
        "pixel_auroc": pixel_auroc(masks, maps),
        "au_pro": au_pro(masks, maps),
    }
    out = {k: round(100 * v, 2) for k, v in out.items()}
    out["image_threshold_f1"] = threshold
    return out
