"""Report figures, built from saved runs.

    # the same test images under several methods (runs made with --save-maps)
    uv run scripts/make_figures.py compare --runs ae_baseline padim_r18 patchcore_wr50 \
        --labels AE PaDiM PatchCore --categories bottle cable screw carpet tile transistor \
        --pick median --out report/figures/compare_median.png
    # mean metrics against one swept setting
    uv run scripts/make_figures.py sweep --runs pc_fewshot001 pc_fewshot005 pc_fewshot010 \
        pc_fewshot025 pc_fewshot050 patchcore_wr50 --labels 1 5 10 25 50 all \
        --xlabel "good training images per product" --out report/figures/fewshot.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from defectad.data import MVTecAD, denormalize
from defectad.paths import DATA_ROOT, REPO_ROOT, RESULTS_DIR

SERIES = [("#257de0", "o"), ("#f47230", "s"), ("#00b894", "^"), ("#6a4ce2", "D")]
METRIC_NAMES = {"image_auroc": "Image AUROC", "pixel_auroc": "Pixel AUROC", "au_pro": "AU-PRO", "image_f1_max": "Image F1-max"}


def compare(runs: list[str], labels: list[str], specs: list[str], pick: str, out: Path, dpi: int) -> None:
    """Top row: input with the true defect outlined. Then one row of anomaly maps per run.

    The last run's scores choose the image per category: its median, highest (max) or lowest
    (min) scoring defective image. Each map is scaled to the 1st to 99.9th percentile of that
    run's maps for the category.
    """
    cfg = yaml.safe_load((RESULTS_DIR / runs[-1] / "config.yaml").read_text())
    rows, cols = len(runs) + 1, len(specs)
    fig, axes = plt.subplots(rows, cols, figsize=(1.18 * cols, 1.22 * rows), squeeze=False)
    for col, spec in enumerate(specs):
        category, _, defect = spec.partition(":")
        ref = np.load(REPO_ROOT / "runs" / runs[-1] / category / "maps.npz")
        defects, scores = ref["defects"], ref["scores"]
        cand = np.where(defects == defect)[0] if defect else np.where(defects != "good")[0]
        order = cand[np.argsort(scores[cand])]
        i = int({"min": order[0], "max": order[-1], "median": order[len(order) // 2]}[pick])
        ds = MVTecAD(DATA_ROOT, category, "test", cfg.get("image_size", 256), cfg.get("crop_size", 224), normalize="none")
        img = denormalize(ds[i]["image"], "none")
        mask = ref["masks"][i]

        ax = axes[0, col]
        ax.imshow(img)
        ax.contour(mask, levels=[0.5], colors="#00ff66", linewidths=0.8)
        ax.set_title(f"{category.replace('_', ' ')}\n{defects[i].replace('_', ' ')}", fontsize=7)
        for r, run in enumerate(runs, start=1):
            d = np.load(REPO_ROOT / "runs" / run / category / "maps.npz")
            if str(d["paths"][i]) != str(ref["paths"][i]):
                raise SystemExit(f"test order differs between runs for {category}")
            maps = d["maps"].astype(np.float32)
            vmin, vmax = np.percentile(maps, 1), np.percentile(maps, 99.9)
            axes[r, col].imshow(img)
            axes[r, col].imshow(maps[i], cmap="jet", vmin=vmin, vmax=vmax, alpha=0.5)
        for r in range(rows):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
    axes[0, 0].set_ylabel("input", fontsize=7)
    for r, label in enumerate(labels, start=1):
        axes[r, 0].set_ylabel(label, fontsize=7)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"saved {out}")


def _summary(run: str) -> pd.Series:
    df = pd.read_csv(RESULTS_DIR / run / "summary.csv", index_col=0)
    return df[df.index.str.startswith("mean")].iloc[0]


def sweep(runs: list[str], labels: list[str], xlabel: str, metrics: list[str], out: Path, dpi: int) -> None:
    """Mean metrics over all categories against one swept setting."""
    if len(runs) != len(labels):
        raise SystemExit("--runs and --labels must have the same length")
    rows = [_summary(r) for r in runs]
    x = np.arange(len(runs))
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for (color, marker), metric in zip(SERIES, metrics):
        y = [row[metric] for row in rows]
        ax.plot(x, y, color=color, marker=marker, markersize=5, linewidth=1.6, label=METRIC_NAMES[metric])
    ax.set_xticks(x, labels)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel("%", fontsize=9)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    print(f"saved {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compare", help="anomaly maps of several runs on the same test images")
    p.add_argument("--runs", nargs="+", required=True, help="runs made with --save-maps; the last one picks the images")
    p.add_argument("--labels", nargs="+", required=True)
    p.add_argument("--categories", nargs="+", required=True, help="category or category:defect_type")
    p.add_argument("--pick", choices=["median", "max", "min"], default="median")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dpi", type=int, default=250)
    p = sub.add_parser("sweep", help="mean metrics against one swept setting")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", required=True, help="x tick label per run")
    p.add_argument("--xlabel", required=True)
    p.add_argument("--metrics", nargs="+", default=["image_auroc", "pixel_auroc", "au_pro"], choices=list(METRIC_NAMES))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()
    if args.cmd == "compare":
        compare(args.runs, args.labels, args.categories, args.pick, args.out, args.dpi)
    else:
        sweep(args.runs, args.labels, args.xlabel, args.metrics, args.out, args.dpi)


if __name__ == "__main__":
    main()
