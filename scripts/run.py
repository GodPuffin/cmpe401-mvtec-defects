"""Fit and evaluate one config on MVTec AD categories, with optional key=value overrides.

    uv run scripts/run.py --config configs/patchcore_wr50.yaml --name patchcore_wr50
    uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_coreset001 coreset_ratio=0.01

Writes metrics.json, scores.csv and examples.png (plus history.csv for the autoencoder) to
results/<name>/<category>/, then config.yaml and summary.{csv,md} to results/<name>/.
Categories that already have results are skipped unless --overwrite is given.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from defectad.data import CATEGORIES, MVTecAD, denormalize
from defectad.metrics import evaluate, image_auroc
from defectad.models import build_model
from defectad.paths import DATA_ROOT, REPO_ROOT, RESULTS_DIR
from defectad.viz import pick_examples, save_examples

METRICS = ["image_auroc", "image_f1_max", "pixel_auroc", "au_pro"]


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"override must look like key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = yaml.safe_load(value)
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_category(cfg: dict, category: str, out_dir: Path, device: torch.device, save_maps: bool, num_examples: int = 6) -> dict:
    seed_everything(cfg.get("seed", 0))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg, device)
    data_kw = dict(
        root=DATA_ROOT, category=category, image_size=cfg.get("image_size", 256),
        crop_size=cfg.get("crop_size", 224), normalize=model.input_normalization,
    )
    train_set = MVTecAD(split="train", num_samples=cfg.get("num_train"), seed=cfg.get("seed", 0), **data_kw)
    test_set = MVTecAD(split="test", **data_kw)
    loader_kw = dict(batch_size=cfg.get("batch_size", 8), num_workers=cfg.get("workers", 4), pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kw)

    t0 = time.perf_counter()
    fit_info = model.fit(train_loader)
    sync(device)
    fit_time = time.perf_counter() - t0

    scores, maps, masks, labels, defects, paths = [], [], [], [], [], []
    infer_time = 0.0
    for batch in test_loader:
        sync(device)
        t0 = time.perf_counter()
        s, m = model.predict(batch["image"])
        sync(device)
        infer_time += time.perf_counter() - t0
        scores.append(s.float().cpu().numpy())
        maps.append(m.float().cpu().numpy())
        masks.append(batch["mask"][:, 0].numpy().astype(bool))
        labels.append(batch["label"].numpy())
        defects += list(batch["defect_type"])
        paths += list(batch["path"])
    scores, maps = np.concatenate(scores), np.concatenate(maps)
    masks, labels = np.concatenate(masks), np.concatenate(labels)

    metrics = evaluate(labels, scores, masks, maps)
    threshold = metrics["image_threshold_f1"]
    good = [i for i, d in enumerate(defects) if d == "good"]
    per_defect = {}
    for defect in sorted(set(defects) - {"good"}):
        idx = [i for i, d in enumerate(defects) if d == defect]
        sel = good + idx
        per_defect[defect] = {
            "n": len(idx),
            "image_auroc_vs_good": round(100 * image_auroc(labels[sel], scores[sel]), 2),
            "detected_at_f1_threshold": round(float(np.mean(scores[idx] >= threshold)), 3),
        }

    history = fit_info.pop("history", None)
    result = {
        "category": category,
        **metrics,
        "test_images": len(test_set),
        "train_images": len(train_set),
        "good_flagged_at_f1_threshold": round(float(np.mean(scores[good] >= threshold)), 3) if good else None,
        "per_defect": per_defect,
        "fit_time_s": round(fit_time, 2),
        "infer_ms_per_image": round(1000 * infer_time / len(test_set), 2),
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20) if device.type == "cuda" else None,
        "fit_info": fit_info,
        "model_info": model.info(),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"path": [str(Path(p).relative_to(DATA_ROOT)) if Path(p).is_relative_to(DATA_ROOT) else p for p in paths],
                  "defect_type": defects, "label": labels, "score": scores}).to_csv(out_dir / "scores.csv", index=False)
    if history:
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    picks = pick_examples(labels, scores, defects, n=num_examples)
    vmin, vmax = float(np.percentile(maps, 1)), float(np.percentile(maps, 99.9))
    save_examples(
        out_dir / "examples.png",
        images=[denormalize(test_set[i]["image"], model.input_normalization) for i in picks],
        masks=[masks[i] for i in picks],
        maps=[maps[i] for i in picks],
        titles=[f"{defects[i]}\nscore {scores[i]:.2f}" for i in picks],
        vmin=vmin, vmax=vmax,
    )
    if save_maps:
        maps_dir = REPO_ROOT / "runs" / out_dir.parent.name / category
        maps_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(maps_dir / "maps.npz", maps=maps.astype(np.float16), masks=masks, labels=labels,
                            scores=scores, defects=np.array(defects), paths=np.array(paths))

    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def write_summary(run_dir: Path) -> pd.DataFrame | None:
    rows = []
    for f in sorted(run_dir.glob("*/metrics.json")):
        m = json.loads(f.read_text())
        rows.append({k: m.get(k) for k in ["category", *METRICS, "fit_time_s", "infer_ms_per_image", "peak_gpu_mem_mb"]})
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index("category").reindex([c for c in CATEGORIES if c in {r["category"] for r in rows}])
    mean = df.mean(numeric_only=True).round(2)
    df.loc[f"mean ({len(rows)} categories)"] = mean
    df.to_csv(run_dir / "summary.csv")
    (run_dir / "summary.md").write_text(df.to_markdown(floatfmt=".2f") + "\n")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="YAML config (see configs/)")
    parser.add_argument("--name", required=True, help="run name; output goes to results/<name>/")
    parser.add_argument("--categories", nargs="+", default=CATEGORIES, help="default: all 15")
    parser.add_argument("--device", default=None, help="cuda, cpu, cuda:1 ... (default: cuda if available)")
    parser.add_argument("--overwrite", action="store_true", help="re-run categories that already have results")
    parser.add_argument("--save-maps", action="store_true", help="also save the anomaly maps to runs/<name>/")
    parser.add_argument("overrides", nargs="*", help="config overrides as key=value")
    args = parser.parse_args()
    # `--categories a b key=value` puts the override into categories; move it back.
    args.overrides += [c for c in args.categories if "=" in c]
    args.categories = [c for c in args.categories if "=" not in c]
    unknown = sorted(set(args.categories) - set(CATEGORIES))
    if unknown:
        parser.error(f"unknown categories {unknown}; choose from {CATEGORIES}")

    cfg = yaml.safe_load(Path(args.config).read_text()) or {}
    cfg.update(parse_overrides(args.overrides))
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = RESULTS_DIR / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = {k: v for k, v in cfg.items() if k != "num_examples"}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    print(f"run {args.name} on {gpu or device}: {cfg}")

    for category in args.categories:
        out_dir = run_dir / category
        if (out_dir / "metrics.json").exists() and not args.overwrite:
            print(f"[{category}] already done, skipping (use --overwrite to redo)")
            continue
        r = run_category(model_cfg, category, out_dir, device, args.save_maps, cfg.get("num_examples", 6))
        print(f"[{category}] image AUROC {r['image_auroc']:.2f}  pixel AUROC {r['pixel_auroc']:.2f}  "
              f"AU-PRO {r['au_pro']:.2f}  fit {r['fit_time_s']:.1f}s  {r['infer_ms_per_image']:.1f} ms/img")

    df = write_summary(run_dir)
    if df is not None:
        print(df.to_string())


if __name__ == "__main__":
    main()
