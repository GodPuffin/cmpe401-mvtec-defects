"""Summarise runs in results/overview.{csv,md}, or compare one metric per category.

    uv run scripts/aggregate.py
    uv run scripts/aggregate.py --metric au_pro --runs ae_baseline padim_r18 patchcore_wr50
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
import yaml

from defectad.data import CATEGORIES, TEXTURES
from defectad.paths import RESULTS_DIR

METRICS = ["image_auroc", "image_f1_max", "pixel_auroc", "au_pro"]


def load_run(name: str) -> pd.DataFrame:
    rows = []
    for f in sorted((RESULTS_DIR / name).glob("*/metrics.json")):
        m = json.loads(f.read_text())
        info = m.get("model_info", {})
        rows.append({
            "category": m["category"], **{k: m[k] for k in METRICS},
            "fit_time_s": m["fit_time_s"], "infer_ms_per_image": m["infer_ms_per_image"],
            "peak_gpu_mem_mb": m.get("peak_gpu_mem_mb"), "memory_bank": info.get("memory_bank"),
        })
    return pd.DataFrame(rows).set_index("category") if rows else pd.DataFrame()


def overview() -> None:
    rows = []
    for run_dir in sorted(p for p in RESULTS_DIR.iterdir() if (p / "config.yaml").exists()):
        df = load_run(run_dir.name)
        if df.empty:
            continue
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        rows.append({
            "run": run_dir.name, "method": cfg.get("method"), "categories": len(df),
            **df[METRICS + ["fit_time_s", "infer_ms_per_image"]].mean().round(2).to_dict(),
        })
    out = pd.DataFrame(rows).set_index("run")
    out.to_csv(RESULTS_DIR / "overview.csv")
    (RESULTS_DIR / "overview.md").write_text(out.to_markdown(floatfmt=".2f") + "\n")
    print(out.to_string())


def compare(metric: str, runs: list[str]) -> None:
    table = pd.concat({r: load_run(r)[metric] for r in runs}, axis=1)
    table = table.reindex([c for c in CATEGORIES if c in table.index]).dropna()
    tex = [c for c in table.index if c in TEXTURES]
    obj = [c for c in table.index if c not in TEXTURES]
    if tex:
        table.loc["mean textures"] = table.loc[tex].mean()
    if obj:
        table.loc["mean objects"] = table.loc[obj].mean()
    table.loc["mean all"] = table.loc[tex + obj].mean()
    table = table.round(2)
    table.to_csv(RESULTS_DIR / f"compare_{metric}.csv")
    (RESULTS_DIR / f"compare_{metric}.md").write_text(table.to_markdown(floatfmt=".2f") + "\n")
    print(table.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", choices=METRICS)
    parser.add_argument("--runs", nargs="+")
    args = parser.parse_args()
    if args.metric and args.runs:
        compare(args.metric, args.runs)
    else:
        overview()


if __name__ == "__main__":
    main()
