# Finding defects without defect data

Unsupervised detection and localization of manufacturing defects on MVTec AD.
CMPE 401 (Deep Learning for Engineers) self-defined project, UBC Okanagan, 2026W1. Marcus Lee.

Defective parts are rare and varied, so there is little labelled defect data to train a classifier
on. These models train only on images of good parts. For each test image they output an anomaly
score (is the part defective?) and a 224 × 224 anomaly map (where is the defect?).

- Report: [`report/report.pdf`](report/report.pdf)
- Presentation video: [`video/presentation.mp4`](video/presentation.mp4)

## Results

Mean over the 15 MVTec AD categories, in %. Inference is GPU time per image at batch size 8 on an
RTX 4060 Laptop GPU (8 GB). Fit time covers feature extraction and coreset selection for PatchCore
and 200 training epochs for the autoencoder.

| Method | Image AUROC | Pixel AUROC | AU-PRO | Fit / category | Inference | Peak GPU memory |
|---|---|---|---|---|---|---|
| Autoencoder (SSIM) | 75.31 | 86.81 | 71.94 | 106 s | 1.3 ms | 685 MB |
| PaDiM-R18 | 92.44 | 96.40 | 90.18 | 3 s | 1.7 ms | 265 MB |
| **PatchCore-WR50 (10%)** | **98.88** | **98.10** | **92.66** | 58 s | 14.0 ms | 907 MB |
| *PatchCore-10%, published (Roth et al.)* | *99.0* | *98.1* | *93.5* | | | |

- PatchCore is best on every metric and within a point of the published numbers.
- PaDiM localizes almost as well but detects defective images less reliably on parts that appear
  at different orientations (screw 77.9, hazelnut 81.4, capsule 87.3). It fits one Gaussian per
  pixel position, which assumes every part sits in the same place in every image.
- The autoencoder does not overfit (its held-out loss follows its training loss), but it ranks
  defective images below good ones on cable (40.0), metal nut (32.7) and transistor (49.5).
- Tile is the hardest category to localize for all three methods (PatchCore AU-PRO 81.2).

<details>
<summary>Per-category results</summary>

| Category | Image AUROC AE | Image AUROC PaDiM | Image AUROC PatchCore | Pixel AUROC AE | Pixel AUROC PaDiM | Pixel AUROC PatchCore | AU-PRO AE | AU-PRO PaDiM | AU-PRO PatchCore |
|---|---|---|---|---|---|---|---|---|---|
| bottle | 95.1 | 99.6 | **100.0** | 86.3 | 98.1 | **98.6** | 72.8 | 94.2 | **94.7** |
| cable | 40.0 | 89.7 | **99.4** | 63.9 | 95.2 | **98.5** | 33.6 | 87.2 | **93.5** |
| capsule | 64.3 | 87.3 | **97.2** | 95.0 | 98.3 | **98.8** | 85.9 | 91.0 | **92.8** |
| carpet | 92.2 | **98.8** | 98.4 | 97.0 | 98.7 | **99.0** | 87.3 | **95.5** | 94.6 |
| grid | 93.0 | 93.3 | **97.7** | 92.9 | 92.8 | **98.6** | 81.2 | 86.0 | **93.3** |
| hazelnut | 86.0 | 81.4 | **100.0** | 95.5 | 97.4 | **98.6** | 90.6 | 91.9 | **94.1** |
| leather | 84.3 | **100.0** | **100.0** | 90.4 | 99.1 | **99.3** | 66.9 | **97.7** | 97.0 |
| metal_nut | 32.6 | 97.7 | **99.9** | 62.2 | 97.0 | **98.6** | 33.9 | 90.7 | **93.8** |
| pill | 79.7 | 88.8 | **96.2** | 96.4 | 94.7 | **97.5** | 93.9 | 93.0 | **94.4** |
| screw | 68.0 | 77.9 | **97.4** | 96.6 | 97.3 | **99.3** | 85.5 | 90.8 | **96.3** |
| tile | 59.5 | 94.5 | **99.0** | 74.7 | 90.4 | **95.9** | 43.1 | 70.0 | **81.2** |
| toothbrush | 92.5 | 97.5 | **99.4** | 98.0 | 98.5 | **98.7** | 88.0 | **90.9** | 88.7 |
| transistor | 49.5 | 91.6 | **100.0** | 72.6 | **97.0** | 96.1 | 52.2 | 90.6 | **92.8** |
| wood | 95.7 | 98.3 | **99.0** | 86.2 | 93.5 | **95.1** | 76.6 | **89.5** | 87.6 |
| zipper | 97.3 | 90.3 | **99.5** | 94.6 | 98.1 | **98.8** | 87.2 | 93.6 | **95.2** |
| **mean (15)** | 75.3 | 92.4 | **98.9** | 86.8 | 96.4 | **98.1** | 71.9 | 90.2 | **92.7** |

</details>

![Anomaly maps of the three methods on the same test images](report/figures/compare_median.png)

For each category, the defective test image with the median PatchCore score. The green outline is
the true defect. The autoencoder's error follows fine normal texture (cable strands, tile speckle,
screw thread) instead of the defect, so the maximum of its map is a poor image score.

### Ablations

PatchCore with one setting changed at a time from the default (Wide-ResNet-50, layers 2 and 3,
10% coreset, 224 px, all training images). Mean over the 15 categories, in %.

| Setting | Run | Image AUROC | Pixel AUROC | AU-PRO | Fit / category | Inference |
|---|---|---|---|---|---|---|
| Default | `patchcore_wr50` | 98.88 | 98.10 | 92.66 | 58 s | 14.0 ms |
| Coreset 1% | `pc_coreset001` | 99.00 | 97.84 | 91.69 | 8 s | 4.6 ms |
| Coreset 25% | `pc_coreset025` | 98.95 | 98.03 | 92.48 | 125 s | 27.2 ms |
| Full bank (100%) | `pc_coreset100` | 98.90 | 97.92 | 92.27 | 3 s | 101.6 ms |
| Layer 2 only | `pc_layer2` | 98.74 | 97.74 | 92.71 | 52 s | 11.5 ms |
| Layer 3 only | `pc_layer3` | 97.48 | 96.81 | 85.27 | 5 s | 3.8 ms |
| ResNet-18 backbone | `pc_resnet18` | 98.03 | 97.61 | 91.89 | 52 s | 10.4 ms |
| 320 px input | `pc_res320` | 98.95 | 98.07 | **94.39** | 207 s | 46.0 ms |
| No image-score re-weighting | `pc_nn1` | 98.94 | 98.10 | 92.66 | 52 s | 12.6 ms |
| Autoencoder with MSE loss and L2 maps | `ae_mse` | 78.09 | 82.69 | 70.28 | 59 s | 0.8 ms |

Number of good training images per product (one random subset per size, seed 0):

| Images | 1 | 5 | 10 | 25 | 50 | all (~240) |
|---|---|---|---|---|---|---|
| Image AUROC | 83.01 | 89.47 | 93.26 | 95.05 | 96.83 | 98.88 |
| Pixel AUROC | 91.04 | 94.52 | 96.19 | 97.29 | 97.57 | 98.10 |
| AU-PRO | 75.88 | 82.84 | 86.97 | 90.23 | 90.93 | 92.66 |

<img src="report/figures/fewshot.png" width="420" alt="PatchCore accuracy against the number of good training images">

- A 1% coreset keeps image AUROC at 99.0 and loses one point of AU-PRO, with 7× faster fitting
  and 3× faster inference. Keeping every patch gains nothing and makes inference 7× slower.
- A 320 px input raises AU-PRO by 1.7 points (better on 13 of 15 categories) at 3.3× the
  inference time.
- Layer 3 alone loses 7.4 AU-PRO points because its 14 × 14 grid is too coarse. ResNet-18 costs
  about a point on every metric.
- The paper's image-score re-weighting makes no difference on MVTec AD (98.94 without, 98.88 with).
- Ten good images give 93% image AUROC. Screw needs far more: 48.1 with one image, 76.8 with fifty
  and 97.4 with all of them. Bottle and carpet are above 98 from a single image.
- The hardest cases ([`compare_hardest.png`](report/figures/compare_hardest.png)) are defects a few
  pixels wide, defects at the image border that the 256 to 224 center crop removes, and missing
  parts such as an absent transistor.

## Dataset

[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) (Bergmann et al., CVPR 2019 and
IJCV 2021) has 15 categories (5 textures, 10 objects) and 5,354 images with 73 defect types. The
training sets hold 3,629 good images. The test sets hold 1,725 good and defective images with
pixel-level defect masks. Each category is trained and evaluated separately.

MVTec AD is licensed CC BY-NC-SA 4.0 and is not included here. `scripts/prepare_data.py` downloads
it from the official links. The figures show MVTec AD images and carry the same license.

## Methods

All three methods implement `fit()` on good training images and `predict()` for an image score and
an anomaly map (`src/defectad/models/`). They share the same preprocessing (resize to 256,
center-crop to 224) and post-processing (bilinear upsampling, Gaussian blur with σ = 4). PaDiM and
PatchCore are written from their papers in plain PyTorch.

| Method | How it scores a test image |
|---|---|
| Autoencoder (baseline) | Trained from scratch to reconstruct good images. The map is 1 − SSIM between input and reconstruction. |
| PaDiM (Defard et al., 2021) | Frozen ResNet-18 features, one Gaussian per patch position, Mahalanobis distance. |
| PatchCore (Roth et al., CVPR 2022) | Frozen Wide-ResNet-50 patch features in a coreset memory bank, nearest-neighbour distance. |

## Repository layout

```
configs/         one YAML file per method
src/defectad/    dataset, metrics, feature extractor and the three models
scripts/         prepare_data.py, run.py, aggregate.py, make_figures.py
results/         per run: config.yaml and summary.{csv,md}; overview and comparison tables
report/          Typst source, figures and PDF of the report
video/           presentation video
```

## Setup

[uv](https://docs.astral.sh/uv/) installs Python 3.12 and the locked dependencies, including the
CUDA 12.6 build of PyTorch on Windows and Linux.

```bash
uv sync
uv run scripts/prepare_data.py          # all 15 categories, about 4.9 GB
```

The data goes to `datasets/mvtec_ad/`. Set `MVTEC_ROOT` to keep it elsewhere.

## Running

```bash
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name patchcore_wr50
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_coreset001 coreset_ratio=0.01
uv run scripts/run.py --config configs/ae_baseline.yaml --name ae --categories bottle screw
uv run scripts/aggregate.py
```

Any config key can be overridden as `key=value`. Each run writes `metrics.json`, `scores.csv` and
`examples.png` per category to `results/<name>/<category>/` (not committed), then `config.yaml`
and `summary.{csv,md}` to `results/<name>/`. Restarting a run skips finished categories.

### Reproducing the results

```bash
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name patchcore_wr50 --save-maps
uv run scripts/run.py --config configs/padim_r18.yaml --name padim_r18 --save-maps
uv run scripts/run.py --config configs/ae_baseline.yaml --name ae_baseline --save-maps
uv run scripts/run.py --config configs/ae_baseline.yaml --name ae_mse loss=mse residual=l2

# PatchCore ablations, one override each
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_coreset001 coreset_ratio=0.01
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_coreset025 coreset_ratio=0.25
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_coreset100 coreset_ratio=1.0
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_layer2 "layers=[layer2]"
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_layer3 "layers=[layer3]"
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_resnet18 backbone=resnet18
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_res320 image_size=366 crop_size=320
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_nn1 num_neighbors=1
uv run scripts/run.py --config configs/patchcore_wr50.yaml --name pc_fewshot010 num_train=10   # also 1, 5, 25, 50

uv run scripts/aggregate.py
uv run scripts/make_figures.py compare --runs ae_baseline padim_r18 patchcore_wr50 --labels AE PaDiM PatchCore \
    --categories bottle cable screw carpet tile transistor --pick median --out report/figures/compare_median.png
uv run scripts/make_figures.py compare --runs ae_baseline padim_r18 patchcore_wr50 --labels AE PaDiM PatchCore \
    --categories bottle cable screw carpet tile transistor --pick min --out report/figures/compare_hardest.png
uv run scripts/make_figures.py sweep --runs pc_fewshot001 pc_fewshot005 pc_fewshot010 pc_fewshot025 \
    pc_fewshot050 patchcore_wr50 --labels 1 5 10 25 50 all \
    --xlabel "good training images per product" --out report/figures/fewshot.png
```

The 17 runs take about 3 to 3.5 hours on the RTX 4060 Laptop GPU. `--save-maps` stores the anomaly
maps in `runs/`, which `make_figures.py compare` needs.

The report builds with [Typst](https://typst.app/open-source/), which downloads the `charged-ieee`
template on the first build:

```bash
typst compile report/report.typ
```

## References

- P. Bergmann et al., "MVTec AD: A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection," CVPR 2019.
- P. Bergmann et al., "The MVTec Anomaly Detection Dataset," IJCV 2021.
- P. Bergmann et al., "Improving Unsupervised Defect Segmentation by Applying Structural Similarity to Autoencoders," VISAPP 2019.
- T. Defard et al., "PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization," ICPR Workshops 2021.
- K. Roth et al., "Towards Total Recall in Industrial Anomaly Detection," CVPR 2022. Code: <https://github.com/amazon-science/patchcore-inspection>
