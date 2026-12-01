#import "@preview/charged-ieee:0.1.4": ieee

#show: ieee.with(
  title: [Finding Defects Without Defect Data: Unsupervised Detection and Localization of Manufacturing Defects on MVTec AD],
  abstract: [
    Automated visual inspection is hard to train with ordinary supervised learning because defects
    are rare, varied, and often unknown before they occur. This project studies the cold-start
    setting, in which a model sees only defect-free images of a product and must flag and localize
    any deviation at test time. On the MVTec AD benchmark (15 product categories, 5,354 images,
    pixel-precise defect masks) we compare a convolutional autoencoder trained from scratch with two
    methods built on frozen ImageNet features: PaDiM, which fits a Gaussian per patch position, and
    PatchCore, which keeps a coreset memory bank of nominal patch features. PatchCore reaches 98.9%
    image AUROC, 98.1% pixel AUROC and 92.7% AU-PRO, within a point of its published results, while
    the autoencoder reaches only 75.3% image AUROC. Controlled ablations show that a 1% memory bank
    keeps image-level accuracy at 7$times$ lower fitting cost, that a 320 px input gives the largest
    localization gain (+1.7 AU-PRO), and that ten defect-free images per product already give 93.3%
    image AUROC. All three methods run on a single laptop GPU in 1--14 ms per image.
  ],
  authors: (
    (
      name: "Marcus Lee",
      department: [School of Engineering],
      organization: [University of British Columbia],
      location: [Kelowna, BC, Canada],
    ),
  ),
  index-terms: ("Anomaly detection", "Visual inspection", "Defect segmentation", "MVTec AD", "PatchCore"),
  bibliography: bibliography("refs.bib"),
  figure-supplement: [Fig.],
)

= Introduction

Visual inspection is still a manual step on many production lines. A supervised classifier or
detector could automate it, but it needs labelled defects. Defective parts are rare by design,
every new defect mode needs new labelled examples, and the defect that matters most may be one
nobody has seen yet. Defect-free parts, in contrast, are plentiful.

_Unsupervised anomaly detection_ learns what "normal" looks like from defect-free images only and
reports any departure from it. An inspection system must answer two questions for each image: is
this part defective (detection), and where is the defect (localization)? The location lets an
operator check the decision.

We study this problem on MVTec AD @bergmann2019mvtec @bergmann2021mvtec, the standard industrial
benchmark. The input is a single RGB image of one part, and the outputs are an image-level anomaly
score and a pixel-level anomaly map. Our contributions are:

+ A from-scratch PyTorch implementation of three representative methods behind one interface: a
  convolutional autoencoder (reconstruction), PaDiM @defard2021padim (per-position Gaussian
  statistics) and PatchCore @roth2022patchcore (nearest-neighbour memory bank).
+ A controlled comparison on all 15 categories with image AUROC, pixel AUROC and AU-PRO, together
  with training time, inference latency and memory.
+ Ablations of the design choices that matter for deployment: memory-bank size, feature layers,
  backbone, image resolution and the number of defect-free training images.
+ An analysis of the remaining failures by defect type and of where each family breaks down.

= Related work

*Benchmarks.* MVTec AD @bergmann2019mvtec contains 5 texture and 10 object categories with 73
defect types. Training sets contain only defect-free images; test sets mix good and defective
images with pixel-precise masks. The extended version @bergmann2021mvtec introduced the
per-region-overlap (PRO) metric, which weights every defect region equally regardless of size.

*Reconstruction-based methods.* Autoencoders and GANs are trained to reproduce normal images; a
region the model fails to reconstruct is flagged as anomalous. Bergmann et al. @bergmann2019aessim
showed that an SSIM @wang2004ssim loss and SSIM residual maps localize defects better than
per-pixel $ell_2$ errors. The known weakness is that a sufficiently powerful decoder also
reconstructs the defect, while a weak one blurs fine normal structure into false positives.
DRAEM @zavrtanik2021draem trains a reconstruction network together with a discriminative
segmentation network on synthetic anomalies to address this.

*Feature-embedding methods.* A second family keeps a CNN pretrained on ImageNet @deng2009imagenet
frozen and models the distribution of its features. SPADE @cohen2020spade compares test patch
features with those of the nearest training images. PaDiM @defard2021padim fits a multivariate
Gaussian to the features at each patch position and scores test patches by Mahalanobis distance.
PatchCore @roth2022patchcore drops the position-wise assumption, stores locally aggregated
patch features of all training images in a memory bank, subsamples it with greedy coreset
selection @sener2018coreset, and scores test patches by nearest-neighbour distance. It reports
99.1% mean image AUROC on MVTec AD.

*Other directions.* Student-teacher methods @bergmann2020students train students to regress a
pretrained teacher's features on normal data and flag regions where they disagree. EfficientAD
@batzner2024efficientad makes this fast enough for millisecond-level inference. The Anomalib
library @akcay2022anomalib collects reference implementations of many of these methods.

= Methods

== Problem setup and data
For one product category, let $cal(X)_"train"$ be defect-free training images. A model maps a test
image $x$ to an image score $s(x) in RR$ and an anomaly map $A(x) in RR^(H times W)$; higher means
more anomalous. We train and evaluate each category separately with the same settings for all
categories, since MVTec AD has no validation split to tune on. Following @roth2022patchcore
@defard2021padim, we resize images and masks to $256 times 256$, center-crop them to
$224 times 224$ and compute all metrics at this resolution. Every method's anomaly map is
bilinearly upsampled to $224 times 224$ and smoothed with a Gaussian of $sigma = 4$.

== Baseline: convolutional autoencoder
The autoencoder has five stride-2 convolution stages ($3 -> 32 -> 64 -> 128 -> 256 -> 256$
channels, BatchNorm, LeakyReLU) down to a $7 times 7 times 32$ bottleneck and a mirrored
transposed-convolution decoder with a sigmoid output. We train it from scratch with Adam
(learning rate $2 times 10^(-4)$, cosine schedule) to minimize $1 - "SSIM"(x, hat(x))$ on
defect-free images with random flips, holding out 10% of the training images to monitor the
reconstruction loss. The anomaly map is $1 - "SSIM"$ averaged over color channels, and the image
score is its maximum.

== PaDiM
Features from layers 1--3 of a frozen ResNet-18 @he2016resnet are upsampled to the layer-1 grid
($56 times 56$) and concatenated, and 100 random channels are kept. For every grid position $(i,j)$,
the training features give a mean $mu_(i j)$ and covariance $Sigma_(i j) + 0.01 I$. A test patch
$f_(i j)$ is scored by its Mahalanobis distance
$ M(f_(i j)) = sqrt((f_(i j) - mu_(i j))^top Sigma_(i j)^(-1) (f_(i j) - mu_(i j))). $

== PatchCore
*Patch features.* A frozen Wide-ResNet-50 @zagoruyko2016wrn provides layer-2 and layer-3 feature
maps. Each map is average-pooled over a $3 times 3$ neighbourhood, so a patch vector also describes
its surroundings. Layer 3 is upsampled to the layer-2 grid ($28 times 28$), and the channels are
pooled to $D = 1024$ dimensions. These mid-level layers are generic enough to transfer from ImageNet but
less biased toward ImageNet classes than the last layer.

*Coreset memory bank.* The patch features of all training images form a memory bank $cal(M)$
(about $2 times 10^5$ vectors for a typical category). Greedy k-center selection
@sener2018coreset keeps a subset $cal(M)_C$ of a fraction $r$ of $cal(M)$ by repeatedly adding the
point farthest from the current subset, computed on a random projection to 128 dimensions. This
bounds the distance from any discarded feature to the subset while cutting memory and search cost
by $1 slash r$.

*Scoring.* Each test patch $m$ receives the score $d(m) = min_(n in cal(M)_C) norm(m - n)_2$. The
anomaly map is the $28 times 28$ grid of $d(m)$, upsampled and smoothed. The image score is the
largest patch score $s^* = d(m^*)$, re-weighted as in @roth2022patchcore:
$ s = (1 - (exp norm(m^* - n^*)_2) / (sum_(n in cal(N)_b (n^*)) exp norm(m^* - n)_2)) s^*, $
where $n^*$ is the nearest neighbour of $m^*$ and $cal(N)_b(n^*)$ its $b = 9$ nearest neighbours in
the memory bank. The weight is larger when $n^*$ lies in a sparse region of the bank, where a large
distance is less surprising.

== Evaluation metrics
*Image AUROC* measures how well $s(x)$ ranks defective images above good ones. *Image F1-max* is
the best F1 over all thresholds. *Pixel AUROC* treats every test pixel as a sample. Large defects
dominate the pixel count, so we also report *AU-PRO* @bergmann2021mvtec. At a given threshold, PRO
is the mean overlap between the prediction and each connected ground-truth region. We integrate
PRO over false-positive rates from 0 to 0.3 and divide by 0.3. Missing a small scratch
next to a large crack barely changes pixel AUROC, but in PRO the scratch counts as much as the crack.

= Experiments and results

== Setup
All GPU runs used one NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) under WSL2 (Ubuntu, 16 CPU
threads, 15 GB RAM) with Python 3.12, PyTorch 2.14 and CUDA 12.6. Each configuration is run on all
15 categories with seed 0; one command reproduces each table row (see #link("https://github.com/GodPuffin/cmpe401-mvtec-defects")[#text(hyphenate: false)[github.com/GodPuffin/cmpe401-mvtec-defects]]).
Inference time is the mean GPU time per test image at batch size 8, excluding data loading.

== Main comparison
@tab:main summarizes the three methods and @tab:percat breaks them down by category. PatchCore is
the strongest on every metric, with 98.9% image AUROC, 98.1% pixel AUROC and 92.7% AU-PRO. These
are within 0.1, 0.0 and 0.8 points of the published PatchCore-10% results, which suggests the
implementation is faithful. It reaches 100% image AUROC on bottle, hazelnut, leather and transistor.

PaDiM localizes almost as well (96.4% pixel AUROC, 90.2% AU-PRO) but detects defective images less
reliably (92.4%). The gap is small on textures (97.0% vs 98.8%) and large on objects that vary in
pose or orientation, such as screw (77.9%), hazelnut (81.4%) and capsule (87.3%). This follows
from its design. One Gaussian per pixel position assumes that the same part of the object appears
at the same place in every image, while PatchCore's memory bank compares each test patch with
nominal patches from any position.

The autoencoder trains without overfitting (its held-out reconstruction loss follows the training
loss), yet it is far behind: 75.3% image AUROC, 86.8% pixel AUROC and 71.9% AU-PRO. On cable
(40.0%), metal nut (32.7%) and transistor (49.5%) it ranks defective images _below_ good ones.
@fig:compare shows why. Its residual maps are high on fine structure that it cannot reproduce in
any image, good or bad, such as the copper strands of the cable, the speckle of the tile and the
screw thread. The maximum of the map is then set by normal detail rather than by the defect, while
a structural defect such as a missing transistor leaves a simple surface that it reconstructs
easily (@fig:hardest).

#figure(
  caption: [Mean results on MVTec AD (15 categories, %). Best of ours in bold. Published values are WR50 backbones.],
  table(
    columns: (auto, 1fr, 1fr, 1fr, auto),
    align: (left, center, center, center, center),
    stroke: none,
    table.hline(),
    table.header[Method][Image \ AUROC][Pixel \ AUROC][AU-PRO][ms / \ image],
    table.hline(stroke: 0.5pt),
    [Autoencoder], [75.3], [86.8], [71.9], [1.3],
    [PaDiM-R18], [92.4], [96.4], [90.2], [1.7],
    [PatchCore 10%], [*98.9*], [*98.1*], [*92.7*], [14.0],
    table.hline(stroke: 0.5pt),
    table.cell(colspan: 5, align: left)[_Published_ @roth2022patchcore],
    [PaDiM], [95.3], [97.5], [92.1], [--],
    [PatchCore 10%], [99.0], [98.1], [93.5], [--],
    table.hline(),
  ),
) <tab:main>

#figure(
  placement: top,
  scope: "parent",
  caption: [Per-category results (%): AE = autoencoder, PD = PaDiM-R18, PC = PatchCore-WR50 (10% coreset). Best per metric in bold.],
  text(size: 7.5pt, table(
    columns: 10,
    align: (left,) + (center,) * 9,
    stroke: none,
    inset: (x: 4pt, y: 2.2pt),
    table.hline(),
    table.header(
      [], table.cell(colspan: 3)[Image AUROC], table.cell(colspan: 3)[Pixel AUROC], table.cell(colspan: 3)[AU-PRO],
      [Category], [AE], [PD], [PC], [AE], [PD], [PC], [AE], [PD], [PC],
    ),
    table.hline(stroke: 0.5pt),
    [carpet], [92.2], [*98.8*], [98.4], [97.0], [98.7], [*99.0*], [87.3], [*95.5*], [94.6],
    [grid], [93.0], [93.3], [*97.7*], [92.9], [92.8], [*98.6*], [81.2], [86.0], [*93.3*],
    [leather], [84.3], [*100.0*], [*100.0*], [90.4], [99.1], [*99.3*], [66.9], [*97.7*], [97.0],
    [tile], [59.5], [94.5], [*99.0*], [74.7], [90.4], [*95.9*], [43.1], [70.0], [*81.2*],
    [wood], [95.7], [98.3], [*99.0*], [86.2], [93.5], [*95.1*], [76.6], [*89.5*], [87.6],
    table.hline(stroke: 0.3pt),
    [bottle], [95.1], [99.6], [*100.0*], [86.3], [98.1], [*98.6*], [72.8], [94.2], [*94.7*],
    [cable], [40.0], [89.7], [*99.4*], [63.9], [95.2], [*98.5*], [33.6], [87.2], [*93.5*],
    [capsule], [64.3], [87.3], [*97.2*], [95.0], [98.3], [*98.8*], [85.9], [91.0], [*92.8*],
    [hazelnut], [86.0], [81.4], [*100.0*], [95.5], [97.4], [*98.6*], [90.6], [91.9], [*94.1*],
    [metal nut], [32.6], [97.7], [*99.9*], [62.2], [97.0], [*98.6*], [33.9], [90.7], [*93.8*],
    [pill], [79.7], [88.8], [*96.2*], [96.4], [94.7], [*97.5*], [93.9], [93.0], [*94.4*],
    [screw], [68.0], [77.9], [*97.4*], [96.6], [97.3], [*99.3*], [85.5], [90.8], [*96.3*],
    [toothbrush], [92.5], [97.5], [*99.4*], [98.0], [98.5], [*98.7*], [88.0], [*90.9*], [88.7],
    [transistor], [49.5], [91.6], [*100.0*], [72.6], [*97.0*], [96.1], [52.2], [90.6], [*92.8*],
    [zipper], [97.3], [90.3], [*99.5*], [94.6], [98.1], [*98.8*], [87.2], [93.6], [*95.2*],
    table.hline(stroke: 0.5pt),
    [_mean textures_], [85.0], [97.0], [*98.8*], [88.2], [94.9], [*97.6*], [71.0], [87.8], [*90.7*],
    [_mean objects_], [70.5], [90.2], [*98.9*], [86.1], [97.2], [*98.4*], [72.4], [91.4], [*93.6*],
    [_mean (15)_], [75.3], [92.4], [*98.9*], [86.8], [96.4], [*98.1*], [71.9], [90.2], [*92.7*],
    table.hline(),
  )),
) <tab:percat>

#figure(
  placement: top,
  scope: "parent",
  image("figures/compare_median.png", width: 92%),
  caption: [Anomaly maps of the three methods on the same test images: for each category the defective image with the median PatchCore score. Green: ground-truth outline.],
) <fig:compare>

#figure(
  placement: top,
  scope: "parent",
  image("figures/compare_hardest.png", width: 92%),
  caption: [Hardest cases: for each category the defective image that PatchCore scores lowest.],
) <fig:hardest>

== Ablations
@tab:ablation changes one PatchCore setting at a time from the default (Wide-ResNet-50, layers 2+3,
10% coreset, 224 px, all training images); every row is a full 15-category run.

#figure(
  caption: [PatchCore ablations, mean over 15 categories (%). Fit time per category; inference per image.],
  text(size: 8pt, table(
    columns: (auto, 1fr, 1fr, 1fr, auto, auto),
    align: (left, center, center, center, center, center),
    stroke: none,
    inset: (x: 3pt, y: 2.5pt),
    table.hline(),
    table.header[Setting][Image \ AUROC][Pixel \ AUROC][AU-PRO][Fit \ (s)][ms / \ image],
    table.hline(stroke: 0.5pt),
    [Default], [98.9], [98.1], [92.7], [58], [14.0],
    table.hline(stroke: 0.3pt),
    [Coreset 1%], [99.0], [97.8], [91.7], [8], [4.6],
    [Coreset 25%], [99.0], [98.0], [92.5], [125], [27.2],
    [Full bank (100%)], [98.9], [97.9], [92.3], [3], [101.6],
    table.hline(stroke: 0.3pt),
    [Layer 2 only], [98.7], [97.7], [92.7], [52], [11.5],
    [Layer 3 only], [97.5], [96.8], [85.3], [5], [3.8],
    [ResNet-18], [98.0], [97.6], [91.9], [52], [10.4],
    [320 px input], [99.0], [98.1], [*94.4*], [207], [46.0],
    [No re-weighting], [98.9], [98.1], [92.7], [52], [12.6],
    table.hline(),
  )),
) <tab:ablation>

*Memory-bank size.* The coreset barely matters for accuracy. Keeping 1% of the patches leaves image
AUROC unchanged and costs one point of AU-PRO, while fitting is 7$times$ and inference 3$times$
faster. Keeping every patch gains nothing, but inference becomes 7$times$ slower
(102 ms) and needs 3.7 GB of GPU memory. Nominal patches are highly redundant, and greedy
k-center selection keeps a subset that still covers them.

*Feature layers and backbone.* Layer 2 alone matches the default on AU-PRO. Layer 3 alone loses
7.4 points of AU-PRO because its $14 times 14$ grid is too coarse to outline small defects. Adding layer 3
to layer 2 gains only 0.2 points of image AUROC. A ResNet-18 backbone costs about one point on every
metric and is only modestly faster (10.4 vs 14.0 ms per image), as both feed the same 1024-d
memory-bank search.

*Resolution.* A 320 px input gives the largest localization gain of any change (+1.7 AU-PRO, better
on 13 of 15 categories, up to +4.6 on toothbrush and +4.2 on wood), at 3.3$times$ the inference time.
Transistor is the exception ($-5.6$).

*Image-score re-weighting.* Removing the re-weighting of @roth2022patchcore changes image AUROC by
0.06 points, and the pixel metrics are identical by construction. On MVTec AD the plain maximum patch
distance is enough.

*Autoencoder loss.* Training the autoencoder with an MSE loss and squared-error maps instead of SSIM
raises image AUROC to 78.1% but lowers pixel AUROC to 82.7% and AU-PRO to 70.3%. Neither variant
comes close to the feature-based methods.

#figure(
  image("figures/fewshot.png", width: 100%),
  caption: [PatchCore with $k$ randomly chosen good training images per product (mean over 15 categories).],
) <fig:fewshot>

*How many good images are needed?* @fig:fewshot trains PatchCore on $k$ randomly chosen good images
(one subset per $k$, seed 0). One image already gives 83.0% image AUROC and ten give 93.3%, but
closing the gap to the full training set (about 240 images) takes all of them. The need varies
by product. Bottle reaches 99.5% and carpet 98.5% from a single image, while screw, which appears at
arbitrary orientations, is at 48.1% with one image, 76.8% with fifty and 97.4% with all.

== Qualitative results and failure analysis
On representative images (@fig:compare) PatchCore's maps cover the true defect closely on all six
categories, PaDiM's are similar but noisier, and the autoencoder's follow image texture. The hardest
cases (@fig:hardest) show three failure modes. First, tiny defects. A thin metal fragment on the
carpet and a flaw on the side of the screw thread are only a few pixels wide at 224 px, and the
320 px run improves on these. Second, defects at the image border. Only 10% of this tile's gray
stroke survives the 256 #sym.arrow 224 px center crop of the standard protocol. Third, _missing_
parts. When a transistor is absent, every local patch still looks like normal board, so PatchCore's position-free memory bank
has little to flag, while in this example PaDiM's per-position Gaussian responds where the
transistor should be. By defect type, the hardest for PatchCore are cracks in pills (86.8% image AUROC against
good images), glue on the grid (89.6%), and thread defects on screws (93.3%).

== Efficiency
All runs fit on the 8 GB laptop GPU. PaDiM is the cheapest (3 s to fit, 1.7 ms per image).
PatchCore's default needs about a minute per category, mostly for coreset selection, and 14 ms per
image (about 70 images per second of model time, 0.9 GB of GPU memory on average); with a 1% coreset this
drops to 8 s and 4.6 ms at the same image AUROC. PatchCore's cost depends mainly on the size of the
memory bank, not on the backbone.

= Conclusion
Trained only on defect-free images, a nearest-neighbour search over frozen ImageNet patch features
(PatchCore) detects and localizes manufacturing defects on MVTec AD far better than a
reconstruction autoencoder: 98.9% against 75.3% image AUROC, and 92.7% against 71.9% AU-PRO. The
ablations point to practical settings: a 1% memory bank for speed, a higher input resolution
when small defects matter, and on the order of tens of good images per product, more for parts that
appear in varying orientations.

The study has limits. Every number comes from one seed and one random few-shot subset. MVTec AD
images are well aligned and evenly lit. AUROC avoids choosing a decision threshold, but a real line
needs one without defective validation data: at the F1-optimal threshold, PatchCore still flags 23%
of good pills and 17% of good screws. The center crop also hides some defects: of the masks we
checked (bottle, grid, metal nut, tile), four lose more than half their area, and one grid image
labelled "glue" keeps none of it. Finally, local patch matching cannot see missing parts. Combining
it with a position-aware model such as PaDiM could catch them.

#heading(numbering: none)[Reflection]

I enjoyed learning about these different anomaly detection techniques and how each model works,
whether it rebuilds the image or compares its patches with a bank of normal ones. I also enjoyed
tuning them, changing one setting at a time and seeing how each change affected accuracy and speed.

#heading(numbering: none)[Peer feedback from the pitch sessions]
Peers asked whether the system should favour fewer false positives or fewer false negatives, and
how it would cope with parts that are not centred or evenly lit. A missed defect usually costs more
than a second look at a good part, so we added the recall-first operating point. With PatchCore's
threshold set per category to catch 95% of the defective test images, it flags 4.3% of good images
on average (19.2% of good pills), and catching every defect flags 30.1%. These thresholds are chosen
on the test set, so the numbers are optimistic. The second question remains open: MVTec AD images
are aligned and evenly lit, and testing on shifted, rotated and re-lit images is the next experiment.

#pagebreak()
