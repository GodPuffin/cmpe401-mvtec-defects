"""MVTec AD categories, download links and dataset.

Images are resized to `image_size` and center-cropped to `crop_size` (256 to 224, as in the
PatchCore and PaDiM papers). Masks get the same resize (nearest) and crop, so every metric is
computed at the crop resolution.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
TEXTURES = {"carpet", "grid", "leather", "tile", "wood"}

# Official archives (https://www.mvtec.com/company/research/datasets/mvtec-ad), CC BY-NC-SA 4.0.
URLS = {
    "bottle": "https://www.mydrive.ch/shares/163640/9a565b9a02f45cd135e46b1c36e01ec5/download/420937370-1629958698/bottle.tar.xz",
    "cable": "https://www.mydrive.ch/shares/163641/97fd0295152453e533cfb3db1d253a35/download/420937413-1629958794/cable.tar.xz",
    "capsule": "https://www.mydrive.ch/shares/163642/236d4304eaf9526b350b18807789ce86/download/420937454-1629958872/capsule.tar.xz",
    "carpet": "https://www.mydrive.ch/shares/163643/70e8bebbe9f2d2c55043311a4e67eb1d/download/420937484-1629959013/carpet.tar.xz",
    "grid": "https://www.mydrive.ch/shares/163644/8c7fc7cba43ef5275c87ca750a6d0004/download/420937487-1629959044/grid.tar.xz",
    "hazelnut": "https://www.mydrive.ch/shares/163645/8346f81c9e093d2ebbb3a73f98372217/download/420937545-1629959162/hazelnut.tar.xz",
    "leather": "https://www.mydrive.ch/shares/163646/7e0627b5718d2902bb85d24cff7a51ce/download/420937607-1629959262/leather.tar.xz",
    "metal_nut": "https://www.mydrive.ch/shares/163647/6d5a833cdee9035a45d5ce0921ecd24d/download/420937637-1629959294/metal_nut.tar.xz",
    "pill": "https://www.mydrive.ch/shares/163648/f8c4ca0d325888f2ba128a9ed44708f5/download/420938129-1629960351/pill.tar.xz",
    "screw": "https://www.mydrive.ch/shares/163649/cfd394b4e3a49013745fab9e2084988a/download/420938130-1629960389/screw.tar.xz",
    "tile": "https://www.mydrive.ch/shares/163650/55ad2038770deff6fe6771bd784af8cc/download/420938133-1629960456/tile.tar.xz",
    "toothbrush": "https://www.mydrive.ch/shares/163651/f03d8421ec64b3e3bfa4a2ba2fbafb4f/download/420938134-1629960477/toothbrush.tar.xz",
    "transistor": "https://www.mydrive.ch/shares/163652/619a88c3d5f3f57b46b00f44f04ad6e6/download/420938166-1629960554/transistor.tar.xz",
    "wood": "https://www.mydrive.ch/shares/163653/937e0d65bc9c4497d253cb7313868a60/download/420938383-1629960649/wood.tar.xz",
    "zipper": "https://www.mydrive.ch/shares/163654/7f6e6aefbf00a9e8a09cc0bbac236eb0/download/420938385-1629960680/zipper.tar.xz",
}

# (train good, test good, test defective) image counts per category.
EXPECTED_COUNTS = {
    "bottle": (209, 20, 63), "cable": (224, 58, 92), "capsule": (219, 23, 109),
    "carpet": (280, 28, 89), "grid": (264, 21, 57), "hazelnut": (391, 40, 70),
    "leather": (245, 32, 92), "metal_nut": (220, 22, 93), "pill": (267, 26, 141),
    "screw": (320, 41, 119), "tile": (230, 33, 84), "toothbrush": (60, 12, 30),
    "transistor": (213, 60, 40), "wood": (247, 19, 60), "zipper": (240, 32, 119),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def count_images(root: Path, category: str) -> tuple[int, int, int]:
    """(train good, test good, test defective) image counts on disk."""
    cat = Path(root) / category
    train = len(list((cat / "train" / "good").glob("*.png")))
    test_good = len(list((cat / "test" / "good").glob("*.png")))
    test_bad = sum(
        len(list(d.glob("*.png"))) for d in (cat / "test").glob("*") if d.is_dir() and d.name != "good"
    )
    return train, test_good, test_bad


class MVTecAD(Dataset):
    """One category and split. Items are dicts with image (3,H,W), mask (1,H,W), label (1 = defective),
    defect_type and path. normalize="imagenet" applies ImageNet mean and std; "none" keeps pixels
    in [0, 1] for the autoencoder.
    """

    def __init__(
        self,
        root: str | Path,
        category: str,
        split: str = "train",
        image_size: int = 256,
        crop_size: int = 224,
        normalize: str = "imagenet",
        num_samples: int | None = None,
        seed: int = 0,
    ) -> None:
        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r}; choose from {CATEGORIES}")
        if split not in ("train", "test"):
            raise ValueError("split must be 'train' or 'test'")
        self.root = Path(root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.crop_size = crop_size
        self.normalize = normalize

        split_dir = self.root / category / split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"{split_dir} not found. Run `uv run scripts/prepare_data.py --categories {category}` "
                "or set MVTEC_ROOT."
            )
        self.samples: list[tuple[Path, Path | None, int, str]] = []
        for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for img in sorted(defect_dir.glob("*.png")):
                if defect == "good":
                    self.samples.append((img, None, 0, defect))
                else:
                    mask = self.root / category / "ground_truth" / defect / f"{img.stem}_mask.png"
                    self.samples.append((img, mask, 1, defect))

        if num_samples is not None and num_samples < len(self.samples):
            rng = random.Random(seed)
            self.samples = sorted(rng.sample(self.samples, num_samples))

    def __len__(self) -> int:
        return len(self.samples)

    def _prep(self, img: Image.Image, interpolation: InterpolationMode) -> Image.Image:
        img = TF.resize(img, [self.image_size, self.image_size], interpolation=interpolation)
        return TF.center_crop(img, [self.crop_size, self.crop_size])

    def __getitem__(self, idx: int) -> dict:
        img_path, mask_path, label, defect = self.samples[idx]
        img = self._prep(Image.open(img_path).convert("RGB"), InterpolationMode.BILINEAR)
        image = TF.to_tensor(img)
        if self.normalize == "imagenet":
            image = TF.normalize(image, IMAGENET_MEAN, IMAGENET_STD)

        if mask_path is not None:
            mask = self._prep(Image.open(mask_path).convert("L"), InterpolationMode.NEAREST)
            mask = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))[None]
        else:
            mask = torch.zeros(1, self.crop_size, self.crop_size)

        return {"image": image, "mask": mask, "label": label, "defect_type": defect, "path": str(img_path)}


def denormalize(image: torch.Tensor, normalize: str = "imagenet") -> np.ndarray:
    """(3,H,W) tensor to an (H,W,3) array in [0, 1] for plotting."""
    x = image.detach().cpu().float()
    if normalize == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
        std = torch.tensor(IMAGENET_STD)[:, None, None]
        x = x * std + mean
    return x.clamp(0, 1).permute(1, 2, 0).numpy()
