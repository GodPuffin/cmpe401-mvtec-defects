"""Download MVTec AD (CC BY-NC-SA 4.0) to datasets/mvtec_ad/ or $MVTEC_ROOT and check image counts.

    uv run scripts/prepare_data.py
    uv run scripts/prepare_data.py --categories bottle screw
    uv run scripts/prepare_data.py --check
"""

from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

from tqdm import tqdm

from defectad.data import CATEGORIES, EXPECTED_COUNTS, URLS, count_images
from defectad.paths import DATA_ROOT


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.rename(dest)


def check(root: Path, category: str) -> bool:
    found = count_images(root, category)
    expected = EXPECTED_COUNTS[category]
    ok = found == expected
    status = "ok" if ok else f"MISMATCH (expected {expected})"
    print(f"{category:>11}: train {found[0]:>3}  test good {found[1]:>3}  test defective {found[2]:>3}  {status}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", nargs="+", default=CATEGORIES, choices=CATEGORIES)
    parser.add_argument("--root", type=Path, default=DATA_ROOT, help=f"default: {DATA_ROOT}")
    parser.add_argument("--keep-archives", action="store_true", help="keep the .tar.xz files after extracting")
    parser.add_argument("--check", action="store_true", help="only verify image counts, download nothing")
    args = parser.parse_args()

    root: Path = args.root
    root.mkdir(parents=True, exist_ok=True)
    all_ok = True
    for category in args.categories:
        if not args.check and count_images(root, category) != EXPECTED_COUNTS[category]:
            archive = root / "_downloads" / f"{category}.tar.xz"
            archive.parent.mkdir(exist_ok=True)
            if not archive.exists():
                download(URLS[category], archive)
            print(f"extracting {archive.name} ...")
            with tarfile.open(archive, "r:xz") as tar:
                tar.extractall(root, filter="data")
            if not args.keep_archives:
                archive.unlink()
        all_ok &= check(root, category)

    downloads = root / "_downloads"
    if downloads.exists() and not any(downloads.iterdir()):
        downloads.rmdir()
    print(f"\ndataset root: {root}")
    if not all_ok:
        raise SystemExit("some categories do not match the expected image counts")


if __name__ == "__main__":
    main()
