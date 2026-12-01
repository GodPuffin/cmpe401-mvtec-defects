"""Repository paths. Set MVTEC_ROOT to keep the dataset elsewhere."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("MVTEC_ROOT", REPO_ROOT / "datasets" / "mvtec_ad"))
RESULTS_DIR = REPO_ROOT / "results"
