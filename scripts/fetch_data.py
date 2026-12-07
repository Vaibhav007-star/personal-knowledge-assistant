"""Download Kaggle `stanfordu/stanford-question-answering-dataset` via kagglehub."""

from __future__ import annotations

import shutil
from pathlib import Path

import kagglehub

KAGGLE_SLUG = "stanfordu/stanford-question-answering-dataset"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "squad"


def fetch_squad(force: bool = False) -> Path:
    if RAW_DIR.exists() and any(RAW_DIR.glob("*.json")) and not force:
        print(f"Dataset already present at {RAW_DIR}")
        return RAW_DIR

    cached_path = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for item in cached_path.iterdir():
        if item.is_file() and item.suffix.lower() == ".json":
            shutil.copy2(item, RAW_DIR / item.name)
    print(f"Dataset ready at {RAW_DIR}")
    return RAW_DIR


if __name__ == "__main__":
    fetch_squad()
