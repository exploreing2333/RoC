"""Shared location for Parquet-to-Arrow conversion caches."""

import os
import sys
from pathlib import Path


DATASET_CACHE = Path(
    os.environ.get(
        "HF_DATASETS_CACHE", str(Path.home() / ".cache/huggingface/datasets")
    )
)


def configure_dataset_cache() -> Path:
    DATASET_CACHE.mkdir(parents=True, exist_ok=True)
    downloads = DATASET_CACHE / "downloads"
    extracted = downloads / "extracted"
    os.environ["HF_DATASETS_CACHE"] = str(DATASET_CACHE)
    os.environ["HF_DATASETS_DOWNLOADED_DATASETS_PATH"] = str(downloads)
    os.environ["HF_DATASETS_EXTRACTED_DATASETS_PATH"] = str(extracted)
    # datasets reads these settings at import time. Runtime configuration can
    # happen after that import, so changing the environment alone is too late.
    config = sys.modules.get("datasets.config")
    if config is not None:
        config.HF_DATASETS_CACHE = DATASET_CACHE
        config.DOWNLOADED_DATASETS_PATH = downloads
        config.EXTRACTED_DATASETS_PATH = extracted
    return DATASET_CACHE
