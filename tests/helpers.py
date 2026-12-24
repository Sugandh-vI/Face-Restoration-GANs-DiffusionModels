"""Shared helpers for the test suite.

Builds a small *fake* CelebA-like dataset on disk (random images + a partition
file), runs the real prepare_data pipeline on it, and returns an overridden
config pointing at the temp directories. This lets the data/degrade tests run
fully offline and deterministically.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.prepare_data import prepare  # noqa: E402
from src.utils import load_config  # noqa: E402

SPLIT_TO_OFFICIAL = {"train": 0, "val": 1, "test": 2}


def make_fake_dataset(tmp_path, counts=None, seed=0):
    counts = counts or {"train": 30, "val": 10, "test": 10}
    data_root = tmp_path / "data"
    img_dir = data_root / "img_align_celeba"
    img_dir.mkdir(parents=True)

    partition = data_root / "list_eval_partition.txt"
    lines = []
    used = 0
    for split, n in counts.items():
        for _ in range(n):
            used += 1
            fn = f"{used:06d}.jpg"
            arr = np.random.RandomState(used).randint(0, 256, (218, 178, 3), dtype=np.uint8)
            Image.fromarray(arr).save(img_dir / fn)
            lines.append(f"{fn} {SPLIT_TO_OFFICIAL[split]}")
    partition.write_text("\n".join(lines) + "\n")

    processed = tmp_path / "processed"
    cfg = load_config(REPO_ROOT / "config.yaml")
    cfg["data"]["root"] = str(data_root)
    cfg["data"]["partition_file"] = str(partition)
    cfg["data"]["processed_dir"] = str(processed)
    cfg["paths"]["checkpoints"] = str(tmp_path / "checkpoints")
    cfg["paths"]["outputs"] = str(tmp_path / "outputs")
    cfg["training"]["num_workers"] = 0

    prepare(cfg, data_root, processed, split_sizes=counts)
    return cfg, data_root, processed
