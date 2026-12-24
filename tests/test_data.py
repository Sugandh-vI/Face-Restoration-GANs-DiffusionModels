"""Tests for data sampling, partitioning, and damage reproducibility."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.data import FaceDataset, get_loader, read_names
from src.degrade import degrade
from src.prepare_data import load_partition
from src.utils import derive_seed, processed_image_name, tensor_from_pil

from helpers import make_fake_dataset


def test_split_sizes_and_official_partitions(tmp_path):
    cfg, _, processed = make_fake_dataset(
        tmp_path, {"train": 30, "val": 10, "test": 10}
    )
    part = load_partition(Path(cfg["data"]["partition_file"]))
    for split, n in {"train": 30, "val": 10, "test": 10}.items():
        names = read_names(processed / f"{split}.txt")
        assert len(names) == n, f"{split} had {len(names)} not {n}"
        official = {"train": 0, "val": 1, "test": 2}[split]
        assert all(part[nm] == official for nm in names)

    for split in ["train", "val", "test"]:
        assert (processed / split / "clean").is_dir()
    for split in ["val", "test"]:
        assert (processed / split / "damaged").is_dir()


def test_val_test_damage_reproducible(tmp_path):
    cfg, _, processed = make_fake_dataset(tmp_path, {"train": 5, "val": 5, "test": 5})
    name = read_names(processed / "val.txt")[0]
    image_name = processed_image_name(name)
    clean_pil = Image.open(processed / "val" / "clean" / image_name)
    assert clean_pil.format == "PNG"
    clean = tensor_from_pil(clean_pil)
    rng = np.random.default_rng(derive_seed(int(cfg["damage"]["seed"]), name))
    recomputed = degrade(clean, rng, cfg["damage"])
    saved = tensor_from_pil(Image.open(processed / "val" / "damaged" / image_name))
    assert torch.allclose(recomputed, saved, atol=1e-6)


def test_training_damage_varies_across_epochs(tmp_path):
    cfg, _, _ = make_fake_dataset(tmp_path, {"train": 8, "val": 4, "test": 4})
    ds = FaceDataset("train", cfg, mode="train")
    ds.set_epoch(0)
    a0 = ds[2][0]
    ds.set_epoch(3)
    a3 = ds[2][0]  # same index, different epoch -> different damage seed
    assert not torch.allclose(a0, a3), "training damage did not vary across epochs"
    # same epoch/index is deterministic (worker-independent)
    ds.set_epoch(0)
    a0b = ds[2][0]
    assert torch.allclose(a0, a0b)


def test_training_damage_independent_of_num_workers(tmp_path):
    """The same epoch/index produces identical batches with 0 or 2 workers."""
    cfg, _, _ = make_fake_dataset(tmp_path, {"train": 8, "val": 4, "test": 4})

    def collect(num_workers):
        loader = get_loader(
            "train", cfg, mode="train", epoch=4, batch_size=2,
            num_workers=num_workers, shuffle=False,
        )
        damaged, clean = [], []
        for d, c in loader:
            damaged.append(d)
            clean.append(c)
        return torch.cat(damaged), torch.cat(clean)

    expected_d, expected_c = collect(0)
    actual_d, actual_c = collect(2)
    assert torch.allclose(expected_d, actual_d, atol=1e-6)
    assert torch.allclose(expected_c, actual_c, atol=1e-6)

    # A fresh dataset at the same epoch simulates the deterministic damage
    # after a resume; a different epoch must produce a different damage draw.
    resumed = FaceDataset("train", cfg, mode="train")
    resumed.set_epoch(4)
    original = FaceDataset("train", cfg, mode="train")
    original.set_epoch(4)
    assert torch.allclose(resumed[3][0], original[3][0])
    resumed.set_epoch(5)
    assert not torch.allclose(resumed[3][0], original[3][0])


def test_overfit_fixed_damage_and_no_flip(tmp_path):
    cfg, _, _ = make_fake_dataset(tmp_path, {"train": 16, "val": 4, "test": 4})
    ds = FaceDataset("train", cfg, mode="train", overfit=16, fixed_damage=True)
    ds.set_epoch(0)
    x0 = ds[3][0]
    ds.set_epoch(7)
    x7 = ds[3][0]  # fixed damage: epoch is ignored, so identical
    assert torch.allclose(x0, x7)
