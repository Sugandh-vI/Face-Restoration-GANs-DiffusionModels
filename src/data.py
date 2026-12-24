"""Datasets and data loaders.

Key properties required by the task:
  * macOS spawn-safe: datasets are picklable (they store only paths/strings), and
    there is a __main__ guard in every entry script.
  * Training damage is seeded from (base, epoch, index) - NOT from worker state -
    so it (a) differs across epochs, (b) does not depend on num_workers, (c) works
    with num_workers=0, and (d) is correct after --resume (the epoch is explicit).
  * Val/test damage is precomputed once (see prepare_data) and loaded from disk,
    guaranteeing reproducibility.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler

from src.degrade import degrade
from src.utils import (
    derive_seed,
    make_worker_init_fn,
    processed_image_name,
    read_names,
    tensor_from_pil,
)


class FaceDataset(Dataset):
    """Returns (damaged, clean) pairs in [-1, 1].

    mode='train': load clean, optionally flip, then damage ON THE FLY.
    mode='eval' : load the precomputed (reproducible) damaged + clean from disk.
    overfit/fixed_damage: freeze the damage and disable flipping so the model can
    be shown the exact same 16 pairs every epoch (memorisation check).
    """

    def __init__(self, split, config, mode="train", overfit=None, fixed_damage=False):
        self.split = split
        self.config = config
        self.mode = mode
        self.overfit = overfit
        self.fixed_damage = fixed_damage
        self.epoch = 0

        processed = Path(config["data"]["processed_dir"])
        name_file = processed / f"{split}.txt"
        if not name_file.exists():
            raise FileNotFoundError(
                f"Missing split file {name_file}. Run `python -m src.prepare_data` "
                f"(or the smoke test) to create the processed dataset."
            )
        names = read_names(name_file)
        if overfit is not None:
            names = names[: overfit]
        self.names = names

        self.clean_dir = processed / split / "clean"
        if not self.clean_dir.exists():
            raise FileNotFoundError(f"Missing clean images at {self.clean_dir}.")
        self.damaged_dir = processed / split / "damaged"

        self.flip_prob = float(config["training"].get("flip_prob", 0.5))
        self.damage_seed = int(config["damage"]["seed"])
        self.damage_cfg = config["damage"]

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        image_name = processed_image_name(name)
        clean = tensor_from_pil(Image.open(self.clean_dir / image_name))

        if self.mode == "train":
            if self.fixed_damage:
                # Overfit: no epoch variation, no flip - identical every epoch.
                rng = np.random.default_rng(derive_seed(self.damage_seed, 0, idx))
                flip = False
            else:
                # Real training: seed from (base, epoch, index). Deterministic and
                # independent of how the samples are shuffled or which worker runs.
                rng = np.random.default_rng(
                    derive_seed(self.damage_seed, self.epoch, idx)
                )
                flip = rng.random() < self.flip_prob
            if flip:
                clean = torch.flip(clean, dims=[2])  # horizontal flip on width
            damaged = degrade(clean, rng, self.damage_cfg)
            return damaged, clean

        # eval mode: damaged was precomputed reproducibly during prepare_data.
        if not self.damaged_dir.exists():
            raise FileNotFoundError(
                f"Missing damaged images at {self.damaged_dir}. Val/test damage "
                f"must be prepared with `python -m src.prepare_data`."
            )
        damaged = tensor_from_pil(Image.open(self.damaged_dir / image_name))
        return damaged, clean


def get_loader(
    split,
    config,
    mode="train",
    epoch=0,
    batch_size=None,
    num_workers=None,
    overfit=None,
    shuffle=True,
):
    """Build a DataLoader for one split."""
    ds = FaceDataset(
        split, config, mode=mode, overfit=overfit, fixed_damage=(overfit is not None)
    )
    ds.set_epoch(epoch)

    if batch_size is None:
        batch_size = int(config["training"]["batch_size"])
    if num_workers is None:
        num_workers = int(config["training"]["num_workers"])

    sampler = None
    loader_shuffle = shuffle
    if mode == "train" and ds.overfit is not None:
        # Overfit means the exact same ordered pairs every epoch, not just the
        # same set with a different shuffle.
        loader_shuffle = False
    if mode == "train" and overfit is None and shuffle:
        # Seed the shuffle per epoch so resume reproduces the same order.
        g = torch.Generator()
        g.manual_seed(int(config["training"]["seed"]) + epoch)
        sampler = RandomSampler(ds, generator=g)
        loader_shuffle = False

    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=loader_shuffle,
        sampler=sampler,
        num_workers=num_workers,
        worker_init_fn=make_worker_init_fn(int(config["training"]["seed"])),
        # Keep every overfit pair; only the full training split may drop a batch.
        drop_last=(mode == "train" and overfit is None),
        pin_memory=False,
    )
