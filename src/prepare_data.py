"""Prepare the processed dataset from raw CelebA-aligned-cropped images.

Steps (run once, on the owner's laptop which has the data):
  1. Find the image folder (detect the nested img_align_celeba/img_align_celeba/).
  2. Read list_eval_partition.txt (filename<space>split, 0 train/1 val/2 test).
  3. Sample, WITHOUT replacement, with seed 42:
        30,000 train, 5,000 val, 5,000 test - each only from its official split.
  4. Save the chosen filenames to data/processed/{train,val,test}.txt.
  5. Center-crop each to 178x178, resize to 64x64 (bicubic, antialiased),
     save as PNG in data/processed/<split>/clean/.
  6. For val and test ONLY, damage once with a per-image seed derived from
     (42, filename) and save to data/processed/<split>/damaged/.
     (Training damages on the fly, so train has no saved damaged split.)

Run with:  python -m src.prepare_data
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.degrade import degrade
from src.utils import (
    derive_seed,
    load_config,
    pil_from_tensor,
    processed_image_name,
    tensor_from_pil,
    write_names,
)


SPLIT_TO_OFFICIAL = {"train": 0, "val": 1, "test": 2}


def find_image_dir(data_root: Path, img_dir: str) -> Path:
    """Locate the CelebA image directory, detecting the nested layout."""
    direct = data_root / img_dir
    nested = data_root / img_dir / img_dir
    if direct.is_dir() and (direct / "000001.jpg").exists():
        return direct
    if nested.is_dir() and (nested / "000001.jpg").exists():
        return nested
    # Fall back to whichever exists; the clearer error is raised by the caller.
    if direct.is_dir():
        return direct
    if nested.is_dir():
        return nested
    raise FileNotFoundError(
        f"Could not find CelebA images under {direct} or {nested}. "
        f"Make sure the dataset is unzipped (nested folders are auto-detected)."
    )


def load_partition(path: Path) -> dict:
    """filename -> official split (0/1/2)."""
    part = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            fn, sp = line.split()
            part[fn] = int(sp)
    if not part:
        raise ValueError(f"Partition file {path} is empty.")
    return part


def sample_splits(partition: dict, sizes: dict, seed: int) -> dict:
    """Sample filenames per split, only from the official split, without replacement."""
    rnd = random.Random(seed)
    out = {}
    for split, size in sizes.items():
        official = [fn for fn, sp in partition.items() if sp == SPLIT_TO_OFFICIAL[split]]
        if len(official) < size:
            raise ValueError(
                f"Not enough '{split}' images: need {size}, have {len(official)} "
                f"(official split {SPLIT_TO_OFFICIAL[split]})."
            )
        out[split] = rnd.sample(official, size)
    return out


def prepare_image(src: Path, crop_size: int, image_size: int) -> Image.Image:
    """Center-crop to a square of `crop_size`, then bicubic+antialiased resize."""
    img = Image.open(src).convert("RGB")
    w, h = img.size
    side = min(w, h, crop_size)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    # reducing_gap triggers antialiasing on downscale in modern Pillow.
    img = img.resize((image_size, image_size), Image.Resampling.BICUBIC, reducing_gap=3)
    return img


def prepare(
    config: dict,
    data_root: Path,
    processed_root: Path,
    split_sizes: dict | None = None,
    img_dir: str | None = None,
):
    """Run the full preparation. `data_root`/`processed_root` can be overridden
    (the smoke test points them at a temp directory)."""
    data_cfg = config["data"]
    data_root = Path(data_root)
    processed_root = Path(processed_root)
    img_dir = img_dir or data_cfg["img_dir"]
    partition_path = Path(data_cfg["partition_file"])
    crop_size = int(data_cfg["crop_size"])
    image_size = int(data_cfg["image_size"])
    seed = int(data_cfg["seed"])

    if not partition_path.exists():
        raise FileNotFoundError(
            f"Missing partition file {partition_path}. "
            f"CelebA's list_eval_partition.txt must be present."
        )

    img_dir_path = find_image_dir(data_root, img_dir)
    partition = load_partition(partition_path)
    sizes = split_sizes or dict(data_cfg["splits"])
    splits = sample_splits(partition, sizes, seed)

    damage_cfg = config["damage"]
    damage_base = int(damage_cfg["seed"])

    for split, names in splits.items():
        print(f"[prepare] {split}: {len(names)} images")
        write_names(processed_root / f"{split}.txt", names)
        clean_dir = processed_root / split / "clean"
        damaged_dir = processed_root / split / "damaged"
        clean_dir.mkdir(parents=True, exist_ok=True)
        if split in ("val", "test"):
            damaged_dir.mkdir(parents=True, exist_ok=True)

        for name in names:
            src = img_dir_path / name
            if not src.exists():
                raise FileNotFoundError(
                    f"Missing source image {src}. Check the image directory / layout."
                )
            clean_pil = prepare_image(src, crop_size, image_size)
            clean_tensor = tensor_from_pil(clean_pil)  # [-1, 1]
            # Keep the original filename in the split manifest, but store the
            # processed images as actual PNGs with a .png suffix.
            output_name = processed_image_name(name)
            clean_pil.save(clean_dir / output_name, format="PNG")

            if split in ("val", "test"):
                # Reproducible, per-image damage: seed from (base, filename).
                rng = np.random.default_rng(derive_seed(damage_base, name))
                damaged = degrade(clean_tensor, rng, damage_cfg)
                pil_from_tensor(damaged).save(damaged_dir / output_name, format="PNG")

    print(f"[prepare] done -> {processed_root}")


def main():
    # Allow `python -m src.prepare_data` to be run from the repo root.
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    config = load_config(repo_root / "config.yaml")
    data_root = Path(config["data"]["root"])
    processed_root = Path(config["data"]["processed_dir"])
    prepare(config, data_root, processed_root)


if __name__ == "__main__":
    main()
