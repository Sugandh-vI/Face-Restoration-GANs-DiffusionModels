"""Shared helpers: device selection, seeding, tensor<->PIL, checkpointing,
CSV logging, grid saving and small deterministic utilities.

Nothing here imports the heavy model/metric modules, so it is safe to use from
everywhere (data prep, training, tests).
"""
from __future__ import annotations

import csv
import hashlib
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image


# --------------------------------------------------------------------------- #
# Device                                                                       #
# --------------------------------------------------------------------------- #
def get_device(device_order):
    """Return the first available device from `device_order` (list of strings).

    Order is normally ['mps', 'cpu'] so Apple-Silicon Metal is preferred and we
    fall back to CPU. 'cuda' is accepted too for convenience.
    """
    for name in device_order:
        if name == "cpu":
            return torch.device("cpu")
        if name == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if name == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device):
    """Block until the device has finished its queued work (for accurate timing)."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Deterministic seeds                                                           #
# --------------------------------------------------------------------------- #
def derive_seed(*parts):
    """Stable, salted, non-cryptographic seed from arbitrary parts.

    We deliberately avoid Python's builtin ``hash`` (which is salted per
    process) so the same (base, epoch, index) or (base, filename) always yields
    the same seed, on every machine.
    """
    blob = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(blob).digest()
    return int.from_bytes(digest[:4], "big")  # uint32


def _seed_worker(worker_id: int, seed: int):
    """Top-level so ``partial`` can be pickled by macOS spawn workers."""
    base = (seed + worker_id * 1013904223) & 0xFFFFFFFF
    np.random.seed(base)
    random.seed(base)
    torch.manual_seed(base)


def make_worker_init_fn(seed: int):
    """Return a picklable DataLoader worker initializer.

    Per-sample damage seeding in ``FaceDataset`` is the primary determinism
    mechanism; this only seeds any other random operations in each worker.
    """
    return partial(_seed_worker, seed=int(seed))


# --------------------------------------------------------------------------- #
# Tensor <-> PIL                                                                #
# --------------------------------------------------------------------------- #
def tensor_from_pil(pil: Image.Image) -> torch.Tensor:
    """PIL RGB -> torch tensor in [-1, 1], using exact 8-bit levels."""
    a = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).contiguous() * 2.0 - 1.0


def pil_from_tensor(t: torch.Tensor) -> Image.Image:
    """torch tensor in [-1, 1] -> PIL RGB (uint8), with explicit rounding."""
    a = ((t.detach().cpu().clamp(-1.0, 1.0) + 1.0) / 2.0)
    a = a.permute(1, 2, 0).contiguous().numpy()
    a = np.rint(a * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(a, mode="RGB")


def processed_image_name(name: str) -> str:
    """Map a CelebA source filename (usually .jpg) to its processed PNG name."""
    return str(Path(name).with_suffix(".png"))


def quantize_8bit(t: torch.Tensor) -> torch.Tensor:
    """Round to 8-bit levels while staying in [-1, 1].

    Applied to every degrade() output so that on-the-fly training damage matches
    the saved val/test PNGs (which are 8-bit by construction).
    """
    t = t.clamp(-1.0, 1.0)
    return torch.round((t + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0


def to_01(t: torch.Tensor) -> torch.Tensor:
    """Map [-1, 1] -> [0, 1] for metric computation."""
    return (t.clamp(-1.0, 1.0) + 1.0) / 2.0


def tensor_to_numpy01(t: torch.Tensor) -> np.ndarray:
    """tensor [-1,1] (3,H,W) -> numpy [0,1] (H,W,3) float64. CPU, contiguous."""
    a = (t.detach().cpu().clamp(-1.0, 1.0) + 1.0) / 2.0
    return a.permute(1, 2, 0).contiguous().numpy().astype(np.float64)


def numpy01_to_tensor(a: np.ndarray) -> torch.Tensor:
    """numpy [0,1] (H,W,3) -> tensor [-1,1] (3,H,W)."""
    a = np.ascontiguousarray(a)
    t = torch.from_numpy(a).permute(2, 0, 1).float()
    return t * 2.0 - 1.0


# --------------------------------------------------------------------------- #
# Files                                                                         #
# --------------------------------------------------------------------------- #
def read_names(path: Path):
    """Read a split file: one filename per line, ignore blanks/comments."""
    names = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # allow either bare filenames or "filename split" pairs
            names.append(line.split()[0])
    return names


def write_names(path: Path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(names) + "\n")


def write_csv(path: Path, header, rows):
    """Append-or-create a CSV. `rows` is a list of value lists (matching header)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        for row in rows:
            writer.writerow(row)


def save_grid(path: Path, tensors, nrow, value_range=(-1.0, 1.0)):
    """Save a grid of [-1,1] image tensors (list or tensor) to `path`."""
    from torchvision.utils import make_grid, save_image

    if isinstance(tensors, list):
        tensors = torch.stack(tensors, dim=0)
    grid = make_grid(tensors, nrow=nrow, normalize=True,
                     value_range=value_range, padding=2, pad_value=0.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_image(grid, path)


def ensure_dir(path: str | Path):
    Path(path).mkdir(parents=True, exist_ok=True)


def load_config(path: str | Path) -> dict:
    import yaml

    with open(path, "r") as f:
        return yaml.safe_load(f)
