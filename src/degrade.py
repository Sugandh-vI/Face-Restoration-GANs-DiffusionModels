"""The single damage (degradation) function used by every split and by the app.

Input and output are 64x64 RGB torch tensors in [-1, 1]. The function is fully
deterministic given the provided numpy ``rng``: it draws every random decision
from that rng only, so:
  * training damage varies across epochs (we seed the rng from (42, epoch, idx)),
  * val/test damage is reproducible (we seed the rng from (42, filename)).

Steps are applied in this order (each independently with its own probability):
    Gaussian blur  ->  downscale/upscale  ->  Gaussian noise  ->  JPEG.
If none of the steps is selected, the downscale step is forced on.

Why numpy/PIL (not torchvision) for the heavy lifting?
    torchvision's float convolutions are not bit-reproducible across separate
    process/runs on CPU, which would break the "val/test damage is reproducible"
    requirement. scipy.ndimage (gaussian_filter / zoom) and PIL are deterministic,
    so the same seed always yields the identical damaged image.

The final output is always rounded to 8-bit levels so that on-the-fly training
inputs match the saved val/test PNGs.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, zoom

from src.utils import numpy01_to_tensor, quantize_8bit, tensor_to_numpy01


def degrade(img: torch.Tensor, rng: np.random.Generator, cfg: dict) -> torch.Tensor:
    """Degrade a single 64x64 RGB image tensor in [-1, 1].

    Args:
        img: (3, H, W) tensor in [-1, 1].
        rng: a numpy Generator; ALL randomness is drawn from it (never global state).
        cfg: the `damage` section of config.yaml.
    Returns:
        (3, H, W) tensor in [-1, 1], rounded to 8-bit levels.
    """
    p = cfg["probabilities"]

    # Independent Bernoulli choices for each degradation.
    do_blur = rng.random() < p["blur"]
    do_down = rng.random() < p["downscale"]
    do_noise = rng.random() < p["noise"]
    do_jpeg = rng.random() < p["jpeg"]

    # Fallback: if nothing was selected, apply the downscale step.
    if not (do_blur or do_down or do_noise or do_jpeg):
        do_down = True

    # Work in [0, 1] float64 space for deterministic numpy ops.
    x = tensor_to_numpy01(img)

    if do_blur:
        sigma = float(rng.uniform(*cfg["blur_sigma"]))
        # Blur spatial dims only; sigma=0 on the channel axis leaves colours intact.
        x = gaussian_filter(x, sigma=(sigma, sigma, 0))
        x = np.clip(x, 0.0, 1.0)

    if do_down:
        factor = float(rng.uniform(*cfg["downscale_factor"]))
        h, w = x.shape[:2]
        small = max(1, int(round(min(h, w) / factor)))
        order = 3 if cfg.get("interpolation", "bicubic") == "bicubic" else 1
        # Downscale then upscale back to the original size.
        x_down = zoom(x, (small / h, small / w, 1.0), order=order)
        x = zoom(x_down, (h / small, w / small, 1.0), order=order)
        x = np.clip(x, 0.0, 1.0)

    if do_noise:
        std = float(rng.uniform(*cfg["noise_std"]))  # on the 0-255 scale
        noise = rng.normal(0.0, std / 255.0, size=x.shape)
        x = np.clip(x + noise, 0.0, 1.0)

    if do_jpeg:
        # numpy's high endpoint is exclusive; include both 60 and 95.
        quality = int(rng.integers(cfg["jpeg_quality"][0], cfg["jpeg_quality"][1] + 1))
        pil = Image.fromarray(
            np.rint(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)
        )
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        x = np.asarray(Image.open(buf).convert("RGB")).astype(np.float64) / 255.0

    out = numpy01_to_tensor(x)
    return quantize_8bit(out)
