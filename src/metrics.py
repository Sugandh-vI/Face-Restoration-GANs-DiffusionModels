"""Evaluation metrics.

PSNR and SSIM are implemented here from scratch (no pretrained models). LPIPS is
the ONLY allowed pretrained model and is used for evaluation only.

Per the task:
  * Metrics are computed on 8-bit-quantised outputs, then averaged over images.
  * SSIM uses an 11x11 Gaussian window with sigma 1.5. We implement it with
    scipy.ndimage.gaussian_filter, which is exactly what scikit-image's
    gaussian-weighted SSIM uses internally, so the two agree to numerical precision
    (validated in tests/ against scikit-image).
  * LPIPS takes inputs in [-1, 1].
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

try:
    from scipy.ndimage import gaussian_filter
except Exception:  # pragma: no cover - scipy is a hard runtime dep for SSIM
    gaussian_filter = None


# --------------------------------------------------------------------------- #
# PSNR / SSIM (per image, in [0, 1] space)                                      #
# --------------------------------------------------------------------------- #
def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Peak Signal-to-Noise Ratio per image. Returns a (B,) tensor (dB).

    Computed in [0, 1] (data range = 1). A perfect match yields +inf.
    """
    p = (pred.clamp(-1.0, 1.0) + 1.0) / 2.0
    t = (target.clamp(-1.0, 1.0) + 1.0) / 2.0
    mse = ((p - t) ** 2).mean(dim=[1, 2, 3])
    psnr_vals = torch.where(
        mse > 0,
        10.0 * torch.log10(1.0 / (mse + 1e-12)),
        torch.full_like(mse, float("inf")),
    )
    return psnr_vals


def ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    sigma: float = 1.5,
    data_range: float = 1.0,
    win_size: int = 11,
):
    """Structural Similarity per image, averaged over channels. Returns (B,).

    This mirrors scikit-image's default gaussian-weighted SSIM reference:
    an 11-tap Gaussian (sigma=1.5, truncate=3.5), sample covariance, and
    exclusion of the five-pixel filter-radius border from the final mean.
    """
    if gaussian_filter is None:
        raise RuntimeError("scipy is required for the SSIM metric but could not be imported.")
    p = (pred.clamp(-1.0, 1.0) + 1.0) / 2.0
    t = (target.clamp(-1.0, 1.0) + 1.0) / 2.0
    p = p.cpu().numpy().astype(np.float64)
    t = t.cpu().numpy().astype(np.float64)

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    # scikit-image uses sample covariance for its default SSIM.
    npixels = win_size**2
    cov_norm = npixels / (npixels - 1)
    pad = (win_size - 1) // 2
    filter_args = {"sigma": sigma, "truncate": 3.5, "mode": "reflect"}

    out = []
    for i in range(p.shape[0]):
        channels = []
        for c in range(p.shape[1]):
            x = p[i, c]
            y = t[i, c]
            mu_x = gaussian_filter(x, **filter_args)
            mu_y = gaussian_filter(y, **filter_args)
            sigma_x2 = cov_norm * (gaussian_filter(x * x, **filter_args) - mu_x**2)
            sigma_y2 = cov_norm * (gaussian_filter(y * y, **filter_args) - mu_y**2)
            sigma_xy = cov_norm * (gaussian_filter(x * y, **filter_args) - mu_x * mu_y)
            num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
            den = (mu_x**2 + mu_y**2 + c1) * (sigma_x2 + sigma_y2 + c2)
            score = num / den
            if pad:
                score = score[pad:-pad, pad:-pad]
            channels.append(float(score.mean(dtype=np.float64)))
        out.append(float(np.mean(channels)))
    return np.array(out, dtype=np.float64)


# --------------------------------------------------------------------------- #
# LPIPS (pretrained - evaluation only)                                          #
# --------------------------------------------------------------------------- #
class LPIPSStub(nn.Module):
    """Offline stand-in for LPIPS, used ONLY by tests and --smoke.

    Returns a per-image perceptual-ish distance (mean squared error) in [-1, 1].
    Never used in real training/evaluation.
    """

    def forward(self, x, y):
        return ((x - y) ** 2).mean(dim=[1, 2, 3])


def get_lpips(device: torch.device, allow_stub: bool = False) -> nn.Module:
    """Return a ready-to-use LPIPS model (inputs in [-1, 1], output (B,) lower=better).

    Real runs MUST use the true LPIPS and fail clearly if it is unavailable. The
    stub may only be requested by tests/smoke (allow_stub=True)."""
    if allow_stub:
        model = LPIPSStub().to(device)
        model.eval()
        return model

    try:
        import lpips
    except Exception as e:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "The 'lpips' package is required for evaluation but could not be imported. "
            "Install it with `pip install lpips`."
        ) from e
    try:
        model = lpips.LPIPS(net="alex").to(device)
    except Exception as e:  # pragma: no cover - weight download needs internet
        raise RuntimeError(
            "Could not initialise LPIPS (the AlexNet weights download likely failed). "
            "Connect to the internet and retry; this must run with the real weights."
        ) from e
    model.eval()
    return model
