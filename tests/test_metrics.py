"""Validate our PSNR/SSIM against scikit-image (reference implementation).

scikit-image is a test-only dependency. Our SSIM uses scipy.ndimage.gaussian_filter
with the same parameters scikit-image uses for its gaussian-weighted SSIM, so the
two should agree to high precision.
"""
from __future__ import annotations

import numpy as np
import torch
import skimage.metrics as skimage

from src.metrics import psnr, ssim


def test_psnr_agrees_with_skimage():
    a = (torch.rand(2, 3, 64, 64) * 2 - 1).numpy()
    b = (torch.rand(2, 3, 64, 64) * 2 - 1).numpy()
    ours = psnr(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    ref = np.array([
        skimage.peak_signal_noise_ratio((a[0] + 1) / 2, (b[0] + 1) / 2, data_range=1.0),
        skimage.peak_signal_noise_ratio((a[1] + 1) / 2, (b[1] + 1) / 2, data_range=1.0),
    ])
    assert np.allclose(ours, ref, atol=1e-3)


def test_ssim_agrees_with_skimage():
    a = (torch.rand(2, 3, 64, 64) * 2 - 1).numpy()
    b = (torch.rand(2, 3, 64, 64) * 2 - 1).numpy()
    ours = ssim(torch.from_numpy(a), torch.from_numpy(b))
    ref = np.array([
        skimage.structural_similarity(
            (a[0] + 1) / 2, (b[0] + 1) / 2, channel_axis=0, data_range=1.0,
            gaussian_weights=True, sigma=1.5, win_size=11,
        ),
        skimage.structural_similarity(
            (a[1] + 1) / 2, (b[1] + 1) / 2, channel_axis=0, data_range=1.0,
            gaussian_weights=True, sigma=1.5, win_size=11,
        ),
    ])
    assert np.allclose(ours, ref, atol=1e-3)


def test_psnr_perfect_is_inf():
    x = torch.rand(2, 3, 64, 64) * 2 - 1
    vals = psnr(x, x)
    assert torch.isinf(vals).all()
