"""Tests for model output shapes and the residual/clamp behaviour."""
from __future__ import annotations

import torch

from src.models.discriminator import PatchDiscriminator
from src.models.unet import UNetGenerator


def test_unet_output_shape_and_clamp():
    G = UNetGenerator()
    x = torch.randn(2, 3, 64, 64)
    out = G(x)
    assert out.shape == x.shape  # residual added to input
    g = G.generate(x)
    assert g.shape == x.shape
    assert g.min() >= -1.0001 and g.max() <= 1.0001  # clamped for display


def test_unet_learns_correction_zero_when_identity():
    """If input equals a target, a perfect correction is zero residual (smoke sanity)."""
    G = UNetGenerator()
    x = torch.randn(1, 3, 64, 64)
    # The network is not trained, so just check the forward is finite and shaped.
    assert torch.isfinite(G(x)).all()


def test_discriminator_output_grid():
    D = PatchDiscriminator(in_channels=6, num_layers=4)
    x = torch.randn(2, 6, 64, 64)
    out = D(x)
    # Conditional PatchGAN: one score per (overlapping) patch -> a 2D grid.
    assert out.shape[0] == 2
    assert out.shape[1] == 1
    assert out.ndim == 4 and out.shape[2] >= 1 and out.shape[3] >= 1
