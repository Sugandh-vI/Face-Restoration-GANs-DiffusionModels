"""Tests for the degradation function."""
from __future__ import annotations

import numpy as np
import torch

from src.degrade import degrade
from src.utils import load_config


def _cfg():
    return load_config("config.yaml")


def test_degrade_shape_range_and_quantisation():
    cfg = _cfg()
    x = torch.rand(3, 64, 64) * 2 - 1
    rng = np.random.default_rng(123)
    out = degrade(x, rng, cfg["damage"])
    assert out.shape == (3, 64, 64)
    assert out.min() >= -1.0001 and out.max() <= 1.0001
    # output is rounded to 8-bit levels
    levels = (out + 1) / 2 * 255
    assert torch.allclose(levels, levels.round(), atol=1e-4)


def test_degrade_deterministic_with_same_rng():
    cfg = _cfg()
    x = torch.rand(3, 64, 64) * 2 - 1
    a = degrade(x, np.random.default_rng(7), cfg["damage"])
    b = degrade(x, np.random.default_rng(7), cfg["damage"])
    assert torch.allclose(a, b)


def test_degrade_fallback_forces_downscale():
    """If the rng disables every step, the downscale step must still run."""
    cfg = _cfg()["damage"]
    # Force all probabilities to 0 so nothing is selected -> fallback downscale.
    cfg = dict(cfg)
    cfg["probabilities"] = {"blur": 0.0, "downscale": 0.0, "noise": 0.0, "jpeg": 0.0}
    x = torch.rand(3, 64, 64) * 2 - 1
    out = degrade(x, np.random.default_rng(0), cfg)
    assert out.shape == (3, 64, 64)
