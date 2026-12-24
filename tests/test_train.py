"""Regression tests for training-state and worker serialization."""
from __future__ import annotations

import pickle

import torch
from torch import nn

import train
from src.utils import make_worker_init_fn


def test_gan_last_checkpoint_contains_full_resume_state(tmp_path, monkeypatch):
    monkeypatch.setattr(
        train, "cfg_global", {"paths": {"checkpoints": str(tmp_path)}}
    )
    generator = nn.Linear(2, 2)
    discriminator = nn.Linear(2, 1)
    opt_g = torch.optim.Adam(generator.parameters(), lr=1e-4)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=1e-4)

    path = train.ckpt_path("gan", "last")
    train.save_checkpoint(
        path, "gan", generator, discriminator, opt_g, opt_d, epoch=4, best=0.125
    )
    state = torch.load(path, map_location="cpu")
    assert {"generator", "discriminator", "optimizer_g", "optimizer_d", "epoch", "best"} <= set(state)
    assert state["epoch"] == 4
    assert state["best"] == 0.125


def test_worker_initializer_is_picklable_for_spawn():
    # macOS DataLoader workers use spawn; a nested/local initializer would fail.
    pickle.dumps(make_worker_init_fn(42))
