"""Conditional PatchGAN discriminator.

Input is the damaged image concatenated with a clean or restored image (6 channels).
It outputs a grid of real/fake scores (one score per image patch). Spectral
normalisation is applied to every conv for training stability; LeakyReLU follows
each hidden layer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels=6, base_channels=64, num_layers=4, max_channels=512):
        super().__init__()
        layers = []
        cin = in_channels
        cout = base_channels
        for i in range(num_layers):
            stride = 1 if i == num_layers - 1 else 2
            layers.append(
                spectral_norm(nn.Conv2d(cin, cout, 4, stride=stride, padding=1))
            )
            if i < num_layers - 1:
                layers.append(nn.LeakyReLU(0.2, inplace=True))
            cin = cout
            cout = min(cout * 2, max_channels)

        self.body = nn.Sequential(*layers)
        # Final 1-channel score map (no activation - we use hinge loss).
        self.final = spectral_norm(nn.Conv2d(cin, 1, 4, stride=1, padding=1))

    def forward(self, x):
        return self.final(self.body(x))
