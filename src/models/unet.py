"""U-Net generator for face restoration.

Design (per task):
  * Input: damaged image (3 channels).
  * Output: input + network(input)  -> the network learns the CORRECTION.
    For training we return the unclamped residual sum (clean gradients); for
    evaluation/display we clamp to [-1, 1] via generate().
  * Resolutions 64 -> 32 -> 16 -> 8 with channels 64, 128, 256, 256.
  * 2 residual blocks per level, GroupNorm + SiLU, skip connections, and
    nearest-neighbour upsampling followed by a convolution.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """GroupNorm + SiLU residual block with a 1x1 shortcut if channels change."""

    def __init__(self, in_ch, out_ch, num_groups, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_ch)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = (
            nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x):
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.drop(self.conv2(self.act2(self.norm2(h))))
        return h + self.shortcut(x)


class UNetGenerator(nn.Module):
    def __init__(
        self,
        in_channels=3,
        base_channels=64,
        channel_multipliers=(1, 2, 4, 4),
        num_res_blocks=2,
        num_groups=8,
        dropout=0.0,
    ):
        super().__init__()
        self.num_levels = len(channel_multipliers)
        self.base = base_channels
        ch = base_channels

        self.conv_in = nn.Conv2d(in_channels, ch, 3, padding=1)

        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        for i in range(self.num_levels):
            cin = ch * channel_multipliers[i]
            blocks = nn.ModuleList(
                [ResBlock(cin, cin, num_groups, dropout) for _ in range(num_res_blocks)]
            )
            self.enc_blocks.append(blocks)
            if i < self.num_levels - 1:
                cout = ch * channel_multipliers[i + 1]
                self.downs.append(nn.Conv2d(cin, cout, 3, stride=2, padding=1))
            else:
                self.downs.append(nn.Identity())

        self.dec_blocks = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i in reversed(range(self.num_levels)):
            cin = ch * channel_multipliers[i]
            blocks = nn.ModuleList()
            for j in range(num_res_blocks):
                # First block of each level concatenates the encoder skip.
                blocks.append(
                    ResBlock(cin * 2, cin, num_groups, dropout)
                    if j == 0
                    else ResBlock(cin, cin, num_groups, dropout)
                )
            self.dec_blocks.append(blocks)
            if i > 0:
                cout = ch * channel_multipliers[i - 1]
                self.ups.append(nn.Conv2d(cin, cout, 3, padding=1))
            else:
                self.ups.append(nn.Identity())

        self.conv_out = nn.Conv2d(ch, in_channels, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)

        skips = []
        for i in range(self.num_levels):
            for b in self.enc_blocks[i]:
                h = b(h)
            skips.append(h)
            h = self.downs[i](h)

        # Decoder, iterating top-down so index k lines up with level (num_levels-1-k).
        for k, i in enumerate(reversed(range(self.num_levels))):
            for j, b in enumerate(self.dec_blocks[k]):
                if j == 0:
                    h = torch.cat([h, skips[i]], dim=1)
                h = b(h)
            if i > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
                h = self.ups[k](h)

        residual = self.conv_out(h)
        return x + residual  # learn the correction, no clamp (clamp in generate())

    def generate(self, x):
        """Clamp to [-1, 1] for evaluation and display."""
        return torch.clamp(self.forward(x), -1.0, 1.0)
