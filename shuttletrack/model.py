"""TrackNet-style U-Net for shuttlecock heatmap prediction.

The network follows the design popularised by TrackNetV2/V3: a VGG-like
encoder of stacked 3x3 convolutions, a symmetric decoder with nearest-neighbour
upsampling, and skip connections that concatenate encoder features into the
decoder. The input is a channel-wise stack of ``seq_len`` consecutive RGB frames
(optionally followed by a static background frame, as in TrackNetV3), and the
output is one heatmap per input frame.

Shapes use the notation ``B`` = batch, ``L`` = seq_len, ``H``/``W`` = input
height/width. ``H`` and ``W`` must be divisible by 8 (three pooling stages).
"""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """``n_convs`` repetitions of Conv3x3 -> BatchNorm -> ReLU."""

    def __init__(self, in_channels: int, out_channels: int, n_convs: int) -> None:
        layers: list[nn.Module] = []
        for i in range(n_convs):
            layers += [
                nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        super().__init__(*layers)


class TrackNet(nn.Module):
    """Heatmap regression network over a short stack of frames.

    Args:
        seq_len: Number of consecutive RGB frames in the input stack. The model
            predicts one heatmap per frame.
        use_background: If True, an extra RGB background (e.g. the per-clip
            median frame) is appended to the input, adding 3 channels.
        base_channels: Width of the first encoder stage. Later stages use
            2x, 4x and 8x this value. 64 matches the original TrackNet width;
            smaller values give a lighter model for experiments and tests.
    """

    def __init__(self, seq_len: int = 3, use_background: bool = False, base_channels: int = 64) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.use_background = use_background
        in_channels = 3 * seq_len + (3 if use_background else 0)
        c = base_channels

        self.enc1 = ConvBlock(in_channels, c, 2)
        self.enc2 = ConvBlock(c, 2 * c, 2)
        self.enc3 = ConvBlock(2 * c, 4 * c, 3)
        self.bottleneck = ConvBlock(4 * c, 8 * c, 3)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = ConvBlock(8 * c + 4 * c, 4 * c, 3)
        self.dec2 = ConvBlock(4 * c + 2 * c, 2 * c, 2)
        self.dec1 = ConvBlock(2 * c + c, c, 2)
        self.head = nn.Conv2d(c, seq_len, kernel_size=1)

    @property
    def in_channels(self) -> int:
        """Number of input channels the network expects."""
        return 3 * self.seq_len + (3 if self.use_background else 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict heatmap logits.

        Args:
            x: Frame stack of shape ``(B, 3*L [+3], H, W)`` with values in [0, 1].

        Returns:
            Logits of shape ``(B, L, H, W)``; apply ``sigmoid`` for probabilities.
        """
        e1 = self.enc1(x)                       # (B, c,  H,   W)
        e2 = self.enc2(self.pool(e1))           # (B, 2c, H/2, W/2)
        e3 = self.enc3(self.pool(e2))           # (B, 4c, H/4, W/4)
        b = self.bottleneck(self.pool(e3))      # (B, 8c, H/8, W/8)

        d3 = self.dec3(torch.cat([self.up(b), e3], dim=1))   # (B, 4c, H/4, W/4)
        d2 = self.dec2(torch.cat([self.up(d3), e2], dim=1))  # (B, 2c, H/2, W/2)
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))  # (B, c,  H,   W)
        return self.head(d1)                                 # (B, L,  H,   W)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
