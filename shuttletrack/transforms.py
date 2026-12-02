"""Frame preprocessing shared by training and inference.

Keeping this in one place guarantees the model sees identically prepared
inputs in both settings.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np
import torch

from .heatmap import Size


def resize_frame(frame: np.ndarray, size: Size) -> np.ndarray:
    """Resize an ``(H, W, 3)`` uint8 frame to ``size = (width, height)``."""
    if (frame.shape[1], frame.shape[0]) == tuple(size):
        return frame
    return cv2.resize(frame, tuple(size), interpolation=cv2.INTER_AREA)


def stack_frames(frames: Sequence[np.ndarray], background: np.ndarray | None = None) -> np.ndarray:
    """Stack equally sized RGB frames (and an optional background) along channels.

    Args:
        frames: ``L`` uint8 arrays of shape ``(H, W, 3)``.
        background: Optional uint8 ``(H, W, 3)`` background appended last.

    Returns:
        ``float32`` array of shape ``(3*L [+3], H, W)`` scaled to [0, 1].
    """
    images = list(frames) + ([background] if background is not None else [])
    stacked = np.concatenate(images, axis=2)  # (H, W, 3*L [+3])
    return np.ascontiguousarray(stacked.transpose(2, 0, 1), dtype=np.float32) / 255.0


def colour_jitter(x: np.ndarray, strength: float) -> np.ndarray:
    """Random brightness/contrast change applied consistently to a whole frame stack.

    Uses the torch RNG so that each DataLoader worker draws different values.
    """
    if strength <= 0:
        return x
    brightness, contrast = (1.0 + strength * (2.0 * torch.rand(2).numpy() - 1.0)).tolist()
    mean = float(x.mean())
    return np.clip(((x - mean) * contrast + mean) * brightness, 0.0, 1.0)


def hflip(images: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Horizontally flip ``(H, W, C)`` images."""
    return [np.ascontiguousarray(img[:, ::-1]) for img in images]


def hflip_coords(xy: np.ndarray, width: int) -> np.ndarray:
    """Mirror ``(N, 2)`` pixel coordinates to match :func:`hflip` on an image of ``width``."""
    out = np.array(xy, dtype=np.float64, copy=True)
    out[:, 0] = width - 1 - out[:, 0]
    return out
