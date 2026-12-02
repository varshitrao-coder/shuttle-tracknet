"""Heatmap targets and heatmap-to-coordinate decoding.

Coordinate convention: ``(x, y)`` are pixel coordinates where integer values
fall on pixel centres. Resizing between resolutions uses the centre-aligned
mapping ``x' = (x + 0.5) * W'/W - 0.5`` so encode/decode round trips are
unbiased.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Size = tuple[int, int]  # (width, height)


@dataclass(frozen=True)
class Detection:
    """A single-frame shuttle detection.

    Attributes:
        x: Horizontal position in pixels (0 when not visible).
        y: Vertical position in pixels (0 when not visible).
        confidence: Peak heatmap probability of the selected blob
            (or the global maximum when nothing passed the threshold).
        visible: Whether a shuttle was detected.
    """

    x: float
    y: float
    confidence: float
    visible: bool


def scale_coords(xy: np.ndarray, src_size: Size, dst_size: Size) -> np.ndarray:
    """Map pixel coordinates from one image size to another (centre-aligned).

    Args:
        xy: Array of shape ``(..., 2)`` with ``(x, y)`` coordinates.
        src_size: ``(width, height)`` of the source image.
        dst_size: ``(width, height)`` of the destination image.
    """
    scale = np.array([dst_size[0] / src_size[0], dst_size[1] / src_size[1]], dtype=np.float64)
    return (np.asarray(xy, dtype=np.float64) + 0.5) * scale - 0.5


def gaussian_heatmap(size: Size, x: float, y: float, sigma: float) -> np.ndarray:
    """Render an un-normalised 2D Gaussian (peak value 1) centred on ``(x, y)``.

    Returns:
        ``float32`` array of shape ``(height, width)``.
    """
    width, height = size
    xs = np.arange(width, dtype=np.float32)
    ys = np.arange(height, dtype=np.float32)
    gx = np.exp(-((xs - x) ** 2) / (2 * sigma**2))
    gy = np.exp(-((ys - y) ** 2) / (2 * sigma**2))
    return np.outer(gy, gx).astype(np.float32)


def make_targets(xy: np.ndarray, visible: np.ndarray, size: Size, sigma: float) -> np.ndarray:
    """Build per-frame heatmap targets.

    Args:
        xy: ``(N, 2)`` coordinates in the heatmap resolution.
        visible: ``(N,)`` boolean visibility flags.
        size: Heatmap ``(width, height)``.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        ``float32`` array of shape ``(N, height, width)``; invisible frames are all zeros.
    """
    width, height = size
    targets = np.zeros((len(xy), height, width), dtype=np.float32)
    for i, ((x, y), vis) in enumerate(zip(xy, visible)):
        if vis:
            targets[i] = gaussian_heatmap(size, float(x), float(y), sigma)
    return targets


def decode_heatmap(heatmap: np.ndarray, threshold: float = 0.5, output_size: Size | None = None) -> Detection:
    """Turn a probability heatmap into a single shuttle position.

    The heatmap is binarised at ``threshold``; among the resulting connected
    components the one with the largest probability mass is selected and its
    probability-weighted centroid is returned. This is more robust than
    ``argmax`` against secondary blobs (e.g. white shoes or lines) and gives
    sub-pixel precision.

    Args:
        heatmap: ``(H, W)`` array of probabilities in [0, 1].
        threshold: Binarisation threshold.
        output_size: Optional ``(width, height)`` to rescale the result to,
            typically the original video resolution.
    """
    peak = float(heatmap.max()) if heatmap.size else 0.0
    mask = (heatmap >= threshold).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(mask, connectivity=8)
    if n_labels <= 1:
        return Detection(0.0, 0.0, peak, False)

    masses = np.bincount(labels.ravel(), weights=heatmap.ravel(), minlength=n_labels)
    best = int(np.argmax(masses[1:])) + 1
    ys, xs = np.nonzero(labels == best)
    weights = heatmap[ys, xs].astype(np.float64)
    cx = float(np.dot(weights, xs) / weights.sum())
    cy = float(np.dot(weights, ys) / weights.sum())

    if output_size is not None:
        h, w = heatmap.shape
        cx, cy = scale_coords(np.array([cx, cy]), (w, h), output_size)
    return Detection(float(cx), float(cy), float(weights.max()), True)
