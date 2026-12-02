"""PyTorch dataset for the public TrackNet / Shuttlecock Trajectory label format.

Each clip (rally) is a folder of frames named by integer index (``0.png``,
``1.png``, ...) plus a CSV with columns ``Frame, Visibility, X, Y`` in original
pixel coordinates. The TrackNetV3 release of the Shuttlecock Trajectory
Dataset uses this layout::

    <split>/<match>/frame/<rally_id>/<frame>.png
    <split>/<match>/csv/<rally_id>_ball.csv

:func:`find_clips` discovers clips in that layout; any other layout can be
used by building :class:`ClipSpec` objects directly.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .heatmap import Size, make_targets, scale_coords
from .transforms import colour_jitter, hflip, hflip_coords, resize_frame, stack_frames

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class ClipSpec:
    """Location of one labelled clip."""

    frame_dir: Path
    csv_path: Path


@dataclass
class Clip:
    """A loaded clip: ordered frame paths with aligned labels."""

    frames: list[Path]
    xy: np.ndarray        # (T, 2) original-resolution pixel coordinates
    visible: np.ndarray   # (T,) bool
    size: Size            # original (width, height)


def read_rgb(path: Path) -> np.ndarray:
    """Read an image file as an RGB uint8 array."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_label_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a ``Frame, Visibility, X, Y`` CSV (header names are case-insensitive).

    Returns:
        ``(frame_ids, visible, xy)`` sorted by frame id.
    """
    with open(path, newline="") as f:
        rows = [{k.strip().lower(): v for k, v in row.items()} for row in csv.DictReader(f)]
    rows.sort(key=lambda r: int(float(r["frame"])))
    frame_ids = np.array([int(float(r["frame"])) for r in rows], dtype=np.int64)
    visible = np.array([int(float(r["visibility"])) > 0 for r in rows], dtype=bool)
    xy = np.array([[float(r["x"]), float(r["y"])] for r in rows], dtype=np.float64).reshape(-1, 2)
    return frame_ids, visible, xy


def load_clip(spec: ClipSpec) -> Clip:
    """Load labels and match them to frame files; rows without a frame file are dropped."""
    files = {int(p.stem): p for p in Path(spec.frame_dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.stem.isdigit()}
    frame_ids, visible, xy = read_label_csv(Path(spec.csv_path))
    present = np.array([fid in files for fid in frame_ids], dtype=bool)
    if not present.any():
        raise ValueError(f"no frames in {spec.frame_dir} match labels in {spec.csv_path}")
    frames = [files[int(fid)] for fid in frame_ids[present]]
    h, w = read_rgb(frames[0]).shape[:2]
    return Clip(frames, xy[present], visible[present], (w, h))


def find_clips(root: Path | str) -> list[ClipSpec]:
    """Discover clips in the TrackNetV3 ``<match>/csv`` + ``<match>/frame`` layout under ``root``."""
    specs = []
    for csv_path in sorted(Path(root).rglob("csv/*_ball.csv")):
        frame_dir = csv_path.parent.parent / "frame" / csv_path.stem.removesuffix("_ball")
        if frame_dir.is_dir():
            specs.append(ClipSpec(frame_dir, csv_path))
    return specs


def median_background(frames: Sequence[Path], size: Size, num_samples: int = 30) -> np.ndarray:
    """Per-pixel median of up to ``num_samples`` evenly spaced frames, resized to ``size``.

    In broadcast footage the shuttle and players move while the court is
    static, so the median approximates an empty court (TrackNetV3's
    "background" input).
    """
    picks = np.linspace(0, len(frames) - 1, num=min(num_samples, len(frames))).round().astype(int)
    stack = np.stack([resize_frame(read_rgb(frames[i]), size) for i in np.unique(picks)])
    return np.median(stack, axis=0).astype(np.uint8)


class ShuttleDataset(Dataset):
    """Sliding windows of ``seq_len`` frames with Gaussian heatmap targets.

    Each item is a dict with:

    * ``frames``   - ``float32 (3*L [+3], H, W)`` input stack in [0, 1]
    * ``heatmaps`` - ``float32 (L, H, W)`` targets
    * ``coords``   - ``float32 (L, 2)`` label positions at input resolution
    * ``visible``  - ``bool (L,)``

    Args:
        clips: Clip locations.
        seq_len: Frames per sample.
        input_size: Network input ``(width, height)``.
        sigma: Gaussian sigma for targets (pixels at input resolution).
        stride: Step between consecutive windows (``seq_len`` = non-overlapping).
        use_background: Append the per-clip median frame to each stack.
        augment: Enable random horizontal flip and colour jitter.
        flip_prob: Probability of a horizontal flip when augmenting.
        jitter: Brightness/contrast jitter strength when augmenting.
        bg_samples: Frames sampled to estimate the median background.
    """

    def __init__(
        self,
        clips: Sequence[ClipSpec],
        seq_len: int = 3,
        input_size: Size = (512, 288),
        sigma: float = 2.5,
        stride: int = 1,
        use_background: bool = False,
        augment: bool = False,
        flip_prob: float = 0.5,
        jitter: float = 0.2,
        bg_samples: int = 30,
    ) -> None:
        self.clips = [load_clip(c) for c in clips]
        self.seq_len = seq_len
        self.input_size = tuple(input_size)
        self.sigma = sigma
        self.use_background = use_background
        self.augment = augment
        self.flip_prob = flip_prob
        self.jitter = jitter
        self.bg_samples = bg_samples
        self._backgrounds: dict[int, np.ndarray] = {}
        self.index = [
            (ci, start)
            for ci, clip in enumerate(self.clips)
            for start in range(0, len(clip.frames) - seq_len + 1, stride)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def _background(self, clip_idx: int) -> np.ndarray:
        if clip_idx not in self._backgrounds:
            clip = self.clips[clip_idx]
            self._backgrounds[clip_idx] = median_background(clip.frames, self.input_size, self.bg_samples)
        return self._backgrounds[clip_idx]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        clip_idx, start = self.index[i]
        clip = self.clips[clip_idx]
        window = slice(start, start + self.seq_len)
        width = self.input_size[0]

        frames = [resize_frame(read_rgb(p), self.input_size) for p in clip.frames[window]]
        background = self._background(clip_idx) if self.use_background else None
        xy = scale_coords(clip.xy[window], clip.size, self.input_size)
        visible = clip.visible[window]

        if self.augment and torch.rand(1).item() < self.flip_prob:
            frames = hflip(frames)
            background = hflip([background])[0] if background is not None else None
            xy = hflip_coords(xy, width)

        x = stack_frames(frames, background)
        if self.augment:
            x = colour_jitter(x, self.jitter)

        return {
            "frames": torch.from_numpy(x.astype(np.float32)),
            "heatmaps": torch.from_numpy(make_targets(xy, visible, self.input_size, self.sigma)),
            "coords": torch.from_numpy(xy.astype(np.float32)),
            "visible": torch.from_numpy(visible.copy()),
        }
