"""Shared synthetic fixtures. Nothing here needs real data, a GPU or the network."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

FRAME_SIZE = (128, 72)  # (width, height) of synthetic frames
NUM_FRAMES = 12


def synthetic_positions(n: int = NUM_FRAMES) -> tuple[np.ndarray, np.ndarray]:
    """A shuttle moving diagonally, hidden in frames 4 and 5."""
    t = np.arange(n, dtype=np.float64)
    xy = np.stack([10 + 8 * t, 10 + 4 * t], axis=1)
    visible = np.ones(n, dtype=bool)
    visible[[4, 5]] = False
    return xy, visible


def draw_frame(x: float, y: float, visible: bool) -> np.ndarray:
    """Dark-green 'court' with a white dot (BGR uint8)."""
    img = np.full((FRAME_SIZE[1], FRAME_SIZE[0], 3), (40, 90, 40), dtype=np.uint8)
    if visible:
        cv2.circle(img, (int(round(x)), int(round(y))), 2, (255, 255, 255), -1)
    return img


@pytest.fixture
def synthetic_split(tmp_path: Path) -> Path:
    """A one-match, one-rally split in the TrackNetV3 folder layout."""
    root = tmp_path / "split"
    frame_dir = root / "match1" / "frame" / "1_01_00"
    csv_dir = root / "match1" / "csv"
    frame_dir.mkdir(parents=True)
    csv_dir.mkdir(parents=True)
    xy, visible = synthetic_positions()
    with open(csv_dir / "1_01_00_ball.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Frame", "Visibility", "X", "Y"])
        for i, ((x, y), vis) in enumerate(zip(xy, visible)):
            cv2.imwrite(str(frame_dir / f"{i}.png"), draw_frame(x, y, vis))
            writer.writerow([i, int(vis), x if vis else 0, y if vis else 0])
    return root


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    """A short MJPG .avi clip of the synthetic shuttle."""
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, FRAME_SIZE)
    assert writer.isOpened()
    xy, visible = synthetic_positions(20)
    for (x, y), vis in zip(xy, visible):
        writer.write(draw_frame(x % FRAME_SIZE[0], y % FRAME_SIZE[1], vis))
    writer.release()
    return path
