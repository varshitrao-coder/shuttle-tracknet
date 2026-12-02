"""Video I/O: frame streaming, background estimation and overlay rendering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np

from .heatmap import Size
from .postprocess import Trajectory
from .rally import Rally


@dataclass(frozen=True)
class VideoInfo:
    fps: float
    num_frames: int
    size: Size  # (width, height)


def _open(path: Path | str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {path}")
    return cap


def video_info(path: Path | str) -> VideoInfo:
    """Frame rate, frame count (as reported by the container) and size."""
    cap = _open(path)
    try:
        return VideoInfo(
            fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
            num_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            size=(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        )
    finally:
        cap.release()


def iter_frames(path: Path | str) -> Iterator[np.ndarray]:
    """Yield RGB uint8 frames from a video file."""
    cap = _open(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


class FrameReader:
    """Random-access reading of frame ranges built on sequential decoding.

    Container seeking is not frame-accurate for every codec, so ranges are read
    by decoding forward from the current position; a request that starts before
    the current position reopens the file. Reading ranges in increasing order
    therefore decodes the video only once.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = path
        self._cap = _open(path)
        self._pos = 0

    def read_range(self, start: int, end: int) -> Iterator[np.ndarray]:
        """Yield BGR frames ``start..end`` (inclusive); stops early at the end of the video."""
        if start < self._pos:
            self._cap.release()
            self._cap, self._pos = _open(self.path), 0
        while self._pos < start:
            if not self._cap.grab():
                return
            self._pos += 1
        while self._pos <= end:
            ok, frame = self._cap.read()
            if not ok:
                return
            self._pos += 1
            yield frame

    def close(self) -> None:
        self._cap.release()

    def __enter__(self) -> "FrameReader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def video_background(path: Path | str, num_samples: int = 30) -> np.ndarray:
    """Median of ``num_samples`` evenly spaced frames (RGB uint8), an empty-court estimate."""
    info = video_info(path)
    picks = set(np.linspace(0, max(info.num_frames - 1, 0), num=num_samples).round().astype(int).tolist())
    samples = [f for i, f in enumerate(iter_frames(path)) if i in picks]
    if not samples:
        raise ValueError(f"no frames could be read from {path}")
    return np.median(np.stack(samples), axis=0).astype(np.uint8)


def open_writer(path: Path | str, fps: float, size: Size) -> cv2.VideoWriter:
    """Open a ``cv2.VideoWriter`` (MJPG for ``.avi``, mp4v otherwise); raises if it cannot be opened."""
    fourcc = cv2.VideoWriter_fourcc(*("MJPG" if str(path).lower().endswith(".avi") else "mp4v"))
    writer = cv2.VideoWriter(str(path), fourcc, fps, size)
    if not writer.isOpened():
        raise OSError(f"could not open video writer for {path}")
    return writer


def render_overlay(
    src: Path | str,
    dst: Path | str,
    traj: Trajectory,
    rallies: Sequence[Rally] = (),
    trail: int = 15,
    hit_flash: int = 5,
) -> None:
    """Write a copy of ``src`` with the trajectory trail, rally label and hit markers drawn on.

    Detected positions are drawn in green, interpolated ones in orange.
    """
    info = video_info(src)
    rally_of = {f: k for k, r in enumerate(rallies, 1) for f in range(r.start, r.end + 1)}
    hits = sorted(h for r in rallies for h in r.hits)
    writer = open_writer(dst, info.fps, info.size)
    try:
        for i, rgb in enumerate(iter_frames(src)):
            frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            lo = max(0, i - trail)
            pts = [(int(round(traj.x[j])), int(round(traj.y[j]))) for j in range(lo, min(i + 1, len(traj))) if traj.visible[j]]
            for k in range(1, len(pts)):
                thickness = 1 + int(3 * k / len(pts))
                cv2.line(frame, pts[k - 1], pts[k], (0, 255, 255), thickness, cv2.LINE_AA)
            if i < len(traj) and traj.visible[i]:
                colour = (0, 165, 255) if traj.interpolated[i] else (0, 255, 0)
                cv2.circle(frame, pts[-1], 6, colour, 2, cv2.LINE_AA)
            if i in rally_of:
                cv2.putText(frame, f"Rally {rally_of[i]}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
            if any(0 <= i - h < hit_flash for h in hits):
                cv2.putText(frame, "HIT", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()
