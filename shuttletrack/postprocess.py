"""Trajectory cleaning: outlier gating, short-gap interpolation and smoothing.

Raw per-frame detections from a heatmap network contain occasional false
positives (shoes, court lines, rackets) and short dropouts (occlusion, motion
blur). This module turns them into a physically plausible trajectory with
classical, dependency-light signal processing:

1. **Gating** - iteratively drop the detection that most violates a maximum
   speed and maximum acceleration constraint, until none do.
2. **Fragment removal** - drop isolated detection runs that are too short to
   be a real flight.
3. **Interpolation** - linearly fill gaps of at most ``max_gap`` frames.
4. **Smoothing** - centred moving average inside each contiguous run.

All thresholds are expressed in pixels (at the trajectory's resolution) per
frame, so they depend on video resolution and frame rate.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np

from .heatmap import Detection


@dataclass
class Trajectory:
    """Per-frame shuttle track.

    All arrays have length ``num_frames``. Positions of frames that are not
    ``visible`` are meaningless (stored as 0).

    Attributes:
        x, y: Pixel coordinates.
        visible: Whether the frame has a (detected or interpolated) position.
        confidence: Detector confidence (0 for interpolated frames).
        interpolated: True where the position was filled in by interpolation.
    """

    x: np.ndarray
    y: np.ndarray
    visible: np.ndarray
    confidence: np.ndarray
    interpolated: np.ndarray

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        self.visible = np.asarray(self.visible, dtype=bool)
        self.confidence = np.asarray(self.confidence, dtype=np.float64)
        self.interpolated = np.asarray(self.interpolated, dtype=bool)
        n = len(self.x)
        if any(len(a) != n for a in (self.y, self.visible, self.confidence, self.interpolated)):
            raise ValueError("all trajectory arrays must have the same length")

    def __len__(self) -> int:
        return len(self.x)

    @classmethod
    def from_arrays(
        cls, x: np.ndarray, y: np.ndarray, visible: np.ndarray, confidence: np.ndarray | None = None
    ) -> "Trajectory":
        """Build a raw (non-interpolated) trajectory from coordinate arrays."""
        n = len(x)
        conf = np.asarray(visible, dtype=np.float64) if confidence is None else confidence
        return cls(x, y, visible, conf, np.zeros(n, dtype=bool))

    @classmethod
    def from_detections(cls, detections: Iterable[Detection]) -> "Trajectory":
        """Build a raw trajectory from per-frame detections."""
        dets = list(detections)
        return cls.from_arrays(
            np.array([d.x for d in dets]),
            np.array([d.y for d in dets]),
            np.array([d.visible for d in dets]),
            np.array([d.confidence for d in dets]),
        )

    def copy(self) -> "Trajectory":
        """Deep copy of all arrays."""
        return replace(
            self,
            x=self.x.copy(),
            y=self.y.copy(),
            visible=self.visible.copy(),
            confidence=self.confidence.copy(),
            interpolated=self.interpolated.copy(),
        )


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average.

    Near the array edges the window shrinks *symmetrically* (down to the single
    end sample), so linear motion is preserved exactly instead of being pulled
    towards the interior.
    """
    n = len(values)
    if window <= 1 or n == 0:
        return np.asarray(values, dtype=np.float64).copy()
    csum = np.concatenate([[0.0], np.cumsum(values, dtype=np.float64)])
    idx = np.arange(n)
    half = np.minimum(window // 2, np.minimum(idx, n - 1 - idx))
    lo = idx - half
    hi = idx + half + 1
    return (csum[hi] - csum[lo]) / (hi - lo)


def _contiguous_runs(mask: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` runs of True values, bridging gaps of up to ``max_gap`` frames."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > max_gap + 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def _outlier_scores(frames: np.ndarray, pts: np.ndarray, max_speed: float, max_accel: float) -> np.ndarray:
    """Score each detection by how strongly it violates the motion limits (>1 = violation).

    * Speed: the *smaller* of the incoming and outgoing speeds, so only a point
      that jumps away *and* back (a spike) is penalised, not its neighbours.
    * Acceleration: deviation from the chord between the two neighbours. Under
      constant acceleration ``a`` that deviation is ``a * dt_prev * dt_next / 2``.
    """
    m = len(frames)
    if m < 2:
        return np.zeros(m)
    dt = np.diff(frames).astype(np.float64)
    seg_speed = np.linalg.norm(np.diff(pts, axis=0), axis=1) / dt
    speed_in = np.r_[seg_speed[0], seg_speed]
    speed_out = np.r_[seg_speed, seg_speed[-1]]
    score = np.minimum(speed_in, speed_out) / max_speed
    if m >= 3:
        dt_prev, dt_next = dt[:-1], dt[1:]
        alpha = (dt_prev / (dt_prev + dt_next))[:, None]
        chord = pts[:-2] + (pts[2:] - pts[:-2]) * alpha
        deviation = np.linalg.norm(pts[1:-1] - chord, axis=1)
        accel = 2.0 * deviation / (dt_prev * dt_next)
        score[1:-1] = np.maximum(score[1:-1], accel / max_accel)
    return score


def remove_outliers(traj: Trajectory, max_speed: float, max_accel: float) -> np.ndarray:
    """Return a visibility mask with motion-inconsistent detections removed.

    The worst offender is removed one at a time and scores are recomputed, so
    a single spike does not also take out its (innocent) neighbours.
    """
    keep = traj.visible.copy()
    pts_all = np.stack([traj.x, traj.y], axis=1)
    for _ in range(int(keep.sum())):
        frames = np.flatnonzero(keep)
        scores = _outlier_scores(frames, pts_all[frames], max_speed, max_accel)
        if scores.size == 0 or scores.max() <= 1.0:
            break
        keep[frames[int(np.argmax(scores))]] = False
    return keep


def clean_trajectory(
    traj: Trajectory,
    *,
    max_speed: float = 120.0,
    max_accel: float = 80.0,
    max_gap: int = 8,
    smooth_window: int = 3,
    min_segment_len: int = 3,
) -> Trajectory:
    """Clean a raw trajectory.

    Args:
        traj: Raw trajectory (typically from :meth:`Trajectory.from_detections`).
        max_speed: Maximum plausible speed in pixels/frame.
        max_accel: Maximum plausible acceleration in pixels/frame^2. Shuttle
            hits are abrupt, so keep this generous.
        max_gap: Longest run of missing frames that is filled by interpolation.
        smooth_window: Moving-average window (frames); 1 disables smoothing.
        min_segment_len: Detection runs (allowing gaps <= ``max_gap``) with
            fewer detections than this are discarded as spurious.

    Returns:
        A new :class:`Trajectory` with ``interpolated`` marking filled frames.
    """
    out = traj.copy()
    keep = remove_outliers(out, max_speed, max_accel)

    for start, end in _contiguous_runs(keep, max_gap):
        if keep[start : end + 1].sum() < min_segment_len:
            keep[start : end + 1] = False

    frames = np.flatnonzero(keep)
    for a, b in zip(frames[:-1], frames[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap:
            t = np.arange(1, gap + 1) / (b - a)
            out.x[a + 1 : b] = out.x[a] + (out.x[b] - out.x[a]) * t
            out.y[a + 1 : b] = out.y[a] + (out.y[b] - out.y[a]) * t
            out.interpolated[a + 1 : b] = True
            out.confidence[a + 1 : b] = 0.0
            keep[a + 1 : b] = True

    for start, end in _contiguous_runs(keep):
        sl = slice(start, end + 1)
        out.x[sl] = moving_average(out.x[sl], smooth_window)
        out.y[sl] = moving_average(out.y[sl], smooth_window)

    out.visible = keep
    out.interpolated &= keep
    out.x[~keep] = 0.0
    out.y[~keep] = 0.0
    out.confidence[~keep] = 0.0
    return out
