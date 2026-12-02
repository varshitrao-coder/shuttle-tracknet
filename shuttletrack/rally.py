"""Rally segmentation and hit (stroke-moment) detection from a shuttle trajectory.

Rallies are found from an *activity* signal - the fraction of frames in a
sliding window where the shuttle is visible and moving - thresholded with
hysteresis so that brief dropouts do not split a rally. Hits are found inside
each rally as abrupt reversals of the shuttle's vertical velocity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .postprocess import Trajectory, moving_average


@dataclass
class Rally:
    """A rally as an inclusive frame range plus the frames where hits occur."""

    start: int
    end: int
    hits: list[int] = field(default_factory=list)

    @property
    def num_frames(self) -> int:
        return self.end - self.start + 1

    def to_dict(self, fps: float | None = None) -> dict:
        """JSON-friendly representation; adds times in seconds when ``fps`` is given."""
        d = asdict(self)
        if fps:
            d["start_time"] = round(self.start / fps, 3)
            d["end_time"] = round(self.end / fps, 3)
            d["hit_times"] = [round(h / fps, 3) for h in self.hits]
        return d


def frame_speed(traj: Trajectory) -> np.ndarray:
    """Per-frame speed (pixels/frame) averaged over the adjacent visible steps; 0 where unknown."""
    n = len(traj)
    speed = np.zeros(n)
    if n < 2:
        return speed
    step = np.hypot(np.diff(traj.x), np.diff(traj.y))
    valid = traj.visible[:-1] & traj.visible[1:]
    total = np.zeros(n)
    count = np.zeros(n)
    total[1:] += np.where(valid, step, 0.0)
    total[:-1] += np.where(valid, step, 0.0)
    count[1:] += valid
    count[:-1] += valid
    np.divide(total, count, out=speed, where=count > 0)
    return speed


def _hysteresis(signal: np.ndarray, high: float, low: float) -> list[tuple[int, int]]:
    """Inclusive segments where ``signal`` rises above ``high`` until it drops below ``low``."""
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate(signal):
        if start is None and value >= high:
            start = i
        elif start is not None and value < low:
            segments.append((start, i - 1))
            start = None
    if start is not None:
        segments.append((start, len(signal) - 1))
    return segments


def _snap_to_visible(seg: tuple[int, int], visible: np.ndarray) -> tuple[int, int] | None:
    """Trim a segment to its visible span, then extend it over the adjoining visible run.

    The moving-average activity signal blurs boundaries by about half a window;
    this restores frame-accurate rally starts and ends.
    """
    vis_idx = np.flatnonzero(visible[seg[0] : seg[1] + 1])
    if vis_idx.size == 0:
        return None
    start, end = seg[0] + int(vis_idx[0]), seg[0] + int(vis_idx[-1])
    while start > 0 and visible[start - 1]:
        start -= 1
    while end < len(visible) - 1 and visible[end + 1]:
        end += 1
    return start, end


def segment_rallies(
    traj: Trajectory,
    *,
    window: int = 15,
    high: float = 0.6,
    low: float = 0.3,
    min_speed: float = 1.0,
    min_rally_len: int = 30,
    merge_gap: int = 20,
) -> list[tuple[int, int]]:
    """Find rallies as inclusive ``(start, end)`` frame ranges.

    Args:
        traj: Cleaned trajectory.
        window: Moving-average window (frames) for the activity signal.
        high: Activity level that starts a rally.
        low: Activity level below which a rally ends (``low < high``).
        min_speed: Minimum speed (pixels/frame) for a visible frame to count as active.
        min_rally_len: Rallies shorter than this (frames) are discarded.
        merge_gap: Rallies separated by at most this many frames are merged.
    """
    active = (traj.visible & (frame_speed(traj) >= min_speed)).astype(np.float64)
    activity = moving_average(active, window)

    snapped = [s for s in (_snap_to_visible(seg, traj.visible) for seg in _hysteresis(activity, high, low)) if s]

    merged: list[tuple[int, int]] = []
    for start, end in snapped:
        if merged and start - merged[-1][1] - 1 <= merge_gap:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return [(s, e) for s, e in merged if e - s + 1 >= min_rally_len]


def detect_hits(
    traj: Trajectory,
    start: int,
    end: int,
    *,
    window: int = 3,
    min_vy: float = 2.0,
    min_dv: float = 6.0,
    min_separation: int = 8,
) -> list[int]:
    """Detect hit frames within ``[start, end]`` from vertical-velocity reversals.

    A frame ``i`` is a candidate when the mean vertical velocity over the
    ``window`` steps before it and the ``window`` steps after it have opposite
    signs, both have magnitude >= ``min_vy`` and they differ by >= ``min_dv``.
    The magnitude requirements reject the gentle, gravity-driven turn at the
    apex of a lob. Candidates are then non-maximum suppressed by the size of
    the velocity change with a minimum spacing of ``min_separation`` frames.
    """
    dy = np.diff(traj.y)
    step_ok = traj.visible[:-1] & traj.visible[1:]
    lo = start + window
    hi = min(end, len(traj) - 1) - window

    candidates: list[tuple[float, int]] = []
    for i in range(lo, hi + 1):
        before, after = slice(i - window, i), slice(i, i + window)
        if not (step_ok[before].all() and step_ok[after].all()):
            continue
        vb, va = float(dy[before].mean()), float(dy[after].mean())
        if vb * va >= 0 or min(abs(vb), abs(va)) < min_vy or abs(va - vb) < min_dv:
            continue
        candidates.append((abs(va - vb), i))

    hits: list[int] = []
    for _, frame in sorted(candidates, reverse=True):
        if all(abs(frame - h) >= min_separation for h in hits):
            hits.append(frame)
    return sorted(hits)


def analyse_rallies(traj: Trajectory, rally_cfg: dict | None = None, hit_cfg: dict | None = None) -> list[Rally]:
    """Segment rallies and detect hits in each; config dicts are passed as keyword arguments."""
    rally_cfg = rally_cfg or {}
    hit_cfg = hit_cfg or {}
    return [
        Rally(start, end, detect_hits(traj, start, end, **hit_cfg))
        for start, end in segment_rallies(traj, **rally_cfg)
    ]
