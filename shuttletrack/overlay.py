"""Text and timeline overlays shared by the review-clip and highlight-reel renderers.

All functions draw in place on a BGR uint8 frame and return it for chaining.
Sizes scale with the frame height so the same calls work from 128x72 test
clips up to 4K footage.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
Interval = tuple[int, int]  # inclusive (start, end) frame range

GT_COLOUR = (80, 200, 80)       # BGR green
PRED_COLOUR = (0, 165, 255)     # BGR orange
MARKER_COLOUR = (255, 255, 255)


def _scale(frame: np.ndarray) -> float:
    return max(frame.shape[0] / 720.0, 0.3)


def _shade(frame: np.ndarray, y0: int, y1: int, alpha: float = 0.6) -> None:
    """Darken rows ``y0:y1`` so overlaid text stays readable on any background."""
    y0, y1 = max(y0, 0), min(y1, frame.shape[0])
    if y1 > y0:
        frame[y0:y1] = (frame[y0:y1].astype(np.float32) * (1 - alpha)).astype(np.uint8)


def _fit_text(text: str, max_width: int, scale: float, thickness: int) -> float:
    """Largest font scale <= ``scale`` at which ``text`` fits in ``max_width`` pixels."""
    width = cv2.getTextSize(text, FONT, scale, thickness)[0][0]
    return scale if width <= max_width else scale * max_width / max(width, 1)


def draw_header(frame: np.ndarray, text: str, colour: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """A shaded banner across the top of the frame with one line of text."""
    s = _scale(frame)
    height = int(44 * s) + 4
    thickness = max(1, int(round(2 * s)))
    _shade(frame, 0, height)
    font_scale = _fit_text(text, frame.shape[1] - int(24 * s), 0.8 * s, thickness)
    cv2.putText(frame, text, (int(12 * s), int(height * 0.7)), FONT, font_scale, colour, thickness, cv2.LINE_AA)
    return frame


def draw_label(frame: np.ndarray, text: str, corner: str = "top-left") -> np.ndarray:
    """A small boxed label, e.g. ``"Rally 3/12"``, in the ``top-left`` or ``top-right`` corner."""
    s = _scale(frame)
    thickness = max(1, int(round(2 * s)))
    font_scale = 0.9 * s
    (w, h), base = cv2.getTextSize(text, FONT, font_scale, thickness)
    pad = int(8 * s) + 2
    x0 = pad if corner == "top-left" else frame.shape[1] - w - 3 * pad
    y0 = pad
    cv2.rectangle(frame, (x0, y0), (x0 + w + 2 * pad, y0 + h + base + 2 * pad), (0, 0, 0), -1)
    cv2.putText(frame, text, (x0 + pad, y0 + pad + h), FONT, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def draw_lower_third(frame: np.ndarray, text: str, bottom_margin: int = 0) -> np.ndarray:
    """A broadcast-style caption bar in the lower third of the frame."""
    s = _scale(frame)
    height = int(56 * s) + 4
    y1 = frame.shape[0] - bottom_margin - int(24 * s)
    y0 = y1 - height
    _shade(frame, y0, y1, alpha=0.7)
    cv2.rectangle(frame, (0, y0), (max(int(8 * s), 2), y1), (0, 200, 255), -1)
    thickness = max(1, int(round(2 * s)))
    font_scale = _fit_text(text, frame.shape[1] - int(48 * s), 1.0 * s, thickness)
    cv2.putText(frame, text, (int(24 * s), y0 + int(height * 0.68)), FONT, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return frame


def timeline_height(frame: np.ndarray) -> int:
    """Pixel height used by :func:`draw_timeline` for this frame size."""
    return int(36 * _scale(frame)) + 6


def draw_timeline(
    frame: np.ndarray,
    gt: Sequence[Interval],
    pred: Sequence[Interval],
    window: Interval,
    current: int,
) -> np.ndarray:
    """Two-row bar along the bottom: GT rallies (top row) vs predicted rallies (bottom row).

    ``window`` is the inclusive frame range mapped onto the full frame width and
    ``current`` is drawn as a vertical marker.
    """
    h, w = frame.shape[:2]
    bar_h = timeline_height(frame)
    y0 = h - bar_h
    _shade(frame, y0, h, alpha=0.75)
    lo, hi = window
    span = max(hi - lo + 1, 1)

    def to_x(f: float) -> int:
        return int(round((f - lo) / span * (w - 1)))

    row_h = (bar_h - 6) // 2
    for row, (intervals, colour) in enumerate(((gt, GT_COLOUR), (pred, PRED_COLOUR))):
        ry0 = y0 + 2 + row * (row_h + 2)
        for start, end in intervals:
            if end < lo or start > hi:
                continue
            cv2.rectangle(frame, (to_x(max(start, lo)), ry0), (to_x(min(end + 1, hi + 1)), ry0 + row_h), colour, -1)
        cv2.putText(frame, ("GT", "PRED")[row], (4, ry0 + row_h - 2), FONT, 0.4 * row_h / 16, (255, 255, 255), 1, cv2.LINE_AA)
    if lo <= current <= hi:
        x = to_x(current)
        cv2.line(frame, (x, y0), (x, h - 1), MARKER_COLOUR, max(1, int(round(2 * _scale(frame)))))
    return frame
