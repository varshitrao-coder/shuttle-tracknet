"""Rally highlight reels: cut detected rallies from a full match and join them.

Each rally is cut with configurable pre/post padding, labelled ``Rally i/N``
and optionally captioned with per-frame-range text (e.g. stroke labels) shown
as a lower third. A second, synchronised camera view (near/far court) can be
stacked side by side or top/bottom.
"""

from __future__ import annotations

import csv
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .heatmap import Size
from .overlay import draw_label, draw_lower_third
from .video import FrameReader, open_writer, video_info

LAYOUTS = ("h", "v")  # side by side, top/bottom


@dataclass(frozen=True)
class Segment:
    """One rally in the reel: the rally's own frames and the padded range actually cut."""

    index: int          # 1-based position in the reel
    rally_start: int
    rally_end: int
    clip_start: int
    clip_end: int

    @property
    def num_frames(self) -> int:
        return self.clip_end - self.clip_start + 1


@dataclass(frozen=True)
class Caption:
    """Text shown while the source frame is within ``[start, end]`` (inclusive)."""

    start: int
    end: int
    text: str


def plan_segments(
    rallies: Sequence[tuple[int, int]],
    num_frames: int | None = None,
    pre: int = 0,
    post: int = 0,
    no_repeat: bool = True,
) -> list[Segment]:
    """Padded, clamped source frame ranges for each rally, in temporal order.

    Args:
        rallies: Inclusive ``(start, end)`` rally ranges.
        num_frames: Length of the source video; ranges are clamped to it when given.
        pre: Frames of lead-in before each rally.
        post: Frames of run-out after each rally.
        no_repeat: Trim a segment's lead-in so it does not replay frames already
            used by the previous segment (the rally itself is never trimmed).
    """
    if pre < 0 or post < 0:
        raise ValueError("padding must be non-negative")
    ordered = sorted(rallies)
    segments: list[Segment] = []
    for start, end in ordered:
        lo, hi = max(0, start - pre), end + post
        if num_frames is not None:
            hi = min(hi, num_frames - 1)
        if no_repeat and segments:
            lo = max(lo, min(segments[-1].clip_end + 1, start))
        if hi >= lo:
            segments.append(Segment(len(segments) + 1, start, end, lo, hi))
    return segments


def load_captions(path: Path | str) -> list[Caption]:
    """Read captions from a CSV with columns ``start_frame,end_frame,text``."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"start_frame", "end_frame", "text"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
        captions = [Caption(int(r["start_frame"]), int(r["end_frame"]), r["text"].strip()) for r in reader]
    return sorted(captions, key=lambda c: (c.start, c.end))


def caption_at(captions: Sequence[Caption], frame: int) -> str | None:
    """Text active at source ``frame``; overlapping captions are joined in start order, ``None`` if none."""
    active = [c.text for c in captions if c.start <= frame <= c.end and c.text]
    return " / ".join(active) if active else None


def stacked_size(main: Size, second: Size, layout: str) -> tuple[Size, Size]:
    """``(output_size, resized_second_size)`` when stacking a second view next to/below the main one.

    The second view is resized (aspect preserved) to the main view's height for
    ``"h"`` or width for ``"v"``.
    """
    (w1, h1), (w2, h2) = main, second
    if layout == "h":
        second_size = (max(1, round(w2 * h1 / h2)), h1)
        return (w1 + second_size[0], h1), second_size
    if layout == "v":
        second_size = (w1, max(1, round(h2 * w1 / w2)))
        return (w1, h1 + second_size[1]), second_size
    raise ValueError(f"unknown layout {layout!r}; expected one of {LAYOUTS}")


def stack_views(main: np.ndarray, second: np.ndarray | None, layout: str, second_size: Size) -> np.ndarray:
    """Combine two BGR frames; a missing second frame (``None``) is drawn black."""
    if second is None:
        second = np.zeros((second_size[1], second_size[0], 3), dtype=np.uint8)
    elif (second.shape[1], second.shape[0]) != second_size:
        second = cv2.resize(second, second_size, interpolation=cv2.INTER_AREA)
    return np.hstack([main, second]) if layout == "h" else np.vstack([main, second])


def make_highlights(
    video: Path | str,
    rallies: Sequence[tuple[int, int]],
    out: Path | str,
    *,
    pre: int = 0,
    post: int = 0,
    captions: Sequence[Caption] = (),
    second_video: Path | str | None = None,
    layout: str = "h",
    second_offset: int = 0,
    label: bool = True,
) -> list[Segment]:
    """Write a highlight reel of ``rallies`` from ``video`` to ``out`` and return the segments cut.

    Args:
        video: Full match video (main view).
        rallies: Inclusive ``(start, end)`` rally ranges in ``video`` frames.
        out: Output path (``.mp4`` uses mp4v, ``.avi`` MJPG).
        pre: Lead-in frames before each rally.
        post: Run-out frames after each rally.
        captions: Text keyed by source frame range, drawn as a lower third.
        second_video: Optional synchronised second camera view.
        layout: ``"h"`` (side by side) or ``"v"`` (top/bottom) for the second view.
        second_offset: Frame ``f`` of the main video corresponds to frame
            ``f + second_offset`` of the second video.
        label: Draw ``Rally i/N`` in the top-left corner.
    """
    info = video_info(video)
    segments = plan_segments(rallies, info.num_frames or None, pre, post)
    if not segments:
        raise ValueError("no rallies to cut")
    out_size, second_size = info.size, info.size
    if second_video is not None:
        out_size, second_size = stacked_size(info.size, video_info(second_video).size, layout)

    total = len(segments)
    with ExitStack() as stack:
        main_reader = stack.enter_context(FrameReader(video))
        second_reader = stack.enter_context(FrameReader(second_video)) if second_video is not None else None
        writer = open_writer(out, info.fps, out_size)
        stack.callback(writer.release)
        for seg in segments:
            second_frames = None
            if second_reader is not None:
                lo2 = seg.clip_start + second_offset
                second_frames = second_reader.read_range(max(lo2, 0), seg.clip_end + second_offset)
                lead_blank = max(0, -lo2)        # second view starts later than the main one
            for frame_idx, frame in enumerate(main_reader.read_range(seg.clip_start, seg.clip_end), seg.clip_start):
                if second_frames is not None:
                    other = None
                    if lead_blank > 0:
                        lead_blank -= 1
                    else:
                        other = next(second_frames, None)
                    frame = stack_views(frame, other, layout, second_size)
                if label:
                    draw_label(frame, f"Rally {seg.index}/{total}")
                text = caption_at(captions, frame_idx)
                if text:
                    draw_lower_third(frame, text)
                writer.write(frame)
    return segments
