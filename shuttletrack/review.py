"""Short review clips for each rally-detection error, for fast visual triage.

Every non-matched GT rally (a false negative of any category) and every
false-positive prediction gets its own clip, padded on both sides, with a
header naming the error and a timeline bar comparing GT and predicted rallies
around it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .overlay import draw_header, draw_timeline
from .rally_eval import MATCHED, Interval, RallyEvalReport
from .video import FrameReader, open_writer, video_info


@dataclass(frozen=True)
class ReviewItem:
    """One error to export: the header text and the frame range it concerns."""

    name: str
    header: str
    start: int
    end: int


def review_items(report: RallyEvalReport) -> list[ReviewItem]:
    """Errors from a report, in temporal order, with their overlay header text."""
    items = []
    for r in report.gt_records:
        if r.category == MATCHED:
            continue
        items.append(ReviewItem(
            name=f"fn_{r.category}_gt{r.label}_{r.start}-{r.end}",
            header=f"RALLY FN | GT rally {r.label} frames {r.start}-{r.end} | best IoU {r.best_iou:.2f} ({r.category})",
            start=r.start, end=r.end,
        ))
    for r in report.fp_records:
        items.append(ReviewItem(
            name=f"fp_{r.kind}_pred{r.label}_{r.start}-{r.end}",
            header=f"RALLY FP | pred rally {r.label} frames {r.start}-{r.end} | best IoU {r.best_iou:.2f} ({r.kind})",
            start=r.start, end=r.end,
        ))
    return sorted(items, key=lambda it: it.start)


def export_review_clips(
    video: Path | str,
    report: RallyEvalReport,
    gt: Sequence[Interval],
    pred: Sequence[Interval],
    out_dir: Path | str,
    *,
    pad: int = 45,
    ext: str = ".mp4",
) -> list[Path]:
    """Write one clip per error into ``out_dir`` and return their paths.

    Args:
        video: The full match video the rallies refer to.
        report: Output of :func:`shuttletrack.rally_eval.evaluate_rallies` for ``gt`` and ``pred``.
        gt: Ground-truth rallies (drawn in the timeline's top row).
        pred: Predicted rallies (drawn in the bottom row).
        out_dir: Destination folder (created if needed).
        pad: Frames of context before and after each error.
        ext: ``.mp4`` (mp4v) or ``.avi`` (MJPG).
    """
    info = video_info(video)
    last = info.num_frames - 1 if info.num_frames > 0 else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_spans, pred_spans = [g.span for g in gt], [p.span for p in pred]

    paths = []
    with FrameReader(video) as reader:
        for k, item in enumerate(review_items(report), 1):
            lo = max(0, item.start - pad)
            hi = item.end + pad if last is None else min(last, item.end + pad)
            context = (hi - lo + 1) // 2           # timeline also shows what surrounds the clip
            window = (lo - context, hi + context)
            path = out_dir / f"{k:03d}_{item.name}{ext}"
            writer = open_writer(path, info.fps, info.size)
            try:
                for frame_idx, frame in enumerate(reader.read_range(lo, hi), lo):
                    draw_header(frame, item.header)
                    draw_timeline(frame, gt_spans, pred_spans, window, frame_idx)
                    writer.write(frame)
            finally:
                writer.release()
            paths.append(path)
    return paths
