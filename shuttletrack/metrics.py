"""Detection metrics at a pixel-distance tolerance.

Follows the per-frame convention used by the TrackNet papers:

* **TP** - shuttle predicted and labelled, within ``tolerance`` pixels.
* **FP** - shuttle predicted but either not labelled or too far away.
* **FN** - shuttle labelled but not predicted.
* **TN** - neither predicted nor labelled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class DetectionCounts:
    """Accumulated confusion counts."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: "DetectionCounts") -> "DetectionCounts":
        return DetectionCounts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total else 0.0

    def to_dict(self) -> dict[str, float]:
        """Counts plus derived metrics."""
        return {
            **asdict(self),
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "accuracy": self.accuracy,
        }


def count_detections(
    pred_xy: np.ndarray,
    pred_visible: np.ndarray,
    gt_xy: np.ndarray,
    gt_visible: np.ndarray,
    tolerance: float = 4.0,
) -> DetectionCounts:
    """Compare per-frame predictions to labels.

    Args:
        pred_xy, gt_xy: ``(N, 2)`` coordinates in the same resolution.
        pred_visible, gt_visible: ``(N,)`` boolean flags.
        tolerance: Maximum Euclidean distance (pixels) for a true positive.
    """
    pred_visible = np.asarray(pred_visible, dtype=bool)
    gt_visible = np.asarray(gt_visible, dtype=bool)
    close = np.linalg.norm(np.asarray(pred_xy, float) - np.asarray(gt_xy, float), axis=-1) <= tolerance
    tp = pred_visible & gt_visible & close
    return DetectionCounts(
        tp=int(tp.sum()),
        fp=int((pred_visible & ~tp).sum()),
        fn=int((gt_visible & ~pred_visible).sum()),
        tn=int((~pred_visible & ~gt_visible).sum()),
    )
