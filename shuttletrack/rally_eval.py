"""Rally-level evaluation: temporal-IoU matching, metrics and an error taxonomy.

Predicted rallies are matched one-to-one to ground-truth rallies by temporal
IoU (inclusive frame ranges). A match counts as a true positive when its IoU
reaches ``threshold``. Every ground-truth rally is then given one category:

* ``matched`` - has a one-to-one match.
* ``missed``  - no prediction overlaps it at all.
* ``merged``  - a prediction covers it *and* at least one other GT rally
  (e.g. two rallies with a short break fused into one detection).
* ``split``   - several predictions lie inside it and together cover most of it
  (a dropout broke one rally into pieces).
* ``partial`` - it is overlapped, but never well enough ("part-fired": the
  detection started late, stopped early or is badly shifted).

Unmatched predictions are false positives, labelled ``spurious`` when they
touch no GT rally and ``fragment`` when they overlap one (the leftovers of
split, merged or partial cases). The categories are checked in the order
listed, so each GT rally gets exactly one.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .io import read_rallies_json

MATCHED, MISSED, MERGED, SPLIT, PARTIAL = "matched", "missed", "merged", "split", "partial"
CATEGORIES = (MATCHED, MISSED, MERGED, SPLIT, PARTIAL)
SPURIOUS, FRAGMENT = "spurious", "fragment"


@dataclass(frozen=True)
class Interval:
    """A labelled inclusive frame range."""

    label: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"rally {self.label}: end frame {self.end} < start frame {self.start}")

    @property
    def length(self) -> int:
        return self.end - self.start + 1

    @property
    def span(self) -> tuple[int, int]:
        return self.start, self.end


def overlap(a: Interval, b: Interval) -> int:
    """Number of frames shared by two inclusive ranges."""
    return max(0, min(a.end, b.end) - max(a.start, b.start) + 1)


def temporal_iou(a: Interval, b: Interval) -> float:
    """Intersection over union of two inclusive frame ranges."""
    inter = overlap(a, b)
    return inter / (a.length + b.length - inter) if inter else 0.0


def iou_matrix(gt: Sequence[Interval], pred: Sequence[Interval]) -> np.ndarray:
    """``(len(gt), len(pred))`` matrix of temporal IoUs."""
    return np.array([[temporal_iou(g, p) for p in pred] for g in gt], dtype=np.float64).reshape(len(gt), len(pred))


def match_intervals(iou: np.ndarray, threshold: float = 0.5, method: str = "greedy") -> list[tuple[int, int]]:
    """One-to-one ``(gt_index, pred_index)`` matches with IoU >= ``threshold``.

    ``greedy`` repeatedly takes the highest remaining IoU pair; ``hungarian``
    maximises the total IoU (needs SciPy). Both return pairs sorted by GT index.
    """
    if iou.size == 0:
        return []
    if method == "greedy":
        pairs = sorted(zip(*np.nonzero(iou >= threshold)), key=lambda ij: (-iou[ij], ij))
        used_g: set[int] = set()
        used_p: set[int] = set()
        matches = []
        for i, j in pairs:
            if i not in used_g and j not in used_p:
                used_g.add(int(i))
                used_p.add(int(j))
                matches.append((int(i), int(j)))
    elif method == "hungarian":
        try:
            from scipy.optimize import linear_sum_assignment
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError("method='hungarian' needs SciPy; use method='greedy' or pip install scipy") from exc
        rows, cols = linear_sum_assignment(-iou)
        matches = [(int(i), int(j)) for i, j in zip(rows, cols) if iou[i, j] >= threshold]
    else:
        raise ValueError(f"unknown matching method {method!r}; expected 'greedy' or 'hungarian'")
    return sorted(matches)


@dataclass
class GTRecord:
    """Evaluation outcome for one ground-truth rally."""

    label: str
    start: int
    end: int
    category: str
    best_iou: float
    best_pred: str | None
    matched_pred: str | None = None
    overlapping_preds: list[str] = field(default_factory=list)
    start_error: int | None = None   # predicted start - GT start (frames), matched only
    end_error: int | None = None     # predicted end - GT end (frames), matched only


@dataclass
class FPRecord:
    """An unmatched (false-positive) predicted rally."""

    label: str
    start: int
    end: int
    kind: str
    best_iou: float
    best_gt: str | None


def _boundary_stats(errors: Sequence[int], fps: float | None) -> dict:
    if not errors:
        return {"mean_signed": None, "mean_abs": None, "median_abs": None, "max_abs": None}
    e = np.asarray(errors, dtype=np.float64)
    stats = {
        "mean_signed": float(e.mean()),
        "mean_abs": float(np.abs(e).mean()),
        "median_abs": float(np.median(np.abs(e))),
        "max_abs": float(np.abs(e).max()),
    }
    if fps:
        stats.update({f"{k}_s": round(v / fps, 3) for k, v in list(stats.items())})
    return {k: round(v, 3) for k, v in stats.items()}


@dataclass
class RallyEvalReport:
    """Matches, metrics and error taxonomy for one GT/prediction pair of rally lists."""

    threshold: float
    method: str
    fps: float | None
    num_gt: int
    num_pred: int
    gt_records: list[GTRecord]
    fp_records: list[FPRecord]

    @property
    def tp(self) -> int:
        return sum(r.category == MATCHED for r in self.gt_records)

    @property
    def precision(self) -> float:
        return self.tp / self.num_pred if self.num_pred else 0.0

    @property
    def recall(self) -> float:
        return self.tp / self.num_gt if self.num_gt else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    @property
    def mean_iou(self) -> float | None:
        ious = [r.best_iou for r in self.gt_records if r.category == MATCHED]
        return float(np.mean(ious)) if ious else None

    def category_counts(self) -> dict[str, int]:
        return {c: sum(r.category == c for r in self.gt_records) for c in CATEGORIES}

    def fp_counts(self) -> dict[str, int]:
        return {k: sum(r.kind == k for r in self.fp_records) for k in (SPURIOUS, FRAGMENT)}

    def metrics(self) -> dict:
        matched = [r for r in self.gt_records if r.category == MATCHED]
        mean_iou = self.mean_iou
        return {
            "tp": self.tp,
            "fp": len(self.fp_records),
            "fn": self.num_gt - self.tp,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "mean_iou": None if mean_iou is None else round(mean_iou, 4),
            "start_error_frames": _boundary_stats([r.start_error for r in matched], self.fps),
            "end_error_frames": _boundary_stats([r.end_error for r in matched], self.fps),
        }

    def to_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "method": self.method,
            "fps": self.fps,
            "num_gt": self.num_gt,
            "num_pred": self.num_pred,
            "metrics": self.metrics(),
            "gt_categories": self.category_counts(),
            "fp_kinds": self.fp_counts(),
            "gt_rallies": [asdict(r) for r in self.gt_records],
            "false_positives": [asdict(r) for r in self.fp_records],
        }

    def format_text(self) -> str:
        """Human-readable summary followed by one line per error."""
        m = self.metrics()

        def t(frame: int) -> str:
            return f" ({frame / self.fps:.2f}s)" if self.fps else ""

        def fmt_stats(name: str, s: dict) -> str:
            if s["mean_abs"] is None:
                return f"  {name}: n/a"
            secs = f"  [{s['mean_abs_s']:.3f}s mean abs]" if self.fps else ""
            return (f"  {name}: mean {s['mean_signed']:+.1f}  mean|.| {s['mean_abs']:.1f}  "
                    f"median|.| {s['median_abs']:.1f}  max|.| {s['max_abs']:.0f} frames{secs}")

        lines = [
            f"Rally evaluation (temporal IoU >= {self.threshold}, {self.method} matching)",
            f"  GT rallies {self.num_gt}   predicted {self.num_pred}   TP {m['tp']}  FP {m['fp']}  FN {m['fn']}",
            f"  precision {m['precision']:.3f}   recall {m['recall']:.3f}   F1 {m['f1']:.3f}   "
            f"mean IoU of matches {'n/a' if m['mean_iou'] is None else format(m['mean_iou'], '.3f')}",
            "Boundary errors (predicted - GT, matched rallies):",
            fmt_stats("start", m["start_error_frames"]),
            fmt_stats("end  ", m["end_error_frames"]),
            "GT categories: " + "  ".join(f"{k} {v}" for k, v in self.category_counts().items()),
            "False positives: " + "  ".join(f"{k} {v}" for k, v in self.fp_counts().items()),
        ]
        errors = [r for r in self.gt_records if r.category != MATCHED]
        if errors:
            lines.append("Missed / mis-detected GT rallies:")
            for r in errors:
                preds = f" preds [{', '.join(r.overlapping_preds)}]" if r.overlapping_preds else ""
                lines.append(f"  GT {r.label:>4} frames {r.start}-{r.end}{t(r.start)}  {r.category:<8} "
                             f"best IoU {r.best_iou:.2f}{preds}")
        if self.fp_records:
            lines.append("False-positive predictions:")
            for r in self.fp_records:
                gt = f" (best GT {r.best_gt})" if r.best_gt else ""
                lines.append(f"  pred {r.label:>4} frames {r.start}-{r.end}{t(r.start)}  {r.kind:<8} "
                             f"best IoU {r.best_iou:.2f}{gt}")
        return "\n".join(lines)


def evaluate_rallies(
    gt: Sequence[Interval],
    pred: Sequence[Interval],
    *,
    threshold: float = 0.5,
    method: str = "greedy",
    cover: float = 0.5,
    fps: float | None = None,
) -> RallyEvalReport:
    """Match predictions to GT rallies and classify every error.

    Args:
        gt: Ground-truth rallies.
        pred: Predicted rallies.
        threshold: Minimum temporal IoU for a true-positive match.
        method: ``"greedy"`` or ``"hungarian"`` one-to-one matching.
        cover: Fraction used by the taxonomy: a prediction *covers* a GT rally
            when it overlaps at least this fraction of the GT (``merged``), and
            *lies inside* it when at least this fraction of the prediction
            overlaps it (``split``, which also needs the pieces to cover this
            fraction of the GT together).
        fps: Frame rate, used to also report boundary errors in seconds.
    """
    iou = iou_matrix(gt, pred)
    matches = dict(match_intervals(iou, threshold, method))
    matched_preds = set(matches.values())
    inter = np.array([[overlap(g, p) for p in pred] for g in gt], dtype=np.float64).reshape(len(gt), len(pred))
    gt_len = np.array([g.length for g in gt], dtype=np.float64)
    pred_len = np.array([p.length for p in pred], dtype=np.float64)
    covers = inter >= cover * gt_len[:, None]       # covers[i, j]: pred j covers GT i
    inside = inter >= cover * pred_len[None, :]     # inside[i, j]: pred j lies inside GT i

    records = []
    for i, g in enumerate(gt):
        touching = [j for j in range(len(pred)) if inter[i, j] > 0]
        best = int(np.argmax(iou[i])) if len(pred) else None
        best_iou = float(iou[i, best]) if best is not None else 0.0
        rec = GTRecord(g.label, g.start, g.end, PARTIAL, round(best_iou, 4),
                       pred[best].label if best is not None and best_iou > 0 else None,
                       overlapping_preds=[pred[j].label for j in touching])
        if i in matches:
            j = matches[i]
            rec.category, rec.matched_pred, rec.best_iou = MATCHED, pred[j].label, round(float(iou[i, j]), 4)
            rec.start_error, rec.end_error = pred[j].start - g.start, pred[j].end - g.end
        elif not touching:
            rec.category = MISSED
        elif any(covers[i, j] and covers[:, j].sum() >= 2 for j in touching):
            rec.category = MERGED
        else:
            pieces = [j for j in touching if inside[i, j]]
            union = np.zeros(g.length, dtype=bool)
            for j in pieces:
                union[max(pred[j].start, g.start) - g.start : min(pred[j].end, g.end) - g.start + 1] = True
            if len(pieces) >= 2 and union.mean() >= cover:
                rec.category = SPLIT
        records.append(rec)

    fps_records = []
    for j, p in enumerate(pred):
        if j in matched_preds:
            continue
        best = int(np.argmax(iou[:, j])) if len(gt) else None
        best_iou = float(iou[best, j]) if best is not None else 0.0
        touches = len(gt) > 0 and bool(inter[:, j].any())
        fps_records.append(FPRecord(p.label, p.start, p.end, FRAGMENT if touches else SPURIOUS, round(best_iou, 4),
                                    gt[best].label if touches and best is not None else None))

    return RallyEvalReport(threshold, method, fps, len(gt), len(pred), records, fps_records)


def load_gt_csv(path: Path | str) -> list[Interval]:
    """Read ground-truth rallies from a CSV with columns ``rally_id,start_frame,end_frame``."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = {"rally_id", "start_frame", "end_frame"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {sorted(missing)}")
        rows = [Interval(row["rally_id"].strip(), int(row["start_frame"]), int(row["end_frame"])) for row in reader]
    return sorted(rows, key=lambda r: r.start)


def load_pred_json(path: Path | str) -> tuple[list[Interval], float | None]:
    """Read predicted rallies from the ``*_rallies.json`` written by ``infer.py``; labels are 1-based."""
    rallies, fps = read_rallies_json(path)
    return [Interval(str(k), r.start, r.end) for k, r in enumerate(rallies, 1)], fps


def write_reports(report: RallyEvalReport, out_dir: Path | str, stem: str = "rally_eval") -> tuple[Path, Path]:
    """Write ``<stem>.json`` and ``<stem>.txt`` into ``out_dir``; returns both paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, text_path = out_dir / f"{stem}.json", out_dir / f"{stem}.txt"
    json_path.write_text(json.dumps(report.to_dict(), indent=2))
    text_path.write_text(report.format_text() + "\n")
    return json_path, text_path
