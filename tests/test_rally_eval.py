"""Rally evaluation: IoU matching, every taxonomy category, metrics, reports and review clips."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from shuttletrack.io import write_rallies_json
from shuttletrack.rally import Rally
from shuttletrack.rally_eval import (
    FRAGMENT, MATCHED, MERGED, MISSED, PARTIAL, SPLIT, SPURIOUS,
    Interval, evaluate_rallies, iou_matrix, load_gt_csv, load_pred_json, match_intervals, temporal_iou, write_reports,
)
from shuttletrack.review import export_review_clips, review_items

ROOT = Path(__file__).resolve().parents[1]

GT = [
    Interval("1", 0, 99),        # matched by p1 (IoU 0.9)
    Interval("2", 200, 299),     # missed: nothing overlaps
    Interval("3", 400, 499),     # partial: p2 overlaps only 30 frames
    Interval("4", 600, 699),     # split into p3 + p4
    Interval("5", 800, 849),     # merged with GT 6 by p5
    Interval("6", 870, 919),     # merged with GT 5 by p5
    Interval("7", 1200, 1299),   # matched by p7 (IoU 100/120)
]
PRED = [
    Interval("1", 10, 99),
    Interval("2", 470, 560),
    Interval("3", 600, 640),
    Interval("4", 660, 699),
    Interval("5", 800, 919),
    Interval("6", 1000, 1050),   # spurious: touches no GT
    Interval("7", 1190, 1309),
]


def test_temporal_iou_inclusive_ranges() -> None:
    a = Interval("a", 0, 9)
    assert temporal_iou(a, a) == 1.0
    assert temporal_iou(a, Interval("b", 5, 14)) == pytest.approx(5 / 15)
    assert temporal_iou(a, Interval("c", 10, 20)) == 0.0
    assert temporal_iou(a, Interval("d", 9, 9)) == pytest.approx(1 / 10)
    with pytest.raises(ValueError):
        Interval("bad", 5, 4)


def test_greedy_and_hungarian_matching() -> None:
    iou = np.array([[0.9, 0.6], [0.7, 0.0]])
    assert match_intervals(iou, 0.5, "greedy") == [(0, 0)]               # takes 0.9 first, GT 1 left over
    assert match_intervals(iou, 0.5, "hungarian") == [(0, 1), (1, 0)]    # maximises total IoU
    assert match_intervals(iou, 0.95) == []
    assert match_intervals(np.zeros((0, 3))) == []
    with pytest.raises(ValueError):
        match_intervals(iou, 0.5, "nope")


def test_matching_is_one_to_one() -> None:
    gt = [Interval("a", 0, 99)]
    pred = [Interval("x", 0, 95), Interval("y", 2, 99)]
    matches = match_intervals(iou_matrix(gt, pred), 0.5)
    assert matches == [(0, 1)]                                          # best IoU wins, the other is unmatched


def test_every_taxonomy_category() -> None:
    report = evaluate_rallies(GT, PRED, threshold=0.5)
    cats = {r.label: r.category for r in report.gt_records}
    assert cats == {"1": MATCHED, "2": MISSED, "3": PARTIAL, "4": SPLIT, "5": MERGED, "6": MERGED, "7": MATCHED}
    assert report.category_counts() == {MATCHED: 2, MISSED: 1, MERGED: 2, SPLIT: 1, PARTIAL: 1}

    by_label = {r.label: r for r in report.gt_records}
    assert by_label["3"].best_iou == pytest.approx(30 / 161, abs=1e-4) and by_label["3"].best_pred == "2"
    assert by_label["4"].overlapping_preds == ["3", "4"]
    assert by_label["2"].best_pred is None and by_label["2"].overlapping_preds == []

    fp = {r.label: r.kind for r in report.fp_records}
    assert fp == {"2": FRAGMENT, "3": FRAGMENT, "4": FRAGMENT, "5": FRAGMENT, "6": SPURIOUS}
    assert report.fp_counts() == {SPURIOUS: 1, FRAGMENT: 4}


def test_merged_into_a_matched_prediction() -> None:
    gt = [Interval("big", 0, 199), Interval("small", 220, 249)]
    pred = [Interval("p", 0, 249)]                                     # IoU with "big" = 200/250
    cats = {r.label: r.category for r in evaluate_rallies(gt, pred).gt_records}
    assert cats == {"big": MATCHED, "small": MERGED}


def test_scattered_fragments_are_partial_not_split() -> None:
    gt = [Interval("g", 0, 99)]
    pred = [Interval("a", 0, 9), Interval("b", 90, 99)]                # pieces cover only 20 % of the GT
    assert evaluate_rallies(gt, pred).gt_records[0].category == PARTIAL


def test_metrics_values() -> None:
    report = evaluate_rallies(GT, PRED, threshold=0.5, fps=25.0)
    m = report.metrics()
    assert (m["tp"], m["fp"], m["fn"]) == (2, 5, 5)
    assert m["precision"] == pytest.approx(2 / 7, abs=1e-4)
    assert m["recall"] == pytest.approx(2 / 7, abs=1e-4)
    assert m["f1"] == pytest.approx(2 / 7, abs=1e-4)
    assert m["mean_iou"] == pytest.approx((0.9 + 100 / 120) / 2, abs=1e-4)
    start, end = m["start_error_frames"], m["end_error_frames"]   # starts: +10, -10   ends: 0, +10
    assert (start["mean_signed"], start["mean_abs"], start["max_abs"]) == (0.0, 10.0, 10.0)
    assert (end["mean_signed"], end["mean_abs"], end["median_abs"]) == (5.0, 5.0, 5.0)
    assert start["mean_abs_s"] == pytest.approx(0.4)


def test_empty_inputs() -> None:
    no_pred = evaluate_rallies(GT[:2], [])
    assert [r.category for r in no_pred.gt_records] == [MISSED, MISSED]
    assert no_pred.metrics()["mean_iou"] is None and no_pred.f1 == 0.0
    no_gt = evaluate_rallies([], PRED[:2])
    assert [r.kind for r in no_gt.fp_records] == [SPURIOUS, SPURIOUS] and no_gt.precision == 0.0


def test_loaders_and_reports(tmp_path: Path) -> None:
    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text("rally_id,start_frame,end_frame\n16,6707,6819\n3,100,200\n")
    gt = load_gt_csv(gt_csv)
    assert [(g.label, g.start, g.end) for g in gt] == [("3", 100, 200), ("16", 6707, 6819)]

    pred_json = tmp_path / "pred.json"
    write_rallies_json(pred_json, [Rally(105, 198, [120]), Rally(6740, 6790)], fps=30.0)
    pred, fps = load_pred_json(pred_json)
    assert fps == 30.0 and [p.label for p in pred] == ["1", "2"]

    report = evaluate_rallies(gt, pred, fps=fps)
    json_path, text_path = write_reports(report, tmp_path / "out")
    data = json.loads(json_path.read_text())
    assert data["gt_categories"][MATCHED] == 1 and data["gt_categories"][PARTIAL] == 1
    text = text_path.read_text()
    assert "precision" in text and "GT   16 frames 6707-6819" in text


def _numbered_video(path: Path, n: int, size: tuple[int, int] = (96, 64), fps: float = 25.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        writer.write(np.full((size[1], size[0], 3), (i * 3) % 256, dtype=np.uint8))
    writer.release()
    return path


def test_review_clips(tmp_path: Path) -> None:
    gt = [Interval("1", 5, 20), Interval("2", 40, 55)]
    pred = [Interval("1", 6, 20), Interval("2", 70, 80)]
    report = evaluate_rallies(gt, pred)
    items = review_items(report)
    assert [it.header for it in items] == [
        "RALLY FN | GT rally 2 frames 40-55 | best IoU 0.00 (missed)",
        "RALLY FP | pred rally 2 frames 70-80 | best IoU 0.00 (spurious)",
    ]
    video = _numbered_video(tmp_path / "match.avi", 90)
    clips = export_review_clips(video, report, gt, pred, tmp_path / "clips", pad=10, ext=".avi")
    assert len(clips) == 2
    counts = [int(cv2.VideoCapture(str(c)).get(cv2.CAP_PROP_FRAME_COUNT)) for c in clips]
    assert counts == [16 + 20, 11 + 19]                                # second clip clamped at the last frame


def test_evaluate_rallies_cli(tmp_path: Path) -> None:
    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text("rally_id,start_frame,end_frame\n1,5,20\n2,40,55\n")
    pred_json = tmp_path / "pred.json"
    write_rallies_json(pred_json, [Rally(6, 20), Rally(70, 80)], fps=25.0)
    video = _numbered_video(tmp_path / "match.avi", 90)
    result = subprocess.run(
        [sys.executable, str(ROOT / "evaluate_rallies.py"), "--gt", str(gt_csv), "--pred", str(pred_json),
         "--out-dir", str(tmp_path / "out"), "--video", str(video), "--clip-pad", "0.2", "--clip-ext", ".avi"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "out" / "rally_eval.json").read_text())["metrics"]["tp"] == 1
    assert len(list((tmp_path / "out" / "clips").glob("*.avi"))) == 2
