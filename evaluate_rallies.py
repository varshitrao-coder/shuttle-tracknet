"""Evaluate detected rallies against ground truth with temporal-IoU matching.

Ground truth is a CSV with columns ``rally_id,start_frame,end_frame``;
predictions are the ``<name>_rallies.json`` written by infer.py. Writes
``<stem>.json`` and ``<stem>.txt`` to --out-dir and, with --video, one short
review clip per error (missed / partial / split / merged GT rallies and false
positives) with a header and a GT-vs-predicted timeline bar.

Example:
    python evaluate_rallies.py --gt labels/match_rallies.csv --pred outputs/match_rallies.json \\
        --out-dir results/rallies --video match.mp4 --clip-pad 2.0
"""

from __future__ import annotations

import argparse
from pathlib import Path

from shuttletrack.rally_eval import evaluate_rallies, load_gt_csv, load_pred_json, write_reports
from shuttletrack.review import export_review_clips


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gt", type=Path, required=True, help="CSV: rally_id,start_frame,end_frame")
    p.add_argument("--pred", type=Path, required=True, help="rally JSON written by infer.py")
    p.add_argument("--out-dir", type=Path, default=Path("results/rallies"))
    p.add_argument("--stem", default="rally_eval", help="report file name stem")
    p.add_argument("--iou", type=float, default=0.5, help="temporal IoU threshold for a true positive")
    p.add_argument("--method", default="greedy", choices=["greedy", "hungarian"])
    p.add_argument("--cover", type=float, default=0.5, help="coverage fraction used by the split/merged taxonomy")
    p.add_argument("--fps", type=float, help="frame rate (default: taken from the prediction JSON)")
    p.add_argument("--video", type=Path, help="match video; if given, export a review clip per error")
    p.add_argument("--clip-pad", type=float, default=1.5, help="seconds of context around each error clip")
    p.add_argument("--clip-ext", default=".mp4", choices=[".mp4", ".avi"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    gt = load_gt_csv(args.gt)
    pred, pred_fps = load_pred_json(args.pred)
    fps = args.fps or pred_fps
    report = evaluate_rallies(gt, pred, threshold=args.iou, method=args.method, cover=args.cover, fps=fps)
    json_path, text_path = write_reports(report, args.out_dir, args.stem)
    print(report.format_text())
    print(f"-> {json_path}, {text_path}")
    if args.video:
        pad = int(round(args.clip_pad * (fps or 30.0)))
        clips = export_review_clips(args.video, report, gt, pred, args.out_dir / "clips", pad=pad, ext=args.clip_ext)
        print(f"{len(clips)} review clip(s) -> {args.out_dir / 'clips'}")


if __name__ == "__main__":
    main()
