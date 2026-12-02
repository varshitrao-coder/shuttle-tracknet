"""Evaluate a checkpoint on a labelled split, before and after trajectory cleaning.

Each clip is processed sequentially exactly as at inference time. Predictions
and labels are compared at the network input resolution so that the pixel
tolerance matches the one used during training.

Example:
    python evaluate.py --checkpoint runs/exp1/best.pt --data-root data/test --out results/test.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from shuttletrack.config import deep_merge, input_size, parse_override
from shuttletrack.dataset import find_clips, load_clip, median_background, read_rgb
from shuttletrack.heatmap import scale_coords
from shuttletrack.inference import ShuttlePredictor, load_checkpoint
from shuttletrack.metrics import DetectionCounts, count_detections
from shuttletrack.postprocess import Trajectory, clean_trajectory


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="split folder in TrackNetV3 layout")
    p.add_argument("--out", type=Path, help="optional JSON file for the metrics")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override checkpoint config, e.g. eval.tolerance=6")
    return p.parse_args()


def score(traj: Trajectory, gt_xy: np.ndarray, gt_vis: np.ndarray, src_size, dst_size, tol: float) -> DetectionCounts:
    pred_xy = scale_coords(np.stack([traj.x, traj.y], axis=1), src_size, dst_size)
    return count_detections(pred_xy, traj.visible, scale_coords(gt_xy, src_size, dst_size), gt_vis, tol)


def main() -> None:
    args = parse_args()
    model, cfg = load_checkpoint(args.checkpoint, args.device)
    for text in args.overrides:
        cfg = deep_merge(cfg, parse_override(text))
    clips = find_clips(args.data_root)
    if not clips:
        raise SystemExit(f"no clips found under {args.data_root}")

    predictor = ShuttlePredictor.from_config(model, cfg, args.device)
    size, tol = input_size(cfg), cfg["eval"]["tolerance"]
    raw_counts, clean_counts = DetectionCounts(), DetectionCounts()
    for spec in clips:
        clip = load_clip(spec)
        bg = median_background(clip.frames, clip.size, cfg["data"]["bg_samples"]) if model.use_background else None
        raw = Trajectory.from_detections(predictor.predict((read_rgb(p) for p in clip.frames), bg))
        clean = clean_trajectory(raw, **cfg["postprocess"])
        raw_counts += score(raw, clip.xy, clip.visible, clip.size, size, tol)
        clean_counts += score(clean, clip.xy, clip.visible, clip.size, size, tol)

    results = {"clips": len(clips), "tolerance_px": tol, "raw": raw_counts.to_dict(), "cleaned": clean_counts.to_dict()}
    print(json.dumps(results, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
