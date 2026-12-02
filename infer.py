"""Track the shuttle in a video and segment rallies.

Outputs (in --out-dir, named after the video):
    <name>_raw.csv       per-frame network detections
    <name>_track.csv     cleaned trajectory (with an Interpolated column)
    <name>_rallies.json  rallies with start/end frames and hit frames
    <name>_overlay.mp4   optional visualisation (--overlay)

Example:
    python infer.py --checkpoint runs/exp1/best.pt --video match.mp4 --out-dir outputs --overlay
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from shuttletrack.config import deep_merge, parse_override
from shuttletrack.inference import ShuttlePredictor, load_checkpoint
from shuttletrack.io import write_rallies_json, write_trajectory_csv
from shuttletrack.postprocess import Trajectory, clean_trajectory
from shuttletrack.rally import analyse_rallies
from shuttletrack.video import iter_frames, render_overlay, video_background, video_info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--overlay", action="store_true", help="also render an overlay video")
    p.add_argument("--overlay-ext", default=".mp4", choices=[".mp4", ".avi"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override checkpoint config, e.g. eval.threshold=0.4 or postprocess.max_gap=5")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model, cfg = load_checkpoint(args.checkpoint, args.device)
    for text in args.overrides:
        cfg = deep_merge(cfg, parse_override(text))

    info = video_info(args.video)
    background = video_background(args.video, cfg["data"]["bg_samples"]) if model.use_background else None
    predictor = ShuttlePredictor.from_config(model, cfg, args.device)
    raw = Trajectory.from_detections(predictor.predict(iter_frames(args.video), background))
    track = clean_trajectory(raw, **cfg["postprocess"])
    rallies = analyse_rallies(track, cfg["rally"], cfg["hits"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.video.stem
    write_trajectory_csv(args.out_dir / f"{stem}_raw.csv", raw)
    write_trajectory_csv(args.out_dir / f"{stem}_track.csv", track)
    write_rallies_json(args.out_dir / f"{stem}_rallies.json", rallies, info.fps)
    if args.overlay:
        render_overlay(args.video, args.out_dir / f"{stem}_overlay{args.overlay_ext}", track, rallies, cfg["inference"]["trail"])

    print(f"{len(raw)} frames  detected {int(raw.visible.sum())}  after cleaning {int(track.visible.sum())} "
          f"({int(track.interpolated.sum())} interpolated)  rallies {len(rallies)}  "
          f"hits {sum(len(r.hits) for r in rallies)}  -> {args.out_dir}")


if __name__ == "__main__":
    main()
