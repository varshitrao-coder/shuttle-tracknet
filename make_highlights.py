"""Cut detected rallies out of a full match video and join them into a highlight reel.

Each rally (from the ``<name>_rallies.json`` written by infer.py) is cut with
--pre / --post seconds of padding and labelled "Rally i/N". Optional captions
come from a CSV with columns ``start_frame,end_frame,text`` (e.g. stroke labels)
and are drawn as a lower third. --video2 stacks a synchronised second camera
view side by side (--layout h) or top/bottom (--layout v).

Example:
    python make_highlights.py --video near.mp4 --rallies outputs/near_rallies.json --out highlights.mp4 \\
        --pre 1.0 --post 1.5 --captions strokes.csv --video2 far.mp4 --layout h
"""

from __future__ import annotations

import argparse
from pathlib import Path

from shuttletrack.highlights import LAYOUTS, load_captions, make_highlights
from shuttletrack.io import read_rallies_json
from shuttletrack.video import video_info


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, required=True, help="full match video (main view)")
    p.add_argument("--rallies", type=Path, required=True, help="rally JSON written by infer.py")
    p.add_argument("--out", type=Path, default=Path("highlights.mp4"))
    p.add_argument("--pre", type=float, default=1.0, help="seconds of lead-in before each rally")
    p.add_argument("--post", type=float, default=1.0, help="seconds of run-out after each rally")
    p.add_argument("--min-len", type=float, default=0.0, help="skip rallies shorter than this many seconds")
    p.add_argument("--captions", type=Path, help="CSV: start_frame,end_frame,text")
    p.add_argument("--video2", type=Path, help="synchronised second camera view")
    p.add_argument("--layout", default="h", choices=LAYOUTS, help="h = side by side, v = top/bottom")
    p.add_argument("--offset2", type=int, default=0, help="frame f of --video is frame f+offset2 of --video2")
    p.add_argument("--no-label", action="store_true", help="do not draw 'Rally i/N'")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fps = video_info(args.video).fps
    rallies, _ = read_rallies_json(args.rallies)
    spans = [(r.start, r.end) for r in rallies if r.num_frames >= args.min_len * fps]
    if not spans:
        raise SystemExit("no rallies to cut")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    segments = make_highlights(
        args.video, spans, args.out,
        pre=int(round(args.pre * fps)), post=int(round(args.post * fps)),
        captions=load_captions(args.captions) if args.captions else (),
        second_video=args.video2, layout=args.layout, second_offset=args.offset2, label=not args.no_label,
    )
    frames = sum(s.num_frames for s in segments)
    print(f"{len(segments)} rallies, {frames} frames ({frames / fps:.1f}s) -> {args.out}")


if __name__ == "__main__":
    main()
