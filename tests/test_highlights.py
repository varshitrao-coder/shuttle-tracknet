"""Highlight reels: segment planning, caption lookup and writing a reel from a synthetic video."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from shuttletrack.highlights import (
    Caption, Segment, caption_at, load_captions, make_highlights, plan_segments, stacked_size,
)
from shuttletrack.io import write_rallies_json
from shuttletrack.rally import Rally

ROOT = Path(__file__).resolve().parents[1]
SIZE = (96, 64)
STEP = 4  # grey level per source frame, so each frame's index can be read back


def numbered_video(path: Path, n: int, size: tuple[int, int] = SIZE, fps: float = 25.0) -> Path:
    """Uniform grey frames whose brightness encodes the frame index (MJPG .avi)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        writer.write(np.full((size[1], size[0], 3), i * STEP, dtype=np.uint8))
    writer.release()
    return path


def read_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def test_plan_segments_padding_and_clamping() -> None:
    segs = plan_segments([(30, 40), (5, 10)], num_frames=50, pre=8, post=12)
    assert segs == [Segment(1, 5, 10, 0, 22), Segment(2, 30, 40, 23, 49)]   # start clamped, lead-in trimmed, end clamped
    assert [s.num_frames for s in segs] == [23, 27]


def test_plan_segments_without_no_repeat_and_without_length() -> None:
    segs = plan_segments([(5, 10), (14, 20)], pre=3, post=3, no_repeat=False)
    assert [(s.clip_start, s.clip_end) for s in segs] == [(2, 13), (11, 23)]
    segs = plan_segments([(5, 10), (11, 20)], pre=3, post=3)
    assert segs[1].clip_start == 11                                        # never trims into the rally itself
    with pytest.raises(ValueError):
        plan_segments([(0, 5)], pre=-1)


def test_caption_lookup(tmp_path: Path) -> None:
    path = tmp_path / "captions.csv"
    path.write_text("start_frame,end_frame,text\n20,29,Smash\n0,9,Serve\n8,12,Net shot\n")
    captions = load_captions(path)
    assert [c.text for c in captions] == ["Serve", "Net shot", "Smash"]
    assert caption_at(captions, 0) == "Serve"
    assert caption_at(captions, 9) == "Serve / Net shot"                   # inclusive end, overlaps joined
    assert caption_at(captions, 13) is None
    assert caption_at(captions, 29) == "Smash" and caption_at(captions, 30) is None
    assert caption_at([Caption(0, 5, "")], 2) is None


def test_stacked_size() -> None:
    assert stacked_size((96, 64), (48, 32), "h") == ((192, 64), (96, 64))
    assert stacked_size((96, 64), (192, 64), "v") == ((96, 96), (96, 32))
    with pytest.raises(ValueError):
        stacked_size((96, 64), (96, 64), "diagonal")


def test_make_highlights_cuts_the_right_frames(tmp_path: Path) -> None:
    video = numbered_video(tmp_path / "match.avi", 60)
    out = tmp_path / "reel.avi"
    segs = make_highlights(video, [(10, 14), (40, 44)], out, pre=2, post=3,
                           captions=[Caption(11, 12, "Smash")])
    expected = [f for s in segs for f in range(s.clip_start, s.clip_end + 1)]
    assert expected == list(range(8, 18)) + list(range(38, 48))

    frames = read_frames(out)
    assert len(frames) == len(expected)
    assert frames[0].shape == (SIZE[1], SIZE[0], 3)
    # The right-hand middle strip is free of overlays: its grey level identifies the source frame.
    levels = [float(f[22:34, 70:90].mean()) for f in frames]
    assert np.allclose(levels, [i * STEP for i in expected], atol=3)
    # The caption is drawn only on source frames 11-12 (reel positions 3-4).
    lower = [float(np.abs(f[38:56, 20:80].astype(int) - lvl).mean()) for f, lvl in zip(frames, levels)]
    assert lower[3] > 5 and lower[4] > 5 and lower[0] < 3 and lower[6] < 3


def test_make_highlights_stacks_two_views(tmp_path: Path) -> None:
    near = numbered_video(tmp_path / "near.avi", 40)
    far = numbered_video(tmp_path / "far.avi", 40, size=(48, 32))
    out = tmp_path / "stacked.avi"
    make_highlights(near, [(10, 19)], out, second_video=far, layout="v", second_offset=5, label=False)
    frames = read_frames(out)
    assert len(frames) == 10 and frames[0].shape == (64 + 64, 96, 3)
    top, bottom = float(frames[0][:64].mean()), float(frames[0][64:].mean())
    assert top == pytest.approx(10 * STEP, abs=3) and bottom == pytest.approx(15 * STEP, abs=3)


def test_make_highlights_cli(tmp_path: Path) -> None:
    video = numbered_video(tmp_path / "match.avi", 60)
    rallies = tmp_path / "rallies.json"
    write_rallies_json(rallies, [Rally(10, 20), Rally(30, 32), Rally(40, 50)], fps=25.0)
    captions = tmp_path / "captions.csv"
    captions.write_text("start_frame,end_frame,text\n12,16,Clear\n")
    out = tmp_path / "reel.avi"
    result = subprocess.run(
        [sys.executable, str(ROOT / "make_highlights.py"), "--video", str(video), "--rallies", str(rallies),
         "--out", str(out), "--pre", "0.2", "--post", "0.2", "--min-len", "0.2", "--captions", str(captions),
         "--video2", str(video), "--layout", "h"],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    frames = read_frames(out)
    assert len(frames) == 2 * (11 + 10) and frames[0].shape == (64, 192, 3)   # 3-frame rally skipped by --min-len
