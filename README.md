# shuttle-tracknet

**Shuttlecock tracking and rally segmentation for badminton video, built around a TrackNet-style heatmap network.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest%20%7C%20CPU-brightgreen)

A badminton shuttlecock is tiny, often blurred into a streak, and frequently hidden by players or rackets. This
repository is a clean, from-scratch implementation of the full pipeline I have worked on: a TrackNet-style U-Net
predicts a heatmap per frame from a short stack of consecutive frames, the heatmaps are decoded into sub-pixel
positions, the raw track is cleaned with physically motivated gating and gap filling, and the cleaned trajectory is
turned into **rallies** and **hit moments**. Two tools sit on top of the rally output: a **rally-level evaluator**
with an error taxonomy and per-error review clips, and a **highlight-reel builder** that cuts every rally out of a
full match.

It is written to be read: small focused modules, type hints and docstrings throughout, and a test suite that runs
on CPU in seconds using synthetic data only.

---

## Pipeline

```mermaid
flowchart LR
    A[Video] --> B[Frame stacks<br/>N consecutive RGB frames<br/>+ optional median background]
    B --> C[TrackNet U-Net]
    C --> D[Per-frame heatmaps]
    D --> E[Decode<br/>threshold + connected components<br/>+ weighted centroid]
    E --> F[Trajectory cleaning<br/>speed/accel gating, gap<br/>interpolation, smoothing]
    F --> G[Rally segmentation<br/>+ hit detection]
    G --> H[Outputs<br/>CSV track, rally JSON,<br/>overlay video]
    H --> I[Rally evaluation<br/>temporal-IoU matching,<br/>error taxonomy, review clips]
    GT[GT rallies CSV] --> I
    H --> J[Highlight reel<br/>padded rally cuts, Rally i/N,<br/>captions, two-view stacking]
```

| Stage | Module | What it does |
|---|---|---|
| Frame stacks | `shuttletrack/transforms.py`, `dataset.py` | Resize, stack `N` frames channel-wise, optionally append the per-clip median frame (TrackNetV3's background input). |
| Network | `shuttletrack/model.py` | VGG-style encoder/decoder with skip connections; outputs one heatmap per input frame. |
| Targets & decoding | `shuttletrack/heatmap.py` | Gaussian targets from `(x, y, visible)`; heatmap to `(x, y, confidence)` at the original resolution. |
| Cleaning | `shuttletrack/postprocess.py` | Drops motion-inconsistent detections, fills short gaps (flagged `interpolated`), light smoothing. |
| Rallies & hits | `shuttletrack/rally.py` | Hysteresis-thresholded activity signal gives rallies; abrupt vertical-velocity reversals give hits. |
| Training / eval | `train.py`, `evaluate.py`, `shuttletrack/engine.py`, `losses.py`, `metrics.py` | Focal / weighted BCE, AMP, checkpointing, precision/recall/F1 at a pixel tolerance. |
| Inference | `infer.py`, `shuttletrack/inference.py`, `video.py` | Streams a video, writes CSV + rally JSON, optionally renders an overlay with a trajectory trail. |
| Rally evaluation | `evaluate_rallies.py`, `shuttletrack/rally_eval.py`, `review.py` | One-to-one temporal-IoU matching against GT rallies, P/R/F1, boundary errors, matched / missed / partial / split / merged taxonomy, review clips per error. |
| Highlight reels | `make_highlights.py`, `shuttletrack/highlights.py`, `overlay.py` | Cuts each rally with padding, joins them, overlays `Rally i/N` and lower-third captions, optionally stacks a second camera view. |

## Architecture notes

**Network.** `TrackNet(seq_len=3, use_background=True, base_channels=64)` takes a `(B, 3·N [+3], H, W)` tensor and
returns `(B, N, H, W)` logits. The encoder has four stages (2, 2, 3 and 3 conv layers at 64/128/256/512 channels, each
Conv3x3-BN-ReLU) with three max-pooling steps; the decoder mirrors it with nearest-neighbour upsampling and
concatenated skip connections, ending in a 1x1 conv. The default configuration has about 11.3 M parameters;
`base_channels=32` brings that to about 2.8 M. Predicting all `N` frames at once (the TrackNetV2 "multiple-in
multiple-out" idea) means one forward pass per `N` frames at inference time.

**Background frame.** Following TrackNetV3, the per-clip (or per-video) median frame approximates an empty court and
is appended as three extra input channels, which helps separate the moving shuttle from static white court lines.

**Loss.** `HeatmapLoss` implements `-[(1-p)^γ · y · log p + p^γ · (1-y) · log(1-p)]`. With `γ = 2` this is the
weighted BCE from TrackNetV2, which keeps the millions of easy background pixels from swamping the few shuttle pixels;
`γ = 0` gives plain BCE. It is computed in float32 even under AMP.

**Decoding.** Rather than a plain `argmax`, the heatmap is binarised, the connected component with the largest
probability mass is kept, and its probability-weighted centroid is mapped back to the original resolution with a
centre-aligned coordinate transform. This gives sub-pixel positions and ignores small secondary blobs. A unit test
checks the encode/decode round trip is accurate to within 1.5 px at 1280x720.

**Trajectory cleaning.** Detections are scored against a maximum speed (the smaller of incoming and outgoing speed,
so only true spikes are penalised) and a maximum acceleration (deviation from the chord through the two neighbours,
which equals `a·dt₁·dt₂/2` under constant acceleration). The worst offender is removed one at a time so a spike does
not take its neighbours with it. Very short isolated fragments are dropped, gaps up to `max_gap` frames are filled
linearly, and a short moving average smooths each contiguous run.

**Rallies and hits.** Each frame is *active* if the shuttle is visible and moving; a moving average of that signal
is thresholded with hysteresis (`high` to start, `low` to end), boundaries are snapped back to the visible track,
nearby segments are merged and short ones discarded. Inside a rally, a hit is a frame where the mean vertical
velocity before and after it has opposite signs, both large enough to rule out the gentle gravity-driven apex of a
lob, followed by non-maximum suppression.

**What is deliberately not here.** TrackNetV3 adds a learned trajectory-rectification network (InpaintNet), and
TrackNetV4 adds motion-attention maps; this repository uses classical post-processing instead, which is transparent,
easy to tune and fast. Hit detection from vertical velocity alone will miss strokes that change only the horizontal
direction (e.g. some drives and smashes seen from behind); a learned stroke detector would be the natural next step.

## Installation

```bash
git clone https://github.com/varshitrao-coder/shuttle-tracknet.git
cd shuttle-tracknet
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # or: pip install -e .[dev]
```

Install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org) if you want to train on a GPU.

## Data: the Shuttlecock Trajectory Dataset

Training uses the public **Shuttlecock Trajectory Dataset** introduced with TrackNetV2 and redistributed, already
split into frames, by the [TrackNetV3 repository](https://github.com/qaz812345/TrackNetV3) (see its README for the
download link and licence terms). The expected layout is:

```
data/
  train/
    match1/
      frame/1_01_00/0.png, 1.png, ...
      csv/1_01_00_ball.csv          # Frame,Visibility,X,Y (original pixels)
    match2/ ...
  val/  ...                         # e.g. one or more held-out matches moved out of train/
  test/ ...
```

`shuttletrack.dataset.find_clips` discovers every `<match>/csv/<rally>_ball.csv` with a matching
`<match>/frame/<rally>/` folder. Other layouts work by passing `ClipSpec(frame_dir, csv_path)` objects to
`ShuttleDataset` directly. If your copy of the data has only videos, extract frames named `0.png, 1.png, ...` per
rally (for example with OpenCV or `ffmpeg -i rally.mp4 frame/%d.png`, then shift the numbering to start at 0).

## Training

```bash
python train.py --train-root data/train --val-root data/val --out-dir runs/exp1 --amp
```

* All hyper-parameters live in [`configs/default.yaml`](configs/default.yaml); pass `--config my.yaml` or override
  single values with `--set`, e.g. `--set model.seq_len=8 --set train.lr=0.0005 --set model.use_background=false`.
* Training windows use stride 1 with horizontal flip (labels mirrored) and brightness/contrast jitter; validation
  uses non-overlapping windows without augmentation.
* Each epoch logs loss and precision/recall/F1 to stdout and `runs/exp1/metrics.jsonl`, and writes `last.pt` plus
  `best.pt` (best validation F1). `--resume runs/exp1/last.pt` continues a run.
* `--amp` enables float16 mixed precision on CUDA; it is ignored (with a message) on CPU.

## Inference

```bash
python infer.py --checkpoint runs/exp1/best.pt --video match.mp4 --out-dir outputs --overlay
```

Outputs, named after the video:

| File | Content |
|---|---|
| `match_raw.csv` | Per-frame network output: `Frame, Visibility, X, Y, Confidence, Interpolated` |
| `match_track.csv` | Cleaned trajectory, same columns; `Interpolated = 1` marks filled frames |
| `match_rallies.json` | `{"fps": ..., "rallies": [{"start", "end", "hits", "start_time", "end_time", "hit_times"}]}` |
| `match_overlay.mp4` | Video with trajectory trail (green = detected, orange = interpolated), rally label and hit markers |

Post-processing thresholds are in pixels per frame at the video's own resolution, so tune them for your footage,
e.g. `--set postprocess.max_gap=5 --set eval.threshold=0.4 --set rally.min_rally_len=45`.

The library can also be used directly:

```python
from shuttletrack import Trajectory, clean_trajectory, analyse_rallies

track = clean_trajectory(Trajectory.from_arrays(x, y, visible), max_gap=8)
for rally in analyse_rallies(track):
    print(rally.start, rally.end, rally.hits)
```

## Evaluation

```bash
python evaluate.py --checkpoint runs/exp1/best.pt --data-root data/test --out results/test.json
```

Each clip is processed exactly as at inference time, and metrics are reported both for the raw detections and after
trajectory cleaning, so the effect of post-processing is measured rather than assumed. Following the TrackNet papers,
a frame is a **TP** if the shuttle is predicted and labelled within the tolerance (default 4 px at the 512x288 network
resolution), **FP** if it is predicted but absent or too far away, **FN** if it is labelled but not predicted, and **TN**
otherwise.

## Rally evaluation

Frame-level detection metrics say little about whether rallies come out right, so `evaluate_rallies.py` scores the
rally JSON from `infer.py` against hand-labelled rallies:

```bash
python evaluate_rallies.py --gt labels/match_rallies.csv --pred outputs/match_rallies.json \
    --out-dir results/rallies --video match.mp4 --clip-pad 1.5
```

Ground truth is a CSV with columns `rally_id,start_frame,end_frame` (inclusive). Predictions are matched one-to-one
by **temporal IoU** (`--iou 0.5` by default; `--method greedy` takes the best remaining pair, `--method hungarian`
maximises total IoU and needs SciPy: `pip install -e .[eval]`). The report gives:

* **precision / recall / F1** over rallies and the **mean IoU** of matched pairs;
* **boundary errors** of matched rallies (predicted minus GT start and end: mean signed, mean / median / max absolute),
  in frames and, when the frame rate is known, seconds;
* an **error taxonomy** with exactly one category per GT rally:

| Category | Meaning |
|---|---|
| `matched` | one-to-one match with IoU >= threshold |
| `missed` | no prediction overlaps it at all |
| `merged` | a prediction covers it and at least one other GT rally (a short break was bridged) |
| `split` | several predictions lie inside it and together cover most of it (a dropout broke it up) |
| `partial` | overlapped, but never above the threshold ("part-fired": late start, early stop or shifted) |

Every unmatched prediction is a false positive, labelled `spurious` (touches no GT rally) or `fragment` (left over
from a split, merge or partial detection). `--cover` (default 0.5) sets the coverage fraction behind `merged` and
`split`.

It writes `rally_eval.json` and a readable `rally_eval.txt`. With `--video`, it also exports one short clip per
error to `clips/` with a header such as `RALLY FN | GT rally 16 frames 6707-6819 | best IoU 0.31 (partial)` and a
timeline bar along the bottom showing GT rallies (green) against predicted rallies (orange) with the current frame
marked, so each error can be checked by eye without scrubbing through the full match.

## Highlight reels

```bash
python make_highlights.py --video near.mp4 --rallies outputs/near_rallies.json --out highlights.mp4 \
    --pre 1.0 --post 1.5 --captions strokes.csv --video2 far.mp4 --layout h
```

* Each rally is cut with `--pre` / `--post` seconds of padding (clamped to the video; a lead-in never replays frames
  of the previous cut) and the cuts are joined into one video. `--min-len` skips very short rallies.
* Every frame is labelled `Rally i/N` (`--no-label` to disable).
* `--captions` reads a CSV with `start_frame,end_frame,text` in source-video frames (for example stroke labels) and
  draws the active text as a lower-third caption; overlapping captions are joined.
* `--video2` stacks a synchronised second camera (e.g. near and far court views) side by side (`--layout h`) or
  top/bottom (`--layout v`); the second view is resized to match, and `--offset2` corrects a constant frame offset
  between the two recordings.

From Python:

```python
from shuttletrack.highlights import load_captions, make_highlights

make_highlights("match.mp4", [(120, 410), (655, 980)], "reel.mp4", pre=25, post=40,
                captions=load_captions("strokes.csv"))
```

## Results

No trained weights are included in this repository and I have not published numbers for this implementation yet,
so the table below is intentionally empty rather than filled with figures I cannot back up. To reproduce:

1. Download the Shuttlecock Trajectory Dataset and arrange it as described above.
2. `python train.py --train-root data/train --val-root data/val --out-dir runs/exp1 --amp`
3. `python evaluate.py --checkpoint runs/exp1/best.pt --data-root data/test --out results/test.json`
4. Copy `raw` and `cleaned` metrics from `results/test.json` into the table.

| Model | Input | Background | Post-processing | Tolerance | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|---|---|
| TrackNet (this repo), `seq_len=3` | 512x288 | yes | raw | 4 px | – | – | – | – |
| TrackNet (this repo), `seq_len=3` | 512x288 | yes | cleaned | 4 px | – | – | – | – |
| TrackNet (this repo), `seq_len=8` | 512x288 | yes | cleaned | 4 px | – | – | – | – |

Rally-level results (`evaluate_rallies.py`) need hand-labelled rally boundaries for full matches, which the
Shuttlecock Trajectory Dataset does not provide (it is already cut into rallies), so none are reported here either.

For reference values from the original methods, see the TrackNetV2 and TrackNetV3 papers below; note that their
evaluation protocols differ in detail from `evaluate.py`.

## Testing

```bash
python -m pytest -q
```

The suite uses synthetic data only (no downloads, no GPU) and finishes in about a minute on a laptop CPU. It covers:

* model forward shapes for several configurations, gradient flow and loss sanity;
* heatmap encode/decode round trip within 1.5 px at 1280x720, coordinate scaling, largest-blob selection, metrics;
* trajectory cleaning removing injected outliers, filling a short gap, leaving a long gap empty and dropping an isolated false positive;
* rally segmentation and hit detection on a synthetic match (including an occlusion, a gap merge/split case and a lob apex that must *not* count as a hit);
* the dataset on a tiny TrackNetV3-layout folder generated in `tmp_path`, including flip augmentation consistency;
* rally evaluation on hand-made intervals: IoU, greedy vs Hungarian matching, every taxonomy category, metric values,
  report files and review-clip export;
* highlight reels: padded/clamped frame ranges, caption timing lookup, and reels (single and stacked views) cut from a
  synthetic video whose frame brightness encodes the frame index, so the exact frames written can be checked;
* end-to-end smoke tests that run `train.py`, `infer.py`, `evaluate.py`, `evaluate_rallies.py` and
  `make_highlights.py` on tiny synthetic inputs.

## Project structure

```
shuttle-tracknet/
├── shuttletrack/
│   ├── model.py         # TrackNet-style U-Net
│   ├── heatmap.py       # Gaussian targets, heatmap decoding, coordinate scaling
│   ├── postprocess.py   # Trajectory dataclass and cleaning
│   ├── rally.py         # rally segmentation and hit detection
│   ├── rally_eval.py    # temporal-IoU rally matching, metrics, error taxonomy
│   ├── review.py        # per-error review clips with header and timeline
│   ├── highlights.py    # rally highlight reels, captions, two-view stacking
│   ├── overlay.py       # header / label / lower-third / timeline drawing
│   ├── dataset.py       # TrackNet / Shuttlecock Trajectory dataset loader
│   ├── transforms.py    # shared frame preprocessing and augmentation
│   ├── losses.py        # focal / weighted BCE heatmap loss
│   ├── metrics.py       # TP/FP/FN/TN at a pixel tolerance
│   ├── engine.py        # train / validate loops
│   ├── inference.py     # model building, checkpoint loading, streaming predictor
│   ├── video.py         # video reading, median background, overlay rendering
│   ├── io.py            # CSV / JSON readers and writers
│   └── config.py        # defaults, YAML loading, --set overrides
├── configs/default.yaml
├── tests/               # pytest, synthetic data only
├── train.py
├── infer.py
├── evaluate.py
├── evaluate_rallies.py
├── make_highlights.py
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## References

1. Y.-C. Huang, I.-N. Liao, C.-H. Chen, T.-U. İk, W.-C. Peng. **TrackNet: A Deep Learning Network for Tracking
   High-speed and Tiny Objects in Sports Applications.** IEEE International Conference on Advanced Video and Signal
   Based Surveillance (AVSS), 2019. [arXiv:1907.03698](https://arxiv.org/abs/1907.03698)
2. N.-E. Sun et al. **TrackNetV2: Efficient
   Shuttlecock Tracking Network.** International Conference on Pervasive Artificial Intelligence (ICPAI), 2020.
   (Also introduced the Shuttlecock Trajectory Dataset.)
3. Y.-J. Chen, Y.-S. Wang. **TrackNetV3: Enhancing ShuttleCock Tracking with Augmentations and Trajectory
   Rectification.** ACM International Conference on Multimedia in Asia (MMAsia), 2023.
   Code: [github.com/qaz812345/TrackNetV3](https://github.com/qaz812345/TrackNetV3)
4. A. Raj, L. Wang, T. Gedeon. **TrackNetV4: Enhancing Fast Sports Object Tracking with Motion Attention Maps.**
   2024. [arXiv:2409.14543](https://arxiv.org/abs/2409.14543)
5. O. Ronneberger, P. Fischer, T. Brox. **U-Net: Convolutional Networks for Biomedical Image Segmentation.** MICCAI, 2015.
6. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. **Focal Loss for Dense Object Detection.** ICCV, 2017.

This is an independent implementation written from the published papers; it does not contain code from the
repositories above. Please check the dataset's own licence before using it.

## License

[MIT](LICENSE) © 2026 Divya J
