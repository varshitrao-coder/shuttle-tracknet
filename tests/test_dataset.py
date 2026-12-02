from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from shuttletrack.dataset import ShuttleDataset, find_clips
from shuttletrack.heatmap import decode_heatmap, scale_coords

from conftest import FRAME_SIZE, NUM_FRAMES, synthetic_positions

INPUT = (64, 32)  # downscaled (and non-uniformly) from the 128x72 synthetic frames


def test_find_clips(synthetic_split: Path) -> None:
    clips = find_clips(synthetic_split)
    assert len(clips) == 1
    assert clips[0].frame_dir.name == "1_01_00"


def test_item_shapes_and_targets(synthetic_split: Path) -> None:
    ds = ShuttleDataset(find_clips(synthetic_split), seq_len=3, input_size=INPUT, sigma=1.5, use_background=True)
    assert len(ds) == NUM_FRAMES - 2
    item = ds[0]
    assert item["frames"].shape == (12, 32, 64)
    assert item["heatmaps"].shape == (3, 32, 64)
    assert item["frames"].dtype == torch.float32 and 0.0 <= item["frames"].min() <= item["frames"].max() <= 1.0

    xy, _ = synthetic_positions()
    expected = scale_coords(xy[:3], FRAME_SIZE, INPUT)
    np.testing.assert_allclose(item["coords"].numpy(), expected, atol=1e-4)
    for t in range(3):
        det = decode_heatmap(item["heatmaps"][t].numpy(), 0.5)
        assert np.hypot(det.x - expected[t, 0], det.y - expected[t, 1]) < 0.5


def test_invisible_frames_have_empty_targets(synthetic_split: Path) -> None:
    ds = ShuttleDataset(find_clips(synthetic_split), seq_len=3, input_size=INPUT, stride=3)
    item = ds[1]                                  # frames 3, 4, 5; 4 and 5 hidden
    assert item["visible"].tolist() == [True, False, False]
    assert item["heatmaps"][1:].sum() == 0


def test_flip_mirrors_labels_and_pixels(synthetic_split: Path) -> None:
    clips = find_clips(synthetic_split)
    plain = ShuttleDataset(clips, seq_len=3, input_size=INPUT)[0]
    flipped = ShuttleDataset(clips, seq_len=3, input_size=INPUT, augment=True, flip_prob=1.0, jitter=0.0)[0]
    np.testing.assert_allclose(flipped["coords"][:, 0], INPUT[0] - 1 - plain["coords"][:, 0], atol=1e-5)
    torch.testing.assert_close(flipped["frames"], plain["frames"].flip(-1))
    torch.testing.assert_close(flipped["heatmaps"], plain["heatmaps"].flip(-1), atol=1e-5, rtol=0)


def test_dataloader_batches(synthetic_split: Path) -> None:
    ds = ShuttleDataset(find_clips(synthetic_split), seq_len=3, input_size=INPUT, augment=True)
    batch = next(iter(DataLoader(ds, batch_size=4)))
    assert batch["frames"].shape == (4, 9, 32, 64)
    assert batch["visible"].shape == (4, 3)
