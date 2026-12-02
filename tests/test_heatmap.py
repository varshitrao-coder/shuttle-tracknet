import numpy as np
import pytest

from shuttletrack.heatmap import decode_heatmap, gaussian_heatmap, make_targets, scale_coords
from shuttletrack.metrics import count_detections

ORIGINAL = (1280, 720)
HEATMAP = (512, 288)


@pytest.mark.parametrize("x,y", [(640.0, 360.0), (101.3, 57.8), (1203.7, 650.2), (15.0, 700.0)])
def test_encode_decode_round_trip(x: float, y: float) -> None:
    hx, hy = scale_coords(np.array([x, y]), ORIGINAL, HEATMAP)
    heatmap = gaussian_heatmap(HEATMAP, hx, hy, sigma=2.5)
    det = decode_heatmap(heatmap, threshold=0.5, output_size=ORIGINAL)
    assert det.visible
    assert np.hypot(det.x - x, det.y - y) < 1.5
    assert det.confidence > 0.5


def test_scale_coords_is_invertible() -> None:
    xy = np.array([[0.0, 0.0], [1279.0, 719.0], [333.3, 222.2]])
    back = scale_coords(scale_coords(xy, ORIGINAL, HEATMAP), HEATMAP, ORIGINAL)
    np.testing.assert_allclose(back, xy, atol=1e-9)


def test_decode_empty_heatmap_is_invisible() -> None:
    det = decode_heatmap(np.full((32, 64), 0.1, dtype=np.float32), threshold=0.5)
    assert not det.visible


def test_decode_picks_largest_blob() -> None:
    heatmap = np.maximum(gaussian_heatmap((64, 32), 10, 10, 3.0), 0.6 * gaussian_heatmap((64, 32), 50, 20, 1.0))
    det = decode_heatmap(heatmap, threshold=0.5)
    assert np.hypot(det.x - 10, det.y - 10) < 0.5


def test_make_targets_zeroes_invisible_frames() -> None:
    targets = make_targets(np.array([[5.0, 5.0], [9.0, 3.0]]), np.array([True, False]), (16, 8), 1.5)
    assert targets.shape == (2, 8, 16)
    assert targets[0].max() == pytest.approx(1.0)
    assert targets[1].max() == 0.0


def test_detection_counts() -> None:
    pred = np.array([[0, 0], [10, 10], [0, 0], [50, 50], [0, 0]], dtype=float)
    pred_vis = np.array([True, True, False, True, False])
    gt = np.array([[1, 1], [30, 30], [5, 5], [0, 0], [0, 0]], dtype=float)
    gt_vis = np.array([True, True, True, False, False])
    c = count_detections(pred, pred_vis, gt, gt_vis, tolerance=4)
    assert (c.tp, c.fp, c.fn, c.tn) == (1, 2, 1, 1)
    assert c.precision == pytest.approx(1 / 3)
    assert c.recall == pytest.approx(1 / 2)
