import numpy as np

from shuttletrack.postprocess import Trajectory, clean_trajectory, moving_average, remove_outliers


def parabola(n: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """A smooth flight: constant x-velocity, gravity-like y-acceleration."""
    t = np.arange(n, dtype=np.float64)
    return 100 + 6 * t, 600 - 15 * t + 0.25 * t**2


def test_clean_removes_outliers_and_fills_short_gap() -> None:
    x, y = parabola()
    visible = np.ones(len(x), dtype=bool)
    outliers = [20, 47, 75]
    x_raw, y_raw = x.copy(), y.copy()
    x_raw[outliers] += 300
    y_raw[outliers] -= 250
    gap = np.arange(55, 59)            # 4 missing frames: filled
    long_gap = np.arange(85, 97)       # 12 missing frames: left empty
    visible[gap] = False
    visible[long_gap] = False

    raw = Trajectory.from_arrays(x_raw, y_raw, visible)
    keep = remove_outliers(raw, max_speed=120, max_accel=80)
    assert not keep[outliers].any()
    assert keep.sum() == visible.sum() - len(outliers)

    clean = clean_trajectory(raw, max_speed=120, max_accel=80, max_gap=8, smooth_window=3)
    filled = np.r_[outliers, gap]
    assert clean.visible[filled].all()
    assert set(np.flatnonzero(clean.interpolated)) == set(filled.tolist())
    err = np.hypot(clean.x - x, clean.y - y)
    assert err[clean.visible].max() < 3.0
    assert not clean.visible[long_gap].any()


def test_isolated_fragment_is_dropped() -> None:
    x, y = parabola(40)
    visible = np.zeros(40, dtype=bool)
    visible[5:30] = True
    visible[37] = True                 # lone false positive far from the track
    clean = clean_trajectory(Trajectory.from_arrays(x, y, visible), max_gap=4, min_segment_len=3)
    assert clean.visible[5:30].all()
    assert not clean.visible[37]


def test_clean_does_not_mutate_input() -> None:
    x, y = parabola(30)
    raw = Trajectory.from_arrays(x, y, np.ones(30, dtype=bool))
    before = raw.x.copy()
    clean_trajectory(raw, smooth_window=5)
    np.testing.assert_array_equal(raw.x, before)


def test_moving_average_preserves_linear_signals() -> None:
    v = np.arange(10, dtype=float)
    np.testing.assert_allclose(moving_average(v, 5), v)
    assert len(moving_average(v[:2], 7)) == 2
