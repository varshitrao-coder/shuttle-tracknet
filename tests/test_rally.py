import numpy as np

from shuttletrack.postprocess import Trajectory
from shuttletrack.rally import analyse_rallies, segment_rallies

N_FRAMES = 450


def add_rally(x: np.ndarray, y: np.ndarray, visible: np.ndarray, start: int, end: int, first_hit: int, leg: int) -> list[int]:
    """Fill ``[start, end]`` with a zig-zag flight that reverses vertically every ``leg`` frames.

    Returns the reversal (hit) frames.
    """
    t = np.arange(start, end + 1)
    phase = ((t - first_hit) % (2 * leg)) / leg              # 0..2
    tri = np.where(phase < 1, phase, 2 - phase)              # 0 at even hits, 1 at odd hits
    y[t] = 550 - 400 * tri
    x[t] = 300 + 4 * (t - start)
    visible[t] = True
    return [int(h) for h in range(first_hit, end + 1, leg) if h > start]


def synthetic_match() -> tuple[Trajectory, list[tuple[int, int]], list[list[int]]]:
    x, y = np.zeros(N_FRAMES), np.zeros(N_FRAMES)
    visible = np.zeros(N_FRAMES, dtype=bool)
    hits_a = add_rally(x, y, visible, 40, 160, first_hit=50, leg=20)
    hits_b = add_rally(x, y, visible, 220, 330, first_hit=235, leg=25)
    visible[100:104] = False                                 # brief occlusion inside rally A
    hits_a = [h for h in hits_a if not 95 <= h <= 108]
    x[380:386], y[380:386], visible[380:386] = 500, np.arange(6) * 10.0, True  # short blip: not a rally
    return Trajectory.from_arrays(x, y, visible), [(40, 160), (220, 330)], [hits_a, hits_b]


def test_segment_rallies_finds_expected_ranges() -> None:
    traj, expected, _ = synthetic_match()
    found = segment_rallies(traj, window=15, high=0.6, low=0.3, min_rally_len=30, merge_gap=20)
    assert len(found) == len(expected)
    for (s, e), (es, ee) in zip(found, expected):
        assert abs(s - es) <= 1 and abs(e - ee) <= 1


def test_short_gaps_are_merged_and_long_gaps_split() -> None:
    traj, _, _ = synthetic_match()
    visible = traj.visible.copy()
    visible[90:115] = False                                  # 25-frame dropout splits activity
    t = Trajectory.from_arrays(traj.x, traj.y, visible)
    assert len(segment_rallies(t, merge_gap=30, min_rally_len=30)) == 2
    assert len(segment_rallies(t, merge_gap=10, min_rally_len=30)) == 3


def test_hits_detected_at_vertical_reversals() -> None:
    traj, _, expected_hits = synthetic_match()
    rallies = analyse_rallies(traj, {"min_rally_len": 30}, {"window": 3, "min_vy": 2.0, "min_dv": 6.0, "min_separation": 8})
    assert len(rallies) == 2
    for rally, expected in zip(rallies, expected_hits):
        reachable = [h for h in expected if rally.start + 3 <= h <= rally.end - 3]
        assert len(rally.hits) == len(reachable)
        assert all(abs(a - b) <= 1 for a, b in zip(rally.hits, reachable))


def test_gentle_apex_is_not_a_hit() -> None:
    t = np.arange(60, dtype=float)
    y = 500 - 20 * t + 0.35 * t**2                          # smooth lob: apex near t = 28.6
    traj = Trajectory.from_arrays(200 + 5 * t, y, np.ones(60, dtype=bool))
    rallies = analyse_rallies(traj, {"min_rally_len": 30})
    assert len(rallies) == 1 and rallies[0].hits == []


def test_rally_to_dict_includes_times() -> None:
    traj, _, _ = synthetic_match()
    d = analyse_rallies(traj)[0].to_dict(fps=30.0)
    assert d["start"] == 40 and d["start_time"] == round(40 / 30, 3)
    assert len(d["hit_times"]) == len(d["hits"])
