"""shuttletrack: TrackNet-style shuttlecock tracking and rally segmentation for badminton video."""

from .heatmap import Detection, decode_heatmap, gaussian_heatmap, make_targets, scale_coords
from .model import TrackNet
from .postprocess import Trajectory, clean_trajectory
from .rally import Rally, analyse_rallies, detect_hits, segment_rallies

__version__ = "0.1.0"

__all__ = [
    "Detection",
    "Rally",
    "TrackNet",
    "Trajectory",
    "analyse_rallies",
    "clean_trajectory",
    "decode_heatmap",
    "detect_hits",
    "gaussian_heatmap",
    "make_targets",
    "scale_coords",
    "segment_rallies",
]
