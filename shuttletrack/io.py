"""Readers and writers for trajectory CSVs and rally JSON."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from .postprocess import Trajectory
from .rally import Rally

TRAJECTORY_COLUMNS = ("Frame", "Visibility", "X", "Y", "Confidence", "Interpolated")


def write_trajectory_csv(path: Path | str, traj: Trajectory) -> None:
    """Write a per-frame CSV compatible with the ``Frame, Visibility, X, Y`` label format."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(TRAJECTORY_COLUMNS)
        for i in range(len(traj)):
            writer.writerow([
                i,
                int(traj.visible[i]),
                f"{traj.x[i]:.2f}",
                f"{traj.y[i]:.2f}",
                f"{traj.confidence[i]:.4f}",
                int(traj.interpolated[i]),
            ])


def write_rallies_json(path: Path | str, rallies: Sequence[Rally], fps: float | None = None) -> None:
    """Write rallies (start/end frame, hit frames and optional times) as JSON."""
    payload = {"fps": fps, "rallies": [r.to_dict(fps) for r in rallies]}
    Path(path).write_text(json.dumps(payload, indent=2))


def read_rallies_json(path: Path | str) -> tuple[list[Rally], float | None]:
    """Read a rally JSON written by :func:`write_rallies_json`; returns ``(rallies, fps)``."""
    payload = json.loads(Path(path).read_text())
    rallies = [Rally(int(r["start"]), int(r["end"]), [int(h) for h in r.get("hits", [])]) for r in payload["rallies"]]
    return rallies, payload.get("fps")
