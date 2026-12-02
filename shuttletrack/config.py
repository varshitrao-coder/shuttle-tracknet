"""Configuration: built-in defaults, YAML files and ``key.path=value`` overrides.

``configs/default.yaml`` mirrors :data:`DEFAULT_CONFIG` (a test keeps them in
sync); copy it to start a new experiment.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "model": {"seq_len": 3, "use_background": True, "base_channels": 64},
    "data": {"input_width": 512, "input_height": 288, "sigma": 2.5, "stride": 1, "bg_samples": 30},
    "augment": {"flip_prob": 0.5, "jitter": 0.2},
    "train": {
        "epochs": 30,
        "batch_size": 8,
        "lr": 0.001,
        "weight_decay": 0.0,
        "loss_gamma": 2.0,
        "pos_weight": 1.0,
        "num_workers": 4,
        "amp": False,
        "seed": 0,
    },
    "eval": {"threshold": 0.5, "tolerance": 4.0},
    "postprocess": {"max_speed": 120.0, "max_accel": 80.0, "max_gap": 8, "smooth_window": 3, "min_segment_len": 3},
    "rally": {"window": 15, "high": 0.6, "low": 0.3, "min_speed": 1.0, "min_rally_len": 30, "merge_gap": 20},
    "hits": {"window": 3, "min_vy": 2.0, "min_dv": 6.0, "min_separation": 8},
    "inference": {"batch_size": 8, "trail": 15},
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_override(text: str) -> dict[str, Any]:
    """Turn ``"train.lr=0.0005"`` into ``{"train": {"lr": 0.0005}}`` (value parsed as YAML)."""
    if "=" not in text:
        raise ValueError(f"override must look like section.key=value, got {text!r}")
    path, raw = text.split("=", 1)
    node: dict[str, Any] = {}
    root = node
    keys = path.strip().split(".")
    for key in keys[:-1]:
        node[key] = {}
        node = node[key]
    node[keys[-1]] = yaml.safe_load(raw)
    return root


def load_config(path: Path | str | None = None, overrides: Iterable[str] = ()) -> dict[str, Any]:
    """Defaults, then the YAML file at ``path`` (if any), then CLI overrides."""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        with open(path) as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for text in overrides:
        cfg = deep_merge(cfg, parse_override(text))
    return cfg


def input_size(cfg: dict[str, Any]) -> tuple[int, int]:
    """Network input ``(width, height)`` from a config."""
    return int(cfg["data"]["input_width"]), int(cfg["data"]["input_height"])
