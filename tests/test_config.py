from pathlib import Path

import yaml

from shuttletrack.config import DEFAULT_CONFIG, load_config, parse_override

ROOT = Path(__file__).resolve().parents[1]


def test_default_yaml_matches_builtin_defaults() -> None:
    with open(ROOT / "configs" / "default.yaml") as f:
        assert yaml.safe_load(f) == DEFAULT_CONFIG


def test_overrides_are_typed_and_nested() -> None:
    assert parse_override("train.lr=0.0005") == {"train": {"lr": 0.0005}}
    cfg = load_config(overrides=["model.use_background=false", "data.input_width=256"])
    assert cfg["model"]["use_background"] is False
    assert cfg["data"]["input_width"] == 256
    assert cfg["model"]["seq_len"] == DEFAULT_CONFIG["model"]["seq_len"]
