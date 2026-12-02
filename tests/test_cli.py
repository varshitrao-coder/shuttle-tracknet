"""End-to-end smoke test: train -> infer -> evaluate with a tiny model on synthetic data."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from shuttletrack.inference import ShuttlePredictor, build_model
from shuttletrack.config import load_config

ROOT = Path(__file__).resolve().parents[1]
TINY = ["--set", "model.base_channels=4", "--set", "data.input_width=64", "--set", "data.input_height=32",
        "--set", "train.num_workers=0", "--set", "data.bg_samples=5"]


def run(script: str, *args: str) -> str:
    result = subprocess.run([sys.executable, str(ROOT / script), *args], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_predictor_returns_one_detection_per_frame() -> None:
    cfg = load_config(overrides=["model.base_channels=4", "model.use_background=false"])
    predictor = ShuttlePredictor(build_model(cfg), (32, 16), batch_size=2)
    frames = [np.zeros((40, 70, 3), dtype=np.uint8) for _ in range(7)]   # 7 = 2 full windows + 1 padded
    assert len(predictor.predict(frames)) == 7


def test_train_infer_evaluate(tmp_path: Path, synthetic_split: Path, synthetic_video: Path) -> None:
    run_dir = tmp_path / "run"
    run("train.py", "--train-root", str(synthetic_split), "--val-root", str(synthetic_split),
        "--out-dir", str(run_dir), "--epochs", "1", "--batch-size", "4", "--device", "cpu", *TINY)
    ckpt = run_dir / "best.pt"
    assert ckpt.exists() and (run_dir / "last.pt").exists()
    assert "config" in torch.load(ckpt, weights_only=False)

    out_dir = tmp_path / "out"
    run("infer.py", "--checkpoint", str(ckpt), "--video", str(synthetic_video), "--out-dir", str(out_dir),
        "--overlay", "--overlay-ext", ".avi", "--device", "cpu")
    with open(out_dir / "clip_track.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 20 and set(rows[0]) == {"Frame", "Visibility", "X", "Y", "Confidence", "Interpolated"}
    assert "rallies" in json.loads((out_dir / "clip_rallies.json").read_text())
    assert (out_dir / "clip_overlay.avi").stat().st_size > 0

    report = tmp_path / "metrics.json"
    run("evaluate.py", "--checkpoint", str(ckpt), "--data-root", str(synthetic_split), "--out", str(report), "--device", "cpu")
    metrics = json.loads(report.read_text())
    assert set(metrics) >= {"raw", "cleaned"} and 0.0 <= metrics["raw"]["f1"] <= 1.0
