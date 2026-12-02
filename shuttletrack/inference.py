"""Model construction, checkpoint loading and streaming frame-level prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

from .config import DEFAULT_CONFIG, deep_merge, input_size
from .heatmap import Detection, Size, decode_heatmap
from .model import TrackNet
from .transforms import resize_frame, stack_frames


def build_model(cfg: dict[str, Any]) -> TrackNet:
    """Instantiate :class:`TrackNet` from the ``model`` section of a config."""
    m = cfg["model"]
    return TrackNet(seq_len=int(m["seq_len"]), use_background=bool(m["use_background"]), base_channels=int(m["base_channels"]))


def load_checkpoint(path: Path | str, device: torch.device | str = "cpu") -> tuple[TrackNet, dict[str, Any]]:
    """Load a checkpoint written by ``train.py``; returns the model (in eval mode) and its config."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = deep_merge(DEFAULT_CONFIG, ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


class ShuttlePredictor:
    """Runs a trained network over a stream of frames and decodes detections.

    Frames are grouped into non-overlapping windows of ``seq_len``; the final
    partial window is padded by repeating its last frame and the padded
    outputs are discarded.

    Args:
        model: Trained network.
        input_size: Network input ``(width, height)``.
        threshold: Heatmap binarisation threshold.
        batch_size: Windows per forward pass.
        device: Torch device.
    """

    def __init__(
        self,
        model: TrackNet,
        input_size: Size,
        threshold: float = 0.5,
        batch_size: int = 8,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.input_size = tuple(input_size)
        self.threshold = threshold
        self.batch_size = batch_size
        self.device = torch.device(device)

    @classmethod
    def from_config(cls, model: TrackNet, cfg: dict[str, Any], device: torch.device | str = "cpu") -> "ShuttlePredictor":
        """Build a predictor using the ``data``, ``eval`` and ``inference`` config sections."""
        return cls(model, input_size(cfg), cfg["eval"]["threshold"], cfg["inference"]["batch_size"], device)

    @torch.no_grad()
    def _run(self, stacks: list[np.ndarray], output_size: Size) -> list[Detection]:
        x = torch.from_numpy(np.stack(stacks)).to(self.device)
        probs = torch.sigmoid(self.model(x).float()).cpu().numpy()   # (B, L, H, W)
        return [decode_heatmap(hm, self.threshold, output_size) for hm in probs.reshape(-1, *probs.shape[2:])]

    def predict(self, frames: Iterable[np.ndarray], background: np.ndarray | None = None) -> list[Detection]:
        """Predict one detection per frame, in the frames' original resolution.

        Args:
            frames: RGB uint8 frames of identical size (any iterable, e.g. a video reader).
            background: RGB background frame; required iff the model uses one.
        """
        if self.model.use_background and background is None:
            raise ValueError("this model expects a background frame")
        seq_len = self.model.seq_len
        bg = resize_frame(background, self.input_size) if self.model.use_background else None

        detections: list[Detection] = []
        window: list[np.ndarray] = []
        stacks: list[np.ndarray] = []
        output_size: Size | None = None
        n_frames = 0
        for frame in frames:
            output_size = output_size or (frame.shape[1], frame.shape[0])
            window.append(resize_frame(frame, self.input_size))
            n_frames += 1
            if len(window) == seq_len:
                stacks.append(stack_frames(window, bg))
                window = []
            if len(stacks) == self.batch_size:
                detections += self._run(stacks, output_size)
                stacks = []
        if window:
            window += [window[-1]] * (seq_len - len(window))
            stacks.append(stack_frames(window, bg))
        if stacks:
            detections += self._run(stacks, output_size)
        return detections[:n_frames]
