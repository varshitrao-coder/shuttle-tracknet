"""Training and validation loops."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .heatmap import decode_heatmap
from .metrics import DetectionCounts, count_detections


def _autocast(device: torch.device, enabled: bool):
    """Mixed-precision context on CUDA; a no-op elsewhere."""
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
) -> float:
    """Run one epoch of training and return the mean loss.

    Passing a ``GradScaler`` enables automatic mixed precision (CUDA only).
    """
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        x = batch["frames"].to(device, non_blocking=True)
        y = batch["heatmaps"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, scaler is not None):
            loss = loss_fn(model(x), y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total += loss.item() * x.shape[0]
        n += x.shape[0]
    return total / max(n, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
    tolerance: float = 4.0,
) -> tuple[float, DetectionCounts]:
    """Mean loss and detection counts (at input resolution) over ``loader``."""
    model.eval()
    total, n = 0.0, 0
    counts = DetectionCounts()
    for batch in loader:
        x = batch["frames"].to(device)
        logits = model(x)
        total += loss_fn(logits, batch["heatmaps"].to(device)).item() * x.shape[0]
        n += x.shape[0]

        probs = torch.sigmoid(logits.float()).cpu().numpy()          # (B, L, H, W)
        dets = [decode_heatmap(hm, threshold) for hm in probs.reshape(-1, *probs.shape[2:])]
        pred_xy = np.array([[d.x, d.y] for d in dets])
        pred_vis = np.array([d.visible for d in dets])
        counts += count_detections(
            pred_xy,
            pred_vis,
            batch["coords"].numpy().reshape(-1, 2),
            batch["visible"].numpy().reshape(-1),
            tolerance,
        )
    return total / max(n, 1), counts
