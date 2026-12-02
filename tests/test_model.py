import pytest
import torch

from shuttletrack.losses import HeatmapLoss
from shuttletrack.model import TrackNet


@pytest.mark.parametrize("seq_len,use_background", [(3, False), (3, True), (8, True)])
def test_forward_shape(seq_len: int, use_background: bool) -> None:
    model = TrackNet(seq_len=seq_len, use_background=use_background, base_channels=4)
    x = torch.rand(2, model.in_channels, 32, 64)
    out = model(x)
    assert out.shape == (2, seq_len, 32, 64)
    assert torch.isfinite(out).all()


def test_backward_pass_produces_gradients() -> None:
    model = TrackNet(seq_len=3, base_channels=4)
    x = torch.rand(1, model.in_channels, 16, 24)
    target = torch.zeros(1, 3, 16, 24)
    target[0, :, 8, 12] = 1.0
    HeatmapLoss()(model(x), target).backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_loss_prefers_correct_prediction() -> None:
    target = torch.zeros(1, 1, 8, 8)
    target[0, 0, 4, 4] = 1.0
    good = torch.where(target > 0, 6.0, -6.0)
    bad = -good
    for gamma in (0.0, 2.0):
        loss = HeatmapLoss(gamma=gamma)
        assert loss(good, target) < loss(bad, target)
