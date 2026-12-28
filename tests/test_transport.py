from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from recdiffusion.data import build_positive_mask, load_training_npz
from recdiffusion.source_calibration import ConditionalSourceCalibration, SourceCalibrationConfig
from recdiffusion.training import rectified_flow_loss
from recdiffusion.transport import TransportConfig, build_transport


def synthetic_batch():
    torch.manual_seed(2)
    history = F.normalize(torch.randn(3, 4, 8), dim=-1)
    evidence = F.normalize(torch.randn(3, 2, 8), dim=-1)
    history_mask = torch.zeros(3, 4, dtype=torch.bool)
    evidence_mask = torch.tensor([[False, False], [False, True], [True, True]])
    source = F.normalize(torch.randn(3, 2, 8), dim=-1)
    target = F.normalize(torch.randn(3, 2, 8), dim=-1)
    return history, evidence, history_mask, evidence_mask, source, target


def test_history_and_dual_view_transport_shapes() -> None:
    config = TransportConfig.toy(8)
    history, evidence, history_mask, evidence_mask, source, _ = synthetic_batch()
    for route in ("history_conditioned_rfm", "dual_view_conditioned_rfm"):
        model = build_transport(route, config)
        memory = model.encode(history, history_mask, evidence, evidence_mask)
        velocity = model.velocity(source, torch.full((3, 2, 1), 0.5), memory)
        assert velocity.shape == source.shape
        assert torch.isfinite(velocity).all()


def test_source_calibration_is_exact_identity_at_initialization() -> None:
    config = TransportConfig.toy(8)
    history, evidence, history_mask, evidence_mask, source, _ = synthetic_batch()
    model = build_transport("dual_view_conditioned_rfm", config)
    memory = model.encode(history, history_mask, evidence, evidence_mask)
    source_calibration = ConditionalSourceCalibration(SourceCalibrationConfig(
        cond_dim=config.condition_dim * (config.global_tokens + 1),
        hidden=16,
        semantic_dim=8,
        history_tokens=config.global_tokens,
    ))
    assert torch.allclose(source_calibration(source, memory), source, atol=2e-6, rtol=0)


def test_source_calibration_accepts_history_conditioned_memory() -> None:
    config = TransportConfig.toy(8)
    history, evidence, history_mask, evidence_mask, source, _ = synthetic_batch()
    model = build_transport("history_conditioned_rfm", config)
    memory = model.encode(history, history_mask, evidence, evidence_mask)
    source_calibration = ConditionalSourceCalibration(SourceCalibrationConfig(
        cond_dim=config.condition_dim * (config.global_tokens + 1),
        hidden=16,
        semantic_dim=8,
        history_tokens=config.global_tokens,
    ))
    assert torch.allclose(source_calibration(source, memory), source, atol=2e-6, rtol=0)


@pytest.mark.parametrize("route", ["history_conditioned_rfm", "dual_view_conditioned_rfm"])
def test_rectified_flow_loss_is_differentiable(route) -> None:
    config = TransportConfig.toy(8)
    history, evidence, history_mask, evidence_mask, source, target = synthetic_batch()
    model = build_transport(route, config)
    valid = torch.ones(target.shape[:2], dtype=torch.bool)
    positives = torch.eye(len(target), dtype=torch.bool).repeat_interleave(2, dim=1)
    positives[1, 0] = True
    losses = rectified_flow_loss(
        model, source, target, history, history_mask, evidence, evidence_mask,
        target_valid=valid, positive_mask=positives,
        context_weight=0.012,
    )
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert any(parameter.grad is not None for parameter in model.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_training_groups_and_valid_queries(tmp_path) -> None:
    history, evidence, hmask, emask, source, target = synthetic_batch()
    valid = torch.tensor([[True, True], [False, True], [True, True]])
    source[~valid] = target[~valid] = 0
    path = tmp_path / "episodes.npz"
    np.savez(
        path, source=source, target=target, target_valid=valid,
        history=history, history_mask=hmask, evidence=evidence, evidence_mask=emask,
        target_group_ids=[[4, 8], [3, 8], [3, 9]],
        positive_group_ids=[[4, 8, 9], [8, -1, -1], [3, 9, -1]],
    )
    data = load_training_npz(path, require_groups=True)
    mask = build_positive_mask(data["target_group_ids"], data["positive_group_ids"], data["target_valid"])
    # Queries 4, 8, 8, 3, 9. Group 9 also matches the first user's training history.
    np.testing.assert_array_equal(mask, [
        [True, True, True, False, True],
        [False, True, True, False, False],
        [False, False, False, True, True],
    ])


def test_user_weighted_losses_and_gradients() -> None:
    # Identical source and target unit vectors give zero geodesic velocity.
    target = torch.eye(8)[:6].reshape(3, 2, 8)
    valid = torch.tensor([[True, True], [False, True], [True, False]])
    positives = torch.tensor([[1, 1, 0, 1], [0, 1, 1, 0], [0, 0, 0, 1]], dtype=torch.bool)
    velocity = torch.arange(48, dtype=torch.float32).reshape_as(target).requires_grad_()
    scores = torch.tensor([[0.2, 0.1, 0.3, 0.1], [0.1, 0.2, 0.3, 0.2],
                           [0.0, 0.3, 0.1, 0.0]], requires_grad=True)
    model = Mock()
    model.velocity.return_value = velocity
    model.context_logits.return_value = scores
    losses = rectified_flow_loss(
        model, target, target, target, ~valid,
        target_valid=valid, positive_mask=positives, context_weight=0.012,
    )
    torch.testing.assert_close(model.context_logits.call_args.args[1], target[valid])
    flow = torch.stack([row[keep].square().sum(-1).mean() for row, keep in zip(velocity, valid)]).mean()
    probabilities = (scores / 0.07).softmax(dim=0)
    per_query = -(probabilities * positives).sum(dim=0).log()
    context = (per_query[:2].mean() + per_query[2] + per_query[3]) / 3
    torch.testing.assert_close(losses["flow"], flow)
    torch.testing.assert_close(losses["context"], context)
    actual = torch.autograd.grad(losses["loss"], (velocity, scores))
    expected = torch.autograd.grad(flow + 0.012 * context, (velocity, scores))
    torch.testing.assert_close(actual, expected)
    assert not actual[0][~valid].any()


def test_rejects_missing_targets_and_positives() -> None:
    history, evidence, hmask, emask, source, target = synthetic_batch()
    valid = torch.ones((3, 2), dtype=torch.bool)
    positives = torch.eye(3, dtype=torch.bool).repeat_interleave(2, dim=1)
    args = (Mock(), source, target, history, hmask, evidence, emask)
    positives[:, 0] = False
    with pytest.raises(ValueError, match="positive context"):
        rectified_flow_loss(*args, target_valid=valid, positive_mask=positives, context_weight=0.012)
    valid[0] = False
    with pytest.raises(ValueError, match="valid target"):
        rectified_flow_loss(*args, target_valid=valid, positive_mask=positives, context_weight=0.012)
