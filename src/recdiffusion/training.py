"""Training objectives for history-conditioned and dual-view transports."""
from __future__ import annotations

import torch

from .geometry import parallel_transport, sphere_exp, sphere_log

CONTEXT_TEMPERATURE = 0.07


def rectified_flow_loss(
    model: torch.nn.Module,
    source: torch.Tensor,
    target: torch.Tensor,
    history: torch.Tensor,
    history_mask: torch.Tensor,
    evidence: torch.Tensor | None = None,
    evidence_mask: torch.Tensor | None = None,
    *,
    target_valid: torch.Tensor,
    positive_mask: torch.Tensor,
    context_weight: float,
) -> dict[str, torch.Tensor]:
    """Spherical flow matching and multi-positive InfoNCE over a full user batch.

    Each column of positive_mask corresponds to one row of target[target_valid].
    Its rows identify the contexts that support that target.
    """
    if context_weight < 0 or not torch.isfinite(torch.tensor(context_weight)):
        raise ValueError("context_weight must be finite and nonnegative")
    if source.shape != target.shape or source.ndim != 3:
        raise ValueError("source and target must share [batch, sample, dimension]")
    batch, samples, _ = source.shape
    if target_valid.dtype != torch.bool or target_valid.shape != (batch, samples):
        raise ValueError("target_valid must be boolean and match the paired sample axes")
    counts = target_valid.sum(dim=1)
    if batch == 0 or (counts == 0).any():
        raise ValueError("every user needs at least one valid target")
    owner = target_valid.nonzero(as_tuple=True)[0]
    if positive_mask.dtype != torch.bool or positive_mask.shape != (batch, len(owner)):
        raise ValueError("positive_mask must be boolean with shape [users, valid targets]")
    if not positive_mask[owner, torch.arange(len(owner), device=owner.device)].all():
        raise ValueError("each target's owner must be a positive context")
    # Both objectives average over targets within each user, then over users.
    weights = 1.0 / (batch * counts[owner].float())
    if getattr(model, "route", None) == "dual_view_conditioned_rfm" and (
        evidence is None or evidence_mask is None
    ):
        raise ValueError("dual-view conditioning requires collaborative evidence")
    memory = model.encode(history, history_mask, evidence, evidence_mask)
    time = torch.rand((batch, samples, 1), device=source.device)
    source = source.float().masked_fill(~target_valid[..., None], 0)
    target = target.float().masked_fill(~target_valid[..., None], 0)
    initial_velocity = sphere_log(source, target)
    state = sphere_exp(source, time * initial_velocity)
    desired = parallel_transport(source, state, initial_velocity)
    predicted = model.velocity(state, time, memory)
    squared = (predicted[target_valid].float() - desired[target_valid]).square().sum(dim=-1)
    flow = (weights * squared).sum()

    # For each target query, normalize across all contexts and pool positive mass.
    logits = model.context_logits(memory, target[target_valid]).float() / CONTEXT_TEMPERATURE
    log_den = torch.logsumexp(logits, dim=0)
    log_num = torch.logsumexp(logits.masked_fill(~positive_mask, -torch.inf), dim=0)
    context = (weights * (log_den - log_num)).sum()
    total = flow + context_weight * context
    return {"loss": total, "flow": flow, "context": context}
