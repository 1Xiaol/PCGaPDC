"""Portable checkpoint helpers for transport, source calibration and caption decoding."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import torch

from .caption_decoder import CompactPrefixMapper, EmbeddingConditionedCaptionDecoder, attach_qwen35_lora
from .source_calibration import ConditionalSourceCalibration, SourceCalibrationConfig
from .transport import TransportConfig, build_transport


def save_transport(
    path: str | Path,
    model: torch.nn.Module,
    *,
    training_config: Mapping[str, Any] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "transport-v1",
        "route": model.route,
        "config": asdict(model.config),
        "training_config": dict(training_config) if training_config is not None else None,
        "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }
    torch.save(payload, destination)


def load_transport(path: str | Path, device: str | torch.device = "cpu") -> torch.nn.Module:
    payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("schema") != "transport-v1":
        raise ValueError("unsupported transport checkpoint")
    model = build_transport(payload["route"], TransportConfig(**payload["config"]))
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device)


def save_source_calibration(
    path: str | Path,
    calibration: ConditionalSourceCalibration,
    *,
    transport_route: str,
    transport_config: TransportConfig,
    training_config: Mapping[str, Any] | None = None,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "conditional-source-calibration-v1",
        "transport_route": transport_route,
        "transport_config": asdict(transport_config),
        "training_config": dict(training_config) if training_config is not None else None,
        "config": asdict(calibration.config),
        "state_dict": {
            name: value.detach().cpu() for name, value in calibration.state_dict().items()
        },
    }
    torch.save(payload, destination)


def load_source_calibration(
    path: str | Path, device: str | torch.device = "cpu"
) -> ConditionalSourceCalibration:
    payload: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    if payload.get("schema") != "conditional-source-calibration-v1":
        raise ValueError("unsupported source-calibration checkpoint")
    calibration = ConditionalSourceCalibration(SourceCalibrationConfig(**payload["config"]))
    calibration.load_state_dict(payload["state_dict"], strict=True)
    return calibration.to(device)


def load_caption_decoder(
    path: str | Path,
    base_model: str | Path,
    *,
    latent_dimension: int,
    device: str | torch.device = "cpu",
) -> EmbeddingConditionedCaptionDecoder:
    """Restore a frozen decoder from a local base model and a trained adapter checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("schema") != "caption-decoder-v1":
        raise ValueError("unsupported caption decoder checkpoint")
    for key in ("mapper", "lora"):
        if not isinstance(payload.get(key), dict) or not payload[key]:
            raise ValueError(f"caption decoder checkpoint requires trained {key} weights")
    for key in ("before_soft_prefix_ids", "after_soft_prefix_ids"):
        ids = payload.get(key)
        if not isinstance(ids, (list, tuple)) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"{key} must be a list of nonnegative token IDs")

    try:
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
    except ImportError as error:
        raise RuntimeError("install the optional 'caption-decoder' dependencies") from error

    device = torch.device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = attach_qwen35_lora(
        str(base_model), dtype=dtype, local_files_only=True, trust_remote_code=False
    )
    embeddings = model.get_input_embeddings()
    for key in ("before_soft_prefix_ids", "after_soft_prefix_ids"):
        if any(i >= embeddings.num_embeddings for i in payload[key]):
            raise ValueError(f"{key} contains a token outside the base model vocabulary")
    mapper = CompactPrefixMapper(latent_dimension, embeddings.embedding_dim)
    mapper.load_state_dict(payload["mapper"], strict=True)
    # PEFT's non-strict loader also reports missing frozen base parameters.
    # Check the adapter keys separately so partial LoRA weights cannot pass.
    expected = get_peft_model_state_dict(model, save_embedding_layers=False)
    if expected.keys() != payload["lora"].keys():
        raise ValueError("LoRA checkpoint keys do not match the base model and adapter configuration")
    set_peft_model_state_dict(model, payload["lora"])
    decoder = EmbeddingConditionedCaptionDecoder(
        model, mapper.to(dtype=dtype), payload["before_soft_prefix_ids"], payload["after_soft_prefix_ids"]
    )
    return decoder.to(device).eval().requires_grad_(False)
