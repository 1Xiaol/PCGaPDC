import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from recdiffusion import checkpoints
from recdiffusion.caption_decoder import EmbeddingConditionedCaptionDecoder


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(8, 2)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, **kwargs):
        self.training_inputs = inputs_embeds
        return SimpleNamespace(logits=inputs_embeds @ self.embedding.weight.T)

    def generate(self, inputs_embeds, **kwargs):
        self.generation_inputs = inputs_embeds
        self.options = kwargs
        # The first soft token follows two fixed tokens. Emit a token after EOS
        # so the caller must trim each caption independently.
        token = inputs_embeds[:, 2].argmax(-1) + 4
        token[inputs_embeds[:, 2, 0] < 0] = 2
        return torch.stack([token, torch.full_like(token, 2), torch.full_like(token, 5)], dim=1)


def tiny_decoder():
    return EmbeddingConditionedCaptionDecoder(TinyLM(), nn.Unflatten(1, (1, 2)), [1, 3], [6]).eval()


def test_greedy_generation_shares_training_prefix_without_caption_tokens():
    decoder = tiny_decoder()
    latent = torch.eye(2)
    targets = torch.tensor([[4, 2], [5, 2]])
    loss = decoder(latent, targets, torch.ones_like(targets))
    assert torch.isfinite(loss)
    tokens = decoder.generate(latent, max_new_tokens=3, eos_token_id=2, pad_token_id=0)
    model = decoder.language_model
    assert tokens[:, 0].tolist() == [4, 5]
    torch.testing.assert_close(model.generation_inputs, model.training_inputs[:, :-2])
    torch.testing.assert_close(model.generation_inputs[:, 2], latent)
    assert model.options["attention_mask"].shape == (2, 4)
    assert model.options["do_sample"] is False
    assert model.options["num_beams"] == model.options["num_return_sequences"] == 1
    assert model.options["max_new_tokens"] == 3
    assert model.options["pad_token_id"] == 0
    assert not model.generation_inputs.requires_grad


@pytest.mark.parametrize("missing", ["mapper", "lora", "before_soft_prefix_ids", "after_soft_prefix_ids"])
def test_missing_decoder_components_fail_before_loading_base_model(tmp_path, missing):
    payload = {
        "schema": "caption-decoder-v1",
        "mapper": {"weight": torch.ones(1)},
        "lora": {"weight": torch.ones(1)},
        "before_soft_prefix_ids": [1],
        "after_soft_prefix_ids": [3],
    }
    del payload[missing]
    path = tmp_path / "decoder.pt"
    torch.save(payload, path)
    with pytest.raises(ValueError, match=missing):
        checkpoints.load_caption_decoder(path, tmp_path, latent_dimension=2)


def test_caption_cli_preserves_user_and_sample_order(tmp_path, monkeypatch):
    archive = tmp_path / "generated.npz"
    output = tmp_path / "captions.jsonl"
    samples = np.array([[[1, 0], [0, 1], [1, 0]], [[0, 1], [-1, 0], [1, 0]]], dtype=np.float32)
    np.savez(archive, user_id=[77, 11], generated=samples)
    decoder = tiny_decoder()
    monkeypatch.setattr(checkpoints, "load_caption_decoder", Mock(return_value=decoder))
    tokenizer = SimpleNamespace(
        eos_token_id=2,
        pad_token_id=None,
        batch_decode=lambda rows, **kwargs: ["".join({4: "海边", 5: "山顶"}[v] for v in row) for row in rows],
    )
    auto = SimpleNamespace(from_pretrained=Mock(return_value=tokenizer))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=auto))
    script = Path(__file__).resolve().parents[1] / "scripts" / "generate_captions.py"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--input", str(archive), "--output", str(output),
        "--base-model", "local-model", "--decoder", "decoder.pt", "--device", "cpu",
        "--max-new-tokens", "3", "--batch-size", "2", "--repetition-penalty", "1.0",
    ])
    runpy.run_path(str(script), run_name="__main__")
    assert [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] == [
        {"user_id": 77, "captions": ["海边", "山顶", "海边"]},
        {"user_id": 11, "captions": ["山顶", "", "海边"]},
    ]
    assert decoder.language_model.options["pad_token_id"] == tokenizer.eos_token_id
    assert decoder.language_model.options["repetition_penalty"] == 1.0
