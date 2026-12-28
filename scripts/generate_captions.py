#!/usr/bin/env python3
"""Decode the output of generate_embeddings.py into one ordered caption set per user."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from recdiffusion.checkpoints import load_caption_decoder


def load_samples(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        users, samples = archive["user_id"], archive["generated"]
    if samples.ndim != 3 or min(samples.shape) < 1 or users.shape != (len(samples),):
        raise ValueError("expected user_id [N] and generated [N,K,D] with nonempty axes")
    if users.dtype.kind not in "iuU" or len(np.unique(users)) != len(users):
        raise ValueError("user_id must contain unique integer or string IDs")
    if samples.dtype.kind != "f" or not np.allclose(np.linalg.norm(samples, axis=-1), 1, atol=2e-3):
        raise ValueError("generated embeddings must be finite unit vectors")
    return users, samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base-model", type=Path, required=True, help="Local model and tokenizer directory")
    parser.add_argument("--decoder", type=Path, required=True, help="Trained caption-decoder-v1 checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8, help="Number of captions per decoding batch")
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("--batch-size and --max-new-tokens must be positive")
    if args.output.resolve() in (args.input.resolve(), args.decoder.resolve()):
        parser.error("--output must differ from the input and decoder checkpoint")

    users, samples = load_samples(args.input)
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("install the optional 'caption-decoder' dependencies") from error
    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("the base model tokenizer must define an EOS token")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    decoder = load_caption_decoder(
        args.decoder, args.base_model, latent_dimension=samples.shape[-1], device=args.device
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staged = Path(temp) / "captions.jsonl"
        with staged.open("w", encoding="utf-8") as stream:
            for user_id, vectors in zip(users, samples, strict=True):
                captions = []
                for start in range(0, len(vectors), args.batch_size):
                    batch = torch.from_numpy(vectors[start : start + args.batch_size]).to(args.device)
                    tokens = decoder.generate(
                        batch, max_new_tokens=args.max_new_tokens, eos_token_id=eos, pad_token_id=pad,
                        repetition_penalty=args.repetition_penalty,
                    )
                    rows = tokens.cpu().tolist()
                    trimmed = [row[:row.index(eos)] if eos in row else row for row in rows]
                    texts = tokenizer.batch_decode(trimmed, skip_special_tokens=True)
                    if len(texts) != len(batch):
                        raise RuntimeError("expected one caption per semantic sample")
                    captions.extend(text.strip() for text in texts)
                record = {"user_id": user_id.item(), "captions": captions}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        staged.replace(args.output)
    print(f"wrote {len(users)} caption sets to {args.output}")


if __name__ == "__main__":
    main()
