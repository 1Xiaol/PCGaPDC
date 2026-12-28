# Collaborative Generative Riemannian Flow Matching

## Overview

This repository implements preference-distribution modeling with history-conditioned and dual-view conditioned Riemannian flow matching, conditional source calibration, embedding-conditioned caption decoding, and the evaluation protocols used by the method.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

Install the optional caption-decoder dependencies when using a Qwen3.5 backbone:

```bash
pip install -e ".[caption-decoder]"
```

The pretrained text encoder, language model, datasets, and trained weights are not distributed in this repository. Supply them according to their respective licenses.

## Data Preparation

Transport training uses a dense NPZ file containing source samples, paired targets, observed-history embeddings, collaborative-evidence embeddings, and padding masks. Both transport variants also require `target_group_ids` and `positive_group_ids` for multi-positive context InfoNCE. Source calibration uses a separate NPZ file with a required target-validity mask and no group IDs. Evaluation uses a separate NPZ file with re-encoded generated captions and ragged history and target arrays.

Public optimization parameters are stored in `configs/training/method.json`. Run-specific budgets, seeds, and runtime controls are supplied explicitly on the command line and are not embedded in the public method configuration.

See [docs/DATA.md](docs/DATA.md) for the complete array contracts.

Run the following command to pack transport training arrays when all source–target pairs are valid.

```bash
python scripts/prepare_arrays.py \
  --schema transport \
  --output data/train_episodes.npz \
  --array source=data/source.npy \
  --array target=data/target.npy \
  --array target_group_ids=data/target_group_ids.npy \
  --array positive_group_ids=data/positive_group_ids.npy \
  --array history=data/history.npy \
  --array history_mask=data/history_mask.npy \
  --array evidence=data/evidence.npy \
  --array evidence_mask=data/evidence_mask.npy
```

For padded pairs, add `--array target_valid=data/target_valid.npy` to the command. Set `target_valid` to `true` for real pairs and `false` for padding. See the [transport array definitions](docs/DATA.md#transport-training-npz) for shapes and group ID conventions.

## Train Conditional Transport

Train the history-conditioned transport:

```bash
python scripts/train_transport.py \
  --input data/train_episodes.npz \
  --model-config configs/model/history_conditioned_rfm.json \
  --training-config configs/training/method.json \
  --updates <UPDATES> \
  --batch-size <BATCH_SIZE> \
  --seed <SEED> \
  --weight-decay <WEIGHT_DECAY> \
  --gradient-clip <GRADIENT_CLIP> \
  --log-interval <LOG_INTERVAL> \
  --output outputs/history_conditioned_transport.pt
```

Train the dual-view conditioned transport:

```bash
python scripts/train_transport.py \
  --input data/train_episodes.npz \
  --model-config configs/model/dual_view_conditioned_rfm.json \
  --training-config configs/training/method.json \
  --updates <UPDATES> \
  --batch-size <BATCH_SIZE> \
  --seed <SEED> \
  --weight-decay <WEIGHT_DECAY> \
  --gradient-clip <GRADIENT_CLIP> \
  --log-interval <LOG_INTERVAL> \
  --output outputs/dual_view_conditioned_transport.pt
```

Train conditional source calibration against the frozen dual-view transport:

```bash
python scripts/train_source_calibration.py \
  --input data/source_calibration.npz \
  --transport outputs/dual_view_conditioned_transport.pt \
  --model-config configs/model/conditional_source_calibration.json \
  --training-config configs/training/method.json \
  --updates <UPDATES> \
  --seed <SEED> \
  --learning-rate <LEARNING_RATE> \
  --heun-steps <HEUN_STEPS> \
  --weight-decay <WEIGHT_DECAY> \
  --gradient-clip <GRADIENT_CLIP> \
  --log-interval <LOG_INTERVAL> \
  --output outputs/source_calibration.pt
```

The public method configuration contains the paper-level transport and source-calibration settings. It intentionally does not contain run-specific update counts, seeds, selected checkpoints, or dataset-specific tuning outcomes.

Generate semantic samples for caption decoding.

```bash
python scripts/generate_embeddings.py \
  --input data/generation.npz \
  --transport outputs/dual_view_conditioned_transport.pt \
  --source-calibration outputs/source_calibration.pt \
  --output outputs/generated_embeddings.npz
```

The reusable transport, source-calibration, and caption-decoder modules are documented in [docs/METHOD_COMPONENTS.md](docs/METHOD_COMPONENTS.md).

## Generate Video Captions

Install the `caption-decoder` extra and supply a local Qwen3.5 model directory with its tokenizer and a compatible trained decoder checkpoint. The decoder uses greedy decoding with a shared token frame around each continuous prefix. It reads only `user_id` and `generated` from the preceding step. User IDs are used only to group the output.

```bash
python scripts/generate_captions.py \
  --input outputs/generated_embeddings.npz \
  --base-model <QWEN_MODEL_PATH> \
  --decoder <DECODER_CHECKPOINT> \
  --max-new-tokens <MAX_NEW_TOKENS> \
  --batch-size <BATCH_SIZE> \
  --output outputs/generated_captions.jsonl
```

The checkpoint is a `torch.save` dictionary with `schema` set to `caption-decoder-v1`, `mapper` from the trained prefix mapper's `state_dict()`, `lora` from `peft.get_peft_model_state_dict(model, save_embedding_layers=False)`, and the fixed training-time token ID lists `before_soft_prefix_ids` and `after_soft_prefix_ids`. The model and weights are supplied locally.

For `generated` of shape `[N,K,D]`, the output contains one JSON line per user with `user_id` and a `captions` list of length `K`. User order, sample order, duplicates and empty captions are preserved. Use `--repetition-penalty` to override the default of 1.05.

## Calibrate the Evaluation Kernel

Calibrate a dataset-specific chordal Gaussian-RBF bandwidth using Train item embeddings only:

```bash
recdiffusion calibrate-bandwidth \
  --items data/train_item_embeddings.npy \
  --pairs 500000 \
  --output outputs/bandwidth.json
```

## Evaluate Generated Captions

For Table 1, re-encode the captions in `outputs/generated_captions.jsonl` with the same frozen Chinese-CLIP text encoder used for histories and held-out targets. L2-normalize the resulting embeddings and store them in the `generated` field of [`data/evaluation.npz`](docs/DATA.md#embedding-evaluation-npz).

```bash
recdiffusion evaluate \
  --input data/evaluation.npz \
  --bandwidth <TRAIN_CALIBRATED_BANDWIDTH> \
  --output outputs/metrics.json
```

The evaluator reports History-nearest, Target-best, angular Coverage, Future-mode coverage, Energy, and unbiased MMD. See [docs/PROTOCOL.md](docs/PROTOCOL.md) for definitions.

## Aggregate Judge Annotations

The aggregation script consumes completed annotation records and never calls a remote model:

```bash
python scripts/aggregate_judge.py \
  --input data/judge_annotations.json \
  --methods method_a method_b \
  --output outputs/judge_metrics.json
```

The number of users and candidates is inferred from the input. User-level confidence intervals use the configured bootstrap count.

## Render a Metric Table

```bash
python scripts/reproduce_tables.py \
  --method "Ours=outputs/ours_metrics.json" \
  --method "Baseline=outputs/baseline_metrics.json" \
  --output outputs/table.md
```

## Tests

```bash
pytest
python scripts/smoke_test.py
```
