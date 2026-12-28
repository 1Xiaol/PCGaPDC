# Data Contracts

## Overview

All NumPy archives are loaded with `allow_pickle=False`. Embeddings must be finite and L2-normalized before transport training or evaluation. The padding masks `history_mask` and `evidence_mask` use `true` for padding. The validity mask `target_valid` uses `true` for real entries.

## Transport Training NPZ

Both transport variants in `scripts/train_transport.py` use the same user axis. All fields are required except `target_valid`, which can be omitted when every pair is valid.

| Field | Shape | Description |
|---|---|---|
| `source` | `[N,K,D]` | Source samples on the unit sphere |
| `target` | `[N,K,D]` | Paired training endpoints |
| `target_group_ids` | `[N,K]` signed integer | One nonnegative group ID per valid target, in the same order as the paired targets |
| `positive_group_ids` | `[N,P]` signed integer | Each user's training-positive group IDs, padded to length `P` with `-1` |
| `target_valid` | `[N,K]` bool | `true` for a real source–target pair and `false` for padding. Defaults to all `true` |
| `history` | `[N,H,D]` | Observed-history semantic embeddings |
| `history_mask` | `[N,H]` bool | History padding mask |
| `evidence` | `[N,E,D]` | Collaborative-evidence semantic embeddings |
| `evidence_mask` | `[N,E]` bool | Evidence padding mask |

Use the same group ID across both arrays and all users for the same item or duplicate caption. Each user needs at least one valid target and one nonnegative training-positive group ID. Exclude retrieved evidence and held-out evaluation labels from the training positives.

The history-conditioned transport ignores the evidence arrays. They remain part of the shared contract so the same training file can be used for both transport variants.

## Source Calibration NPZ

`scripts/train_source_calibration.py` requires `target_valid` and uses no group IDs. Its source and target counts may differ.

| Field | Shape | Description |
|---|---|---|
| `source` | `[N,K,D]` | Source samples used by the calibration stage |
| `target` | `[N,M,D]` | User target embeddings, padded along `M` |
| `target_valid` | `[N,M]` bool | `true` for a real target and `false` for padding |
| `history`, `history_mask` | As above | Observed-history condition |
| `evidence`, `evidence_mask` | As above | Collaborative-evidence condition |

Every user must have at least one valid target. The evaluator ignores padded targets in Energy and Coverage.

## Generation NPZ

`scripts/generate_embeddings.py` reads `user_id`, `source`, `history`, `history_mask`, `evidence`, and `evidence_mask`. Its output contains `user_id` and `generated`, where `generated` holds the transport endpoints $z$. Pass this file to `scripts/generate_captions.py` to decode each endpoint into a caption $\widehat{X}$.

## Embedding Evaluation NPZ

For Table 1, re-encode every decoded caption with the same frozen Chinese-CLIP text encoder used for history and held-out targets. L2-normalize the embeddings and store $e(\widehat{X})$ in the evaluation file's `generated` array. Preserve user and sample order, including duplicates. Copying the transport endpoints directly would skip caption decoding and re-encoding.

`recdiffusion evaluate` reads:

| Field | Shape | Description |
|---|---|---|
| `user_id` | `[U]` | Stable integer user identifier |
| `generated` | `[U,K,D]` | Re-encoded generated-caption embeddings |
| `history_values` | `[sum H_u,D]` | Concatenated history embeddings |
| `history_offsets` | `[U+1]` | Ragged history offsets |
| `target_values` | `[sum M_u,D]` | Concatenated held-out target embeddings |
| `target_offsets` | `[U+1]` | Ragged target offsets |

Offsets must start at zero, be monotonically nondecreasing, and end at the number of rows in the corresponding values array. All methods in a comparison must use the same user axis, targets, and number of generated samples per user.

## Judge Aggregation JSON

`scripts/aggregate_judge.py` accepts either a `judges` object for a Table 2 comparison or a `users` array for IVC alone. Both modes read local records. See [Evaluation Protocol](PROTOCOL.md#table-2-judge-aggregation) for scoring and eligibility.

### Table 2

Use one file per dataset and baseline. The first method is the one being evaluated. The second is the baseline.

```bash
python scripts/aggregate_judge.py --input annotations.json --methods ours baseline --output scores.json
```

This minimal synthetic example contains one judge and one user. Add each additional judge under its own key inside `judges`.

```json
{
  "judges": {
    "judge_1": {
      "users": [{
        "user_id": 1,
        "incremental_target_ids": ["T1"],
        "p3": {
          "ours": {"rows": [{"generation_id": "G1", "status": "ok", "quality": 2}]},
          "baseline": {"rows": [{"generation_id": "G1", "status": "ok", "quality": 1}]}
        },
        "p4": {"0": {"overall": "A"}, "1": {"overall": "tie"}},
        "p5": {
          "ours": {
            "0": {"candidate_order": ["G1"], "rows": [{"target_id": "T1", "status": "ok", "scores": [3]}]},
            "1": {"candidate_order": ["G1"], "rows": [{"target_id": "T1", "status": "ok", "scores": [2]}]}
          },
          "baseline": {
            "0": {"candidate_order": ["G1"], "rows": [{"target_id": "T1", "status": "ok", "scores": [2]}]},
            "1": {"candidate_order": ["G1"], "rows": [{"target_id": "T1", "status": "ok", "scores": [2]}]}
          }
        }
      }]
    }
  }
}
```

- Use unique user IDs within each judge. Supply the incremental target IDs from P1 and P2, using `[]` when no target qualifies.
- Key `p3` and `p5` by the actual method names passed to `--methods`. Keep generation IDs stable within a method across both shuffles. P3 has one quality score per caption, from 0 to 2. Uncertain rows use `"status": "uncertain"` and `"quality": null`.
- In order `"0"` the first method is A. In order `"1"` it is B. Assign these keys according to the actual presentation, even when the requests ran in reverse order. Keep the P4 `overall` labels as displayed (`A`, `B`, `tie`, `insufficient`). Extra diagnostics are ignored.
- Each P5 `candidate_order` lists the full P3 generation ID set exactly once. Each target row has one score from 0 to 3 per candidate in that order. Uncertain rows use `"status": "uncertain"` and `"scores": null`.

The output records `methods`, `n_judges`, each judge's `cohort_users`, metric-specific `n_users` and `table2` scores, and a top-level `table2` with the panel means. The example yields `{"wr": 75, "delta_bm": 0.5, "delta_vc": 100, "delta_ivc": 100}`. Supply all five judges for the paper's panel.

### IVC only

For precomputed validity, retain the top-level `users` array. The original per-user output, bootstrap intervals, `--bootstrap` and `--seed` apply in this mode. Each user record contains:

```json
{
  "user_id": 0,
  "incremental_target_ids": ["T001"],
  "validity": {
    "method_a": {
      "0": {"T001": 1},
      "1": {"T001": 1}
    }
  }
}
```

Each validity value is `0`, `1`, or `null`. A `null` value denotes an incomplete annotation. The cohort size is inferred from `users`; the number of candidates in a semantic-matching task is inferred from `candidate_order`.

## Array Preparation

`scripts/prepare_arrays.py` accepts one `--array NAME=PATH` argument per required field, writes a compressed NPZ, and validates it with the corresponding loader before returning successfully.
