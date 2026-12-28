"""Offline validation and aggregation for the frozen LLM-judge protocol."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

INCREMENTAL_STATES = frozenset({"weak_observed", "weak_partial", "not_observed"})
ORDERS = ("0", "1")


def classify_aspect_states(
    aspect_ids: Sequence[str], p2_rows: Sequence[Mapping[str, Any]]
) -> dict[str, dict[str, int | str]]:
    """Combine every history chunk before assigning the five frozen states."""
    counts = {aspect_id: Counter() for aspect_id in aspect_ids}
    for row in p2_rows:
        groups = {
            "direct": row.get("direct_aspect_ids", []),
            "related": row.get("related_aspect_ids", []),
            "uncertain": row.get("uncertain_aspect_ids", []),
        }
        flattened = [aspect for values in groups.values() for aspect in values]
        if len(flattened) != len(set(flattened)):
            raise ValueError("P2 relation groups must be mutually exclusive per history row")
        unknown = set(flattened) - set(aspect_ids)
        if unknown:
            raise ValueError(f"P2 returned unknown aspects: {sorted(unknown)}")
        for relation, values in groups.items():
            for aspect_id in values:
                counts[aspect_id][relation] += 1

    output = {}
    for aspect_id in aspect_ids:
        count = counts[aspect_id]
        if count["direct"] >= 2:
            state = "observed"
        elif count["uncertain"] >= 1:
            state = "uncertain"
        elif count["direct"] == 1:
            state = "weak_observed"
        elif count["related"] >= 1:
            state = "weak_partial"
        else:
            state = "not_observed"
        output[aspect_id] = {
            "state": state,
            "direct_count": count["direct"],
            "related_count": count["related"],
            "uncertain_count": count["uncertain"],
        }
    return output


def incremental_target_ids(
    aspects: Sequence[Mapping[str, Any]], states: Mapping[str, Mapping[str, Any]]
) -> set[str]:
    """Return scoreable targets in weak-history states, not strict semantic novelty."""
    result = set()
    for aspect in aspects:
        aspect_id = str(aspect["aspect_id"])
        if states[aspect_id]["state"] in INCREMENTAL_STATES:
            result.update(map(str, aspect["target_ids"]))
    return result


def quality_map(p3_result: Mapping[str, Any]) -> dict[str, int | None]:
    result = {}
    for row in p3_result["rows"]:
        generation_id = str(row["generation_id"])
        if generation_id in result:
            raise ValueError("duplicate P3 generation ID")
        quality = int(row["quality"]) if row["status"] == "ok" else None
        if quality is not None and quality not in (0, 1, 2):
            raise ValueError("P3 quality must be 0, 1 or 2")
        result[generation_id] = quality
    return result


def _target_scores(
    p5_result: Mapping[str, Any], generation_quality: Mapping[str, int | None]
) -> tuple[dict[str, int | None], dict[str, int | None]]:
    """Read each P5 row once, applying P3 quality only to coverage."""
    order = list(map(str, p5_result["candidate_order"]))
    if not order or len(order) != len(set(order)):
        raise ValueError("P5 requires distinct, nonempty candidates")
    if set(order) - set(generation_quality):
        raise ValueError("P5 candidates and P3 generation IDs differ")
    best_match, validity = {}, {}
    for row in p5_result["rows"]:
        target_id = str(row["target_id"])
        if target_id in best_match:
            raise ValueError("duplicate P5 target ID")
        if row["status"] != "ok":
            best_match[target_id] = validity[target_id] = None
            continue
        scores = row["scores"]
        if len(scores) != len(order) or any(score not in (0, 1, 2, 3) for score in scores):
            raise ValueError("P5 score axis is invalid")
        best_match[target_id] = max(scores)
        validity[target_id] = int(
            any(score >= 2 and generation_quality[gid] == 2 for gid, score in zip(order, scores))
        )
    return best_match, validity


def target_validity(
    p5_result: Mapping[str, Any], generation_quality: Mapping[str, int | None]
) -> dict[str, int | None]:
    """A target is covered when semantic score >=2 and generation quality ==2."""
    return _target_scores(p5_result, generation_quality)[1]


def score_user_targets(user: Mapping[str, Any], methods: Sequence[str]) -> dict[str, Any]:
    """Join P3 and P5 by generation ID, retaining both presentation orders."""
    best_match, validity = {}, {}
    for method in methods:
        quality = quality_map(user["p3"][method])
        best_match[method], validity[method] = {}, {}
        for order in ORDERS:
            p5 = user["p5"][method][order]
            if set(map(str, p5["candidate_order"])) != set(quality):
                raise ValueError("P5 must score the complete P3 candidate set")
            best_match[method][order], validity[method][order] = _target_scores(p5, quality)
    return {
        "user_id": user["user_id"],
        "incremental_target_ids": user["incremental_target_ids"],
        "best_match": best_match,
        "validity": validity,
    }


def _check_users(users: Sequence[Mapping[str, Any]]) -> None:
    user_ids = [user["user_id"] for user in users]
    if len(user_ids) != len(set(user_ids)):
        raise ValueError("judge cohort contains duplicate user IDs")


def aggregate_win_rate(users: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Percentage for the first method, appearing as A in order 0 and B in order 1."""
    _check_users(users)
    values = []
    for user in users:
        points = []
        for order, ours in zip(ORDERS, ("A", "B")):
            response = user["p4"].get(order)
            decision = response["overall"] if response is not None else None
            if decision in (None, "insufficient"):
                continue
            if decision not in ("A", "B", "tie"):
                raise ValueError(f"invalid P4 overall decision: {decision!r}")
            points.append(0.5 if decision == "tie" else float(decision == ours))
        if len(points) == len(ORDERS):
            values.append(sum(points) / len(points))
    return {"estimate": 100 * float(np.mean(values)) if values else None, "n_users": len(values)}


def _aggregate_targets(
    users: Sequence[Mapping[str, Any]],
    *,
    methods: Sequence[str],
    metric: str,
    orders: Sequence[str] = ORDERS,
    bootstrap_resamples: int | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Keep a paired target intersection before averaging within and across users."""
    _check_users(users)
    field = "best_match" if metric == "bm" else "validity"
    per_user = []
    for user in users:
        if metric == "ivc":
            candidates = set(map(str, user["incremental_target_ids"]))
        else:
            candidates = set(user[field][methods[0]][str(orders[0])])
        common = sorted(
            target_id
            for target_id in candidates
            if all(
                user[field][method][str(order)].get(target_id) is not None
                for method in methods
                for order in orders
            )
        )
        values = None
        if common:
            values = {
                method: float(
                    np.mean(
                        [
                            user[field][method][str(order)][target_id]
                            for target_id in common
                            for order in orders
                        ]
                    )
                )
                for method in methods
            }
        per_user.append({"user_id": user["user_id"], "common_targets": common, metric: values})

    summary = {}
    rng = np.random.default_rng(seed)
    for method in methods:
        values = np.asarray(
            [row[metric][method] for row in per_user if row[metric] is not None], dtype=np.float64
        )
        summary[method] = {
            "estimate": float(values.mean()) if len(values) else None,
            "n_users": len(values),
        }
        if bootstrap_resamples is None:
            continue
        if not len(values):
            summary[method].update(ci_low=None, ci_high=None)
            continue
        draws = values[rng.integers(0, len(values), size=(bootstrap_resamples, len(values)))].mean(1)
        summary[method].update(
            ci_low=float(np.quantile(draws, 0.025)),
            ci_high=float(np.quantile(draws, 0.975)),
        )
    return {"cohort_users": len(users), "summary": summary, "per_user": per_user}


def aggregate_best_match(
    users: Sequence[Mapping[str, Any]], *, methods: Sequence[str]
) -> dict[str, Any]:
    """Aggregate the per-target P5 maxima from score_user_targets on the 0–3 scale."""
    return _aggregate_targets(users, methods=methods, metric="bm")


def aggregate_valid_coverage(
    users: Sequence[Mapping[str, Any]], *, methods: Sequence[str]
) -> dict[str, Any]:
    """Aggregate per-target validity across all comparable held-out targets."""
    return _aggregate_targets(users, methods=methods, metric="vc")


def aggregate_ivc_users(
    users: Sequence[Mapping[str, Any]],
    *,
    methods: Sequence[str],
    orders: Sequence[str] = ORDERS,
    bootstrap_resamples: int | None = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Target-within-user, presentation-order averaged, then user-macro IVC."""
    return _aggregate_targets(
        users, methods=methods, metric="ivc", orders=orders,
        bootstrap_resamples=bootstrap_resamples, seed=seed,
    )


def _judge_result(users: Sequence[Mapping[str, Any]], methods: Sequence[str]) -> dict[str, Any]:
    ours, baseline = methods
    wr = aggregate_win_rate(users)
    scored = [score_user_targets(user, methods) for user in users]
    table = {"wr": wr["estimate"]}
    counts = {"wr": wr["n_users"]}
    for metric, summary, scale in (
        ("bm", aggregate_best_match(scored, methods=methods)["summary"], 1),
        ("vc", aggregate_valid_coverage(scored, methods=methods)["summary"], 100),
        ("ivc", aggregate_ivc_users(scored, methods=methods, bootstrap_resamples=None)["summary"], 100),
    ):
        counts[metric] = summary[ours]["n_users"]
        table[f"delta_{metric}"] = (
            scale * (summary[ours]["estimate"] - summary[baseline]["estimate"])
            if counts[metric] else None
        )
    return {"cohort_users": len(users), "n_users": counts, "table2": table}


def aggregate_judges(
    judges: Mapping[str, Mapping[str, Any]], *, methods: Sequence[str]
) -> dict[str, Any]:
    """Equal-weight judge scores for one dataset and one ordered method pair."""
    if len(methods) != 2 or len(set(methods)) != 2:
        raise ValueError("Table 2 requires two distinct methods, ours followed by baseline")
    if not judges:
        raise ValueError("at least one judge is required")
    results = {name: _judge_result(data["users"], methods) for name, data in judges.items()}
    table = {}
    for key in ("wr", "delta_bm", "delta_vc", "delta_ivc"):
        scores = [row["table2"][key] for row in results.values()]
        # Never silently drop a judge from a single column.
        table[key] = float(np.mean(scores)) if None not in scores else None
    return {"methods": list(methods), "n_judges": len(results), "judges": results, "table2": table}
