import json
import runpy
import sys
from pathlib import Path

import pytest

from recdiffusion.judge import (
    aggregate_best_match,
    aggregate_ivc_users,
    aggregate_judges,
    aggregate_valid_coverage,
    aggregate_win_rate,
    classify_aspect_states,
    incremental_target_ids,
    score_user_targets,
    target_validity,
)


def test_aspect_state_precedence_and_incremental_targets() -> None:
    rows = [
        {
            "direct_aspect_ids": ["A", "B"],
            "related_aspect_ids": ["C"],
            "uncertain_aspect_ids": ["D"],
        },
        {
            "direct_aspect_ids": ["A"],
            "related_aspect_ids": [],
            "uncertain_aspect_ids": [],
        },
    ]
    states = classify_aspect_states(["A", "B", "C", "D", "E"], rows)
    assert [states[key]["state"] for key in "ABCDE"] == [
        "observed",
        "weak_observed",
        "weak_partial",
        "uncertain",
        "not_observed",
    ]
    aspects = [{"aspect_id": key, "target_ids": [f"T{key}"]} for key in "ABCDE"]
    assert incremental_target_ids(aspects, states) == {"TB", "TC", "TE"}


def test_validity_requires_semantic_and_quality() -> None:
    p5 = {
        "candidate_order": ["G1", "G2"],
        "rows": [
            {"target_id": "T1", "status": "ok", "scores": [3, 0]},
            {"target_id": "T2", "status": "ok", "scores": [1, 2]},
        ],
    }
    assert target_validity(p5, {"G1": 1, "G2": 2}) == {"T1": 0, "T2": 1}


def test_users_without_incremental_targets_are_missing() -> None:
    result = aggregate_ivc_users(
        [
            {
                "user_id": 1,
                "incremental_target_ids": [],
                "validity": {"ours": {"0": {}, "1": {}}},
            }
        ],
        methods=["ours"],
        bootstrap_resamples=10,
    )
    assert result["cohort_users"] == 1
    assert result["summary"]["ours"]["estimate"] is None
    assert result["summary"]["ours"]["n_users"] == 0


def test_judge_cohort_size_is_derived_from_input() -> None:
    users = [
        {
            "user_id": user_id,
            "incremental_target_ids": ["T1"],
            "validity": {"method": {"0": {"T1": 1}, "1": {"T1": 1}}},
        }
        for user_id in (11, 23, 47)
    ]
    result = aggregate_ivc_users(users, methods=["method"], bootstrap_resamples=10)
    assert result["cohort_users"] == 3
    assert result["summary"]["method"]["n_users"] == 3


def test_duplicate_judge_users_are_rejected() -> None:
    users = [
        {
            "user_id": 5,
            "incremental_target_ids": [],
            "validity": {"method": {"0": {}, "1": {}}},
        },
        {
            "user_id": 5,
            "incremental_target_ids": [],
            "validity": {"method": {"0": {}, "1": {}}},
        },
    ]
    try:
        aggregate_ivc_users(users, methods=["method"], bootstrap_resamples=10)
    except ValueError as error:
        assert "duplicate user IDs" in str(error)
    else:
        raise AssertionError("duplicate users must fail")


METHODS = ("ours", "baseline")


def _p4(ab, ba):
    return {"0": {"overall": ab}, "1": {"overall": ba}}


def _user(user_id, ours, baseline):
    user = {
        "user_id": user_id,
        "incremental_target_ids": ["T1"],
        "p3": {},
        "p4": _p4("A", "B"),
        "p5": {},
    }
    for method, targets in zip(METHODS, (ours, baseline)):
        user["p3"][method] = {"rows": [
            {"generation_id": "G1", "status": "ok", "quality": 1},
            {"generation_id": "G2", "status": "ok", "quality": 2},
        ]}
        user["p5"][method] = {}
        for order, step in (("0", 1), ("1", -1)):
            user["p5"][method][order] = {
                "candidate_order": ["G1", "G2"][::step],
                "rows": [
                    {"target_id": f"T{i}", "status": "ok", "scores": scores[::step]}
                    for i, scores in enumerate(targets, start=1)
                ],
            }
    return user


@pytest.mark.parametrize("ab,ba,expected", [
    ("A", "B", 100), ("B", "A", 0), ("A", "A", 50),
    ("A", "tie", 75), ("tie", "A", 25), ("tie", "tie", 50),
])
def test_win_rate_restores_method_identity_in_each_order(ab, ba, expected):
    users = [
        {"user_id": 1, "p4": _p4(ab, ba)},
        {"user_id": 2, "p4": _p4("insufficient", "B")},
        {"user_id": 3, "p4": {"0": {"overall": "A"}}},
    ]
    assert aggregate_win_rate(users) == {"estimate": expected, "n_users": 1}


def test_macro_average_uses_unfiltered_bm_and_same_caption_for_validity():
    users = [
        _user(1, [[3, 2]], [[1, 0]]),
        _user(2, [[3, 0], [1, 0], [0, 2]], [[0, 2], [0, 2], [0, 2]]),
    ]
    users[1]["p4"] = _p4("B", "tie")
    scored = [score_user_targets(user, METHODS) for user in users]
    bm = aggregate_best_match(scored, methods=METHODS)
    vc = aggregate_valid_coverage(scored, methods=METHODS)
    assert bm["summary"]["ours"]["estimate"] == 2.5
    assert vc["per_user"][0]["vc"]["ours"] == 1
    assert vc["per_user"][1]["vc"]["ours"] == pytest.approx(1 / 3)
    output = aggregate_judges({"judge": {"users": users}}, methods=METHODS)
    assert output["table2"] == pytest.approx({
        "wr": 62.5, "delta_bm": 1, "delta_vc": 100 / 6, "delta_ivc": 0,
    })


def test_intersection_across_methods_and_orders_is_metric_specific():
    user = _user(1, [[3, 0], [0, 2]], [[0, 2], [1, 0]])
    user["p4"] = _p4("A", "insufficient")
    user["p5"]["baseline"]["1"]["rows"][0].update(status="uncertain", scores=None)
    user["p5"]["ours"]["1"]["rows"][1]["scores"] = [1, 0]
    result = aggregate_judges({"j": {"users": [user]}}, methods=METHODS)
    # Only T2 survives, with a hit for ours in just one order. T1 was the only incremental target.
    assert result["table2"] == {"wr": None, "delta_bm": 0.5, "delta_vc": 50, "delta_ivc": None}
    assert result["judges"]["j"]["n_users"] == {"wr": 0, "bm": 1, "vc": 1, "ivc": 0}


def test_uncertain_quality_does_not_remove_semantic_scores_or_establish_a_hit():
    user = _user(1, [[0, 3]], [[0, 2]])
    user["p3"]["ours"]["rows"][1].update(status="uncertain", quality=None)
    result = aggregate_judges({"j": {"users": [user]}}, methods=METHODS)
    assert result["table2"] == {"wr": 100, "delta_bm": 1, "delta_vc": -100, "delta_ivc": -100}


def test_no_common_targets_leaves_win_rate_intact():
    user = _user(1, [[0, 3]], [[0, 2]])
    user["p5"]["baseline"]["0"]["rows"] = []
    result = aggregate_judges({"j": {"users": [user]}}, methods=METHODS)
    assert result["table2"] == {"wr": 100, "delta_bm": None, "delta_vc": None, "delta_ivc": None}


def test_judges_have_equal_weight_independent_of_user_count():
    first = _user(1, [[0, 3]], [[0, 1]])
    others = [_user(i, [[0, 1]], [[0, 2]]) for i in range(3)]
    for user in others:
        user["p4"] = _p4("B", "A")
    panel = {"first": {"users": [first]}, **{f"j{i}": {"users": others} for i in range(4)}}
    result = aggregate_judges(panel, methods=METHODS)
    assert result["n_judges"] == 5
    assert result["table2"] == pytest.approx({
        "wr": 20, "delta_bm": -0.4, "delta_vc": -60, "delta_ivc": -60,
    })
    first["incremental_target_ids"] = []
    incomplete = aggregate_judges(panel, methods=METHODS)
    assert incomplete["table2"]["delta_ivc"] is None
    assert incomplete["table2"]["delta_vc"] == -60


def test_malformed_judge_panel_and_rows_are_rejected():
    user = _user(1, [[3, 1]], [[0, 1]])
    panel = {"j": {"users": [user]}}
    with pytest.raises(ValueError, match="at least one judge"):
        aggregate_judges({}, methods=METHODS)
    with pytest.raises(ValueError, match="distinct methods"):
        aggregate_judges(panel, methods=("ours", "ours"))
    with pytest.raises(ValueError, match="duplicate user IDs"):
        aggregate_judges({"j": {"users": [user, user]}}, methods=METHODS)
    with pytest.raises(ValueError, match="P4"):
        aggregate_win_rate([{"user_id": 1, "p4": _p4("unknown", "A")}])
    user["p5"]["ours"]["0"]["rows"][0]["scores"] = [4, 0]
    with pytest.raises(ValueError, match="P5 score axis"):
        aggregate_judges(panel, methods=METHODS)


def test_cli_supports_table_and_original_ivc_input(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "aggregate_judge.py"
    source, dest = tmp_path / "in.json", tmp_path / "out.json"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--methods", *METHODS, "--input", str(source), "--output", str(dest),
        "--bootstrap", "10", "--seed", "88",
    ])
    user = _user(1, [[0, 2]], [[1, 0]])
    source.write_text(json.dumps({"judges": {"j": {"users": [user]}}}))
    runpy.run_path(str(script), run_name="__main__")
    assert json.loads(dest.read_text())["table2"] == {
        "wr": 100, "delta_bm": 1, "delta_vc": 100, "delta_ivc": 100,
    }
    legacy = score_user_targets(user, METHODS)
    del legacy["best_match"]
    source.write_text(json.dumps({"users": [legacy]}))
    runpy.run_path(str(script), run_name="__main__")
    assert json.loads(dest.read_text()) == aggregate_ivc_users(
        [legacy], methods=METHODS, bootstrap_resamples=10, seed=88,
    )
