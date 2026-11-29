"""Run same-holdout comparisons and export first-piece routing decisions."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from .decisions import HOLD, RECHECK, RELEASE_CANDIDATE, ROUTES, triage
from .fitting import fit_models, group_holdout
from .records import FirstPiece, parse_rows
from .spec import FAIL, FEATURES, HARD_LIMITS, METHOD, PASS, PENDING, TITLE, validate_options


def cost_summary(actual: list[bool], candidate: list[bool], false_pass_cost: float) -> dict:
    false_passes = sum(failed and release for failed, release in zip(actual, candidate, strict=True))
    false_interventions = sum(not failed and not release for failed, release in zip(actual, candidate, strict=True))
    failures = sum(actual)
    passes = len(actual) - failures
    return {
        "false_passes": false_passes,
        "false_pass_rate": false_passes / failures,
        "caught_failures": failures - false_passes,
        "good_pieces_intervened": false_interventions,
        "good_piece_intervention_rate": false_interventions / passes,
        "release_candidates": sum(candidate),
        "total_cost": false_pass_cost * false_passes + false_interventions,
    }


def analyze(rows: list[FirstPiece], options: dict) -> dict:
    """Return JSON-ready holdout evidence and the current first-piece queue."""
    config = validate_options(options)
    if not isinstance(rows, list) or not rows:
        raise ValueError("分析至少需要一条首件记录")
    if all(isinstance(row, dict) for row in rows):
        rows = parse_rows(rows)
    elif not all(isinstance(row, FirstPiece) for row in rows):
        raise ValueError("分析数据须来自 parse_rows 或使用同一 CSV 行格式")

    ordered = sorted(rows, key=lambda row: row.piece_id)
    history = [row for row in ordered if row.outcome != PENDING]
    pending = [row for row in ordered if row.outcome == PENDING]
    cost, margin = config["false_pass_cost"], config["review_margin"]
    partition = group_holdout(history, config["holdout_fraction"], config["seed"])
    models = fit_models(partition.train, cost, config["seed"])

    scored = partition.holdout + pending
    scaled = models.scaler.transform([row.features() for row in scored])
    weighted_scores = models.weighted.decision_function(scaled)
    unweighted_scores = models.unweighted.decision_function(scaled)
    weighted_terms = scaled * models.weighted.coef_[0]
    unweighted_terms = scaled * models.unweighted.coef_[0]
    score_arrays = (weighted_scores, unweighted_scores, weighted_terms, unweighted_terms)
    if not all(np.isfinite(values).all() for values in score_arrays):
        raise ValueError("风险评分产生了非有限数值")

    items = []
    for row, w_score, u_score, w_terms, u_terms in zip(
        scored, *(values.tolist() for values in score_arrays),
        strict=True,
    ):
        decision = triage(row, w_score, w_terms, margin)
        baseline = triage(row, u_score, u_terms, margin)
        items.append({
            **asdict(row),
            "source": "pending" if row.outcome == PENDING else "holdout",
            "weighted_margin": w_score,
            "unweighted_margin": u_score,
            "decision": decision.route,
            "unweighted_decision": baseline.route,
            "reason_code": decision.reason_code,
            "reason": decision.reason,
            "next_action": decision.next_action,
        })

    holdout_count = len(partition.holdout)
    holdout_items, pending_items = items[:holdout_count], items[holdout_count:]
    actual = [row.outcome == FAIL for row in partition.holdout]
    comparison = {}
    for label, score_key, decision_key in (
        ("weighted", "weighted_margin", "decision"),
        ("unweighted", "unweighted_margin", "unweighted_decision"),
    ):
        raw_candidate = [item[score_key] < 0 for item in holdout_items]
        policy_candidate = [item[decision_key] == RELEASE_CANDIDATE for item in holdout_items]
        routes = Counter(item[decision_key] for item in holdout_items)
        comparison[label] = {
            "raw_sign": cost_summary(actual, raw_candidate, cost),
            "triage": {
                **cost_summary(actual, policy_candidate, cost),
                "hold": routes[HOLD],
                "recheck": routes[RECHECK],
            },
        }

    weighted = comparison["weighted"]["triage"]
    unweighted = comparison["unweighted"]["triage"]
    pending_routes = Counter(item["decision"] for item in pending_items)
    pending_items.sort(key=lambda item: (
        ROUTES.index(item["decision"]), item["reason_code"] != "hard_limit",
        -item["weighted_margin"], item["piece_id"],
    ))
    serialized = json.dumps(
        [asdict(row) for row in ordered], sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return {
        "metrics": {
            "holdout_rows": holdout_count,
            "holdout_failures": sum(actual),
            "holdout_passes": holdout_count - sum(actual),
            "weighted_false_passes": weighted["false_passes"],
            "unweighted_false_passes": unweighted["false_passes"],
            "weighted_cost": weighted["total_cost"],
            "unweighted_cost": unweighted["total_cost"],
            "cost_saved": unweighted["total_cost"] - weighted["total_cost"],
            "pending_rows": len(pending_items),
        },
        "items": pending_items + holdout_items,
        "details": {
            "title": TITLE,
            "method": METHOD,
            "options": config,
            "input_sha256": sha256(serialized.encode("utf-8")).hexdigest(),
            "split": {
                "group_field": "dress_run_id",
                "train_groups": partition.train_groups,
                "holdout_groups": partition.holdout_groups,
                "train_rows": len(partition.train),
                "holdout_rows": holdout_count,
                "train_class_counts": {
                    outcome: sum(row.outcome == outcome for row in partition.train) for outcome in (PASS, FAIL)
                },
                "holdout_class_counts": {PASS: holdout_count - sum(actual), FAIL: sum(actual)},
            },
            "policy": {
                "fail_class": 1,
                "hold_at_or_above_margin": 0.0,
                "release_candidate_strictly_below_margin": -margin,
                "hold_at_or_above_measurement_limits": dict(HARD_LIMITS),
                "manual_signoff_required": True,
                "cost_definition": "误放行代价 × 不合格放行候选数 + 未进入放行候选的合格件数",
                "margin_definition": "训练集标准化后的特征点积加截距，分数越高越倾向不合格",
            },
            "model": {
                "features": list(FEATURES),
                "weighted_class_weights": {PASS: 1.0, FAIL: cost},
                "unweighted_class_weights": {PASS: 1.0, FAIL: 1.0},
                "C": 1.0,
            },
            "holdout_comparison": comparison,
            "pending_routes": {route: pending_routes[route] for route in ROUTES},
        },
    }
