"""Month-level cost comparison across several signed first-piece evaluations.

The per-run split in :func:`~src.domain.evaluation.analyze` has no knowledge of
the other runs.  When a month contains many signed evaluations the same dressing
batch can end up held out in one evaluation and trained on in another, which
leaks label information across the month's comparison.  This module builds one
month-wide account from the booked evaluations instead:

* a single group-disjoint holdout batch set is selected across every eligible
  evaluation of the month, and those batches are removed from the training rows
  of *every* booked evaluation, so a held-out batch never trains any model;
* each held-out batch is assigned to exactly one evaluation, so its first
  pieces are scored once for the whole month instead of once per evaluation;
* weighted and equal-weight models in an evaluation are fit on the same training
  rows, scored on the same held-out rows and judged with the same cost rule, so
  their month totals are directly comparable;
* every signed evaluation that has both pass and fail records is booked, so the
  comparison draws on as many complete evaluations as the month offers.

The functions here are pure: rows arriving from the service layer already have
late batch corrections applied up to the requested effective time.
"""

from dataclasses import dataclass

import numpy as np

from .decisions import RELEASE_CANDIDATE, triage
from .evaluation import cost_summary
from .fitting import fit_models, select_groups
from .records import FirstPiece
from .spec import FAIL, PASS, PENDING, validate_options


@dataclass(frozen=True)
class MonthEvaluation:
    """One signed evaluation feeding the month, identified by its run id."""

    run_id: int
    rows: tuple[FirstPiece, ...]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _block(actual: list[bool], candidate: list[bool], cost: float) -> dict:
    """Wrap the shared cost summary with the holdout row counts used in totals."""
    summary = cost_summary(actual, candidate, cost)
    failures = sum(actual)
    return {
        "holdout_rows": len(actual),
        "holdout_failures": failures,
        "holdout_passes": len(actual) - failures,
        "false_passes": summary["false_passes"],
        "failed_passes_caught": summary["caught_failures"],
        "good_pieces_intervened": summary["good_pieces_intervened"],
        "release_candidates": summary["release_candidates"],
        "total_cost": summary["total_cost"],
    }


def _score(model, scaler, rows: list[FirstPiece]) -> list[tuple[float, list[float]]]:
    scaled = scaler.transform([row.features() for row in rows])
    scores = model.decision_function(scaled)
    terms = scaled * model.coef_[0]
    if not (np.isfinite(scores).all() and np.isfinite(terms).all()):
        raise ValueError("风险评分产生了非有限数值")
    return list(zip(scores.tolist(), terms.tolist(), strict=True))


def _history(evaluation: MonthEvaluation) -> list[FirstPiece]:
    return [row for row in evaluation.rows if row.outcome != PENDING]


def _evaluate(evaluation: MonthEvaluation, train: list[FirstPiece], held: list[FirstPiece],
              cost: float, margin: float, seed: int) -> dict:
    models = fit_models(train, cost, seed)
    actual = [row.outcome == FAIL for row in held]
    blocks = {}
    for label, model in (("weighted", models.weighted), ("unweighted", models.unweighted)):
        candidate = [
            triage(row, score, terms, margin).route == RELEASE_CANDIDATE
            for row, (score, terms) in zip(held, _score(model, models.scaler, held), strict=True)
        ]
        blocks[label] = _block(actual, candidate, cost)
    return {
        "run_id": evaluation.run_id,
        "train_rows": len(train),
        "holdout_rows": len(held),
        "holdout_groups": sorted({row.dress_run_id for row in held}),
        "weighted": blocks["weighted"],
        "unweighted": blocks["unweighted"],
    }


def _assign_holdout(eligible: list[MonthEvaluation], history: dict[int, list[FirstPiece]],
                    holdout_groups: set[str], fittable: set[int]) -> dict[str, int]:
    """Give every held-out batch to one evaluation, spreading the load."""
    batches_by_run = {
        evaluation.run_id: {row.dress_run_id for row in history[evaluation.run_id]} & holdout_groups
        for evaluation in eligible
    }
    owner: dict[str, int] = {}
    owned: dict[int, int] = {evaluation.run_id: 0 for evaluation in eligible}
    for batch in sorted(holdout_groups):
        candidates = sorted(
            (evaluation.run_id for evaluation in eligible
             if evaluation.run_id in fittable and batch in batches_by_run[evaluation.run_id]),
            key=lambda run_id: (owned[run_id], run_id),
        )
        if candidates:
            owner[batch] = candidates[0]
            owned[candidates[0]] += 1
    return owner


def build_month_account(evaluations: list[MonthEvaluation], options: dict, month: str) -> dict:
    """Return a JSON-ready month-wide weighted-versus-equal-weight account."""
    config = validate_options(options)
    cost, margin = config["false_pass_cost"], config["review_margin"]
    if not isinstance(evaluations, list) or not evaluations:
        raise ValueError("月度对比至少需要一份已签评估")

    history: dict[int, list[FirstPiece]] = {}
    eligible: list[MonthEvaluation] = []
    excluded: list[dict] = []
    for evaluation in evaluations:
        rows = _history(evaluation)
        if evaluation.run_id in history:
            raise ValueError(f"评估 {evaluation.run_id} 在月度对比中重复出现")
        if not {PASS, FAIL} <= {row.outcome for row in rows}:
            excluded.append({"run_id": evaluation.run_id, "reason": "缺少合格或不合格样本，不构成可对比的已签评估"})
            continue
        history[evaluation.run_id] = rows
        eligible.append(evaluation)
    if not eligible:
        raise ValueError("本月没有同时包含合格与不合格记录的已签评估")

    labels_by_group: dict[str, set[str]] = {}
    for evaluation in eligible:
        for row in history[evaluation.run_id]:
            labels_by_group.setdefault(row.dress_run_id, set()).add(row.outcome)
    holdout_groups = select_groups(labels_by_group, config["holdout_fraction"], config["seed"])

    train: dict[int, list[FirstPiece]] = {}
    fittable: set[int] = set()
    for evaluation in eligible:
        kept = [row for row in history[evaluation.run_id] if row.dress_run_id not in holdout_groups]
        train[evaluation.run_id] = kept
        if {PASS, FAIL} <= {row.outcome for row in kept}:
            fittable.add(evaluation.run_id)
        else:
            excluded.append({"run_id": evaluation.run_id, "reason": "留出后训练批次只剩单一类别，无法拟合"})

    owner = _assign_holdout(eligible, history, holdout_groups, fittable)

    booked: list[dict] = []
    for evaluation in eligible:
        run_id = evaluation.run_id
        if run_id not in fittable:
            continue
        held = [row for row in history[run_id] if owner.get(row.dress_run_id) == run_id]
        if not held:
            excluded.append({"run_id": run_id, "reason": "未分配到任何留出批次"})
            continue
        booked.append(_evaluate(evaluation, train[run_id], held, cost, margin, config["seed"]))

    if not booked:
        raise ValueError("本月没有可计入的已签评估：留出批次无法分配到可拟合的训练集")

    def per_model(label: str, key: str) -> int:
        return sum(item[label][key] for item in booked)

    failures = per_model("weighted", "holdout_failures")
    passes = per_model("weighted", "holdout_passes")
    weighted_fp = per_model("weighted", "false_passes")
    unweighted_fp = per_model("unweighted", "false_passes")
    weighted_fi = per_model("weighted", "good_pieces_intervened")
    unweighted_fi = per_model("unweighted", "good_pieces_intervened")
    weighted_cost = per_model("weighted", "total_cost")
    unweighted_cost = per_model("unweighted", "total_cost")
    totals = {
        "evaluations": len(booked),
        "holdout_rows": failures + passes,
        "holdout_failures": failures,
        "holdout_passes": passes,
        "weighted_false_passes": weighted_fp,
        "unweighted_false_passes": unweighted_fp,
        "weighted_false_pass_rate": _ratio(weighted_fp, failures),
        "unweighted_false_pass_rate": _ratio(unweighted_fp, failures),
        "weighted_good_pieces_intervened": weighted_fi,
        "unweighted_good_pieces_intervened": unweighted_fi,
        "weighted_good_piece_intervention_rate": _ratio(weighted_fi, passes),
        "unweighted_good_piece_intervention_rate": _ratio(unweighted_fi, passes),
        "weighted_cost": weighted_cost,
        "unweighted_cost": unweighted_cost,
        "cost_saved": unweighted_cost - weighted_cost,
        "false_pass_cost": cost,
    }
    uncovered = sorted(batch for batch in holdout_groups if batch not in owner)
    return {
        "month": month,
        "options": config,
        "totals": totals,
        "evaluations": booked,
        "excluded": excluded,
        "split": {
            "group_field": "dress_run_id",
            "holdout_groups": sorted(holdout_groups),
            "train_groups": sorted(labels_by_group.keys() - holdout_groups),
            "unassigned_holdout_groups": uncovered,
            "holdout_owner": {batch: owner[batch] for batch in sorted(owner)},
            "train_rows": sum(item["train_rows"] for item in booked),
            "holdout_rows": totals["holdout_rows"],
            "policy": {
                "holdout_counted_once_per_month": True,
                "holdout_excluded_from_every_train": True,
                "shared_rows_and_cost_basis": True,
                "cost_definition": "误放行代价 × 不合格放行候选数 + 未进入放行候选的合格件数",
                "manual_signoff_required": True,
            },
        },
    }
