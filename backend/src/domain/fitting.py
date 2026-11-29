"""Select a group-disjoint holdout and fit comparable linear risk models."""

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from math import ceil
from random import Random

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .records import FirstPiece
from .spec import FAIL, PASS


@dataclass(frozen=True)
class Partition:
    train: list[FirstPiece]
    holdout: list[FirstPiece]
    train_groups: list[str]
    holdout_groups: list[str]


def select_groups(outcomes_by_group: dict[str, set[str]], fraction: float, seed: int) -> set[str]:
    """Choose holdout groups so both sides keep both labels and approximate batch mix.

    The allocator works purely on the labels each group carries, so the same rule
    can be shared by a single-run split and by the month-level split that must
    keep one holdout population for every booked evaluation.
    """
    group_count = len(outcomes_by_group)
    if group_count < 2:
        raise ValueError("分组留出至少需要两个有最终结论的修整批次")
    holdout_count = ceil(Decimal(str(fraction)) * group_count)

    pass_only, fail_only, mixed = [], [], []
    for group, labels in sorted(outcomes_by_group.items()):
        if len(labels) == 2:
            mixed.append(group)
        elif PASS in labels:
            pass_only.append(group)
        else:
            fail_only.append(group)

    buckets = (pass_only, fail_only, mixed)
    pass_count, fail_count, mixed_count = map(len, buckets)
    share = holdout_count / group_count
    expected = tuple(len(bucket) * share for bucket in buckets)
    feasible = []
    for m in range(min(mixed_count, holdout_count) + 1):
        pure_count = holdout_count - m
        # Without a mixed batch on a side, reserve one batch of each pure label.
        holdout_needs_pure = int(m == 0)
        train_needs_pure = int(m == mixed_count)
        low = max(holdout_needs_pure, pure_count - (fail_count - train_needs_pure))
        high = min(pass_count - train_needs_pure, pure_count - holdout_needs_pure)
        if low <= high:
            target_pass = (expected[0] + pure_count - expected[1]) / 2
            p = min(high, max(low, round(target_pass)))
            allocation = (p, pure_count - p, m)
            deviation = sum((actual - target) ** 2 for actual, target in zip(allocation, expected))
            feasible.append((deviation, allocation))
    if not feasible:
        raise ValueError("当前比例无法让训练和留出批次同时含有合格与不合格记录，请补充批次或调整比例")

    _, allocation = min(feasible)
    rng = Random(seed)
    return {group for bucket, count in zip(buckets, allocation) for group in rng.sample(bucket, count)}


def group_holdout(history: list[FirstPiece], fraction: float, seed: int) -> Partition:
    """Preserve both labels on each side and approximate the mix of batch types."""
    outcomes_by_group = defaultdict(set)
    for row in history:
        outcomes_by_group[row.dress_run_id].add(row.outcome)
    held = select_groups(dict(outcomes_by_group), fraction, seed)
    train, holdout = [], []
    for row in history:
        destination = holdout if row.dress_run_id in held else train
        destination.append(row)
    return Partition(train, holdout, sorted(outcomes_by_group.keys() - held), sorted(held))


@dataclass(frozen=True)
class RiskModels:
    scaler: StandardScaler
    weighted: LinearSVC
    unweighted: LinearSVC


def fit_models(train: list[FirstPiece], false_pass_cost: float, seed: int) -> RiskModels:
    features = [row.features() for row in train]
    labels = [int(row.outcome == FAIL) for row in train]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    settings = {"C": 1.0, "dual": False, "tol": 1e-8, "max_iter": 20_000, "random_state": seed}
    weighted = LinearSVC(class_weight={0: 1.0, 1: false_pass_cost}, **settings).fit(scaled, labels)
    unweighted = LinearSVC(**settings).fit(scaled, labels)
    for model in (weighted, unweighted):
        finite = np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()
        if model.n_iter_ >= model.max_iter or not finite:
            raise ValueError("线性分类器未得到有限且收敛的解")
    return RiskModels(scaler, weighted, unweighted)
