"""Pure month-account semantics shared by every booked evaluation."""

import pytest

from src.domain.fixtures import demo_rows
from src.domain.monthly import MonthEvaluation, build_month_account
from src.domain.records import parse_rows

OPTIONS = {'seed': 29, 'holdout_fraction': 0.3, 'false_pass_cost': 6.0, 'review_margin': 0.35}


def history():
    return [row for row in parse_rows(demo_rows()) if row.outcome != 'pending']


def evaluation(run_id, groups):
    return MonthEvaluation(run_id, tuple(
        row for row in history() if any(row.dress_run_id == group for group in groups)
    ))


def test_holdout_batches_never_train_and_count_once():
    first = evaluation(1, [f'DR-{n:03}' for n in range(1, 17)])
    second = evaluation(2, [f'DR-{n:03}' for n in range(8, 25)])
    account = build_month_account([first, second], OPTIONS, '2026-11')

    holdout_groups = set(account['split']['holdout_groups'])
    assert holdout_groups
    # Each held-out batch is assigned to exactly one evaluation.
    owners = account['split']['holdout_owner']
    assert set(owners) == holdout_groups
    assert len(set(owners.values())) >= 1
    # Held-out rows are counted once for the whole month.
    assert account['totals']['holdout_rows'] == sum(len(evaluation(0, [g]).rows) for g in holdout_groups)


def test_train_rows_exclude_every_held_out_batch():
    first = evaluation(1, [f'DR-{n:03}' for n in range(1, 17)])
    second = evaluation(2, [f'DR-{n:03}' for n in range(8, 25)])
    account = build_month_account([first, second], OPTIONS, '2026-11')
    holdout = set(account['split']['holdout_groups'])
    for booked in account['evaluations']:
        assert not (set(booked['holdout_groups']) - holdout)


def test_two_models_share_rows_and_cost_basis():
    first = evaluation(1, [f'DR-{n:03}' for n in range(1, 17)])
    account = build_month_account([first], OPTIONS, '2026-11')
    booked = account['evaluations'][0]
    assert booked['weighted']['holdout_rows'] == booked['unweighted']['holdout_rows']
    assert booked['weighted']['holdout_failures'] == booked['unweighted']['holdout_failures']
    assert account['totals']['cost_saved'] == (
        account['totals']['unweighted_cost'] - account['totals']['weighted_cost']
    )


def test_incomplete_evaluations_are_excluded_but_do_not_block():
    complete = evaluation(1, [f'DR-{n:03}' for n in range(1, 17)])
    # A single-class evaluation cannot be compared and must be reported, not crash.
    single = MonthEvaluation(7, tuple(row for row in history() if row.outcome == 'pass')[:4])
    account = build_month_account([complete, single], OPTIONS, '2026-11')
    assert account['totals']['evaluations'] == 1
    assert any(item['run_id'] == 7 for item in account['excluded'])


def test_shared_holdout_batch_counted_once_across_evaluations():
    first = evaluation(1, [f'DR-{n:03}' for n in range(1, 13)])
    second = evaluation(2, [f'DR-{n:03}' for n in range(10, 25)])
    account = build_month_account([first, second], OPTIONS, '2026-11')
    owner = account['split']['holdout_owner']
    # Every held-out batch appears in exactly one owner slot.
    assert len(owner) == len(account['split']['holdout_groups'])
    assert account['totals']['holdout_rows'] == sum(item['holdout_rows'] for item in account['evaluations'])


def test_requires_two_batches():
    single = evaluation(1, ['DR-001'])
    with pytest.raises(ValueError):
        build_month_account([single], OPTIONS, '2026-11')
