"""Close, correction and offset behaviour on the persisted month account."""

from types import SimpleNamespace

import pytest

from src.services import months
from tests.conftest import Session, actor, make_run

NOV = '2026-11'
RUN_A_GROUPS = [f'DR-{n:03}' for n in range(1, 9)]
RUN_B_GROUPS = [f'DR-{n:03}' for n in range(9, 17)]


def close_payload(effective_at='2026-11-20T00:00:00+00:00', request_key='req-1', settings=None):
    return SimpleNamespace(settings=settings or {}, effective_at=effective_at, request_key=request_key)


def correction_payload(run_id, piece_id, dress_run_id, effective_at=None):
    return SimpleNamespace(run_id=run_id, piece_id=piece_id, dress_run_id=dress_run_id, effective_at=effective_at)


def _two_runs():
    first = make_run(RUN_A_GROUPS, '2026-11-02T08:00:00+00:00')
    second = make_run(RUN_B_GROUPS, '2026-11-15T08:00:00+00:00')
    return first, second


def test_close_builds_book_and_records_baseline():
    _two_runs()
    with Session.begin() as session:
        result = months.close_month(session, NOV, close_payload(), actor())
    assert result['book']['totals']['evaluations'] >= 1
    assert result['adjustment']['baseline'] is True


def test_same_request_key_replays_without_double_booking():
    _two_runs()
    with Session.begin() as session:
        first_close = months.close_month(session, NOV, close_payload(request_key='close-A'), actor())
    with Session.begin() as session:
        replay = months.close_month(session, NOV, close_payload(request_key='close-A'), actor())
    assert replay['replayed'] is True
    assert replay['id'] == first_close['id']


def test_late_correction_offsets_next_close_not_original():
    first, second = _two_runs()
    with Session.begin() as session:
        original = months.close_month(session, NOV, close_payload('2026-11-20T00:00:00+00:00', 'close-1'), actor())
    with Session.begin() as session:
        months.record_correction(
            session, correction_payload(first, 'FP-001-01', 'DR-003', '2026-11-25T00:00:00+00:00'),
            actor(), expected_month=NOV,
        )
    with Session.begin() as session:
        adjusted = months.close_month(session, NOV, close_payload('2026-11-30T00:00:00+00:00', 'close-2'), actor())
    with Session.begin() as session:
        history = months.month_history(session, NOV)
    assert history['closes'][0]['book'] == original['book']
    assert adjusted['adjustment']['previous_close_id'] == original['id']
    assert adjusted['adjustment']['changes'] != {}


def test_retry_without_new_state_books_empty_offset():
    _two_runs()
    with Session.begin() as session:
        months.close_month(session, NOV, close_payload('2026-11-20T00:00:00+00:00', 'close-1'), actor())
    with Session.begin() as session:
        again = months.close_month(session, NOV, close_payload('2026-11-20T00:00:00+00:00', 'close-2'), actor())
    assert again['adjustment']['changes'] == {}


def test_correction_effective_after_close_waits_for_later_close():
    first, second = _two_runs()
    with Session.begin() as session:
        months.close_month(session, NOV, close_payload('2026-11-20T00:00:00+00:00', 'close-1'), actor())
    with Session.begin() as session:
        months.record_correction(
            session, correction_payload(first, 'FP-001-01', 'DR-003', '2026-11-25T00:00:00+00:00'),
            actor(), expected_month=NOV,
        )
    with Session.begin() as session:
        same_time = months.close_month(session, NOV, close_payload('2026-11-20T00:00:00+00:00', 'close-2'), actor())
    assert same_time['adjustment']['changes'] == {}
    with Session.begin() as session:
        after = months.close_month(session, NOV, close_payload('2026-11-30T00:00:00+00:00', 'close-3'), actor())
    assert after['adjustment']['previous_close_id'] == same_time['id']


def test_correction_on_unclosed_month_is_rejected():
    first, second = _two_runs()
    with Session.begin() as session:
        with pytest.raises(Exception):
            months.record_correction(
                session, correction_payload(first, 'FP-001-01', 'DR-003'), actor(), expected_month=NOV,
            )
