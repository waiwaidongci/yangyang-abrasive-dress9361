"""Persist month closes, late batch corrections and their offsets.

A close freezes the month's weighted-versus-equal-weight account.  Closes are
immutable: a later close of the same month records an adjustment (冲补) against
the most recent book instead of overwriting it, so the original account stays
viewable.

Effective order decides the outcome.  A close only reflects the corrections
whose ``effective_at`` is at or before its own ``effective_at``, no matter in
which order the requests reach the database.  A correction that becomes
effective before an already-recorded close therefore shows up as an offset in
the next close (冲补), while a correction effective later waits for the close
that follows it.

Retrying a close is safe: the same ``request_key`` returns the stored book, and
a fresh close that sees no new effective state books an empty adjustment rather
than a second offset.
"""

from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src.constants.workflow import Decision, RunStatus
from src.domain.monthly import MonthEvaluation, build_month_account
from src.domain.records import parse_rows
from src.domain.spec import COLUMNS, PARAMETERS
from src.models.dataset import Dataset
from src.models.month import BatchCorrection, MonthClose, MonthLock
from src.models.review import Review
from src.models.run import Run
from src.services.audit import record

ADJUSTABLE = (
    "evaluations", "holdout_rows", "holdout_failures", "holdout_passes",
    "weighted_false_passes", "unweighted_false_passes",
    "weighted_good_pieces_intervened", "unweighted_good_pieces_intervened",
    "weighted_cost", "unweighted_cost", "cost_saved",
)


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _normalize(value: str | None) -> str:
    if value is None:
        return _stamp()
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _month_of(stamp: str) -> str:
    return stamp[:7]


def _cells(rows: list[dict]) -> list[dict]:
    return [{column: str(row[column]) for column in COLUMNS} for row in rows]


def _apply_corrections(session, run_id: int, cells: list[dict], cutoff: str) -> list[dict]:
    corrections = session.scalars(
        select(BatchCorrection)
        .where(BatchCorrection.run_id == run_id, BatchCorrection.effective_at <= cutoff)
        .order_by(BatchCorrection.effective_at, BatchCorrection.id)
    )
    latest: dict[str, str] = {}
    for correction in corrections:
        latest[correction.piece_id] = correction.dress_run_id
    if not latest:
        return cells
    return [{**cell, "dress_run_id": latest.get(cell["piece_id"], cell["dress_run_id"])} for cell in cells]


def _lock_month(session, month: str) -> None:
    if session.get(MonthLock, month) is None:
        try:
            with session.begin_nested():
                session.add(MonthLock(month=month))
                session.flush()
        except IntegrityError:
            pass
    session.execute(select(MonthLock).where(MonthLock.month == month).with_for_update()).scalar_one()


def _approved_runs(session, month: str) -> list[Run]:
    statement = (
        select(Run)
        .join(Review, Review.run_id == Run.id)
        .where(Review.decision == Decision.APPROVED, Run.status == RunStatus.COMPLETED)
        .order_by(Run.id)
    )
    return [run for run in session.scalars(statement) if _month_of(run.created_at) == month]


def _evaluations(session, month: str, cutoff: str) -> list[MonthEvaluation]:
    evaluations = []
    for run in _approved_runs(session, month):
        dataset = session.get(Dataset, run.dataset_id)
        if dataset is None:
            continue
        cells = _apply_corrections(session, run.id, dataset.rows, cutoff)
        rows = parse_rows(_cells(cells))
        evaluations.append(MonthEvaluation(run.id, tuple(rows)))
    return evaluations


def _adjustment(current: dict, previous: MonthClose | None) -> dict:
    if previous is None or not previous.book:
        return {"previous_close_id": None, "baseline": True, "changes": {}}
    before = previous.book["totals"]
    changes = {}
    for key in ADJUSTABLE:
        old, new = before.get(key), current.get(key)
        if isinstance(old, (int, float)) and isinstance(new, (int, float)) and new != old:
            changes[key] = new - old
    return {"previous_close_id": previous.id, "baseline": False, "changes": changes}


def _serialize(close: MonthClose) -> dict:
    return {
        "id": close.id, "month": close.month, "effective_at": close.effective_at,
        "created_at": close.created_at, "created_by": close.created_by,
        "request_key": close.request_key, "options": close.options,
        "book": close.book, "adjustment": close.adjustment,
    }


def record_correction(session, payload, actor, expected_month: str | None = None):
    run = session.get(Run, payload.run_id)
    if run is None:
        raise LookupError("找不到被更正的运行")
    review = session.get(Review, run.id)
    if review is None or review.decision != Decision.APPROVED or run.status != RunStatus.COMPLETED:
        raise HTTPException(409, "只能更正已完成且复核通过的运行")
    month = _month_of(run.created_at)
    if expected_month is not None and expected_month != month:
        raise ValueError("更正所属月份与路径不一致")
    closed = session.scalar(
        select(MonthClose).where(MonthClose.month == month).order_by(MonthClose.id.desc()).limit(1)
    )
    if closed is None:
        raise HTTPException(409, "该月尚未关账，晚到更正只用于已关账的批次")
    dataset = session.get(Dataset, run.dataset_id)
    if dataset is None:
        raise LookupError("找不到来源台账")
    if not any(cell["piece_id"] == payload.piece_id for cell in dataset.rows):
        raise ValueError("更正的首件编号不在该运行的台账中")

    cells = [{**cell, "dress_run_id": payload.dress_run_id} if cell["piece_id"] == payload.piece_id else dict(cell)
             for cell in dataset.rows]
    parse_rows(_cells(cells))  # reject a correction that breaks batch/machine rules right away

    _lock_month(session, month)
    correction = BatchCorrection(
        month=month, run_id=run.id, piece_id=payload.piece_id, dress_run_id=payload.dress_run_id,
        effective_at=_normalize(payload.effective_at), created_at=_stamp(), created_by=actor.id,
    )
    session.add(correction)
    session.flush()
    record(session, "month.corrected", run.id, actor.id)
    session.commit()
    return {
        "id": correction.id, "month": month, "run_id": run.id,
        "piece_id": correction.piece_id, "dress_run_id": payload.dress_run_id,
        "effective_at": correction.effective_at, "created_at": correction.created_at,
    }


def close_month(session, month: str, payload, actor):
    if payload.settings.keys() - PARAMETERS.keys():
        raise ValueError("存在本项目未定义的运行参数")
    effective_at = _normalize(payload.effective_at)
    if _month_of(effective_at) != month:
        raise ValueError("关账生效时间必须落在关账月份内")

    _lock_month(session, month)

    existing = session.scalar(
        select(MonthClose).where(MonthClose.month == month, MonthClose.request_key == payload.request_key)
    )
    if existing is not None:
        return {**_serialize(existing), "replayed": True}

    previous = session.scalar(
        select(MonthClose).where(MonthClose.month == month).order_by(MonthClose.id.desc()).limit(1)
    )
    evaluations = _evaluations(session, month, effective_at)
    if not evaluations:
        raise ValueError("该月没有已完成且复核通过、可供对比的评估")

    book = build_month_account(evaluations, payload.settings, month)
    close = MonthClose(
        month=month, effective_at=effective_at, created_at=_stamp(), created_by=actor.id,
        request_key=payload.request_key, options=book["options"], book=book,
        adjustment=_adjustment(book["totals"], previous),
    )
    session.add(close)
    try:
        session.flush()
    except IntegrityError:
        session.rollback()
        replay = session.scalar(
            select(MonthClose).where(MonthClose.month == month, MonthClose.request_key == payload.request_key)
        )
        if replay is None:
            raise
        return {**_serialize(replay), "replayed": True}
    record(session, "month.closed", close.id, actor.id)
    session.commit()
    return {**_serialize(close), "replayed": False}


def month_history(session, month: str):
    closes = list(session.scalars(select(MonthClose).where(MonthClose.month == month).order_by(MonthClose.id)))
    if not closes:
        raise LookupError("该月尚未关账")
    corrections = list(session.scalars(
        select(BatchCorrection).where(BatchCorrection.month == month).order_by(BatchCorrection.effective_at, BatchCorrection.id)
    ))
    return {
        "month": month,
        "latest": _serialize(closes[-1]),
        "closes": [_serialize(close) for close in closes],
        "corrections": [
            {"id": item.id, "run_id": item.run_id, "piece_id": item.piece_id,
             "dress_run_id": item.dress_run_id, "effective_at": item.effective_at}
            for item in corrections
        ],
    }


def list_months(session):
    months: dict[str, dict] = {}
    for close in session.scalars(select(MonthClose).order_by(MonthClose.id)):
        entry = months.setdefault(close.month, {"month": close.month, "closes": 0})
        entry["closes"] += 1
        entry["latest_close_id"] = close.id
        entry["effective_at"] = close.effective_at
    return [months[month] for month in sorted(months, reverse=True)]
