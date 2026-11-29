from fastapi import APIRouter

from src.controllers.dependencies import Admin, Actor, Db, Writer
from src.schemas.months import CloseCreate, CorrectionCreate
from src.services import months

router = APIRouter(prefix='/months')


@router.get('')
def list_all(session: Db, actor: Actor):
    return months.list_months(session)


@router.get('/{month}')
def history(month: str, session: Db, actor: Actor):
    return months.month_history(session, month)


@router.post('/{month}/close', status_code=201)
def close(month: str, payload: CloseCreate, session: Db, actor: Writer):
    return months.close_month(session, month, payload, actor)


@router.post('/{month}/corrections', status_code=201)
def correct(month: str, payload: CorrectionCreate, session: Db, actor: Admin):
    return months.record_correction(session, payload, actor, expected_month=month)
