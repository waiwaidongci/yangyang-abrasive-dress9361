"""HTTP contract for closing a month and recording a late correction."""

from src.constants.workflow import Role
from src.models.account import Account
from src.utils.security import token_for
from tests.conftest import Session, make_run

NOV = '2026-11'


def _headers(role):
    with Session() as session:
        account = session.query(Account).filter_by(role=role).one()
        return {'Authorization': f'Bearer {token_for(account.id)}'}


def _runs():
    first = make_run([f'DR-{n:03}' for n in range(1, 9)], '2026-11-02T08:00:00+00:00')
    second = make_run([f'DR-{n:03}' for n in range(9, 17)], '2026-11-15T08:00:00+00:00')
    return first, second


def test_close_replay_and_correction_over_http(client):
    first, second = _runs()
    payload = {'request_key': 'close-1', 'effective_at': '2026-11-20T00:00:00+00:00', 'settings': {}}

    created = client.post(f'/api/months/{NOV}/close', json=payload, headers=_headers(Role.ANALYST))
    assert created.status_code == 201
    body = created.json()
    assert body['replayed'] is False
    assert body['adjustment']['baseline'] is True

    replay = client.post(f'/api/months/{NOV}/close', json=payload, headers=_headers(Role.ANALYST))
    assert replay.status_code == 201
    assert replay.json()['replayed'] is True
    assert replay.json()['id'] == body['id']

    corrected = client.post(f'/api/months/{NOV}/corrections', json={
        'run_id': first, 'piece_id': 'FP-001-01', 'dress_run_id': 'DR-003',
        'effective_at': '2026-11-25T00:00:00+00:00',
    }, headers=_headers(Role.ADMIN))
    assert corrected.status_code == 201

    closed_again = client.post(f'/api/months/{NOV}/close', json={
        'request_key': 'close-2', 'effective_at': '2026-11-30T00:00:00+00:00', 'settings': {},
    }, headers=_headers(Role.ANALYST))
    assert closed_again.status_code == 201
    assert closed_again.json()['adjustment']['changes'] != {}

    history = client.get(f'/api/months/{NOV}', headers=_headers(Role.VIEWER))
    assert history.status_code == 200
    assert len(history.json()['closes']) == 2
    assert history.json()['closes'][0]['book'] == body['book']


def test_viewer_cannot_close(client):
    _runs()
    response = client.post(f'/api/months/{NOV}/close', json={
        'request_key': 'close-v', 'settings': {},
    }, headers=_headers(Role.VIEWER))
    assert response.status_code == 403
