import os
import tempfile

_db_fd, _db_path = tempfile.mkstemp(suffix='.db')
os.close(_db_fd)
os.environ['DATABASE_URL'] = f'sqlite:///{_db_path}'
os.environ['REDIS_URL'] = 'redis://127.0.0.1:6390/0'
os.environ['SEED_DEMO'] = 'false'

import pytest  # noqa: E402

from migrations.bootstrap import bootstrap  # noqa: E402
from src.config.database import Base, Session, engine  # noqa: E402
from src.constants.workflow import Decision, Role, RunStatus  # noqa: E402
from src.domain.fixtures import demo_rows  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.models.dataset import Dataset  # noqa: E402
from src.models.review import Review  # noqa: E402
from src.models.run import Run  # noqa: E402
from src.utils.security import hash_password  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(engine)
    bootstrap()
    with Session.begin() as session:
        for role in Role:
            session.add(Account(email=f'{role.value}@t.local', role=role, password_hash=hash_password('x')))
    yield


def batches(*groups):
    return [row for row in demo_rows() if row['dress_run_id'] in groups]


def make_run(groups, created_at, approved=True):
    rows = batches(*groups)
    with Session.begin() as session:
        owner = session.query(Account).first().id
        name = f'ds-{created_at}-{"-".join(groups)}'
        dataset = Dataset(name=name, checksum='0' * 64, rows=rows, created_by=owner)
        session.add(dataset)
        session.flush()
        run = Run(label=name, dataset_id=dataset.id, created_by=owner,
                  created_at=created_at, status=RunStatus.COMPLETED, settings={}, result={'ok': True})
        session.add(run)
        session.flush()
        if approved:
            session.add(Review(run_id=run.id, reviewer_id=owner, decision=Decision.APPROVED,
                               note='checked', created_at=created_at))
        return run.id


def actor(role=Role.ADMIN):
    with Session() as session:
        return session.query(Account).filter_by(role=role).one()


@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from src.main import app
    with TestClient(app) as test_client:
        yield test_client
