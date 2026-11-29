from sqlalchemy import JSON, ForeignKey, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class MonthLock(Base):
    """Singleton row per month; closes and corrections lock it to serialize."""

    __tablename__ = 'month_locks'

    month: Mapped[str] = mapped_column(String(7), primary_key=True)


class MonthClose(Base):
    """Immutable close of a month; later closes record adjustments (冲补)."""

    __tablename__ = 'month_closes'
    __table_args__ = (UniqueConstraint('month', 'request_key', name='uq_month_close_request'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    month: Mapped[str] = mapped_column(String(7), index=True)
    effective_at: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[str] = mapped_column(String(32))
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    request_key: Mapped[str] = mapped_column(String(160))
    options: Mapped[dict] = mapped_column(JSON)
    book: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    adjustment: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class BatchCorrection(Base):
    """A late record that corrects a first piece's batch in an already closed month."""

    __tablename__ = 'batch_corrections'
    __table_args__ = (UniqueConstraint('run_id', 'piece_id', 'effective_at', name='uq_correction'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    month: Mapped[str] = mapped_column(String(7), index=True)
    run_id: Mapped[int] = mapped_column(ForeignKey('analysis_runs.id'), index=True)
    piece_id: Mapped[str] = mapped_column(String(80), index=True)
    dress_run_id: Mapped[str] = mapped_column(String(80))
    effective_at: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[str] = mapped_column(String(32))
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
