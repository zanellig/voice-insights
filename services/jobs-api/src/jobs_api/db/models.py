from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import DateTime, Enum, ForeignKey, Index, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class JobState(StrEnum):
    """Where a Job is in its lifecycle; `jobs_api.lifecycle` owns the transitions (ADR-0002)."""

    PENDING = "pending"
    ANALYZING = "analyzing"
    DONE = "done"
    FAILED = "failed"


def _values(states: type[JobState]) -> list[str]:
    return [state.value for state in states]


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    tenant_id: Mapped[str]
    # Text in the database: a new state needs no migration.
    state: Mapped[JobState] = mapped_column(
        # Without `validate_strings`, SQLAlchemy would write any other string as it is.
        Enum(
            JobState, native_enum=False, values_callable=_values, validate_strings=True
        )
    )
    language: Mapped[str]
    error: Mapped[str | None] = mapped_column(Text)
    analyses: Mapped[list[str]] = mapped_column(
        JSONB
    )  # the Analyses its AnalyzeRequested asks for
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    # When the request of its current step was last sent, and how many times it was. A Job in
    # flight without `sent_at` was sent once, by a process on the release before migration 0004.
    sent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    sends: Mapped[int] = mapped_column(server_default="0")
    segments: Mapped[list["Segment"]] = relationship(order_by="Segment.index")

    __table_args__ = (Index("ix_jobs_state_sent_at", "state", "sent_at"),)


class Tenant(Base):
    """A Tenant's settings, keyed by its gateway consumer name (ADR-0021).

    A Tenant without a row gets the defaults; the operator creates rows (#14).
    """

    __tablename__ = "tenants"

    id: Mapped[str] = mapped_column(primary_key=True)
    quota: Mapped[int]  # Jobs in flight at once (ADR-0017)


class Segment(Base):
    __tablename__ = "segments"

    job_id: Mapped[UUID] = mapped_column(ForeignKey("jobs.id"), primary_key=True)
    index: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    speaker: Mapped[str | None]  # None in text Jobs and without diarization (ADR-0008)


class StepResult(Base):
    """A worker's result message, stored once per `(job_id, step)` (ADR-0010)."""

    __tablename__ = "step_results"

    job_id: Mapped[UUID] = mapped_column(ForeignKey("jobs.id"), primary_key=True)
    step: Mapped[str] = mapped_column(primary_key=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
