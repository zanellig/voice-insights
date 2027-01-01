"""Postgres through SQLAlchemy (ADR-0022); the schema comes from the Alembic migrations.

Some values are biometric or personal data: the embeddings of a Voice and its identity (ADR-0013,
ADR-0016). So neither an error nor a log of a statement shows the values it sends or reads.
"""

import logging

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


def sessions(database_url: str) -> sessionmaker[Session]:
    """Sessions on the database at `database_url`, sharing one connection pool."""
    # `hide_parameters` leaves out the rows that SQLAlchemy logs at DEBUG.
    logging.getLogger("sqlalchemy.engine.Engine").addFilter(_hide_rows)
    return sessionmaker(create_engine(database_url, hide_parameters=True))


def _hide_rows(record: logging.LogRecord) -> bool:
    return record.msg != "Row %r"
