"""Postgres through SQLAlchemy (ADR-0022); the schema comes from the Alembic migrations."""

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


def sessions(database_url: str) -> sessionmaker[Session]:
    """Sessions on the database at `database_url`, sharing one connection pool."""
    # An error or a log of a statement would otherwise show its parameters, and those of a Voice
    # are biometric data (ADR-0013).
    return sessionmaker(create_engine(database_url, hide_parameters=True))
