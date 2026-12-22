"""Postgres through SQLAlchemy (ADR-0022); the schema comes from the Alembic migrations."""

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker


def sessions(database_url: str) -> sessionmaker[Session]:
    """Sessions on the database at `database_url`, sharing one connection pool."""
    return sessionmaker(create_engine(database_url))
