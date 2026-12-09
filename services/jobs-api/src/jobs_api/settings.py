"""The Jobs API's configuration. Its composition roots, `http`, `results` and the migrations,
read it once and pass it down."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Each field reads the environment variable of the same name in upper case.
    database_url: str = "postgresql+psycopg://jobs:jobs@localhost:55432/jobs"
    celery_broker_url: str = "redis://localhost:56379/0"
    # The quota of a Tenant without a row in `tenants` (ADR-0017).
    default_tenant_quota: int = 4
