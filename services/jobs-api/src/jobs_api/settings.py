"""The Jobs API's configuration. Its composition roots, `http`, `results` and the migrations,
read it once and pass it down."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # A validation error would otherwise print every variable read, passwords included.
    model_config = SettingsConfigDict(hide_input_in_errors=True)

    # Each field reads the environment variable of the same name in upper case.
    database_url: str
    celery_broker_url: str
    # The quota of a Tenant without a row in `tenants` (ADR-0017).
    default_tenant_quota: int = 4


def load() -> Settings:
    """The settings from the environment; raises `ValidationError` naming any unset variable."""
    return Settings()  # pyright: ignore[reportCallIssue] -- pydantic-settings fills required fields from the environment
