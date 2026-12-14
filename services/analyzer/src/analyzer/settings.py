"""The Analyzer deployment's configuration. `analyzer.worker` reads it once and passes it down.

Each deployment serves one language (ADR-0007) and runs its models on one device.
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # A validation error would otherwise print every variable read, passwords included.
    model_config = SettingsConfigDict(env_prefix="ANALYZER_", hide_input_in_errors=True)

    # ANALYZER_LANG: the language served, the `<lang>` of the `analyze.<lang>` queue.
    lang: str = "es"
    # ANALYZER_DEVICE: the torch device the models run on, such as `cpu` or `cuda:0`.
    device: str = "cpu"
    broker_url: str = Field(validation_alias="CELERY_BROKER_URL")


def load() -> Settings:
    """The settings from the environment; raises `ValidationError` naming any unset variable."""
    return Settings()  # pyright: ignore[reportCallIssue] -- pydantic-settings fills required fields from the environment
