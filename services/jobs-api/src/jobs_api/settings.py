"""The Jobs API's configuration. Its composition roots, `http`, `results` and the migrations,
read it once and pass it down."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from jobs_api.voices import VoiceMatching


class Settings(BaseSettings):
    # A validation error would otherwise print every variable read, passwords included.
    model_config = SettingsConfigDict(
        hide_input_in_errors=True, env_nested_delimiter="__"
    )

    # Each field reads the environment variable of the same name in upper case.
    database_url: str
    celery_broker_url: str
    # The quota of a Tenant without a row in `tenants` (ADR-0017).
    default_tenant_quota: int = 4
    # How long a sent step may go unanswered before it is sent again. Keep it above Celery's
    # 1 h `visibility_timeout`, after which Redis redelivers a dead worker's message by itself.
    step_deadline_seconds: float = Field(default=2 * 60 * 60, gt=0)
    # How many times a step is sent again before its Job fails.
    max_resends: int = Field(default=3, ge=0)
    # VOICES__THRESHOLD, VOICES__MIN_SECONDS and VOICES__MAX_EMBEDDINGS (ADR-0018).
    voices: VoiceMatching = VoiceMatching()


def load() -> Settings:
    """The settings from the environment; raises `ValidationError` naming any unset variable."""
    return Settings()  # pyright: ignore[reportCallIssue] -- pydantic-settings fills required fields from the environment
