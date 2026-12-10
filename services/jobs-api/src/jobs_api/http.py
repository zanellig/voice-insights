"""HTTP transport and composition root. Behind the gateway, which authenticates the Tenant
(ADR-0020)."""

from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from contracts import Analysis
from jobs_api import db
from jobs_api.broker import CelerySender, celery_app
from jobs_api.lifecycle import JobView, Lifecycle
from jobs_api.settings import load as load_settings

settings = load_settings()
lifecycle = Lifecycle(
    sessions=db.sessions(settings.database_url),
    sender=CelerySender(celery_app(settings.celery_broker_url)),
    default_quota=settings.default_tenant_quota,
)
app = FastAPI(title="Jobs API")


def current_tenant(x_consumer_username: Annotated[str | None, Header()] = None) -> str:
    """The Tenant the gateway authenticated; without it the request skipped the gateway."""
    if not x_consumer_username:
        raise HTTPException(401, "Missing X-Consumer-Username")
    return x_consumer_username


Tenant = Annotated[str, Depends(current_tenant)]


class TextJob(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: list[str] = Field(min_length=1)
    lang: Literal["es", "en", "it", "pt"]  # one analyze.<lang> queue each (ADR-0007)
    analyses: list[Analysis] = Field(default=[Analysis.SENTIMENT], min_length=1)


class JobCreated(BaseModel):
    job_id: UUID
    state: Literal["analyzing", "pending"]


@app.post("/jobs", status_code=202)
def create_job(body: TextJob, tenant: Tenant) -> JobCreated:
    job_id, state = lifecycle.create_text_job(
        tenant, body.texts, body.lang, body.analyses
    )
    return JobCreated(job_id=job_id, state=state)


@app.get("/jobs/{job_id}")
def get_job(job_id: UUID, tenant: Tenant) -> JobView:
    job = lifecycle.read_job(tenant, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job
