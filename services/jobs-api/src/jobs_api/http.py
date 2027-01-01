"""HTTP transport and composition root. Behind the gateway, which authenticates the Tenant
(ADR-0020)."""

from collections.abc import Callable, Coroutine
from typing import Annotated, Any
from uuid import UUID

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Request,
    Response,
)
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import BaseModel, ConfigDict, Field

from contracts import Analysis, Language
from jobs_api import db
from jobs_api.broker import CelerySender, celery_app
from jobs_api.lifecycle import JobCreated, JobView, Lifecycle
from jobs_api.settings import load as load_settings
from jobs_api.voices import Refusal, TenantVoice, Voices

settings = load_settings()
sessions = db.sessions(settings.database_url)
lifecycle = Lifecycle(
    sessions=sessions,
    sender=CelerySender(celery_app(settings.celery_broker_url)),
    default_quota=settings.default_tenant_quota,
    voices=settings.voices,
)
voices = Voices(sessions)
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
    lang: Language
    analyses: list[Analysis] = Field(default=[Analysis.SENTIMENT], min_length=1)


@app.post("/jobs", status_code=202)
def create_job(body: TextJob, tenant: Tenant) -> JobCreated:
    return lifecycle.create_text_job(tenant, body.texts, body.lang, body.analyses)


@app.get("/jobs/{job_id}")
def get_job(job_id: UUID, tenant: Tenant) -> JobView:
    job = lifecycle.read_job(tenant, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job


class _PrivateRoute(APIRoute):
    """Refuses an invalid body without repeating it, which FastAPI does: it is personal data."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handle = super().get_route_handler()

        async def without_values(request: Request) -> Response:
            try:
                return await handle(request)
            except RequestValidationError as error:
                problems = [
                    {
                        "type": e["type"],
                        # Of a field the body should not have, the name is the sender's too.
                        "loc": e["loc"][
                            : 1 if e["type"] == "extra_forbidden" else None
                        ],
                        "msg": e["msg"],
                    }
                    for e in error.errors()
                ]
            raise RequestValidationError(problems)

        return without_values


class Identity(BaseModel):
    """Who a Voice is: a name or the Tenant's own customer ID. The system never interprets it."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    # Any text but an empty one, and without the NUL character, which Postgres cannot store.
    identity: str = Field(pattern=r"^[^\x00]+$", repr=False)


_REFUSALS = {Refusal.NOT_ALLOWED: 403, Refusal.NO_VOICE: 404, Refusal.TAKEN: 409}


def _refused(why: Refusal) -> HTTPException:
    return HTTPException(_REFUSALS[why], why.value)


voice_routes = APIRouter(prefix="/voices/{voice_id}", route_class=_PrivateRoute)


@voice_routes.get("")
def get_voice(voice_id: UUID, tenant: Tenant) -> TenantVoice:
    found = voices.read(tenant, voice_id)
    if found is None:
        raise _refused(Refusal.NO_VOICE)
    return found


@voice_routes.put("/identity", status_code=204)
def put_identity(voice_id: UUID, body: Identity, tenant: Tenant) -> None:
    refusal = voices.identify(tenant, voice_id, body.identity)
    if refusal is not None:
        raise _refused(refusal)


@voice_routes.delete("/identity", status_code=204)
def delete_identity(voice_id: UUID, tenant: Tenant) -> None:
    if not voices.delete_identity(tenant, voice_id):
        raise _refused(Refusal.NO_VOICE)


app.include_router(voice_routes)
