"""The Voices of each Tenant: recognises the same voice across its Jobs (ADR-0013, ADR-0018)."""

import logging
from math import isfinite
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session

from contracts import SpeakerEmbedding
from jobs_api.db.models import (
    EMBEDDING_SIZE,
    Job,
    SpeakerVoice,
    Voice,
    VoiceEmbedding,
)

log = logging.getLogger(__name__)


class VoiceMatching(BaseModel):
    """When a Speaker and a Voice are the same person, and how much of a Voice is kept."""

    model_config = ConfigDict(frozen=True)

    # The lowest cosine similarity that is a match. No value is right before it is calibrated on
    # real calls (#18); until it is set, no Speaker gets a Voice and no embedding is stored.
    threshold: float | None = Field(default=None, ge=-1, le=1)
    # A Speaker with less speech gets no Voice: its embedding is not reliable.
    min_seconds: float = Field(default=10, ge=0)
    # Each Voice keeps its latest embeddings, so it still matches over another channel.
    max_embeddings: int = Field(default=20, ge=1)


def recognise(
    session: Session,
    job: Job,
    embeddings: list[SpeakerEmbedding],
    matching: VoiceMatching,
) -> None:
    """Link each of the Job's Speakers to the Voice of its Tenant that it matches best, or to a new
    one. Voices of other Tenants are never compared.

    Holds a lock per Tenant until the transaction ends, so that two Jobs with the same new voice
    do not start a Voice each.
    """
    if matching.threshold is None:
        return
    key = func.hashtext(f"voices:{job.tenant_id}")
    session.execute(select(func.pg_advisory_xact_lock(key)))
    for speaker in embeddings:
        if speaker.seconds < matching.min_seconds:
            continue
        if not _comparable(speaker.vector):
            log.error("Job %s: unusable embedding of %s", job.id, speaker.speaker)
            continue
        nearest = _nearest(session, job.tenant_id, speaker.vector)
        if nearest is not None and nearest[1] >= matching.threshold:
            voice_id, similarity = nearest
        else:
            voice = Voice(tenant_id=job.tenant_id)
            session.add(voice)
            session.flush()
            voice_id, similarity = voice.id, None
        session.add(
            SpeakerVoice(
                job_id=job.id,
                speaker=speaker.speaker,
                tenant_id=job.tenant_id,
                voice_id=voice_id,
                similarity=similarity,
            )
        )
        _remember(
            session, job.tenant_id, voice_id, speaker.vector, matching.max_embeddings
        )


def _comparable(vector: list[float]) -> bool:
    """Whether the vector has a direction to compare. pyannote returns zeros for a Speaker it
    could not embed, and another model may return another size; neither may lose the Transcript.
    """
    return len(vector) == EMBEDDING_SIZE and any(vector) and all(map(isfinite, vector))


def _nearest(
    session: Session, tenant: str, vector: list[float]
) -> tuple[UUID, float] | None:
    """The Tenant's Voice with the stored embedding most similar to `vector`, and how similar."""
    distance = VoiceEmbedding.embedding.cosine_distance(vector).label("distance")
    ours = select(VoiceEmbedding.voice_id, distance).where(
        VoiceEmbedding.tenant_id == tenant
    )
    # Before pgvector 1.0 this is off, and the index stops after its nearest candidates, which may
    # all be of other Tenants.
    session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
    row = session.execute(ours.order_by(distance).limit(1)).first()
    if row is None:
        # The index also gives up, with no error, once it runs out of `hnsw.max_scan_tuples` or
        # memory. Compare all of the Tenant's embeddings; MATERIALIZED keeps the index out of it.
        every = ours.cte("ours").prefix_with("MATERIALIZED")
        row = session.execute(select(every).order_by(every.c.distance).limit(1)).first()
    return None if row is None else (row[0], 1 - row[1])


def _remember(
    session: Session, tenant: str, voice_id: UUID, vector: list[float], limit: int
) -> None:
    """Store `vector` as the Voice's latest embedding, and delete all but its latest `limit`."""
    session.add(VoiceEmbedding(tenant_id=tenant, voice_id=voice_id, embedding=vector))
    session.flush()
    of_voice = (VoiceEmbedding.tenant_id == tenant, VoiceEmbedding.voice_id == voice_id)
    latest = (
        select(VoiceEmbedding.id)
        .where(*of_voice)
        .order_by(VoiceEmbedding.id.desc())
        .limit(limit)
    )
    session.execute(
        delete(VoiceEmbedding).where(*of_voice, VoiceEmbedding.id.not_in(latest))
    )
