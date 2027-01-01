"""The Voices of each Tenant: recognises the same voice across its Jobs (ADR-0013, ADR-0018), and
keeps the identity the Tenant gives each Voice (ADR-0016)."""

import logging
from collections import Counter
from enum import StrEnum
from math import hypot, inf
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, sessionmaker

from contracts import SpeakerEmbedding
from jobs_api.db.models import (
    EMBEDDING_SIZE,
    Job,
    SpeakerVoice,
    Tenant,
    Voice,
    VoiceEmbedding,
    VoiceIdentity,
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
    repeated = {
        label for label, n in Counter(e.speaker for e in embeddings).items() if n > 1
    }
    for speaker in embeddings:
        if speaker.seconds < matching.min_seconds:
            continue
        direction = _direction(speaker.vector)
        if direction is None or speaker.speaker in repeated:
            # Neither may lose the Transcript.
            log.error("Job %s: a Speaker's embedding cannot be used", job.id)
            continue
        nearest = _nearest(session, job.tenant_id, direction)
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
        _remember(session, job.tenant_id, voice_id, direction, matching.max_embeddings)


def _direction(vector: list[float]) -> list[float] | None:
    """The vector at length 1, which is all that the cosine compares, or None without one.

    pyannote returns zeros for a Speaker it could not embed, and another model may return another
    size. At length 1 every number fits Postgres's `vector`, which would refuse a larger one with
    an error that quotes it.
    """
    length = hypot(*vector)
    if len(vector) != EMBEDDING_SIZE or not 0 < length < inf:
        return None
    return [x / length for x in vector]


def _nearest(
    session: Session, tenant: str, vector: list[float]
) -> tuple[UUID, float] | None:
    """The Tenant's Voice with the stored embedding most similar to `vector`, and how similar.

    Compares every embedding of the Tenant, and no other (ADR-0028). MATERIALIZED picks the
    Tenant's rows before any is compared, even if someone adds a vector index.
    """
    distance = VoiceEmbedding.embedding.cosine_distance(vector).label("distance")
    ours = (
        select(VoiceEmbedding.voice_id, distance)
        .where(VoiceEmbedding.tenant_id == tenant)
        .cte("ours")
        .prefix_with("MATERIALIZED")
    )
    row = session.execute(select(ours).order_by(ours.c.distance).limit(1)).first()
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


class TenantVoice(BaseModel):
    """What a Tenant reads about one of its Voices."""

    voice_id: UUID
    identity: str | None = Field(repr=False)  # None until the Tenant gives it one


class Refusal(StrEnum):
    """Why a request about a Voice is refused, as its Tenant reads it."""

    NOT_ALLOWED = "This Tenant's policy does not allow identities"
    NO_VOICE = "Voice not found"
    TAKEN = "The Voice already has another identity; delete it first"


class Voices:
    """Every Tenant's Voices, as it reads them and says who they are (ADR-0016).

    An identity is personal data: it is stored in one table, and no log, error or message to a
    worker has it. A Voice of another Tenant is answered as one that does not exist.
    """

    def __init__(self, sessions: sessionmaker[Session]):
        self._sessions = sessions

    def read(self, tenant: str, voice_id: UUID) -> TenantVoice | None:
        """The Voice with its identity, or None when this Tenant has no such Voice."""
        query = (
            select(Voice.id, VoiceIdentity.identity)
            .outerjoin(VoiceIdentity, VoiceIdentity.voice_id == Voice.id)
            .where(Voice.id == voice_id, Voice.tenant_id == tenant)
        )
        with self._sessions() as session:
            row = session.execute(query).first()
        return None if row is None else TenantVoice(voice_id=row[0], identity=row[1])

    def identify(self, tenant: str, voice_id: UUID, identity: str) -> Refusal | None:
        """Give the Voice this identity, if the Tenant's policy allows it (ADR-0015).

        Never replaces another identity. Giving the same one again changes nothing.
        """
        with self._sessions.begin() as session:
            # Locked, so nobody withdraws the permission between this check and the commit.
            allowed = select(Tenant.identities_allowed).where(Tenant.id == tenant)
            if not session.scalar(allowed.with_for_update(read=True)):
                return Refusal.NOT_ALLOWED
            if not _lock(session, tenant, voice_id):
                return Refusal.NO_VOICE
            stored = session.get(VoiceIdentity, voice_id)
            if stored is None:
                session.add(
                    VoiceIdentity(
                        voice_id=voice_id, tenant_id=tenant, identity=identity
                    )
                )
            elif stored.identity != identity:
                return Refusal.TAKEN
            return None

    def delete_identity(self, tenant: str, voice_id: UUID) -> bool:
        """Delete the Voice's identity, if it has one, whatever the Tenant's policy says now.
        False when this Tenant has no such Voice."""
        with self._sessions.begin() as session:
            if not _lock(session, tenant, voice_id):
                return False
            session.execute(
                delete(VoiceIdentity).where(VoiceIdentity.voice_id == voice_id)
            )
            return True


def _lock(session: Session, tenant: str, voice_id: UUID) -> bool:
    """Whether the Tenant has this Voice. Holds it until the transaction ends, so that changes to
    its identity run one at a time; recognising it in a Job does not wait."""
    voice = select(Voice.id).where(Voice.id == voice_id, Voice.tenant_id == tenant)
    return session.scalar(voice.with_for_update(key_share=True)) is not None
