"""Seam 1: the in-flight Job quota per Tenant (ADR-0017), as Tenants see it."""

from collections.abc import Callable
from uuid import UUID

import pytest

from .support import FakeSentiment, TenantClient, poll

NewTenant = Callable[[int | None], TenantClient]


@pytest.fixture
def model(model: FakeSentiment) -> FakeSentiment:
    """The fake model, holding each batch until the test lets one through."""
    model.hold()
    return model


def wait_for(tenant: TenantClient, job_id: UUID, state: str) -> None:
    tenant.wait(job_id, lambda job: job.state == state, f"to be {state}")


def finish_all(model: FakeSentiment, jobs: list[tuple[TenantClient, UUID]]) -> None:
    """Let every held and queued Job through and wait for each to be done."""
    model.release(len(jobs))
    for tenant, job_id in jobs:
        wait_for(tenant, job_id, "done")


def test_job_over_quota_waits_until_one_finishes(
    new_tenant: NewTenant, model: FakeSentiment
):
    acme = new_tenant(2)
    first, second, third = (acme.create() for _ in range(3))

    assert [j.state for j in (first, second, third)] == [
        "analyzing",
        "analyzing",
        "pending",
    ]
    poll(lambda: len(model.calls), lambda n: n == 1, "the Analyzer to start a batch")
    assert acme.read(third.job_id).state == "pending"

    model.release()
    wait_for(acme, first.job_id, "done")
    acme.wait(third.job_id, lambda job: job.state != "pending", "to be released")
    assert acme.read(third.job_id).state == "analyzing"

    finish_all(model, [(acme, second.job_id), (acme, third.job_id)])


def test_other_tenant_is_enqueued_while_one_is_at_quota(
    new_tenant: NewTenant, model: FakeSentiment
):
    acme, globex = new_tenant(1), new_tenant(1)
    held, waiting = acme.create(), acme.create()

    other = globex.create()

    assert [j.state for j in (held, waiting, other)] == [
        "analyzing",
        "pending",
        "analyzing",
    ]
    assert globex.read(other.job_id).state == "analyzing"
    finish_all(
        model, [(acme, held.job_id), (globex, other.job_id), (acme, waiting.job_id)]
    )


def test_tenant_without_a_row_gets_the_default_quota_of_4(
    new_tenant: NewTenant, model: FakeSentiment
):
    default, small = new_tenant(None), new_tenant(1)

    jobs = [default.create() for _ in range(5)]
    small_jobs = [small.create() for _ in range(2)]

    assert [j.state for j in jobs] == ["analyzing"] * 4 + ["pending"]
    assert [j.state for j in small_jobs] == ["analyzing", "pending"]
    finish_all(
        model,
        [(default, j.job_id) for j in jobs] + [(small, j.job_id) for j in small_jobs],
    )
