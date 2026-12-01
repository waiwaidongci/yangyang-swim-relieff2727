"""HTTP surface for the capture ledger."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from src.cache import write_allowed
from src.enums import Role
from src.errors import Problem
from src.security import current_user, require
from src.schemas.capture import (
    LedgerCreate,
    LedgerDetail,
    LedgerEvent,
    PlanDetail,
    ShotInput,
    SyncInput,
    SyncItem,
)
from src.services import capture


router = APIRouter(prefix="/runs/{run_id}/capture", tags=["Capture ledger"])


def _writable(user):
    if not write_allowed(f"capture:{user['id']}", 40):
        raise Problem(429, "capture_limited", "Capture ledger quota reached.")


@router.post("/ledger", response_model=LedgerDetail, status_code=201)
def open_ledger(run_id: UUID, data: LedgerCreate, user=Depends(require(Role.ANALYST))):
    _writable(user)
    return capture.create_ledger(run_id, data, user["id"])


@router.get("/ledger", response_model=LedgerDetail)
def read_ledger(run_id: UUID, _user=Depends(require(Role.ANALYST))):
    return capture.get_ledger(run_id)


@router.post("/sync", status_code=201)
def book_sync(run_id: UUID, data: SyncInput, user=Depends(require(Role.ANALYST))):
    _writable(user)
    return capture.book_sync(run_id, data, user["id"])


@router.get("/sync", response_model=list[SyncItem])
def list_sync(
    run_id: UUID,
    station: Annotated[str | None, Query(max_length=40)] = None,
    lane: Annotated[str | None, Query(max_length=32)] = None,
    _user=Depends(require(Role.ANALYST)),
):
    return capture.list_sync(run_id, station, lane)


@router.get("/plan", response_model=PlanDetail)
def plan(run_id: UUID, _user=Depends(require(Role.ANALYST))):
    return capture.plan(run_id)


@router.post("/shots", status_code=201)
def shoot(run_id: UUID, data: ShotInput, user=Depends(require(Role.ANALYST))):
    _writable(user)
    return capture.shoot(run_id, data, user["id"])


@router.get("/shots")
def shots(
    run_id: UUID,
    station: Annotated[str | None, Query(max_length=40)] = None,
    _user=Depends(current_user),
):
    return capture.list_shots(run_id, station)


@router.get("/events", response_model=list[LedgerEvent])
def events(run_id: UUID, _user=Depends(require(Role.REVIEWER))):
    return capture.list_events(run_id)
