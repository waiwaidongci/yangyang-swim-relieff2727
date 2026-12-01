"""Request and response shapes for the capture ledger."""
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.domain.algorithm import CHANNELS


_FIELD_NAMES = tuple(CHANNELS)


class LedgerCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    max_fields: int = Field(default=3, ge=1, le=3)


class SyncInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    station: str = Field(min_length=1, max_length=40)
    lane: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    offset_ms: float = Field(ge=-300, le=300, allow_inf_nan=False)
    note: str = Field(min_length=4, max_length=600)

    def constrained(self):
        from src.domain import capture

        if self.station not in capture.STATIONS:
            raise ValueError(f"Unknown station: {self.station}. Choose {list(capture.STATIONS)}.")
        if not capture.station_has_timing(self.station):
            raise ValueError(f"Station {self.station} has no clock readings to calibrate.")
        return self


class ShotInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    station: str = Field(min_length=1, max_length=40)
    lanes: list[str] = Field(min_length=1, max_length=64)


class SyncItem(BaseModel):
    id: UUID
    seq: int
    station: str
    lane: str
    offset_ms: float
    note: str
    supersedes: UUID | None
    superseded: bool
    booked_by: str | None
    created_at: datetime


class LaneItem(BaseModel):
    lane: str
    status: str
    fields: list[str]
    round: int
    balanced_accuracy: float | None
    recall: dict[str, float] | None
    passes: bool
    offset_ms: float
    calibration: dict[str, Any] | None
    can_pass_any: bool
    reason: str | None


class StationPlan(BaseModel):
    station: str
    threshold: float
    max_fields: int
    has_timing_fields: bool
    round: int
    fields: list[str] | None
    fields_minutes: int | None
    reselect: bool
    stalled: bool
    complete: bool
    shootable: list[str]
    waiting: list[str]
    shot: list[str]
    lanes: dict[str, LaneItem]


class PlanDetail(BaseModel):
    ledger_id: UUID
    run_id: UUID
    dataset_id: UUID
    threshold: float
    max_fields: int
    stations: list[StationPlan]


class ShotItem(BaseModel):
    id: UUID
    seq: int
    station: str
    round: int
    fields: list[str]
    fields_minutes: int
    lanes: list[str]
    booked_by: str | None
    created_at: datetime


class LedgerDetail(BaseModel):
    id: UUID
    run_id: UUID
    dataset_id: UUID
    threshold: float
    max_fields: int
    booking_seq: int
    created_at: datetime


class LedgerEvent(BaseModel):
    id: int
    seq: int
    action: str
    target: str
    details: dict[str, Any]
    actor: str | None
    created_at: datetime


class ShotReadback(BaseModel):
    """What the desk re-reads for a shot: the sync records and per-lane scores."""
    station: str
    round: int
    fields: list[str]
    fields_minutes: int
    lanes: list[dict[str, Any]]
