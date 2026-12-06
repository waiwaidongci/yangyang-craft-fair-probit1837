from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.enums import PatrolStrategy


class PatrolSessionInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    zone: str = Field("main", min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    empty_total: int = Field(ge=0, le=5000)


class DispatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    strategy: PatrolStrategy


class ReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    stall_id: str = Field(min_length=1, max_length=48)
    empty: bool


class PatrolSessionItem(BaseModel):
    id: UUID
    run_id: UUID
    zone: str
    empty_total: int
    created_at: datetime


class DispatchItem(BaseModel):
    id: UUID
    session_id: UUID
    stall_id: str
    strategy: PatrolStrategy
    probability: float
    reason: dict[str, Any]
    created_at: datetime


class ReportItem(BaseModel):
    id: UUID
    session_id: UUID
    stall_id: str
    empty: bool
    created_at: datetime


class StallState(BaseModel):
    stall_id: str
    state: str
    probability: float | None


class PatrolProgress(BaseModel):
    empty_total: int
    empty_remaining: int
    reported_empty: int
    reported_occupied: int
    in_flight: int
    open_stalls: int


class PatrolSessionDetail(PatrolSessionItem):
    progress: PatrolProgress
    stalls: list[StallState]
    dispatches: list[DispatchItem]
    reports: list[ReportItem]
