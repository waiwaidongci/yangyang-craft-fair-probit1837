from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query

from src.cache import write_allowed
from src.enums import Role
from src.errors import Problem
from src.principal import current_user, require
from src.schemas.patrols import (
    DispatchInput, DispatchItem, PatrolSessionDetail, PatrolSessionInput,
    PatrolSessionItem, ReportInput, ReportItem,
)
from src.services import patrols


router = APIRouter(tags=["Patrol dispatch"])


@router.post("/runs/{run_id}/patrol-sessions", response_model=PatrolSessionItem, status_code=201)
def create_session(run_id: UUID, data: PatrolSessionInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"patrol_session:{user['id']}", 10):
        raise Problem(429, "patrol_limited", "Patrol session quota reached.")
    return patrols.create_session(run_id, data, user["id"])


@router.get("/runs/{run_id}/patrol-sessions", response_model=list[PatrolSessionItem])
def list_sessions(
    run_id: UUID,
    limit: Annotated[int, Query(ge=1, le=100)] = 30,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    return patrols.list_sessions(run_id, limit, offset)


@router.get("/patrol-sessions/{session_id}", response_model=PatrolSessionDetail)
def session_detail(session_id: UUID, _user=Depends(current_user)):
    return patrols.session_detail(session_id)


@router.post("/patrol-sessions/{session_id}/dispatches", response_model=DispatchItem, status_code=201)
def claim_dispatch(
    session_id: UUID,
    data: DispatchInput,
    key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=96)],
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"patrol_dispatch:{user['id']}", 30):
        raise Problem(429, "patrol_limited", "Dispatch quota reached.")
    return patrols.claim_dispatch(session_id, data.strategy, user["id"], key)


@router.get("/patrol-sessions/{session_id}/dispatches/{dispatch_id}", response_model=DispatchItem)
def read_dispatch(session_id: UUID, dispatch_id: UUID, _user=Depends(current_user)):
    return patrols.read_dispatch(session_id, dispatch_id)


@router.post("/patrol-sessions/{session_id}/reports", response_model=ReportItem, status_code=201)
def record_report(session_id: UUID, data: ReportInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"patrol_report:{user['id']}", 60):
        raise Problem(429, "patrol_limited", "Report quota reached.")
    return patrols.record_report(session_id, data, user["id"])
