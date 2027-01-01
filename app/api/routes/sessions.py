"""Rutas REST de control de ciclo de vida de sesiones de detección."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.api.context import get_services
from app.api.schemas import SessionControlRequest, SessionStateDTO
from app.common.exceptions import ParkingVisionError

router = APIRouter(prefix="/api/installations/{installation_id}/session", tags=["sessions"])


def _ensure_exists(request: Request, installation_id: str) -> None:
    svc = get_services(request)
    try:
        svc.persistence.get_installation(installation_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("", response_model=SessionStateDTO)
def get_session_state(installation_id: str, request: Request) -> SessionStateDTO:
    _ensure_exists(request, installation_id)
    worker = get_services(request).sessions.get_worker(installation_id)
    return worker.get_state_dto()


@router.post("/start", response_model=SessionStateDTO)
def start_session(
    installation_id: str,
    body: SessionControlRequest,
    request: Request,
) -> SessionStateDTO:
    _ensure_exists(request, installation_id)
    worker = get_services(request).sessions.get_worker(installation_id)
    try:
        return worker.start(
            frame_step=body.frame_step,
            loop_video=body.loop_video,
            show_vehicle_boxes=body.show_vehicle_boxes,
        )
    except ParkingVisionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/pause", response_model=SessionStateDTO)
def pause_session(installation_id: str, request: Request) -> SessionStateDTO:
    _ensure_exists(request, installation_id)
    worker = get_services(request).sessions.get_worker(installation_id)
    return worker.pause()


@router.post("/resume", response_model=SessionStateDTO)
def resume_session(installation_id: str, request: Request) -> SessionStateDTO:
    _ensure_exists(request, installation_id)
    worker = get_services(request).sessions.get_worker(installation_id)
    return worker.resume()


@router.post("/stop", response_model=SessionStateDTO)
def stop_session(installation_id: str, request: Request) -> SessionStateDTO:
    _ensure_exists(request, installation_id)
    worker = get_services(request).sessions.get_worker(installation_id)
    return worker.stop()


@router.post("/restart", response_model=SessionStateDTO)
def restart_session(installation_id: str, request: Request) -> SessionStateDTO:
    _ensure_exists(request, installation_id)
    worker = get_services(request).sessions.get_worker(installation_id)
    try:
        return worker.restart()
    except ParkingVisionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
