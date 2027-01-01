"""Rutas REST del Asistente Visual de Calibración (5 pasos sobre ``AssistantSession``)."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response

from app.api.context import get_services
from app.api.schemas import (
    CalibrationActionRequest,
    CalibrationSessionInitRequest,
    CalibrationWizardStateDTO,
)
from app.common.exceptions import ParkingVisionError

router = APIRouter(prefix="/api/calibration", tags=["calibration"])


@router.post("/{camera_id}/session", response_model=CalibrationWizardStateDTO)
def init_calibration_session(
    camera_id: str,
    body: CalibrationSessionInitRequest,
    request: Request,
) -> CalibrationWizardStateDTO:
    svc = get_services(request)
    try:
        return svc.calibration.start_or_get(
            camera_id,
            force_reload=body.force_reload,
            timestamp_sec=body.timestamp_sec,
        )
    except ParkingVisionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{camera_id}/state", response_model=CalibrationWizardStateDTO)
def get_calibration_state(camera_id: str, request: Request) -> CalibrationWizardStateDTO:
    svc = get_services(request)
    try:
        return svc.calibration.get_state(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/{camera_id}/action", response_model=CalibrationWizardStateDTO)
def apply_calibration_action(
    camera_id: str,
    body: CalibrationActionRequest,
    request: Request,
) -> CalibrationWizardStateDTO:
    svc = get_services(request)
    try:
        return svc.calibration.apply_action(camera_id, body.action, body.payload)
    except (ParkingVisionError, KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/{camera_id}/reference.jpg")
def get_reference_image(camera_id: str, request: Request) -> Response:
    svc = get_services(request)
    try:
        data = svc.calibration.get_reference_jpeg(camera_id)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{camera_id}/rectified-preview.jpg")
def get_rectified_preview(camera_id: str, request: Request) -> Response:
    svc = get_services(request)
    try:
        data = svc.calibration.get_rectified_preview_jpeg(camera_id)
        return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
