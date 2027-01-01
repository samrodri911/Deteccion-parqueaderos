"""Rutas de streaming MJPEG, snapshots y Vista Superior / Homografía."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

from app.api.context import get_services
from app.api.schemas import HomographyViewDTO
from app.common.exceptions import ParkingVisionError
from app.services.homography_service import build_homography_view
from app.services.source_service import encode_jpeg, extract_reference_frame

router = APIRouter(prefix="/api", tags=["streams"])


def _read_fallback_jpeg(svc, camera_id: str) -> bytes | None:
    try:
        cam = svc.persistence.get_camera(camera_id)
    except ParkingVisionError:
        return None
    if cam.preview_path and Path(cam.preview_path).is_file():
        return Path(cam.preview_path).read_bytes()
    try:
        frame, _ = extract_reference_frame(cam.raw_source, cam.source_type, timestamp_sec=0.0)
        return encode_jpeg(frame, quality=76)
    except ParkingVisionError:
        return None


@router.get("/streams/cameras/{camera_id}/mjpeg")
async def stream_camera_mjpeg(camera_id: str, request: Request) -> StreamingResponse:
    svc = get_services(request)
    try:
        svc.persistence.get_camera(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    async def _generator():
        last_bytes: bytes | None = None
        fallback = _read_fallback_jpeg(svc, camera_id)
        try:
            while True:
                if await request.is_disconnected():
                    break
                _, _, live_jpeg, _, _ = svc.sessions.get_camera_runtime(camera_id)
                chunk = live_jpeg or fallback
                if chunk is not None and chunk is not last_bytes:
                    last_bytes = chunk
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(chunk)}\r\n\r\n".encode("ascii")
                        + chunk
                        + b"\r\n"
                    )
                await asyncio.sleep(0.12)
        except asyncio.CancelledError:
            pass

    return StreamingResponse(
        _generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/streams/cameras/{camera_id}/snapshot.jpg")
def camera_snapshot(camera_id: str, request: Request) -> Response:
    svc = get_services(request)
    try:
        svc.persistence.get_camera(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    _, _, live_jpeg, _, _ = svc.sessions.get_camera_runtime(camera_id)
    data = live_jpeg or _read_fallback_jpeg(svc, camera_id)
    if data is None:
        raise HTTPException(status_code=404, detail="No hay imagen disponible para esta cámara.")
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.get("/cameras/{camera_id}/homography", response_model=HomographyViewDTO)
def get_camera_homography(camera_id: str, request: Request) -> HomographyViewDTO:
    svc = get_services(request)
    try:
        cam = svc.persistence.get_camera(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    is_live, frame_bgr, _, vehicles, st_map = svc.sessions.get_camera_runtime(camera_id)
    try:
        dto, _ = build_homography_view(
            cam,
            live_frame_bgr=frame_bgr,
            live_space_states=st_map,
            live_tracked_vehicles=vehicles,
            is_live_session=is_live,
        )
        return dto
    except ParkingVisionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/cameras/{camera_id}/homography-image.jpg")
def get_camera_homography_image(camera_id: str, request: Request) -> Response:
    svc = get_services(request)
    try:
        cam = svc.persistence.get_camera(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    is_live, frame_bgr, _, vehicles, st_map = svc.sessions.get_camera_runtime(camera_id)
    try:
        dto, jpeg_bytes = build_homography_view(
            cam,
            live_frame_bgr=frame_bgr,
            live_space_states=st_map,
            live_tracked_vehicles=vehicles,
            is_live_session=is_live,
        )
    except ParkingVisionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not dto.has_valid_calibration or jpeg_bytes is None:
        raise HTTPException(
            status_code=404,
            detail=dto.invalid_reason_es or "No se pudo generar la vista superior.",
        )
    return Response(content=jpeg_bytes, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
