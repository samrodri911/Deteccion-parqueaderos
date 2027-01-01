"""Rutas REST para fuentes de video local, webcams y cámaras RTSP."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response

from app.api.context import get_services
from app.api.schemas import (
    CameraSourceDTO,
    LiveCameraRegisterRequest,
    LiveCameraTestRequest,
    LiveCameraTestResponse,
    LocalVideoRegisterRequest,
)
from app.common.enums import SourceType
from app.common.exceptions import ParkingVisionError
from app.services.persistence import has_embedded_credentials, safe_display_source
from app.services.source_service import (
    bytes_to_base64_jpeg,
    encode_jpeg,
    extract_reference_frame,
    save_uploaded_video_stream,
    validate_and_probe_source,
    validate_local_video_path,
)

router = APIRouter(prefix="/api", tags=["sources"])


@router.get("/installations/{installation_id}/sources", response_model=list[CameraSourceDTO])
def list_sources(installation_id: str, request: Request) -> list[CameraSourceDTO]:
    svc = get_services(request)
    try:
        svc.persistence.get_installation(installation_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    cams = svc.persistence.list_cameras(installation_id)
    out: list[CameraSourceDTO] = []
    for c in cams:
        running, _, _, _, _ = svc.sessions.get_camera_runtime(c.camera_id)
        out.append(svc.persistence.to_camera_dto(c, is_running=running))
    return out


@router.post(
    "/installations/{installation_id}/sources/local-video",
    response_model=CameraSourceDTO,
    status_code=201,
)
def register_local_video(
    installation_id: str,
    body: LocalVideoRegisterRequest,
    request: Request,
) -> CameraSourceDTO:
    svc = get_services(request)
    try:
        svc.persistence.get_installation(installation_id)
        resolved = validate_local_video_path(body.file_path)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cam_id = f"cam_{uuid.uuid4().hex[:8]}"
    preview_path = svc.persistence.previews_dir / f"{cam_id}_ref.jpg"
    probe = validate_and_probe_source(
        str(resolved),
        SourceType.VIDEO_FILE,
        cam_id,
        save_preview_path=preview_path,
    )
    if not probe.ok:
        raise HTTPException(status_code=400, detail=probe.message_es)

    rec = svc.persistence.create_camera(
        installation_id=installation_id,
        camera_id=cam_id,
        name=body.name,
        source_type=SourceType.VIDEO_FILE,
        raw_source=str(resolved),
        preview_path=str(preview_path),
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
        frame_count=probe.frame_count,
        duration_seconds=probe.duration_seconds,
        status_hint="available",
    )
    return svc.persistence.to_camera_dto(rec)


@router.post(
    "/installations/{installation_id}/sources/upload-video",
    response_model=CameraSourceDTO,
    status_code=201,
)
def upload_local_video(
    installation_id: str,
    request: Request,
    file: UploadFile = File(...),
    name: str = Form(...),
) -> CameraSourceDTO:
    svc = get_services(request)
    try:
        svc.persistence.get_installation(installation_id)
        saved_path = save_uploaded_video_stream(
            file.filename or "video.mp4",
            file.file,
            svc.persistence.uploads_dir,
        )
    except ParkingVisionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    cam_id = f"cam_{uuid.uuid4().hex[:8]}"
    preview_path = svc.persistence.previews_dir / f"{cam_id}_ref.jpg"
    probe = validate_and_probe_source(
        str(saved_path),
        SourceType.VIDEO_FILE,
        cam_id,
        save_preview_path=preview_path,
    )
    if not probe.ok:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=probe.message_es)

    rec = svc.persistence.create_camera(
        installation_id=installation_id,
        camera_id=cam_id,
        name=name.strip() or saved_path.stem,
        source_type=SourceType.VIDEO_FILE,
        raw_source=str(saved_path),
        preview_path=str(preview_path),
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
        frame_count=probe.frame_count,
        duration_seconds=probe.duration_seconds,
        status_hint="available",
    )
    return svc.persistence.to_camera_dto(rec)


@router.post("/sources/test-live", response_model=LiveCameraTestResponse)
def test_live_camera(body: LiveCameraTestRequest) -> LiveCameraTestResponse:
    stype = SourceType(body.source_type)
    raw = body.source.strip()
    probe = validate_and_probe_source(raw, stype, "probe_live", max_attempts=0)
    return LiveCameraTestResponse(
        ok=probe.ok,
        source_type=body.source_type,
        display_source=safe_display_source(raw, stype),
        has_credentials=has_embedded_credentials(raw),
        width=probe.width,
        height=probe.height,
        fps=round(probe.fps, 2) if probe.fps is not None else None,
        message_es=probe.message_es,
        preview_base64_jpeg=bytes_to_base64_jpeg(probe.preview_jpeg),
    )


@router.post(
    "/installations/{installation_id}/sources/live-camera",
    response_model=CameraSourceDTO,
    status_code=201,
)
def register_live_camera(
    installation_id: str,
    body: LiveCameraRegisterRequest,
    request: Request,
) -> CameraSourceDTO:
    svc = get_services(request)
    try:
        svc.persistence.get_installation(installation_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    stype = SourceType(body.source_type)
    raw = body.source.strip()
    cam_id = f"cam_{uuid.uuid4().hex[:8]}"
    preview_path = svc.persistence.previews_dir / f"{cam_id}_ref.jpg"
    probe = validate_and_probe_source(
        raw,
        stype,
        cam_id,
        save_preview_path=preview_path,
        max_attempts=0,
    )
    if not probe.ok and not body.allow_disconnected:
        raise HTTPException(status_code=400, detail=probe.message_es)

    rec = svc.persistence.create_camera(
        installation_id=installation_id,
        camera_id=cam_id,
        name=body.name,
        source_type=stype,
        raw_source=raw,
        preview_path=str(preview_path) if probe.ok else None,
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
        status_hint="available" if probe.ok else "disconnected",
        last_error=None if probe.ok else probe.message_es,
    )
    return svc.persistence.to_camera_dto(rec)


@router.post("/sources/{camera_id}/reconnect", response_model=CameraSourceDTO)
def reconnect_source(camera_id: str, request: Request) -> CameraSourceDTO:
    svc = get_services(request)
    try:
        cam = svc.persistence.get_camera(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    preview_path = svc.persistence.previews_dir / f"{cam.camera_id}_ref.jpg"
    probe = validate_and_probe_source(
        cam.raw_source,
        cam.source_type,
        cam.camera_id,
        save_preview_path=preview_path,
        max_attempts=1,
    )
    updated = svc.persistence.update_camera(
        cam.camera_id,
        preview_path=str(preview_path) if probe.ok else cam.preview_path,
        width=probe.width or cam.width,
        height=probe.height or cam.height,
        fps=probe.fps or cam.fps,
        status_hint="available" if probe.ok else "disconnected",
        last_error=None if probe.ok else probe.message_es,
    )
    return svc.persistence.to_camera_dto(updated)


@router.delete("/sources/{camera_id}")
def delete_source(camera_id: str, request: Request) -> dict[str, str]:
    svc = get_services(request)
    try:
        cam = svc.persistence.get_camera(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    running, _, _, _, _ = svc.sessions.get_camera_runtime(camera_id)
    if running:
        svc.sessions.stop_and_remove(cam.installation_id)
    svc.calibration.close_session(camera_id)
    svc.persistence.delete_camera(camera_id)
    return {"status": "deleted", "camera_id": camera_id}


@router.get("/sources/{camera_id}/preview.jpg")
def get_source_preview(camera_id: str, request: Request) -> Response:
    svc = get_services(request)
    try:
        cam = svc.persistence.get_camera(camera_id)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if cam.preview_path:
        from pathlib import Path

        pp = Path(cam.preview_path)
        if pp.is_file():
            return Response(
                content=pp.read_bytes(),
                media_type="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
    try:
        frame, _ = extract_reference_frame(cam.raw_source, cam.source_type, timestamp_sec=0.0)
        return Response(
            content=encode_jpeg(frame, quality=80),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
