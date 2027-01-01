"""Rutas REST para parqueaderos (instalaciones) y catálogo de demos/videos."""

from __future__ import annotations

from pathlib import Path
import uuid

from fastapi import APIRouter, HTTPException, Request

from app.api.context import get_services
from app.api.schemas import (
    DemoCatalogItemDTO,
    ImportDemoRequest,
    InstallationCreateRequest,
    InstallationDTO,
    InstallationUpdateRequest,
    LocalVideoCatalogItemDTO,
)
from app.common.enums import SourceType
from app.common.exceptions import ParkingVisionError
from app.services.persistence import CANONICAL_CONFIG_DIR, DRAFTS_DIR_HINT
from app.services.source_service import list_available_local_videos, validate_and_probe_source

router = APIRouter(prefix="/api", tags=["installations"])

_DEMO_YAML_MAP: dict[str, Path] = {
    "parking_006": CANONICAL_CONFIG_DIR / "parking_006_geometry.yaml",
    "parking_022": DRAFTS_DIR_HINT / "parking_022_draft.yaml",
    "parking_005": CANONICAL_CONFIG_DIR / "parking_005_geometry.yaml",
    "parking_009": CANONICAL_CONFIG_DIR / "parking_009_geometry.yaml",
    "parking_008": CANONICAL_CONFIG_DIR / "parking_008_geometry.yaml",
    "parking_010": CANONICAL_CONFIG_DIR / "parking_010_geometry.yaml",
}


@router.get("/installations", response_model=list[InstallationDTO])
def list_installations(request: Request) -> list[InstallationDTO]:
    svc = get_services(request)
    return svc.persistence.list_installations(session_status_map=svc.sessions.status_map())


@router.post("/installations", response_model=InstallationDTO, status_code=201)
def create_installation(body: InstallationCreateRequest, request: Request) -> InstallationDTO:
    svc = get_services(request)
    return svc.persistence.create_installation(body.name, body.description)


@router.get("/installations/{installation_id}", response_model=InstallationDTO)
def get_installation(installation_id: str, request: Request) -> InstallationDTO:
    svc = get_services(request)
    try:
        status = svc.sessions.status_map().get(installation_id, "stopped")
        return svc.persistence.get_installation(installation_id, session_status=status)
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.patch("/installations/{installation_id}", response_model=InstallationDTO)
def update_installation(
    installation_id: str,
    body: InstallationUpdateRequest,
    request: Request,
) -> InstallationDTO:
    svc = get_services(request)
    try:
        status = svc.sessions.status_map().get(installation_id, "stopped")
        return svc.persistence.update_installation(
            installation_id,
            name=body.name,
            description=body.description,
            session_status=status,
        )
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/installations/{installation_id}")
def delete_installation(installation_id: str, request: Request) -> dict[str, str]:
    svc = get_services(request)
    svc.sessions.stop_and_remove(installation_id)
    try:
        cams = svc.persistence.list_cameras(installation_id)
        for c in cams:
            svc.calibration.close_session(c.camera_id)
        svc.persistence.delete_installation(installation_id)
        return {"status": "deleted", "installation_id": installation_id}
    except ParkingVisionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/catalog/local-videos", response_model=list[LocalVideoCatalogItemDTO])
def get_local_videos(request: Request) -> list[LocalVideoCatalogItemDTO]:
    svc = get_services(request)
    return list_available_local_videos(svc.persistence.uploads_dir)


@router.get("/catalog/demos", response_model=list[DemoCatalogItemDTO])
def get_demos(request: Request) -> list[DemoCatalogItemDTO]:
    svc = get_services(request)
    return svc.persistence.list_project_demos()


@router.post("/installations/import-demo")
def import_demo(body: ImportDemoRequest, request: Request) -> dict:
    svc = get_services(request)
    demos = {d.demo_id: d for d in svc.persistence.list_project_demos()}
    demo = demos.get(body.demo_id)
    if demo is None:
        raise HTTPException(status_code=404, detail=f"Cámara de prueba no encontrada: '{body.demo_id}'.")

    if body.installation_id:
        try:
            inst = svc.persistence.get_installation(body.installation_id)
        except ParkingVisionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    else:
        inst_name = body.installation_name or demo.title
        inst = svc.persistence.create_installation(inst_name, demo.description)

    cam_id = f"cam_{body.demo_id}_{uuid.uuid4().hex[:5]}"
    preview_path = svc.persistence.previews_dir / f"{cam_id}_ref.jpg"
    probe = validate_and_probe_source(
        demo.video_path,
        SourceType.VIDEO_FILE,
        cam_id,
        save_preview_path=preview_path,
    )
    if not probe.ok:
        raise HTTPException(status_code=400, detail=probe.message_es)

    cloned_yaml: str | None = None
    src_yaml = _DEMO_YAML_MAP.get(body.demo_id)
    if src_yaml is not None and src_yaml.is_file():
        cloned_yaml = str(svc.persistence.clone_geometry_to_app_state(src_yaml, cam_id))

    cam_rec = svc.persistence.create_camera(
        installation_id=inst.installation_id,
        camera_id=cam_id,
        name=body.camera_name or demo.title,
        source_type=SourceType.VIDEO_FILE,
        raw_source=demo.video_path,
        geometry_yaml_path=cloned_yaml,
        preview_path=str(preview_path),
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
        frame_count=probe.frame_count,
        duration_seconds=probe.duration_seconds,
        status_hint="available",
    )
    updated_inst = svc.persistence.get_installation(
        inst.installation_id,
        session_status=svc.sessions.status_map().get(inst.installation_id, "stopped"),
    )
    return {
        "installation": updated_inst.model_dump(),
        "camera": svc.persistence.to_camera_dto(cam_rec).model_dump(),
    }
