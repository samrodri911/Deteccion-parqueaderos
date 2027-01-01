"""Pruebas unitarias para los servicios de la Fase 6 (persistencia, sanitización, calibración y homografía)."""

from pathlib import Path

import pytest

from app.common.enums import SourceType
from app.common.exceptions import ParkingVisionError
from app.services.calibration_service import CalibrationService
from app.services.homography_service import build_homography_view
from app.services.persistence import AppPersistence, DEFAULT_VIDEOS_DIR, has_embedded_credentials, safe_display_source
from app.services.source_service import validate_and_probe_source, validate_local_video_path


def test_rtsp_credentials_are_always_sanitized() -> None:
    secret_url = "rtsp://operador:MiClaveUltraSecreta99@192.168.1.55:554/stream1"
    assert has_embedded_credentials(secret_url) is True
    display = safe_display_source(secret_url, SourceType.RTSP)
    assert "MiClaveUltraSecreta99" not in display
    assert "operador" not in display
    assert "192.168.1.55:554" in display


def test_persistence_crud_and_secret_masking(tmp_path: Path) -> None:
    repo = AppPersistence(state_dir=tmp_path)
    inst = repo.create_installation("Parqueadero Norte", "Zona de pruebas")
    assert inst.name == "Parqueadero Norte"
    assert inst.camera_count == 0

    cam = repo.create_camera(
        installation_id=inst.installation_id,
        name="Cam RTSP",
        source_type=SourceType.RTSP,
        raw_source="rtsp://admin:SuperSecret123@10.0.0.8:554/h264",
        status_hint="disconnected",
    )
    dto = repo.to_camera_dto(cam)
    serialized = dto.model_dump_json()
    assert "SuperSecret123" not in serialized
    assert dto.has_credentials is True
    assert dto.operational_status == "disconnected"

    repo.delete_installation(inst.installation_id)
    assert repo.list_installations() == []


def test_validate_local_video_rejects_invalid_and_missing() -> None:
    with pytest.raises(ParkingVisionError):
        validate_local_video_path("archivo_inexistente_12345.mp4")
    with pytest.raises(ParkingVisionError):
        validate_local_video_path("README.md")


def test_probe_calibration_and_homography_on_real_video(tmp_path: Path) -> None:
    video_path = DEFAULT_VIDEOS_DIR / "parking_006.mp4"
    if not video_path.is_file():
        pytest.skip("parking_006.mp4 no disponible en el workspace.")

    repo = AppPersistence(state_dir=tmp_path)
    inst = repo.create_installation("Demo 006")
    preview = repo.previews_dir / "cam_006_ref.jpg"
    probe = validate_and_probe_source(
        str(video_path), SourceType.VIDEO_FILE, "cam_006", save_preview_path=preview
    )
    assert probe.ok is True
    assert probe.width is not None and probe.height is not None
    assert preview.is_file()

    # Clonar geometría canónica sin modificar el original.
    canonical_yaml = Path("data/configurations/parking_006_geometry.yaml")
    cloned = repo.clone_geometry_to_app_state(canonical_yaml, "cam_006")
    assert cloned.is_file()
    assert str(tmp_path.resolve()) in str(cloned.resolve())

    cam = repo.create_camera(
        installation_id=inst.installation_id,
        camera_id="cam_006",
        name="Cámara 006",
        source_type=SourceType.VIDEO_FILE,
        raw_source=str(video_path),
        geometry_yaml_path=str(cloned),
        preview_path=str(preview),
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
    )

    # Verificar que CalibrationService envuelve AssistantSession real.
    cal_svc = CalibrationService(repo)
    w_state = cal_svc.start_or_get("cam_006")
    assert w_state.step_number == 1
    assert len(w_state.spaces) > 0
    w_step2 = cal_svc.apply_action("cam_006", "set_stage", {"stage": "calibration"})
    assert w_step2.step_number == 2
    assert len(w_step2.calibration_quad_px) == 4
    preview_bytes = cal_svc.get_rectified_preview_jpeg("cam_006")
    assert preview_bytes.startswith(b"\xff\xd8")

    # Verificar homografía real con PerspectiveTransformer.
    h_dto, h_img = build_homography_view(cam)
    assert h_dto.has_valid_calibration is True
    assert len(h_dto.spaces) > 0
    assert h_img is not None and h_img.startswith(b"\xff\xd8")
