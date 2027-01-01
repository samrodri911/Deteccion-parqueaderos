"""Prueba de integración: borrador del nuevo asistente -> CoordinateMapper + OccupancyEngine."""

from pathlib import Path

import cv2
import numpy as np

from app.calibration.coordinate_mapper import CoordinateMapper
from app.geometry.assistant_session import AssistantSession, AssistantStage
from app.geometry.geometry_manager import load_camera_geometry
from app.occupancy.occupancy_engine import OccupancyEngine
from app.occupancy.occupancy_models import OccupancyConfig


def test_assistant_draft_integrates_with_phase3_and_phase5(tmp_path: Path) -> None:
    img = np.full((540, 960, 3), 52, dtype=np.uint8)
    cv2.line(img, (120, 220), (840, 220), (240, 240, 240), 4)
    cv2.line(img, (120, 360), (840, 360), (240, 240, 240), 4)
    for x in (140, 290, 440, 590, 740):
        cv2.line(img, (x, 220), (x, 360), (240, 240, 240), 4)

    out_yaml = tmp_path / "integration_draft.yaml"
    session = AssistantSession(
        reference_image=img,
        camera_id="cam_int",
        output_yaml=out_yaml,
        draft_dir=tmp_path / "drafts",
    )
    session.go_to_stage(AssistantStage.STAGE_2_CALIBRATION)
    session.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)
    session.go_to_stage(AssistantStage.STAGE_4_SPACE_EDITING)
    if not session.all_pending_proposals:
        session.create_smart_quad((200.0, 240.0), (340.0, 340.0))
    session.accept_all_valid()
    saved = session.save_draft(include_pending=False)

    reloaded = load_camera_geometry(saved)
    assert reloaded.calibration is not None and reloaded.calibration.is_valid
    assert len(reloaded.spaces) >= 1

    # Validar compatibilidad directa con CoordinateMapper (Fase 3) y OccupancyEngine (Fase 5).
    mapper = CoordinateMapper(reloaded.calibration)
    pt = mapper.image_to_plane([(400.0, 300.0)])[0]
    assert np.all(np.isfinite(pt))

    engine = OccupancyEngine(OccupancyConfig(), [reloaded], {})
    assert engine is not None
