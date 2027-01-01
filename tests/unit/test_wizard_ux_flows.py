"""Pruebas integrales de UX/UI, interacción con ratón y guardado seguro (Etapas UX-1 a UX-4)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.calibration.coordinate_mapper import CoordinateMapper
from app.geometry.assistant_session import AssistantSession, AssistantStage
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.parking_space import ParkingSpace, SpaceOrigin, ValidationSeverity
from app.geometry.projective_tools import EditableRowModel, SharedDividerCut
from app.geometry.row_generator import ProposalStatus, SpaceProposal
from app.geometry.spatial_analyzer import validate_spaces
from app.occupancy.occupancy_engine import OccupancyEngine
from app.occupancy.occupancy_models import OccupancyConfig
from app.visualization.assistant_annotator import VisualAnnotationAssistant
from app.visualization.ui_widgets import (
    compute_canvas_layout,
    measure_text_utf8,
    wrap_text_px,
)
from app.visualization.viewport import Viewport2D
from app.visualization.wizard_copy import STEP_COPY
from app.visibility.visibility_analyzer import (
    evaluate_geometric_visibility,
    evaluate_perspective,
)


def _make_lot_image(w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.full((h, w, 3), 58, dtype=np.uint8)
    cv2.line(img, (180, 260), (1100, 260), (240, 240, 240), 4)
    cv2.line(img, (180, 440), (1100, 440), (240, 240, 240), 4)
    for x in (200, 380, 560, 740, 920, 1080):
        cv2.line(img, (x, 260), (x, 440), (240, 240, 240), 4)
    return img


def test_utf8_rendering_and_word_wrap() -> None:
    sample = "¿Está alineada la configuración del parqueadero? ¡Añade ñ y tildes: áéíóú!"
    w, h = measure_text_utf8(sample, size=14)
    assert w > 120 and h > 10
    wrapped = wrap_text_px(sample, 220, size=13)
    assert len(wrapped) >= 2
    assert " ".join(wrapped) == sample


def test_layout_aspect_ratio_and_area_threshold() -> None:
    # 4:3 video inside 16:9 canvas -> must letterbox without stretching and keep >= 72% main area.
    lay_std = compute_canvas_layout(1280, 960, split_view_enabled=False)
    assert lay_std.main_area_ratio >= 0.72
    fx, fy, fw, fh = lay_std.fitted_rect
    assert (fw / fh) == pytest.approx(1280 / 960, rel=0.02)

    vp = Viewport2D(1280, 960)
    vp.zoom_at(640.0, 480.0, 2.0)
    sx, sy = lay_std.image_to_screen(640.0, 480.0, vp)
    ix, iy = lay_std.screen_to_image(sx, sy, vp)
    assert ix == pytest.approx(640.0, abs=1.5)
    assert iy == pytest.approx(480.0, abs=1.5)

    lay_split = compute_canvas_layout(1280, 960, split_view_enabled=True)
    assert lay_split.split_box is not None
    assert lay_split.window_size[0] > lay_std.window_size[0]


def test_step1_roi_corner_edge_move_and_step2_auto_close_split(tmp_path: Path) -> None:
    img = _make_lot_image()
    session = AssistantSession(img, "cam_ux", tmp_path / "ux.yaml", draft_dir=tmp_path)
    assert session.search_roi is not None
    p0_before = session.search_roi.polygon_normalized[0]

    assert session.move_roi_corner(0, (100.0, 120.0)) is True
    assert session.search_roi.polygon_normalized[0] != p0_before
    assert session.move_roi_edge(0, (0.0, 25.0)) is True
    assert session.translate_roi((10.0, 10.0)) is True
    extra = session.add_extra_search_roi([(50.0, 50.0), (150.0, 50.0), (150.0, 150.0), (50.0, 150.0)])
    assert extra is not None and len(session.all_search_rois) == 2

    # Paso 2 abre vista dividida y Paso 3 la cierra automáticamente.
    session.go_to_stage(AssistantStage.STAGE_2_CALIBRATION)
    assert session.split_view_enabled is True
    session.compare_before_calibration = True
    assert session.compare_before_calibration is True
    session.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)
    assert session.split_view_enabled is False


def test_step3_manual_row_and_count_adjust_and_step4_detach(tmp_path: Path) -> None:
    img = _make_lot_image()
    session = AssistantSession(img, "cam_row", tmp_path / "row.yaml", draft_dir=tmp_path)
    session.go_to_stage(AssistantStage.STAGE_2_CALIBRATION)
    session.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)

    # Añadir fila manual en 2 trazos y comprobar topología sin solapamientos.
    erow = session.add_manual_row_band(
        ((200.0, 440.0), (1000.0, 440.0)),
        ((200.0, 260.0), (1000.0, 260.0)),
        expected_count=4,
    )
    assert len(erow.to_parking_spaces()) == 4
    assert len(validate_spaces(erow.to_parking_spaces()).overlaps) == 0

    # Mover divisor compartido -> 0 solapamientos y bordes idénticos.
    erow.move_divider(1, (430.0, 350.0))
    sp_after = erow.to_parking_spaces()
    assert len(validate_spaces(sp_after).overlaps) == 0
    assert sp_after[0].polygon_normalized[1] == sp_after[1].polygon_normalized[0]

    # Desacoplar esquina individual de la primera plaza sin deformar las demás.
    session.go_to_stage(AssistantStage.STAGE_4_SPACE_EDITING)
    sid0 = sp_after[0].space_id
    neighbor_before = sp_after[1].polygon_normalized
    assert session.move_space_vertex(sid0, 0, (190.0, 455.0)) is True
    # Vecina mantiene sus vértices intactos.
    neighbor_after = [p.space for p in erow.to_space_proposals() if p.space.space_id == sp_after[1].space_id][0]
    assert neighbor_after.polygon_normalized == neighbor_before


def test_step5_safe_save_no_empty_no_autoconfirm_no_errors_and_phase345(tmp_path: Path) -> None:
    img = _make_lot_image()
    out_yaml = tmp_path / "safe_cam.yaml"
    session = AssistantSession(img, "cam_safe", out_yaml, draft_dir=tmp_path)
    session.go_to_stage(AssistantStage.STAGE_2_CALIBRATION)

    # Añadir 1 plaza válida observada, 1 reconstruida (revisión) y 1 con ERROR.
    valid_sp = ParkingSpace("V01", "cam_safe", ((0.2, 0.3), (0.35, 0.3), (0.35, 0.55), (0.2, 0.55)), (1280, 720), origin=SpaceOrigin.OBSERVED)
    recon_sp = ParkingSpace("R01", "cam_safe", ((0.4, 0.3), (0.55, 0.3), (0.55, 0.55), (0.4, 0.55)), (1280, 720), origin=SpaceOrigin.RECONSTRUCTED)
    bad_sp = ParkingSpace("E01", "cam_safe", ((0.7, 0.3), (0.7, 0.3), (0.71, 0.31), (0.7, 0.31)), (1280, 720), origin=SpaceOrigin.OBSERVED)

    session.standalone_proposals = [
        SpaceProposal(valid_sp, ProposalStatus.PROPOSED, 0.85, validation_severity=ValidationSeverity.VALID),
        SpaceProposal(recon_sp, ProposalStatus.PROPOSED, 0.55, validation_severity=ValidationSeverity.VALID),
        SpaceProposal(bad_sp, ProposalStatus.INVALID, 0.1, validation_severity=ValidationSeverity.ERROR),
    ]

    buckets = session.classify_save_buckets()
    assert [s.space_id for s in buckets["ready"]] == ["V01"]
    assert [p.space.space_id for p in buckets["review"]] == ["R01"]
    assert [p.space.space_id for p in buckets["conflicts"]] == ["E01"]

    # Guardar sin haber pulsado "Confirmar todas": guarda V01 (no 0!), omite R01 y E01.
    saved = session.save_draft(include_pending=False, include_ready_auto=True)
    reloaded = load_camera_geometry(saved)
    assert [s.space_id for s in reloaded.spaces] == ["V01"]

    # Compatibilidad Fases 3, 4 y 5.
    mapper = CoordinateMapper(reloaded.calibration)
    _ = mapper.image_to_plane([(640.0, 360.0)])
    _ = evaluate_geometric_visibility(reloaded.spaces[0], reloaded.calibration)
    _ = evaluate_perspective(reloaded.spaces[0], reloaded.reference_resolution)
    _ = OccupancyEngine(OccupancyConfig(), [reloaded], {})


def test_wizard_copy_has_no_internal_jargon() -> None:
    forbidden = ("SearchROI", "P1..P4", "Homografía", "ARBITRARIO", "M5", "YAML", "DIVIDER")
    for st, cp in STEP_COPY.items():
        combined = " ".join([cp.title, cp.guiding_question, *cp.instruction_lines, cp.canvas_banner_hint])
        for term in forbidden:
            assert term not in combined, f"Jerga '{term}' encontrada en {st}"
