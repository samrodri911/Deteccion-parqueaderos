"""Pruebas de regresión para creación, selección, edición, zoom/pan y Undo/Redo de filas (R2/R7)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.common.exceptions import GeometryError
from app.geometry.assistant_session import AssistantSession, AssistantStage
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.spatial_analyzer import validate_spaces
from app.services.calibration_service import CalibrationService
from app.services.persistence import AppPersistence
from app.common.enums import SourceType
from app.visualization.assistant_annotator import VisualAnnotationAssistant
from app.visualization.viewport import Viewport2D


def _make_blank_lot(w: int = 1280, h: int = 720) -> np.ndarray:
    img = np.full((h, w, 3), 55, dtype=np.uint8)
    cv2.line(img, (180, 260), (1080, 260), (235, 235, 235), 4)
    cv2.line(img, (180, 440), (1080, 440), (235, 235, 235), 4)
    for x in (200, 380, 560, 740, 920, 1060):
        cv2.line(img, (x, 260), (x, 440), (235, 235, 235), 4)
    return img


def test_manual_row_creation_persists_across_step3_and_step4(tmp_path: Path) -> None:
    session = AssistantSession(_make_blank_lot(), "cam_m", tmp_path / "m.yaml", draft_dir=tmp_path)
    session.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)

    model = session.add_manual_row_band(
        ((200.0, 500.0), (800.0, 500.0)),
        ((200.0, 380.0), (800.0, 380.0)),
        expected_count=4,
    )
    assert model.row_id == "M1"
    # Debe aparecer INMEDIATAMENTE en row_detection y active_row_ids (Paso 3).
    assert session.row_detection is not None
    assert any(r.row_id == "M1" for r in session.row_detection.rows)
    assert "M1" in session.active_row_ids
    assert session.selected_row_id == "M1"

    # Al avanzar al Paso 4, NO debe borrarse ni perder su conteo.
    session.go_to_stage(AssistantStage.STAGE_4_SPACE_EDITING)
    m_after = next((r for r in session.editable_rows if r.row_id == "M1"), None)
    assert m_after is not None
    assert len(m_after.to_parking_spaces()) == 4
    assert len(validate_spaces(m_after.to_parking_spaces()).overlaps) == 0


def test_manual_row_rejects_degenerate_rails_with_clear_error(tmp_path: Path) -> None:
    session = AssistantSession(_make_blank_lot(), "cam_deg", tmp_path / "d.yaml", draft_dir=tmp_path)
    with pytest.raises(GeometryError):
        session.add_manual_row_band(((100.0, 100.0), (105.0, 100.0)), ((100.0, 200.0), (105.0, 200.0)))
    with pytest.raises(GeometryError):
        session.add_manual_row_band(((100.0, 200.0), (500.0, 200.0)), ((100.0, 202.0), (500.0, 202.0)))


def test_full_row_editing_translate_corners_bend_dividers_slant_flip_and_delete(tmp_path: Path) -> None:
    session = AssistantSession(_make_blank_lot(), "cam_ed", tmp_path / "ed.yaml", draft_dir=tmp_path)
    model = session.add_manual_row_band(
        ((200.0, 500.0), (800.0, 500.0)),
        ((200.0, 350.0), (800.0, 350.0)),
        expected_count=4,
    )
    rid = model.row_id
    c0 = model.center_px()

    # Mover fila completa
    session.push_undo()
    assert session.translate_row(rid, (30.0, -20.0)) is True
    c1 = model.center_px()
    assert c1[0] == pytest.approx(c0[0] + 30.0, abs=1.0)
    assert c1[1] == pytest.approx(c0[1] - 20.0, abs=1.0)

    # Mover extremo (perspectiva)
    assert session.move_row_corner(rid, "b1", (850.0, 310.0)) is True
    assert model.back_rail_points_px[-1] == pytest.approx((850.0, 310.0), abs=1.0)

    # Añadir curvatura en riel frontal (fila no perfectamente recta)
    assert session.move_row_corner(rid, "f_bend", (530.0, 515.0)) is True
    assert len(model.front_rail_points_px) == 3

    # Añadir y quitar divisor compartido
    assert session.insert_row_divider(rid, (420.0, 420.0)) is True
    assert len(model.to_parking_spaces()) == 5
    assert len(validate_spaces(model.to_parking_spaces()).overlaps) == 0
    assert session.remove_row_divider(rid, 1) is True
    assert len(model.to_parking_spaces()) == 4

    # Inclinar divisores e invertir frente/fondo
    t_back_before = model.divider_cuts[1].t_back
    assert session.slant_row_dividers(rid, 0.05) is True
    assert model.divider_cuts[1].t_back != t_back_before
    front_before = model.front_rail_points_px
    assert session.flip_row_orientation(rid) is True
    assert model.back_rail_points_px == front_before

    # Cambiar número de espacios (de 4 a 6) y verificar consistencia Paso 3 -> Paso 4
    assert session.set_row_stall_count(rid, 6) == 6
    session.generate_editable_rows()
    assert len(session._find_editable_row(rid).to_parking_spaces()) == 6

    # Eliminar fila y recuperar con Deshacer / Rehacer
    assert session.delete_row(rid) is True
    assert session._find_editable_row(rid) is None
    assert session.undo() is True
    assert session._find_editable_row(rid) is not None
    assert session.redo() is True
    assert session._find_editable_row(rid) is None


def test_opencv_windows_mousewheel_and_esc_cancel(tmp_path: Path) -> None:
    session = AssistantSession(_make_blank_lot(), "cam_ui", tmp_path / "ui.yaml", draft_dir=tmp_path)
    ui = VisualAnnotationAssistant(session)
    ui.render()

    # Simular rueda arriba (+120 << 16) y rueda abajo (-120 << 16 sin signo en Windows)
    z0 = ui.viewport.zoom
    fx, fy, fw, fh = ui.layout.fitted_rect
    cx, cy = fx + fw // 2, fy + fh // 2
    ui.handle_mouse(cv2.EVENT_MOUSEWHEEL, cx, cy, 120 << 16)
    z_in = ui.viewport.zoom
    assert z_in > z0
    unsigned_neg = ((-120) & 0xFFFF) << 16
    ui.handle_mouse(cv2.EVENT_MOUSEWHEEL, cx, cy, unsigned_neg)
    assert ui.viewport.zoom < z_in

    # ESC debe cancelar subherramienta de creación manual sin cerrar la ventana
    session.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)
    ui._manual_row_step = 1
    keep_open = ui.handle_key(27)
    assert keep_open is True
    assert ui._manual_row_step == 0


def test_calibration_service_row_actions_roundtrip(tmp_path: Path) -> None:
    img_path = tmp_path / "lot.jpg"
    cv2.imwrite(str(img_path), _make_blank_lot())
    # Usar video corto sintético para SourceType.VIDEO_FILE
    vid_path = tmp_path / "lot.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (1280, 720))
    for _ in range(5):
        writer.write(_make_blank_lot())
    writer.release()

    repo = AppPersistence(state_dir=tmp_path / "state")
    inst = repo.create_installation("Test Inst")
    cam = repo.create_camera(
        installation_id=inst.installation_id,
        name="Cam Test",
        source_type=SourceType.VIDEO_FILE,
        raw_source=str(vid_path),
        width=1280,
        height=720,
        fps=10.0,
    )
    svc = CalibrationService(repo)
    st = svc.start_or_get(cam.camera_id)
    assert st.step_number == 1

    st3 = svc.apply_action(cam.camera_id, "set_stage", {"stage": "row_detection"})
    assert st3.step_number == 3

    st_add = svc.apply_action(
        cam.camera_id,
        "add_manual_row",
        {
            "front_rail_px": [[200, 500], [800, 500]],
            "back_rail_px": [[200, 360], [800, 360]],
            "expected_count": 4,
        },
    )
    manual = [r for r in st_add.detected_rows if r.is_manual]
    assert len(manual) == 1
    rid = manual[0].row_id
    assert len(manual[0].preview_polygons_px) == 4

    st_cnt = svc.apply_action(cam.camera_id, "set_row_stall_count", {"row_id": rid, "count": 5})
    assert [r for r in st_cnt.detected_rows if r.row_id == rid][0].estimated_stall_count == 5

    st_save = svc.apply_action(cam.camera_id, "save", {"include_pending": True})
    assert st_save.saved_yaml_path is not None
    reloaded = load_camera_geometry(st_save.saved_yaml_path)
    assert len(reloaded.spaces) == 5


def test_calibration_service_add_divider_auto_detects_row(tmp_path: Path) -> None:
    vid_path = tmp_path / "lot2.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (1280, 720))
    for _ in range(5):
        writer.write(_make_blank_lot())
    writer.release()

    repo = AppPersistence(state_dir=tmp_path / "state")
    inst = repo.create_installation("Test Inst 2")
    cam = repo.create_camera(
        installation_id=inst.installation_id,
        name="Cam Test 2",
        source_type=SourceType.VIDEO_FILE,
        raw_source=str(vid_path),
        width=1280,
        height=720,
        fps=10.0,
    )
    svc = CalibrationService(repo)
    svc.start_or_get(cam.camera_id)
    svc.apply_action(cam.camera_id, "set_stage", {"stage": "row_detection"})
    st_add = svc.apply_action(
        cam.camera_id,
        "add_manual_row",
        {
            "front_rail_px": [[200, 500], [800, 500]],
            "back_rail_px": [[200, 360], [800, 360]],
            "expected_count": 3,
        },
    )
    rid = [r.row_id for r in st_add.detected_rows if r.is_manual][0]
    svc.apply_action(cam.camera_id, "set_stage", {"stage": "space_editing"})
    # Llamar add_row_divider sin row_id explícito: debe detectar la fila bajo point_px.
    st_div = svc.apply_action(
        cam.camera_id,
        "add_row_divider",
        {"row_id": "", "point_px": [300, 430]},
    )
    assert st_div.selected_row_id == rid
    erow = next(r for r in st_div.editable_rows if r.row_id == rid)
    assert erow.stall_count == 4
