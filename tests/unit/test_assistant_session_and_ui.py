"""Pruebas unitarias headless de AssistantSession y ui_widgets (Etapa IV)."""

from pathlib import Path

import cv2
import numpy as np

from app.geometry.assistant_session import (
    AssistantSession,
    AssistantStage,
    EditingTool,
)
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.parking_space import ZoneType
from app.visualization.assistant_annotator import VisualAnnotationAssistant


def _make_painted_parking_image(w: int = 960, h: int = 540) -> np.ndarray:
    """Genera un fotograma sintético con asfalto oscuro y líneas blancas claras."""
    img = np.full((h, w, 3), 55, dtype=np.uint8)
    # Rieles horizontales.
    cv2.line(img, (120, 220), (840, 220), (235, 235, 235), 4)
    cv2.line(img, (120, 360), (840, 360), (235, 235, 235), 4)
    # 6 divisores verticales.
    for x in (140, 270, 400, 530, 660, 790):
        cv2.line(img, (x, 220), (x, 360), (235, 235, 235), 4)
    return img


def test_assistant_mouse_only_five_stage_workflow(tmp_path: Path) -> None:
    img = _make_painted_parking_image()
    out_yaml = tmp_path / "draft_cam.yaml"
    session = AssistantSession(
        reference_image=img,
        camera_id="cam_ui_test",
        output_yaml=out_yaml,
        draft_dir=tmp_path / "drafts",
    )
    ui = VisualAnnotationAssistant(session)

    # Render Etapa 1 y clic en "Siguiente: Calibrar ->" (sin teclado).
    canvas1 = ui.render()
    assert canvas1.ndim == 3
    btn_s1 = [b for b in ui.registry._buttons if b.button_id == "s1:next"][0]
    cx, cy = (btn_s1.rect[0] + btn_s1.rect[2]) // 2, (btn_s1.rect[1] + btn_s1.rect[3]) // 2
    ui.handle_mouse(cv2.EVENT_LBUTTONDOWN, cx, cy, 0)
    assert session.stage == AssistantStage.STAGE_2_CALIBRATION
    assert session.split_view_enabled is True
    assert session.calibration is not None and session.calibration.is_valid

    # Render Etapa 2 (con vista dividida) y clic en "Siguiente: Detectar Filas ->".
    canvas2 = ui.render()
    assert canvas2.shape[1] > canvas1.shape[1]
    btn_s2 = [b for b in ui.registry._buttons if b.button_id == "s2:next"][0]
    ui.handle_mouse(cv2.EVENT_LBUTTONDOWN, (btn_s2.rect[0] + btn_s2.rect[2]) // 2, (btn_s2.rect[1] + btn_s2.rect[3]) // 2, 0)
    assert session.stage == AssistantStage.STAGE_3_ROW_DETECTION

    # Render Etapa 3 y clic en "Generar Plazas ->".
    ui.render()
    btn_s3 = [b for b in ui.registry._buttons if b.button_id == "s3:next"][0]
    ui.handle_mouse(cv2.EVENT_LBUTTONDOWN, (btn_s3.rect[0] + btn_s3.rect[2]) // 2, (btn_s3.rect[1] + btn_s3.rect[3]) // 2, 0)
    assert session.stage == AssistantStage.STAGE_4_SPACE_EDITING

    # Añadir una plaza proyectiva con SmartQuad (1 arrastre).
    ui.render()
    btn_q = [b for b in ui.registry._buttons if b.button_id == "s4:tool_quad"][0]
    ui.handle_mouse(cv2.EVENT_LBUTTONDOWN, (btn_q.rect[0] + btn_q.rect[2]) // 2, (btn_q.rect[1] + btn_q.rect[3]) // 2, 0)
    assert session.tool == EditingTool.SMART_QUAD
    prop, label = session.create_smart_quad((200.0, 400.0), (320.0, 480.0))
    assert prop is not None and len(label) > 0

    # Añadir una zona de exclusión en borrador y probar Undo/Redo.
    z = session.add_ground_zone(
        ZoneType.DRIVING_LANE,
        [(100.0, 480.0), (800.0, 480.0), (800.0, 520.0), (100.0, 520.0)],
    )
    assert z is not None and len(session.zones) == 1
    assert session.undo() is True and len(session.zones) == 0
    assert session.redo() is True and len(session.zones) == 1

    # Etapa 5: aceptar todas las válidas y guardar borrador YAML.
    ui.render()
    btn_s4 = [b for b in ui.registry._buttons if b.button_id == "s4:next"][0]
    ui.handle_mouse(cv2.EVENT_LBUTTONDOWN, (btn_s4.rect[0] + btn_s4.rect[2]) // 2, (btn_s4.rect[1] + btn_s4.rect[3]) // 2, 0)
    assert session.stage == AssistantStage.STAGE_5_REVIEW_AND_SAVE
    ui.render()
    btn_acc = [b for b in ui.registry._buttons if b.button_id == "s5:accept_all"][0]
    ui.handle_mouse(cv2.EVENT_LBUTTONDOWN, (btn_acc.rect[0] + btn_acc.rect[2]) // 2, (btn_acc.rect[1] + btn_acc.rect[3]) // 2, 0)
    assert len(session.accepted_spaces) >= 1

    btn_save = [b for b in ui.registry._buttons if b.button_id == "s5:save"][0]
    ui.handle_mouse(cv2.EVENT_LBUTTONDOWN, (btn_save.rect[0] + btn_save.rect[2]) // 2, (btn_save.rect[1] + btn_save.rect[3]) // 2, 0)
    assert out_yaml.is_file()
    assert session.telemetry.key_presses == 0
    assert session.telemetry.clicks >= 5

    reloaded = load_camera_geometry(out_yaml)
    assert reloaded.calibration is not None and reloaded.calibration.is_valid
    assert len(reloaded.spaces) == len(session.accepted_spaces)
    assert len(reloaded.zones) == 1


def test_assistant_blocks_canonical_overwrite(tmp_path: Path) -> None:
    img = _make_painted_parking_image()
    canonical_target = Path("data/configurations/parking_005_geometry.yaml")
    safe_dir = tmp_path / "safe_drafts"
    session = AssistantSession(
        reference_image=img,
        camera_id="parking_005",
        output_yaml=canonical_target,
        allow_canonical_overwrite=False,
        draft_dir=safe_dir,
    )
    saved = session.save_draft(include_pending=False)
    assert saved.resolve().parent == safe_dir.resolve()
    assert saved.resolve() != canonical_target.resolve()
