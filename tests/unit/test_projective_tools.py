"""Pruebas unitarias de la Etapa III: divisores compartidos, SmartQuad y propagación +N."""

import math

import pytest
from shapely.geometry import Polygon

from app.calibration.calibration_models import ReferencePlaneSpec, destination_quad_with_margin
from app.calibration.camera_calibrator import calibrate_camera
from app.geometry.line_detector import DetectedLineSegment, LineStructureRole
from app.geometry.line_filtering import ConfidenceTier, PhotometricProfileKind
from app.geometry.projective_tools import (
    EditableRowModel,
    SharedDividerCut,
    SmartProjectiveQuad,
    propagate_quad_in_perspective,
)
from app.geometry.snapping import compute_edge_snap
from app.geometry.spatial_analyzer import validate_spaces


def _make_cal():
    return calibrate_camera(
        camera_id="cam_proj",
        reference_resolution=(1280, 720),
        image_points=[(280.0, 220.0), (1000.0, 220.0), (1220.0, 680.0), (60.0, 680.0)],
        plane_points=destination_quad_with_margin(800.0, 500.0, 50.0, 50.0),
        plane_spec=ReferencePlaneSpec(900, 600),
    )


def test_editable_row_model_shared_dividers_zero_overlap() -> None:
    model = EditableRowModel(
        row_id="R1",
        camera_id="cam_proj",
        reference_resolution=(1280, 720),
        front_rail_px=((200.0, 420.0), (800.0, 420.0)),
        back_rail_px=((240.0, 280.0), (760.0, 280.0)),
        divider_cuts=[
            SharedDividerCut(0.0, 0.0),
            SharedDividerCut(0.33, 0.33),
            SharedDividerCut(0.66, 0.66),
            SharedDividerCut(1.0, 1.0),
        ],
    )
    spaces_init = model.to_parking_spaces()
    assert len(spaces_init) == 3
    rep0 = validate_spaces(spaces_init)
    assert rep0.is_valid and len(rep0.overlaps) == 0

    # Mover divisor interior 1 -> ajusta simultáneamente R1_01 y R1_02.
    out = model.move_divider(1, (450.0, 350.0))
    assert out.changed
    spaces_moved = model.to_parking_spaces()
    assert len(spaces_moved) == 3
    rep1 = validate_spaces(spaces_moved)
    assert rep1.is_valid and len(rep1.overlaps) == 0
    # Vértice compartido exacto entre R1_01 y R1_02.
    assert spaces_moved[0].polygon_normalized[1] == spaces_moved[1].polygon_normalized[0]
    assert spaces_moved[0].polygon_normalized[2] == spaces_moved[1].polygon_normalized[3]

    # Insertar y eliminar divisor.
    ins_idx = model.insert_divider_at((680.0, 350.0))
    assert ins_idx is not None
    assert len(model.to_parking_spaces()) == 4
    assert model.remove_divider(ins_idx) is True
    assert len(model.to_parking_spaces()) == 3
    assert len(validate_spaces(model.to_parking_spaces()).overlaps) == 0


def test_smart_projective_quad_and_edge_snap() -> None:
    cal = _make_cal()
    tool = SmartProjectiveQuad(calibration=cal, oblique_angle_deg=90.0)
    res = tool.build_from_drag((360.0, 340.0), (560.0, 520.0), (1280, 720))
    assert res.is_valid
    assert res.constraint_mode == "homography"
    assert "Homografía" in res.active_constraint_label_es

    # Edge snap hacia una línea vertical cercana.
    seg = DetectedLineSegment(
        segment_id=7,
        p1_px=(404.0, 300.0),
        p2_px=(404.0, 560.0),
        length_px=260.0,
        angle_deg=90.0,
        midpoint_px=(404.0, 430.0),
        strength=0.9,
        role=LineStructureRole.DIVIDER_CANDIDATE,
        family_id=0,
        method="lsd",
        confidence_tier=ConfidenceTier.HIGH,
        profile_kind=PhotometricProfileKind.PAINT_RIDGE,
    )
    snap = compute_edge_snap((400.0, 340.0), (400.0, 520.0), [seg], zoom_scale=1.0)
    assert snap.snapped is True
    assert snap.p1_px[0] == pytest.approx(404.0, abs=0.5)


def test_propagate_quad_in_perspective_foreshortens_monotonically() -> None:
    cal = _make_cal()
    # Semilla cercana a la cámara y propagación hacia el horizonte (y decrece).
    seed = ((400.0, 620.0), (580.0, 620.0), (560.0, 540.0), (410.0, 540.0))
    # Propagación sin calibración -> abstención honesta.
    abst = propagate_quad_in_perspective(
        seed, (500.0, 260.0), calibration=None, camera_id="cam_proj", resolution=(1280, 720)
    )
    assert abst.abstained is True and abst.count == 0

    # Propagación hacia el lado derecho con calibración válida.
    prop = propagate_quad_in_perspective(
        seed, (1080.0, 580.0), calibration=cal, camera_id="cam_proj", resolution=(1280, 720)
    )
    assert not prop.abstained
    assert prop.count >= 2
    assert all(Polygon(p.space.to_pixel_polygon()).is_valid for p in prop.proposals)

    # Propagación hacia el horizonte (eje Y de la semilla): el área en px decrece.
    seed_col = ((500.0, 640.0), (740.0, 640.0), (720.0, 560.0), (520.0, 560.0))
    # Girar vértices para que el eje lateral vaya hacia arriba (hacia el horizonte).
    seed_rot = (seed_col[1], seed_col[2], seed_col[3], seed_col[0])
    prop_far = propagate_quad_in_perspective(
        seed_rot, (620.0, 260.0), calibration=cal, camera_id="cam_proj", resolution=(1280, 720)
    )
    assert prop_far.count >= 2
    areas = [Polygon(p.space.to_pixel_polygon()).area for p in prop_far.proposals]
    assert areas[0] > areas[-1]
    assert math.isfinite(areas[-1])
