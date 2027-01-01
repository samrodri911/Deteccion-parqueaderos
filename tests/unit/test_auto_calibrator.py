"""Pruebas unitarias de la Etapa I: calibración proyectiva asistida (R2)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from app.calibration.auto_calibrator import (
    InteractiveCalibrationGrid,
    build_parallelogram_plane_points,
    estimate_auto_calibration,
)
from app.calibration.calibration_models import ReferencePlaneSpec
from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.enums import PlaneUnit
from app.common.exceptions import CalibrationError
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    load_camera_geometry,
    save_camera_geometry,
)
from app.geometry.line_detector import (
    DetectedLineSegment,
    LineDetectionResult,
    LineStructureRole,
)
from app.geometry.line_filtering import (
    ConfidenceTier,
    PerspectiveLineFamily,
    PhotometricProfileKind,
)


def _seg(
    sid: int,
    p1: tuple[float, float],
    p2: tuple[float, float],
    family_id: int,
    role: LineStructureRole,
) -> DetectedLineSegment:
    length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
    ang = float(np.degrees(np.arctan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0)
    return DetectedLineSegment(
        segment_id=sid,
        p1_px=p1,
        p2_px=p2,
        length_px=length,
        angle_deg=ang,
        midpoint_px=(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])),
        strength=0.9,
        role=role,
        family_id=family_id,
        method="lsd",
        photometric_score=0.9,
        confidence=0.85,
        confidence_tier=ConfidenceTier.HIGH,
        profile_kind=PhotometricProfileKind.PAINT_RIDGE,
    )


def _make_synthetic_perspective_lines() -> LineDetectionResult:
    """Genera 2 familias de rectas del suelo convergentes a VP reales + 1 familia vertical."""
    src_quad = np.array(
        [[260.0, 260.0], [1020.0, 260.0], [1200.0, 660.0], [80.0, 660.0]],
        dtype=np.float32,
    )
    dst_quad = np.array(
        [[0.0, 0.0], [10.0, 0.0], [10.0, 6.0], [0.0, 6.0]],
        dtype=np.float32,
    )
    H_inv = cv2.getPerspectiveTransform(dst_quad, src_quad)

    def proj(u: float, v: float) -> tuple[float, float]:
        p = H_inv @ np.array([u, v, 1.0], dtype=np.float64)
        return (float(p[0] / p[2]), float(p[1] / p[2]))

    segments: list[DetectedLineSegment] = []
    sid = 0
    fam0_ids: list[int] = []
    for v in (0.0, 2.0, 4.0, 6.0):
        segments.append(_seg(sid, proj(0.2, v), proj(9.8, v), 0, LineStructureRole.ROW_RAIL_CANDIDATE))
        fam0_ids.append(sid)
        sid += 1

    fam1_ids: list[int] = []
    for u in (0.5, 2.5, 4.5, 6.5, 8.5):
        segments.append(_seg(sid, proj(u, 0.2), proj(u, 5.8), 1, LineStructureRole.DIVIDER_CANDIDATE))
        fam1_ids.append(sid)
        sid += 1

    # Postes verticales que NO deben usarse como familia terrestre.
    fam2_ids: list[int] = []
    for x in (140.0, 640.0, 1140.0):
        segments.append(_seg(sid, (x, 40.0), (x + 2.0, 400.0), 2, LineStructureRole.OTHER_GUIDE))
        fam2_ids.append(sid)
        sid += 1

    vp_v_h = H_inv @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    vp_v_px = (float(vp_v_h[0] / vp_v_h[2]), float(vp_v_h[1] / vp_v_h[2]))

    families = (
        PerspectiveLineFamily(
            family_id=0,
            vanishing_point_homog=(1.0, 0.0, 0.0),
            vanishing_point_px=None,
            member_segment_ids=tuple(fam0_ids),
            total_weight_px=2000.0,
            mean_angle_deg=0.0,
            angle_spread_deg=1.0,
        ),
        PerspectiveLineFamily(
            family_id=1,
            vanishing_point_homog=tuple(map(float, vp_v_h / np.linalg.norm(vp_v_h))),
            vanishing_point_px=vp_v_px,
            member_segment_ids=tuple(fam1_ids),
            total_weight_px=1500.0,
            mean_angle_deg=72.0,
            angle_spread_deg=18.0,
        ),
        PerspectiveLineFamily(
            family_id=2,
            vanishing_point_homog=(0.0, 1.0, 0.0),
            vanishing_point_px=None,
            member_segment_ids=tuple(fam2_ids),
            total_weight_px=1080.0,
            mean_angle_deg=89.8,
            angle_spread_deg=0.5,
        ),
    )
    return LineDetectionResult(
        segments=tuple(segments),
        dominant_angles_deg=(0.0, 72.0, 89.8),
        intersections_px=(),
        elapsed_ms=10.0,
        method="lsd",
        raw_count=len(segments),
        merged_count=len(segments),
        families=families,
    )


def test_auto_calibration_recovers_ground_families_and_roundtrips_yaml(tmp_path: Path) -> None:
    line_res = _make_synthetic_perspective_lines()
    prop = estimate_auto_calibration(line_res, "cam_syn", (1280, 720))

    assert not prop.abstained
    assert prop.selected_family_ids == (0, 1)
    assert prop.calibration.is_valid
    assert prop.calibration.plane_spec.unit == PlaneUnit.ARBITRARY
    assert prop.horizon_roll_deg is not None and abs(prop.horizon_roll_deg) < 2.0
    assert any("vertical" in r for r in prop.rejected_family_reasons)

    for x, y in prop.quad_px:
        assert 0.0 <= x <= 1280.0 and 0.0 <= y <= 720.0

    out_yaml = tmp_path / "auto_cal.yaml"
    save_camera_geometry(
        CameraGeometryConfig(
            camera_id="cam_syn",
            reference_resolution=(1280, 720),
            calibration=prop.calibration,
        ),
        out_yaml,
    )
    reloaded = load_camera_geometry(out_yaml)
    assert reloaded.calibration is not None and reloaded.calibration.is_valid
    mapper = CoordinateMapper(reloaded.calibration)
    pt_plane = mapper.image_to_plane([(640.0, 460.0)])[0]
    assert np.all(np.isfinite(pt_plane))


def test_auto_calibration_abstains_honestly_with_single_family() -> None:
    line_res = _make_synthetic_perspective_lines()
    only_one = LineDetectionResult(
        segments=tuple(s for s in line_res.segments if s.family_id == 0),
        dominant_angles_deg=(0.0,),
        intersections_px=(),
        elapsed_ms=5.0,
        method="lsd",
        raw_count=4,
        merged_count=4,
        families=(line_res.families[0],),
    )
    prop = estimate_auto_calibration(only_one, "cam_one", (1280, 720))
    assert prop.abstained is True
    assert prop.confidence_tier == ConfidenceTier.LOW
    assert prop.calibration.is_valid


def test_interactive_grid_controls_and_metric_guard() -> None:
    line_res = _make_synthetic_perspective_lines()
    prop = estimate_auto_calibration(line_res, "cam_grid", (1280, 720))
    grid = InteractiveCalibrationGrid(prop)

    with pytest.raises(CalibrationError):
        estimate_auto_calibration(
            line_res,
            "cam_grid",
            (1280, 720),
            plane_spec=ReferencePlaneSpec(900, 600, unit=PlaneUnit.METERS),
        )

    ang_res = grid.set_stall_angle(60.0)
    assert ang_res.accepted_change
    assert grid.stall_angle_deg == pytest.approx(60.0)
    assert ang_res.calibration is not None and ang_res.calibration.is_valid

    c0_before = grid.quad_px[0]
    move_res = grid.move_corner(0, (c0_before[0] + 15.0, c0_before[1] + 10.0))
    assert move_res.accepted_change
    assert grid.quad_px[0][0] == pytest.approx(c0_before[0] + 15.0)

    edge_res = grid.move_edge(1, (8.0, 0.0))
    assert edge_res.accepted_change

    grid_lines = grid.project_grid_lines(nx=6, ny=4)
    assert len(grid_lines) >= 10
    blank = np.full((720, 1280, 3), 50, dtype=np.uint8)
    preview = grid.render_rectified_preview(blank, (400, 260))
    assert preview.shape == (260, 400, 3)

    reset_res = grid.reset_to_auto()
    assert reset_res.accepted_change
    assert grid.quad_px == prop.quad_px
    assert grid.stall_angle_deg == pytest.approx(90.0)

    pts_diag = build_parallelogram_plane_points(ReferencePlaneSpec(900, 600), 0.12, 60.0)
    assert len(pts_diag) == 4
    assert pts_diag[0][0] != pts_diag[3][0]
