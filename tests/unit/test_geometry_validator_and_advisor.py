"""Pruebas unitarias para M5 (validador configurable) y M6 (diagnósticos separados)."""

from app.calibration.calibration_advisor import (
    CalibrationAdvisorConfig,
    CalibrationIssueFlag,
    diagnose_camera_calibration,
)
from app.calibration.calibration_models import ReferencePlaneSpec, destination_quad_with_margin
from app.calibration.camera_calibrator import calibrate_camera
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.geometry_validator import (
    GeometryValidatorConfig,
    validate_geometry_detailed,
)
from app.geometry.parking_space import GroundZone, ParkingSpace, ValidationSeverity, ZoneType


def _good_calibration() -> object:
    spec = ReferencePlaneSpec(output_width=1000, output_height=600)
    return calibrate_camera(
        camera_id="cam_m6",
        reference_resolution=(1000, 600),
        image_points=[(100.0, 100.0), (900.0, 100.0), (900.0, 520.0), (100.0, 520.0)],
        plane_points=destination_quad_with_margin(800.0, 420.0, 100.0, 90.0),
        plane_spec=spec,
        validation_image_points=[(500.0, 310.0)],
        validation_plane_points=[(500.0, 300.0)],
    )


def test_advisor_separates_low_resolution_from_calibration_and_hull() -> None:
    cal = _good_calibration()
    # Plaza muy pequeña en píxeles (20x20 = 400 px²), pero dentro de una calibración válida.
    small_inside = ParkingSpace(
        space_id="TINY_IN",
        camera_id="cam_m6",
        polygon_normalized=((0.45, 0.45), (0.47, 0.45), (0.47, 0.483), (0.45, 0.483)),
        reference_resolution=(1000, 600),
    )
    # Plaza de buen tamaño, bien dibujada, pero fuera del convex hull de calibración.
    good_outside = ParkingSpace(
        space_id="GOOD_OUT",
        camera_id="cam_m6",
        polygon_normalized=((0.01, 0.15), (0.08, 0.15), (0.08, 0.35), (0.01, 0.35)),
        reference_resolution=(1000, 600),
    )
    cfg = CameraGeometryConfig(
        camera_id="cam_m6",
        reference_resolution=(1000, 600),
        calibration=cal,
        spaces=[small_inside, good_outside],
    )
    diag = diagnose_camera_calibration(
        cfg,
        CalibrationAdvisorConfig(
            min_effective_area_px2=900.0,
            min_effective_side_px=15.0,
            extrapolation_distance_norm_thresh=0.10,
        ),
    )
    by_id = {d.space_id: d for d in diag.space_diagnoses}

    # La plaza pequeña NO se etiqueta como error de calibración ni fuera del hull.
    tiny = by_id["TINY_IN"]
    assert CalibrationIssueFlag.INSUFFICIENT_EFFECTIVE_RESOLUTION in tiny.flags
    assert CalibrationIssueFlag.OUTSIDE_CALIBRATION_HULL not in tiny.flags
    assert CalibrationIssueFlag.HOMOGRAPHY_EXTRAPOLATION not in tiny.flags
    assert tiny.polygon_2d_valid is True

    # La plaza fuera del hull conserva polygon_2d_valid=True y se distingue de resolución.
    out = by_id["GOOD_OUT"]
    assert CalibrationIssueFlag.OUTSIDE_CALIBRATION_HULL in out.flags
    assert CalibrationIssueFlag.INSUFFICIENT_EFFECTIVE_RESOLUTION not in out.flags
    assert out.polygon_2d_valid is True


def test_validator_classifies_four_levels_without_mutating_spaces() -> None:
    s_valid = ParkingSpace(
        space_id="A01",
        camera_id="cam_v",
        polygon_normalized=((0.05, 0.2), (0.15, 0.2), (0.15, 0.4), (0.05, 0.4)),
        reference_resolution=(1000, 600),
    )
    s_warn_overlap_a = ParkingSpace(
        space_id="B01",
        camera_id="cam_v",
        polygon_normalized=((0.25, 0.2), (0.35, 0.2), (0.35, 0.4), (0.25, 0.4)),
        reference_resolution=(1000, 600),
    )
    s_warn_overlap_b = ParkingSpace(
        space_id="B02",
        camera_id="cam_v",
        polygon_normalized=((0.34, 0.2), (0.44, 0.2), (0.44, 0.4), (0.34, 0.4)),
        reference_resolution=(1000, 600),
    )
    s_err_self = ParkingSpace(
        space_id="C01",
        camera_id="cam_v",
        polygon_normalized=((0.6, 0.2), (0.7, 0.4), (0.7, 0.2), (0.6, 0.4)),
        reference_resolution=(1000, 600),
    )
    zone = GroundZone(
        zone_id="LANE_1",
        camera_id="cam_v",
        zone_type=ZoneType.DRIVING_LANE,
        polygon_normalized=((0.0, 0.7), (1.0, 0.7), (1.0, 0.9), (0.0, 0.9)),
        reference_resolution=(1000, 600),
    )
    cfg = CameraGeometryConfig(
        camera_id="cam_v",
        reference_resolution=(1000, 600),
        spaces=[s_valid, s_warn_overlap_a, s_warn_overlap_b, s_err_self],
        zones=[zone],
    )
    orig_poly = s_err_self.polygon_normalized
    report = validate_geometry_detailed(cfg, GeometryValidatorConfig())
    by_id = {s.space_id: s.status for s in report.space_summaries}

    assert report.overall_status == ValidationSeverity.ERROR
    assert by_id["A01"] == ValidationSeverity.VALID
    assert by_id["B01"] == ValidationSeverity.WARNING
    assert by_id["B02"] == ValidationSeverity.WARNING
    assert by_id["C01"] == ValidationSeverity.ERROR
    # Nunca muta polígonos originales.
    assert s_err_self.polygon_normalized == orig_poly
