"""Pruebas unitarias para proyección de TrackedVehicle y relaciones geométricas."""

import pytest

from app.calibration.calibration_models import (
    CalibrationStatus,
    CameraCalibration,
    ReferencePlaneSpec,
    default_destination_quad,
)
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import CalibrationError
from app.geometry.parking_space import ParkingSpace
from app.geometry.spatial_analyzer import analyze_vehicle_relations
from app.tracking.tracking_models import TrackState, TrackedVehicle


def _identity_calibration(camera_id: str = "cam_01") -> CameraCalibration:
    img_pts = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0)]
    spec = ReferencePlaneSpec(output_width=1000, output_height=500)
    return calibrate_camera(
        camera_id=camera_id,
        reference_resolution=(1000, 500),
        image_points=img_pts,
        plane_points=default_destination_quad(1000, 500),
        plane_spec=spec,
    )


def test_transform_vehicle_uses_bottom_center_and_preserves_original() -> None:
    mapper = CoordinateMapper(_identity_calibration("cam_01"))
    vehicle = TrackedVehicle(
        track_id=7,
        camera_id="cam_01",
        class_id=2,
        class_name="car",
        confidence=0.91,
        bbox=(200.0, 100.0, 300.0, 300.0),  # center=(250, 200), bottom_center=(250, 300)
        frame_id=42,
        timestamp=1234.5,
        frame_resolution=(1000, 500),
        track_state=TrackState.ACTIVE,
    )

    projected = mapper.transform_vehicle(vehicle)
    assert projected.track_id == 7
    assert projected.camera_id == "cam_01"
    assert projected.frame_id == 42
    assert projected.timestamp == 1234.5
    assert projected.original_bottom_center == (250.0, 300.0)
    assert projected.plane_position[0] == pytest.approx(250.0, abs=1e-2)
    assert projected.plane_position[1] == pytest.approx(300.0, abs=1e-2)
    assert projected.within_plane_bounds is True
    # TrackedVehicle original intacto
    assert vehicle.bottom_center == (250.0, 300.0)


def test_transform_vehicle_rejects_mismatched_camera_and_invalid_calibration() -> None:
    mapper = CoordinateMapper(_identity_calibration("cam_01"))
    wrong_cam = TrackedVehicle(
        track_id=1,
        camera_id="cam_02",
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(10.0, 10.0, 100.0, 100.0),
        frame_id=0,
        timestamp=0.0,
        frame_resolution=(1000, 500),
        track_state=TrackState.ACTIVE,
    )
    with pytest.raises(CalibrationError):
        mapper.transform_vehicle(wrong_cam)

    invalid_cal = CameraCalibration(
        camera_id="cam_01",
        reference_resolution=(1000, 500),
        image_points_normalized=(),
        plane_points=(),
        plane_spec=ReferencePlaneSpec(1000, 500),
        homography_matrix=None,
        inverse_homography_matrix=None,
        status=CalibrationStatus.INVALID,
    )
    with pytest.raises(CalibrationError):
        CoordinateMapper(invalid_cal)


def test_analyze_vehicle_relations_distinguishes_inside_and_boundary() -> None:
    mapper = CoordinateMapper(_identity_calibration("cam_01"))
    # S01 ocupa X=[100..400], Y=[200..400] en plano; S02 ocupa X=[400..700], Y=[200..400]
    s1 = ParkingSpace("S01", "cam_01", ((0.1, 0.4), (0.4, 0.4), (0.4, 0.8), (0.1, 0.8)), (1000, 500))
    s2 = ParkingSpace("S02", "cam_01", ((0.4, 0.4), (0.7, 0.4), (0.7, 0.8), (0.4, 0.8)), (1000, 500))
    s_off = ParkingSpace("S03", "cam_01", ((0.7, 0.4), (0.9, 0.4), (0.9, 0.8), (0.7, 0.8)), (1000, 500), enabled=False)

    # Vehículo con bottom_center=(250, 300) dentro de S01 y bbox que también pisa S02
    vehicle = TrackedVehicle(
        track_id=1,
        camera_id="cam_01",
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(50.0, 150.0, 450.0, 300.0),
        frame_id=1,
        timestamp=0.1,
        frame_resolution=(1000, 500),
        track_state=TrackState.ACTIVE,
    )
    pv = mapper.transform_vehicle(vehicle)
    relations = analyze_vehicle_relations(pv, [s1, s2, s_off], mapper=mapper)
    assert len(relations) == 2  # S03 deshabilitado no se incluye

    by_id = {r.space_id: r for r in relations}
    assert by_id["S01"].point_inside is True
    assert by_id["S01"].distance_to_space == pytest.approx(0.0)
    assert by_id["S02"].point_inside is False
    assert by_id["S02"].distance_to_space > 0.0
    assert by_id["S02"].bbox_intersection_area is not None and by_id["S02"].bbox_intersection_area > 0.0
