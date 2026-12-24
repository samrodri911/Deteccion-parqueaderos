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


def test_estimated_ground_contact_points_and_diagonal_ratio() -> None:
    mapper = CoordinateMapper(_identity_calibration("cam_01"))
    # Dos espacios contiguos: S01 X=[100..300], S02 X=[300..500], Y=[200..400]
    s1 = ParkingSpace("S01", "cam_01", ((0.1, 0.4), (0.3, 0.4), (0.3, 0.8), (0.1, 0.8)), (1000, 500))
    s2 = ParkingSpace("S02", "cam_01", ((0.3, 0.4), (0.5, 0.4), (0.5, 0.8), (0.3, 0.8)), (1000, 500))

    # Vehículo cuyo borde inferior 25% pisa S01 pero 4 de 5 estimaciones caen en S02
    vehicle = TrackedVehicle(
        track_id=10,
        camera_id="cam_01",
        class_id=2,
        class_name="car",
        confidence=0.88,
        bbox=(260.0, 200.0, 420.0, 340.0),  # bottom_left_25=300, bc=340, br_75=380
        frame_id=3,
        timestamp=0.2,
        frame_resolution=(1000, 500),
        track_state=TrackState.ACTIVE,
    )
    pv = mapper.transform_vehicle(vehicle)
    assert len(pv.estimated_ground_contact_points) == 5
    assert pv.contact_projection_ratio == pytest.approx(1.0)
    assert pv.estimated_contact_centroid_plane is not None
    labels = {p.label for p in pv.estimated_ground_contact_points}
    assert {"bottom_left_25", "bottom_center", "bottom_right_75"}.issubset(labels)
    assert all(p.weight > 0.0 for p in pv.estimated_ground_contact_points)

    rels = {r.space_id: r for r in analyze_vehicle_relations(pv, [s1, s2], mapper=mapper)}
    assert rels["S02"].point_inside is True
    assert rels["S02"].contact_points_inside_ratio == pytest.approx(1.0)
    # bottom_left_25 está justo en x=300 (borde compartido) → covers() es True
    assert rels["S01"].contact_points_inside_ratio is not None
    assert rels["S01"].contact_points_inside_ratio < rels["S02"].contact_points_inside_ratio


def test_project_vehicles_reports_unprojectable_explicitly() -> None:
    import numpy as np

    # Homografía sintética controlada con línea de horizonte exacta en y = 250 (w = 0.01*y - 2.5).
    h_mat = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.01, -2.5]], dtype=np.float64)
    cal = CameraCalibration(
        camera_id="cam_h",
        reference_resolution=(1000, 500),
        image_points_normalized=((0.1, 0.6), (0.9, 0.6), (0.9, 0.9), (0.1, 0.9)),
        plane_points=default_destination_quad(1000, 500),
        plane_spec=ReferencePlaneSpec(output_width=1000, output_height=500),
        homography_matrix=h_mat,
        inverse_homography_matrix=np.linalg.inv(h_mat),
        status=CalibrationStatus.VALID,
    )
    mapper = CoordinateMapper(cal)

    valid_v = TrackedVehicle(1, "cam_h", 2, "car", 0.9, (400.0, 260.0, 550.0, 380.0), 0, 0.0, (1000, 500), TrackState.ACTIVE)
    horizon_v = TrackedVehicle(2, "cam_h", 2, "car", 0.8, (400.0, 20.0, 550.0, 100.0), 0, 0.0, (1000, 500), TrackState.ACTIVE)

    batch = mapper.project_vehicles([valid_v, horizon_v])
    assert len(batch.projected) == 1
    assert batch.projected[0].track_id == 1
    assert len(batch.unprojectable) == 1
    assert batch.unprojectable[0].track_id == 2
    assert "horizonte" in batch.unprojectable[0].reason.lower() or "w <= 0" in batch.unprojectable[0].reason.lower()


def test_clip_polygon_to_unit_square_preserves_divider_edge() -> None:
    from app.geometry.spatial_analyzer import clip_polygon_to_unit_square

    # Polígono rectangular ligeramente fuera por la derecha (x=1.1), borde superior diagonal
    raw = ((0.8, 0.4), (1.1, 0.5), (1.1, 0.8), (0.8, 0.7))
    clipped = clip_polygon_to_unit_square(raw)
    assert all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in clipped)
    # Al cortar en x=1.0 sobre la recta y = 0.4 + (0.1/0.3)*(x-0.8), y debe ser 0.4 + 0.06667 = 0.46667
    right_top = [p for p in clipped if abs(p[0] - 1.0) < 1e-9 and p[1] < 0.6]
    assert len(right_top) == 1
    assert right_top[0][1] == pytest.approx(0.4 + (0.1 / 0.3) * 0.2, abs=1e-6)
