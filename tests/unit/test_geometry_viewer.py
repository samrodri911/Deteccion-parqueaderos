"""Pruebas unitarias para GeometryViewer y PerspectiveTransformer."""

import numpy as np

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.calibration.perspective_transform import PerspectiveTransformer
from app.geometry.parking_space import ParkingSpace
from app.tracking.tracking_models import TrackState, TrackedVehicle
from app.visualization.geometry_viewer import render_spaces_overlay, render_top_down_view


def test_render_overlay_and_top_down_do_not_mutate_input() -> None:
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    image_backup = image.copy()

    spec = ReferencePlaneSpec(output_width=400, output_height=300)
    cal = calibrate_camera(
        camera_id="cam_v",
        reference_resolution=(640, 360),
        image_points=[(100.0, 100.0), (540.0, 100.0), (600.0, 340.0), (40.0, 340.0)],
        plane_points=default_destination_quad(400, 300),
        plane_spec=spec,
    )
    space = ParkingSpace("S01", "cam_v", ((0.2, 0.4), (0.4, 0.4), (0.4, 0.8), (0.2, 0.8)), (640, 360))
    vehicle = TrackedVehicle(
        track_id=1,
        camera_id="cam_v",
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(150.0, 150.0, 230.0, 260.0),
        frame_id=0,
        timestamp=0.0,
        frame_resolution=(640, 360),
        track_state=TrackState.ACTIVE,
    )
    pv = CoordinateMapper(cal).transform_vehicle(vehicle)

    overlay = render_spaces_overlay(image, [space], projected_vehicles=[pv])
    assert overlay.shape == image.shape
    assert np.any(overlay != 0)
    assert np.array_equal(image, image_backup)

    warped = PerspectiveTransformer(cal).warp_image(image)
    assert warped.shape == (300, 400, 3)
    top_down = render_top_down_view(warped, cal, [space], projected_vehicles=[pv])
    assert top_down.shape == (300, 400, 3)
    assert np.any(top_down != 0)


def test_top_down_does_not_clip_out_of_view_vehicle_labels() -> None:
    from app.common.enums import PlaneUnit
    from app.geometry.parking_space import ProjectedVehicle
    from app.visualization.geometry_viewer import (
        render_calibration_points,
        render_side_by_side_comparison,
    )

    spec = ReferencePlaneSpec(output_width=400, output_height=300)
    cal = calibrate_camera(
        camera_id="cam_v",
        reference_resolution=(640, 360),
        image_points=[(100.0, 100.0), (540.0, 100.0), (600.0, 340.0), (40.0, 340.0)],
        plane_points=default_destination_quad(400, 300),
        plane_spec=spec,
    )
    warped = np.zeros((300, 400, 3), dtype=np.uint8)
    pv_out = ProjectedVehicle(
        track_id=99,
        camera_id="cam_v",
        frame_id=0,
        timestamp=0.0,
        class_id=2,
        class_name="car",
        confidence=0.9,
        frame_resolution=(640, 360),
        original_bbox=(10.0, 10.0, 50.0, 50.0),
        original_bottom_center=(30.0, 50.0),
        plane_position=(200.0, -150.0),  # Fuera de vista superior (Y < 0)
        plane_unit=PlaneUnit.ARBITRARY,
        within_plane_bounds=False,
    )

    td_without = render_top_down_view(warped, cal, [], projected_vehicles=[])
    td_with_out = render_top_down_view(warped, cal, [], projected_vehicles=[pv_out])
    # Solo debe cambiar la banda superior (y < 34) con el contador fuera_vista=1;
    # el interior del mapa no debe recibir ninguna etiqueta falsa ni círculo.
    assert np.array_equal(td_without[34:, :], td_with_out[34:, :])

    cal_img = render_calibration_points(np.zeros((360, 640, 3), dtype=np.uint8), cal)
    assert cal_img.shape == (360, 640, 3)

    sbs = render_side_by_side_comparison(cal_img, td_with_out)
    assert sbs.shape[0] == 360
    assert sbs.shape[1] > 640


def test_schematic_top_down_view_renders_ground_fov_zones_and_markers() -> None:
    from app.common.enums import PlaneUnit
    from app.geometry.parking_space import GroundZone, ProjectedVehicle, SpaceOrigin, ZoneType
    from app.visualization.geometry_viewer import render_schematic_top_down_view

    spec = ReferencePlaneSpec(output_width=600, output_height=400)
    cal = calibrate_camera(
        camera_id="cam_s",
        reference_resolution=(640, 360),
        image_points=[(100.0, 100.0), (540.0, 100.0), (600.0, 340.0), (40.0, 340.0)],
        plane_points=default_destination_quad(600, 400),
        plane_spec=spec,
    )
    spaces = [
        ParkingSpace("S01", "cam_s", ((0.2, 0.4), (0.4, 0.4), (0.4, 0.8), (0.2, 0.8)), (640, 360), origin=SpaceOrigin.OBSERVED),
        ParkingSpace("S02", "cam_s", ((0.4, 0.4), (0.6, 0.4), (0.6, 0.8), (0.4, 0.8)), (640, 360), origin=SpaceOrigin.RECONSTRUCTED),
    ]
    zones = [
        GroundZone("OBS1", "cam_s", ZoneType.OBSTACLE, ((0.65, 0.4), (0.72, 0.4), (0.72, 0.5), (0.65, 0.5)), (640, 360), label="Poste"),
    ]
    pv = ProjectedVehicle(
        track_id=5,
        camera_id="cam_s",
        frame_id=0,
        timestamp=0.0,
        class_id=2,
        class_name="car",
        confidence=0.9,
        frame_resolution=(640, 360),
        original_bbox=(150.0, 150.0, 230.0, 260.0),
        original_bottom_center=(190.0, 260.0),
        plane_position=(250.0, 220.0),
        plane_unit=PlaneUnit.ARBITRARY,
        within_plane_bounds=True,
    )
    schematic = render_schematic_top_down_view(cal, spaces, projected_vehicles=[pv], zones=zones)
    assert schematic.shape == (400, 600, 3)
    assert np.any(schematic != 0)
