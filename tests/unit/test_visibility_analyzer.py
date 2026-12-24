"""Pruebas unitarias para visibilidad, perspectiva, calidad de imagen y oclusiones."""

import cv2
import numpy as np
import pytest

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.detection.detection_models import VehicleDetection
from app.geometry.parking_space import GroundZone, ParkingSpace, SpaceOrigin, ZoneType
from app.visibility.occlusion_analyzer import (
    evaluate_frame_dynamic_occlusion,
    evaluate_static_occlusion,
)
from app.visibility.visibility_analyzer import (
    build_space_mask,
    evaluate_geometric_visibility,
    evaluate_perspective,
    evaluate_roi_image_quality,
)


def _identity_cal(cam_id: str = "cam_01"):
    return calibrate_camera(
        camera_id=cam_id,
        reference_resolution=(1000, 500),
        image_points=[(0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0)],
        plane_points=default_destination_quad(1000, 500),
        plane_spec=ReferencePlaneSpec(1000, 500),
    )


def test_geometric_vs_effective_visibility_full_and_partial_fov() -> None:
    cal = _identity_cal()
    full_sp = ParkingSpace("S1", "cam_01", ((0.2, 0.3), (0.4, 0.3), (0.4, 0.6), (0.2, 0.6)), (1000, 500))
    vis_full = evaluate_geometric_visibility(full_sp, cal, static_occluded_ratio=0.2, dynamic_occluded_ratio_mean=0.1)
    assert vis_full.fov_visible_ratio == pytest.approx(1.0)
    assert vis_full.clipped_at_border is False
    assert vis_full.effective_visible_ratio_static == pytest.approx(0.8)
    assert vis_full.effective_visible_ratio_mean == pytest.approx(0.7)

    # Espacio que se extiende más allá de x=1.0 (la mitad fuera del FOV)
    half_out = ParkingSpace("S2", "cam_01", ((0.9, 0.3), (1.1, 0.3), (1.1, 0.6), (0.9, 0.6)), (1000, 500))
    vis_partial = evaluate_geometric_visibility(half_out, cal)
    assert vis_partial.fov_visible_ratio == pytest.approx(0.5, abs=1e-4)
    assert vis_partial.clipped_at_border is True


def test_static_occlusion_uses_declared_obstacles_only() -> None:
    sp = ParkingSpace("S1", "cam_01", ((0.2, 0.2), (0.4, 0.2), (0.4, 0.6), (0.2, 0.6)), (1000, 500))
    obstacle = GroundZone(
        "OBS_POLE", "cam_01", ZoneType.OBSTACLE,
        ((0.3, 0.2), (0.4, 0.2), (0.4, 0.6), (0.3, 0.6)), (1000, 500), label="Poste"
    )
    lane = GroundZone(
        "LANE", "cam_01", ZoneType.DRIVING_LANE,
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), (1000, 500), label="Carril"
    )
    ratio, ids = evaluate_static_occlusion(sp, [obstacle, lane])
    assert ratio == pytest.approx(0.5, abs=1e-4)
    assert ids == ("OBS_POLE",)


def test_dynamic_occlusion_distinguishes_own_vehicle_external_occluder_and_ambiguous() -> None:
    cal = _identity_cal()
    mapper = CoordinateMapper(cal)
    res = (1000, 500)
    # Espacio en X=[200..400], Y=[150..300]
    sp = ParkingSpace("S1", "cam_01", ((0.2, 0.3), (0.4, 0.3), (0.4, 0.6), (0.2, 0.6)), res)

    # 1. Vehículo propio dentro del espacio -> NO debe contarse como oclusor externo
    own_car = VehicleDetection("cam_01", 0, 0.0, 2, "car", 0.9, (220.0, 160.0, 380.0, 290.0), res)
    r_own = evaluate_frame_dynamic_occlusion(sp, [own_car], res, mapper=mapper)
    assert r_own.confirmed_occluded_ratio == pytest.approx(0.0)
    assert r_own.ambiguous_overlap_ratio == pytest.approx(0.0)

    # 2. Vehículo en primer plano (y2=420 > 300 + 0.15*150) tapando el espacio -> oclusor confirmado
    front_car = VehicleDetection("cam_01", 0, 0.0, 2, "car", 0.9, (210.0, 200.0, 390.0, 420.0), res)
    r_front = evaluate_frame_dynamic_occlusion(sp, [front_car], res, mapper=mapper)
    assert r_front.confirmed_count == 1
    assert r_front.confirmed_occluded_ratio > 0.5

    # 3. Sin calibración válida y sin estar claramente en primer plano -> ambiguo
    side_car = VehicleDetection("cam_01", 0, 0.0, 2, "car", 0.8, (300.0, 160.0, 480.0, 295.0), res)
    r_amb = evaluate_frame_dynamic_occlusion(sp, [side_car], res, mapper=None)
    assert r_amb.confirmed_count == 0
    assert r_amb.ambiguous_count == 1
    assert r_amb.ambiguous_overlap_ratio > 0.3


def test_image_quality_metrics_differentiate_sharp_blurry_dark_and_bright() -> None:
    res = (200, 200)
    sp = ParkingSpace("S1", "cam_01", ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)), res)
    mask, bbox = build_space_mask(sp, res)

    # Patrón ajedrez nítido
    sharp = np.zeros((200, 200, 3), dtype=np.uint8)
    for y in range(0, 200, 10):
        for x in range(0, 200, 10):
            if ((x // 10) + (y // 10)) % 2 == 0:
                sharp[y : y + 10, x : x + 10] = 190
            else:
                sharp[y : y + 10, x : x + 10] = 70

    blurry = cv2.GaussianBlur(sharp, (15, 15), 5.0)
    dark = np.full((200, 200, 3), 5, dtype=np.uint8)
    overexposed = np.full((200, 200, 3), 252, dtype=np.uint8)

    iq_sharp = evaluate_roi_image_quality(sharp, mask, bbox)
    iq_blur = evaluate_roi_image_quality(blurry, mask, bbox)
    iq_dark = evaluate_roi_image_quality(dark, mask, bbox)
    iq_bright = evaluate_roi_image_quality(overexposed, mask, bbox)

    assert iq_sharp.sharpness_laplacian > iq_blur.sharpness_laplacian * 5.0
    assert iq_dark.underexposed_ratio > 0.95
    assert iq_bright.overexposed_ratio > 0.95


def test_perspective_metrics_compare_near_vs_far_space() -> None:
    res = (1000, 500)
    near_sp = ParkingSpace("NEAR", "cam_01", ((0.2, 0.6), (0.4, 0.6), (0.45, 0.95), (0.15, 0.95)), res)
    far_sp = ParkingSpace("FAR", "cam_01", ((0.45, 0.1), (0.50, 0.1), (0.52, 0.16), (0.43, 0.16)), res)
    p_near = evaluate_perspective(near_sp, res)
    p_far = evaluate_perspective(far_sp, res)
    assert p_near.pixel_area > p_far.pixel_area * 10.0
    assert p_near.relative_depth > p_far.relative_depth
