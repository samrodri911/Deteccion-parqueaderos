"""Pruebas unitarias para calibración, homografía y CoordinateMapper."""

import logging

import numpy as np
import pytest

from app.calibration.calibration_models import (
    CalibrationStatus,
    CameraCalibration,
    ReferencePlaneSpec,
    default_destination_quad,
)
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import (
    CoordinateMapper,
    normalized_to_pixels,
    pixels_to_normalized,
)
from app.common.enums import CoordinateSystem, PlaneUnit
from app.common.exceptions import CalibrationError


def _sample_trapezoid_calibration(
    camera_id: str = "cam_01",
    resolution: tuple[int, int] = (1280, 720),
) -> CameraCalibration:
    img_pts = [(300.0, 260.0), (980.0, 260.0), (1200.0, 680.0), (80.0, 680.0)]
    spec = ReferencePlaneSpec(output_width=800, output_height=600, unit=PlaneUnit.ARBITRARY)
    plane_pts = default_destination_quad(spec.output_width, spec.output_height)
    return calibrate_camera(
        camera_id=camera_id,
        reference_resolution=resolution,
        image_points=img_pts,
        plane_points=plane_pts,
        plane_spec=spec,
    )


def test_calibrate_four_points_forward_and_inverse() -> None:
    cal = _sample_trapezoid_calibration()
    assert cal.is_valid
    assert cal.status == CalibrationStatus.VALID
    assert cal.reprojection_error_image_max is not None
    assert cal.reprojection_error_image_max < 1e-2
    assert cal.reprojection_error_plane_max is not None
    assert cal.reprojection_error_plane_max < 1e-2
    assert cal.condition_number is not None

    mapper = CoordinateMapper(cal)
    test_pts = [(300.0, 260.0), (980.0, 260.0), (640.0, 470.0)]
    plane_pts = mapper.image_to_plane(test_pts)
    back_pts = mapper.plane_to_image(plane_pts)

    for orig, back in zip(test_pts, back_pts):
        assert back[0] == pytest.approx(orig[0], abs=1e-2)
        assert back[1] == pytest.approx(orig[1], abs=1e-2)


def test_calibrate_more_than_four_points_and_reprojection_error() -> None:
    base = _sample_trapezoid_calibration()
    mapper = CoordinateMapper(base)
    plane_pts = [
        (0.0, 0.0),
        (400.0, 0.0),
        (800.0, 0.0),
        (800.0, 600.0),
        (400.0, 600.0),
        (0.0, 600.0),
        (400.0, 300.0),
    ]
    exact_img = mapper.plane_to_image(plane_pts)
    # Pequeña perturbación sintética en un punto para verificar error > 0 y advertencia/validez.
    noisy_img = list(exact_img)
    noisy_img[6] = (exact_img[6][0] + 1.5, exact_img[6][1] - 1.0)

    cal = calibrate_camera(
        camera_id="cam_multi",
        reference_resolution=(1280, 720),
        image_points=noisy_img,
        plane_points=plane_pts,
        plane_spec=base.plane_spec,
        method="least_squares",
    )
    assert cal.is_valid
    assert cal.reprojection_error_image_mean is not None
    assert cal.reprojection_error_image_mean > 0.0
    assert cal.reprojection_error_image_max is not None
    assert cal.reprojection_error_image_max < 5.0


def test_calibrate_rejects_collinear_and_duplicate_points() -> None:
    spec = ReferencePlaneSpec(output_width=800, output_height=600)
    plane_pts = default_destination_quad(800, 600)

    collinear = [(100.0, 100.0), (200.0, 100.0), (300.0, 100.0), (400.0, 300.0)]
    with pytest.raises(CalibrationError):
        calibrate_camera("cam_bad", (1280, 720), collinear, plane_pts, spec)

    duplicates = [(100.0, 100.0), (100.0, 100.0), (300.0, 100.0), (300.0, 300.0)]
    with pytest.raises(CalibrationError):
        calibrate_camera("cam_bad", (1280, 720), duplicates, plane_pts, spec)

    with pytest.raises(CalibrationError):
        calibrate_camera("cam_bad", (1280, 720), duplicates[:3], plane_pts[:3], spec)


def test_calibrate_rejects_non_finite_and_invalid_reprojection() -> None:
    spec = ReferencePlaneSpec(output_width=800, output_height=600)
    plane_pts = default_destination_quad(800, 600)
    nan_pts = [(float("nan"), 100.0), (500.0, 100.0), (600.0, 400.0), (50.0, 400.0)]
    with pytest.raises(CalibrationError):
        calibrate_camera("cam_nan", (1280, 720), nan_pts, plane_pts, spec)

    # Error excesivo con >4 puntos (un punto muy desplazado en modo least squares)
    base = _sample_trapezoid_calibration()
    mapper = CoordinateMapper(base)
    p5 = [(0.0, 0.0), (800.0, 0.0), (800.0, 600.0), (0.0, 600.0), (400.0, 300.0)]
    i5 = mapper.plane_to_image(p5)
    i5[4] = (i5[4][0] + 180.0, i5[4][1] + 120.0)
    with pytest.raises(CalibrationError):
        calibrate_camera(
            "cam_err",
            (1280, 720),
            i5,
            p5,
            spec,
            method="least_squares",
            max_reprojection_error_px=15.0,
        )


def test_normalized_and_pixel_conversions_and_aspect_ratio_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    norm = [(0.25, 0.5), (0.75, 0.25)]
    px = normalized_to_pixels(norm, (1000, 500))
    assert px == [(250.0, 250.0), (750.0, 125.0)]
    assert pixels_to_normalized(px, (1000, 500)) == [pytest.approx(p) for p in norm]

    cal = _sample_trapezoid_calibration(resolution=(1280, 720))
    mapper = CoordinateMapper(cal)

    # Misma relación de aspecto (16:9 -> 640x360): proyecta el mismo punto del suelo.
    p_ref = mapper.image_to_plane([(300.0, 260.0)], frame_resolution=(1280, 720))[0]
    p_scaled = mapper.image_to_plane([(150.0, 130.0)], frame_resolution=(640, 360))[0]
    assert p_scaled[0] == pytest.approx(p_ref[0], abs=1e-2)
    assert p_scaled[1] == pytest.approx(p_ref[1], abs=1e-2)

    # Diferente relación de aspecto (16:9 -> 800x800): debe registrar advertencia.
    with caplog.at_level(logging.WARNING):
        mapper.image_to_plane([(400.0, 400.0)], frame_resolution=(800, 800))
    assert any("relación de aspecto" in rec.message for rec in caplog.records)


def test_homogeneous_zero_denominator_raises() -> None:
    # Matriz construida para producir w=0 en (1, 1)
    h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, -1.0, 0.0]], dtype=np.float64)
    cal = CameraCalibration(
        camera_id="cam_zero_w",
        reference_resolution=(100, 100),
        image_points_normalized=((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
        plane_points=default_destination_quad(100, 100),
        plane_spec=ReferencePlaneSpec(100, 100),
        homography_matrix=h,
        inverse_homography_matrix=np.eye(3, dtype=np.float64),
        status=CalibrationStatus.VALID,
    )
    mapper = CoordinateMapper(cal)
    with pytest.raises(CalibrationError):
        mapper.image_to_plane([(5.0, 5.0)])


def test_calibrate_rejects_reflected_and_bowtie_quads() -> None:
    spec = ReferencePlaneSpec(output_width=800, output_height=600)
    dest = default_destination_quad(800, 600)

    # Orden cruzado tipo "moño" (TL, BR, TR, BL)
    bowtie = [(300.0, 260.0), (1200.0, 680.0), (980.0, 260.0), (80.0, 680.0)]
    with pytest.raises(CalibrationError):
        calibrate_camera("cam_bowtie", (1280, 720), bowtie, dest, spec)

    # Orientación invertida (reflejo especular: CCW en imagen vs CW en plano)
    reflected = [(300.0, 260.0), (80.0, 680.0), (1200.0, 680.0), (980.0, 260.0)]
    with pytest.raises(CalibrationError):
        calibrate_camera("cam_reflected", (1280, 720), reflected, dest, spec)


def test_calibrate_warns_without_validation_points_and_scores_independent_points() -> None:
    img_pts = [(300.0, 260.0), (980.0, 260.0), (1200.0, 680.0), (80.0, 680.0)]
    spec = ReferencePlaneSpec(output_width=800, output_height=600)
    dest = default_destination_quad(800, 600)

    cal_no_val = calibrate_camera("cam_noval", (1280, 720), img_pts, dest, spec)
    assert any("sin puntos de validación" in w for w in cal_no_val.warnings)

    # Reutilizar un punto de calibración como validación debe fallar.
    with pytest.raises(CalibrationError):
        calibrate_camera(
            "cam_dupval",
            (1280, 720),
            img_pts,
            dest,
            spec,
            validation_image_points=[img_pts[0]],
            validation_plane_points=[dest[0]],
        )

    # Punto independiente real (con pequeño ruido de 2 px) no altera H y reporta error real.
    mapper = CoordinateMapper(cal_no_val)
    val_plane = [(400.0, 300.0)]
    exact_img = mapper.plane_to_image(val_plane)[0]
    cal_val = calibrate_camera(
        "cam_val",
        (1280, 720),
        img_pts,
        dest,
        spec,
        validation_image_points=[(exact_img[0] + 2.0, exact_img[1])],
        validation_plane_points=val_plane,
    )
    assert cal_val.validation_error_image_max is not None
    assert cal_val.validation_error_image_max == pytest.approx(2.0, abs=0.2)
    assert cal_val.homography_matrix is not None
    assert cal_no_val.homography_matrix is not None
    assert np.allclose(cal_val.homography_matrix, cal_no_val.homography_matrix)


def test_negative_w_horizon_rejected_and_try_transform_returns_none() -> None:
    from app.tracking.tracking_models import TrackState, TrackedVehicle

    # Homografía que produce w < 0 para puntos con y > 200
    h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -0.01, 2.0]], dtype=np.float64)
    cal = CameraCalibration(
        camera_id="cam_hor",
        reference_resolution=(640, 480),
        image_points_normalized=((0.1, 0.1), (0.9, 0.1), (0.9, 0.3), (0.1, 0.3)),
        plane_points=default_destination_quad(400, 300),
        plane_spec=ReferencePlaneSpec(400, 300),
        homography_matrix=h,
        inverse_homography_matrix=np.linalg.inv(h),
        status=CalibrationStatus.VALID,
    )
    mapper = CoordinateMapper(cal)
    with pytest.raises(CalibrationError):
        mapper.image_to_plane([(100.0, 300.0)])

    vehicle = TrackedVehicle(
        track_id=9,
        camera_id="cam_hor",
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(80.0, 220.0, 140.0, 300.0),
        frame_id=0,
        timestamp=0.0,
        frame_resolution=(640, 480),
        track_state=TrackState.ACTIVE,
    )
    assert mapper.try_transform_vehicle(vehicle) is None
