"""Pruebas unitarias para persistencia YAML de calibración y espacios."""

from pathlib import Path

import pytest

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.common.enums import PlaneUnit
from app.common.exceptions import GeometryError
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    load_camera_geometry,
    save_camera_geometry,
)
from app.geometry.parking_space import ParkingSpace


def test_save_and_load_camera_geometry_roundtrip(tmp_path: Path) -> None:
    spec = ReferencePlaneSpec(output_width=800, output_height=600, unit=PlaneUnit.ARBITRARY)
    cal = calibrate_camera(
        camera_id="cam_p3",
        reference_resolution=(1280, 720),
        image_points=[(200.0, 200.0), (1080.0, 200.0), (1200.0, 680.0), (80.0, 680.0)],
        plane_points=default_destination_quad(800, 600),
        plane_spec=spec,
        notes="Prueba roundtrip",
    )
    s1 = ParkingSpace("S01", "cam_p3", ((0.2, 0.4), (0.4, 0.4), (0.4, 0.7), (0.2, 0.7)), (1280, 720))
    s2 = ParkingSpace("S02", "cam_p3", ((0.35, 0.4), (0.55, 0.4), (0.55, 0.7), (0.35, 0.7)), (1280, 720))  # superpuesto

    yaml_path = tmp_path / "cam_p3.yaml"
    report = save_camera_geometry(
        CameraGeometryConfig("cam_p3", (1280, 720), cal, [s1, s2]),
        yaml_path,
        allow_warnings=True,
    )
    assert report.is_valid is True
    assert len(report.overlaps) == 1

    # No debe guardar polígonos proyectados derivados.
    content = yaml_path.read_text(encoding="utf-8")
    assert "plane_polygon" not in content

    loaded = load_camera_geometry(yaml_path)
    assert loaded.camera_id == "cam_p3"
    assert loaded.reference_resolution == (1280, 720)
    assert loaded.calibration is not None and loaded.calibration.is_valid
    assert len(loaded.spaces) == 2
    assert loaded.spaces[0].space_id == "S01"


def test_save_blocks_on_invalid_polygon(tmp_path: Path) -> None:
    bad = ParkingSpace(
        "BAD",
        "cam_p3",
        ((0.1, 0.1), (0.5, 0.5), (0.5, 0.1), (0.1, 0.5)),  # autointersecado
        (1280, 720),
    )
    yaml_path = tmp_path / "should_not_exist.yaml"
    with pytest.raises(GeometryError):
        save_camera_geometry(CameraGeometryConfig("cam_p3", (1280, 720), None, [bad]), yaml_path)
    assert not yaml_path.exists()
