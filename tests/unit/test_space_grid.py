"""Pruebas unitarias para el asistente geométrico flexible space_grid y SpaceOrigin/GroundZone."""

from pathlib import Path

import pytest

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import GeometryError
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    load_camera_geometry,
    save_camera_geometry,
)
from app.geometry.parking_space import GroundZone, SpaceOrigin, ZoneType
from app.geometry.space_grid import build_spaces_from_dividers, generate_space_row
from app.geometry.spatial_analyzer import validate_spaces


def test_build_spaces_from_dividers_variable_widths_and_origins() -> None:
    dividers = [
        ((100.0, 200.0), (100.0, 100.0)),
        ((180.0, 200.0), (170.0, 100.0)),  # ancho 80 en frente, 70 atrás (orientación inclinada)
        ((310.0, 200.0), (290.0, 100.0)),  # ancho 130 en frente, 120 atrás (distinto)
    ]
    spaces = build_spaces_from_dividers(
        camera_id="cam_g",
        reference_resolution=(640, 480),
        divider_segments_px=dividers,
        space_ids=["G01", "G02"],
        origins=[SpaceOrigin.OBSERVED, SpaceOrigin.RECONSTRUCTED],
        notes_list=["visible", "borde inferido"],
    )
    assert len(spaces) == 2
    assert spaces[0].origin == SpaceOrigin.OBSERVED
    assert spaces[1].origin == SpaceOrigin.RECONSTRUCTED
    assert spaces[1].notes == "borde inferido"

    report = validate_spaces(spaces)
    assert report.is_valid is True
    assert report.overlaps == ()
    assert ("G01", "G02") in report.shared_edges


def test_generate_space_row_with_relative_widths_and_mapper() -> None:
    res = (1000, 600)
    cal = calibrate_camera(
        camera_id="cam_r",
        reference_resolution=res,
        image_points=[(150.0, 200.0), (850.0, 200.0), (950.0, 500.0), (50.0, 500.0)],
        plane_points=default_destination_quad(800, 400),
        plane_spec=ReferencePlaneSpec(800, 400),
    )
    mapper = CoordinateMapper(cal)
    spaces = generate_space_row(
        camera_id="cam_r",
        reference_resolution=res,
        front_rail_px=((100.0, 460.0), (900.0, 460.0)),
        back_rail_px=((200.0, 260.0), (800.0, 260.0)),
        prefix="R",
        mapper=mapper,
        relative_widths=[1.0, 1.5, 1.0],
        origins=[SpaceOrigin.OBSERVED, SpaceOrigin.RECONSTRUCTED, SpaceOrigin.OBSERVED],
    )
    assert [s.space_id for s in spaces] == ["R01", "R02", "R03"]
    report = validate_spaces(spaces)
    assert report.is_valid is True
    assert len(report.overlaps) == 0


def test_generate_space_row_rejects_invalid_inputs() -> None:
    with pytest.raises(GeometryError):
        generate_space_row("c", (640, 480), ((0, 100), (100, 100)), ((0, 50), (100, 50)), count=0)
    with pytest.raises(GeometryError):
        generate_space_row(
            "c",
            (640, 480),
            ((0, 100), (100, 100)),
            ((0, 50), (100, 50)),
            front_splits=[0.0, 0.5, 1.0],
            back_splits=[0.0, 1.0],
        )


def test_persist_and_reload_origin_and_ground_zones(tmp_path: Path) -> None:
    spaces = build_spaces_from_dividers(
        camera_id="cam_z",
        reference_resolution=(1000, 500),
        divider_segments_px=[
            ((100.0, 300.0), (100.0, 200.0)),
            ((250.0, 300.0), (250.0, 200.0)),
        ],
        space_ids=["Z01"],
        origins=[SpaceOrigin.RECONSTRUCTED],
        notes_list=["Oculto por auto"],
    )
    zone = GroundZone(
        zone_id="LANE_1",
        camera_id="cam_z",
        zone_type=ZoneType.DRIVING_LANE,
        polygon_normalized=((0.05, 0.65), (0.95, 0.65), (0.95, 0.85), (0.05, 0.85)),
        reference_resolution=(1000, 500),
        label="Carril",
    )
    out = tmp_path / "zones.yaml"
    save_camera_geometry(CameraGeometryConfig("cam_z", (1000, 500), None, spaces, [zone]), out)
    loaded = load_camera_geometry(out)
    assert loaded.spaces[0].origin == SpaceOrigin.RECONSTRUCTED
    assert loaded.spaces[0].notes == "Oculto por auto"
    assert len(loaded.zones) == 1
    assert loaded.zones[0].zone_type == ZoneType.DRIVING_LANE
