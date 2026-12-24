"""Pruebas unitarias para polígonos, contactos y validación de espacios con Shapely."""

import pytest
from shapely.geometry import Polygon

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.geometry.parking_space import ContactType, ParkingSpace
from app.geometry.spatial_analyzer import (
    classify_polygon_contact,
    is_point_inside,
    is_point_on_boundary,
    polygon_area,
    polygon_iou,
    polygon_perimeter,
    validate_spaces,
)


def _space(space_id: str, verts: tuple[tuple[float, float], ...]) -> ParkingSpace:
    return ParkingSpace(
        space_id=space_id,
        camera_id="cam_01",
        polygon_normalized=verts,
        reference_resolution=(1000, 1000),
    )


def test_point_inside_outside_and_boundary() -> None:
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert is_point_inside((5.0, 5.0), square) is True
    assert is_point_inside((15.0, 5.0), square) is False
    assert is_point_inside((0.0, 5.0), square) is False
    assert is_point_on_boundary((0.0, 5.0), square) is True
    assert is_point_on_boundary((5.0, 5.0), square) is False
    assert polygon_area(square) == pytest.approx(100.0)
    assert polygon_perimeter(square) == pytest.approx(40.0)


def test_contact_classification_distinguishes_edge_vertex_and_overlap() -> None:
    base = Polygon([(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)])
    disjoint = Polygon([(0.5, 0.5), (0.7, 0.5), (0.7, 0.7), (0.5, 0.7)])
    shared_vertex = Polygon([(0.3, 0.3), (0.5, 0.3), (0.5, 0.5), (0.3, 0.5)])
    shared_edge = Polygon([(0.3, 0.1), (0.5, 0.1), (0.5, 0.3), (0.3, 0.3)])
    overlapping = Polygon([(0.2, 0.1), (0.4, 0.1), (0.4, 0.3), (0.2, 0.3)])

    assert classify_polygon_contact(base, disjoint)[0] == ContactType.DISJOINT
    assert classify_polygon_contact(base, shared_vertex)[0] == ContactType.SHARED_VERTEX
    assert classify_polygon_contact(base, shared_edge)[0] == ContactType.SHARED_EDGE

    contact, area = classify_polygon_contact(base, overlapping)
    assert contact == ContactType.OVERLAP
    assert area == pytest.approx(0.02)
    assert polygon_iou(list(base.exterior.coords)[:-1], list(overlapping.exterior.coords)[:-1]) == pytest.approx(
        0.02 / 0.06
    )


def test_validate_spaces_reports_separate_overlap_percentages_and_ignores_shared_edge() -> None:
    s1 = _space("S01", ((0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)))  # area = 0.04
    s2 = _space("S02", ((0.3, 0.1), (0.5, 0.1), (0.5, 0.3), (0.3, 0.3)))  # borde compartido con S01
    s3 = _space("S03", ((0.2, 0.1), (0.3, 0.1), (0.3, 0.3), (0.2, 0.3)))  # area = 0.02, 100% dentro de S01

    report = validate_spaces([s1, s2, s3])
    assert report.is_valid is True
    assert ("S01", "S02") in report.shared_edges
    assert len(report.overlaps) == 1
    ov = report.overlaps[0]
    assert {ov.space_id_a, ov.space_id_b} == {"S01", "S03"}
    assert ov.overlap_pct_a == pytest.approx(50.0, abs=1e-3)
    assert ov.overlap_pct_b == pytest.approx(100.0, abs=1e-3)


def test_validate_spaces_detects_blocking_errors() -> None:
    self_intersect = _space("BAD_X", ((0.1, 0.1), (0.4, 0.4), (0.4, 0.1), (0.1, 0.4)))
    repeated = _space("BAD_DUP_V", ((0.1, 0.1), (0.1, 0.1), (0.3, 0.3), (0.1, 0.3)))
    oob = _space("BAD_OOB", ((-0.1, 0.1), (0.3, 0.1), (0.3, 0.3)))
    tiny = _space("BAD_TINY", ((0.1, 0.1), (0.101, 0.1), (0.101, 0.101)))
    dup_id_a = _space("DUP", ((0.5, 0.5), (0.6, 0.5), (0.6, 0.6)))
    dup_id_b = _space("DUP", ((0.7, 0.7), (0.8, 0.7), (0.8, 0.8)))

    report = validate_spaces([self_intersect, repeated, oob, tiny, dup_id_a, dup_id_b])
    assert report.is_valid is False
    codes = {issue.code for issue in report.errors}
    assert "invalid_or_self_intersecting" in codes
    assert "repeated_vertex" in codes
    assert "vertex_out_of_bounds" in codes
    assert "area_too_small" in codes
    assert "duplicate_space_id" in codes


def test_plane_polygon_is_derived_dynamically_from_calibration() -> None:
    space = _space("S01", ((0.2, 0.2), (0.6, 0.2), (0.6, 0.6), (0.2, 0.6)))
    img_pts = [(200.0, 200.0), (800.0, 200.0), (800.0, 800.0), (200.0, 800.0)]

    cal_small = calibrate_camera(
        "cam_01", (1000, 1000), img_pts, default_destination_quad(300, 300), ReferencePlaneSpec(300, 300)
    )
    cal_large = calibrate_camera(
        "cam_01", (1000, 1000), img_pts, default_destination_quad(600, 600), ReferencePlaneSpec(600, 600)
    )

    poly_small = space.to_plane_polygon(CoordinateMapper(cal_small))
    poly_large = space.to_plane_polygon(CoordinateMapper(cal_large))
    assert poly_large[1][0] == pytest.approx(poly_small[1][0] * 2.0, abs=1e-2)
    assert poly_large[2][1] == pytest.approx(poly_small[2][1] * 2.0, abs=1e-2)
