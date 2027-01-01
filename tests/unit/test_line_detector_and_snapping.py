"""Pruebas unitarias para M2 (detección de líneas LSD/Hough) y M4 (snapping zoom-aware)."""

import cv2
import numpy as np

from app.geometry.line_detector import (
    LineDetectorConfig,
    _normalize_lines_array,
    detect_parking_lines,
)
from app.geometry.snapping import (
    SnapConfig,
    SnapTargetKind,
    compute_snap_point,
)


def test_normalize_lines_array_handles_opencv4_and_opencv5_shapes() -> None:
    arr_cv5 = np.array([[0, 0, 10, 10], [5, 5, 20, 5]], dtype=np.float32)
    arr_cv4 = arr_cv5.reshape(-1, 1, 4)
    assert _normalize_lines_array(arr_cv5).shape == (2, 4)
    assert _normalize_lines_array(arr_cv4).shape == (2, 4)
    assert _normalize_lines_array(None).shape == (0, 4)


def test_detect_parking_lines_lsd_and_hough_on_synthetic_stalls() -> None:
    img = np.full((360, 640, 3), 75, dtype=np.uint8)
    # Riel superior e inferior + 5 líneas divisorias blancas (con 1 pequeña brecha para fusión colineal).
    cv2.line(img, (60, 90), (580, 90), (240, 240, 240), 3)
    cv2.line(img, (60, 270), (580, 270), (240, 240, 240), 3)
    for x in (100, 210, 320, 430, 540):
        cv2.line(img, (x, 90), (x, 175), (240, 240, 240), 3)
        cv2.line(img, (x, 188), (x, 270), (240, 240, 240), 3)

    res_lsd = detect_parking_lines(img, LineDetectorConfig(method="lsd"))
    res_hough = detect_parking_lines(img, LineDetectorConfig(method="hough"))

    assert res_lsd.merged_count >= 5
    assert res_hough.merged_count >= 5
    assert len(res_lsd.intersections_px) >= 4


def test_snapping_tolerance_scales_with_zoom_and_prevents_deformation() -> None:
    neighbor = [(100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)]
    cfg = SnapConfig(enabled=True, tolerance_screen_px=12.0, min_resulting_edge_px=5.0)

    # A ~8 px en X y 4 px en Y (~8.94 px) del vértice (100, 100):
    # - con zoom=1.0 -> tolerancia en imagen = 12 px -> SÍ hace snap.
    # - con zoom=4.0 -> tolerancia en imagen = 3 px -> NO hace snap.
    snap_z1 = compute_snap_point((108.0, 96.0), zoom_scale=1.0, config=cfg, neighbor_polygons_px=[neighbor])
    snap_z4 = compute_snap_point((108.0, 96.0), zoom_scale=4.0, config=cfg, neighbor_polygons_px=[neighbor])
    assert snap_z1.snapped is True
    assert snap_z1.target_kind == SnapTargetKind.NEIGHBOR_VERTEX
    assert snap_z4.snapped is False

    # Guarda antideformación: mover vértice 2 de active_poly hasta coincidir con vértice 1 crearía microarista.
    active = [(300.0, 100.0), (400.0, 100.0), (400.0, 200.0), (300.0, 200.0)]
    blocked = compute_snap_point(
        (402.0, 102.0),
        zoom_scale=1.0,
        config=cfg,
        neighbor_polygons_px=[active],
        active_polygon_px=active,
        editing_vertex_index=2,
    )
    assert blocked.snapped is False
    assert blocked.rejected_reason == "micro_edge_prevented"
    # Los polígonos vecinos no se mutan nunca.
    assert neighbor[0] == (100.0, 100.0)
