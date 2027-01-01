"""Pruebas unitarias de Viewport2D y nuevas capacidades de PolygonAnnotator (M1)."""

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType
from app.geometry.row_generator import ProposalStatus
from app.visualization.polygon_annotator import PolygonAnnotator
from app.visualization.viewport import Viewport2D


def test_viewport_bijective_mapping_under_zoom_and_pan() -> None:
    vp = Viewport2D(1920, 1080)
    assert vp.screen_to_image(300.0, 400.0) == (300.0, 400.0)
    assert vp.image_to_screen(300.0, 400.0) == (300.0, 400.0)

    vp.zoom_at(960.0, 540.0, 2.5)
    assert vp.zoom == pytest.approx(2.5)
    # El punto bajo el cursor permanece anclado en (960, 540).
    ix, iy = vp.screen_to_image(960.0, 540.0)
    assert ix == pytest.approx(960.0, abs=1e-6)
    assert iy == pytest.approx(540.0, abs=1e-6)

    vp.pan_by_screen_delta(-100.0, 50.0)
    sx, sy = vp.image_to_screen(ix, iy)
    ix2, iy2 = vp.screen_to_image(sx, sy)
    assert ix2 == pytest.approx(ix, abs=1e-6)
    assert iy2 == pytest.approx(iy, abs=1e-6)

    vp.reset()
    assert vp.zoom == 1.0 and vp.offset_x == 0.0 and vp.offset_y == 0.0


def test_annotator_v2_edit_insert_undo_redo_copy_paste_and_cache(tmp_path: Path) -> None:
    img = np.full((480, 640, 3), 65, dtype=np.uint8)
    s1 = ParkingSpace(
        space_id="A01",
        camera_id="cam_v2",
        polygon_normalized=((0.15, 0.25), (0.35, 0.25), (0.35, 0.55), (0.15, 0.55)),
        reference_resolution=(640, 480),
    )
    z1 = GroundZone(
        zone_id="LANE_A",
        camera_id="cam_v2",
        zone_type=ZoneType.DRIVING_LANE,
        polygon_normalized=((0.05, 0.7), (0.95, 0.7), (0.95, 0.9), (0.05, 0.9)),
        reference_resolution=(640, 480),
    )
    ann = PolygonAnnotator(
        reference_image=img,
        camera_id="cam_v2",
        output_yaml=tmp_path / "v2.yaml",
        initial_spaces=[s1],
        initial_zones=[z1],
    )

    # Inserción de vértice + Undo/Redo.
    assert ann.insert_vertex_on_selected(img_pt=(160.0, 120.0)) is True
    assert len(ann.spaces[0].polygon_normalized) == 5
    ann.handle_key(ord("z"))
    assert len(ann.spaces[0].polygon_normalized) == 4
    ann.handle_key(ord("y"))
    assert len(ann.spaces[0].polygon_normalized) == 5

    # Copiar/pegar -> nace como PROPOSED y se acepta con 'a'.
    assert ann.copy_selected_space() is True
    assert ann.paste_space() is True
    assert len(ann.proposals) == 1
    assert ann.proposals[0].status == ProposalStatus.PROPOSED
    ann.handle_key(ord("a"))
    assert len(ann.proposals) == 0
    assert len(ann.spaces) == 2

    # Propagar vecino con 'D'.
    ann.handle_key(ord("D"))
    assert len(ann.proposals) == 1

    # Prevención de doble clic / microarista al dibujar.
    ann._on_mouse(cv2.EVENT_LBUTTONDOWN, 50, 50, 0, None)
    ann._on_mouse(cv2.EVENT_LBUTTONDOWN, 51, 51, 0, None)
    assert len(ann._current_poly_px) == 1
    ann.handle_key(ord("x"))

    # Caché por dirty flag: múltiples renders sin cambiar geometría NO recomputan validación.
    ann._render()
    with patch("app.visualization.polygon_annotator.validate_geometry_detailed") as spy_val:
        ann.viewport.zoom_at(320.0, 240.0, 2.0)
        ann._render()
        ann.viewport.pan_by_screen_delta(15.0, -10.0)
        ann._render()
        assert spy_val.call_count == 0
