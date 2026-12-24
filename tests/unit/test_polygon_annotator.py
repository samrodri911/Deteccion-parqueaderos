"""Pruebas unitarias del flujo lógico de PolygonAnnotator (sin bloquear en waitKey)."""

from pathlib import Path

import cv2
import numpy as np

from app.calibration.calibration_models import ReferencePlaneSpec, destination_quad_with_margin
from app.calibration.camera_calibrator import calibrate_camera
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.parking_space import ParkingSpace
from app.visualization.polygon_annotator import PolygonAnnotator


def test_polygon_annotator_edit_undo_overlap_and_roundtrip(tmp_path: Path) -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    spec = ReferencePlaneSpec(output_width=600, output_height=400)
    cal = calibrate_camera(
        camera_id="cam_ann",
        reference_resolution=(640, 480),
        image_points=[(100.0, 120.0), (540.0, 120.0), (600.0, 420.0), (40.0, 420.0)],
        plane_points=destination_quad_with_margin(400.0, 260.0, 100.0, 70.0),
        plane_spec=spec,
    )
    initial_space = ParkingSpace(
        space_id="A01",
        camera_id="cam_ann",
        polygon_normalized=((0.2, 0.3), (0.4, 0.3), (0.4, 0.6), (0.2, 0.6)),
        reference_resolution=(640, 480),
    )
    out_yaml = tmp_path / "ann.yaml"
    ann = PolygonAnnotator(
        reference_image=img,
        camera_id="cam_ann",
        output_yaml=out_yaml,
        initial_spaces=[initial_space],
        initial_calibration=cal,
    )

    # Puntos de calibración cargados y visibles.
    assert len(ann._cal_points_px) == 4
    assert ann.selected_space_id == "A01"

    # Dibujar polígono irregular de 5 vértices superpuesto con A01.
    for pt in [(180, 180), (280, 180), (300, 260), (240, 280), (190, 250)]:
        ann._on_mouse(cv2.EVENT_LBUTTONDOWN, pt[0], pt[1], 0, None)
    ann.handle_key(ord("c"))
    assert len(ann.spaces) == 2
    assert "ADVERTENCIA" in ann._status_message

    # Quitar último vértice del espacio seleccionado (5 -> 4).
    ann.handle_key(ord("u"))
    assert len(ann.spaces[-1].polygon_normalized) == 4

    # Borrar y deshacer.
    ann.handle_key(ord("d"))
    assert len(ann.spaces) == 1
    ann.handle_key(ord("z"))
    assert len(ann.spaces) == 2

    # Guardar y recargar YAML conservando calibración y espacios.
    assert ann.handle_key(ord("s")) is True
    assert out_yaml.is_file()
    reloaded = load_camera_geometry(out_yaml)
    assert len(reloaded.spaces) == 2
    assert reloaded.calibration is not None and reloaded.calibration.is_valid

    # Cancelar dibujo pendiente y salir.
    ann._on_mouse(cv2.EVENT_LBUTTONDOWN, 50, 50, 0, None)
    ann.handle_key(ord("x"))
    assert len(ann._current_poly_px) == 0
    assert ann.handle_key(ord("q")) is False
