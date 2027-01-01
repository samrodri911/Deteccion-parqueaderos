"""Prueba de integración del flujo completo semiautomático (M0..M6)."""

from pathlib import Path

import cv2
import numpy as np

from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.parking_space import GroundZone, ZoneType
from app.geometry.row_generator import ProposalStatus
from app.geometry.versioning import compare_geometry_versions, save_geometry_draft
from app.visualization.polygon_annotator import PolygonAnnotator


def test_full_semiauto_row_proposal_accept_and_zone_preservation(tmp_path: Path) -> None:
    img = np.full((360, 640, 3), 65, dtype=np.uint8)
    cv2.line(img, (60, 90), (580, 90), (240, 240, 240), 3)
    cv2.line(img, (60, 250), (580, 250), (240, 240, 240), 3)
    for x in (100, 220, 340, 460, 560):
        cv2.line(img, (x, 90), (x, 250), (240, 240, 240), 3)

    zone = GroundZone(
        zone_id="LANE_CENTER",
        camera_id="cam_int",
        zone_type=ZoneType.DRIVING_LANE,
        polygon_normalized=((0.05, 0.72), (0.95, 0.72), (0.95, 0.92), (0.05, 0.92)),
        reference_resolution=(640, 360),
    )
    out_yaml = tmp_path / "draft_cam_int.yaml"
    ann = PolygonAnnotator(
        reference_image=img,
        camera_id="cam_int",
        output_yaml=out_yaml,
        initial_zones=[zone],
    )

    # Activar asistente de fila M3 con 4 clics de banda.
    ann.handle_key(ord("r"))
    for pt in [(100, 90), (560, 90), (100, 250), (560, 250)]:
        ann._on_mouse(cv2.EVENT_LBUTTONDOWN, pt[0], pt[1], 0, None)

    assert len(ann.proposals) >= 3
    assert all(p.status == ProposalStatus.PROPOSED for p in ann.proposals)
    assert len(ann.spaces) == 0

    # Aceptar en lote y guardar.
    ann.handle_key(ord("A"))
    assert len(ann.spaces) >= 3
    assert len(ann.proposals) == 0
    assert ann._save_to_yaml() is True

    reloaded = load_camera_geometry(out_yaml)
    assert len(reloaded.spaces) == len(ann.spaces)
    assert len(reloaded.zones) == 1
    assert reloaded.zones[0].zone_id == "LANE_CENTER"

    # Guardar una copia protegida redirigida a draft_dir sin alterar la fuente.
    canon_dir = tmp_path / "canon"
    canon_dir.mkdir()
    canon_file = canon_dir / "parking_005_geometry.yaml"
    save_geometry_draft(reloaded, canon_file, allow_canonical_overwrite=True, canonical_dir=canon_dir)
    diff = compare_geometry_versions(load_camera_geometry(canon_file), reloaded)
    assert diff.preserves_all_original_spaces is True
    assert diff.zones_intact is True


def test_search_roi_workflow_and_confidence_explanations(tmp_path: Path) -> None:
    img = np.full((360, 640, 3), 65, dtype=np.uint8)
    # Fila de 3 plazas reales + línea ruidosa dentro de DRIVING_LANE.
    cv2.line(img, (80, 90), (440, 90), (240, 240, 240), 3)
    cv2.line(img, (80, 220), (440, 220), (240, 240, 240), 3)
    for x in (80, 200, 320, 440):
        cv2.line(img, (x, 90), (x, 220), (240, 240, 240), 3)
    cv2.line(img, (100, 300), (500, 300), (240, 240, 240), 3)

    zone = GroundZone(
        zone_id="LANE_TEST",
        camera_id="cam_roi",
        zone_type=ZoneType.DRIVING_LANE,
        polygon_normalized=((0.05, 0.72), (0.95, 0.72), (0.95, 0.94), (0.05, 0.94)),
        reference_resolution=(640, 360),
    )
    ann = PolygonAnnotator(
        reference_image=img,
        camera_id="cam_roi",
        output_yaml=tmp_path / "roi_out.yaml",
        initial_zones=[zone],
    )
    # Crear SearchROI con 'o' (no altera spaces ni zones).
    for pt in [(60, 70), (470, 70), (470, 240), (60, 240)]:
        ann._on_mouse(cv2.EVENT_LBUTTONDOWN, pt[0], pt[1], 0, None)
    ann.handle_key(ord("o"))
    assert len(ann.search_rois) == 1
    assert len(ann.spaces) == 0
    assert len(ann.zones) == 1

    # Generar propuestas DP dentro de la ROI.
    ann.handle_key(ord("r"))
    for pt in [(80, 90), (440, 90), (80, 220), (440, 220)]:
        ann._on_mouse(cv2.EVENT_LBUTTONDOWN, pt[0], pt[1], 0, None)
    assert len(ann.proposals) == 3
    assert all(p.status == ProposalStatus.PROPOSED for p in ann.proposals)
    assert all(p.confidence_explanation_es for p in ann.proposals)

    # Limpiar SearchROI con 'O' sin tocar zonas ni propuestas.
    ann.handle_key(ord("O"))
    assert len(ann.search_rois) == 0
    assert len(ann.zones) == 1
