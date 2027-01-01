"""Pruebas unitarias para M3 (generación semiautomática de filas y vecinos)."""

import cv2
import numpy as np
import pytest

from app.geometry.line_detector import LineDetectorConfig, detect_parking_lines
from app.geometry.parking_space import ParkingSpace, SpaceOrigin
from app.geometry.row_generator import (
    ProposalStatus,
    propose_neighbors_from_seeds,
    propose_row_from_band,
)


def test_propose_row_preserves_variable_widths_and_fills_occluded_gap() -> None:
    img = np.full((360, 800, 3), 70, dtype=np.uint8)
    # Rieles y divisores con anchos variables: 80px, 120px, brecha oculta (200px -> 2 plazas), 100px.
    xs = [100, 180, 300, 500, 600]
    cv2.line(img, (80, 100), (620, 100), (240, 240, 240), 3)
    cv2.line(img, (80, 260), (620, 260), (240, 240, 240), 3)
    for x in xs:
        cv2.line(img, (x, 100), (x, 260), (240, 240, 240), 3)

    lines = detect_parking_lines(img, LineDetectorConfig(method="lsd"))
    res = propose_row_from_band(
        camera_id="cam_m3",
        resolution=(800, 360),
        front_rail_px=[(100.0, 100.0), (600.0, 100.0)],
        back_rail_px=[(100.0, 260.0), (600.0, 260.0)],
        line_result=lines,
    )
    assert res.requires_user_intervention is False
    assert len(res.proposals) >= 4
    assert all(p.status == ProposalStatus.PROPOSED for p in res.proposals)

    # Verificar que se respetaron anchuras distintas (no rectángulos idénticos).
    widths = []
    for prop in res.proposals:
        pts = prop.space.to_pixel_polygon((800, 360))
        widths.append(max(p[0] for p in pts) - min(p[0] for p in pts))
    assert max(widths) - min(widths) >= 15.0
    # Debe existir al menos una plaza marcada como RECONSTRUCTED por el hueco oculto.
    assert any(p.space.origin == SpaceOrigin.RECONSTRUCTED for p in res.proposals)


def test_propose_row_requests_intervention_when_evidence_is_insufficient() -> None:
    blank = np.full((300, 500, 3), 80, dtype=np.uint8)
    lines = detect_parking_lines(blank, LineDetectorConfig(method="lsd"))
    res = propose_row_from_band(
        camera_id="cam_empty",
        resolution=(500, 300),
        front_rail_px=[(50.0, 100.0), (450.0, 100.0)],
        back_rail_px=[(50.0, 220.0), (450.0, 220.0)],
        line_result=lines,
    )
    assert res.requires_user_intervention is True
    assert res.proposals == ()
    assert res.intervention_reason is not None


def test_propose_neighbors_from_seeds_keeps_seed_intact_and_status_proposed() -> None:
    seed = ParkingSpace(
        space_id="S01",
        camera_id="cam_seed",
        polygon_normalized=((0.10, 0.25), (0.22, 0.25), (0.24, 0.55), (0.12, 0.55)),
        reference_resolution=(1000, 600),
    )
    orig_norm = seed.polygon_normalized
    res = propose_neighbors_from_seeds(seed_spaces=[seed], count=2, direction="forward")
    assert res.requires_user_intervention is False
    assert len(res.proposals) == 2
    assert all(p.status == ProposalStatus.PROPOSED for p in res.proposals)
    assert seed.polygon_normalized == orig_norm
    p1 = res.proposals[0].space.to_pixel_polygon((1000, 600))
    assert p1[0][0] == pytest.approx(220.0, abs=0.5)
