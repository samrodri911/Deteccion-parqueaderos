"""Pruebas unitarias de precisión semiautomática, rechazo de ruido y abstención (R3/R4/R7)."""

from __future__ import annotations

import math

import numpy as np

from app.geometry.line_detector import (
    DetectedLineSegment,
    LineDetectionResult,
    LineStructureRole,
)
from app.geometry.line_filtering import (
    ConfidenceTier,
    LineFilterConfig,
    LineRejectionReason,
    PerspectiveLineFamily,
    PhotometricProfileKind,
    evaluate_photometric_profiles,
)
from app.geometry.row_detector import (
    _band_perpendicular_depths_px,
    _is_vertical_family_id,
    detect_parking_rows,
    propose_parking_search_roi,
)


def _mk_seg(
    sid: int,
    p1: tuple[float, float],
    p2: tuple[float, float],
    fam: int,
    role: LineStructureRole = LineStructureRole.DIVIDER_CANDIDATE,
    profile: PhotometricProfileKind = PhotometricProfileKind.PAINT_RIDGE,
) -> DetectedLineSegment:
    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
    return DetectedLineSegment(
        segment_id=sid,
        p1_px=p1,
        p2_px=p2,
        length_px=length,
        angle_deg=ang,
        midpoint_px=(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])),
        strength=0.9,
        role=role,
        family_id=fam,
        method="lsd",
        photometric_score=0.88 if profile == PhotometricProfileKind.PAINT_RIDGE else 0.35,
        confidence=0.85 if profile == PhotometricProfileKind.PAINT_RIDGE else 0.35,
        confidence_tier=ConfidenceTier.HIGH if profile == PhotometricProfileKind.PAINT_RIDGE else ConfidenceTier.LOW,
        profile_kind=profile,
    )


def test_photometric_filter_rejects_unilateral_step_and_keeps_paint_ridge() -> None:
    gray = np.full((300, 400), 70, dtype=np.uint8)
    # Escalón unilateral puro (sombra/fachada): lado derecho claro, lado izquierdo oscuro.
    gray[40:260, 220:] = 180
    # Línea pintada real (cresta bilateral clara sobre asfalto).
    gray[40:260, 98:103] = 235

    segs = [
        (100.0, 50.0, 100.0, 250.0, 0.9, "lsd"),
        (220.0, 50.0, 220.0, 250.0, 0.9, "lsd"),
    ]
    kept, metrics, rejected = evaluate_photometric_profiles(gray, segs, LineFilterConfig())
    assert len(kept) == 1
    assert kept[0][0] == 100.0
    assert metrics[0].profile_kind == PhotometricProfileKind.PAINT_RIDGE
    assert any(r.reason == LineRejectionReason.ASYMMETRIC_STEP_EDGE for r in rejected)


def test_vertical_facade_family_without_horizontal_rails_is_rejected() -> None:
    segs = [
        _mk_seg(i, (100.0 + i * 25.0, 40.0), (100.0 + i * 25.0, 220.0), 0)
        for i in range(6)
    ]
    lr = LineDetectionResult(
        segments=tuple(segs),
        dominant_angles_deg=(90.0,),
        intersections_px=(),
        elapsed_ms=1.0,
        method="lsd",
        raw_count=len(segs),
        merged_count=len(segs),
        families=(
            PerspectiveLineFamily(0, (0.0, 1.0, 0.0), None, tuple(range(6)), 900.0, 90.0, 1.0),
        ),
    )
    vert_ids = _is_vertical_family_id(lr, (1280, 720), 12.0)
    assert 0 in vert_ids
    roi = propose_parking_search_roi(lr, "cam_facade", (1280, 720))
    assert roi.is_fallback is True
    rows_res = detect_parking_rows(lr, "cam_facade", (1280, 720))
    assert len(rows_res.rows) == 0


def test_perpendicular_depth_rejects_shifted_thin_curb_ribbon() -> None:
    # Dos segmentos casi colineales separados 6 px verticalmente pero desplazados 120 px en X.
    f_rail = ((100.0, 400.0), (900.0, 400.0))
    b_rail = ((220.0, 406.0), (1020.0, 406.0))
    d_min, d_med, _d_max = _band_perpendicular_depths_px(f_rail, b_rail)
    assert d_med < 10.0
    assert d_min < 10.0


def test_chromatic_non_pavement_flank_downgrades_foliage_edge() -> None:
    # Imagen BGR con césped/vegetación saturada a ambos lados de una franja clara.
    bgr = np.full((300, 400, 3), (40, 150, 40), dtype=np.uint8)
    bgr[40:260, 98:103] = (235, 235, 235)
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    segs = [(100.0, 50.0, 100.0, 250.0, 0.9, "lsd")]
    kept, metrics, _rejected = evaluate_photometric_profiles(
        gray,
        segs,
        LineFilterConfig(),
        image_bgr=bgr,
    )
    assert len(kept) == 1
    assert metrics[0].profile_kind != PhotometricProfileKind.PAINT_RIDGE
    assert metrics[0].photometric_score <= 0.28


def test_two_line_isolated_pair_without_rail_or_stub_is_abstained() -> None:
    segs = [
        _mk_seg(0, (300.0, 300.0), (300.0, 420.0), 0),
        _mk_seg(1, (400.0, 300.0), (400.0, 420.0), 0),
    ]
    lr = LineDetectionResult(
        segments=tuple(segs),
        dominant_angles_deg=(90.0,),
        intersections_px=(),
        elapsed_ms=1.0,
        method="lsd",
        raw_count=2,
        merged_count=2,
        families=(
            PerspectiveLineFamily(0, (0.0, 1.0, 0.0), None, (0, 1), 240.0, 90.0, 1.0),
        ),
    )
    res = detect_parking_rows(lr, "cam_pair", (1000, 700))
    assert len(res.rows) == 0
    assert all(r.estimated_stall_count > 0 for r in res.rows)


def test_radial_vanishing_point_horizontal_row_is_detected() -> None:
    # Simula una fila horizontal frontal con divisores que convergen a un punto de fuga finito (como parking_007).
    vp = (640.0, 120.0)
    segs: list[DetectedLineSegment] = []
    sid = 0
    f_xs = [240.0, 360.0, 480.0, 600.0, 720.0, 840.0]
    for fx in f_xs:
        p_front = (fx, 520.0)
        t = 0.38
        p_back = (fx + t * (vp[0] - fx), 520.0 + t * (vp[1] - 520.0))
        segs.append(_mk_seg(sid, p_back, p_front, 0))
        sid += 1
    segs.append(_mk_seg(sid, (200.0, 520.0), (880.0, 520.0), 1, LineStructureRole.ROW_RAIL_CANDIDATE))
    sid += 1
    fam0_ids = tuple(range(len(f_xs)))
    lr = LineDetectionResult(
        segments=tuple(segs),
        dominant_angles_deg=(90.0, 0.0),
        intersections_px=(),
        elapsed_ms=1.0,
        method="lsd",
        raw_count=len(segs),
        merged_count=len(segs),
        families=(
            PerspectiveLineFamily(0, (0.0, 1.0, 0.0), vp, fam0_ids, 900.0, 90.0, 42.0),
            PerspectiveLineFamily(1, (1.0, 0.0, 0.0), None, (len(f_xs),), 680.0, 0.0, 1.0),
        ),
    )
    res = detect_parking_rows(lr, "cam_radial", (1280, 720))
    assert len(res.rows) == 1
    assert res.rows[0].estimated_stall_count == 5
    assert all(r.estimated_stall_count > 0 for r in res.rows)
