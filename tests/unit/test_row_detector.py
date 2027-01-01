"""Pruebas unitarias de la Etapa II: Auto-ROI y descubrimiento automático de filas."""

import math

from app.geometry.line_detector import (
    DetectedLineSegment,
    LineDetectionResult,
    LineStructureRole,
)
from app.geometry.line_filtering import (
    ConfidenceTier,
    PerspectiveLineFamily,
    PhotometricProfileKind,
)
from app.geometry.row_detector import (
    RowReadinessStatus,
    detect_parking_rows,
    propose_parking_search_roi,
)


def _mk_seg(
    sid: int,
    p1: tuple[float, float],
    p2: tuple[float, float],
    family_id: int,
    role: LineStructureRole,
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
        family_id=family_id,
        method="lsd",
        photometric_score=0.92 if profile == PhotometricProfileKind.PAINT_RIDGE else 0.5,
        confidence=0.88,
        confidence_tier=ConfidenceTier.HIGH,
        profile_kind=profile,
    )


def _make_two_row_lot() -> LineDetectionResult:
    segs: list[DetectedLineSegment] = []
    sid = 0
    fam0: list[int] = []
    fam1: list[int] = []

    # Fila superior: 5 divisores (incluye 1 plaza más ancha tipo PMR entre x=360 y x=520).
    for x in (160.0, 260.0, 360.0, 520.0, 620.0):
        segs.append(_mk_seg(sid, (x, 220.0), (x, 340.0), 0, LineStructureRole.DIVIDER_CANDIDATE))
        fam0.append(sid)
        sid += 1
    segs.append(_mk_seg(sid, (150.0, 220.0), (630.0, 220.0), 1, LineStructureRole.ROW_RAIL_CANDIDATE))
    fam1.append(sid)
    sid += 1
    segs.append(_mk_seg(sid, (150.0, 340.0), (630.0, 340.0), 1, LineStructureRole.ROW_RAIL_CANDIDATE))
    fam1.append(sid)
    sid += 1

    # Fila inferior: 4 divisores verticales claros.
    for x in (160.0, 260.0, 360.0, 460.0):
        segs.append(_mk_seg(sid, (x, 450.0), (x, 590.0), 0, LineStructureRole.DIVIDER_CANDIDATE))
        fam0.append(sid)
        sid += 1
    segs.append(_mk_seg(sid, (150.0, 450.0), (470.0, 450.0), 1, LineStructureRole.ROW_RAIL_CANDIDATE))
    fam1.append(sid)
    sid += 1
    segs.append(_mk_seg(sid, (150.0, 590.0), (470.0, 590.0), 1, LineStructureRole.ROW_RAIL_CANDIDATE))
    fam1.append(sid)
    sid += 1

    families = (
        PerspectiveLineFamily(0, (0.0, 1.0, 0.0), None, tuple(fam0), 1200.0, 90.0, 1.0),
        PerspectiveLineFamily(1, (1.0, 0.0, 0.0), None, tuple(fam1), 1600.0, 0.0, 1.0),
    )
    return LineDetectionResult(
        segments=tuple(segs),
        dominant_angles_deg=(90.0, 0.0),
        intersections_px=(),
        elapsed_ms=4.0,
        method="lsd",
        raw_count=len(segs),
        merged_count=len(segs),
        families=families,
    )


def test_auto_roi_and_two_row_discovery() -> None:
    line_res = _make_two_row_lot()
    roi_prop = propose_parking_search_roi(line_res, "cam_rows", (1000, 700))
    assert not roi_prop.is_fallback
    assert len(roi_prop.roi.polygon_normalized) >= 4

    det_res = detect_parking_rows(
        line_res,
        "cam_rows",
        (1000, 700),
        search_roi=roi_prop.roi,
    )
    assert len(det_res.rows) == 2
    assert det_res.total_proposals >= 6
    assert all(r.readiness != RowReadinessStatus.INSUFFICIENT_EVIDENCE for r in det_res.rows)


def test_empty_scene_falls_back_and_abstains() -> None:
    empty = LineDetectionResult(
        segments=(),
        dominant_angles_deg=(),
        intersections_px=(),
        elapsed_ms=1.0,
        method="lsd",
        raw_count=0,
        merged_count=0,
        families=(),
    )
    roi_prop = propose_parking_search_roi(empty, "cam_empty", (1280, 720))
    assert roi_prop.is_fallback is True
    assert roi_prop.confidence_tier == ConfidenceTier.LOW

    det_res = detect_parking_rows(empty, "cam_empty", (1280, 720))
    assert len(det_res.rows) == 0
    assert len(det_res.abstained_notes_es) >= 1
