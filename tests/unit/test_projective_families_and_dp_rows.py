"""Pruebas unitarias del Bloque 2: familias proyectivas (P^2), DP 1D y confianza heurística."""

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
    PhotometricProfileKind,
    extract_perspective_line_families,
)
from app.geometry.row_generator import ProposalStatus, propose_row_from_band


def _make_seg(
    seg_id: int,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    photo: float = 0.85,
    cont: float = 1.0,
    kind: PhotometricProfileKind = PhotometricProfileKind.PAINT_RIDGE,
) -> DetectedLineSegment:
    import math

    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
    return DetectedLineSegment(
        segment_id=seg_id,
        p1_px=p1,
        p2_px=p2,
        length_px=length,
        angle_deg=ang,
        midpoint_px=(0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])),
        strength=0.9,
        role=LineStructureRole.DIVIDER_CANDIDATE,
        family_id=0,
        method="synthetic",
        photometric_score=photo,
        continuity_score=cont,
        perspective_score=0.9,
        confidence=photo,
        confidence_tier=ConfidenceTier.HIGH if photo >= 0.7 else ConfidenceTier.MEDIUM,
        profile_kind=kind,
    )


def test_perspective_family_groups_strongly_converging_lines_into_one_family() -> None:
    # Punto de fuga finito en (500, -120): abanico angular > 40 grados.
    vp_x, vp_y = 500.0, -120.0
    raw = []
    for base_x in (150.0, 300.0, 500.0, 700.0, 850.0):
        dx, dy = vp_x - base_x, vp_y - 420.0
        p2 = (base_x + 0.45 * dx, 420.0 + 0.45 * dy)
        raw.append((base_x, 420.0, p2[0], p2[1], 1.0, "lsd"))

    weights = [150.0] * len(raw)
    fams, assigns = extract_perspective_line_families(raw, weights, LineFilterConfig())
    assert len(fams) >= 1
    fam0 = fams[0]
    assert len(fam0.member_segment_ids) == 5
    assert fam0.angle_spread_deg >= 35.0
    assert fam0.vanishing_point_px is not None
    assert abs(fam0.vanishing_point_px[0] - vp_x) < 5.0
    assert abs(fam0.vanishing_point_px[1] - vp_y) < 5.0
    assert all(a[0] == 0 and a[1] > 0.85 for a in assigns)


def test_dp_handles_vertical_row_and_keeps_faint_and_irregular_stalls() -> None:
    # Rieles verticales (estilo parking_009) -> divisores horizontales (~0 deg) NO deben ignorarse.
    # Plazas con anchuras variables: 90, 145 (irregular ~1.5x), 100, 95 px.
    ys = [80.0, 170.0, 315.0, 415.0, 510.0]
    segs = [
        _make_seg(0, (120.0, ys[0]), (320.0, ys[0]), photo=0.88),
        # Línea desgastada de bajo contraste (Modificación #1).
        _make_seg(1, (120.0, ys[1]), (320.0, ys[1]), photo=0.35, kind=PhotometricProfileKind.FAINT_OR_AMBIGUOUS),
        _make_seg(2, (120.0, ys[2]), (320.0, ys[2]), photo=0.90),
        # Divisor real que NO toca el riel directamente (fragmento central fuerte, Modificación #1).
        _make_seg(3, (175.0, ys[3]), (265.0, ys[3]), photo=0.92),
        _make_seg(4, (120.0, ys[4]), (320.0, ys[4]), photo=0.88),
    ]
    det = LineDetectionResult(
        segments=tuple(segs),
        dominant_angles_deg=(0.0,),
        intersections_px=(),
        elapsed_ms=1.0,
        method="synthetic",
        raw_count=len(segs),
        merged_count=len(segs),
    )
    res = propose_row_from_band(
        camera_id="cam_vert",
        resolution=(640, 600),
        front_rail_px=[(120.0, 80.0), (120.0, 510.0)],
        back_rail_px=[(320.0, 80.0), (320.0, 510.0)],
        line_result=det,
    )
    assert res.requires_user_intervention is False
    assert len(res.proposals) == 4  # Mantiene la plaza irregular sin subdividirla.
    assert all(p.status == ProposalStatus.PROPOSED for p in res.proposals)
    assert all(p.confidence_explanation_es for p in res.proposals)
    assert any(p.confidence_tier in (ConfidenceTier.HIGH, ConfidenceTier.MEDIUM) for p in res.proposals)


def test_dp_rejects_spurious_internal_vehicle_edge_and_records_reason() -> None:
    # 3 plazas reales en x = 100, 220, 340, 460 + 1 borde espurio corto de parabrisas en x = 165.
    segs = [
        _make_seg(0, (100.0, 100.0), (100.0, 260.0), photo=0.92),
        _make_seg(1, (165.0, 145.0), (165.0, 210.0), photo=0.35, kind=PhotometricProfileKind.FAINT_OR_AMBIGUOUS),
        _make_seg(2, (220.0, 100.0), (220.0, 260.0), photo=0.92),
        _make_seg(3, (340.0, 100.0), (340.0, 260.0), photo=0.92),
        _make_seg(4, (460.0, 100.0), (460.0, 260.0), photo=0.92),
    ]
    det = LineDetectionResult(
        segments=tuple(segs),
        dominant_angles_deg=(90.0,),
        intersections_px=(),
        elapsed_ms=1.0,
        method="synthetic",
        raw_count=len(segs),
        merged_count=len(segs),
    )
    res = propose_row_from_band(
        camera_id="cam_dp",
        resolution=(600, 360),
        front_rail_px=[(100.0, 100.0), (460.0, 100.0)],
        back_rail_px=[(100.0, 260.0), (460.0, 260.0)],
        line_result=det,
    )
    assert len(res.proposals) == 3
    assert any(r.reason == LineRejectionReason.CONTEXTUAL_ROW_REJECTION for r in res.rejected_dividers)
    assert all(p.status == ProposalStatus.PROPOSED for p in res.proposals)
