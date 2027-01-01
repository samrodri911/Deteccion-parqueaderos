"""Pruebas unitarias del Bloque 1: ROI, GroundZones erosionadas, perfil fotométrico y puenteo."""

import numpy as np

from app.geometry.line_filtering import (
    LineFilterConfig,
    LineRejectionReason,
    PhotometricProfileKind,
    SearchROI,
    apply_spatial_roi_and_zone_mask,
    evaluate_photometric_profiles,
    reconstruct_collinear_segments,
)
from app.geometry.parking_space import GroundZone, ZoneType


def test_photometric_profile_separates_ridge_crack_step_and_keeps_faint_line() -> None:
    gray = np.full((240, 400), 110, dtype=np.uint8)
    # 1) Cresta clara simétrica (pintura real) en y=40
    gray[39:42, 40:340] = 215
    # 2) Grieta oscura en y=90
    gray[89:92, 40:340] = 35
    # 3) Escalón unilateral fuerte (sombra / borde de carrocería) en y=140
    gray[140:185, 40:340] = 25
    # 4) Línea pintada muy desgastada (bajo contraste, SNR=1.0) en y=210
    gray[209:212, 40:340] = 115

    segs = [
        (40.0, 40.0, 340.0, 40.0, 0.8, "lsd"),
        (40.0, 90.0, 340.0, 90.0, 0.8, "lsd"),
        (40.0, 140.0, 340.0, 140.0, 0.8, "lsd"),
        (40.0, 210.0, 340.0, 210.0, 0.5, "lsd"),
    ]
    kept, metrics, rejected = evaluate_photometric_profiles(gray, segs, LineFilterConfig())

    kept_ys = {round(s[1]) for s in kept}
    assert 40 in kept_ys
    assert 210 in kept_ys  # Línea desgastada NO se descarta automáticamente.
    assert 90 not in kept_ys
    assert 140 not in kept_ys

    by_y = {round(s[1]): m for s, m in zip(kept, metrics)}
    assert by_y[40].profile_kind == PhotometricProfileKind.PAINT_RIDGE
    assert by_y[210].profile_kind == PhotometricProfileKind.FAINT_OR_AMBIGUOUS

    rej_reasons = {round(r.p1_px[1]): r.reason for r in rejected}
    assert rej_reasons[90] == LineRejectionReason.DARK_CRACK_OR_JOINT
    assert rej_reasons[140] == LineRejectionReason.ASYMMETRIC_STEP_EDGE


def test_eroded_ground_zone_excludes_interior_but_preserves_boundary_touching_divider() -> None:
    lane = GroundZone(
        zone_id="LANE_1",
        camera_id="cam_test",
        zone_type=ZoneType.DRIVING_LANE,
        polygon_normalized=((0.1, 0.5), (0.9, 0.5), (0.9, 0.8), (0.1, 0.8)),
        reference_resolution=(1000, 600),
    )
    roi = SearchROI(
        roi_id="ROI_1",
        camera_id="cam_test",
        polygon_normalized=((0.05, 0.1), (0.95, 0.1), (0.95, 0.9), (0.05, 0.9)),
        reference_resolution=(1000, 600),
    )
    raw = [
        # Completamente dentro del interior del carril (y=390) -> debe rechazarse.
        (250.0, 390.0, 550.0, 390.0, 0.8, "lsd"),
        # Divisor real que termina 4 px dentro del borde superior del carril (y=300..304) -> debe conservarse.
        (400.0, 180.0, 400.0, 304.0, 0.8, "lsd"),
        # Fuera de la ROI -> debe rechazarse.
        (10.0, 20.0, 200.0, 20.0, 0.8, "lsd"),
    ]
    kept, rejected = apply_spatial_roi_and_zone_mask(
        raw,
        (1000, 600),
        LineFilterConfig(),
        search_rois=[roi],
        exclusion_zones=[lane],
    )
    assert len(kept) == 1
    assert abs(kept[0][0] - 400.0) < 1.0
    assert kept[0][3] >= 303.0  # Extremo limítrofe preservado.

    reasons = {r.reason for r in rejected}
    assert LineRejectionReason.INSIDE_EXCLUDED_GROUND_ZONE in reasons
    assert LineRejectionReason.OUTSIDE_SEARCH_ROI in reasons


def test_conservative_bridging_unites_aligned_paint_stubs_but_rejects_offset_segments() -> None:
    gray = np.full((300, 500), 100, dtype=np.uint8)
    gray[149:152, 50:120] = 220
    gray[149:152, 140:210] = 220  # Mismo eje y=150, brecha de 20 px (~3.4% diag, oclusión parcial).
    gray[162:165, 290:360] = 220  # Escalonado 12 px en Y -> NO debe unirse.

    segs = [
        (50.0, 150.0, 120.0, 150.0, 0.9, "lsd"),
        (140.0, 150.0, 210.0, 150.0, 0.9, "lsd"),
        (290.0, 162.0, 360.0, 162.0, 0.9, "lsd"),
    ]
    cfg = LineFilterConfig(enable_conservative_bridging=True)
    kept, metrics, _ = evaluate_photometric_profiles(gray, segs, cfg)
    bridged, _, cont_scores, recon_flags = reconstruct_collinear_segments(
        kept, metrics, (500, 300), cfg
    )
    assert len(bridged) == 2  # Solo se unieron los dos muñones colineales.
    assert any(recon_flags)
    assert all(0.0 < c <= 1.0 for c in cont_scores)
