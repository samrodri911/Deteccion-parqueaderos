"""Filtrado espacial, perfil fotométrico adaptativo, reconstrucción y familias proyectivas.

Diseñado para no convertir señales individuales en reglas absolutas:
- Las líneas pintadas desgastadas o sombreadas (``FAINT_OR_AMBIGUOUS``) se
  conservan con puntuación suave para combinarse con geometría y contexto.
- Las ``GroundZone``s excluidas se erosionan hacia adentro antes de recortar
  segmentos, preservando los extremos de divisiones reales que tocan o
  atraviesan ligeramente bordes limítrofes (p. ej. el carril).
- Los umbrales escalan con la resolución de imagen, la posición vertical en
  perspectiva y el ruido local del parche de pavimento.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math

import cv2
import numpy as np
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import unary_union

from app.geometry.parking_space import GroundZone, ZoneType


class PhotometricProfileKind(str, Enum):
    """Clasificación transversal adaptativa de un segmento en luminancia cruda."""

    PAINT_RIDGE = "paint_ridge"
    FAINT_OR_AMBIGUOUS = "faint_or_ambiguous"
    DARK_CRACK_OR_JOINT = "dark_crack_or_joint"
    ASYMMETRIC_STEP_EDGE = "asymmetric_step_edge"


class LineRejectionReason(str, Enum):
    """Motivo explícito y auditable de descarte de un segmento candidato."""

    OUTSIDE_SEARCH_ROI = "outside_search_roi"
    INSIDE_EXCLUDED_GROUND_ZONE = "inside_excluded_ground_zone"
    DARK_CRACK_OR_JOINT = "dark_crack_or_joint"
    ASYMMETRIC_STEP_EDGE = "asymmetric_step_edge"
    TOO_SHORT_AFTER_CLIP = "too_short_after_clip"
    INCOMPATIBLE_PERSPECTIVE_FAMILY = "incompatible_perspective_family"
    CONTEXTUAL_ROW_REJECTION = "contextual_row_rejection"


class ConfidenceTier(str, Enum):
    """Nivel heurístico de confianza (NO es una probabilidad calibrada)."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class SearchROI:
    """Región de búsqueda independiente por cámara en coordenadas normalizadas ``[0, 1]``."""

    roi_id: str
    camera_id: str
    polygon_normalized: tuple[tuple[float, float], ...]
    reference_resolution: tuple[int, int]
    enabled: bool = True

    def to_pixel_polygon(
        self,
        resolution: tuple[int, int] | None = None,
    ) -> list[tuple[float, float]]:
        w, h = resolution if resolution is not None else self.reference_resolution
        return [(x * float(w), y * float(h)) for x, y in self.polygon_normalized]


@dataclass(frozen=True)
class PhotometricProfileMetrics:
    """Métricas fotométricas transversales medidas sobre luminancia original (sin CLAHE)."""

    ridge_contrast: float
    valley_contrast: float
    step_asymmetry: float
    local_noise_sigma: float
    ridge_snr: float
    valley_snr: float
    step_snr: float
    estimated_stripe_width_px: float
    has_antiparallel_twin: bool
    profile_kind: PhotometricProfileKind
    photometric_score: float


@dataclass(frozen=True)
class RejectedLineSegment:
    """Registro trazable de un segmento descartado y su motivo."""

    p1_px: tuple[float, float]
    p2_px: tuple[float, float]
    length_px: float
    angle_deg: float
    reason: LineRejectionReason
    detail: str
    measured_snr: float = 0.0


@dataclass(frozen=True)
class PerspectiveLineFamily:
    """Haz proyectivo de rectas concurrentes en un punto de fuga ``v in P^2``."""

    family_id: int
    vanishing_point_homog: tuple[float, float, float]
    vanishing_point_px: tuple[float, float] | None
    member_segment_ids: tuple[int, ...]
    total_weight_px: float
    mean_angle_deg: float
    angle_spread_deg: float


@dataclass(frozen=True)
class LineFilterConfig:
    """Parámetros adaptativos y configurables para filtrado espacial, fotométrico y proyectivo."""

    # Filtrado espacial (ROI + GroundZones erosionadas para proteger bordes limítrofes)
    excluded_zone_types: tuple[ZoneType, ...] = (
        ZoneType.DRIVING_LANE,
        ZoneType.SIDEWALK_CURB,
        ZoneType.OBSTACLE,
    )
    zone_boundary_erosion_ratio_of_diag: float = 0.007
    zone_boundary_erosion_floor_px: float = 6.0
    min_kept_length_ratio_of_diag: float = 0.012
    min_kept_length_floor_px: float = 12.0

    # Perfil fotométrico transversal adaptativo (en SNR local, nunca gris absoluto fijo)
    enable_photometric_filter: bool = True
    stripe_width_diag_ratio_range: tuple[float, float] = (0.0018, 0.0075)
    local_sigma_floor: float = 5.0
    ridge_snr_strong: float = 1.85
    crack_valley_snr_reject: float = 1.55
    crack_max_ridge_snr: float = 0.15
    step_asymmetry_snr_reject: float = 2.65
    step_max_ridge_to_step_ratio: float = 0.11

    # Reconstrucción conservadora de fragmentos interrumpidos por oclusión (evita encadenamiento bola de nieve)
    enable_conservative_bridging: bool = True
    max_bridge_gap_diag_ratio: float = 0.042
    max_bridge_gap_length_mult: float = 1.6
    bridge_angle_tol_deg: float = 4.0
    bridge_endpoint_tol_min_px: float = 2.0
    bridge_endpoint_tol_max_px: float = 3.8

    # Familias proyectivas por punto de fuga (Bloque 2)
    enable_perspective_families: bool = True
    max_perspective_families: int = 4
    vp_ransac_iters: int = 120
    vp_base_angle_tol_deg: float = 4.5
    vp_max_angle_tol_deg: float = 11.5
    vp_min_family_members: int = 3


def confidence_tier_from_score(score: float) -> ConfidenceTier:
    """Convierte una puntuación heurística ``[0, 1]`` en nivel ``HIGH/MEDIUM/LOW``."""
    if score >= 0.70:
        return ConfidenceTier.HIGH
    if score >= 0.42:
        return ConfidenceTier.MEDIUM
    return ConfidenceTier.LOW


def _angle_deg_180(x1: float, y1: float, x2: float, y2: float) -> float:
    return float(math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0)


def _angular_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _safe_polygon(pts: Sequence[tuple[float, float]]) -> Polygon | None:
    if len(pts) < 3:
        return None
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, Polygon) and poly.area > 1.0:
        return poly
    return None


def _build_eroded_exclusion_geometry(
    exclusion_zones: Sequence[GroundZone],
    resolution: tuple[int, int],
    cfg: LineFilterConfig,
):
    """Construye la unión de interiores erosionados de ``GroundZone``s excluidas."""
    diag = math.hypot(float(resolution[0]), float(resolution[1]))
    erosion_px = max(cfg.zone_boundary_erosion_floor_px, diag * cfg.zone_boundary_erosion_ratio_of_diag)
    excluded_polys = []
    for zn in exclusion_zones:
        if zn.zone_type not in cfg.excluded_zone_types:
            continue
        poly = _safe_polygon(zn.to_pixel_polygon(resolution))
        if poly is None:
            continue
        eroded = poly.buffer(-erosion_px)
        if not eroded.is_empty and eroded.area > 1.0:
            excluded_polys.append(eroded)
    return unary_union(excluded_polys) if excluded_polys else None


def _extract_linestrings(geom) -> list[LineString]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, LineString):
        return [geom] if geom.length > 0.5 else []
    if isinstance(geom, MultiLineString):
        return [ls for ls in geom.geoms if ls.length > 0.5]
    if hasattr(geom, "geoms"):
        out: list[LineString] = []
        for g in geom.geoms:
            out.extend(_extract_linestrings(g))
        return out
    return []


def apply_spatial_roi_and_zone_mask(
    raw_segments: Sequence[tuple[float, float, float, float, float, str]],
    resolution: tuple[int, int],
    cfg: LineFilterConfig,
    *,
    search_rois: Sequence[SearchROI] = (),
    roi_polygon_px: Sequence[tuple[float, float]] | None = None,
    exclusion_zones: Sequence[GroundZone] = (),
) -> tuple[list[tuple[float, float, float, float, float, str]], list[RejectedLineSegment]]:
    """Recorta segmentos contra ROIs de búsqueda e interiores erosionados de ``GroundZone``s."""
    diag = math.hypot(float(resolution[0]), float(resolution[1]))
    min_kept_len = max(cfg.min_kept_length_floor_px, diag * cfg.min_kept_length_ratio_of_diag)

    roi_polys = []
    if roi_polygon_px is not None and len(roi_polygon_px) >= 3:
        rp = _safe_polygon(roi_polygon_px)
        if rp is not None:
            roi_polys.append(rp)
    for roi in search_rois:
        if not roi.enabled:
            continue
        rp = _safe_polygon(roi.to_pixel_polygon(resolution))
        if rp is not None:
            roi_polys.append(rp)
    roi_union = unary_union(roi_polys) if roi_polys else None
    excl_union = _build_eroded_exclusion_geometry(exclusion_zones, resolution, cfg)

    if roi_union is None and excl_union is None:
        return list(raw_segments), []

    kept: list[tuple[float, float, float, float, float, str]] = []
    rejected: list[RejectedLineSegment] = []

    for x1, y1, x2, y2, strength, method in raw_segments:
        orig_len = math.hypot(x2 - x1, y2 - y1)
        orig_ang = _angle_deg_180(x1, y1, x2, y2)
        geom = LineString([(x1, y1), (x2, y2)])

        if roi_union is not None:
            geom = geom.intersection(roi_union)
            if geom.is_empty:
                rejected.append(
                    RejectedLineSegment(
                        p1_px=(x1, y1),
                        p2_px=(x2, y2),
                        length_px=orig_len,
                        angle_deg=orig_ang,
                        reason=LineRejectionReason.OUTSIDE_SEARCH_ROI,
                        detail="Fuera de la ROI de búsqueda configurada.",
                    )
                )
                continue

        had_zone_clip = False
        if excl_union is not None and geom.intersects(excl_union):
            after = geom.difference(excl_union)
            if after.is_empty or after.length < geom.length - 0.5:
                had_zone_clip = True
            geom = after
            if geom.is_empty:
                rejected.append(
                    RejectedLineSegment(
                        p1_px=(x1, y1),
                        p2_px=(x2, y2),
                        length_px=orig_len,
                        angle_deg=orig_ang,
                        reason=LineRejectionReason.INSIDE_EXCLUDED_GROUND_ZONE,
                        detail="Completamente dentro del interior erosionado de una GroundZone excluida.",
                    )
                )
                continue

        pieces = _extract_linestrings(geom)
        useful_pieces = [ls for ls in pieces if ls.length >= min_kept_len]
        if not useful_pieces:
            reason = (
                LineRejectionReason.INSIDE_EXCLUDED_GROUND_ZONE
                if had_zone_clip
                else LineRejectionReason.TOO_SHORT_AFTER_CLIP
            )
            rejected.append(
                RejectedLineSegment(
                    p1_px=(x1, y1),
                    p2_px=(x2, y2),
                    length_px=orig_len,
                    angle_deg=orig_ang,
                    reason=reason,
                    detail="Longitud restante insuficiente tras recorte espacial.",
                )
            )
            continue

        for ls in useful_pieces:
            c = ls.coords
            kept.append((float(c[0][0]), float(c[0][1]), float(c[-1][0]), float(c[-1][1]), strength, method))

    return kept, rejected


def _detect_antiparallel_twins(
    segments: Sequence[tuple[float, float, float, float, float, str]],
    max_twin_dist_px: float,
) -> list[bool]:
    """Detecta pares paralelos muy próximos que suelen ser ambos bordes de una franja pintada."""
    n = len(segments)
    has_twin = [False] * n
    if n < 2:
        return has_twin

    angs = [_angle_deg_180(s[0], s[1], s[2], s[3]) for s in segments]
    mids = [(0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])) for s in segments]
    for i in range(n):
        ux = math.cos(math.radians(angs[i]))
        uy = math.sin(math.radians(angs[i]))
        nx, ny = -uy, ux
        mx_i, my_i = mids[i]
        for j in range(i + 1, n):
            if _angular_diff_deg(angs[i], angs[j]) > 5.0:
                continue
            dx = mids[j][0] - mx_i
            dy = mids[j][1] - my_i
            perp = abs(dx * nx + dy * ny)
            if 1.2 <= perp <= max_twin_dist_px:
                along = abs(dx * ux + dy * uy)
                if along <= 0.65 * max(
                    math.hypot(segments[i][2] - segments[i][0], segments[i][3] - segments[i][1]),
                    math.hypot(segments[j][2] - segments[j][0], segments[j][3] - segments[j][1]),
                ):
                    has_twin[i] = True
                    has_twin[j] = True
    return has_twin


def evaluate_photometric_profiles(
    gray_raw: np.ndarray,
    segments: Sequence[tuple[float, float, float, float, float, str]],
    cfg: LineFilterConfig,
    *,
    image_bgr: np.ndarray | None = None,
) -> tuple[
    list[tuple[float, float, float, float, float, str]],
    list[PhotometricProfileMetrics],
    list[RejectedLineSegment],
]:
    """Evalúa el perfil fotométrico transversal adaptativo de cada segmento en luminancia cruda."""
    if not segments:
        return [], [], []
    if not cfg.enable_photometric_filter:
        neutral = [
            PhotometricProfileMetrics(
                ridge_contrast=0.0,
                valley_contrast=0.0,
                step_asymmetry=0.0,
                local_noise_sigma=cfg.local_sigma_floor,
                ridge_snr=0.0,
                valley_snr=0.0,
                step_snr=0.0,
                estimated_stripe_width_px=3.0,
                has_antiparallel_twin=False,
                profile_kind=PhotometricProfileKind.FAINT_OR_AMBIGUOUS,
                photometric_score=0.55,
            )
            for _ in segments
        ]
        return list(segments), neutral, []

    h, w = gray_raw.shape[:2]
    diag = math.hypot(float(w), float(h))
    d_lo = max(2.5, diag * cfg.stripe_width_diag_ratio_range[0])
    d_hi = max(d_lo + 2.0, diag * cfg.stripe_width_diag_ratio_range[1])
    twins = _detect_antiparallel_twins(segments, max_twin_dist_px=max(6.0, d_hi * 1.15))
    hsv = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        if image_bgr is not None and image_bgr.ndim == 3 and image_bgr.shape[:2] == (h, w)
        else None
    )

    kept_segs: list[tuple[float, float, float, float, float, str]] = []
    kept_metrics: list[PhotometricProfileMetrics] = []
    rejected: list[RejectedLineSegment] = []

    def _sample(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        xi = np.clip(np.round(px).astype(np.int32), 0, w - 1)
        yi = np.clip(np.round(py).astype(np.int32), 0, h - 1)
        return gray_raw[yi, xi].astype(np.float64)

    def _sample_hsv(px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        xi = np.clip(np.round(px).astype(np.int32), 0, w - 1)
        yi = np.clip(np.round(py).astype(np.int32), 0, h - 1)
        patch = hsv[yi, xi].astype(np.float64)
        return patch[:, 0], patch[:, 1], patch[:, 2]

    ts = np.linspace(0.15, 0.85, 9)

    for idx, seg in enumerate(segments):
        x1, y1, x2, y2, _strength, _m = seg
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 4.0:
            continue
        ang = _angle_deg_180(x1, y1, x2, y2)
        ux, uy = (x2 - x1) / length, (y2 - y1) / length
        nx, ny = -uy, ux

        xs = x1 + ts * (x2 - x1)
        ys = y1 + ts * (y2 - y1)
        y_frac = max(0.0, min(1.0, float(np.mean(ys)) / max(1.0, float(h))))
        # Escala de muestreo adaptativa a resolución y profundidad vertical aproximada (escorzo).
        d_base = d_lo + (d_hi - d_lo) * (0.25 + 0.75 * y_frac)
        offsets = (d_base * 0.85, d_base * 1.25, d_base * 1.7)
        peak_shift = max(1.0, min(2.2, d_base * 0.35))

        ic = _sample(xs, ys)
        ic_p = _sample(xs + peak_shift * nx, ys + peak_shift * ny)
        ic_m = _sample(xs - peak_shift * nx, ys - peak_shift * ny)
        ic_peak = np.maximum(ic, np.maximum(ic_p, ic_m))
        ic_trough = np.minimum(ic, np.minimum(ic_p, ic_m))

        best_ridge = -999.0
        best_bilateral = -999.0
        best_valley = 0.0
        best_step = 0.0
        best_flank_asym = 0.0
        best_sigma = cfg.local_sigma_floor
        best_d = d_base

        for d in offsets:
            il = _sample(xs + d * nx, ys + d * ny)
            ir = _sample(xs - d * nx, ys - d * ny)
            # Ruido local robusto POR LADO: evita que la altura de un escalón infle sigma.
            ql75, ql25 = np.percentile(il, [75, 25])
            qr75, qr25 = np.percentile(ir, [75, 25])
            sigma_l = float((ql75 - ql25) * 0.7413)
            sigma_r = float((qr75 - qr25) * 0.7413)
            sigma = max(cfg.local_sigma_floor, 0.5 * (sigma_l + sigma_r))
            ridge_l = float(np.median(ic_peak - il))
            ridge_r = float(np.median(ic_peak - ir))
            bilateral = min(ridge_l, ridge_r)
            ridge = float(np.median(ic_peak - np.maximum(il, ir)))
            valley = float(np.median(np.minimum(il, ir) - ic_trough))
            step = float(np.median(np.abs(il - ir)))
            flank_asym = float(abs(np.median(il) - np.median(ir)))
            if bilateral > best_bilateral or (abs(bilateral - best_bilateral) < 1e-6 and ridge > best_ridge):
                best_bilateral = bilateral
                best_ridge = ridge
                best_valley = valley
                best_step = step
                best_flank_asym = flank_asym
                best_sigma = sigma
                best_d = d

        ridge_snr = max(best_ridge, best_bilateral) / best_sigma
        bilateral_snr = best_bilateral / best_sigma
        valley_snr = best_valley / best_sigma
        step_snr = best_step / best_sigma
        flank_asym_snr = best_flank_asym / best_sigma
        twin = twins[idx]

        # Comprobación cromática de flancos de pavimento (solo si hay imagen BGR).
        non_pavement_flank = False
        if hsv is not None:
            hc, sc, vc = _sample_hsv(xs, ys)
            hl, sl, vl = _sample_hsv(xs + best_d * nx, ys + best_d * ny)
            hr, sr, vr = _sample_hsv(xs - best_d * nx, ys - best_d * ny)
            is_yellow_stripe = (
                14.0 <= float(np.median(hc)) <= 38.0
                and float(np.median(sc)) >= 55.0
                and float(np.median(vc)) >= 95.0
            )
            flank_green = (
                float(np.mean((hl >= 32.0) & (hl <= 92.0) & (sl >= 55.0) & (vl >= 32.0))) >= 0.40
                or float(np.mean((hr >= 32.0) & (hr <= 92.0) & (sr >= 55.0) & (vr >= 32.0))) >= 0.40
            )
            flank_sat_max = max(float(np.median(sl)), float(np.median(sr)))
            non_pavement_flank = flank_green or (flank_sat_max >= 74.0 and not is_yellow_stripe)

        flank_symmetric = best_flank_asym <= max(15.0, 1.25 * max(0.0, best_bilateral))

        # Clasificación suave: solo descarta casos inequívocos de grieta oscura o escalón unilateral puro.
        if (not twin) and valley_snr >= cfg.crack_valley_snr_reject and ridge_snr <= cfg.crack_max_ridge_snr:
            rejected.append(
                RejectedLineSegment(
                    p1_px=(x1, y1),
                    p2_px=(x2, y2),
                    length_px=length,
                    angle_deg=ang,
                    reason=LineRejectionReason.DARK_CRACK_OR_JOINT,
                    detail=f"Valle oscuro (valley_snr={valley_snr:.2f}, ridge_snr={ridge_snr:.2f}).",
                    measured_snr=valley_snr,
                )
            )
            continue

        ridge_to_step = max(0.0, best_bilateral) / max(1.0, best_step)
        if (
            (not twin)
            and (
                (step_snr >= cfg.step_asymmetry_snr_reject and ridge_to_step <= cfg.step_max_ridge_to_step_ratio and ridge_snr < 0.65)
                or (best_bilateral <= 0.0 and step_snr >= 1.65)
                or (flank_asym_snr >= 2.15 and max(0.0, best_bilateral) < 0.35 * max(1.0, best_step))
            )
        ):
            rejected.append(
                RejectedLineSegment(
                    p1_px=(x1, y1),
                    p2_px=(x2, y2),
                    length_px=length,
                    angle_deg=ang,
                    reason=LineRejectionReason.ASYMMETRIC_STEP_EDGE,
                    detail=f"Escalón unilateral sin cresta bilateral (step_snr={step_snr:.2f}, bilat_snr={bilateral_snr:.2f}).",
                    measured_snr=step_snr,
                )
            )
            continue

        if non_pavement_flank:
            kind = PhotometricProfileKind.FAINT_OR_AMBIGUOUS
            score = max(0.14, min(0.28, 0.16 + 0.08 * max(0.0, bilateral_snr)))
        elif (bilateral_snr >= cfg.ridge_snr_strong or (twin and bilateral_snr >= 0.55)) and flank_symmetric:
            kind = PhotometricProfileKind.PAINT_RIDGE
            score = min(1.0, 0.68 + 0.14 * min(2.3, max(0.0, bilateral_snr)) + (0.08 if twin else 0.0))
        elif bilateral_snr > 0.25 or twin:
            kind = PhotometricProfileKind.FAINT_OR_AMBIGUOUS
            # Líneas tenues o sombreadas con leve cresta se conservan con puntuación moderada.
            score = max(0.28, min(0.62, 0.34 + 0.16 * max(0.0, bilateral_snr) + (0.08 if twin else 0.0)))
        else:
            kind = PhotometricProfileKind.FAINT_OR_AMBIGUOUS
            # Segmentos sin cresta bilateral clara reciben peso bajo para no simular pintura.
            score = max(0.18, min(0.40, 0.22 + 0.10 * max(0.0, ridge_snr)))

        kept_segs.append(seg)
        kept_metrics.append(
            PhotometricProfileMetrics(
                ridge_contrast=best_ridge,
                valley_contrast=best_valley,
                step_asymmetry=best_step,
                local_noise_sigma=best_sigma,
                ridge_snr=ridge_snr,
                valley_snr=valley_snr,
                step_snr=step_snr,
                estimated_stripe_width_px=float(best_d),
                has_antiparallel_twin=twin,
                profile_kind=kind,
                photometric_score=float(score),
            )
        )

    return kept_segs, kept_metrics, rejected


def reconstruct_collinear_segments(
    segments: Sequence[tuple[float, float, float, float, float, str]],
    metrics: Sequence[PhotometricProfileMetrics],
    resolution: tuple[int, int],
    cfg: LineFilterConfig,
    *,
    exclusion_zones: Sequence[GroundZone] = (),
) -> tuple[
    list[tuple[float, float, float, float, float, str]],
    list[PhotometricProfileMetrics],
    list[float],
    list[bool],
]:
    """Une de forma conservadora fragmentos colineales interrumpidos por oclusión parcial.

    Exige colinealidad mutua estricta (los 4 extremos cerca de la recta común),
    compatibilidad fotométrica y que el puente no atraviese el interior erosionado
    de una ``GroundZone`` excluida.
    """
    n = len(segments)
    if not cfg.enable_conservative_bridging or n <= 1:
        return list(segments), list(metrics), [1.0] * n, [False] * n

    diag = math.hypot(float(resolution[0]), float(resolution[1]))
    excl_union = _build_eroded_exclusion_geometry(exclusion_zones, resolution, cfg)

    order = sorted(
        range(n),
        key=lambda i: math.hypot(segments[i][2] - segments[i][0], segments[i][3] - segments[i][1]),
        reverse=True,
    )
    used = [False] * n

    out_segs: list[tuple[float, float, float, float, float, str]] = []
    out_metrics: list[PhotometricProfileMetrics] = []
    out_cont: list[float] = []
    out_reconstructed: list[bool] = []

    for idx_i in order:
        if used[idx_i]:
            continue
        used[idx_i] = True
        x1, y1, x2, y2, s_i, m_i = segments[idx_i]
        met_i = metrics[idx_i]
        ang_i = _angle_deg_180(x1, y1, x2, y2)
        ux, uy = math.cos(math.radians(ang_i)), math.sin(math.radians(ang_i))
        nx, ny = -uy, ux
        ox, oy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        t_min = min((x1 - ox) * ux + (y1 - oy) * uy, (x2 - ox) * ux + (y2 - oy) * uy)
        t_max = max((x1 - ox) * ux + (y1 - oy) * uy, (x2 - ox) * ux + (y2 - oy) * uy)
        orig_len_i = max(1.0, t_max - t_min)
        sum_len = orig_len_i
        sum_photo = met_i.photometric_score * sum_len
        best_strength = s_i
        best_kind = met_i.profile_kind
        bridged = 0

        tol_px = max(
            cfg.bridge_endpoint_tol_min_px,
            min(cfg.bridge_endpoint_tol_max_px, met_i.estimated_stripe_width_px * 0.75),
        )

        changed = True
        while changed:
            changed = False
            for idx_j in order:
                if used[idx_j]:
                    continue
                jx1, jy1, jx2, jy2, s_j, _ = segments[idx_j]
                met_j = metrics[idx_j]
                ang_j = _angle_deg_180(jx1, jy1, jx2, jy2)
                if _angular_diff_deg(ang_i, ang_j) > cfg.bridge_angle_tol_deg:
                    continue
                # Verificar colinealidad mutua estricta (evita unir grietas/líneas paralelas escalonadas).
                d1 = abs((jx1 - ox) * nx + (jy1 - oy) * ny)
                d2 = abs((jx2 - ox) * nx + (jy2 - oy) * ny)
                if d1 > tol_px or d2 > tol_px:
                    continue
                jt1 = (jx1 - ox) * ux + (jy1 - oy) * uy
                jt2 = (jx2 - ox) * ux + (jy2 - oy) * uy
                j_min, j_max = min(jt1, jt2), max(jt1, jt2)
                j_len = max(1.0, j_max - j_min)
                gap = max(j_min - t_max, t_min - j_max)
                # Usar la longitud del par individual (no sum_len acumulado) para evitar efecto bola de nieve.
                max_gap = min(
                    diag * cfg.max_bridge_gap_diag_ratio,
                    cfg.max_bridge_gap_length_mult * max(orig_len_i, j_len),
                )
                if gap > max_gap:
                    continue
                # En brechas > 18 px exigir además calidad fotométrica sólida en ambos extremos.
                if gap > 18.0 and min(met_i.photometric_score, met_j.photometric_score) < 0.48:
                    continue

                if gap > 4.0 and excl_union is not None:
                    # Comprobar que el puente no cruce el interior erosionado de un carril.
                    b_start = (ox + ux * (t_max if j_min > t_max else j_max), oy + uy * (t_max if j_min > t_max else j_max))
                    b_end = (ox + ux * (j_min if j_min > t_max else t_min), oy + uy * (j_min if j_min > t_max else t_min))
                    if LineString([b_start, b_end]).crosses(excl_union):
                        continue

                used[idx_j] = True
                t_min = min(t_min, j_min)
                t_max = max(t_max, j_max)
                sum_len += j_len
                sum_photo += met_j.photometric_score * j_len
                best_strength = max(best_strength, s_j)
                if met_j.profile_kind == PhotometricProfileKind.PAINT_RIDGE:
                    best_kind = PhotometricProfileKind.PAINT_RIDGE
                if gap > 14.0:
                    bridged += 1
                changed = True

        span = max(1.0, t_max - t_min)
        coverage_ratio = min(1.0, sum_len / span)
        cont_score = max(0.45, min(1.0, 0.55 + 0.45 * coverage_ratio))
        mx1, my1 = ox + ux * t_min, oy + uy * t_min
        mx2, my2 = ox + ux * t_max, oy + uy * t_max

        out_segs.append((float(mx1), float(my1), float(mx2), float(my2), best_strength, m_i))
        out_metrics.append(
            PhotometricProfileMetrics(
                ridge_contrast=met_i.ridge_contrast,
                valley_contrast=met_i.valley_contrast,
                step_asymmetry=met_i.step_asymmetry,
                local_noise_sigma=met_i.local_noise_sigma,
                ridge_snr=met_i.ridge_snr,
                valley_snr=met_i.valley_snr,
                step_snr=met_i.step_snr,
                estimated_stripe_width_px=met_i.estimated_stripe_width_px,
                has_antiparallel_twin=met_i.has_antiparallel_twin,
                profile_kind=best_kind,
                photometric_score=float(sum_photo / sum_len),
            )
        )
        out_cont.append(float(cont_score))
        out_reconstructed.append(bridged > 0)

    return out_segs, out_metrics, out_cont, out_reconstructed


def _line_homog(p1: tuple[float, float], p2: tuple[float, float]) -> np.ndarray:
    l = np.cross([p1[0], p1[1], 1.0], [p2[0], p2[1], 1.0])
    n = math.hypot(float(l[0]), float(l[1]))
    return l / max(1e-9, n)


def _adaptive_vp_angle_tol_deg(length_px: float, cfg: LineFilterConfig) -> float:
    """Tolerancia angular adaptativa a la longitud aparente (compensa cuantización en líneas lejanas)."""
    extra = math.degrees(math.atan2(2.0, max(4.0, float(length_px))))
    return max(cfg.vp_base_angle_tol_deg, min(cfg.vp_max_angle_tol_deg, cfg.vp_base_angle_tol_deg + extra))


def _fit_vp_weighted_svd(lines_h: np.ndarray, weights: np.ndarray) -> np.ndarray:
    w_sqrt = np.sqrt(np.maximum(1e-6, weights))[:, None]
    A = lines_h * w_sqrt
    _u, _s, vt = np.linalg.svd(A, full_matrices=False)
    vp = vt[-1]
    vn = float(np.linalg.norm(vp))
    return vp / max(1e-12, vn)


def _vp_alignment_scores(
    vp: np.ndarray,
    mids: np.ndarray,
    dirs: np.ndarray,
    tols_deg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula desviación angular (grados) y puntuación suave ``exp(-(d/tol)^2)`` hacia ``vp``."""
    ray_x = vp[0] - vp[2] * mids[:, 0]
    ray_y = vp[1] - vp[2] * mids[:, 1]
    rn = np.hypot(ray_x, ray_y)
    valid = rn > 1e-6
    cos_sim = np.ones(len(mids), dtype=np.float64)
    cos_sim[valid] = np.clip(
        np.abs(dirs[valid, 0] * (ray_x[valid] / rn[valid]) + dirs[valid, 1] * (ray_y[valid] / rn[valid])),
        0.0,
        1.0,
    )
    ang_err_deg = np.degrees(np.arccos(cos_sim))
    scores = np.exp(-((ang_err_deg / np.maximum(1.0, tols_deg)) ** 2))
    return ang_err_deg, scores


def extract_perspective_line_families(
    segments: Sequence[tuple[float, float, float, float, float, str]],
    weights: Sequence[float],
    cfg: LineFilterConfig,
    *,
    seed: int = 42,
) -> tuple[list[PerspectiveLineFamily], list[tuple[int, float]]]:
    """Extrae familias proyectivas secuenciales mediante RANSAC + refinamiento SVD en ``P^2``.

    Soporta tanto puntos de fuga finitos (perspectivas diagonales/oblicuas) como
    direcciones paralelas en el infinito (``|v_w| -> 0``).
    """
    n = len(segments)
    assignments: list[tuple[int, float]] = [(-1, 0.35)] * n
    if not cfg.enable_perspective_families or n < cfg.vp_min_family_members:
        return [], assignments

    lines_h = np.array([_line_homog((s[0], s[1]), (s[2], s[3])) for s in segments], dtype=np.float64)
    mids = np.array([[0.5 * (s[0] + s[2]), 0.5 * (s[1] + s[3])] for s in segments], dtype=np.float64)
    lengths = np.array([max(1.0, math.hypot(s[2] - s[0], s[3] - s[1])) for s in segments], dtype=np.float64)
    angs = np.array([_angle_deg_180(s[0], s[1], s[2], s[3]) for s in segments], dtype=np.float64)
    dirs = np.stack([np.cos(np.radians(angs)), np.sin(np.radians(angs))], axis=1)
    tols = np.array([_adaptive_vp_angle_tol_deg(L, cfg) for L in lengths], dtype=np.float64)
    w_arr = np.maximum(1.0, np.asarray(weights, dtype=np.float64))

    rng = np.random.default_rng(seed)
    remaining = set(range(n))
    families: list[PerspectiveLineFamily] = []

    for fam_id in range(cfg.max_perspective_families):
        rem_list = sorted(remaining)
        if len(rem_list) < cfg.vp_min_family_members:
            break
        m = len(rem_list)
        sub_l = lines_h[rem_list]
        sub_m = mids[rem_list]
        sub_d = dirs[rem_list]
        sub_t = tols[rem_list]
        sub_w = w_arr[rem_list]

        best_score = -1.0
        best_local_inliers: list[int] = []
        best_vp = None
        iters = min(cfg.vp_ransac_iters, max(20, m * (m - 1) // 2))

        for _ in range(iters):
            i_loc, j_loc = rng.choice(m, size=2, replace=False)
            vp_cand = np.cross(sub_l[i_loc], sub_l[j_loc])
            vn = float(np.linalg.norm(vp_cand))
            if vn < 1e-9:
                continue
            vp_cand = vp_cand / vn
            ang_err, _ = _vp_alignment_scores(vp_cand, sub_m, sub_d, sub_t)
            inl = np.where(ang_err <= sub_t)[0]
            if len(inl) < cfg.vp_min_family_members:
                continue
            sc = float(np.sum(sub_w[inl]))
            if sc > best_score:
                best_score = sc
                best_local_inliers = inl.tolist()
                best_vp = vp_cand

        if best_vp is None or len(best_local_inliers) < cfg.vp_min_family_members:
            break

        # Refinamiento SVD ponderado sobre los inliers.
        refined_vp = _fit_vp_weighted_svd(sub_l[best_local_inliers], sub_w[best_local_inliers])
        ang_err_ref, scores_ref = _vp_alignment_scores(refined_vp, sub_m, sub_d, sub_t)
        final_local = np.where(ang_err_ref <= sub_t * 1.15)[0].tolist()
        if len(final_local) < cfg.vp_min_family_members:
            final_local = best_local_inliers

        member_global = [rem_list[k] for k in final_local]
        for k in final_local:
            g_idx = rem_list[k]
            assignments[g_idx] = (fam_id, float(scores_ref[k]))
            remaining.discard(g_idx)

        vp_px: tuple[float, float] | None = None
        if abs(float(refined_vp[2])) > 1e-4:
            px, py = float(refined_vp[0] / refined_vp[2]), float(refined_vp[1] / refined_vp[2])
            if abs(px) < 1e6 and abs(py) < 1e6:
                vp_px = (px, py)

        fam_angs = angs[member_global]
        rad2 = np.radians(fam_angs * 2.0)
        mean_ang = float((0.5 * math.degrees(math.atan2(float(np.mean(np.sin(rad2))), float(np.mean(np.cos(rad2)))))) % 180.0)
        spread = float(max(_angular_diff_deg(float(a), mean_ang) for a in fam_angs) * 2.0)

        families.append(
            PerspectiveLineFamily(
                family_id=fam_id,
                vanishing_point_homog=(float(refined_vp[0]), float(refined_vp[1]), float(refined_vp[2])),
                vanishing_point_px=vp_px,
                member_segment_ids=tuple(member_global),
                total_weight_px=float(np.sum(w_arr[member_global])),
                mean_angle_deg=mean_ang,
                angle_spread_deg=spread,
            )
        )

    # Puntuación suave para segmentos que no entraron en ninguna familia principal.
    if families:
        for g_idx in remaining:
            best_s = 0.0
            for fam in families:
                vp = np.asarray(fam.vanishing_point_homog, dtype=np.float64)
                _, sc = _vp_alignment_scores(vp, mids[g_idx : g_idx + 1], dirs[g_idx : g_idx + 1], tols[g_idx : g_idx + 1])
                if float(sc[0]) > best_s:
                    best_s = float(sc[0])
            assignments[g_idx] = (-1, max(0.15, best_s))

    return families, assignments
