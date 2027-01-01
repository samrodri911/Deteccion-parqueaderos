"""Calibración proyectiva asistida basada en familias de líneas terrestres (R2).

Invariantes matemáticas estrictas:
1. Dos puntos de fuga terrestres ``v1, v2 in P^2`` definen únicamente la recta
   del horizonte ``l_inf = v1 x v2``, permitiendo una rectificación proyectiva a
   afín (``H_P``). **NO** determinan por sí solos una calibración métrica
   euclidiana completa.
2. El ángulo entre rieles y divisores (``stall_angle_deg``) y la relación de
   aspecto visual son **hipótesis geométricas explícitas** en unidades
   arbitrarias (``PlaneUnit.ARBITRARY``). Nunca se reportan como metros.
3. ``PlaneUnit.METERS`` solo se habilita cuando el usuario proporciona
   dimensiones físicas verificadas (``physical_dims_m``).
4. Cuando no existen dos familias terrestres fiables o el horizonte no es
   plausible, el estimador **se abstiene** explícitamente y devuelve una
   cuadrícula trapezoidal guiada de baja confianza (``ConfidenceTier.LOW``).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np
from shapely.geometry import Polygon

from app.calibration.calibration_advisor import (
    CameraCalibrationDiagnosis,
    diagnose_camera_calibration,
)
from app.calibration.calibration_models import (
    CameraCalibration,
    ReferencePlaneSpec,
    destination_quad_with_margin,
)
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.calibration.perspective_transform import PerspectiveTransformer
from app.common.enums import CoordinateSystem, PlaneUnit
from app.common.exceptions import CalibrationError
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.line_detector import (
    DetectedLineSegment,
    LineDetectionResult,
    LineDetectorConfig,
    detect_parking_lines,
)
from app.geometry.line_filtering import (
    ConfidenceTier,
    PerspectiveLineFamily,
    PhotometricProfileKind,
    SearchROI,
)

_EPS = 1e-9


@dataclass(frozen=True)
class AutoCalibrationConfig:
    """Parámetros configurables para la estimación proyectiva automática."""

    default_plane_width: int = 900
    default_plane_height: int = 600
    plane_margin_ratio: float = 0.12
    frame_safe_margin_ratio: float = 0.008
    min_frame_safe_margin_px: float = 6.0
    vertical_angle_tol_deg: float = 13.0
    vertical_vp_y_factor: float = 1.25
    max_horizon_roll_deg: float = 22.0
    min_affine_separation_deg: float = 25.0
    max_affine_separation_deg: float = 155.0
    min_family_members: int = 3
    min_horizon_margin_ratio: float = 0.04
    default_stall_angle_deg: float = 90.0
    min_stall_angle_deg: float = 35.0
    max_stall_angle_deg: float = 145.0


@dataclass(frozen=True)
class CalibrationStabilitySummary:
    """Resumen compacto de validez, estabilidad numérica y nivel heurístico."""

    is_valid: bool
    condition_number: float | None
    hull_area_ratio_of_frame: float
    confidence_tier: ConfidenceTier
    abstained: bool
    is_metric: bool
    unit_label_es: str
    status_label_es: str
    explanation_es: str
    can_accept: bool


@dataclass(frozen=True)
class CalibrationUpdateResult:
    """Resultado de crear o modificar la cuadrícula de calibración interactiva."""

    calibration: CameraCalibration | None
    quad_px: tuple[tuple[float, float], ...]
    plane_points: tuple[tuple[float, float], ...]
    stall_angle_deg: float
    stability: CalibrationStabilitySummary
    accepted_change: bool
    message_es: str


@dataclass(frozen=True)
class AutoCalibrationProposal:
    """Propuesta inicial del calibrador proyectivo automático (con trazabilidad)."""

    camera_id: str
    reference_resolution: tuple[int, int]
    calibration: CameraCalibration
    quad_px: tuple[tuple[float, float], ...]
    plane_points: tuple[tuple[float, float], ...]
    stall_angle_deg: float
    horizon_line_homog: tuple[float, float, float] | None
    horizon_roll_deg: float | None
    vanishing_points_px: tuple[tuple[float, float] | None, tuple[float, float] | None]
    selected_family_ids: tuple[int, int] | None
    abstained: bool
    confidence_tier: ConfidenceTier
    confidence_score: float
    explanation_es: str
    rejected_family_reasons: tuple[str, ...]
    elapsed_ms: float
    hypothesis_note_es: str = (
        "Rectificación visual proyectiva->afín en unidades arbitrarias "
        "(PlaneUnit.ARBITRARY); no constituye medición en metros."
    )


def build_parallelogram_plane_points(
    plane_spec: ReferencePlaneSpec,
    margin_ratio: float = 0.12,
    stall_angle_deg: float = 90.0,
) -> tuple[tuple[float, float], ...]:
    """Construye un cuadrilátero destino horario (TL, TR, BR, BL) con ángulo visual ``alpha``.

    Cuando ``stall_angle_deg == 90.0``, coincide con ``destination_quad_with_margin``.
    Para plazas en diagonal (ej. ``60°`` o ``120°``), genera un paralelogramo
    inscrito con margen dentro del plano de referencia evitando cizallamiento
    artificial al visualizar la vista superior.
    """
    m_ratio = max(0.02, min(0.35, float(margin_ratio)))
    w = float(plane_spec.output_width)
    h = float(plane_spec.output_height)
    mx = w * m_ratio
    my = h * m_ratio
    inner_w = max(20.0, w - 2.0 * mx)
    inner_h = max(20.0, h - 2.0 * my)

    alpha = max(35.0, min(145.0, float(stall_angle_deg)))
    if abs(alpha - 90.0) <= 0.5:
        return destination_quad_with_margin(inner_w, inner_h, mx, my)

    # Desplazamiento horizontal shear = inner_h / tan(alpha), acotado para caber en margen.
    rad = math.radians(alpha)
    raw_shear = inner_h / math.tan(rad)
    max_shear = 0.42 * inner_w
    shear = max(-max_shear, min(max_shear, raw_shear))
    top_w = inner_w - abs(shear)
    top_w = max(0.35 * inner_w, top_w)

    if shear >= 0.0:
        tl = (mx + shear, my)
        tr = (mx + shear + top_w, my)
        br = (mx + top_w, my + inner_h)
        bl = (mx, my + inner_h)
    else:
        abs_s = abs(shear)
        tl = (mx, my)
        tr = (mx + top_w, my)
        br = (mx + top_w + abs_s, my + inner_h)
        bl = (mx + abs_s, my + inner_h)
    return (tl, tr, br, bl)


def _order_quad_clockwise_tl(
    pts: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """Ordena 4 vértices en sentido horario empezando por la esquina superior izquierda."""
    arr = np.asarray(pts, dtype=np.float64)
    cx, cy = float(np.mean(arr[:, 0])), float(np.mean(arr[:, 1]))
    angles = np.arctan2(arr[:, 1] - cy, arr[:, 0] - cx)
    order = np.argsort(angles)
    ordered = [tuple(map(float, arr[i])) for i in order]
    # Rotar para que TL (mínimo x + y) quede en el índice 0.
    tl_idx = min(range(4), key=lambda i: ordered[i][0] + ordered[i][1])
    rotated = ordered[tl_idx:] + ordered[:tl_idx]
    # Garantizar orientación horaria en coordenadas de imagen (y hacia abajo -> área con signo > 0).
    signed_area = 0.0
    for i in range(4):
        x1, y1 = rotated[i]
        x2, y2 = rotated[(i + 1) % 4]
        signed_area += x1 * y2 - x2 * y1
    if signed_area < 0.0:
        rotated = [rotated[0], rotated[3], rotated[2], rotated[1]]
    return tuple(rotated)


def _safe_margin_px(resolution: tuple[int, int], cfg: AutoCalibrationConfig) -> float:
    w, h = resolution
    return max(cfg.min_frame_safe_margin_px, cfg.frame_safe_margin_ratio * min(w, h))


def _clamp_point_to_frame(
    pt: tuple[float, float],
    resolution: tuple[int, int],
    margin_px: float,
) -> tuple[float, float]:
    w, h = resolution
    x = max(margin_px, min(float(w) - margin_px, float(pt[0])))
    y = max(margin_px, min(float(h) - margin_px, float(pt[1])))
    return (x, y)


def _build_default_trapezoid_quad(
    resolution: tuple[int, int],
    cfg: AutoCalibrationConfig,
    search_roi: SearchROI | None = None,
) -> tuple[tuple[float, float], ...]:
    """Trapecio terrestre seguro dentro de la ROI o centrado en la mitad inferior."""
    w, h = resolution
    margin = _safe_margin_px(resolution, cfg)
    if search_roi is not None and len(search_roi.polygon_normalized) >= 3:
        roi_pts = search_roi.to_pixel_polygon(resolution)
        xs = [p[0] for p in roi_pts]
        ys = [p[1] for p in roi_pts]
        x_min = max(margin, min(xs))
        x_max = min(float(w) - margin, max(xs))
        y_min = max(margin, min(ys))
        y_max = min(float(h) - margin, max(ys))
        if (x_max - x_min) >= 80.0 and (y_max - y_min) >= 60.0:
            inset_x = 0.08 * (x_max - x_min)
            return _order_quad_clockwise_tl(
                [
                    (x_min + inset_x, y_min + 0.04 * (y_max - y_min)),
                    (x_max - inset_x, y_min + 0.04 * (y_max - y_min)),
                    (x_max, y_max - 0.04 * (y_max - y_min)),
                    (x_min, y_max - 0.04 * (y_max - y_min)),
                ]
            )
    return _order_quad_clockwise_tl(
        [
            (max(margin, 0.16 * w), max(margin, 0.34 * h)),
            (min(w - margin, 0.84 * w), max(margin, 0.34 * h)),
            (min(w - margin, 0.92 * w), min(h - margin, 0.92 * h)),
            (max(margin, 0.08 * w), min(h - margin, 0.92 * h)),
        ]
    )


def _segments_by_family(
    segments: Sequence[DetectedLineSegment],
) -> dict[int, list[DetectedLineSegment]]:
    grouped: dict[int, list[DetectedLineSegment]] = {}
    for seg in segments:
        if seg.family_id is None:
            continue
        grouped.setdefault(int(seg.family_id), []).append(seg)
    return grouped


def _count_family_crossings(
    segs_a: Sequence[DetectedLineSegment],
    segs_b: Sequence[DetectedLineSegment],
    tol_px: float = 12.0,
) -> int:
    """Cuenta cuántos pares (a, b) de dos familias se cruzan o se tocan cerca."""
    crossings = 0
    for a in segs_a[:80]:
        ax1, ay1 = a.p1_px
        ax2, ay2 = a.p2_px
        aminx, amaxx = min(ax1, ax2) - tol_px, max(ax1, ax2) + tol_px
        aminy, amaxy = min(ay1, ay2) - tol_px, max(ay1, ay2) + tol_px
        for b in segs_b[:80]:
            bx1, by1 = b.p1_px
            bx2, by2 = b.p2_px
            if max(bx1, bx2) < aminx or min(bx1, bx2) > amaxx:
                continue
            if max(by1, by2) < aminy or min(by1, by2) > amaxy:
                continue
            # Intersección paramétrica rápida con tolerancia de extremo.
            dx1, dy1 = ax2 - ax1, ay2 - ay1
            dx2, dy2 = bx2 - bx1, by2 - by1
            denom = dx1 * dy2 - dy1 * dx2
            if abs(denom) < 1e-6:
                continue
            t = ((bx1 - ax1) * dy2 - (by1 - ay1) * dx2) / denom
            u = ((bx1 - ax1) * dy1 - (by1 - ay1) * dx1) / denom
            len_a = max(1.0, math.hypot(dx1, dy1))
            len_b = max(1.0, math.hypot(dx2, dy2))
            if (-tol_px / len_a <= t <= 1.0 + tol_px / len_a) and (
                -tol_px / len_b <= u <= 1.0 + tol_px / len_b
            ):
                crossings += 1
    return crossings


def _is_likely_vertical_structure_family(
    fam: PerspectiveLineFamily,
    resolution: tuple[int, int],
    cfg: AutoCalibrationConfig,
) -> bool:
    """Heurística para descartar haces verticales (postes, fachadas, muros).

    Un haz terrestre en un corredor (p. ej. ``parking_006``) se abre en abanico
    (``angle_spread_deg >= 24°``), mientras que los postes verticales reales
    mantienen un abanico estrecho (``<= 19°``).
    """
    _, h = resolution
    ang = abs(fam.mean_angle_deg) % 180.0
    if abs(ang - 90.0) > cfg.vertical_angle_tol_deg:
        return False
    if fam.angle_spread_deg > 19.0:
        return False
    if fam.vanishing_point_px is None:
        return True
    _, vp_y = fam.vanishing_point_px
    return abs(vp_y - 0.5 * h) > cfg.vertical_vp_y_factor * h


def _family_paint_weight(segs: Sequence[DetectedLineSegment]) -> float:
    score = 0.0
    for seg in segs:
        kind = seg.profile_kind
        if kind == PhotometricProfileKind.PAINT_RIDGE:
            w = 1.4
        elif kind == PhotometricProfileKind.FAINT_OR_AMBIGUOUS:
            w = 0.85
        elif kind == PhotometricProfileKind.DARK_CRACK_OR_JOINT:
            w = 0.1
        else:
            w = 0.35
        score += seg.length_px * w
    return score


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _normalize_horizon_for_rectification(
    v1_h: np.ndarray,
    v2_h: np.ndarray,
    center_xy: tuple[float, float],
) -> tuple[np.ndarray, float, bool]:
    """Calcula ``l_inf = v1 x v2`` normalizada para que ``l_inf · [cx, cy, 1] > 0``."""
    line = np.cross(v1_h, v2_h)
    norm_xy = float(math.hypot(line[0], line[1]))
    if float(np.linalg.norm(line)) < 1e-10:
        return line, 0.0, True
    if norm_xy < 1e-7:
        # Horizonte efectivamente en el infinito (vista cenital / afín).
        return np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0, True
    line = line / norm_xy
    # Orientar para que el centro del suelo quede del lado positivo.
    val_center = float(line[0] * center_xy[0] + line[1] * center_xy[1] + line[2])
    if val_center < 0.0:
        line = -line
    roll_deg = math.degrees(math.atan2(-float(line[0]), float(line[1])))
    if roll_deg > 90.0:
        roll_deg -= 180.0
    elif roll_deg < -90.0:
        roll_deg += 180.0
    return line, roll_deg, False


def _local_ray_direction_from_vp(
    vp_h: np.ndarray,
    center_xy: tuple[float, float],
) -> np.ndarray | None:
    """Dirección unitaria local en imagen desde ``center_xy`` hacia el punto de fuga ``vp_h``."""
    vx, vy, vw = float(vp_h[0]), float(vp_h[1]), float(vp_h[2])
    rx = vx - vw * center_xy[0]
    ry = vy - vw * center_xy[1]
    n = math.hypot(rx, ry)
    if n < 1e-8 or not math.isfinite(n):
        return None
    return np.array([rx / n, ry / n], dtype=np.float64)


def _project_point_h(
    H: np.ndarray,
    pt: tuple[float, float],
    min_w: float = 1e-5,
) -> tuple[float, float] | None:
    p = H @ np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    if not np.all(np.isfinite(p)) or p[2] <= min_w:
        return None
    return (float(p[0] / p[2]), float(p[1] / p[2]))


def _rectify_direction(
    H_p: np.ndarray,
    segs: Sequence[DetectedLineSegment],
    min_w: float = 0.22,
) -> np.ndarray | None:
    """Estima dirección unitaria promedio de una familia tras rectificar el horizonte."""
    vectors: list[np.ndarray] = []
    weights: list[float] = []
    for seg in segs:
        p1 = _project_point_h(H_p, seg.p1_px, min_w=min_w)
        p2 = _project_point_h(H_p, seg.p2_px, min_w=min_w)
        if p1 is None or p2 is None:
            continue
        vec = np.array([p2[0] - p1[0], p2[1] - p1[1]], dtype=np.float64)
        n = float(np.linalg.norm(vec))
        if n < 1e-4:
            continue
        vec /= n
        if vectors and float(np.dot(vec, vectors[0])) < 0.0:
            vec = -vec
        vectors.append(vec)
        weights.append(seg.length_px)
    if not vectors:
        return None
    arr = np.asarray(vectors, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mean_v = np.sum(arr * w[:, None], axis=0)
    norm = float(np.linalg.norm(mean_v))
    if norm < 1e-6:
        return None
    return mean_v / norm


def _build_inscribed_quad_from_directions(
    H_p: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    member_pts_px: Sequence[tuple[float, float]],
    resolution: tuple[int, int],
    cfg: AutoCalibrationConfig,
    search_roi: SearchROI | None = None,
) -> tuple[tuple[float, float], ...] | None:
    """Construye un cuadrilátero amplio alineado a ``(d1, d2)`` dentro del frame."""
    try:
        H_p_inv = np.linalg.inv(H_p)
    except np.linalg.LinAlgError:
        return None

    # Orientar d1 hacia +X y d2 hacia +Y para mantener orden natural TL/TR/BR/BL.
    if abs(d1[0]) < abs(d2[0]):
        d1, d2 = d2, d1
    if d1[0] < 0.0:
        d1 = -d1
    if d2[1] < 0.0:
        d2 = -d2

    pts_rect: list[tuple[float, float]] = []
    source_pts = list(member_pts_px)
    if search_roi is not None and len(search_roi.polygon_normalized) >= 3:
        source_pts.extend(search_roi.to_pixel_polygon(resolution))
    for pt in source_pts:
        rp = _project_point_h(H_p, pt, min_w=0.22)
        if rp is not None:
            pts_rect.append(rp)
    if len(pts_rect) < 4:
        return None

    basis = np.column_stack((d1, d2))  # [d1 | d2]
    det_b = float(np.linalg.det(basis))
    if abs(det_b) < 0.25:
        return None
    basis_inv = np.linalg.inv(basis)

    arr_r = np.asarray(pts_rect, dtype=np.float64)
    uv = (basis_inv @ arr_r.T).T
    u_min, u_max = float(np.percentile(uv[:, 0], 8)), float(np.percentile(uv[:, 0], 92))
    v_min, v_max = float(np.percentile(uv[:, 1], 8)), float(np.percentile(uv[:, 1], 92))
    if (u_max - u_min) < 1e-4 or (v_max - v_min) < 1e-4:
        return None

    w, h = resolution
    margin = _safe_margin_px(resolution, cfg)
    u_mid = 0.5 * (u_min + u_max)
    v_mid = 0.5 * (v_min + v_max)
    half_u = 0.5 * (u_max - u_min)
    half_v = 0.5 * (v_max - v_min)

    for scale in (1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.42, 0.35, 0.30):
        corners_uv = [
            (u_mid - scale * half_u, v_mid - scale * half_v),
            (u_mid + scale * half_u, v_mid - scale * half_v),
            (u_mid + scale * half_u, v_mid + scale * half_v),
            (u_mid - scale * half_u, v_mid + scale * half_v),
        ]
        corners_img: list[tuple[float, float]] = []
        valid = True
        for u, v in corners_uv:
            rect_xy = basis @ np.array([u, v], dtype=np.float64)
            img_pt = _project_point_h(H_p_inv, (float(rect_xy[0]), float(rect_xy[1])), min_w=1e-4)
            if img_pt is None:
                valid = False
                break
            ix, iy = img_pt
            if ix < margin or ix > w - margin or iy < margin or iy > h - margin:
                valid = False
                break
            corners_img.append((ix, iy))
        if not valid:
            continue
        ordered = _order_quad_clockwise_tl(corners_img)
        poly = Polygon(ordered)
        if poly.is_valid and poly.area >= 0.04 * (w * h):
            return ordered

    corners_uv = [
        (u_min, v_min),
        (u_max, v_min),
        (u_max, v_max),
        (u_min, v_max),
    ]
    clamped: list[tuple[float, float]] = []
    for u, v in corners_uv:
        rect_xy = basis @ np.array([u, v], dtype=np.float64)
        img_pt = _project_point_h(H_p_inv, (float(rect_xy[0]), float(rect_xy[1])), min_w=1e-4)
        if img_pt is None:
            return None
        clamped.append(_clamp_point_to_frame(img_pt, resolution, margin))
    ordered = _order_quad_clockwise_tl(clamped)
    poly = Polygon(ordered)
    if poly.is_valid and poly.area >= 0.03 * (w * h):
        return ordered
    return None


def _hull_area_ratio(
    quad_px: Sequence[tuple[float, float]],
    resolution: tuple[int, int],
) -> float:
    w, h = resolution
    if w <= 0 or h <= 0 or len(quad_px) < 3:
        return 0.0
    poly = Polygon(quad_px)
    if not poly.is_valid:
        return 0.0
    return float(poly.area / float(w * h))


def _evaluate_stability(
    camera_id: str,
    resolution: tuple[int, int],
    cal: CameraCalibration | None,
    quad_px: Sequence[tuple[float, float]],
    abstained: bool,
    base_tier: ConfidenceTier,
    explanation_es: str,
) -> CalibrationStabilitySummary:
    if cal is None or not cal.is_valid:
        return CalibrationStabilitySummary(
            is_valid=False,
            condition_number=None,
            hull_area_ratio_of_frame=0.0,
            confidence_tier=ConfidenceTier.LOW,
            abstained=True,
            is_metric=False,
            unit_label_es="Arbitraria (inválida)",
            status_label_es="Geometría inválida",
            explanation_es=explanation_es or "La homografía no es válida.",
            can_accept=False,
        )

    hull_ratio = _hull_area_ratio(quad_px, resolution)
    cond = cal.condition_number
    is_metric = cal.plane_spec.unit == PlaneUnit.METERS
    unit_label = "Metros (verificados)" if is_metric else "Unidades arbitrarias (visual)"

    tier = base_tier
    if abstained:
        tier = ConfidenceTier.LOW
    elif cond is not None and cond > 1e7:
        tier = ConfidenceTier.LOW
    elif hull_ratio < 0.14 and tier == ConfidenceTier.HIGH:
        tier = ConfidenceTier.MEDIUM

    if tier == ConfidenceTier.HIGH:
        status_label = "Estable (rectificación visual lista)"
    elif tier == ConfidenceTier.MEDIUM:
        status_label = "Aceptable (se recomienda revisar malla)"
    else:
        status_label = "Baja confianza — ajuste manual guiado"

    return CalibrationStabilitySummary(
        is_valid=True,
        condition_number=cond,
        hull_area_ratio_of_frame=hull_ratio,
        confidence_tier=tier,
        abstained=abstained,
        is_metric=is_metric,
        unit_label_es=unit_label,
        status_label_es=status_label,
        explanation_es=explanation_es,
        can_accept=True,
    )


def estimate_auto_calibration(
    line_result: LineDetectionResult,
    camera_id: str,
    resolution: tuple[int, int],
    *,
    search_roi: SearchROI | None = None,
    config: AutoCalibrationConfig | None = None,
    plane_spec: ReferencePlaneSpec | None = None,
    physical_dims_m: tuple[float, float] | None = None,
) -> AutoCalibrationProposal:
    """Estima una rectificación proyectiva visual ``ARBITRARY`` desde líneas terrestres.

    Si no existen al menos 2 familias terrestres fiables o la recta del horizonte
    viola plausibilidad física, se abstiene explícitamente devolviendo una
    cuadrícula trapezoidal guiada de baja confianza.
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else AutoCalibrationConfig()
    w, h = resolution

    if physical_dims_m is not None:
        pw, ph = physical_dims_m
        if not (math.isfinite(pw) and math.isfinite(ph) and pw > 0.0 and ph > 0.0):
            raise CalibrationError(
                f"[{camera_id}] physical_dims_m inválidas: {physical_dims_m}. "
                "Solo use PlaneUnit.METERS con dimensiones físicas positivas verificadas."
            )
        spec = ReferencePlaneSpec(
            output_width=max(1, int(round(pw))),
            output_height=max(1, int(round(ph))),
            unit=PlaneUnit.METERS,
            pixels_per_unit=max(10.0, 900.0 / max(pw, ph)),
        )
    elif plane_spec is not None:
        if plane_spec.unit == PlaneUnit.METERS:
            raise CalibrationError(
                f"[{camera_id}] PlaneUnit.METERS requiere physical_dims_m explícitas."
            )
        spec = plane_spec
    else:
        spec = ReferencePlaneSpec(
            output_width=cfg.default_plane_width,
            output_height=cfg.default_plane_height,
            unit=PlaneUnit.ARBITRARY,
        )

    families = list(line_result.families)
    by_fam = _segments_by_family(line_result.segments)
    rejected_reasons: list[str] = []

    # Detectar si el par dominante parece una escena cenital/ortogonal real.
    has_topdown_orthogonal_pair = False
    if len(families) >= 2:
        f0, f1 = families[0], families[1]
        if (
            _angle_diff_deg(f0.mean_angle_deg, f1.mean_angle_deg) >= 72.0
            and f0.vanishing_point_px is None
            and f1.vanishing_point_px is None
            and _count_family_crossings(
                by_fam.get(f0.family_id, ()), by_fam.get(f1.family_id, ()), tol_px=14.0
            )
            >= 3
        ):
            has_topdown_orthogonal_pair = True

    candidate_families: list[PerspectiveLineFamily] = []
    for fam in families:
        segs = by_fam.get(fam.family_id, [])
        if len(segs) < cfg.min_family_members:
            rejected_reasons.append(
                f"Familia {fam.family_id} descartada: solo {len(segs)} segmentos."
            )
            continue
        if not has_topdown_orthogonal_pair and _is_likely_vertical_structure_family(
            fam, resolution, cfg
        ):
            rejected_reasons.append(
                f"Familia {fam.family_id} ({fam.mean_angle_deg:.1f}°) descartada: "
                "posible haz vertical (poste/fachada/muro)."
            )
            continue
        candidate_families.append(fam)

    # Centroide de referencia del área terrestre para orientar l_inf.
    if search_roi is not None and len(search_roi.polygon_normalized) >= 3:
        rpts = search_roi.to_pixel_polygon(resolution)
        center_xy = (
            float(np.mean([p[0] for p in rpts])),
            float(np.mean([p[1] for p in rpts])),
        )
    else:
        center_xy = (0.5 * w, 0.62 * h)

    best_tuple: tuple[
        float,
        PerspectiveLineFamily,
        PerspectiveLineFamily,
        np.ndarray,
        float,
        bool,
        tuple[tuple[float, float], ...],
        float,
    ] | None = None

    for i in range(len(candidate_families)):
        for j in range(i + 1, len(candidate_families)):
            fa = candidate_families[i]
            fb = candidate_families[j]
            segs_a = by_fam.get(fa.family_id, [])
            segs_b = by_fam.get(fb.family_id, [])

            v1 = np.asarray(fa.vanishing_point_homog, dtype=np.float64)
            v2 = np.asarray(fb.vanishing_point_homog, dtype=np.float64)
            r1 = _local_ray_direction_from_vp(v1, center_xy)
            r2 = _local_ray_direction_from_vp(v2, center_xy)
            if r1 is None or r2 is None:
                rejected_reasons.append(
                    f"Par ({fa.family_id}, {fb.family_id}) descartado: rayo local degenerado."
                )
                continue
            local_sep_deg = math.degrees(
                math.acos(max(-1.0, min(1.0, abs(float(np.dot(r1, r2))))))
            )
            if local_sep_deg < 18.0:
                rejected_reasons.append(
                    f"Par ({fa.family_id}, {fb.family_id}) descartado: "
                    f"direcciones locales casi paralelas ({local_sep_deg:.1f}°)."
                )
                continue

            l_inf, roll_deg, is_affine = _normalize_horizon_for_rectification(v1, v2, center_xy)
            if not is_affine and abs(roll_deg) > cfg.max_horizon_roll_deg:
                rejected_reasons.append(
                    f"Par ({fa.family_id}, {fb.family_id}) descartado: "
                    f"horizonte inclinado ({roll_deg:.1f}° > {cfg.max_horizon_roll_deg:.1f}°)."
                )
                continue

            if is_affine:
                H_p = np.eye(3, dtype=np.float64)
            else:
                # Centrar H_p en center_xy -> w(center_xy)=1.0 y Jacobiano local = I_2.
                cx, cy = center_xy
                l3_centered = float(l_inf[0] * cx + l_inf[1] * cy + l_inf[2])
                if l3_centered < 0.10 * h:
                    rejected_reasons.append(
                        f"Par ({fa.family_id}, {fb.family_id}) descartado: "
                        "horizonte demasiado cercano al centroide terrestre."
                    )
                    continue
                T_c = np.array(
                    [[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                H_p = (
                    np.array(
                        [
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [float(l_inf[0]) / l3_centered, float(l_inf[1]) / l3_centered, 1.0],
                        ],
                        dtype=np.float64,
                    )
                    @ T_c
                )

            # Verificar que los segmentos de ambas familias queden del mismo lado del horizonte.
            member_pts: list[tuple[float, float]] = []
            for seg in segs_a + segs_b:
                member_pts.append(seg.p1_px)
                member_pts.append(seg.p2_px)

            d1 = _rectify_direction(H_p, segs_a)
            d2 = _rectify_direction(H_p, segs_b)
            if d1 is None or d2 is None:
                rejected_reasons.append(
                    f"Par ({fa.family_id}, {fb.family_id}) descartado: "
                    "segmentos cruzan la línea del horizonte."
                )
                continue

            cos_sep = max(-1.0, min(1.0, abs(float(np.dot(d1, d2)))))
            sep_deg = math.degrees(math.acos(cos_sep))
            if sep_deg < cfg.min_affine_separation_deg or sep_deg > cfg.max_affine_separation_deg:
                rejected_reasons.append(
                    f"Par ({fa.family_id}, {fb.family_id}) descartado: "
                    f"separación afín inválida ({sep_deg:.1f}°)."
                )
                continue

            quad_px = _build_inscribed_quad_from_directions(
                H_p, d1, d2, member_pts, resolution, cfg, search_roi=search_roi
            )
            if quad_px is None:
                rejected_reasons.append(
                    f"Par ({fa.family_id}, {fb.family_id}) descartado: "
                    "no se pudo inscribir una cuadrícula estable dentro del fotograma."
                )
                continue

            # Verificar que los 4 vértices de la cuadrícula queden con w > margen en H_p.
            if not is_affine:
                ws = [float(H_p[2, 0] * px + H_p[2, 1] * py + H_p[2, 2]) for px, py in quad_px]
                if min(ws) <= cfg.min_horizon_margin_ratio:
                    rejected_reasons.append(
                        f"Par ({fa.family_id}, {fb.family_id}) descartado: "
                        "cuadrícula demasiado cerca de la línea del horizonte."
                    )
                    continue

            crossings = _count_family_crossings(segs_a, segs_b, tol_px=14.0)
            paint_w = _family_paint_weight(segs_a) + _family_paint_weight(segs_b)
            hull_ratio = _hull_area_ratio(quad_px, resolution)
            pair_score = paint_w * (1.0 + 0.12 * min(crossings, 25)) * (0.5 + hull_ratio)

            if best_tuple is None or pair_score > best_tuple[0]:
                best_tuple = (
                    pair_score,
                    fa,
                    fb,
                    l_inf,
                    roll_deg,
                    is_affine,
                    quad_px,
                    sep_deg,
                )

    stall_angle = cfg.default_stall_angle_deg
    plane_points = build_parallelogram_plane_points(spec, cfg.plane_margin_ratio, stall_angle)

    if best_tuple is not None:
        _, fa, fb, l_inf, roll_deg, is_affine, quad_px, sep_deg = best_tuple
        try:
            cal = calibrate_camera(
                camera_id=camera_id,
                reference_resolution=resolution,
                image_points=quad_px,
                plane_points=plane_points,
                plane_spec=spec,
                input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
                notes=(
                    "Rectificación visual proyectiva automática desde familias "
                    f"({fa.family_id}, {fb.family_id}); ángulo visual asumido={stall_angle:.1f}° "
                    f"(unidad={spec.unit.value})."
                ),
            )
            hull_ratio = _hull_area_ratio(quad_px, resolution)
            member_total = len(by_fam.get(fa.family_id, ())) + len(by_fam.get(fb.family_id, ()))
            conf_score = min(
                0.92,
                max(
                    0.42,
                    0.38
                    + 0.28 * min(1.0, member_total / 24.0)
                    + 0.24 * min(1.0, hull_ratio / 0.45),
                ),
            )
            tier = (
                ConfidenceTier.HIGH
                if conf_score >= 0.72 and hull_ratio >= 0.18
                else ConfidenceTier.MEDIUM
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mode_txt = "cenital/afín" if is_affine else f"horizonte roll={roll_deg:.1f}°"
            explanation = (
                f"Perspectiva estimada desde familias {fa.family_id} y {fb.family_id} "
                f"({mode_txt}, sep. afín={sep_deg:.1f}°, cobertura={hull_ratio*100:.1f}%). "
                "Ángulo de cajón asumido en 90° (ajustable visualmente)."
            )
            return AutoCalibrationProposal(
                camera_id=camera_id,
                reference_resolution=resolution,
                calibration=cal,
                quad_px=quad_px,
                plane_points=plane_points,
                stall_angle_deg=stall_angle,
                horizon_line_homog=(float(l_inf[0]), float(l_inf[1]), float(l_inf[2])),
                horizon_roll_deg=None if is_affine else float(roll_deg),
                vanishing_points_px=(fa.vanishing_point_px, fb.vanishing_point_px),
                selected_family_ids=(fa.family_id, fb.family_id),
                abstained=False,
                confidence_tier=tier,
                confidence_score=float(conf_score),
                explanation_es=explanation,
                rejected_family_reasons=tuple(rejected_reasons),
                elapsed_ms=elapsed_ms,
            )
        except CalibrationError as exc:
            rejected_reasons.append(f"Homografía automática rechazada por validación: {exc}")

    # Abstención honesta: cuadrícula trapezoidal guiada centrada en la ROI.
    fallback_quad = _build_default_trapezoid_quad(resolution, cfg, search_roi=search_roi)
    cal = calibrate_camera(
        camera_id=camera_id,
        reference_resolution=resolution,
        image_points=fallback_quad,
        plane_points=plane_points,
        plane_spec=spec,
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        notes=(
            "Propuesta guiada de baja confianza (abstención automática): "
            "ajuste esquinas o líneas de la malla manualmente."
        ),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    reason_brief = (
        f"Sin 2 familias terrestres fiables ({len(candidate_families)} válidas de {len(families)})."
    )
    return AutoCalibrationProposal(
        camera_id=camera_id,
        reference_resolution=resolution,
        calibration=cal,
        quad_px=fallback_quad,
        plane_points=plane_points,
        stall_angle_deg=stall_angle,
        horizon_line_homog=None,
        horizon_roll_deg=None,
        vanishing_points_px=(None, None),
        selected_family_ids=None,
        abstained=True,
        confidence_tier=ConfidenceTier.LOW,
        confidence_score=0.22,
        explanation_es=f"Abstención automática: {reason_brief} Se muestra malla guiada para ajuste.",
        rejected_family_reasons=tuple(rejected_reasons),
        elapsed_ms=elapsed_ms,
    )


def auto_calibrate_from_frame(
    frame_bgr: np.ndarray,
    camera_id: str,
    *,
    search_roi: SearchROI | None = None,
    line_config: LineDetectorConfig | None = None,
    cal_config: AutoCalibrationConfig | None = None,
) -> tuple[AutoCalibrationProposal, LineDetectionResult]:
    """Atajo conveniente: detecta líneas y propone calibración proyectiva."""
    h, w = frame_bgr.shape[:2]
    det = detect_parking_lines(
        frame_bgr,
        config=line_config,
        search_rois=(search_roi,) if search_roi is not None else (),
    )
    prop = estimate_auto_calibration(
        det,
        camera_id=camera_id,
        resolution=(w, h),
        search_roi=search_roi,
        config=cal_config,
    )
    return prop, det


class InteractiveCalibrationGrid:
    """Controlador puro (sin ``cv2.imshow``) de la cuadrícula de calibración viva.

    Permite arrastrar esquinas individuales, desplazar lados completos, ajustar
    el ángulo visual ``stall_angle_deg`` (perpendicular/diagonal), activar
    calibración métrica solo con dimensiones verificadas y renderizar la vista
    superior rectificada en tiempo real.
    """

    def __init__(
        self,
        proposal: AutoCalibrationProposal,
        *,
        config: AutoCalibrationConfig | None = None,
    ) -> None:
        self.config = config if config is not None else AutoCalibrationConfig()
        self.initial_proposal = proposal
        self.camera_id = proposal.camera_id
        self.resolution = proposal.reference_resolution
        self.plane_spec = proposal.calibration.plane_spec
        self._quad_px: list[tuple[float, float]] = list(proposal.quad_px)
        self._stall_angle_deg: float = float(proposal.stall_angle_deg)
        self._abstained: bool = bool(proposal.abstained)
        self._base_tier: ConfidenceTier = proposal.confidence_tier
        self._explanation_es: str = proposal.explanation_es
        self._calibration: CameraCalibration | None = proposal.calibration
        self._plane_points: tuple[tuple[float, float], ...] = proposal.plane_points
        self._user_adjusted: bool = False

    @property
    def quad_px(self) -> tuple[tuple[float, float], ...]:
        return tuple(self._quad_px)

    @property
    def plane_points(self) -> tuple[tuple[float, float], ...]:
        return self._plane_points

    @property
    def calibration(self) -> CameraCalibration | None:
        return self._calibration

    @property
    def stall_angle_deg(self) -> float:
        return self._stall_angle_deg

    @property
    def abstained(self) -> bool:
        return self._abstained

    def _recompute(self, message_es: str) -> CalibrationUpdateResult:
        plane_pts = build_parallelogram_plane_points(
            self.plane_spec, self.config.plane_margin_ratio, self._stall_angle_deg
        )
        try:
            cal = calibrate_camera(
                camera_id=self.camera_id,
                reference_resolution=self.resolution,
                image_points=self._quad_px,
                plane_points=plane_pts,
                plane_spec=self.plane_spec,
                input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
                notes=(
                    f"Calibración {'métrica' if self.plane_spec.unit == PlaneUnit.METERS else 'visual proyectiva'} "
                    f"(ángulo={self._stall_angle_deg:.1f}°, "
                    f"ajustada_usuario={self._user_adjusted})."
                ),
            )
            self._calibration = cal
            self._plane_points = plane_pts
            tier = ConfidenceTier.MEDIUM if (self._abstained and self._user_adjusted) else self._base_tier
            stability = _evaluate_stability(
                self.camera_id,
                self.resolution,
                cal,
                self._quad_px,
                abstained=self._abstained and not self._user_adjusted,
                base_tier=tier,
                explanation_es=message_es,
            )
            return CalibrationUpdateResult(
                calibration=cal,
                quad_px=tuple(self._quad_px),
                plane_points=plane_pts,
                stall_angle_deg=self._stall_angle_deg,
                stability=stability,
                accepted_change=True,
                message_es=message_es,
            )
        except CalibrationError as exc:
            stability = _evaluate_stability(
                self.camera_id,
                self.resolution,
                self._calibration,
                self._quad_px,
                abstained=True,
                base_tier=ConfidenceTier.LOW,
                explanation_es=str(exc),
            )
            return CalibrationUpdateResult(
                calibration=self._calibration,
                quad_px=tuple(self._quad_px),
                plane_points=self._plane_points,
                stall_angle_deg=self._stall_angle_deg,
                stability=stability,
                accepted_change=False,
                message_es=f"Cambio rechazado para preservar estabilidad: {exc}",
            )

    def move_corner(
        self,
        corner_idx: int,
        new_pt_px: tuple[float, float],
    ) -> CalibrationUpdateResult:
        if not (0 <= corner_idx < 4):
            raise CalibrationError(f"Índice de esquina inválido: {corner_idx}.")
        margin = _safe_margin_px(self.resolution, self.config)
        prev = self._quad_px[corner_idx]
        self._quad_px[corner_idx] = _clamp_point_to_frame(new_pt_px, self.resolution, margin)
        prev_adj = self._user_adjusted
        self._user_adjusted = True
        res = self._recompute(f"Esquina P{corner_idx + 1} ajustada visualmente.")
        if not res.accepted_change:
            self._quad_px[corner_idx] = prev
            self._user_adjusted = prev_adj
        return res

    def move_edge(
        self,
        edge_idx: int,
        delta_px: tuple[float, float],
    ) -> CalibrationUpdateResult:
        if not (0 <= edge_idx < 4):
            raise CalibrationError(f"Índice de arista inválido: {edge_idx}.")
        i0 = edge_idx
        i1 = (edge_idx + 1) % 4
        margin = _safe_margin_px(self.resolution, self.config)
        dx, dy = float(delta_px[0]), float(delta_px[1])
        prev0, prev1 = self._quad_px[i0], self._quad_px[i1]
        self._quad_px[i0] = _clamp_point_to_frame((prev0[0] + dx, prev0[1] + dy), self.resolution, margin)
        self._quad_px[i1] = _clamp_point_to_frame((prev1[0] + dx, prev1[1] + dy), self.resolution, margin)
        prev_adj = self._user_adjusted
        self._user_adjusted = True
        res = self._recompute(f"Línea de referencia L{edge_idx + 1} desplazada.")
        if not res.accepted_change:
            self._quad_px[i0], self._quad_px[i1] = prev0, prev1
            self._user_adjusted = prev_adj
        return res

    def set_stall_angle(self, angle_deg: float) -> CalibrationUpdateResult:
        prev = self._stall_angle_deg
        self._stall_angle_deg = max(
            self.config.min_stall_angle_deg,
            min(self.config.max_stall_angle_deg, float(angle_deg)),
        )
        res = self._recompute(
            f"Ángulo visual ajustado a {self._stall_angle_deg:.1f}° "
            "(hipótesis visual, no medición métrica)."
        )
        if not res.accepted_change:
            self._stall_angle_deg = prev
        return res

    def set_metric_dimensions(
        self,
        width_m: float | None,
        height_m: float | None,
    ) -> CalibrationUpdateResult:
        prev_spec = self.plane_spec
        if width_m is None or height_m is None:
            self.plane_spec = ReferencePlaneSpec(
                output_width=self.config.default_plane_width,
                output_height=self.config.default_plane_height,
                unit=PlaneUnit.ARBITRARY,
            )
            msg = "Modo visual restaurado (PlaneUnit.ARBITRARY)."
        else:
            if not (math.isfinite(width_m) and math.isfinite(height_m) and width_m > 0 and height_m > 0):
                raise CalibrationError(
                    "Las dimensiones métricas en metros deben ser finitas y > 0."
                )
            self.plane_spec = ReferencePlaneSpec(
                output_width=max(1, int(round(width_m))),
                output_height=max(1, int(round(height_m))),
                unit=PlaneUnit.METERS,
                pixels_per_unit=max(10.0, 900.0 / max(width_m, height_m)),
            )
            msg = f"Calibración métrica activada: {width_m:.2f}m × {height_m:.2f}m."
        res = self._recompute(msg)
        if not res.accepted_change:
            self.plane_spec = prev_spec
        return res

    def reset_to_auto(self) -> CalibrationUpdateResult:
        p = self.initial_proposal
        self._quad_px = list(p.quad_px)
        self._stall_angle_deg = float(p.stall_angle_deg)
        self._abstained = bool(p.abstained)
        self._base_tier = p.confidence_tier
        self._explanation_es = p.explanation_es
        self._calibration = p.calibration
        self._plane_points = p.plane_points
        self.plane_spec = p.calibration.plane_spec
        self._user_adjusted = False
        return CalibrationUpdateResult(
            calibration=self._calibration,
            quad_px=tuple(self._quad_px),
            plane_points=self._plane_points,
            stall_angle_deg=self._stall_angle_deg,
            stability=self.stability_summary(),
            accepted_change=True,
            message_es="Cuadrícula restaurada a la propuesta automática inicial.",
        )

    def stability_summary(self) -> CalibrationStabilitySummary:
        tier = ConfidenceTier.MEDIUM if (self._abstained and self._user_adjusted) else self._base_tier
        return _evaluate_stability(
            self.camera_id,
            self.resolution,
            self._calibration,
            self._quad_px,
            abstained=self._abstained and not self._user_adjusted,
            base_tier=tier,
            explanation_es=self._explanation_es,
        )

    def diagnose(
        self,
        spaces=(),
        zones=(),
    ) -> CameraCalibrationDiagnosis:
        cfg = CameraGeometryConfig(
            camera_id=self.camera_id,
            reference_resolution=self.resolution,
            calibration=self._calibration,
            spaces=list(spaces),
            zones=list(zones),
        )
        return diagnose_camera_calibration(cfg)

    def project_grid_lines(
        self,
        nx: int = 8,
        ny: int = 6,
    ) -> list[tuple[tuple[float, float], tuple[float, float]]]:
        """Genera segmentos de una cuadrícula uniforme en el plano proyectados a la imagen."""
        if self._calibration is None or not self._calibration.is_valid:
            return []
        mapper = CoordinateMapper(self._calibration)
        tl, tr, br, bl = self._plane_points
        lines: list[tuple[tuple[float, float], tuple[float, float]]] = []

        def _lerp(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
            return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))

        for i in range(nx + 1):
            t = i / max(1, nx)
            p_top = _lerp(tl, tr, t)
            p_bot = _lerp(bl, br, t)
            try:
                pts = mapper.plane_to_image([p_top, p_bot], frame_resolution=self.resolution)
                lines.append((pts[0], pts[1]))
            except CalibrationError:
                continue
        for j in range(ny + 1):
            t = j / max(1, ny)
            p_left = _lerp(tl, bl, t)
            p_right = _lerp(tr, br, t)
            try:
                pts = mapper.plane_to_image([p_left, p_right], frame_resolution=self.resolution)
                lines.append((pts[0], pts[1]))
            except CalibrationError:
                continue
        return lines

    def render_rectified_preview(
        self,
        image: np.ndarray,
        preview_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Renderiza la vista superior rectificada en vivo con líneas guía."""
        out_w, out_h = (
            preview_size if preview_size is not None else (480, 320)
        )
        if self._calibration is None or not self._calibration.is_valid:
            blank = np.full((out_h, out_w, 3), 28, dtype=np.uint8)
            cv2.putText(
                blank,
                "Sin calibracion valida",
                (16, out_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (100, 120, 240),
                2,
                cv2.LINE_AA,
            )
            return blank

        transformer = PerspectiveTransformer(self._calibration)
        warped = transformer.warp_image(image, output_size=(out_w, out_h))
        # Dibujar contorno de los 4 puntos de referencia sobre la vista superior.
        pts_canvas = np.asarray(
            [
                transformer.plane_point_to_canvas(pt, output_size=(out_w, out_h))
                for pt in self._plane_points
            ],
            dtype=np.int32,
        )
        cv2.polylines(warped, [pts_canvas], True, (80, 230, 140), 2, cv2.LINE_AA)
        label = (
            f"Vista rectificada | {self._stall_angle_deg:.0f} deg | "
            f"{'METROS' if self.plane_spec.unit == PlaneUnit.METERS else 'ARBITRARIO'}"
        )
        cv2.rectangle(warped, (0, 0), (out_w, 26), (18, 22, 28), -1)
        cv2.putText(
            warped,
            label,
            (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 235, 250),
            1,
            cv2.LINE_AA,
        )
        return warped
