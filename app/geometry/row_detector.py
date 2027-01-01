"""Propuesta automática de ``SearchROI`` y descubrimiento de filas (R1 + R3).

Convierte segmentos y familias proyectivas en:
1. ``AutoROIProposal``: envolvente del área de parqueo excluyendo zonas no
   estacionables (postes, cielo, grietas, carriles).
2. ``RowDetectionResult``: bandas candidatas de filas ("escaleras proyectivas")
   con semáforo de preparación (``READY_TO_ACCEPT`` / ``NEEDS_REVIEW`` /
   ``INSUFFICIENT_EVIDENCE``), inferencia conservadora por muñones y
   abstención explícita en tramos ocultos sin evidencia suficiente.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
from statistics import median
import time

import cv2
import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon

from app.calibration.calibration_models import CameraCalibration
from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import CalibrationError
from app.geometry.line_detector import (
    DetectedLineSegment,
    LineDetectionResult,
    LineStructureRole,
)
from app.geometry.line_filtering import (
    ConfidenceTier,
    PhotometricProfileKind,
    SearchROI,
)
from app.geometry.parking_space import (
    GroundZone,
    SpaceOrigin,
    ValidationSeverity,
    ZoneType,
)
from app.geometry.row_generator import (
    RowGenerationResult,
    SpaceProposal,
    propose_row_from_band,
)


class RowReadinessStatus(str, Enum):
    """Semáforo operativo de una fila detectada automáticamente."""

    READY_TO_ACCEPT = "ready_to_accept"
    NEEDS_REVIEW = "needs_review"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


@dataclass(frozen=True)
class RowDetectorConfig:
    """Parámetros configurables y adaptativos para Auto-ROI y descubrimiento de filas."""

    min_dividers_per_row: int = 3
    min_dividers_with_rail: int = 2
    max_gap_step_multiplier: float = 3.0
    min_band_overlap_ratio: float = 0.25
    min_row_depth_ratio_of_diag: float = 0.025
    min_row_depth_floor_px: float = 22.0
    max_row_depth_ratio_of_diag: float = 0.55
    stub_min_length_px: float = 8.0
    stub_max_depth_ratio: float = 0.55
    vertical_angle_tol_deg: float = 12.0
    roi_buffer_ratio_of_diag: float = 0.035
    top_sky_cutoff_ratio: float = 0.14
    ready_min_observed_ratio: float = 0.65
    max_rows: int = 12
    excluded_zone_types: tuple[ZoneType, ...] = (
        ZoneType.DRIVING_LANE,
        ZoneType.SIDEWALK_CURB,
        ZoneType.OBSTACLE,
    )


@dataclass(frozen=True)
class AutoROIProposal:
    """Región de búsqueda propuesta automáticamente para una cámara."""

    roi: SearchROI
    confidence_tier: ConfidenceTier
    is_fallback: bool
    contributing_segment_count: int
    explanation_es: str


@dataclass(frozen=True)
class DetectedRowCandidate:
    """Banda de fila descubierta automáticamente con sus propuestas y estado."""

    row_id: str
    family_id: int | None
    front_rail_px: tuple[tuple[float, float], tuple[float, float]]
    back_rail_px: tuple[tuple[float, float], tuple[float, float]]
    readiness: RowReadinessStatus
    status_message_es: str
    estimated_stall_count: int
    observed_divider_count: int
    inferred_divider_count: int
    divider_segment_ids: tuple[int, ...]
    stub_segment_ids: tuple[int, ...]
    abstained_spans_es: tuple[str, ...]
    row_generation: RowGenerationResult | None
    proposals: tuple[SpaceProposal, ...]
    confidence_tier: ConfidenceTier
    recommended_active: bool = True
    human_reason_es: str = ""


@dataclass(frozen=True)
class RowDetectionResult:
    """Resultado completo del descubrimiento automático de filas."""

    camera_id: str
    reference_resolution: tuple[int, int]
    rows: tuple[DetectedRowCandidate, ...]
    abstained_notes_es: tuple[str, ...]
    used_calibration: bool
    elapsed_ms: float

    @property
    def total_proposals(self) -> int:
        return sum(len(r.proposals) for r in self.rows)


def _is_vertical_family_id(
    line_result: LineDetectionResult,
    resolution: tuple[int, int],
    tol_deg: float,
) -> set[int]:
    """Identifica familias que probablemente corresponden a postes/muros/ventanas verticales.

    Si la familia casi vertical tiene cruces/uniones en T con rieles horizontales
    (p. ej. vista cenital o frontal real de parqueadero), se conserva como terrestre.
    """
    _, h = resolution
    vertical_ids: set[int] = set()
    by_fam: dict[int, list[DetectedLineSegment]] = {}
    for s in line_result.segments:
        by_fam.setdefault(int(s.family_id), []).append(s)

    horizontal_rails = [
        s
        for s in line_result.segments
        if (s.angle_deg <= 26.0 or s.angle_deg >= 154.0)
        and s.midpoint_px[1] >= 0.25 * h
        and (s.role == LineStructureRole.ROW_RAIL_CANDIDATE or s.length_px >= 0.18 * resolution[0])
        and (s.profile_kind == PhotometricProfileKind.PAINT_RIDGE or s.confidence >= 0.55)
    ]

    for fam in line_result.families:
        ang = abs(fam.mean_angle_deg) % 180.0
        if abs(ang - 90.0) > tol_deg:
            continue
        segs = by_fam.get(fam.family_id, [])
        if not segs:
            continue
        # Verificar si se cruzan/anclan a rieles horizontales de parqueadero (conserva cenitales).
        cross_hits = 0
        for s in segs[:40]:
            ls = LineString([s.p1_px, s.p2_px]).buffer(8.0)
            for hr in horizontal_rails[:30]:
                if ls.intersects(LineString([hr.p1_px, hr.p2_px])):
                    cross_hits += 1
                    break
            if cross_hits >= 3:
                break

        paint_ratio = sum(1 for s in segs if s.profile_kind == PhotometricProfileKind.PAINT_RIDGE) / max(1, len(segs))
        if fam.vanishing_point_px is None:
            # Paralelas verticales sin rieles transversales -> fachada/postes.
            if cross_hits < 2 or paint_ratio < 0.35:
                vertical_ids.add(fam.family_id)
        else:
            _, vp_y = fam.vanishing_point_px
            if abs(vp_y - 0.5 * h) > 1.15 * h:
                # Líneas casi verticales en imagen (p. ej. muros/árboles): exigir apoyo real en rieles.
                if not (cross_hits >= 3 and paint_ratio >= 0.45):
                    vertical_ids.add(fam.family_id)
    return vertical_ids


def _build_excluded_polygon(
    zones: Sequence[GroundZone],
    resolution: tuple[int, int],
    excluded_types: tuple[ZoneType, ...],
) -> Polygon | None:
    polys: list[Polygon] = []
    for z in zones:
        if z.zone_type not in excluded_types:
            continue
        p = Polygon(z.to_pixel_polygon(resolution))
        if p.is_valid and p.area > 1.0:
            polys.append(p)
    if not polys:
        return None
    merged = polys[0]
    for p in polys[1:]:
        merged = merged.union(p)
    return merged


def _build_fallback_roi(
    camera_id: str,
    resolution: tuple[int, int],
) -> AutoROIProposal:
    poly = ((0.06, 0.22), (0.94, 0.22), (0.98, 0.96), (0.02, 0.96))
    return AutoROIProposal(
        roi=SearchROI(
            roi_id=f"{camera_id}_auto_roi",
            camera_id=camera_id,
            polygon_normalized=poly,
            reference_resolution=resolution,
        ),
        confidence_tier=ConfidenceTier.LOW,
        is_fallback=True,
        contributing_segment_count=0,
        explanation_es=(
            "Evidencia lineal insuficiente para acotar el área de parqueo; "
            "se propone una región terrestre conservadora para ajuste manual."
        ),
    )


def propose_parking_search_roi(
    line_result: LineDetectionResult,
    camera_id: str,
    resolution: tuple[int, int],
    *,
    existing_zones: Sequence[GroundZone] = (),
    config: RowDetectorConfig | None = None,
) -> AutoROIProposal:
    """Propone una ``SearchROI`` envolvente del pavimento con estructura repetitiva."""
    cfg = config if config is not None else RowDetectorConfig()
    w, h = resolution
    diag = math.hypot(w, h)
    vert_fams = _is_vertical_family_id(line_result, resolution, cfg.vertical_angle_tol_deg)

    # Descartar grietas, bordes asimétricos, postes/fachadas verticales y parte superior (cielo/techos).
    # No eximir ciegamente DIVIDER_CANDIDATE en la zona superior: las fachadas suelen caer ahí.
    paint_pts_px: list[tuple[float, float]] = []
    fallback_pts_px: list[tuple[float, float]] = []
    used_paint = 0
    used_fallback = 0
    y_cut = max(cfg.top_sky_cutoff_ratio, 0.18) * h
    for seg in line_result.segments:
        if seg.family_id in vert_fams:
            continue
        if seg.profile_kind in (
            PhotometricProfileKind.DARK_CRACK_OR_JOINT,
            PhotometricProfileKind.ASYMMETRIC_STEP_EDGE,
        ):
            continue
        if seg.midpoint_px[1] < y_cut and seg.role != LineStructureRole.ROW_RAIL_CANDIDATE:
            continue
        fallback_pts_px.append(seg.p1_px)
        fallback_pts_px.append(seg.p2_px)
        used_fallback += 1
        if seg.profile_kind == PhotometricProfileKind.PAINT_RIDGE or seg.confidence >= 0.58:
            paint_pts_px.append(seg.p1_px)
            paint_pts_px.append(seg.p2_px)
            used_paint += 1

    if used_paint >= 6:
        # Podar outliers verticales extremos (p5..p98) para no incluir techos aislados.
        ys = sorted(p[1] for p in paint_pts_px)
        y_lo = ys[max(0, int(0.05 * len(ys)))]
        y_hi = ys[min(len(ys) - 1, int(0.98 * len(ys)))]
        pts_px = [p for p in paint_pts_px if y_lo - 18.0 <= p[1] <= y_hi + 18.0]
        used_count = max(used_paint, len(pts_px) // 2)
    else:
        pts_px = fallback_pts_px
        used_count = used_fallback

    if used_count < 4 or len(pts_px) < 6:
        return _build_fallback_roi(camera_id, resolution)

    hull = MultiPoint(pts_px).convex_hull
    if hull.is_empty or hull.area < 0.04 * (w * h):
        return _build_fallback_roi(camera_id, resolution)

    buf_px = max(12.0, cfg.roi_buffer_ratio_of_diag * diag)
    envelope = hull.buffer(buf_px).convex_hull.simplify(max(4.0, 0.008 * diag))
    # Recortar estrictamente al marco [0.01, 0.99] y evitar cielo superior (< top_sky_cutoff_ratio).
    frame_box = Polygon(
        [
            (0.01 * w, max(0.01, cfg.top_sky_cutoff_ratio) * h),
            (0.99 * w, max(0.01, cfg.top_sky_cutoff_ratio) * h),
            (0.99 * w, 0.99 * h),
            (0.01 * w, 0.99 * h),
        ]
    )
    clipped = envelope.intersection(frame_box)
    if not isinstance(clipped, Polygon) or not clipped.is_valid or clipped.area < 0.04 * (w * h):
        return _build_fallback_roi(camera_id, resolution)

    coords = list(clipped.exterior.coords)[:-1]
    if len(coords) > 12:
        coords = list(clipped.simplify(0.02 * diag).exterior.coords)[:-1]
    norm_poly = tuple(
        (max(0.0, min(1.0, float(x / w))), max(0.0, min(1.0, float(y / h))))
        for x, y in coords
    )
    if len(norm_poly) < 3:
        return _build_fallback_roi(camera_id, resolution)

    area_ratio = float(clipped.area / (w * h))
    tier = ConfidenceTier.HIGH if used_count >= 18 and 0.12 <= area_ratio <= 0.88 else ConfidenceTier.MEDIUM
    return AutoROIProposal(
        roi=SearchROI(
            roi_id=f"{camera_id}_auto_roi",
            camera_id=camera_id,
            polygon_normalized=norm_poly,
            reference_resolution=resolution,
        ),
        confidence_tier=tier,
        is_fallback=False,
        contributing_segment_count=used_count,
        explanation_es=(
            f"Área de parqueo propuesta a partir de {used_count} segmentos terrestres "
            f"(cobertura {area_ratio * 100:.1f}% del fotograma)."
        ),
    )


def _segment_in_roi_or_excluded(
    seg: DetectedLineSegment,
    roi_poly: Polygon | None,
    excl_poly: Polygon | None,
) -> bool:
    """Retorna ``True`` si el segmento debe conservarse (dentro de ROI y fuera de exclusiones)."""
    line = LineString([seg.p1_px, seg.p2_px])
    if roi_poly is not None and not roi_poly.intersects(line):
        return False
    if excl_poly is not None:
        try:
            inter = excl_poly.intersection(line)
            if inter.length > 0.72 * max(1.0, line.length):
                return False
        except Exception:
            pass
    return True


def _local_basis_for_family(
    segs: Sequence[DetectedLineSegment],
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula base ortonormal ``(u_axis, v_axis)`` donde ``v_axis`` sigue los divisores."""
    vecs: list[np.ndarray] = []
    weights: list[float] = []
    for seg in segs:
        dx = seg.p2_px[0] - seg.p1_px[0]
        dy = seg.p2_px[1] - seg.p1_px[1]
        n = math.hypot(dx, dy)
        if n < 1e-6:
            continue
        v = np.array([dx / n, dy / n], dtype=np.float64)
        if vecs and float(np.dot(v, vecs[0])) < 0.0:
            v = -v
        vecs.append(v)
        weights.append(seg.length_px)
    if not vecs:
        return (
            np.array([1.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0], dtype=np.float64),
        )
    v_sum = np.sum(np.asarray(vecs) * np.asarray(weights)[:, None], axis=0)
    n_sum = float(np.linalg.norm(v_sum))
    v_axis = v_sum / n_sum if n_sum > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)
    # Orientar v_axis hacia abajo/derecha de forma determinista.
    if v_axis[1] < -0.1 or (abs(v_axis[1]) <= 0.1 and v_axis[0] < 0.0):
        v_axis = -v_axis
    u_axis = np.array([-v_axis[1], v_axis[0]], dtype=np.float64)
    if u_axis[0] < 0.0:
        u_axis = -u_axis
    return u_axis, v_axis


@dataclass(frozen=True)
class _ProjectedDivider:
    seg: DetectedLineSegment
    u_mid: float
    v_min: float
    v_max: float
    v_len: float
    p_front: tuple[float, float]
    p_back: tuple[float, float]


def _project_segment_to_basis(
    seg: DetectedLineSegment,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    mapper: CoordinateMapper | None,
    resolution: tuple[int, int],
) -> _ProjectedDivider | None:
    if mapper is not None:
        try:
            pts = mapper.image_to_plane([seg.p1_px, seg.p2_px], frame_resolution=resolution)
        except CalibrationError:
            return None
    else:
        pts = [seg.p1_px, seg.p2_px]

    p1 = np.asarray(pts[0], dtype=np.float64)
    p2 = np.asarray(pts[1], dtype=np.float64)
    u1, v1 = float(np.dot(p1, u_axis)), float(np.dot(p1, v_axis))
    u2, v2 = float(np.dot(p2, u_axis)), float(np.dot(p2, v_axis))
    if not (math.isfinite(u1) and math.isfinite(v1) and math.isfinite(u2) and math.isfinite(v2)):
        return None
    if v1 <= v2:
        v_min, v_max = v1, v2
        p_back, p_front = seg.p1_px, seg.p2_px
    else:
        v_min, v_max = v2, v1
        p_back, p_front = seg.p2_px, seg.p1_px
    return _ProjectedDivider(
        seg=seg,
        u_mid=0.5 * (u1 + u2),
        v_min=v_min,
        v_max=v_max,
        v_len=max(1.0, v_max - v_min),
        p_front=p_front,
        p_back=p_back,
    )


def _overlap_ratio_1d(a0: float, a1: float, b0: float, b1: float) -> float:
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    denom = max(1e-6, min(a1 - a0, b1 - b0))
    return inter / denom


def _cluster_into_ladder_bands(
    items: Sequence[_ProjectedDivider],
    cfg: RowDetectorConfig,
) -> tuple[list[list[_ProjectedDivider]], list[str]]:
    """Agrupa divisores proyectados en bandas de filas evitando saltar huecos grandes."""
    if not items:
        return [], []
    # 1) Agrupar primero por banda de profundidad (v_min, v_max) con solapamiento suficiente.
    by_len = sorted(items, key=lambda it: it.v_len, reverse=True)
    bands: list[list[_ProjectedDivider]] = []
    for it in by_len:
        best_idx: int | None = None
        best_ov = 0.0
        for b_idx, band in enumerate(bands):
            v_lo = float(median(x.v_min for x in band))
            v_hi = float(median(x.v_max for x in band))
            ov = _overlap_ratio_1d(it.v_min, it.v_max, v_lo, v_hi)
            # Evitar mezclar segmentos de profundidades radicalmente distintas.
            med_len = float(median(x.v_len for x in band))
            len_ratio = it.v_len / max(1e-6, med_len)
            if ov >= cfg.min_band_overlap_ratio and 0.42 <= len_ratio <= 2.35 and ov > best_ov:
                best_ov = ov
                best_idx = b_idx
        if best_idx is not None:
            bands[best_idx].append(it)
        else:
            bands.append([it])

    # 2) Dentro de cada banda, ordenar por u_mid y partir en sub-bandas si hay huecos > 3x paso.
    split_bands: list[list[_ProjectedDivider]] = []
    abstained_notes: list[str] = []
    for band in bands:
        ordered = sorted(band, key=lambda it: it.u_mid)
        if len(ordered) < 2:
            continue
        diffs = [
            ordered[i + 1].u_mid - ordered[i].u_mid
            for i in range(len(ordered) - 1)
            if (ordered[i + 1].u_mid - ordered[i].u_mid) > 8.0
        ]
        if not diffs:
            continue
        ref_step = float(median(diffs))
        max_gap = max(ref_step * cfg.max_gap_step_multiplier, ref_step * 2.2)

        current: list[_ProjectedDivider] = [ordered[0]]
        for nxt in ordered[1:]:
            gap = nxt.u_mid - current[-1].u_mid
            if gap > max_gap:
                if len(current) >= cfg.min_dividers_with_rail:
                    split_bands.append(current)
                abstained_notes.append(
                    f"Tramo omitido por hueco amplio sin divisores visibles "
                    f"(gap={gap:.0f} > límite={max_gap:.0f})."
                )
                current = [nxt]
            else:
                current.append(nxt)
        if len(current) >= cfg.min_dividers_with_rail:
            split_bands.append(current)

    return split_bands, abstained_notes


def _fit_band_rails_px(
    band: Sequence[_ProjectedDivider],
) -> tuple[tuple[tuple[float, float], tuple[float, float]], tuple[tuple[float, float], tuple[float, float]]]:
    """Ajusta rieles frontal y trasero robustos sobre los extremos del racimo."""
    ordered = sorted(band, key=lambda it: it.u_mid)
    fronts = [it.p_front for it in ordered]
    backs = [it.p_back for it in ordered]
    if len(ordered) == 2:
        return (fronts[0], fronts[1]), (backs[0], backs[1])

    # Ajuste lineal robusto por mitades (evita que un extremo ruidoso incline el riel).
    def _robust_line(pts: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], tuple[float, float]]:
        arr = np.asarray(pts, dtype=np.float64)
        p_lo = arr[0]
        p_hi = arr[-1]
        if len(arr) >= 4:
            mid = len(arr) // 2
            c_lo = np.median(arr[:mid], axis=0)
            c_hi = np.median(arr[mid:], axis=0)
            d = c_hi - c_lo
            dn = float(np.dot(d, d))
            if dn > 1e-6:
                d_unit = d / math.sqrt(dn)
                ts = (arr - c_lo) @ d_unit
                t_min, t_max = float(np.min(ts)), float(np.max(ts))
                p_lo = c_lo + t_min * d_unit
                p_hi = c_lo + t_max * d_unit
        return (
            (float(p_lo[0]), float(p_lo[1])),
            (float(p_hi[0]), float(p_hi[1])),
        )

    return _robust_line(fronts), _robust_line(backs)


def _find_attached_stubs(
    band: Sequence[_ProjectedDivider],
    all_candidates: Sequence[_ProjectedDivider],
    cfg: RowDetectorConfig,
) -> list[_ProjectedDivider]:
    """Encuentra muñones cortos alineados al mismo riel frontal de una banda."""
    if not band:
        return []
    used_ids = {it.seg.segment_id for it in band}
    u_min = min(it.u_mid for it in band)
    u_max = max(it.u_mid for it in band)
    v_front_med = float(median(it.v_max for it in band))
    v_depth_med = float(median(it.v_len for it in band))
    tol_v = max(14.0, 0.25 * v_depth_med)

    stubs: list[_ProjectedDivider] = []
    for cand in all_candidates:
        if cand.seg.segment_id in used_ids:
            continue
        if cand.seg.length_px < cfg.stub_min_length_px:
            continue
        if cand.v_len > cfg.stub_max_depth_ratio * v_depth_med:
            continue
        if not (u_min <= cand.u_mid <= u_max):
            continue
        if abs(cand.v_max - v_front_med) <= tol_v or abs(cand.v_min - (v_front_med - v_depth_med)) <= tol_v:
            stubs.append(cand)
    return stubs


def _row_has_rail_support(
    band: Sequence[_ProjectedDivider],
    front_rail_px: tuple[tuple[float, float], tuple[float, float]],
    back_rail_px: tuple[tuple[float, float], tuple[float, float]],
    line_result: LineDetectionResult,
    tol_px: float = 16.0,
) -> bool:
    used_ids = {it.seg.segment_id for it in band}
    f_line = LineString(front_rail_px).buffer(tol_px)
    b_line = LineString(back_rail_px).buffer(tol_px)
    for seg in line_result.segments:
        if seg.segment_id in used_ids:
            continue
        sl = LineString([seg.p1_px, seg.p2_px])
        if f_line.intersects(sl) or b_line.intersects(sl):
            return True
    return False


def _band_perpendicular_depths_px(
    front_rail_px: tuple[tuple[float, float], tuple[float, float]],
    back_rail_px: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float, float]:
    """Calcula ``(d_min, d_med, d_max)`` de la separación perpendicular real entre rieles."""
    f0, f1 = front_rail_px
    b0, b1 = back_rail_px
    # Asegurar que b0/b1 no estén cruzados respecto a f0/f1.
    if ((f1[0] - f0[0]) * (b1[0] - b0[0]) + (f1[1] - f0[1]) * (b1[1] - b0[1])) < 0.0:
        b0, b1 = b1, b0
    f_line = LineString([f0, f1])
    b_line = LineString([b0, b1])
    f_mid = (0.5 * (f0[0] + f1[0]), 0.5 * (f0[1] + f1[1]))
    b_mid = (0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1]))
    samples = [
        float(f_line.distance(Point(b0))),
        float(f_line.distance(Point(b_mid))),
        float(f_line.distance(Point(b1))),
        float(b_line.distance(Point(f0))),
        float(b_line.distance(Point(f_mid))),
        float(b_line.distance(Point(f1))),
    ]
    samples.sort()
    return (samples[0], float(median(samples)), samples[-1])


def _rail_depth_px(
    front_rail_px: tuple[tuple[float, float], tuple[float, float]],
    back_rail_px: tuple[tuple[float, float], tuple[float, float]],
) -> float:
    return _band_perpendicular_depths_px(front_rail_px, back_rail_px)[1]


def _angular_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _orient_rung_endpoints(
    seg: DetectedLineSegment,
    vp_px: tuple[float, float] | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Orienta ``(p_back, p_front)`` de manera consistente usando el punto de fuga."""
    p1, p2 = seg.p1_px, seg.p2_px
    if vp_px is not None:
        d1 = math.hypot(p1[0] - vp_px[0], p1[1] - vp_px[1])
        d2 = math.hypot(p2[0] - vp_px[0], p2[1] - vp_px[1])
        if abs(d1 - d2) > 4.0:
            # p_back más cercano al punto de fuga, p_front más cercano a la cámara.
            return (p1, p2) if d1 < d2 else (p2, p1)
    if abs(p2[1] - p1[1]) > 2.0:
        return (p1, p2) if p1[1] <= p2[1] else (p2, p1)
    return (p1, p2) if p1[0] <= p2[0] else (p2, p1)


def _rung_item_from_segment(
    seg: DetectedLineSegment,
    vp_px: tuple[float, float] | None,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
) -> _ProjectedDivider:
    p_back, p_front = _orient_rung_endpoints(seg, vp_px)
    p1 = np.asarray(p_back, dtype=np.float64)
    p2 = np.asarray(p_front, dtype=np.float64)
    u1, v1 = float(np.dot(p1, u_axis)), float(np.dot(p1, v_axis))
    u2, v2 = float(np.dot(p2, u_axis)), float(np.dot(p2, v_axis))
    return _ProjectedDivider(
        seg=seg,
        u_mid=0.5 * (u1 + u2),
        v_min=min(v1, v2),
        v_max=max(v1, v2),
        v_len=max(1.0, abs(v2 - v1)),
        p_front=p_front,
        p_back=p_back,
    )


def _pair_is_valid_neighbor(
    a: _ProjectedDivider,
    b: _ProjectedDivider,
    diag: float,
) -> tuple[bool, float, np.ndarray]:
    """Evalúa si dos peldaños de la misma familia pueden ser vecinos en una fila proyectiva."""
    if _angular_diff_deg(a.seg.angle_deg, b.seg.angle_deg) > 22.0:
        return False, 0.0, np.zeros(2, dtype=np.float64)
    len_a = max(1.0, a.seg.length_px)
    len_b = max(1.0, b.seg.length_px)
    ratio = len_a / len_b
    if ratio < 0.45 or ratio > 2.25:
        return False, 0.0, np.zeros(2, dtype=np.float64)
    mean_len = 0.5 * (len_a + len_b)

    va = np.array([a.p_front[0] - a.p_back[0], a.p_front[1] - a.p_back[1]], dtype=np.float64)
    vb = np.array([b.p_front[0] - b.p_back[0], b.p_front[1] - b.p_back[1]], dtype=np.float64)
    b_back, b_front = b.p_back, b.p_front
    if float(np.dot(va, vb)) < 0.0:
        vb = -vb
        b_back, b_front = b.p_front, b.p_back
    v_avg = va / max(1e-6, float(np.linalg.norm(va))) + vb / max(1e-6, float(np.linalg.norm(vb)))
    v_norm = float(np.linalg.norm(v_avg))
    if v_norm < 1e-6:
        return False, 0.0, np.zeros(2, dtype=np.float64)
    v_unit = v_avg / v_norm

    dm = np.array(
        [b.seg.midpoint_px[0] - a.seg.midpoint_px[0], b.seg.midpoint_px[1] - a.seg.midpoint_px[1]],
        dtype=np.float64,
    )
    d = float(np.linalg.norm(dm))
    if d < 1e-3:
        return False, 0.0, np.zeros(2, dtype=np.float64)

    d_perp = abs(float(dm[0] * v_unit[1] - dm[1] * v_unit[0]))
    d_along = abs(float(np.dot(dm, v_unit)))
    sin_phi = d_perp / d
    min_perp = max(14.0, 0.012 * diag)
    if sin_phi < 0.40 or d_perp < min_perp or d_perp > 2.45 * mean_len or d_along > 1.35 * mean_len:
        return False, 0.0, np.zeros(2, dtype=np.float64)

    quad = Polygon([a.p_front, b_front, b_back, a.p_back])
    if not quad.is_valid or quad.area < 180.0:
        return False, 0.0, np.zeros(2, dtype=np.float64)
    return True, d_perp, dm / d


def _align_chain_endpoints(chain: list[_ProjectedDivider]) -> list[_ProjectedDivider]:
    """Alinea ``(p_back, p_front)`` a lo largo de la cadena y ordena por cuerda principal."""
    if len(chain) < 2:
        return chain
    ref_v = np.array(
        [chain[0].p_front[0] - chain[0].p_back[0], chain[0].p_front[1] - chain[0].p_back[1]],
        dtype=np.float64,
    )
    aligned: list[_ProjectedDivider] = [chain[0]]
    for it in chain[1:]:
        vi = np.array([it.p_front[0] - it.p_back[0], it.p_front[1] - it.p_back[1]], dtype=np.float64)
        if float(np.dot(ref_v, vi)) < 0.0:
            aligned.append(
                _ProjectedDivider(
                    seg=it.seg,
                    u_mid=it.u_mid,
                    v_min=it.v_min,
                    v_max=it.v_max,
                    v_len=it.v_len,
                    p_front=it.p_back,
                    p_back=it.p_front,
                )
            )
        else:
            aligned.append(it)
    # Re-indexar u_mid proyectando sobre la cuerda de los extremos de la cadena.
    chord = np.array(
        [
            aligned[-1].seg.midpoint_px[0] - aligned[0].seg.midpoint_px[0],
            aligned[-1].seg.midpoint_px[1] - aligned[0].seg.midpoint_px[1],
        ],
        dtype=np.float64,
    )
    cn = float(np.linalg.norm(chord))
    if cn > 1e-6:
        cu = chord / cn
        if cu[0] < -0.15 or (abs(cu[0]) <= 0.15 and cu[1] < 0.0):
            cu = -cu
        o = np.asarray(aligned[0].seg.midpoint_px, dtype=np.float64)
        reproj = [
            _ProjectedDivider(
                seg=it.seg,
                u_mid=float(np.dot(np.asarray(it.seg.midpoint_px, dtype=np.float64) - o, cu)),
                v_min=it.v_min,
                v_max=it.v_max,
                v_len=it.v_len,
                p_front=it.p_front,
                p_back=it.p_back,
            )
            for it in aligned
        ]
        reproj.sort(key=lambda x: x.u_mid)
        return reproj
    return aligned


def _cluster_projective_divider_chains(
    items: Sequence[_ProjectedDivider],
    diag: float,
    cfg: RowDetectorConfig,
) -> tuple[list[list[_ProjectedDivider]], list[str]]:
    """Agrupa divisores en cadenas proyectivas vecinas sin asumir paralelismo 2D global."""
    n = len(items)
    if n < 2:
        return [], []

    # Ordenar semillas por evidencia de pintura y longitud útil.
    order = sorted(
        range(n),
        key=lambda i: (
            1 if items[i].seg.profile_kind == PhotometricProfileKind.PAINT_RIDGE else 0,
            items[i].seg.confidence,
            items[i].seg.length_px,
        ),
        reverse=True,
    )

    used = [False] * n
    chains: list[list[_ProjectedDivider]] = []
    abstained_notes: list[str] = []
    max_turn_cos = math.cos(math.radians(22.0))

    def _extend(chain_idx: list[int], direction_vec: np.ndarray, forward: bool) -> None:
        steps: list[float] = []
        while True:
            cur_i = chain_idx[-1] if forward else chain_idx[0]
            cur = items[cur_i]
            best_j: int | None = None
            best_score = float("inf")
            best_dir = direction_vec
            best_step = 0.0
            med_step = float(median(steps)) if steps else None

            for j in range(n):
                if used[j] or j in chain_idx:
                    continue
                ok, d_perp, u_dir = _pair_is_valid_neighbor(cur, items[j], diag)
                if not ok:
                    continue
                if float(np.dot(u_dir, direction_vec)) < max_turn_cos:
                    continue
                if med_step is not None:
                    ratio_step = d_perp / max(1.0, med_step)
                    if ratio_step < 0.38:
                        continue
                    if ratio_step > 2.85:
                        continue
                # Favorecer vecinos cercanos con pintura clara.
                paint_bonus = 0.72 if items[j].seg.profile_kind == PhotometricProfileKind.PAINT_RIDGE else 1.0
                sc = d_perp * paint_bonus
                if sc < best_score:
                    best_score = sc
                    best_j = j
                    best_dir = u_dir
                    best_step = d_perp

            if best_j is None:
                break
            if forward:
                chain_idx.append(best_j)
            else:
                chain_idx.insert(0, best_j)
            used[best_j] = True
            steps.append(best_step)
            direction_vec = 0.65 * direction_vec + 0.35 * best_dir
            dn = float(np.linalg.norm(direction_vec))
            if dn > 1e-6:
                direction_vec = direction_vec / dn

    for seed_i in order:
        if used[seed_i]:
            continue
        # Buscar el mejor par inicial para fijar la dirección de la fila.
        best_pair_j: int | None = None
        best_pair_sc = float("inf")
        best_pair_dir = np.zeros(2, dtype=np.float64)
        for j in range(n):
            if j == seed_i or used[j]:
                continue
            ok, d_perp, u_dir = _pair_is_valid_neighbor(items[seed_i], items[j], diag)
            if not ok:
                continue
            paint_bonus = 0.68 if items[j].seg.profile_kind == PhotometricProfileKind.PAINT_RIDGE else 1.0
            sc = d_perp * paint_bonus
            if sc < best_pair_sc:
                best_pair_sc = sc
                best_pair_j = j
                best_pair_dir = u_dir

        if best_pair_j is None:
            continue

        chain_idx = [seed_i, best_pair_j]
        used[seed_i] = True
        used[best_pair_j] = True
        _extend(chain_idx, best_pair_dir, forward=True)
        _extend(chain_idx, -best_pair_dir, forward=False)

        if len(chain_idx) >= cfg.min_dividers_with_rail:
            chains.append(_align_chain_endpoints([items[i] for i in chain_idx]))
        else:
            for i in chain_idx:
                used[i] = False

    if not chains and n >= 3:
        abstained_notes.append(
            "Los segmentos no forman cadenas vecinas coherentes en perspectiva."
        )
    return chains, abstained_notes


def _band_surface_chromatic_reject(
    band_poly: Polygon,
    band: Sequence[_ProjectedDivider],
    hsv_img: np.ndarray | None,
) -> bool:
    """Rechaza bandas sobre vegetación o fachadas saturadas si falta evidencia de pintura."""
    if hsv_img is None:
        return False
    h, w = hsv_img.shape[:2]
    minx, miny, maxx, maxy = band_poly.bounds
    x0 = max(0, int(math.floor(minx)))
    y0 = max(0, int(math.floor(miny)))
    x1 = min(w - 1, int(math.ceil(maxx)))
    y1 = min(h - 1, int(math.ceil(maxy)))
    if x1 - x0 < 6 or y1 - y0 < 6:
        return False

    xs = np.linspace(x0, x1, 14)
    ys = np.linspace(y0, y1, 10)
    non_pavement = 0
    total = 0
    for yy in ys:
        yi = int(round(yy))
        for xx in xs:
            xi = int(round(xx))
            if not band_poly.contains(Point(float(xi), float(yi))):
                continue
            hv, sv, vv = hsv_img[yi, xi]
            total += 1
            is_green = 32 <= hv <= 92 and sv >= 55 and vv >= 32
            is_brick = (hv <= 15 or hv >= 166) and sv >= 78 and vv >= 40
            if is_green or is_brick:
                non_pavement += 1
    if total < 12:
        return False
    ratio = non_pavement / float(total)
    paint_ratio = sum(
        1 for it in band if it.seg.profile_kind == PhotometricProfileKind.PAINT_RIDGE
    ) / max(1, len(band))
    return ratio >= 0.40 and paint_ratio < 0.50


def _endpoint_rail_residuals_px(
    band: Sequence[_ProjectedDivider],
    front_rail: tuple[tuple[float, float], tuple[float, float]],
    back_rail: tuple[tuple[float, float], tuple[float, float]],
) -> tuple[float, float]:
    f_line = LineString(front_rail)
    b_line = LineString(back_rail)
    f_res = [float(f_line.distance(Point(it.p_front))) for it in band]
    b_res = [float(b_line.distance(Point(it.p_back))) for it in band]
    return float(median(f_res)), float(median(b_res))


def _count_interior_crosscuts(
    band_poly: Polygon,
    front_rail: tuple[tuple[float, float], tuple[float, float]],
    back_rail: tuple[tuple[float, float], tuple[float, float]],
    depth_px: float,
    med_rung_ang: float,
    line_result: LineDetectionResult,
    band_seg_ids: set[int],
) -> int:
    """Cuenta segmentos de pintura transversales que cruzan por el centro de la banda."""
    f_line = LineString(front_rail)
    b_line = LineString(back_rail)
    count = 0
    for seg in line_result.segments:
        if seg.segment_id in band_seg_ids:
            continue
        if seg.profile_kind != PhotometricProfileKind.PAINT_RIDGE:
            continue
        if _angular_diff_deg(seg.angle_deg, med_rung_ang) < 28.0:
            continue
        mid = Point(seg.midpoint_px)
        if not band_poly.contains(mid):
            continue
        if f_line.distance(mid) < 0.22 * depth_px or b_line.distance(mid) < 0.22 * depth_px:
            continue
        if seg.length_px >= 0.45 * depth_px:
            count += 1
            if count >= 3:
                return count
    return count


def detect_parking_rows(
    line_result: LineDetectionResult,
    camera_id: str,
    resolution: tuple[int, int],
    *,
    calibration: CameraCalibration | None = None,
    search_roi: SearchROI | None = None,
    exclusion_zones: Sequence[GroundZone] = (),
    config: RowDetectorConfig | None = None,
    image_bgr: np.ndarray | None = None,
) -> RowDetectionResult:
    """Descubre automáticamente bandas de filas candidatas y genera propuestas ``PROPOSED``."""
    t0 = time.perf_counter()
    cfg = config if config is not None else RowDetectorConfig()
    w, h = resolution
    diag = math.hypot(w, h)
    min_depth_px = max(cfg.min_row_depth_floor_px, cfg.min_row_depth_ratio_of_diag * diag)
    max_depth_px = cfg.max_row_depth_ratio_of_diag * diag
    max_divider_len_px = 0.25 * diag

    hsv_img = (
        cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        if image_bgr is not None and image_bgr.ndim == 3 and image_bgr.shape[:2] == (h, w)
        else None
    )

    mapper: CoordinateMapper | None = None
    if calibration is not None and calibration.is_valid:
        try:
            mapper = CoordinateMapper(calibration)
        except CalibrationError:
            mapper = None

    roi_poly: Polygon | None = None
    if search_roi is not None and len(search_roi.polygon_normalized) >= 3:
        cand_roi = Polygon(search_roi.to_pixel_polygon(resolution))
        if cand_roi.is_valid and cand_roi.area > 1.0:
            roi_poly = cand_roi
    excl_poly = _build_excluded_polygon(exclusion_zones, resolution, cfg.excluded_zone_types)
    vert_fams = _is_vertical_family_id(line_result, resolution, cfg.vertical_angle_tol_deg)
    fam_vp_map = {f.family_id: f.vanishing_point_px for f in line_result.families}

    # Agrupar segmentos útiles por familia proyectiva (excluyendo rieles/cables muy largos).
    by_fam: dict[int, list[DetectedLineSegment]] = {}
    for seg in line_result.segments:
        if seg.family_id in vert_fams:
            continue
        if seg.role == LineStructureRole.ROW_RAIL_CANDIDATE:
            continue
        if seg.length_px > max_divider_len_px:
            continue
        if seg.profile_kind in (
            PhotometricProfileKind.DARK_CRACK_OR_JOINT,
            PhotometricProfileKind.ASYMMETRIC_STEP_EDGE,
        ):
            continue
        if not _segment_in_roi_or_excluded(seg, roi_poly, excl_poly):
            continue
        by_fam.setdefault(int(seg.family_id), []).append(seg)

    discovered_rows: list[DetectedRowCandidate] = []
    global_abstained: list[str] = []
    row_counter = 1

    # Recolectar y puntuar todas las bandas candidatas antes de deduplicar en 2D.
    raw_band_candidates: list[
        tuple[
            float,
            int,
            list[_ProjectedDivider],
            list[_ProjectedDivider],
            tuple[tuple[float, float], tuple[float, float]],
            tuple[tuple[float, float], tuple[float, float]],
            Polygon,
            list[_ProjectedDivider],
        ]
    ] = []

    for fam_id, fam_segs in by_fam.items():
        if len(fam_segs) < cfg.min_dividers_with_rail:
            continue
        u_axis, v_axis = _local_basis_for_family(fam_segs)
        vp_px = fam_vp_map.get(fam_id)
        projected = [_rung_item_from_segment(s, vp_px, u_axis, v_axis) for s in fam_segs]
        if len(projected) < cfg.min_dividers_with_rail:
            continue

        bands, band_notes = _cluster_projective_divider_chains(projected, diag, cfg)
        global_abstained.extend(band_notes)

        for band in bands:
            stubs = _find_attached_stubs(band, projected, cfg)
            paint_count = sum(
                1 for it in band if it.seg.profile_kind == PhotometricProfileKind.PAINT_RIDGE
            )
            front_rail, back_rail = _fit_band_rails_px(band)
            # Evitar cruce bow-tie entre frente y fondo.
            fx = front_rail[1][0] - front_rail[0][0]
            fy = front_rail[1][1] - front_rail[0][1]
            bx = back_rail[1][0] - back_rail[0][0]
            by = back_rail[1][1] - back_rail[0][1]
            if (fx * bx + fy * by) < 0.0:
                back_rail = (back_rail[1], back_rail[0])

            # Evidencia mínima de fila: >= 3 peldaños (o 2 + muñón + riel real).
            has_rail_sup = _row_has_rail_support(band, front_rail, back_rail, line_result)
            if len(band) < cfg.min_dividers_per_row:
                if not (len(stubs) >= 1 and has_rail_sup):
                    continue
            if not (paint_count >= 2 or (paint_count >= 1 and len(band) >= 4)):
                continue

            d_min, depth, _d_max = _band_perpendicular_depths_px(front_rail, back_rail)
            if depth < min_depth_px or depth > max_depth_px:
                continue
            if d_min < 0.30 * depth:
                continue

            # Alineación de extremos contra los rieles ajustados.
            med_f_res, med_b_res = _endpoint_rail_residuals_px(band, front_rail, back_rail)
            if (med_f_res + med_b_res) > 0.36 * depth:
                global_abstained.append("Banda descartada por extremos desalineados respecto a sus rieles.")
                continue

            rail_vec_x = 0.5 * (
                (front_rail[1][0] - front_rail[0][0]) + (back_rail[1][0] - back_rail[0][0])
            )
            rail_vec_y = 0.5 * (
                (front_rail[1][1] - front_rail[0][1]) + (back_rail[1][1] - back_rail[0][1])
            )
            rail_len = math.hypot(rail_vec_x, rail_vec_y)
            if rail_len < 0.75 * depth:
                continue

            # Si los peldaños son casi verticales, exigir un riel aproximadamente horizontal.
            med_rung_ang = float(median(it.seg.angle_deg for it in band))
            if abs((med_rung_ang % 180.0) - 90.0) <= 16.0 and abs(rail_vec_y) > 0.45 * rail_len:
                continue

            # Verificar coherencia transversal divisor vs. riel (>= 26°).
            r_ux, r_uy = rail_vec_x / rail_len, rail_vec_y / rail_len
            angles_from_rail: list[float] = []
            for it in band:
                dx = it.p_front[0] - it.p_back[0]
                dy = it.p_front[1] - it.p_back[1]
                dn = math.hypot(dx, dy)
                if dn < 1e-6:
                    continue
                cos_a = max(-1.0, min(1.0, abs((dx / dn) * r_ux + (dy / dn) * r_uy)))
                angles_from_rail.append(math.degrees(math.acos(cos_a)))
            if not angles_from_rail:
                continue
            med_ang = float(median(angles_from_rail))
            if med_ang < 26.0:
                continue

            band_poly = Polygon([front_rail[0], front_rail[1], back_rail[1], back_rail[0]])
            if not band_poly.is_valid or band_poly.area < 400.0:
                continue

            # Descartar bandas que cruzan transversalmente divisiones reales de otras filas.
            band_ids = {it.seg.segment_id for it in band}
            if _count_interior_crosscuts(
                band_poly, front_rail, back_rail, depth, med_rung_ang, line_result, band_ids
            ) >= 3:
                global_abstained.append(
                    "Banda descartada porque cruza transversalmente divisiones reales de otras filas."
                )
                continue

            # Descartar bandas sobre vegetación o fachadas sin pintura mayoritaria.
            if _band_surface_chromatic_reject(band_poly, band, hsv_img):
                global_abstained.append(
                    "Banda descartada por superficie no pavimentada (vegetación o fachada)."
                )
                continue

            med_conf = float(median(it.seg.confidence for it in band))
            score = (
                (len(band) + 1.1 * paint_count + (0.6 if has_rail_sup else 0.0))
                * max(0.15, med_conf)
                * math.sin(math.radians(min(90.0, med_ang)))
            )
            raw_band_candidates.append(
                (score, fam_id, band, projected, front_rail, back_rail, band_poly, stubs)
            )

    raw_band_candidates.sort(key=lambda item: item[0], reverse=True)
    accepted_band_polys: list[Polygon] = []
    accumulated_spaces = []

    for _score, fam_id, band, _projected, front_rail, back_rail, band_poly, stubs in raw_band_candidates:
        # Supresión no-máxima 2D estricta entre bandas de filas.
        overlaps_prev = False
        for prev_poly in accepted_band_polys:
            inter_area = band_poly.intersection(prev_poly).area
            min_area = max(1.0, min(band_poly.area, prev_poly.area))
            if (inter_area / min_area) > 0.16:
                overlaps_prev = True
                break
        if overlaps_prev:
            continue

        row_id = f"R{row_counter}"

        gen_res: RowGenerationResult | None = None
        try:
            gen_res = propose_row_from_band(
                camera_id=camera_id,
                resolution=resolution,
                front_rail_px=front_rail,
                back_rail_px=back_rail,
                line_result=line_result,
                existing_spaces=accumulated_spaces,
                calibration=calibration,
                id_prefix=f"{row_id}_",
            )
        except Exception as exc:
            global_abstained.append(f"Fila {row_id} omitida por error geométrico: {exc}")
            continue

        # Filtrar cualquier propuesta con error topológico duro o que solape filas ya aceptadas.
        valid_props_list: list[SpaceProposal] = []
        for p in gen_res.proposals:
            if p.validation_severity == ValidationSeverity.ERROR:
                continue
            pp = Polygon(p.space.to_pixel_polygon(resolution))
            if not pp.is_valid or pp.area < 40.0:
                continue
            if any(
                (pp.intersection(Polygon(ex.to_pixel_polygon(resolution))).area / max(1.0, min(pp.area, Polygon(ex.to_pixel_polygon(resolution)).area)))
                > 0.05
                for ex in accumulated_spaces
            ):
                continue
            valid_props_list.append(p)
        valid_props = tuple(valid_props_list)
        has_error = len(valid_props) < len(gen_res.proposals)
        obs_div = gen_res.detected_divider_count
        inf_div = gen_res.inferred_divider_count
        total_div = max(1, obs_div + inf_div)
        obs_ratio = obs_div / total_div

        # Compuerta física anti-rejillas/fachadas/ventanas: rechazar bandas con
        # plazas absurdamente estrechas o desproporcionadas respecto a la profundidad.
        if valid_props:
            stall_widths: list[float] = []
            stall_depths: list[float] = []
            for vp in valid_props:
                pts_v = vp.space.to_pixel_polygon(resolution)
                if len(pts_v) >= 4:
                    w_top = math.hypot(pts_v[1][0] - pts_v[0][0], pts_v[1][1] - pts_v[0][1])
                    w_bot = math.hypot(pts_v[2][0] - pts_v[3][0], pts_v[2][1] - pts_v[3][1])
                    d_lft = math.hypot(pts_v[3][0] - pts_v[0][0], pts_v[3][1] - pts_v[0][1])
                    d_rgt = math.hypot(pts_v[2][0] - pts_v[1][0], pts_v[2][1] - pts_v[1][1])
                    stall_widths.append(0.5 * (w_top + w_bot))
                    stall_depths.append(max(1.0, 0.5 * (d_lft + d_rgt)))
            if stall_widths and stall_depths:
                med_w = float(median(stall_widths))
                med_d = float(median(stall_depths))
                min_stall_w_px = max(18.0, 0.015 * diag)
                aspect_wd = med_w / max(1.0, med_d)
                if med_w < min_stall_w_px or aspect_wd < 0.22 or aspect_wd > 2.4:
                    global_abstained.append(
                        f"Banda descartada por proporción no plausible "
                        f"(ancho={med_w:.0f}px, prof={med_d:.0f}px, relación={aspect_wd:.2f})."
                    )
                    continue

        row_abstained: list[str] = []
        if gen_res.requires_user_intervention and gen_res.intervention_reason:
            row_abstained.append(gen_res.intervention_reason)

        if not valid_props or (obs_div < 2 and not stubs):
            global_abstained.append(
                f"Banda {row_id} omitida por evidencia insuficiente ({obs_div} divisores observados)."
            )
            continue
        elif (
            not has_error
            and not gen_res.requires_user_intervention
            and obs_ratio >= cfg.ready_min_observed_ratio
            and all(p.space.origin == SpaceOrigin.OBSERVED for p in valid_props)
            and all(p.validation_severity != ValidationSeverity.WARNING for p in valid_props)
        ):
            readiness = RowReadinessStatus.READY_TO_ACCEPT
            msg = f"Esta fila está lista para aceptar ({len(valid_props)} plazas)."
            human_reason = "Líneas claras y consistentes en toda la fila."
            tier = (
                ConfidenceTier.HIGH
                if all(p.confidence_tier == ConfidenceTier.HIGH for p in valid_props)
                else ConfidenceTier.MEDIUM
            )
            out_props = valid_props
        else:
            readiness = RowReadinessStatus.NEEDS_REVIEW
            msg = (
                f"Esta fila necesita revisión ({len(valid_props)} plazas; "
                f"{inf_div} inferidas, {len(stubs)} muñones)."
            )
            if inf_div > 0:
                human_reason = "Hay vehículos o sombras ocultando parte de las líneas."
            elif has_error:
                human_reason = "Alguna plaza se cruza con una fila vecina o es muy estrecha."
            else:
                human_reason = "Líneas desgastadas o parciales: verifica los bordes."
            tier = ConfidenceTier.MEDIUM
            out_props = valid_props

        # Pre-activar solo filas principales coherentes (>= 2 plazas y sin solape grave).
        rec_active = (
            len(out_props) >= 2
            and not has_error
            and (readiness == RowReadinessStatus.READY_TO_ACCEPT or obs_ratio >= 0.50)
            and len(accepted_band_polys) < 6
        )

        row_counter += 1
        accepted_band_polys.append(band_poly)
        accumulated_spaces.extend(p.space for p in out_props)
        discovered_rows.append(
            DetectedRowCandidate(
                row_id=row_id,
                family_id=fam_id,
                front_rail_px=front_rail,
                back_rail_px=back_rail,
                readiness=readiness,
                status_message_es=msg,
                estimated_stall_count=len(out_props),
                observed_divider_count=obs_div,
                inferred_divider_count=inf_div,
                divider_segment_ids=tuple(it.seg.segment_id for it in band),
                stub_segment_ids=tuple(it.seg.segment_id for it in stubs),
                abstained_spans_es=tuple(row_abstained),
                row_generation=gen_res,
                proposals=out_props,
                confidence_tier=tier,
                recommended_active=rec_active,
                human_reason_es=human_reason,
            )
        )
        if len(discovered_rows) >= cfg.max_rows:
            break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not discovered_rows:
        global_abstained.append(
            "No se descubrieron filas con estructura periódica suficiente; "
            "dibuje una banda guía o use la herramienta de plaza proyectiva."
        )

    return RowDetectionResult(
        camera_id=camera_id,
        reference_resolution=resolution,
        rows=tuple(discovered_rows),
        abstained_notes_es=tuple(global_abstained),
        used_calibration=mapper is not None,
        elapsed_ms=elapsed_ms,
    )
