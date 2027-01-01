"""Detección configurable de líneas y estructuras de parqueadero como guías visuales (M2).

Mantiene **LSD (Line Segment Detector)** como método principal con realce
CLAHE + Top-Hat opcional para pintura clara sobre asfalto, y permite comparar
con ``Canny + HoughLinesP`` o modo ``hybrid``.

Integra (Bloques 1 y 2):
- Recorte espacial contra ``SearchROI`` e interiores erosionados de ``GroundZone``s.
- Perfil fotométrico transversal adaptativo sobre luminancia cruda (sin CLAHE).
- Reconstrucción conservadora de fragmentos colineales interrumpidos.
- Agrupación opcional en familias proyectivas por punto de fuga (``P^2``).

IMPORTANTE (OpenCV 5.1.0): ``lsd.detect(gray)[0]`` devuelve un array 2D de
forma ``(N, 4)`` en lugar de ``(N, 1, 4)`` (OpenCV 4.x). Este módulo normaliza
ambas formas con ``np.asarray(..., dtype=np.float64).reshape(-1, 4)``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
import time

import cv2
import numpy as np

from app.geometry.line_filtering import (
    ConfidenceTier,
    LineFilterConfig,
    PerspectiveLineFamily,
    PhotometricProfileKind,
    RejectedLineSegment,
    SearchROI,
    apply_spatial_roi_and_zone_mask,
    confidence_tier_from_score,
    evaluate_photometric_profiles,
    extract_perspective_line_families,
    reconstruct_collinear_segments,
)
from app.geometry.parking_space import GroundZone


class LineStructureRole(str, Enum):
    """Rol estructural estimado para cada segmento detectado (solo guía visual)."""

    DIVIDER_CANDIDATE = "divider_candidate"
    ROW_RAIL_CANDIDATE = "row_rail_candidate"
    LANE_OR_BOUNDARY = "lane_or_boundary"
    OTHER_GUIDE = "other_guide"


@dataclass(frozen=True)
class LineDetectorConfig:
    """Parámetros configurables para detección y agrupación de líneas."""

    method: str = "lsd"  # "lsd" | "hough" | "hybrid"
    use_clahe: bool = True
    clahe_clip_limit: float = 2.2
    use_tophat_paint_filter: bool = True
    tophat_kernel_px: int = 19
    min_length_ratio_of_diag: float = 0.018
    min_length_floor_px: float = 18.0
    merge_collinear: bool = True
    collinear_angle_tol_deg: float = 4.5
    collinear_perp_dist_px: float = 4.5
    collinear_gap_px: float = 24.0
    hough_canny_low: int = 50
    hough_canny_high: int = 150
    hough_threshold: int = 35
    max_segments: int = 600


@dataclass(frozen=True)
class DetectedLineSegment:
    """Segmento detectado normalizado e inmutable (solo referencia asistida)."""

    segment_id: int
    p1_px: tuple[float, float]
    p2_px: tuple[float, float]
    length_px: float
    angle_deg: float  # [0, 180)
    midpoint_px: tuple[float, float]
    strength: float
    role: LineStructureRole
    family_id: int
    method: str
    photometric_score: float = 0.5
    continuity_score: float = 1.0
    perspective_score: float = 0.5
    temporal_score: float | None = None
    confidence: float = 0.5
    confidence_tier: ConfidenceTier = ConfidenceTier.MEDIUM
    profile_kind: PhotometricProfileKind = PhotometricProfileKind.FAINT_OR_AMBIGUOUS
    is_reconstructed: bool = False


@dataclass(frozen=True)
class LineDetectionResult:
    """Conjunto de guías lineales, familias proyectivas, descartes e intersecciones."""

    segments: tuple[DetectedLineSegment, ...]
    dominant_angles_deg: tuple[float, ...]
    intersections_px: tuple[tuple[float, float], ...]
    elapsed_ms: float
    method: str
    raw_count: int
    merged_count: int
    rejected_segments: tuple[RejectedLineSegment, ...] = ()
    families: tuple[PerspectiveLineFamily, ...] = ()

    def active_segments(
        self,
        dismissed_ids: set[int] | frozenset[int] = frozenset(),
        roles: set[LineStructureRole] | None = None,
    ) -> list[DetectedLineSegment]:
        """Filtra segmentos excluyendo guías descartadas por el usuario."""
        out: list[DetectedLineSegment] = []
        for seg in self.segments:
            if seg.segment_id in dismissed_ids:
                continue
            if roles is not None and seg.role not in roles:
                continue
            out.append(seg)
        return out


def _normalize_lines_array(raw_lines: np.ndarray | None) -> np.ndarray:
    """Normaliza salidas ``(N, 4)`` (OpenCV 5.x) y ``(N, 1, 4)`` (OpenCV 4.x)."""
    if raw_lines is None:
        return np.empty((0, 4), dtype=np.float64)
    arr = np.asarray(raw_lines, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4), dtype=np.float64)
    return arr.reshape(-1, 4)


def _angle_deg_180(x1: float, y1: float, x2: float, y2: float) -> float:
    return float(math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0)


def _angular_diff_deg(a: float, b: float) -> float:
    diff = abs(a - b) % 180.0
    return min(diff, 180.0 - diff)


def _prepare_gray(image_bgr: np.ndarray, cfg: LineDetectorConfig) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve ``(gray_enhanced_for_detection, gray_raw_for_photometry)``."""
    if image_bgr.ndim == 2:
        gray_raw = image_bgr.copy()
    else:
        gray_raw = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    gray = gray_raw
    if cfg.use_clahe:
        clahe = cv2.createCLAHE(clipLimit=float(cfg.clahe_clip_limit), tileGridSize=(8, 8))
        gray = clahe.apply(gray)

    if cfg.use_tophat_paint_filter:
        k = max(3, int(cfg.tophat_kernel_px) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
        # Mezcla conservadora: realza pintura clara sin borrar líneas sombreadas suaves.
        gray = cv2.addWeighted(gray, 0.55, tophat, 0.85, 0)
    return gray, gray_raw


def _detect_lsd_raw(gray: np.ndarray, min_len_px: float) -> list[tuple[float, float, float, float, float, str]]:
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    raw_lines, _widths, _prec, nfa = lsd.detect(gray)
    arr = _normalize_lines_array(raw_lines)
    if arr.shape[0] == 0:
        return []
    nfa_arr = (
        np.asarray(nfa, dtype=np.float64).reshape(-1)
        if nfa is not None and np.asarray(nfa).size == arr.shape[0]
        else np.ones((arr.shape[0],), dtype=np.float64)
    )
    out: list[tuple[float, float, float, float, float, str]] = []
    for idx in range(arr.shape[0]):
        x1, y1, x2, y2 = (float(arr[idx, 0]), float(arr[idx, 1]), float(arr[idx, 2]), float(arr[idx, 3]))
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_len_px:
            continue
        strength = max(0.1, min(1.0, float(nfa_arr[idx]) / 12.0))
        out.append((x1, y1, x2, y2, strength, "lsd"))
    return out


def _detect_hough_raw(
    gray: np.ndarray,
    min_len_px: float,
    cfg: LineDetectorConfig,
) -> list[tuple[float, float, float, float, float, str]]:
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    edges = cv2.Canny(blur, cfg.hough_canny_low, cfg.hough_canny_high)
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=cfg.hough_threshold,
        minLineLength=max(8.0, min_len_px),
        maxLineGap=max(6.0, cfg.collinear_gap_px * 0.5),
    )
    arr = _normalize_lines_array(raw_lines)
    out: list[tuple[float, float, float, float, float, str]] = []
    for idx in range(arr.shape[0]):
        x1, y1, x2, y2 = (float(arr[idx, 0]), float(arr[idx, 1]), float(arr[idx, 2]), float(arr[idx, 3]))
        length = math.hypot(x2 - x1, y2 - y1)
        if length < min_len_px:
            continue
        out.append((x1, y1, x2, y2, min(1.0, length / max(1.0, min_len_px * 4.0)), "hough"))
    return out


def _merge_collinear_segments(
    raw: list[tuple[float, float, float, float, float, str]],
    cfg: LineDetectorConfig,
) -> list[tuple[float, float, float, float, float, str]]:
    if not cfg.merge_collinear or len(raw) <= 1:
        return raw

    items = sorted(raw, key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)
    used = [False] * len(items)
    merged: list[tuple[float, float, float, float, float, str]] = []

    for i in range(len(items)):
        if used[i]:
            continue
        used[i] = True
        x1, y1, x2, y2, strength_i, method_i = items[i]
        ang_i = _angle_deg_180(x1, y1, x2, y2)
        ux = math.cos(math.radians(ang_i))
        uy = math.sin(math.radians(ang_i))
        nx, ny = -uy, ux
        ox, oy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

        t_min = min((x1 - ox) * ux + (y1 - oy) * uy, (x2 - ox) * ux + (y2 - oy) * uy)
        t_max = max((x1 - ox) * ux + (y1 - oy) * uy, (x2 - ox) * ux + (y2 - oy) * uy)
        perp_acc = [0.0]
        weight_acc = max(1.0, t_max - t_min)
        best_strength = strength_i

        changed = True
        while changed:
            changed = False
            for j in range(len(items)):
                if used[j]:
                    continue
                jx1, jy1, jx2, jy2, strength_j, _ = items[j]
                ang_j = _angle_deg_180(jx1, jy1, jx2, jy2)
                if _angular_diff_deg(ang_i, ang_j) > cfg.collinear_angle_tol_deg:
                    continue
                if (
                    abs((jx1 - ox) * nx + (jy1 - oy) * ny) > cfg.collinear_perp_dist_px
                    or abs((jx2 - ox) * nx + (jy2 - oy) * ny) > cfg.collinear_perp_dist_px
                ):
                    continue
                jt1 = (jx1 - ox) * ux + (jy1 - oy) * uy
                jt2 = (jx2 - ox) * ux + (jy2 - oy) * uy
                j_min, j_max = min(jt1, jt2), max(jt1, jt2)
                gap = max(j_min - t_max, t_min - j_max)
                if gap <= cfg.collinear_gap_px:
                    used[j] = True
                    t_min = min(t_min, j_min)
                    t_max = max(t_max, j_max)
                    w_j = max(1.0, j_max - j_min)
                    p_avg = 0.5 * (
                        ((jx1 - ox) * nx + (jy1 - oy) * ny)
                        + ((jx2 - ox) * nx + (jy2 - oy) * ny)
                    )
                    perp_acc[0] += p_avg * w_j
                    weight_acc += w_j
                    best_strength = max(best_strength, strength_j)
                    changed = True

        n_shift = perp_acc[0] / weight_acc if weight_acc > 1e-6 else 0.0
        merged.append((ox + ux * t_min + nx * n_shift, oy + uy * t_min + ny * n_shift, ox + ux * t_max + nx * n_shift, oy + uy * t_max + ny * n_shift, best_strength, method_i))

    return merged


def _segment_intersection(
    s1: DetectedLineSegment,
    s2: DetectedLineSegment,
    margin_px: float = 14.0,
) -> tuple[float, float] | None:
    x1, y1 = s1.p1_px
    x2, y2 = s1.p2_px
    x3, y3 = s2.p1_px
    x4, y4 = s2.p2_px
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    u = ((x1 - x3) * (y1 - y2) - (y1 - y3) * (x1 - x2)) / denom
    t_pad = margin_px / max(1.0, s1.length_px)
    u_pad = margin_px / max(1.0, s2.length_px)
    if (-t_pad <= t <= 1.0 + t_pad) and (-u_pad <= u <= 1.0 + u_pad):
        return (float(x1 + t * (x2 - x1)), float(y1 + t * (y2 - y1)))
    return None


def _segments_intersect_or_close(
    x1: float, y1: float, x2: float, y2: float,
    x3: float, y3: float, x4: float, y4: float,
    tol: float = 6.0,
) -> bool:
    def _orient(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
        return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)

    o1 = _orient(x1, y1, x2, y2, x3, y3)
    o2 = _orient(x1, y1, x2, y2, x4, y4)
    o3 = _orient(x3, y3, x4, y4, x1, y1)
    o4 = _orient(x3, y3, x4, y4, x2, y2)
    if (o1 * o2 < 0.0) and (o3 * o4 < 0.0):
        return True

    def _pt_seg_dist2(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        dx, dy = bx - ax, by - ay
        lsq = dx * dx + dy * dy
        if lsq < 1e-9:
            return (px - ax) ** 2 + (py - ay) ** 2
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / lsq))
        cx, cy = ax + t * dx, ay + t * dy
        return (px - cx) ** 2 + (py - cy) ** 2

    tol2 = tol * tol
    return (
        _pt_seg_dist2(x1, y1, x3, y3, x4, y4) <= tol2
        or _pt_seg_dist2(x2, y2, x3, y3, x4, y4) <= tol2
        or _pt_seg_dist2(x3, y3, x1, y1, x2, y2) <= tol2
        or _pt_seg_dist2(x4, y4, x1, y1, x2, y2) <= tol2
    )


def _assign_structural_roles_from_crossings(
    segments: list[DetectedLineSegment],
    min_len_px: float,
) -> list[DetectedLineSegment]:
    """Asigna roles estructurales por cruces transversales reales (rápido, sin Shapely buffer)."""
    if not segments:
        return []
    pad = 6.0
    coords = np.array(
        [[s.p1_px[0], s.p1_px[1], s.p2_px[0], s.p2_px[1]] for s in segments],
        dtype=np.float64,
    )
    min_x = np.minimum(coords[:, 0], coords[:, 2]) - pad
    max_x = np.maximum(coords[:, 0], coords[:, 2]) + pad
    min_y = np.minimum(coords[:, 1], coords[:, 3]) - pad
    max_y = np.maximum(coords[:, 1], coords[:, 3]) + pad
    angs = np.array([s.angle_deg for s in segments], dtype=np.float64)

    out: list[DetectedLineSegment] = []
    for i, seg in enumerate(segments):
        # Filtro rápido vectorizado de bounding box y diferencia angular >= 22 deg.
        d_ang = np.abs(angs - angs[i]) % 180.0
        d_ang = np.minimum(d_ang, 180.0 - d_ang)
        cand_mask = (
            (d_ang >= 22.0)
            & (max_x >= min_x[i])
            & (min_x <= max_x[i])
            & (max_y >= min_y[i])
            & (min_y <= max_y[i])
        )
        x1, y1, x2, y2 = float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2]), float(coords[i, 3])
        cross_count = 0
        for j in np.flatnonzero(cand_mask):
            if _segments_intersect_or_close(
                x1, y1, x2, y2,
                float(coords[j, 0]), float(coords[j, 1]), float(coords[j, 2]), float(coords[j, 3]),
                tol=pad,
            ):
                cross_count += 1
                if cross_count >= 3:
                    break
        if cross_count >= 3 and seg.length_px >= min_len_px * 1.8:
            role = LineStructureRole.ROW_RAIL_CANDIDATE
        elif seg.family_id >= 0:
            role = LineStructureRole.DIVIDER_CANDIDATE
        elif cross_count >= 1:
            role = LineStructureRole.LANE_OR_BOUNDARY
        else:
            role = LineStructureRole.OTHER_GUIDE
        out.append(
            DetectedLineSegment(
                segment_id=seg.segment_id,
                p1_px=seg.p1_px,
                p2_px=seg.p2_px,
                length_px=seg.length_px,
                angle_deg=seg.angle_deg,
                midpoint_px=seg.midpoint_px,
                strength=seg.strength,
                role=role,
                family_id=seg.family_id,
                method=seg.method,
                photometric_score=seg.photometric_score,
                continuity_score=seg.continuity_score,
                perspective_score=seg.perspective_score,
                temporal_score=seg.temporal_score,
                confidence=seg.confidence,
                confidence_tier=seg.confidence_tier,
                profile_kind=seg.profile_kind,
                is_reconstructed=seg.is_reconstructed,
            )
        )
    return out


def detect_parking_lines(
    image_bgr: np.ndarray,
    config: LineDetectorConfig | None = None,
    roi_polygon_px: Sequence[tuple[float, float]] | None = None,
    *,
    search_rois: Sequence[SearchROI] = (),
    exclusion_zones: Sequence[GroundZone] = (),
    filter_config: LineFilterConfig | None = None,
) -> LineDetectionResult:
    """Detecta segmentos, aplica filtrado espacial/fotométrico y agrupa en familias proyectivas."""
    cfg = config if config is not None else LineDetectorConfig()
    fcfg = filter_config if filter_config is not None else LineFilterConfig()
    t0 = time.perf_counter()

    h, w = image_bgr.shape[:2]
    resolution = (w, h)
    diag = math.hypot(float(w), float(h))
    min_len_px = max(cfg.min_length_floor_px, diag * cfg.min_length_ratio_of_diag)

    gray_enhanced, gray_raw = _prepare_gray(image_bgr, cfg)
    method = cfg.method.lower()

    if method == "hough":
        raw = _detect_hough_raw(gray_enhanced, min_len_px, cfg)
    elif method == "hybrid":
        raw = _detect_lsd_raw(gray_enhanced, min_len_px) + _detect_hough_raw(gray_enhanced, min_len_px, cfg)
    else:
        raw = _detect_lsd_raw(gray_enhanced, min_len_px)
        method = "lsd"

    raw_count = len(raw)
    rejected: list[RejectedLineSegment] = []

    # 1. Filtrado espacial: ROI de búsqueda menos interiores erosionados de GroundZones excluidas.
    raw, spatial_rej = apply_spatial_roi_and_zone_mask(
        raw,
        resolution,
        fcfg,
        search_rois=search_rois,
        roi_polygon_px=roi_polygon_px,
        exclusion_zones=exclusion_zones,
    )
    rejected.extend(spatial_rej)

    # Acotar antes de la fusión colineal O(N^2) para evitar latencia excesiva en Hough con textura densa.
    pre_merge_cap = max(1200, cfg.max_segments * 2)
    if len(raw) > pre_merge_cap:
        raw.sort(key=lambda s: math.hypot(s[2] - s[0], s[3] - s[1]), reverse=True)
        raw = raw[:pre_merge_cap]

    # 2. Fusión colineal cercana base.
    merged = _merge_collinear_segments(raw, cfg)

    # 3. Evaluación fotométrica transversal adaptativa sobre luminancia cruda (sin CLAHE).
    merged, photo_metrics, photo_rej = evaluate_photometric_profiles(
        gray_raw,
        merged,
        fcfg,
        image_bgr=image_bgr if image_bgr.ndim == 3 else None,
    )
    rejected.extend(photo_rej)

    # 4. Reconstrucción conservadora de fragmentos colineales interrumpidos por oclusión.
    merged, photo_metrics, cont_scores, recon_flags = reconstruct_collinear_segments(
        merged,
        photo_metrics,
        resolution,
        fcfg,
        exclusion_zones=exclusion_zones,
    )

    # Ordenar por longitud ponderada por calidad fotométrica hasta max_segments.
    idx_order = sorted(
        range(len(merged)),
        key=lambda i: math.hypot(merged[i][2] - merged[i][0], merged[i][3] - merged[i][1])
        * (0.4 + 0.6 * photo_metrics[i].photometric_score),
        reverse=True,
    )[: cfg.max_segments]

    merged = [merged[i] for i in idx_order]
    photo_metrics = [photo_metrics[i] for i in idx_order]
    cont_scores = [cont_scores[i] for i in idx_order]
    recon_flags = [recon_flags[i] for i in idx_order]

    # 5. Familias proyectivas por punto de fuga (P^2) sin asumir paralelismo 2D.
    vp_weights = [
        math.hypot(s[2] - s[0], s[3] - s[1]) * (0.4 + 0.6 * m.photometric_score)
        for s, m in zip(merged, photo_metrics)
    ]
    families, fam_assign = extract_perspective_line_families(merged, vp_weights, fcfg)

    dom_angles = tuple(fam.mean_angle_deg for fam in families[:3])
    segments: list[DetectedLineSegment] = []
    for idx, (x1, y1, x2, y2, strength, m_name) in enumerate(merged):
        length = math.hypot(x2 - x1, y2 - y1)
        ang = _angle_deg_180(x1, y1, x2, y2)
        mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        met = photo_metrics[idx]
        fam_id, vp_score = fam_assign[idx]
        cont_sc = cont_scores[idx]

        # Puntuación heurística transparente (NO probabilidad calibrada).
        if fcfg.enable_perspective_families and families:
            conf = 0.42 * met.photometric_score + 0.36 * vp_score + 0.22 * cont_sc
        else:
            conf = 0.65 * met.photometric_score + 0.35 * cont_sc
        conf = max(0.0, min(1.0, float(conf)))

        segments.append(
            DetectedLineSegment(
                segment_id=idx,
                p1_px=(x1, y1),
                p2_px=(x2, y2),
                length_px=length,
                angle_deg=ang,
                midpoint_px=(mx, my),
                strength=strength,
                role=LineStructureRole.DIVIDER_CANDIDATE if fam_id >= 0 else LineStructureRole.OTHER_GUIDE,
                family_id=fam_id,
                method=m_name,
                photometric_score=met.photometric_score,
                continuity_score=cont_sc,
                perspective_score=vp_score,
                temporal_score=None,
                confidence=conf,
                confidence_tier=confidence_tier_from_score(conf),
                profile_kind=met.profile_kind,
                is_reconstructed=recon_flags[idx],
            )
        )

    # Clasificación estructural independiente de la orientación global horizontal/vertical.
    segments = _assign_structural_roles_from_crossings(segments, min_len_px)

    top_segs = segments[:80]
    intersections: list[tuple[float, float]] = []
    for i in range(len(top_segs)):
        for j in range(i + 1, len(top_segs)):
            if _angular_diff_deg(top_segs[i].angle_deg, top_segs[j].angle_deg) < 22.0:
                continue
            pt = _segment_intersection(top_segs[i], top_segs[j])
            if pt is not None and 0.0 <= pt[0] <= float(w) and 0.0 <= pt[1] <= float(h):
                intersections.append(pt)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return LineDetectionResult(
        segments=tuple(segments),
        dominant_angles_deg=dom_angles,
        intersections_px=tuple(intersections[:250]),
        elapsed_ms=elapsed_ms,
        method=method,
        raw_count=raw_count,
        merged_count=len(segments),
        rejected_segments=tuple(rejected),
        families=tuple(families),
    )
