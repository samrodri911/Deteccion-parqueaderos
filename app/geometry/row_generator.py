"""Generador semiautomático de filas con familias proyectivas y Programación Dinámica 1D (M3).

No convierte ninguna señal en regla absoluta:
- Combina evidencia fotométrica (``photometric_score``), cobertura transversal
  (``span_score``), anclaje suave a rieles (``anchor_score``, no obligatorio),
  consistencia con el punto de fuga de la fila (``vp_score``) y continuidad.
- Respeta plazas irregulares (no fuerza anchuras idénticas).
- Usa homografía solo cuando ``calibration_advisor`` confirma proyección
  confiable; en caso contrario usa progresión proyectiva 1D en imagen.
- Nunca acepta propuestas automáticamente: todas nacen en ``PROPOSED``
  (o ``INVALID`` con confianza acotada si hay error topológico duro).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math
from statistics import median

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from app.calibration.calibration_advisor import is_region_projection_reliable
from app.calibration.calibration_models import CameraCalibration
from app.calibration.coordinate_mapper import CoordinateMapper, pixels_to_normalized
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.geometry_validator import (
    GeometryValidatorConfig,
    validate_geometry_detailed,
)
from app.geometry.line_detector import DetectedLineSegment, LineDetectionResult
from app.geometry.line_filtering import (
    ConfidenceTier,
    LineFilterConfig,
    LineRejectionReason,
    RejectedLineSegment,
    extract_perspective_line_families,
)
from app.geometry.parking_space import (
    ParkingSpace,
    SpaceOrigin,
    ValidationSeverity,
)


class ProposalStatus(str, Enum):
    """Ciclo de vida supervisado por el usuario para propuestas geométricas."""

    PROPOSED = "proposed"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    INVALID = "invalid"


@dataclass(frozen=True)
class SpaceProposal:
    """Espacio candidato pendiente de revisión, edición o aceptación."""

    space: ParkingSpace
    status: ProposalStatus = ProposalStatus.PROPOSED
    confidence: float = 0.5
    generation_method: str = "detected_dividers"
    used_detected_lines: tuple[int, ...] = ()
    validation_severity: ValidationSeverity = ValidationSeverity.VALID
    notes_es: str = ""
    confidence_tier: ConfidenceTier = ConfidenceTier.MEDIUM
    confidence_breakdown: tuple[tuple[str, float], ...] = ()
    confidence_explanation_es: str = ""


@dataclass(frozen=True)
class RowGenerationResult:
    """Resultado completo de generar una fila o propagar vecinos."""

    proposals: tuple[SpaceProposal, ...]
    requires_user_intervention: bool
    intervention_reason: str | None
    detected_divider_count: int
    inferred_divider_count: int
    front_rail_px: tuple[tuple[float, float], ...]
    back_rail_px: tuple[tuple[float, float], ...]
    accepted_dividers_px: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = ()
    rejected_dividers: tuple[RejectedLineSegment, ...] = ()
    row_vanishing_point_px: tuple[float, float] | None = None


@dataclass(frozen=True)
class _RailDivider:
    u_front: float  # [0, 1] sobre riel frontal
    v_back: float  # [0, 1] sobre riel trasero
    observed: bool
    source_line_ids: tuple[int, ...]
    score: float = 0.5
    is_seed: bool = False
    pt_front: tuple[float, float] = (0.0, 0.0)
    pt_back: tuple[float, float] = (0.0, 0.0)
    photo_score: float = 0.5
    span_score: float = 0.5
    anchor_score: float = 0.5
    vp_score: float = 0.5
    continuity_score: float = 1.0
    raw_seg: DetectedLineSegment | None = None


def _proposal_tier(score: float) -> ConfidenceTier:
    if score >= 0.72:
        return ConfidenceTier.HIGH
    if score >= 0.45:
        return ConfidenceTier.MEDIUM
    return ConfidenceTier.LOW


def _polyline_lengths(pts: Sequence[tuple[float, float]]) -> tuple[list[float], float]:
    cum = [0.0]
    for i in range(len(pts) - 1):
        d = math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        cum.append(cum[-1] + d)
    return cum, cum[-1]


def _point_at_param(
    pts: Sequence[tuple[float, float]],
    cum: Sequence[float],
    total: float,
    t: float,
) -> tuple[float, float]:
    t_c = max(0.0, min(1.0, float(t)))
    target = t_c * total
    for i in range(len(pts) - 1):
        if target <= cum[i + 1] or i == len(pts) - 2:
            seg_len = cum[i + 1] - cum[i]
            if seg_len < 1e-9:
                return pts[i]
            alpha = max(0.0, min(1.0, (target - cum[i]) / seg_len))
            return (
                pts[i][0] + alpha * (pts[i + 1][0] - pts[i][0]),
                pts[i][1] + alpha * (pts[i + 1][1] - pts[i][1]),
            )
    return pts[-1]


def _sub_polyline(
    pts: Sequence[tuple[float, float]],
    cum: Sequence[float],
    total: float,
    t0: float,
    t1: float,
) -> list[tuple[float, float]]:
    if t0 > t1:
        t0, t1 = t1, t0
    p_start = _point_at_param(pts, cum, total, t0)
    p_end = _point_at_param(pts, cum, total, t1)
    out = [p_start]
    s0, s1 = t0 * total, t1 * total
    for i in range(1, len(pts) - 1):
        if s0 + 1e-3 < cum[i] < s1 - 1e-3:
            out.append(pts[i])
    out.append(p_end)
    return out


def _intersect_infinite_line_with_polyline(
    p1: tuple[float, float],
    p2: tuple[float, float],
    poly: Sequence[tuple[float, float]],
    cum: Sequence[float],
    total: float,
) -> tuple[float, tuple[float, float]] | None:
    x1, y1 = p1
    x2, y2 = p2
    if math.hypot(x2 - x1, y2 - y1) < 1e-6:
        return None
    best: tuple[float, tuple[float, float]] | None = None
    best_dist = float("inf")
    mid_x, mid_y = 0.5 * (x1 + x2), 0.5 * (y1 + y2)

    for i in range(len(poly) - 1):
        x3, y3 = poly[i]
        x4, y4 = poly[i + 1]
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-7:
            continue
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
        if -0.04 <= u <= 1.04:
            ix = x3 + u * (x4 - x3)
            iy = y3 + u * (y4 - y3)
            u_clamped = max(0.0, min(1.0, u))
            seg_len = cum[i + 1] - cum[i]
            param = (cum[i] + u_clamped * seg_len) / max(1e-9, total)
            dist = math.hypot(ix - mid_x, iy - mid_y)
            if dist < best_dist:
                best_dist = dist
                best = (max(0.0, min(1.0, param)), (ix, iy))
    return best


def _angular_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _polygon_iou(a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]) -> float:
    pa = Polygon(a)
    pb = Polygon(b)
    if not pa.is_valid:
        pa = pa.buffer(0)
    if not pb.is_valid:
        pb = pb.buffer(0)
    if pa.area <= 1e-6 or pb.area <= 1e-6:
        return 0.0
    inter = float(pa.intersection(pb).area)
    union = float(pa.union(pb).area)
    return inter / union if union > 1e-9 else 0.0


def _merge_close_dividers(
    dividers: list[_RailDivider],
    min_gap_param: float = 0.036,
) -> list[_RailDivider]:
    if not dividers:
        return []
    ordered = sorted(dividers, key=lambda d: 0.5 * (d.u_front + d.v_back))
    clusters: list[list[_RailDivider]] = [[ordered[0]]]
    for dv in ordered[1:]:
        prev_cluster = clusters[-1]
        w_sum = sum(max(0.05, x.score) for x in prev_cluster)
        prev_u = sum(x.u_front * max(0.05, x.score) for x in prev_cluster) / w_sum
        prev_v = sum(x.v_back * max(0.05, x.score) for x in prev_cluster) / w_sum
        if abs(dv.u_front - prev_u) < min_gap_param and abs(dv.v_back - prev_v) < min_gap_param:
            prev_cluster.append(dv)
        else:
            clusters.append([dv])

    out: list[_RailDivider] = []
    for cl in clusters:
        best = max(cl, key=lambda d: (1 if d.is_seed else 0, d.score))
        obs = any(d.observed for d in cl)
        is_seed = any(d.is_seed for d in cl)
        src = tuple(sorted({lid for d in cl for lid in d.source_line_ids}))
        w_sum = sum(max(0.05, d.score) for d in cl)
        u_avg = sum(d.u_front * max(0.05, d.score) for d in cl) / w_sum
        v_avg = sum(d.v_back * max(0.05, d.score) for d in cl) / w_sum
        out.append(
            _RailDivider(
                u_front=u_avg,
                v_back=v_avg,
                observed=obs,
                source_line_ids=src,
                score=best.score,
                is_seed=is_seed,
                pt_front=best.pt_front,
                pt_back=best.pt_back,
                photo_score=best.photo_score,
                span_score=best.span_score,
                anchor_score=best.anchor_score,
                vp_score=best.vp_score,
                continuity_score=best.continuity_score,
                raw_seg=best.raw_seg,
            )
        )
    return out


def _fit_linear_step_model(
    anchors: list[_RailDivider],
    ref_step: float | None = None,
) -> tuple[float, float] | None:
    if len(anchors) < 3:
        return None
    mids: list[float] = []
    steps: list[float] = []
    for i in range(len(anchors) - 1):
        du = anchors[i + 1].u_front - anchors[i].u_front
        if du > 0.03:
            mids.append(0.5 * (anchors[i].u_front + anchors[i + 1].u_front))
            steps.append(du)
    if len(steps) < 2:
        return None
    base = float(ref_step) if (ref_step is not None and ref_step > 0.03) else float(median(steps))
    kept = [(m, s) for m, s in zip(mids, steps) if 0.60 * base <= s <= 1.65 * base]
    if len(kept) < 2:
        return (base, 0.0)
    xs = np.array([k[0] for k in kept], dtype=np.float64)
    ys = np.array([k[1] for k in kept], dtype=np.float64)
    if float(np.std(xs)) < 0.05:
        return (float(np.median(ys)), 0.0)
    b, a = np.polyfit(xs, ys, 1)
    # Limitar la pendiente para que un único ruido en un extremo no tuerza el paso local.
    b_max = base * 0.45
    b_clamped = max(-b_max, min(b_max, float(b)))
    a_adj = float(np.median(ys - b_clamped * xs))
    return (a_adj, b_clamped)


def _expected_step_at(
    u_mid: float,
    model: tuple[float, float] | None,
    fallback_step: float,
) -> float:
    if model is None:
        return max(0.035, fallback_step)
    a, b = model
    pred = a + b * u_mid
    return max(0.035, min(fallback_step * 2.1, max(fallback_step * 0.48, pred)))


def _estimate_robust_fundamental_step(
    dividers: list[_RailDivider],
    f_pts: Sequence[tuple[float, float]],
    f_cum: Sequence[float],
    f_total: float,
    b_pts: Sequence[tuple[float, float]],
    b_cum: Sequence[float],
    b_total: float,
    seed_widths_u: Sequence[float],
    expected_count: int | None,
) -> float:
    """Estima el paso fundamental ``Δu`` evitando caer en ruido intra-plaza."""
    if seed_widths_u:
        return float(median(seed_widths_u))
    if expected_count is not None and expected_count >= 1:
        return max(0.035, 1.0 / float(expected_count))

    strong = [d for d in dividers if d.score >= 0.62]
    pool = strong if len(strong) >= 2 else [d for d in dividers if d.score >= 0.45]
    if len(pool) < 2:
        pool = dividers
    if len(pool) < 2:
        return 0.20

    # Votación ponderada por diferencias adyacentes y de segundo orden con compuerta suave de aspecto perpendicular.
    weighted_steps: list[tuple[float, float]] = []
    for i in range(len(pool)):
        for j in range(i + 1, min(len(pool), i + 3)):
            d1, d2 = pool[i], pool[j]
            du = d2.u_front - d1.u_front
            if du < 0.035 or du > 0.70:
                continue
            p_f1 = _point_at_param(f_pts, f_cum, f_total, d1.u_front)
            p_f2 = _point_at_param(f_pts, f_cum, f_total, d2.u_front)
            p_b1 = _point_at_param(b_pts, b_cum, b_total, d1.v_back)
            w_px = math.hypot(p_f2[0] - p_f1[0], p_f2[1] - p_f1[1])
            d_px = max(8.0, math.hypot(p_b1[0] - p_f1[0], p_b1[1] - p_f1[1]))
            # Componente perpendicular aproximada al ángulo oblicuo del divisor.
            dx_r, dy_r = p_f2[0] - p_f1[0], p_f2[1] - p_f1[1]
            dx_d, dy_d = p_b1[0] - p_f1[0], p_b1[1] - p_f1[1]
            cross = abs(dx_r * dy_d - dy_r * dx_d)
            sin_alpha = max(0.25, cross / max(1e-6, w_px * d_px))
            perp_ratio = (w_px * sin_alpha) / d_px
            # Evitar que grietas/capós dentro de un cajón (perp_ratio muy bajo) definan el paso fundamental.
            aspect_weight = 1.0 if perp_ratio >= 0.24 else max(0.08, perp_ratio / 0.24)
            # Elevar al cuadrado la evidencia para que líneas fuertes dominen sobre ruido intra-plaza.
            w = max(0.05, (d1.score * d2.score) ** 2) * aspect_weight * (1.0 if j == i + 1 else 0.55)
            weighted_steps.append((du, w))

    if not weighted_steps:
        return 0.20

    # Mediana ponderada robusta.
    weighted_steps.sort(key=lambda kv: kv[0])
    total_w = sum(w for _, w in weighted_steps)
    acc = 0.0
    for step, w in weighted_steps:
        acc += w
        if acc >= 0.50 * total_w:
            return float(step)
    return float(weighted_steps[-1][0])


def _select_dividers_dp(
    candidates: list[_RailDivider],
    step_model: tuple[float, float] | None,
    fallback_step: float,
) -> tuple[list[_RailDivider], list[_RailDivider]]:
    """Selecciona la cadena óptima de divisores mediante Programación Dinámica 1D.

    Permite plazas irregulares (sin forzar anchuras iguales) y saltos sobre
    divisores ocultos (``m = 2..6``), penalizando tajadas estrechas espurias.
    """
    n = len(candidates)
    if n <= 2:
        return list(candidates), []

    # Asegurar extremos suaves si faltan cerca de 0.0 o 1.0.
    nodes = list(candidates)
    if nodes[0].u_front > _expected_step_at(0.5 * nodes[0].u_front, step_model, fallback_step) * 0.72:
        nodes.insert(0, _RailDivider(0.0, 0.0, observed=False, source_line_ids=(), score=0.32))
    if (1.0 - nodes[-1].u_front) > _expected_step_at(0.5 * (1.0 + nodes[-1].u_front), step_model, fallback_step) * 0.72:
        nodes.append(_RailDivider(1.0, 1.0, observed=False, source_line_ids=(), score=0.32))

    m_n = len(nodes)
    dp = [-1e9] * m_n
    prev = [-1] * m_n
    dp[0] = nodes[0].score * 1.15

    for j in range(1, m_n):
        dj = nodes[j]
        node_reward = dj.score * (1.6 if dj.is_seed else 1.15)
        for i in range(j):
            if dp[i] <= -1e8:
                continue
            di = nodes[i]
            du = dj.u_front - di.u_front
            dv = dj.v_back - di.v_back
            if du < 0.025 or dv < 0.020:
                continue
            loc = _expected_step_at(0.5 * (di.u_front + dj.u_front), step_model, fallback_step)
            ratio = du / max(1e-6, loc)
            if ratio < 0.50:
                # Subdivisión demasiado estrecha (típica de capó/parabrisas dentro de un cajón).
                continue
            if ratio < 0.62 and (not dj.is_seed and not di.is_seed) and min(di.score, dj.score) < 0.72:
                continue

            if 0.68 <= ratio <= 1.55:
                # Rango flexible que preserva plazas irregulares sin forzar tamaños idénticos.
                trans_cost = 0.25 * abs(ratio - 1.0)
            elif ratio < 0.68:
                trans_cost = 1.15 + 2.4 * (0.68 - ratio)
            else:
                k_est = max(2, min(7, int(round(ratio))))
                err_k = abs(ratio - k_est)
                # Penalización moderada por saltar divisores ocultos: prefiere divisores reales cuando existen.
                trans_cost = 0.42 * (k_est - 1) + 1.35 * err_k

            cand_val = dp[i] + node_reward - trans_cost
            if cand_val > dp[j]:
                dp[j] = cand_val
                prev[j] = i

    if prev[m_n - 1] == -1:
        # Fallback seguro: conservar extremos y nodos de mayor evidencia sin cruces.
        return nodes, []

    chosen_idx: set[int] = set()
    cur = m_n - 1
    while cur != -1:
        chosen_idx.add(cur)
        cur = prev[cur]

    selected = [nodes[k] for k in range(m_n) if k in chosen_idx]
    rejected = [nodes[k] for k in range(m_n) if k not in chosen_idx and nodes[k].observed]
    return selected, rejected


def _subdivide_gap_perspective(
    left: _RailDivider,
    right: _RailDivider,
    n_cells: int,
    step_model: tuple[float, float] | None,
    fallback_step: float,
) -> list[_RailDivider]:
    if n_cells <= 1:
        return []
    weights = [
        _expected_step_at(
            left.u_front + ((k + 0.5) / n_cells) * (right.u_front - left.u_front),
            step_model,
            fallback_step,
        )
        for k in range(n_cells)
    ]
    total_w = sum(weights)
    if total_w <= 1e-9:
        return []
    inserted: list[_RailDivider] = []
    acc = 0.0
    for k in range(n_cells - 1):
        acc += weights[k] / total_w
        inserted.append(
            _RailDivider(
                u_front=left.u_front + acc * (right.u_front - left.u_front),
                v_back=left.v_back + acc * (right.v_back - left.v_back),
                observed=False,
                source_line_ids=(),
                score=0.35,
            )
        )
    return inserted


def _subdivide_gap_with_homography(
    left: _RailDivider,
    right: _RailDivider,
    n_cells: int,
    front_rail: Sequence[tuple[float, float]],
    front_cum: Sequence[float],
    front_total: float,
    back_rail: Sequence[tuple[float, float]],
    back_cum: Sequence[float],
    back_total: float,
    mapper: CoordinateMapper,
    camera_id: str,
) -> list[_RailDivider] | None:
    if n_cells <= 1:
        return None
    f0 = _point_at_param(front_rail, front_cum, front_total, left.u_front)
    f1 = _point_at_param(front_rail, front_cum, front_total, right.u_front)
    b0 = _point_at_param(back_rail, back_cum, back_total, left.v_back)
    b1 = _point_at_param(back_rail, back_cum, back_total, right.v_back)
    try:
        p_f0, p_f1 = mapper.image_to_plane([f0, f1], camera_id=camera_id)
        p_b0, p_b1 = mapper.image_to_plane([b0, b1], camera_id=camera_id)
    except Exception:
        return None

    uf_line = LineString(front_rail)
    vb_line = LineString(back_rail)
    inserted: list[_RailDivider] = []
    for k in range(1, n_cells):
        alpha = k / n_cells
        pf_k = (p_f0[0] + alpha * (p_f1[0] - p_f0[0]), p_f0[1] + alpha * (p_f1[1] - p_f0[1]))
        pb_k = (p_b0[0] + alpha * (p_b1[0] - p_b0[0]), p_b0[1] + alpha * (p_b1[1] - p_b0[1]))
        try:
            if_k, ib_k = mapper.plane_to_image([pf_k, pb_k], camera_id=camera_id)
        except Exception:
            return None
        uf = uf_line.project(Point(if_k), normalized=True)
        vb = vb_line.project(Point(ib_k), normalized=True)
        inserted.append(
            _RailDivider(
                u_front=max(left.u_front, min(right.u_front, float(uf))),
                v_back=max(left.v_back, min(right.v_back, float(vb))),
                observed=False,
                source_line_ids=(),
                score=0.45,
            )
        )
    return inserted


def propose_row_from_band(
    *,
    camera_id: str,
    resolution: tuple[int, int],
    front_rail_px: Sequence[tuple[float, float]],
    back_rail_px: Sequence[tuple[float, float]],
    line_result: LineDetectionResult | None = None,
    seed_spaces: Sequence[ParkingSpace] = (),
    existing_spaces: Sequence[ParkingSpace] = (),
    calibration: CameraCalibration | None = None,
    expected_count: int | None = None,
    id_prefix: str = "P",
    start_index: int = 1,
    min_divider_angle_from_rail_deg: float = 18.0,
    min_band_overlap_ratio: float = 0.22,
    dedup_iou_thresh: float = 0.55,
    validator_cfg: GeometryValidatorConfig | None = None,
    filter_cfg: LineFilterConfig | None = None,
) -> RowGenerationResult:
    """Propone plazas en una banda combinando fotometría, punto de fuga, anclaje suave y DP 1D."""
    f_pts = tuple((float(x), float(y)) for x, y in front_rail_px)
    b_pts = tuple((float(x), float(y)) for x, y in back_rail_px)
    if len(f_pts) < 2 or len(b_pts) < 2:
        return RowGenerationResult(
            proposals=(),
            requires_user_intervention=True,
            intervention_reason="Se requieren al menos 2 puntos en cada riel (frontal y trasero).",
            detected_divider_count=0,
            inferred_divider_count=0,
            front_rail_px=f_pts,
            back_rail_px=b_pts,
        )

    f_cum, f_total = _polyline_lengths(f_pts)
    b_cum, b_total = _polyline_lengths(b_pts)
    if f_total < 20.0 or b_total < 20.0:
        return RowGenerationResult(
            proposals=(),
            requires_user_intervention=True,
            intervention_reason="La longitud de los rieles de la banda es demasiado corta.",
            detected_divider_count=0,
            inferred_divider_count=0,
            front_rail_px=f_pts,
            back_rail_px=b_pts,
        )

    band_ring = [*f_pts, *reversed(b_pts)]
    band_poly = Polygon(band_ring)
    if not band_poly.is_valid or band_poly.area < 50.0:
        b_pts = tuple(reversed(b_pts))
        b_cum, b_total = _polyline_lengths(b_pts)
        band_ring = [*f_pts, *reversed(b_pts)]
        band_poly = Polygon(band_ring)
        if not band_poly.is_valid or band_poly.area < 50.0:
            return RowGenerationResult(
                proposals=(),
                requires_user_intervention=True,
                intervention_reason="Los rieles frontal y trasero se cruzan o forman una banda degenerada.",
                detected_divider_count=0,
                inferred_divider_count=0,
                front_rail_px=f_pts,
                back_rail_px=b_pts,
            )

    fcfg = filter_cfg if filter_cfg is not None else LineFilterConfig()
    rail_angle = math.degrees(
        math.atan2(f_pts[-1][1] - f_pts[0][1], f_pts[-1][0] - f_pts[0][0])
    ) % 180.0
    front_ls = LineString(f_pts)
    back_ls = LineString(b_pts)
    buffered_band = band_poly.buffer(2.5)

    rejected_dividers: list[RejectedLineSegment] = []
    # Recolectar candidatos transversales antes de estimar el punto de fuga específico de la fila.
    pre_cands: list[tuple[float, float, tuple[float, float], tuple[float, float], float, float, float, float, DetectedLineSegment | None, bool]] = []

    if line_result is not None:
        from app.geometry.line_filtering import PhotometricProfileKind as _PPK

        for seg in line_result.segments:
            if seg.profile_kind in (_PPK.DARK_CRACK_OR_JOINT, _PPK.ASYMMETRIC_STEP_EDGE):
                continue
            if _angular_diff_deg(seg.angle_deg, rail_angle) < min_divider_angle_from_rail_deg:
                continue
            if seg.length_px < 12.0:
                continue
            seg_line = LineString([seg.p1_px, seg.p2_px])
            clipped = seg_line.intersection(buffered_band)
            if clipped.is_empty:
                continue
            if_res = _intersect_infinite_line_with_polyline(seg.p1_px, seg.p2_px, f_pts, f_cum, f_total)
            ib_res = _intersect_infinite_line_with_polyline(seg.p1_px, seg.p2_px, b_pts, b_cum, b_total)
            if if_res is None or ib_res is None:
                continue
            u_f, pt_f = if_res
            v_b, pt_b = ib_res
            local_depth = max(8.0, math.hypot(pt_f[0] - pt_b[0], pt_f[1] - pt_b[1]))
            p1_pt, p2_pt = Point(seg.p1_px), Point(seg.p2_px)
            d_front = min(front_ls.distance(p1_pt), front_ls.distance(p2_pt))
            d_back = min(back_ls.distance(p1_pt), back_ls.distance(p2_pt))
            d_norm = min(d_front, d_back) / local_depth
            # Evitar extrapolar micro-fragmentos de carrocerías/sombras como rectas infinitas.
            is_anchored_paint_stub = (
                seg.profile_kind == _PPK.PAINT_RIDGE
                and d_norm <= 0.18
                and clipped.length >= max(12.0, local_depth * 0.24)
            )
            if not is_anchored_paint_stub and clipped.length < max(14.0, local_depth * max(0.32, min_band_overlap_ratio)):
                continue
            # Evitar que juntas largas externas de acera/edificios que solo rozan un riel corten la fila.
            if clipped.length < min(seg.length_px * 0.30, local_depth * 0.45):
                continue
            if abs(u_f - v_b) > 0.55:
                continue

            span_sc = min(1.0, float(clipped.length / max(1.0, 0.72 * local_depth)))
            # Anclaje suave (NO obligatorio): un divisor central fuerte puede seguir compitiendo en DP.
            anchor_sc = math.exp(-((d_norm / 0.25) ** 2))
            if max(d_front, d_back) / local_depth <= 0.22:
                anchor_sc = min(1.0, anchor_sc + 0.15)
            pre_cands.append((u_f, v_b, pt_f, pt_b, seg.photometric_score, span_sc, anchor_sc, seg.continuity_score, seg, False))

    seed_widths_u: list[float] = []
    for sp in seed_spaces:
        s_pts = sp.to_pixel_polygon(resolution)
        if len(s_pts) < 3 or not Polygon(s_pts).is_valid:
            continue
        edges = [(s_pts[i], s_pts[(i + 1) % len(s_pts)]) for i in range(len(s_pts))]
        seed_us: list[float] = []
        for ep1, ep2 in edges:
            if math.hypot(ep2[0] - ep1[0], ep2[1] - ep1[1]) < 8.0:
                continue
            e_ang = math.degrees(math.atan2(ep2[1] - ep1[1], ep2[0] - ep1[0])) % 180.0
            if _angular_diff_deg(e_ang, rail_angle) < min_divider_angle_from_rail_deg:
                continue
            if_res = _intersect_infinite_line_with_polyline(ep1, ep2, f_pts, f_cum, f_total)
            ib_res = _intersect_infinite_line_with_polyline(ep1, ep2, b_pts, b_cum, b_total)
            if if_res is not None and ib_res is not None:
                seed_us.append(if_res[0])
                pre_cands.append((if_res[0], ib_res[0], if_res[1], ib_res[1], 0.90, 1.0, 1.0, 1.0, None, True))
        if len(seed_us) >= 2:
            w = max(seed_us) - min(seed_us)
            if 0.03 <= w <= 0.65:
                seed_widths_u.append(w)

    # Estimar punto de fuga específico de los divisores de esta fila (P^2).
    row_vp_px: tuple[float, float] | None = None
    vp_scores_local: list[float] = [0.65] * len(pre_cands)
    if len(pre_cands) >= 3:
        raw_for_vp = [(c[2][0], c[2][1], c[3][0], c[3][1], 1.0, "row") for c in pre_cands]
        w_for_vp = [
            max(1.0, math.hypot(c[2][0] - c[3][0], c[2][1] - c[3][1]))
            * (0.4 + 0.6 * c[4])
            * (1.6 if c[9] else 1.0)
            for c in pre_cands
        ]
        fams, assigns = extract_perspective_line_families(raw_for_vp, w_for_vp, fcfg, seed=42)
        if fams:
            row_vp_px = fams[0].vanishing_point_px
            vp_scores_local = [float(a[1]) for a in assigns]

    raw_dividers: list[_RailDivider] = []
    for idx, c in enumerate(pre_cands):
        u_f, v_b, pt_f, pt_b, ph_sc, sp_sc, an_sc, co_sc, seg_ref, is_seed = c
        vp_sc = 1.0 if is_seed else vp_scores_local[idx]
        combined = (
            1.0
            if is_seed
            else (0.24 * ph_sc + 0.24 * sp_sc + 0.20 * an_sc + 0.22 * vp_sc + 0.10 * co_sc)
        )
        # Solo descartar de entrada cuando fallan simultáneamente casi todas las señales.
        if (not is_seed) and combined < 0.24 and seg_ref is not None:
            rejected_dividers.append(
                RejectedLineSegment(
                    p1_px=seg_ref.p1_px,
                    p2_px=seg_ref.p2_px,
                    length_px=seg_ref.length_px,
                    angle_deg=seg_ref.angle_deg,
                    reason=LineRejectionReason.CONTEXTUAL_ROW_REJECTION,
                    detail=f"Evidencia multi-señal insuficiente ({combined:.2f}).",
                    measured_snr=combined,
                )
            )
            continue
        raw_dividers.append(
            _RailDivider(
                u_front=u_f,
                v_back=v_b,
                observed=True,
                source_line_ids=(seg_ref.segment_id,) if seg_ref is not None else (),
                score=float(combined),
                is_seed=is_seed,
                pt_front=pt_f,
                pt_back=pt_b,
                photo_score=ph_sc,
                span_score=sp_sc,
                anchor_score=an_sc,
                vp_score=vp_sc,
                continuity_score=co_sc,
                raw_seg=seg_ref,
            )
        )

    dividers = _merge_close_dividers(raw_dividers, min_gap_param=0.036)
    detected_count = sum(1 for d in dividers if d.observed)

    # Abstención honesta cuando no hay evidencia estructural suficiente.
    if len(dividers) < 2 and not expected_count:
        return RowGenerationResult(
            proposals=(),
            requires_user_intervention=True,
            intervention_reason=(
                "Evidencia visual insuficiente de líneas divisorias en la banda. "
                "Indica el número esperado de plazas o selecciona una plaza semilla."
            ),
            detected_divider_count=detected_count,
            inferred_divider_count=0,
            front_rail_px=f_pts,
            back_rail_px=b_pts,
            rejected_dividers=tuple(rejected_dividers),
            row_vanishing_point_px=row_vp_px,
        )

    mapper: CoordinateMapper | None = None
    use_homography = False
    if calibration is not None and is_region_projection_reliable(calibration, band_ring, resolution):
        try:
            mapper = CoordinateMapper()
            mapper.register_calibration(calibration)
            use_homography = True
        except Exception:
            mapper = None
            use_homography = False

    inferred_count = 0
    generation_method = "detected_dividers_dp"

    if expected_count is not None and expected_count >= 1 and len(dividers) < 2:
        generation_method = "manual_count_perspective"
        left_end = _RailDivider(0.0, 0.0, observed=False, source_line_ids=(), score=0.35)
        right_end = _RailDivider(1.0, 1.0, observed=False, source_line_ids=(), score=0.35)
        mid_divs = (
            _subdivide_gap_with_homography(
                left_end, right_end, expected_count,
                f_pts, f_cum, f_total, b_pts, b_cum, b_total, mapper, camera_id,
            )
            if use_homography and mapper is not None
            else None
        )
        if mid_divs is None:
            mid_divs = _subdivide_gap_perspective(
                left_end, right_end, expected_count, None, 1.0 / expected_count
            )
        dividers = [left_end, *mid_divs, right_end]
        inferred_count = len(dividers)
    else:
        fallback_step = _estimate_robust_fundamental_step(
            dividers, f_pts, f_cum, f_total, b_pts, b_cum, b_total, seed_widths_u, expected_count
        )
        step_model = _fit_linear_step_model(
            [d for d in dividers if d.score >= 0.62] or dividers,
            ref_step=fallback_step,
        )

        # Selección global mediante Programación Dinámica 1D.
        dividers, dp_rejected = _select_dividers_dp(dividers, step_model, fallback_step)
        for rd in dp_rejected:
            if rd.raw_seg is not None:
                rejected_dividers.append(
                    RejectedLineSegment(
                        p1_px=rd.raw_seg.p1_px,
                        p2_px=rd.raw_seg.p2_px,
                        length_px=rd.raw_seg.length_px,
                        angle_deg=rd.raw_seg.angle_deg,
                        reason=LineRejectionReason.CONTEXTUAL_ROW_REJECTION,
                        detail=f"Descartado por DP 1D (subdivisión interna incompatible con paso/proporción; E={rd.score:.2f}).",
                        measured_snr=rd.score,
                    )
                )

        # Rellenar brechas grandes donde vehículos ocultan divisores intermedios.
        filled: list[_RailDivider] = [dividers[0]]
        for i in range(len(dividers) - 1):
            d_left, d_right = dividers[i], dividers[i + 1]
            du = d_right.u_front - d_left.u_front
            local_step = _expected_step_at(0.5 * (d_left.u_front + d_right.u_front), step_model, fallback_step)
            n_est = max(1, int(round(du / max(1e-6, local_step))))
            if 2 <= n_est <= 8 and du >= local_step * 1.70:
                sub = (
                    _subdivide_gap_with_homography(
                        d_left, d_right, n_est,
                        f_pts, f_cum, f_total, b_pts, b_cum, b_total, mapper, camera_id,
                    )
                    if use_homography and mapper is not None
                    else None
                )
                if sub is None:
                    sub = _subdivide_gap_perspective(d_left, d_right, n_est, step_model, local_step)
                filled.extend(sub)
                inferred_count += len(sub)
                generation_method = "hybrid_dp_and_perspective_fill"
            filled.append(d_right)
        dividers = filled

    # Orden monótono sin cruces.
    dividers.sort(key=lambda d: d.u_front)
    clean_divs: list[_RailDivider] = []
    for dv in dividers:
        if not clean_divs or (dv.u_front > clean_divs[-1].u_front + 0.015 and dv.v_back > clean_divs[-1].v_back + 0.015):
            clean_divs.append(dv)

    accepted_dividers_px = tuple(
        (
            _point_at_param(f_pts, f_cum, f_total, d.u_front),
            _point_at_param(b_pts, b_cum, b_total, d.v_back),
        )
        for d in clean_divs
    )

    existing_ids = {s.space_id for s in existing_spaces}
    existing_polys_px = [s.to_pixel_polygon(resolution) for s in existing_spaces]
    proposals: list[SpaceProposal] = []
    next_idx = start_index

    for i in range(len(clean_divs) - 1):
        d1, d2 = clean_divs[i], clean_divs[i + 1]
        f_sub = _sub_polyline(f_pts, f_cum, f_total, d1.u_front, d2.u_front)
        b_sub = _sub_polyline(b_pts, b_cum, b_total, d1.v_back, d2.v_back)
        ring = [*f_sub, *reversed(b_sub)]
        if len(ring) < 3:
            continue
        poly = Polygon(ring)
        if not poly.is_valid or poly.area < 40.0:
            continue
        if any(_polygon_iou(ring, ep) >= dedup_iou_thresh for ep in existing_polys_px):
            continue

        while f"{id_prefix}{next_idx:02d}" in existing_ids:
            next_idx += 1
        sp_id = f"{id_prefix}{next_idx:02d}"
        existing_ids.add(sp_id)
        next_idx += 1

        both_obs = d1.observed and d2.observed
        origin = SpaceOrigin.OBSERVED if both_obs else SpaceOrigin.RECONSTRUCTED
        div_mean = 0.5 * (d1.score + d2.score)
        photo_mean = 0.5 * (d1.photo_score + d2.photo_score)
        anchor_mean = 0.5 * (d1.anchor_score + d2.anchor_score)
        vp_mean = 0.5 * (d1.vp_score + d2.vp_score)

        raw_conf = (
            0.55 * div_mean + 0.20 * photo_mean + 0.15 * vp_mean + 0.10 * anchor_mean
            if both_obs
            else min(0.68, 0.36 + 0.32 * div_mean)
        )
        conf = max(0.0, min(1.0, float(raw_conf)))
        norm_pts = tuple((max(0.0, min(1.0, x)), max(0.0, min(1.0, y))) for x, y in pixels_to_normalized(ring, resolution))

        notes = (
            "Propuesta DP M3 (2 divisores observados)"
            if both_obs
            else "Propuesta DP M3 (divisor reconstruido por perspectiva/oclusión)"
        )
        space = ParkingSpace(
            space_id=sp_id,
            camera_id=camera_id,
            polygon_normalized=norm_pts,
            reference_resolution=resolution,
            enabled=True,
            origin=origin,
            notes=notes,
        )
        v_rep = validate_geometry_detailed(
            CameraGeometryConfig(camera_id=camera_id, reference_resolution=resolution, spaces=[space]),
            validator_cfg or GeometryValidatorConfig(),
        )

        # Techo de seguridad geométrica: una geometría inválida NUNCA recibe HIGH.
        if v_rep.overall_status == ValidationSeverity.ERROR:
            status = ProposalStatus.INVALID
            conf = min(conf, 0.20)
            tier = ConfidenceTier.LOW
            explanation = "Geometría inválida (error topológico); confianza limitada."
        else:
            status = ProposalStatus.PROPOSED
            tier = _proposal_tier(conf)
            explanation = (
                f"Heurístico {tier.value.upper()} ({conf:.2f}): "
                f"div={div_mean:.2f}, photo={photo_mean:.2f}, vp={vp_mean:.2f}, anclaje={anchor_mean:.2f}."
            )

        breakdown = (
            ("divider_score", round(div_mean, 3)),
            ("photometric", round(photo_mean, 3)),
            ("vanishing_point", round(vp_mean, 3)),
            ("rail_anchor", round(anchor_mean, 3)),
        )
        used_lines = tuple(sorted(set(d1.source_line_ids) | set(d2.source_line_ids)))
        proposals.append(
            SpaceProposal(
                space=space,
                status=status,
                confidence=conf,
                generation_method=generation_method,
                used_detected_lines=used_lines,
                validation_severity=v_rep.overall_status,
                notes_es=notes,
                confidence_tier=tier,
                confidence_breakdown=breakdown,
                confidence_explanation_es=explanation,
            )
        )

    return RowGenerationResult(
        proposals=tuple(proposals),
        requires_user_intervention=len(proposals) == 0,
        intervention_reason=(
            None
            if proposals
            else "No se obtuvieron propuestas nuevas fuera de los espacios existentes."
        ),
        detected_divider_count=detected_count,
        inferred_divider_count=inferred_count,
        front_rail_px=f_pts,
        back_rail_px=b_pts,
        accepted_dividers_px=accepted_dividers_px,
        rejected_dividers=tuple(rejected_dividers),
        row_vanishing_point_px=row_vp_px,
    )


def propose_neighbors_from_seeds(
    *,
    seed_spaces: Sequence[ParkingSpace],
    count: int = 1,
    direction: str = "forward",
    existing_spaces: Sequence[ParkingSpace] = (),
    id_prefix: str = "P",
    start_index: int = 1,
) -> RowGenerationResult:
    """Propaga ``count`` plazas vecinas a partir de 1 o 2 semillas sin modificarlas."""
    if not seed_spaces or count < 1:
        return RowGenerationResult(
            proposals=(),
            requires_user_intervention=True,
            intervention_reason="Selecciona al menos 1 espacio semilla válido para propagar vecinos.",
            detected_divider_count=0,
            inferred_divider_count=0,
            front_rail_px=(),
            back_rail_px=(),
        )

    ref_seed = seed_spaces[-1]
    res = ref_seed.reference_resolution
    pts = ref_seed.to_pixel_polygon(res)
    if len(pts) < 4:
        return RowGenerationResult(
            proposals=(),
            requires_user_intervention=True,
            intervention_reason="La semilla debe tener al menos 4 vértices para estimar el paso.",
            detected_divider_count=0,
            inferred_divider_count=0,
            front_rail_px=(),
            back_rail_px=(),
        )

    sign = 1.0 if direction == "forward" else -1.0
    if len(pts) == 4:
        p0, p1, p2, p3 = pts[0], pts[1], pts[2], pts[3]
    else:
        poly_s = Polygon(pts)
        mrr = list(poly_s.minimum_rotated_rectangle.exterior.coords)[:-1]
        if len(mrr) != 4:
            return RowGenerationResult(
                proposals=(),
                requires_user_intervention=True,
                intervention_reason="No se pudo estimar un cuadrilátero guía de la semilla.",
                detected_divider_count=0,
                inferred_divider_count=0,
                front_rail_px=(),
                back_rail_px=(),
            )
        top_two = sorted(sorted(mrr, key=lambda p: p[1])[:2], key=lambda p: p[0])
        bot_two = sorted(sorted(mrr, key=lambda p: p[1])[2:], key=lambda p: p[0])
        p0, p1, p2, p3 = top_two[0], top_two[1], bot_two[1], bot_two[0]

    dx_top, dy_top = (p1[0] - p0[0]) * sign, (p1[1] - p0[1]) * sign
    dx_bot, dy_bot = (p2[0] - p3[0]) * sign, (p2[1] - p3[1]) * sign

    scale_ratio = 1.0
    if len(seed_spaces) >= 2:
        prev_pts = seed_spaces[-2].to_pixel_polygon(res)
        if len(prev_pts) >= 4:
            prev_w = math.hypot(prev_pts[1][0] - prev_pts[0][0], prev_pts[1][1] - prev_pts[0][1])
            curr_w = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if prev_w > 5.0 and curr_w > 5.0:
                ratio = curr_w / prev_w
                if 0.65 <= ratio <= 1.5:
                    scale_ratio = ratio if sign > 0 else (1.0 / ratio)

    existing_ids = {s.space_id for s in [*existing_spaces, *seed_spaces]}
    proposals: list[SpaceProposal] = []
    next_idx = start_index
    cur = [p0, p1, p2, p3]
    step_t = (dx_top, dy_top)
    step_b = (dx_bot, dy_bot)

    for k in range(count):
        new_poly = (
            [cur[1], (cur[1][0] + step_t[0], cur[1][1] + step_t[1]), (cur[2][0] + step_b[0], cur[2][1] + step_b[1]), cur[2]]
            if sign > 0
            else [(cur[0][0] + step_t[0], cur[0][1] + step_t[1]), cur[0], cur[3], (cur[3][0] + step_b[0], cur[3][1] + step_b[1])]
        )
        cur = new_poly
        step_t = (step_t[0] * scale_ratio, step_t[1] * scale_ratio)
        step_b = (step_b[0] * scale_ratio, step_b[1] * scale_ratio)
        if any(not (-5.0 <= x <= res[0] + 5.0 and -5.0 <= y <= res[1] + 5.0) for x, y in new_poly):
            continue

        norm_pts = tuple((max(0.0, min(1.0, x / res[0])), max(0.0, min(1.0, y / res[1]))) for x, y in new_poly)
        while f"{id_prefix}{next_idx:02d}" in existing_ids:
            next_idx += 1
        sp_id = f"{id_prefix}{next_idx:02d}"
        existing_ids.add(sp_id)
        next_idx += 1

        conf = 0.62 if len(seed_spaces) >= 2 else 0.50
        tier = _proposal_tier(conf)
        space = ParkingSpace(
            space_id=sp_id,
            camera_id=ref_seed.camera_id,
            polygon_normalized=norm_pts,
            reference_resolution=res,
            enabled=True,
            origin=SpaceOrigin.RECONSTRUCTED,
            notes=f"Propagado desde semilla {ref_seed.space_id} (paso #{k + 1}, escala={scale_ratio:.2f}).",
        )
        proposals.append(
            SpaceProposal(
                space=space,
                status=ProposalStatus.PROPOSED,
                confidence=conf,
                generation_method="seed_neighbor_propagation",
                used_detected_lines=(),
                validation_severity=ValidationSeverity.VALID,
                notes_es=space.notes,
                confidence_tier=tier,
                confidence_breakdown=(("seed_consistency", conf),),
                confidence_explanation_es=f"Heurístico {tier.value.upper()} ({conf:.2f}): propagado desde {ref_seed.space_id}.",
            )
        )

    return RowGenerationResult(
        proposals=tuple(proposals),
        requires_user_intervention=len(proposals) == 0,
        intervention_reason=None if proposals else "Los vecinos propuestos quedarían fuera de la imagen.",
        detected_divider_count=0,
        inferred_divider_count=len(proposals),
        front_rail_px=(p0, p1),
        back_rail_px=(p3, p2),
    )
