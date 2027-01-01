"""Snapping inteligente dependiente del zoom con guarda antideformación (M4).

Nunca modifica polígonos vecinos. Rechaza candidatos que provocarían
autointersecciones o microaristas en el polígono en edición.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math

from shapely.geometry import Polygon

from app.geometry.line_detector import DetectedLineSegment, LineStructureRole


class SnapTargetKind(str, Enum):
    """Tipo de objetivo geométrico al que se acopla el cursor."""

    NONE = "none"
    NEIGHBOR_VERTEX = "neighbor_vertex"
    LINE_INTERSECTION = "line_intersection"
    PROJECTED_NEIGHBOR = "projected_neighbor"
    ROW_RAIL = "row_rail"
    LINE_SEGMENT = "line_segment"


@dataclass(frozen=True)
class SnapConfig:
    """Configuración del snapping dependiente del nivel de zoom."""

    enabled: bool = True
    tolerance_screen_px: float = 12.0
    min_resulting_edge_px: float = 5.0
    snap_to_vertices: bool = True
    snap_to_intersections: bool = True
    snap_to_row_rails: bool = True
    snap_to_projected_neighbors: bool = True
    snap_to_segments: bool = True

    def effective_tolerance_img_px(self, zoom_scale: float) -> float:
        return self.tolerance_screen_px / max(0.1, float(zoom_scale))


@dataclass(frozen=True)
class SnapResult:
    """Resultado de evaluar snapping para una posición de cursor en imagen."""

    point_px: tuple[float, float]
    raw_point_px: tuple[float, float]
    snapped: bool
    target_kind: SnapTargetKind
    distance_img_px: float
    distance_screen_px: float
    guide_segment_px: tuple[tuple[float, float], tuple[float, float]] | None = None
    rejected_reason: str | None = None


def _project_point_to_segment(
    pt: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> tuple[tuple[float, float], float]:
    px, py = pt
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    len_sq = dx * dx + dy * dy
    if len_sq < 1e-9:
        return p1, math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len_sq))
    cx, cy = x1 + t * dx, y1 + t * dy
    return (cx, cy), math.hypot(px - cx, py - cy)


def _check_anti_deformation(
    candidate_px: tuple[float, float],
    active_polygon_px: Sequence[tuple[float, float]] | None,
    editing_vertex_index: int | None,
    min_edge_px: float,
) -> str | None:
    """Valida que aceptar ``candidate_px`` no genere microaristas ni autointersecciones."""
    if not active_polygon_px:
        return None

    pts = list(active_polygon_px)
    if editing_vertex_index is not None and 0 <= editing_vertex_index < len(pts):
        pts[editing_vertex_index] = candidate_px
        n = len(pts)
        prev_pt = pts[(editing_vertex_index - 1) % n]
        next_pt = pts[(editing_vertex_index + 1) % n]
        if (
            math.hypot(candidate_px[0] - prev_pt[0], candidate_px[1] - prev_pt[1]) < min_edge_px
            or math.hypot(candidate_px[0] - next_pt[0], candidate_px[1] - next_pt[1]) < min_edge_px
        ):
            return "micro_edge_prevented"
        if n >= 3:
            poly = Polygon(pts)
            if not poly.is_valid or poly.area < 1.0:
                return "self_intersection_prevented"
    else:
        # Añadiendo un vértice nuevo al polígono en dibujo.
        last_pt = pts[-1]
        if math.hypot(candidate_px[0] - last_pt[0], candidate_px[1] - last_pt[1]) < min_edge_px:
            return "micro_edge_prevented"
        if len(pts) >= 2:
            sim = [*pts, candidate_px]
            poly = Polygon(sim)
            if not poly.is_valid:
                return "self_intersection_prevented"
    return None


def compute_snap_point(
    cursor_img_px: tuple[float, float],
    zoom_scale: float = 1.0,
    config: SnapConfig | None = None,
    *,
    neighbor_polygons_px: Sequence[Sequence[tuple[float, float]]] = (),
    detected_segments: Sequence[DetectedLineSegment] = (),
    intersections_px: Sequence[tuple[float, float]] = (),
    reference_lines_px: Sequence[tuple[tuple[float, float], tuple[float, float]]] = (),
    active_polygon_px: Sequence[tuple[float, float]] | None = None,
    editing_vertex_index: int | None = None,
) -> SnapResult:
    """Calcula el mejor punto de snapping respetando zoom y evitando deformaciones."""
    cfg = config if config is not None else SnapConfig()
    cx, cy = float(cursor_img_px[0]), float(cursor_img_px[1])
    raw = (cx, cy)
    if not cfg.enabled:
        return SnapResult(
            point_px=raw,
            raw_point_px=raw,
            snapped=False,
            target_kind=SnapTargetKind.NONE,
            distance_img_px=0.0,
            distance_screen_px=0.0,
        )

    tol_img = cfg.effective_tolerance_img_px(zoom_scale)
    # Prioridad (menor es mejor) para favorecer puntos exactos sobre proyecciones a líneas.
    candidates: list[
        tuple[int, float, tuple[float, float], SnapTargetKind, tuple[tuple[float, float], tuple[float, float]] | None]
    ] = []

    if cfg.snap_to_vertices:
        for poly in neighbor_polygons_px:
            for vx, vy in poly:
                d = math.hypot(cx - vx, cy - vy)
                if d <= tol_img:
                    candidates.append(
                        (0, d, (float(vx), float(vy)), SnapTargetKind.NEIGHBOR_VERTEX, None)
                    )

    if cfg.snap_to_intersections:
        for ix, iy in intersections_px:
            d = math.hypot(cx - ix, cy - iy)
            if d <= tol_img:
                candidates.append(
                    (1, d, (float(ix), float(iy)), SnapTargetKind.LINE_INTERSECTION, None)
                )

    if cfg.snap_to_projected_neighbors:
        for poly in neighbor_polygons_px:
            n = len(poly)
            for i in range(n):
                p1, p2 = poly[i], poly[(i + 1) % n]
                proj, d = _project_point_to_segment(raw, p1, p2)
                if d <= tol_img:
                    candidates.append(
                        (2, d, proj, SnapTargetKind.PROJECTED_NEIGHBOR, (p1, p2))
                    )

    for p1, p2 in reference_lines_px:
        proj, d = _project_point_to_segment(raw, p1, p2)
        if d <= tol_img:
            candidates.append((2, d, proj, SnapTargetKind.ROW_RAIL, (p1, p2)))

    for seg in detected_segments:
        is_rail = seg.role == LineStructureRole.ROW_RAIL_CANDIDATE
        if is_rail and not cfg.snap_to_row_rails:
            continue
        if not is_rail and not cfg.snap_to_segments:
            continue
        proj, d = _project_point_to_segment(raw, seg.p1_px, seg.p2_px)
        if d <= tol_img:
            prio = 2 if is_rail else 3
            kind = SnapTargetKind.ROW_RAIL if is_rail else SnapTargetKind.LINE_SEGMENT
            candidates.append((prio, d, proj, kind, (seg.p1_px, seg.p2_px)))

    if not candidates:
        return SnapResult(
            point_px=raw,
            raw_point_px=raw,
            snapped=False,
            target_kind=SnapTargetKind.NONE,
            distance_img_px=0.0,
            distance_screen_px=0.0,
        )

    candidates.sort(key=lambda item: (item[0], item[1]))
    first_rejected: str | None = None
    for _prio, dist_img, pt, kind, guide in candidates:
        reason = _check_anti_deformation(
            pt, active_polygon_px, editing_vertex_index, cfg.min_resulting_edge_px
        )
        if reason is not None:
            if first_rejected is None:
                first_rejected = reason
            continue
        return SnapResult(
            point_px=pt,
            raw_point_px=raw,
            snapped=True,
            target_kind=kind,
            distance_img_px=dist_img,
            distance_screen_px=dist_img * max(0.1, float(zoom_scale)),
            guide_segment_px=guide,
            rejected_reason=None,
        )

    return SnapResult(
        point_px=raw,
        raw_point_px=raw,
        snapped=False,
        target_kind=SnapTargetKind.NONE,
        distance_img_px=0.0,
        distance_screen_px=0.0,
        rejected_reason=first_rejected,
    )


@dataclass(frozen=True)
class EdgeSnapResult:
    """Resultado de alinear una arista completa a un segmento detectado compatible."""

    p1_px: tuple[float, float]
    p2_px: tuple[float, float]
    raw_p1_px: tuple[float, float]
    raw_p2_px: tuple[float, float]
    snapped: bool
    matched_segment_id: int | None
    guide_segment_px: tuple[tuple[float, float], tuple[float, float]] | None
    angle_diff_deg: float
    mean_perp_dist_px: float


def compute_edge_snap(
    p1_px: tuple[float, float],
    p2_px: tuple[float, float],
    detected_segments: Sequence[DetectedLineSegment],
    *,
    zoom_scale: float = 1.0,
    config: SnapConfig | None = None,
    max_angle_diff_deg: float = 12.0,
) -> EdgeSnapResult:
    """Alinea una arista ``(p1, p2)`` a la línea detectada más cercana y colineal."""
    cfg = config if config is not None else SnapConfig()
    raw1 = (float(p1_px[0]), float(p1_px[1]))
    raw2 = (float(p2_px[0]), float(p2_px[1]))
    edge_dx = raw2[0] - raw1[0]
    edge_dy = raw2[1] - raw1[1]
    edge_len = math.hypot(edge_dx, edge_dy)

    if not cfg.enabled or edge_len < 1e-3 or not detected_segments:
        return EdgeSnapResult(
            p1_px=raw1,
            p2_px=raw2,
            raw_p1_px=raw1,
            raw_p2_px=raw2,
            snapped=False,
            matched_segment_id=None,
            guide_segment_px=None,
            angle_diff_deg=0.0,
            mean_perp_dist_px=0.0,
        )

    tol_img = cfg.effective_tolerance_img_px(zoom_scale) * 1.15
    edge_ang = math.degrees(math.atan2(edge_dy, edge_dx)) % 180.0
    mid_edge = (0.5 * (raw1[0] + raw2[0]), 0.5 * (raw1[1] + raw2[1]))

    best: tuple[float, DetectedLineSegment, float, tuple[float, float], tuple[float, float]] | None = None
    for seg in detected_segments:
        ang_d = abs(seg.angle_deg - edge_ang) % 180.0
        ang_d = min(ang_d, 180.0 - ang_d)
        if ang_d > max_angle_diff_deg:
            continue
        sx1, sy1 = seg.p1_px
        sx2, sy2 = seg.p2_px
        sdx, sdy = sx2 - sx1, sy2 - sy1
        slen = math.hypot(sdx, sdy)
        if slen < 1e-3:
            continue
        nx, ny = -sdy / slen, sdx / slen
        d1 = (raw1[0] - sx1) * nx + (raw1[1] - sy1) * ny
        d2 = (raw2[0] - sx1) * nx + (raw2[1] - sy1) * ny
        mean_d = 0.5 * (abs(d1) + abs(d2))
        if mean_d > tol_img:
            continue
        _, d_mid = _project_point_to_segment(mid_edge, seg.p1_px, seg.p2_px)
        if d_mid > max(tol_img * 2.0, 0.55 * edge_len):
            continue
        np1 = (raw1[0] - d1 * nx, raw1[1] - d1 * ny)
        np2 = (raw2[0] - d2 * nx, raw2[1] - d2 * ny)
        score = mean_d + 0.35 * ang_d
        if best is None or score < best[0]:
            best = (score, seg, ang_d, np1, np2)

    if best is None:
        return EdgeSnapResult(
            p1_px=raw1,
            p2_px=raw2,
            raw_p1_px=raw1,
            raw_p2_px=raw2,
            snapped=False,
            matched_segment_id=None,
            guide_segment_px=None,
            angle_diff_deg=0.0,
            mean_perp_dist_px=0.0,
        )

    _, seg, ang_d, np1, np2 = best
    mean_d = 0.5 * (
        math.hypot(np1[0] - raw1[0], np1[1] - raw1[1])
        + math.hypot(np2[0] - raw2[0], np2[1] - raw2[1])
    )
    return EdgeSnapResult(
        p1_px=np1,
        p2_px=np2,
        raw_p1_px=raw1,
        raw_p2_px=raw2,
        snapped=True,
        matched_segment_id=seg.segment_id,
        guide_segment_px=(seg.p1_px, seg.p2_px),
        angle_diff_deg=ang_d,
        mean_perp_dist_px=mean_d,
    )
