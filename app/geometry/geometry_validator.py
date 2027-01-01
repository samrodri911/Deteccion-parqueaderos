"""Validador geométrico configurable y consciente de resolución/perspectiva (M5).

Inspecciona polígonos, filas y zonas ``DRIVING_LANE`` sin modificar jamás
las geometrías originales. Clasifica cada espacio y el conjunto global en
``ERROR``, ``WARNING``, ``INFO`` o ``VALID``.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from statistics import median

from shapely.geometry import Polygon

from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.parking_space import (
    ParkingSpace,
    ValidationSeverity,
    ZoneType,
)

_SEVERITY_RANK: dict[ValidationSeverity, int] = {
    ValidationSeverity.VALID: 0,
    ValidationSeverity.INFO: 1,
    ValidationSeverity.WARNING: 2,
    ValidationSeverity.ERROR: 3,
}


@dataclass(frozen=True)
class GeometryValidatorConfig:
    """Umbrales configurables y adaptativos a resolución/perspectiva."""

    duplicate_vertex_px: float = 2.5
    exact_duplicate_vertex_px: float = 0.25
    min_edge_ratio_of_short_side: float = 0.008
    min_edge_floor_px: float = 4.0
    min_edge_cap_px: float = 10.0
    min_area_ratio_of_frame: float = 0.00012
    min_area_floor_px2: float = 45.0
    warn_effective_area_px2: float = 900.0
    neighbor_band_y_ratio: float = 0.14
    neighbor_area_ratio_bounds: tuple[float, float] = (0.35, 2.75)
    neighbor_aspect_ratio_max: float = 6.5
    info_overlap_pct: float = 1.0
    warning_overlap_pct: float = 3.5
    error_overlap_pct: float = 25.0
    row_gap_ratio_bounds: tuple[float, float] = (0.20, 0.85)
    warning_driving_lane_overlap_pct: float = 8.0
    error_driving_lane_overlap_pct: float = 30.0
    out_of_bounds_tolerance_norm: float = 0.002

    def effective_min_edge_px(self, resolution: tuple[int, int]) -> float:
        short_side = float(min(resolution[0], resolution[1]))
        scaled = short_side * self.min_edge_ratio_of_short_side
        return max(self.min_edge_floor_px, min(self.min_edge_cap_px, scaled))

    def effective_min_area_px2(self, resolution: tuple[int, int]) -> float:
        frame_area = float(resolution[0] * resolution[1])
        return max(self.min_area_floor_px2, frame_area * self.min_area_ratio_of_frame)


@dataclass(frozen=True)
class DetailedValidationIssue:
    """Hallazgo geométrico trazable con valor medido y umbral aplicado."""

    code: str
    severity: ValidationSeverity
    message: str
    space_id: str | None = None
    related_space_id: str | None = None
    measured_value: float | None = None
    threshold_value: float | None = None


@dataclass(frozen=True)
class SpaceValidationSummary:
    """Resumen individual de validación para un espacio."""

    space_id: str
    status: ValidationSeverity
    issues: tuple[DetailedValidationIssue, ...]
    pixel_area: float
    min_edge_px: float
    is_clockwise: bool


@dataclass(frozen=True)
class DetailedGeometryValidationReport:
    """Reporte completo en cuatro niveles sin mutación de geometrías."""

    camera_id: str
    resolution: tuple[int, int]
    overall_status: ValidationSeverity
    issues: tuple[DetailedValidationIssue, ...]
    space_summaries: tuple[SpaceValidationSummary, ...]
    counts_by_status: dict[str, int]


def _signed_area(pts: Sequence[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def _edge_lengths(pts: Sequence[tuple[float, float]]) -> list[float]:
    n = len(pts)
    if n < 2:
        return []
    return [
        math.hypot(pts[(i + 1) % n][0] - pts[i][0], pts[(i + 1) % n][1] - pts[i][1])
        for i in range(n)
    ]


def _max_severity(severities: Sequence[ValidationSeverity]) -> ValidationSeverity:
    if not severities:
        return ValidationSeverity.VALID
    return max(severities, key=lambda s: _SEVERITY_RANK[s])


def _row_prefix(space_id: str) -> str:
    prefix = ""
    for ch in space_id:
        if ch.isalpha():
            prefix += ch
        else:
            break
    return prefix.upper()


def _bbox_dimensions(pts: Sequence[tuple[float, float]]) -> tuple[float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return max(xs) - min(xs), max(ys) - min(ys)


def _safe_polygon(pts: Sequence[tuple[float, float]]) -> Polygon | None:
    if len(pts) < 3:
        return None
    poly = Polygon(pts)
    if poly.is_valid:
        return poly
    fixed = poly.buffer(0)
    if isinstance(fixed, Polygon) and fixed.area > 0.0:
        return fixed
    return None


def validate_geometry_detailed(
    config: CameraGeometryConfig,
    validator_cfg: GeometryValidatorConfig | None = None,
) -> DetailedGeometryValidationReport:
    """Ejecuta validación geométrica detallada sobre una configuración sin modificarla."""
    vcfg = validator_cfg if validator_cfg is not None else GeometryValidatorConfig()
    res = config.reference_resolution
    w_img, h_img = float(res[0]), float(res[1])
    min_edge_thresh = vcfg.effective_min_edge_px(res)
    min_area_thresh = vcfg.effective_min_area_px2(res)
    band_y_px = h_img * vcfg.neighbor_band_y_ratio

    all_issues: list[DetailedValidationIssue] = []
    issues_by_space: dict[str, list[DetailedValidationIssue]] = {
        sp.space_id: [] for sp in config.spaces
    }

    def add_issue(issue: DetailedValidationIssue) -> None:
        all_issues.append(issue)
        if issue.space_id is not None and issue.space_id in issues_by_space:
            issues_by_space[issue.space_id].append(issue)
        if issue.related_space_id is not None and issue.related_space_id in issues_by_space:
            if issue.related_space_id != issue.space_id:
                issues_by_space[issue.related_space_id].append(issue)

    # Precalcular polígonos y métricas básicas por espacio.
    seen_ids: set[str] = set()
    space_data: list[tuple[ParkingSpace, list[tuple[float, float]], Polygon | None, float, float, bool]] = []

    for sp in config.spaces:
        if sp.space_id in seen_ids:
            add_issue(
                DetailedValidationIssue(
                    code="DUPLICATE_SPACE_ID",
                    severity=ValidationSeverity.ERROR,
                    message=f"Identificador duplicado: {sp.space_id}.",
                    space_id=sp.space_id,
                )
            )
        seen_ids.add(sp.space_id)

        pts = sp.to_pixel_polygon(res)
        norm_pts = sp.polygon_normalized

        # Vértices fuera de imagen.
        oob_count = sum(
            1
            for x, y in norm_pts
            if x < -vcfg.out_of_bounds_tolerance_norm
            or x > 1.0 + vcfg.out_of_bounds_tolerance_norm
            or y < -vcfg.out_of_bounds_tolerance_norm
            or y > 1.0 + vcfg.out_of_bounds_tolerance_norm
        )
        if oob_count > 0:
            add_issue(
                DetailedValidationIssue(
                    code="OUT_OF_IMAGE_VERTEX",
                    severity=ValidationSeverity.ERROR,
                    message=f"{sp.space_id} tiene {oob_count} vértice(s) fuera del frame.",
                    space_id=sp.space_id,
                    measured_value=float(oob_count),
                    threshold_value=0.0,
                )
            )

        # Vértices idénticos (ERROR), casi duplicados por doble clic (WARNING) y microaristas (WARNING).
        edges = _edge_lengths(pts)
        min_edge = min(edges) if edges else 0.0
        exact_dup_edges = [e for e in edges if e < vcfg.exact_duplicate_vertex_px]
        near_dup_edges = [
            e for e in edges if vcfg.exact_duplicate_vertex_px <= e <= vcfg.duplicate_vertex_px
        ]
        if exact_dup_edges:
            add_issue(
                DetailedValidationIssue(
                    code="DUPLICATE_VERTEX",
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"{sp.space_id} tiene {len(exact_dup_edges)} par(es) de vértices "
                        f"idénticos (< {vcfg.exact_duplicate_vertex_px:.2f} px)."
                    ),
                    space_id=sp.space_id,
                    measured_value=min(exact_dup_edges),
                    threshold_value=vcfg.exact_duplicate_vertex_px,
                )
            )
        elif near_dup_edges:
            add_issue(
                DetailedValidationIssue(
                    code="NEAR_DUPLICATE_VERTEX",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        f"{sp.space_id} tiene {len(near_dup_edges)} microvértice(s) por "
                        f"posible doble clic ({min(near_dup_edges):.2f} px <= {vcfg.duplicate_vertex_px:.1f} px)."
                    ),
                    space_id=sp.space_id,
                    measured_value=min(near_dup_edges),
                    threshold_value=vcfg.duplicate_vertex_px,
                )
            )
        elif edges and min_edge < min_edge_thresh:
            add_issue(
                DetailedValidationIssue(
                    code="MICRO_EDGE",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        f"{sp.space_id} tiene una microarista de {min_edge:.1f} px "
                        f"(mín. recomendado {min_edge_thresh:.1f} px para {res[0]}x{res[1]})."
                    ),
                    space_id=sp.space_id,
                    measured_value=min_edge,
                    threshold_value=min_edge_thresh,
                )
            )

        # Polígono degenerado o autointersectado.
        raw_poly = Polygon(pts) if len(pts) >= 3 else None
        if raw_poly is None:
            add_issue(
                DetailedValidationIssue(
                    code="DEGENERATE_POLYGON",
                    severity=ValidationSeverity.ERROR,
                    message=f"{sp.space_id} tiene menos de 3 vértices.",
                    space_id=sp.space_id,
                    measured_value=float(len(pts)),
                    threshold_value=3.0,
                )
            )
            space_data.append((sp, pts, None, 0.0, min_edge, False))
            continue

        if not raw_poly.is_valid:
            add_issue(
                DetailedValidationIssue(
                    code="SELF_INTERSECTING_POLYGON",
                    severity=ValidationSeverity.ERROR,
                    message=f"{sp.space_id} presenta autointersección o topología inválida.",
                    space_id=sp.space_id,
                )
            )

        safe_poly = _safe_polygon(pts)
        area_px = float(safe_poly.area) if safe_poly is not None else 0.0
        s_area = _signed_area(pts)
        is_cw = s_area > 0.0  # En coords de imagen (Y hacia abajo), área positiva => horario.

        if area_px < min_area_thresh:
            add_issue(
                DetailedValidationIssue(
                    code="TINY_OR_DEGENERATE_AREA",
                    severity=ValidationSeverity.ERROR,
                    message=(
                        f"{sp.space_id} tiene área degenerada ({area_px:.1f} px², "
                        f"mín. {min_area_thresh:.1f} px²)."
                    ),
                    space_id=sp.space_id,
                    measured_value=area_px,
                    threshold_value=min_area_thresh,
                )
            )
        elif area_px < vcfg.warn_effective_area_px2:
            add_issue(
                DetailedValidationIssue(
                    code="SMALL_EFFECTIVE_AREA",
                    severity=ValidationSeverity.INFO,
                    message=(
                        f"{sp.space_id} es pequeño en imagen ({area_px:.0f} px² < "
                        f"{vcfg.warn_effective_area_px2:.0f} px²); puede deberse a distancia."
                    ),
                    space_id=sp.space_id,
                    measured_value=area_px,
                    threshold_value=vcfg.warn_effective_area_px2,
                )
            )

        bw, bh = _bbox_dimensions(pts)
        short_dim = max(1e-6, min(bw, bh))
        aspect = max(bw, bh) / short_dim
        if aspect > vcfg.neighbor_aspect_ratio_max:
            add_issue(
                DetailedValidationIssue(
                    code="SUSPICIOUS_ASPECT_RATIO",
                    severity=ValidationSeverity.WARNING,
                    message=(
                        f"{sp.space_id} tiene relación de aspecto extrema ({aspect:.2f} > "
                        f"{vcfg.neighbor_aspect_ratio_max:.2f})."
                    ),
                    space_id=sp.space_id,
                    measured_value=aspect,
                    threshold_value=vcfg.neighbor_aspect_ratio_max,
                )
            )

        space_data.append((sp, pts, safe_poly, area_px, min_edge, is_cw))

    # Comparación de áreas con vecinos de la misma banda vertical (consciente de perspectiva).
    valid_entries = [d for d in space_data if d[2] is not None and d[3] > 0.0]
    centroids = {
        sp.space_id: (float(poly.centroid.x), float(poly.centroid.y))
        for sp, _, poly, _, _, _ in valid_entries
        if poly is not None
    }
    for sp, _, poly, area_px, _, _ in valid_entries:
        if poly is None:
            continue
        cy = centroids[sp.space_id][1]
        neighbor_areas = [
            other_area
            for other_sp, _, _, other_area, _, _ in valid_entries
            if other_sp.space_id != sp.space_id
            and abs(centroids[other_sp.space_id][1] - cy) <= band_y_px
        ]
        if len(neighbor_areas) >= 2:
            med_area = float(median(neighbor_areas))
            ratio = area_px / med_area if med_area > 1e-6 else 1.0
            lo, hi = vcfg.neighbor_area_ratio_bounds
            if ratio < lo or ratio > hi:
                add_issue(
                    DetailedValidationIssue(
                        code="SUSPICIOUS_AREA_VS_NEIGHBORS",
                        severity=ValidationSeverity.WARNING,
                        message=(
                            f"{sp.space_id} tiene área {area_px:.0f} px² ({ratio:.2f}× la mediana "
                            f"de vecinos en su banda de profundidad: {med_area:.0f} px²)."
                        ),
                        space_id=sp.space_id,
                        measured_value=ratio,
                        threshold_value=lo if ratio < lo else hi,
                    )
                )

    # Solapamientos entre espacios.
    n = len(valid_entries)
    for i in range(n):
        sp_a, _, poly_a, area_a, _, _ = valid_entries[i]
        if poly_a is None or area_a <= 0.0:
            continue
        for j in range(i + 1, n):
            sp_b, _, poly_b, area_b, _, _ = valid_entries[j]
            if poly_b is None or area_b <= 0.0:
                continue
            inter = poly_a.intersection(poly_b)
            inter_area = float(inter.area)
            if inter_area <= 1e-6:
                continue
            pct_a = inter_area / area_a * 100.0
            pct_b = inter_area / area_b * 100.0
            max_pct = max(pct_a, pct_b)
            if max_pct >= vcfg.error_overlap_pct:
                sev = ValidationSeverity.ERROR
                code = "CRITICAL_SPACE_OVERLAP"
            elif max_pct >= vcfg.warning_overlap_pct:
                sev = ValidationSeverity.WARNING
                code = "MODERATE_SPACE_OVERLAP"
            elif max_pct >= vcfg.info_overlap_pct:
                sev = ValidationSeverity.INFO
                code = "MINOR_SPACE_OVERLAP"
            else:
                continue
            add_issue(
                DetailedValidationIssue(
                    code=code,
                    severity=sev,
                    message=(
                        f"Solapamiento entre {sp_a.space_id} y {sp_b.space_id}: "
                        f"{pct_a:.1f}% / {pct_b:.1f}%."
                    ),
                    space_id=sp_a.space_id,
                    related_space_id=sp_b.space_id,
                    measured_value=max_pct,
                    threshold_value=(
                        vcfg.error_overlap_pct
                        if sev == ValidationSeverity.ERROR
                        else (
                            vcfg.warning_overlap_pct
                            if sev == ValidationSeverity.WARNING
                            else vcfg.info_overlap_pct
                        )
                    ),
                )
            )

    # Inconsistencia de orientación (winding) y huecos anormales dentro de la misma fila.
    rows: dict[str, list[tuple[ParkingSpace, list[tuple[float, float]], Polygon, bool]]] = {}
    for sp, pts, poly, _, _, is_cw in valid_entries:
        if poly is None:
            continue
        pref = _row_prefix(sp.space_id)
        if pref:
            rows.setdefault(pref, []).append((sp, pts, poly, is_cw))

    for pref, members in rows.items():
        if len(members) < 2:
            continue
        cw_count = sum(1 for _, _, _, cw in members if cw)
        ccw_count = len(members) - cw_count
        if cw_count > 0 and ccw_count > 0:
            minority_cw = ccw_count > cw_count
            for sp, _, _, is_cw in members:
                if is_cw == minority_cw:
                    add_issue(
                        DetailedValidationIssue(
                            code="INCONSISTENT_WINDING",
                            severity=ValidationSeverity.INFO,
                            message=(
                                f"{sp.space_id} tiene orientación de vértices opuesta "
                                f"a la mayoría de la fila {pref}."
                            ),
                            space_id=sp.space_id,
                        )
                    )

        ordered = sorted(members, key=lambda m: float(m[2].centroid.x))
        gap_lo, gap_hi = vcfg.row_gap_ratio_bounds
        for k in range(len(ordered) - 1):
            sp_1, pts_1, poly_1, _ = ordered[k]
            sp_2, pts_2, poly_2, _ = ordered[k + 1]
            dist_px = float(poly_1.distance(poly_2))
            if dist_px <= 1e-3:
                continue
            w1, h1 = _bbox_dimensions(pts_1)
            w2, h2 = _bbox_dimensions(pts_2)
            local_span = max(1.0, 0.5 * (min(w1, h1) + min(w2, h2)))
            gap_ratio = dist_px / local_span
            if gap_lo <= gap_ratio <= gap_hi:
                add_issue(
                    DetailedValidationIssue(
                        code="ABNORMAL_ROW_GAP",
                        severity=ValidationSeverity.INFO,
                        message=(
                            f"Hueco intermedio entre {sp_1.space_id} y {sp_2.space_id}: "
                            f"{dist_px:.1f} px ({gap_ratio:.2f}× ancho local)."
                        ),
                        space_id=sp_1.space_id,
                        related_space_id=sp_2.space_id,
                        measured_value=gap_ratio,
                        threshold_value=gap_lo,
                    )
                )

    # Conflicto con zonas DRIVING_LANE.
    lane_polys = [
        (zn, _safe_polygon(zn.to_pixel_polygon(res)))
        for zn in config.zones
        if zn.zone_type == ZoneType.DRIVING_LANE
    ]
    for sp, _, poly, area_px, _, _ in valid_entries:
        if poly is None or area_px <= 0.0:
            continue
        for zn, zpoly in lane_polys:
            if zpoly is None:
                continue
            inter_area = float(poly.intersection(zpoly).area)
            if inter_area <= 1e-6:
                continue
            pct = inter_area / area_px * 100.0
            if pct >= vcfg.error_driving_lane_overlap_pct:
                add_issue(
                    DetailedValidationIssue(
                        code="DRIVING_LANE_CONFLICT",
                        severity=ValidationSeverity.ERROR,
                        message=(
                            f"{sp.space_id} invade {pct:.1f}% del carril {zn.zone_id}."
                        ),
                        space_id=sp.space_id,
                        measured_value=pct,
                        threshold_value=vcfg.error_driving_lane_overlap_pct,
                    )
                )
            elif pct >= vcfg.warning_driving_lane_overlap_pct:
                add_issue(
                    DetailedValidationIssue(
                        code="DRIVING_LANE_OVERLAP",
                        severity=ValidationSeverity.WARNING,
                        message=(
                            f"{sp.space_id} se superpone {pct:.1f}% con carril {zn.zone_id}."
                        ),
                        space_id=sp.space_id,
                        measured_value=pct,
                        threshold_value=vcfg.warning_driving_lane_overlap_pct,
                    )
                )

    summaries: list[SpaceValidationSummary] = []
    counts = {sev.value: 0 for sev in ValidationSeverity}
    for sp, _, _, area_px, min_edge, is_cw in space_data:
        sp_issues = tuple(issues_by_space.get(sp.space_id, []))
        status = _max_severity([iss.severity for iss in sp_issues])
        counts[status.value] += 1
        summaries.append(
            SpaceValidationSummary(
                space_id=sp.space_id,
                status=status,
                issues=sp_issues,
                pixel_area=area_px,
                min_edge_px=min_edge,
                is_clockwise=is_cw,
            )
        )

    overall = _max_severity([s.status for s in summaries]) if summaries else ValidationSeverity.VALID
    # Si hay errores sin space_id (global), reflejarlo.
    if all_issues:
        overall = _max_severity([overall, *(i.severity for i in all_issues)])

    return DetailedGeometryValidationReport(
        camera_id=config.camera_id,
        resolution=res,
        overall_status=overall,
        issues=tuple(all_issues),
        space_summaries=tuple(summaries),
        counts_by_status=counts,
    )
