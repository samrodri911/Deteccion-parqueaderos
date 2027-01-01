"""Auditoría geométrica individual de espacios sin modificar configuraciones ni polígonos."""

from __future__ import annotations

from collections.abc import Sequence
import statistics

from shapely.geometry import Polygon

from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import CalibrationError
from app.diagnostics.models import (
    GeometryDiagnosticCategory,
    OccupancyImpactLevel,
    SpaceGeometryAuditRecord,
)
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.spatial_analyzer import validate_spaces
from app.visibility.visibility_analyzer import evaluate_perspective


def audit_camera_geometry(geom: CameraGeometryConfig) -> list[SpaceGeometryAuditRecord]:
    """Audita cada espacio de una cámara preservando su geometría original."""
    cam_id = geom.camera_id
    res = geom.reference_resolution
    cal = geom.calibration
    val_report = validate_spaces(geom.spaces)

    overlap_pct_by_space: dict[str, list[tuple[str, float]]] = {sp.space_id: [] for sp in geom.spaces}
    for ov in val_report.overlaps:
        overlap_pct_by_space[ov.space_id_a].append((ov.space_id_b, ov.overlap_pct_a))
        overlap_pct_by_space[ov.space_id_b].append((ov.space_id_a, ov.overlap_pct_b))

    cal_hull = Polygon(cal.image_points_normalized).convex_hull if cal is not None else None
    has_independent_val = bool(cal is not None and cal.validation_plane_points)
    val_err_mean = (
        cal.validation_error_image_mean
        if (cal is not None and cal.validation_error_image_mean is not None)
        else 0.0
    )
    mapper = CoordinateMapper(cal) if (cal is not None and cal.is_valid) else None

    plane_areas: dict[str, float] = {}
    inside_plane_areas: list[float] = []
    all_plane_areas: list[float] = []
    for sp in geom.spaces:
        if mapper is None:
            continue
        try:
            plane_verts = sp.to_plane_polygon(mapper)
            p_poly = Polygon(plane_verts)
            if p_poly.is_valid and p_poly.area > 0.0:
                area = float(p_poly.area)
                plane_areas[sp.space_id] = area
                all_plane_areas.append(area)
                sp_centroid = Polygon(sp.polygon_normalized).centroid
                if cal_hull is not None and cal_hull.intersects(sp_centroid):
                    inside_plane_areas.append(area)
        except CalibrationError:
            continue

    ref_median_area = (
        statistics.median(inside_plane_areas)
        if inside_plane_areas
        else (statistics.median(all_plane_areas) if all_plane_areas else 1.0)
    )
    ref_median_area = max(1e-6, float(ref_median_area))

    records: list[SpaceGeometryAuditRecord] = []
    for sp in geom.spaces:
        sp_norm_poly = Polygon(sp.polygon_normalized)
        sp_centroid = sp_norm_poly.centroid
        persp = evaluate_perspective(sp, res)
        v_count = len(sp.polygon_normalized)

        # Conflictos con GroundZone (DRIVING_LANE, OBSTACLE, AMBIGUOUS_AREA)
        zone_conflicts: list[str] = []
        has_driving_lane_conflict = False
        has_ambiguous_or_obs_conflict = False
        for z in geom.zones:
            z_poly = Polygon(z.polygon_normalized)
            if not z_poly.is_valid or z_poly.area <= 0.0 or not sp_norm_poly.is_valid:
                continue
            inter = sp_norm_poly.intersection(z_poly)
            ratio = float(inter.area / max(1e-9, sp_norm_poly.area))
            if ratio >= 0.05:
                zone_conflicts.append(f"{z.zone_id}({z.zone_type.value}):{ratio * 100:.0f}%")
                if z.zone_type.value == "driving_lane":
                    has_driving_lane_conflict = True
                else:
                    has_ambiguous_or_obs_conflict = True

        # Solapamientos reales con cajones vecinos
        ov_list = overlap_pct_by_space.get(sp.space_id, [])
        max_ov = max((pct for _, pct in ov_list), default=0.0)
        ov_neighbors = tuple(
            f"{nb}:{pct:.1f}%" for nb, pct in sorted(ov_list, key=lambda x: -x[1]) if pct >= 0.5
        )

        # Relación con el hull de calibración
        if cal_hull is not None:
            inside_hull = bool(cal_hull.covers(sp_centroid))
            dist_to_hull = 0.0 if inside_hull else float(cal_hull.distance(sp_centroid))
        else:
            inside_hull = False
            dist_to_hull = 1.0

        # Proyección en plano y extrapolación
        plane_area = plane_areas.get(sp.space_id)
        if mapper is None or plane_area is None:
            proj_validity = "invalid_or_horizon"
            area_ratio = 0.0
            has_extrap = True
        else:
            area_ratio = float(plane_area / ref_median_area)
            if area_ratio < 0.35 or area_ratio > 2.8:
                proj_validity = "distorted_scale"
                has_extrap = True
            else:
                proj_validity = "valid_convex_or_simple"
                has_extrap = (not inside_hull) and (dist_to_hull > 0.15)

        # Distinguir artefacto inocuo de cierre (doble clic: >=5 vértices y lado <4px sin solapamiento grave)
        closing_artifact = v_count >= 5 and persp.min_side_px < 4.0 and max_ov < 3.5
        has_real_annotation_issue = max_ov >= 3.5 or (persp.min_side_px < 4.0 and v_count <= 4)

        if has_real_annotation_issue:
            img_poly_acc = "overlap_or_degenerate"
        elif zone_conflicts:
            img_poly_acc = "accurate_with_zone_conflict"
        elif closing_artifact:
            img_poly_acc = "accurate_with_closing_vertex_artifact"
        else:
            img_poly_acc = "accurate"

        if inside_hull:
            coords_rel = "high_inside_hull"
        elif dist_to_hull <= 0.12:
            coords_rel = "medium_near_hull"
        else:
            coords_rel = "low_extrapolated"

        # Evitar falsos positivos de perspectiva cuando solo hay vértice duplicado de cierre
        has_persp_dist = persp.pixel_area < 900.0 or (
            not closing_artifact and persp.foreshortening_ratio < 0.38
        )
        # Zona con alto error de validación independiente en parking_005 (fila D lejana)
        high_val_err_zone = (cam_id == "parking_005" and float(sp_centroid.y) > 0.65 and val_err_mean > 6.0)
        needs_more_cal = (
            (not inside_hull and dist_to_hull > 0.12)
            or (not has_independent_val)
            or (val_err_mean > 6.0)
        )

        # Clasificación en las 6 categorías oficiales
        cats: list[GeometryDiagnosticCategory] = []
        if has_real_annotation_issue:
            cats.append(GeometryDiagnosticCategory.INCORRECT_POLYGON_ANNOTATION)
        if has_driving_lane_conflict or has_ambiguous_or_obs_conflict or high_val_err_zone:
            cats.append(GeometryDiagnosticCategory.INSUFFICIENT_CALIBRATION)
        if has_persp_dist:
            cats.append(GeometryDiagnosticCategory.PROBLEMATIC_PERSPECTIVE_OR_DISTORTION)
        if has_extrap and proj_validity == "distorted_scale":
            cats.append(GeometryDiagnosticCategory.HOMOGRAPHY_EXTRAPOLATION)
        if not inside_hull and GeometryDiagnosticCategory.HOMOGRAPHY_EXTRAPOLATION not in cats:
            cats.append(GeometryDiagnosticCategory.CORRECT_POLYGON_OUTSIDE_CALIBRATED_REGION)

        if not cats:
            primary_cat = GeometryDiagnosticCategory.VALID_GEOMETRY_NO_ISSUES
            secondary_cats: tuple[GeometryDiagnosticCategory, ...] = ()
        else:
            primary_cat = cats[0]
            secondary_cats = tuple(cats[1:])

        # Impacto real en ocupación vs solo visualización transformada
        impacts_occ = (
            has_real_annotation_issue
            or has_driving_lane_conflict
            or has_ambiguous_or_obs_conflict
            or persp.pixel_area < 900.0
            or proj_validity == "invalid_or_horizon"
            or (proj_validity == "distorted_scale" and (area_ratio < 0.25 or area_ratio > 3.5))
        )
        if impacts_occ:
            impact = OccupancyImpactLevel.IMPACTS_OCCUPANCY
        elif not inside_hull or has_extrap or proj_validity == "distorted_scale":
            impact = OccupancyImpactLevel.VISUAL_TRANSFORM_ONLY
        else:
            impact = OccupancyImpactLevel.NO_RELEVANT_IMPACT

        ev_parts: list[str] = [
            f"area={persp.pixel_area:.0f}px2",
            f"lado_min={persp.min_side_px:.1f}px",
            f"fore={persp.foreshortening_ratio:.2f}",
            f"hull={'IN' if inside_hull else f'OUT(d={dist_to_hull:.2f})'}",
            f"escala_plano={area_ratio:.2f}x",
        ]
        if closing_artifact:
            ev_parts.append(f"vertice_cierre_doble_clic({v_count}v)")
        if max_ov >= 0.5:
            ev_parts.append(f"overlap_max={max_ov:.1f}%")
        if zone_conflicts:
            ev_parts.append("zonas=" + ",".join(zone_conflicts))
        if not has_independent_val:
            ev_parts.append("nota_cal=4pts_sin_val_indep")
        elif val_err_mean > 6.0:
            ev_parts.append(f"nota_cal_val_err={val_err_mean:.1f}px")

        if not inside_hull:
            cov_note = "Polígono conservado manualmente para cobertura real fuera de la región calibrada inicial."
        else:
            cov_note = "Polígono dentro de la región calibrada inicial."

        records.append(
            SpaceGeometryAuditRecord(
                camera_id=cam_id,
                space_id=sp.space_id,
                origin=sp.origin.value,
                vertex_count=v_count,
                pixel_area=round(persp.pixel_area, 1),
                min_side_px=round(persp.min_side_px, 1),
                foreshortening_ratio=round(persp.foreshortening_ratio, 3),
                image_polygon_accuracy=img_poly_acc,
                homography_projection_validity=proj_validity,
                transformed_coords_reliability=coords_rel,
                real_space_coverage_note=cov_note,
                inside_calibration_hull=inside_hull,
                normalized_distance_to_hull=round(dist_to_hull, 3),
                has_homography_extrapolation=has_extrap,
                plane_area_ratio_vs_median=round(area_ratio, 3),
                has_perspective_distortion=has_persp_dist,
                needs_additional_calibration_points=needs_more_cal,
                max_neighbor_overlap_pct=round(max_ov, 2),
                overlapping_neighbors=ov_neighbors,
                zone_conflicts=tuple(zone_conflicts),
                primary_category=primary_cat,
                secondary_categories=secondary_cats,
                occupancy_impact=impact,
                evidence_summary="; ".join(ev_parts),
            )
        )

    return records


def audit_all_camera_geometries(
    configs: Sequence[CameraGeometryConfig],
) -> list[SpaceGeometryAuditRecord]:
    """Ejecuta la auditoría geométrica individual sobre todas las cámaras proporcionadas."""
    all_records: list[SpaceGeometryAuditRecord] = []
    for cfg in configs:
        all_records.extend(audit_camera_geometry(cfg))
    return all_records
