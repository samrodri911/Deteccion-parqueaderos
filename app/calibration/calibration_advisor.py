"""Asesor de calibración con diagnósticos estrictamente independientes (M6).

Separa explícitamente:
1. Resolución efectiva insuficiente (plaza pequeña en píxeles).
2. Polígono fuera del convex hull de calibración (no implica que el polígono 2D sea erróneo).
3. Proyección mediante extrapolación (distancia al hull o distorsión Jacobiana local).
4. Calibración insuficiente o mal distribuida (cobertura, puntos de validación).
5. Error de reproyección elevado (interno o de validación independiente).
6. Perspectiva muy comprimida o distorsión problemática.
7. Geometría correcta sin problemas relevantes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import math

import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon

from app.calibration.calibration_models import CameraCalibration
from app.calibration.coordinate_mapper import normalized_to_pixels
from app.geometry.geometry_manager import CameraGeometryConfig


class CalibrationIssueFlag(str, Enum):
    """Siete diagnósticos ortogonales e independientes de calibración/geometría."""

    INSUFFICIENT_EFFECTIVE_RESOLUTION = "insufficient_effective_resolution"
    OUTSIDE_CALIBRATION_HULL = "outside_calibration_hull"
    HOMOGRAPHY_EXTRAPOLATION = "homography_extrapolation"
    INSUFFICIENT_OR_POORLY_DISTRIBUTED_CALIBRATION = (
        "insufficient_or_poorly_distributed_calibration"
    )
    HIGH_REPROJECTION_ERROR = "high_reprojection_error"
    COMPRESSED_PERSPECTIVE_OR_DISTORTION = "compressed_perspective_or_distortion"
    VALID_GEOMETRY_NO_ISSUES = "valid_geometry_no_issues"


@dataclass(frozen=True)
class CalibrationAdvisorConfig:
    """Umbrales configurables e independientes para cada categoría diagnóstica."""

    min_effective_area_px2: float = 900.0
    min_effective_side_px: float = 18.0
    outside_hull_ratio_thresh: float = 0.01
    extrapolation_distance_norm_thresh: float = 0.06
    max_local_jacobian_ratio: float = 8.0
    min_hull_area_ratio_of_frame: float = 0.12
    min_spaces_hull_coverage_ratio: float = 0.45
    max_internal_reproj_px: float = 4.0
    max_validation_reproj_px: float = 12.0
    min_foreshortening_ratio: float = 0.25


@dataclass(frozen=True)
class CalibrationPointResidual:
    """Vector de error de reproyección de un punto de calibración o validación."""

    image_point_px: tuple[float, float]
    reprojected_point_px: tuple[float, float]
    error_vector_px: tuple[float, float]
    error_px: float
    is_validation_point: bool


@dataclass(frozen=True)
class SpaceCalibrationDiagnosis:
    """Diagnóstico independiente de un espacio respecto a la imagen y la homografía."""

    space_id: str
    flags: tuple[CalibrationIssueFlag, ...]
    polygon_2d_valid: bool
    projection_reliable: bool
    pixel_area: float
    min_side_px: float
    outside_hull_ratio: float
    hull_distance_norm: float
    foreshortening_ratio: float
    jacobian_ratio: float
    summary_es: str


@dataclass(frozen=True)
class CameraCalibrationDiagnosis:
    """Diagnóstico completo de calibración y cobertura para una cámara."""

    camera_id: str
    reference_resolution: tuple[int, int]
    has_valid_calibration: bool
    calibration_point_count: int
    validation_point_count: int
    hull_area_ratio_of_frame: float
    spaces_inside_hull_ratio: float
    mean_reproj_px: float | None
    max_reproj_px: float | None
    mean_val_reproj_px: float | None
    max_val_reproj_px: float | None
    camera_flags: tuple[CalibrationIssueFlag, ...]
    point_residuals: tuple[CalibrationPointResidual, ...]
    space_diagnoses: tuple[SpaceCalibrationDiagnosis, ...]
    recommendations_es: tuple[str, ...]
    calibration_hull_px: tuple[tuple[float, float], ...]


def _local_jacobian_det(H: np.ndarray, x: float, y: float) -> float:
    """Determinante del Jacobiano de la homografía ``H`` en ``(x, y)``."""
    denom = float(H[2, 0] * x + H[2, 1] * y + H[2, 2])
    if abs(denom) < 1e-12:
        return 0.0
    u = float(H[0, 0] * x + H[0, 1] * y + H[0, 2]) / denom
    v = float(H[1, 0] * x + H[1, 1] * y + H[1, 2]) / denom
    du_dx = (float(H[0, 0]) - u * float(H[2, 0])) / denom
    du_dy = (float(H[0, 1]) - u * float(H[2, 1])) / denom
    dv_dx = (float(H[1, 0]) - v * float(H[2, 0])) / denom
    dv_dy = (float(H[1, 1]) - v * float(H[2, 1])) / denom
    return du_dx * dv_dy - du_dy * dv_dx


def _apply_homography_pts(
    points: Sequence[tuple[float, float]],
    matrix: np.ndarray,
) -> list[tuple[float, float]]:
    if not points:
        return []
    arr = np.asarray(points, dtype=np.float64)
    ones = np.ones((arr.shape[0], 1), dtype=np.float64)
    hom = np.hstack([arr, ones]) @ matrix.T
    out: list[tuple[float, float]] = []
    for xh, yh, wh in hom:
        if abs(wh) < 1e-12:
            out.append((float("nan"), float("nan")))
        else:
            out.append((float(xh / wh), float(yh / wh)))
    return out


def _compute_residuals(
    cal: CameraCalibration,
    resolution: tuple[int, int],
) -> tuple[list[CalibrationPointResidual], float | None, float | None, float | None, float | None]:
    residuals: list[CalibrationPointResidual] = []
    if not cal.is_valid or cal.inverse_homography_matrix is None:
        return residuals, None, None, None, None

    h_inv = cal.inverse_homography_matrix
    orig_px = normalized_to_pixels(cal.image_points_normalized, resolution)
    reproj_px = _apply_homography_pts(cal.plane_points, h_inv)
    int_errs: list[float] = []
    for (ox, oy), (rx, ry) in zip(orig_px, reproj_px):
        dx, dy = rx - ox, ry - oy
        err = math.hypot(dx, dy)
        int_errs.append(err)
        residuals.append(
            CalibrationPointResidual(
                image_point_px=(float(ox), float(oy)),
                reprojected_point_px=(float(rx), float(ry)),
                error_vector_px=(float(dx), float(dy)),
                error_px=float(err),
                is_validation_point=False,
            )
        )

    val_errs: list[float] = []
    if cal.validation_image_points_normalized and cal.validation_plane_points:
        val_orig = normalized_to_pixels(cal.validation_image_points_normalized, resolution)
        val_reproj = _apply_homography_pts(cal.validation_plane_points, h_inv)
        for (ox, oy), (rx, ry) in zip(val_orig, val_reproj):
            dx, dy = rx - ox, ry - oy
            err = math.hypot(dx, dy)
            val_errs.append(err)
            residuals.append(
                CalibrationPointResidual(
                    image_point_px=(float(ox), float(oy)),
                    reprojected_point_px=(float(rx), float(ry)),
                    error_vector_px=(float(dx), float(dy)),
                    error_px=float(err),
                    is_validation_point=True,
                )
            )

    mean_int = float(sum(int_errs) / len(int_errs)) if int_errs else None
    max_int = float(max(int_errs)) if int_errs else None
    mean_val = float(sum(val_errs) / len(val_errs)) if val_errs else None
    max_val = float(max(val_errs)) if val_errs else None
    return residuals, mean_int, max_int, mean_val, max_val


def _polygon_foreshortening_ratio(pts: Sequence[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    longer = max(bw, bh)
    shorter = min(bw, bh)
    if longer <= 1e-6:
        return 0.0
    return float(shorter / longer)


def _hull_polygon_px(cal: CameraCalibration | None, resolution: tuple[int, int]) -> Polygon | None:
    if cal is None or not cal.is_valid or len(cal.image_points_normalized) < 3:
        return None
    pts = normalized_to_pixels(cal.image_points_normalized, resolution)
    hull = MultiPoint(pts).convex_hull
    return hull if isinstance(hull, Polygon) and hull.area > 0.0 else None


def is_region_projection_reliable(
    calibration: CameraCalibration | None,
    region_px: Sequence[tuple[float, float]],
    resolution: tuple[int, int],
    advisor_cfg: CalibrationAdvisorConfig | None = None,
) -> bool:
    """Evalúa si una región concreta puede proyectarse confiablemente con la homografía."""
    if calibration is None or not calibration.is_valid or calibration.homography_matrix is None:
        return False
    acfg = advisor_cfg if advisor_cfg is not None else CalibrationAdvisorConfig()
    hull = _hull_polygon_px(calibration, resolution)
    if hull is None or len(region_px) < 3:
        return False
    poly = Polygon(region_px)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if not isinstance(poly, Polygon) or poly.area <= 1e-6:
        return False

    outside_area = float(poly.difference(hull).area)
    outside_ratio = outside_area / float(poly.area)
    diag = math.hypot(float(resolution[0]), float(resolution[1]))
    hull_dist_norm = float(poly.distance(hull)) / max(1.0, diag)
    if outside_ratio > 0.25 or hull_dist_norm > acfg.extrapolation_distance_norm_thresh:
        return False

    dets = [_local_jacobian_det(calibration.homography_matrix, x, y) for x, y in region_px]
    if any(abs(d) < 1e-12 for d in dets):
        return False
    if min(dets) * max(dets) < 0.0:
        return False
    ratio = max(abs(d) for d in dets) / min(abs(d) for d in dets)
    return ratio <= acfg.max_local_jacobian_ratio


def diagnose_camera_calibration(
    config: CameraGeometryConfig,
    advisor_cfg: CalibrationAdvisorConfig | None = None,
) -> CameraCalibrationDiagnosis:
    """Genera un diagnóstico ortogonal por cámara y por espacio sin mezclar causas."""
    acfg = advisor_cfg if advisor_cfg is not None else CalibrationAdvisorConfig()
    res = config.reference_resolution
    frame_area = float(res[0] * res[1])
    frame_diag = math.hypot(float(res[0]), float(res[1]))
    cal = config.calibration

    has_valid_cal = cal is not None and cal.is_valid and cal.homography_matrix is not None
    cal_pt_count = len(cal.image_points_normalized) if cal is not None else 0
    val_pt_count = (
        len(cal.validation_image_points_normalized)
        if cal is not None and cal.validation_image_points_normalized
        else 0
    )

    hull = _hull_polygon_px(cal, res) if has_valid_cal else None
    hull_area_ratio = float(hull.area / frame_area) if hull is not None and frame_area > 0 else 0.0
    hull_coords = (
        tuple((float(x), float(y)) for x, y in list(hull.exterior.coords)[:-1])
        if hull is not None
        else ()
    )

    residuals, mean_int, max_int, mean_val, max_val = (
        _compute_residuals(cal, res) if has_valid_cal and cal is not None else ([], None, None, None, None)
    )

    cam_flags: list[CalibrationIssueFlag] = []
    if (
        not has_valid_cal
        or val_pt_count == 0
        or hull_area_ratio < acfg.min_hull_area_ratio_of_frame
    ):
        cam_flags.append(CalibrationIssueFlag.INSUFFICIENT_OR_POORLY_DISTRIBUTED_CALIBRATION)

    if (
        (max_int is not None and max_int > acfg.max_internal_reproj_px)
        or (max_val is not None and max_val > acfg.max_validation_reproj_px)
    ):
        cam_flags.append(CalibrationIssueFlag.HIGH_REPROJECTION_ERROR)

    space_diags: list[SpaceCalibrationDiagnosis] = []
    inside_count = 0

    for sp in config.spaces:
        pts = sp.to_pixel_polygon(res)
        poly = Polygon(pts) if len(pts) >= 3 else None
        poly_2d_valid = bool(poly is not None and poly.is_valid and poly.area > 1.0)
        if poly is not None and not poly.is_valid:
            poly = poly.buffer(0)
        area_px = float(poly.area) if isinstance(poly, Polygon) else 0.0

        edges = (
            [
                math.hypot(pts[(i + 1) % len(pts)][0] - pts[i][0], pts[(i + 1) % len(pts)][1] - pts[i][1])
                for i in range(len(pts))
            ]
            if len(pts) >= 2
            else []
        )
        min_side_px = min(edges) if edges else 0.0
        foreshortening = _polygon_foreshortening_ratio(pts)

        flags: list[CalibrationIssueFlag] = []

        # 1. Resolución efectiva insuficiente (independiente de la homografía).
        if area_px < acfg.min_effective_area_px2 or min_side_px < acfg.min_effective_side_px:
            flags.append(CalibrationIssueFlag.INSUFFICIENT_EFFECTIVE_RESOLUTION)

        # 2 y 3. Convex hull vs extrapolación de homografía (separados).
        outside_ratio = 1.0
        hull_dist_norm = 1.0
        jacobian_ratio = 1.0
        if hull is not None and isinstance(poly, Polygon) and poly.area > 1e-6:
            outside_area = float(poly.difference(hull).area)
            outside_ratio = outside_area / float(poly.area)
            hull_dist_norm = (
                float(
                    max(
                        poly.distance(hull),
                        max(
                            hull.exterior.distance(Point(x, y))
                            if not hull.covers(Point(x, y))
                            else 0.0
                            for x, y in pts
                        ),
                    )
                )
                / max(1.0, frame_diag)
            )
            if outside_ratio <= acfg.outside_hull_ratio_thresh:
                inside_count += 1
            else:
                flags.append(CalibrationIssueFlag.OUTSIDE_CALIBRATION_HULL)

            if cal is not None and cal.homography_matrix is not None:
                dets = [_local_jacobian_det(cal.homography_matrix, x, y) for x, y in pts]
                if any(abs(d) < 1e-12 for d in dets) or (min(dets) * max(dets) < 0.0):
                    jacobian_ratio = float("inf")
                else:
                    jacobian_ratio = max(abs(d) for d in dets) / min(abs(d) for d in dets)

                is_extrapolated = (
                    outside_ratio > acfg.outside_hull_ratio_thresh
                    and (
                        hull_dist_norm > acfg.extrapolation_distance_norm_thresh
                        or jacobian_ratio > acfg.max_local_jacobian_ratio
                    )
                )
                if is_extrapolated:
                    flags.append(CalibrationIssueFlag.HOMOGRAPHY_EXTRAPOLATION)
        elif not has_valid_cal:
            flags.append(CalibrationIssueFlag.INSUFFICIENT_OR_POORLY_DISTRIBUTED_CALIBRATION)

        # 6. Perspectiva muy comprimida o distorsión problemática.
        if foreshortening < acfg.min_foreshortening_ratio:
            flags.append(CalibrationIssueFlag.COMPRESSED_PERSPECTIVE_OR_DISTORTION)

        # 5. Si la calibración global tiene error elevado, registrarlo aparte.
        if CalibrationIssueFlag.HIGH_REPROJECTION_ERROR in cam_flags:
            flags.append(CalibrationIssueFlag.HIGH_REPROJECTION_ERROR)

        # 7. Sin problemas relevantes.
        if not flags:
            flags.append(CalibrationIssueFlag.VALID_GEOMETRY_NO_ISSUES)

        projection_reliable = (
            has_valid_cal
            and CalibrationIssueFlag.HOMOGRAPHY_EXTRAPOLATION not in flags
            and CalibrationIssueFlag.HIGH_REPROJECTION_ERROR not in flags
        )

        if CalibrationIssueFlag.VALID_GEOMETRY_NO_ISSUES in flags:
            summary = "Geometría 2D y proyección sin problemas relevantes."
        else:
            parts: list[str] = []
            if CalibrationIssueFlag.INSUFFICIENT_EFFECTIVE_RESOLUTION in flags:
                parts.append(f"baja resolución ({area_px:.0f} px²)")
            if CalibrationIssueFlag.OUTSIDE_CALIBRATION_HULL in flags:
                parts.append(f"fuera del hull ({outside_ratio*100:.0f}%)")
            if CalibrationIssueFlag.HOMOGRAPHY_EXTRAPOLATION in flags:
                parts.append(f"extrapolación (d={hull_dist_norm:.3f}, J={jacobian_ratio:.1f})")
            if CalibrationIssueFlag.COMPRESSED_PERSPECTIVE_OR_DISTORTION in flags:
                parts.append(f"perspectiva comprimida ({foreshortening:.2f})")
            if CalibrationIssueFlag.HIGH_REPROJECTION_ERROR in flags:
                parts.append("error de reproyección elevado")
            if CalibrationIssueFlag.INSUFFICIENT_OR_POORLY_DISTRIBUTED_CALIBRATION in flags:
                parts.append("calibración insuficiente")
            summary = "; ".join(parts)

        space_diags.append(
            SpaceCalibrationDiagnosis(
                space_id=sp.space_id,
                flags=tuple(flags),
                polygon_2d_valid=poly_2d_valid,
                projection_reliable=projection_reliable,
                pixel_area=area_px,
                min_side_px=min_side_px,
                outside_hull_ratio=outside_ratio,
                hull_distance_norm=hull_dist_norm,
                foreshortening_ratio=foreshortening,
                jacobian_ratio=jacobian_ratio,
                summary_es=summary,
            )
        )

    spaces_inside_ratio = (
        float(inside_count / len(config.spaces)) if config.spaces else 0.0
    )
    if (
        spaces_inside_ratio < acfg.min_spaces_hull_coverage_ratio
        and CalibrationIssueFlag.INSUFFICIENT_OR_POORLY_DISTRIBUTED_CALIBRATION not in cam_flags
    ):
        cam_flags.append(CalibrationIssueFlag.INSUFFICIENT_OR_POORLY_DISTRIBUTED_CALIBRATION)

    recommendations: list[str] = []
    if not has_valid_cal:
        recommendations.append(
            "Añade al menos 4 puntos no colineales sobre el plano del suelo para calibrar la cámara."
        )
    else:
        if val_pt_count == 0:
            recommendations.append(
                f"Añade al menos 2 puntos independientes de validación (actual: {val_pt_count}) para medir error fuera de muestra."
            )
        if hull_area_ratio < acfg.min_hull_area_ratio_of_frame:
            recommendations.append(
                f"Amplía la distribución de los puntos de calibración (cubren solo {hull_area_ratio*100:.1f}% del frame)."
            )
        if spaces_inside_ratio < acfg.min_spaces_hull_coverage_ratio:
            recommendations.append(
                f"Solo {spaces_inside_ratio*100:.0f}% de los espacios caen dentro del hull; añade puntos en los extremos si necesitas proyectar esas zonas."
            )
        if max_val is not None and max_val > acfg.max_validation_reproj_px:
            recommendations.append(
                f"Error máximo de validación elevado ({max_val:.1f} px > {acfg.max_validation_reproj_px:.1f} px); revisa correspondencias en el suelo."
            )
    if not cam_flags:
        cam_flags.append(CalibrationIssueFlag.VALID_GEOMETRY_NO_ISSUES)
        recommendations.append("Calibración bien distribuida y con errores dentro de tolerancia.")

    return CameraCalibrationDiagnosis(
        camera_id=config.camera_id,
        reference_resolution=res,
        has_valid_calibration=has_valid_cal,
        calibration_point_count=cal_pt_count,
        validation_point_count=val_pt_count,
        hull_area_ratio_of_frame=hull_area_ratio,
        spaces_inside_hull_ratio=spaces_inside_ratio,
        mean_reproj_px=mean_int,
        max_reproj_px=max_int,
        mean_val_reproj_px=mean_val,
        max_val_reproj_px=max_val,
        camera_flags=tuple(cam_flags),
        point_residuals=tuple(residuals),
        space_diagnoses=tuple(space_diags),
        recommendations_es=tuple(recommendations),
        calibration_hull_px=hull_coords,
    )
