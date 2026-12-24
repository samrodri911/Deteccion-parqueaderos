"""Cálculo y validación integral de homografía para cámaras fijas.

IMPORTANTE:
    La homografía solo es válida para puntos pertenecientes al **plano del suelo**
    del parqueadero. Los puntos de referencia nunca deben marcarse sobre techos,
    paredes u objetos elevados.
"""

from collections.abc import Sequence
from itertools import combinations
import logging

import cv2
import numpy as np

from app.calibration.calibration_models import (
    CalibrationStatus,
    CameraCalibration,
    ReferencePlaneSpec,
)
from app.common.enums import CoordinateSystem
from app.common.exceptions import CalibrationError

logger = logging.getLogger(__name__)

_MIN_CORRESPONDENCES = 4
_DUPLICATE_EPS = 1e-4
_TRIANGLE_AREA_EPS = 1.0  # en unidades² / px² según corresponda
_HOMOGENEOUS_W_EPS = 1e-9
_DETERMINANT_EPS = 1e-12
_INVERSE_ATOL = 1e-4


def _to_points_array(points: Sequence[tuple[float, float]], label: str) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CalibrationError(
            f"{label} debe tener forma (N, 2) (recibido: {arr.shape})."
        )
    if not np.all(np.isfinite(arr)):
        raise CalibrationError(f"{label} contiene valores no finitos (NaN/Inf).")
    return arr


def _has_duplicate_points(points: np.ndarray, eps: float = _DUPLICATE_EPS) -> bool:
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if float(np.linalg.norm(points[i] - points[j])) <= eps:
                return True
    return False


def _triangle_double_area(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    return float(
        abs((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1]))
    )


def _validate_non_degenerate(points: np.ndarray, label: str, min_area: float) -> None:
    if len(points) == 4:
        for idx_a, idx_b, idx_c in combinations(range(4), 3):
            if _triangle_double_area(points[idx_a], points[idx_b], points[idx_c]) <= min_area:
                raise CalibrationError(
                    f"Configuración degenerada en {label}: los puntos ({idx_a}, {idx_b}, {idx_c}) son colineales."
                )
        return

    hull = cv2.convexHull(points.astype(np.float32))
    hull_area = float(cv2.contourArea(hull))
    if hull_area <= min_area:
        raise CalibrationError(
            f"Configuración degenerada en {label}: área del casco convexo insuficiente ({hull_area:.4f})."
        )


def _signed_turn_signs(quad: np.ndarray, label: str) -> list[int]:
    """Calcula el signo del producto cruz en cada esquina de un cuadrilátero ordenado."""
    signs: list[int] = []
    for i in range(4):
        p0 = quad[i]
        p1 = quad[(i + 1) % 4]
        p2 = quad[(i + 2) % 4]
        v1 = p1 - p0
        v2 = p2 - p1
        cross = float(v1[0] * v2[1] - v1[1] * v2[0])
        if abs(cross) <= 1e-6:
            raise CalibrationError(
                f"Configuración degenerada en {label}: ángulo plano en el vértice {(i + 1) % 4}."
            )
        signs.append(1 if cross > 0 else -1)
    return signs


def _validate_quad_orientation_and_convexity(
    img_px: np.ndarray,
    plane_arr: np.ndarray,
    camera_id: str,
) -> None:
    """Verifica convexidad estricta y orientación consistente (sin reflejo ni cruces)."""
    img_signs = _signed_turn_signs(img_px, f"[{camera_id}] image_points")
    plane_signs = _signed_turn_signs(plane_arr, f"[{camera_id}] plane_points")

    if len(set(img_signs)) != 1:
        raise CalibrationError(
            f"[{camera_id}] image_points no forma un cuadrilátero convexo ordenado "
            "(posible orden cruzado tipo 'moño' o vértice cóncavo)."
        )
    if len(set(plane_signs)) != 1:
        raise CalibrationError(
            f"[{camera_id}] plane_points no forma un cuadrilátero convexo ordenado "
            "(posible orden cruzado tipo 'moño' o vértice cóncavo)."
        )
    if img_signs[0] != plane_signs[0]:
        raise CalibrationError(
            f"[{camera_id}] Orientación incompatible entre image_points y plane_points "
            "(posible reflejo especular o inversión de ejes)."
        )


def _project_homogeneous(matrix: np.ndarray, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ones = np.ones((len(points), 1), dtype=np.float64)
    hom = np.hstack((points, ones))
    proj = (matrix @ hom.T).T
    w = proj[:, 2]
    if np.any(np.abs(w) < _HOMOGENEOUS_W_EPS) or not np.all(np.isfinite(proj)):
        raise CalibrationError(
            "La homografía produjo coordenadas homogéneas degeneradas (w ≈ 0 o no finitas)."
        )
    xy = proj[:, :2] / w[:, None]
    if not np.all(np.isfinite(xy)):
        raise CalibrationError(
            "La homografía produjo coordenadas proyectadas no finitas (NaN/Inf)."
        )
    return xy, w


def calibrate_camera(
    camera_id: str,
    reference_resolution: tuple[int, int],
    image_points: Sequence[tuple[float, float]],
    plane_points: Sequence[tuple[float, float]],
    plane_spec: ReferencePlaneSpec,
    input_coordinate_system: CoordinateSystem = CoordinateSystem.IMAGE_PIXELS,
    method: str = "auto",
    ransac_reproj_threshold: float = 3.0,
    max_condition_number: float = 1e8,
    warn_condition_number: float = 1e6,
    max_reprojection_error_px: float = 15.0,
    warn_reprojection_error_px: float = 5.0,
    notes: str = "",
    validation_image_points: Sequence[tuple[float, float]] | None = None,
    validation_plane_points: Sequence[tuple[float, float]] | None = None,
) -> CameraCalibration:
    """Calcula y valida integralmente la homografía entre la imagen y el plano del suelo.

    Criterios de validación aplicados (no se limita al determinante):
        1. Mínimo 4 correspondencias finitas, sin duplicados y no degeneradas.
        2. Matriz finita y no singular (``|det(H)| > 1e-12``).
        3. Estabilidad numérica mediante número de condición ``cond(H)``.
        4. Existencia, finitud e identidad de la matriz inversa (``H @ H_inv ≈ I``).
        5. Ausencia de coordenadas homogéneas degeneradas (``|w| < 1e-9``).
        6. Error de reproyección medio y máximo tanto en el plano como en la imagen.
    """
    ref_w, ref_h = reference_resolution
    if ref_w <= 0 or ref_h <= 0:
        raise CalibrationError(
            f"[{camera_id}] reference_resolution inválida: {reference_resolution}."
        )
    if input_coordinate_system not in (
        CoordinateSystem.IMAGE_PIXELS,
        CoordinateSystem.IMAGE_NORMALIZED,
    ):
        raise CalibrationError(
            f"[{camera_id}] input_coordinate_system inválido: {input_coordinate_system}."
        )

    img_arr_in = _to_points_array(image_points, f"[{camera_id}] image_points")
    plane_arr = _to_points_array(plane_points, f"[{camera_id}] plane_points")

    if len(img_arr_in) != len(plane_arr):
        raise CalibrationError(
            f"[{camera_id}] image_points ({len(img_arr_in)}) y plane_points ({len(plane_arr)}) "
            "deben tener la misma longitud."
        )
    if len(img_arr_in) < _MIN_CORRESPONDENCES:
        raise CalibrationError(
            f"[{camera_id}] Se requieren al menos {_MIN_CORRESPONDENCES} correspondencias "
            f"(recibidas: {len(img_arr_in)})."
        )

    if input_coordinate_system == CoordinateSystem.IMAGE_NORMALIZED:
        if np.any(img_arr_in < 0.0) or np.any(img_arr_in > 1.0):
            raise CalibrationError(
                f"[{camera_id}] image_points normalizados deben estar dentro de [0, 1]."
            )
        img_norm = img_arr_in
        img_px = np.column_stack((img_norm[:, 0] * ref_w, img_norm[:, 1] * ref_h))
    else:
        img_px = img_arr_in
        img_norm = np.column_stack((img_px[:, 0] / ref_w, img_px[:, 1] / ref_h))

    if _has_duplicate_points(img_px, eps=_DUPLICATE_EPS):
        raise CalibrationError(f"[{camera_id}] image_points contiene puntos duplicados.")
    if _has_duplicate_points(plane_arr, eps=_DUPLICATE_EPS):
        raise CalibrationError(f"[{camera_id}] plane_points contiene puntos duplicados.")

    _validate_non_degenerate(img_px, f"[{camera_id}] image_points", min_area=_TRIANGLE_AREA_EPS)
    plane_min_area = 1e-4 if np.max(np.abs(plane_arr)) < 50.0 else _TRIANGLE_AREA_EPS
    _validate_non_degenerate(plane_arr, f"[{camera_id}] plane_points", min_area=plane_min_area)

    if len(img_px) == 4:
        _validate_quad_orientation_and_convexity(img_px, plane_arr, camera_id)

    # Validar puntos de validación independientes (sin usarlos para estimar H).
    val_img_norm: np.ndarray | None = None
    val_img_px: np.ndarray | None = None
    val_plane_arr: np.ndarray | None = None
    if (validation_image_points is None) != (validation_plane_points is None):
        raise CalibrationError(
            f"[{camera_id}] Debe proporcionar ambos validation_image_points y "
            "validation_plane_points, o ninguno."
        )
    if validation_image_points is not None and validation_plane_points is not None:
        if len(validation_image_points) == 0:
            raise CalibrationError(
                f"[{camera_id}] Los puntos de validación no pueden estar vacíos."
            )
        val_in = _to_points_array(validation_image_points, f"[{camera_id}] validation_image_points")
        val_plane_arr = _to_points_array(validation_plane_points, f"[{camera_id}] validation_plane_points")
        if len(val_in) != len(val_plane_arr):
            raise CalibrationError(
                f"[{camera_id}] validation_image_points ({len(val_in)}) y "
                f"validation_plane_points ({len(val_plane_arr)}) deben tener la misma longitud."
            )
        if input_coordinate_system == CoordinateSystem.IMAGE_NORMALIZED:
            if np.any(val_in < 0.0) or np.any(val_in > 1.0):
                raise CalibrationError(
                    f"[{camera_id}] validation_image_points normalizados deben estar dentro de [0, 1]."
                )
            val_img_norm = val_in
            val_img_px = np.column_stack((val_img_norm[:, 0] * ref_w, val_img_norm[:, 1] * ref_h))
        else:
            val_img_px = val_in
            val_img_norm = np.column_stack((val_img_px[:, 0] / ref_w, val_img_px[:, 1] / ref_h))

        for v_idx, v_pt in enumerate(val_img_px):
            for c_idx, c_pt in enumerate(img_px):
                if float(np.linalg.norm(v_pt - c_pt)) <= _DUPLICATE_EPS:
                    raise CalibrationError(
                        f"[{camera_id}] El punto de validación V{v_idx + 1} coincide con el punto "
                        f"de calibración P{c_idx + 1}; los puntos de validación deben ser independientes."
                    )

    if len(img_px) == 4 and method in ("auto", "exact"):
        h_raw = cv2.getPerspectiveTransform(
            img_px.astype(np.float32),
            plane_arr.astype(np.float32),
        )
    else:
        cv_method = cv2.RANSAC if method == "ransac" else 0
        h_raw, _mask = cv2.findHomography(
            img_px,
            plane_arr,
            method=cv_method,
            ransacReprojThreshold=ransac_reproj_threshold,
        )

    if h_raw is None:
        raise CalibrationError(
            f"[{camera_id}] OpenCV no pudo estimar una homografía válida."
        )

    h_mat = np.asarray(h_raw, dtype=np.float64)
    if h_mat.shape != (3, 3) or not np.all(np.isfinite(h_mat)):
        raise CalibrationError(
            f"[{camera_id}] La matriz de homografía contiene valores no finitos."
        )

    det_h = float(np.linalg.det(h_mat))
    if abs(det_h) <= _DETERMINANT_EPS:
        raise CalibrationError(
            f"[{camera_id}] La matriz de homografía es singular (det={det_h:.3e})."
        )

    # Normalizar escala de H respecto a H[2,2] si es no nulo para un cond(H) comparable.
    if abs(h_mat[2, 2]) > _HOMOGENEOUS_W_EPS:
        h_mat = h_mat / h_mat[2, 2]

    cond = float(np.linalg.cond(h_mat))
    if not np.isfinite(cond) or cond > max_condition_number:
        raise CalibrationError(
            f"[{camera_id}] Homografía numéricamente inestable (cond={cond:.2e} > {max_condition_number:.2e})."
        )

    try:
        h_inv = np.linalg.inv(h_mat)
    except np.linalg.LinAlgError as exc:
        raise CalibrationError(
            f"[{camera_id}] No se pudo invertir la matriz de homografía: {exc}"
        ) from exc

    if not np.all(np.isfinite(h_inv)):
        raise CalibrationError(
            f"[{camera_id}] La matriz inversa de homografía contiene valores no finitos."
        )

    product = h_mat @ h_inv
    if not np.allclose(product, np.eye(3), atol=_INVERSE_ATOL):
        max_dev = float(np.max(np.abs(product - np.eye(3))))
        raise CalibrationError(
            f"[{camera_id}] Verificación H @ H_inv ≈ I falló (desviación máx={max_dev:.3e})."
        )

    # Validar proyección directa e inversa y calcular errores de reproyección.
    proj_plane, w_plane = _project_homogeneous(h_mat, img_px)
    if np.any(w_plane <= 0):
        raise CalibrationError(
            f"[{camera_id}] La homografía invierte la profundidad (w <= 0) en los puntos de calibración."
        )

    proj_img, w_img = _project_homogeneous(h_inv, plane_arr)
    if np.any(w_img <= 0):
        raise CalibrationError(
            f"[{camera_id}] La homografía inversa produce w <= 0 en los puntos del plano."
        )

    err_plane = np.linalg.norm(proj_plane - plane_arr, axis=1)
    err_img = np.linalg.norm(proj_img - img_px, axis=1)
    err_plane_mean = float(np.mean(err_plane))
    err_plane_max = float(np.max(err_plane))
    err_img_mean = float(np.mean(err_img))
    err_img_max = float(np.max(err_img))

    if err_img_max > max_reprojection_error_px:
        raise CalibrationError(
            f"[{camera_id}] Error de reproyección en imagen excesivo "
            f"(máx={err_img_max:.2f}px > {max_reprojection_error_px:.2f}px)."
        )

    warnings: list[str] = []
    if cond > warn_condition_number:
        msg = (
            f"Número de condición elevado (cond={cond:.2e}); revise la distribución "
            "de los puntos de calibración en el suelo."
        )
        warnings.append(msg)
        logger.warning("[%s] %s", camera_id, msg)

    if err_img_max > warn_reprojection_error_px:
        msg = (
            f"Error de reproyección en imagen elevado (medio={err_img_mean:.2f}px, "
            f"máx={err_img_max:.2f}px)."
        )
        warnings.append(msg)
        logger.warning("[%s] %s", camera_id, msg)

    # Evaluación independiente fuera de muestra sobre puntos de validación.
    val_err_plane_mean: float | None = None
    val_err_plane_max: float | None = None
    val_err_img_mean: float | None = None
    val_err_img_max: float | None = None

    if val_img_px is not None and val_plane_arr is not None:
        v_proj_plane, v_w_plane = _project_homogeneous(h_mat, val_img_px)
        if np.any(v_w_plane <= 0):
            raise CalibrationError(
                f"[{camera_id}] La homografía invierte la profundidad (w <= 0) en puntos de validación."
            )
        v_proj_img, v_w_img = _project_homogeneous(h_inv, val_plane_arr)
        if np.any(v_w_img <= 0):
            raise CalibrationError(
                f"[{camera_id}] La homografía inversa produce w <= 0 en puntos de validación."
            )
        v_err_plane = np.linalg.norm(v_proj_plane - val_plane_arr, axis=1)
        v_err_img = np.linalg.norm(v_proj_img - val_img_px, axis=1)
        val_err_plane_mean = float(np.mean(v_err_plane))
        val_err_plane_max = float(np.max(v_err_plane))
        val_err_img_mean = float(np.mean(v_err_img))
        val_err_img_max = float(np.max(v_err_img))

        if val_err_img_max > warn_reprojection_error_px:
            msg = (
                f"Error de validación independiente elevado (medio={val_err_img_mean:.2f}px, "
                f"máx={val_err_img_max:.2f}px)."
            )
            warnings.append(msg)
            logger.warning("[%s] %s", camera_id, msg)
    elif len(img_px) == 4:
        msg = (
            "Calibración exacta de 4 puntos sin puntos de validación independientes: "
            "el error interno (~0 px) no mide precisión fuera de muestra."
        )
        warnings.append(msg)
        logger.warning("[%s] %s", camera_id, msg)

    logger.info(
        "Cámara calibrada | camera_id=%s | puntos=%d | validacion=%d | unidad=%s | cond=%.2e | "
        "reproj_img=(mean=%.2fpx, max=%.2fpx) | val_img=(mean=%s, max=%s)",
        camera_id,
        len(img_px),
        len(val_img_px) if val_img_px is not None else 0,
        plane_spec.unit.value,
        cond,
        err_img_mean,
        err_img_max,
        f"{val_err_img_mean:.2f}px" if val_err_img_mean is not None else "N/A",
        f"{val_err_img_max:.2f}px" if val_err_img_max is not None else "N/A",
    )

    return CameraCalibration(
        camera_id=camera_id,
        reference_resolution=(int(ref_w), int(ref_h)),
        image_points_normalized=tuple((float(x), float(y)) for x, y in img_norm),
        plane_points=tuple((float(x), float(y)) for x, y in plane_arr),
        plane_spec=plane_spec,
        homography_matrix=h_mat,
        inverse_homography_matrix=h_inv,
        reprojection_error_plane_mean=err_plane_mean,
        reprojection_error_plane_max=err_plane_max,
        reprojection_error_image_mean=err_img_mean,
        reprojection_error_image_max=err_img_max,
        condition_number=cond,
        status=CalibrationStatus.VALID,
        warnings=tuple(warnings),
        notes=notes,
        validation_image_points_normalized=(
            tuple((float(x), float(y)) for x, y in val_img_norm)
            if val_img_norm is not None
            else ()
        ),
        validation_plane_points=(
            tuple((float(x), float(y)) for x, y in val_plane_arr)
            if val_plane_arr is not None
            else ()
        ),
        validation_error_plane_mean=val_err_plane_mean,
        validation_error_plane_max=val_err_plane_max,
        validation_error_image_mean=val_err_img_mean,
        validation_error_image_max=val_err_img_max,
    )
