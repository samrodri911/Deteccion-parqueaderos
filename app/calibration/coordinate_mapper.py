"""Conversión de coordenadas, proyección de polígonos y de TrackedVehicle."""

from collections.abc import Sequence
import logging

import numpy as np

from app.calibration.calibration_models import CameraCalibration
from app.common.exceptions import CalibrationError
from app.geometry.parking_space import (
    EstimatedContactPoint,
    ProjectedVehicle,
    UnprojectableVehicle,
    VehicleProjectionBatch,
)
from app.tracking.tracking_models import TrackedVehicle

logger = logging.getLogger(__name__)

_HOMOGENEOUS_W_EPS = 1e-9


def _build_estimated_contact_candidates(
    bbox: tuple[float, float, float, float],
) -> list[tuple[str, str, tuple[float, float], float]]:
    """Genera 5 estimaciones de contacto con el suelo a partir del bounding box 2D.

    Incluye 3 muestras sobre el borde inferior (25%, 50%, 75%) y 2 muestras
    ligeramente retraídas en la banda inferior (12% de altura) con pesos de
    fiabilidad relativos.
    """
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    h = y2 - y1
    return [
        ("bottom_left_25", "bbox_bottom_edge", (x1 + 0.25 * w, y2), 0.8),
        ("bottom_center", "bbox_bottom_edge", (x1 + 0.50 * w, y2), 1.0),
        ("bottom_right_75", "bbox_bottom_edge", (x1 + 0.75 * w, y2), 0.8),
        ("lower_band_left_35", "bbox_lower_inset", (x1 + 0.35 * w, y2 - 0.12 * h), 0.6),
        ("lower_band_right_65", "bbox_lower_inset", (x1 + 0.65 * w, y2 - 0.12 * h), 0.6),
    ]


def _as_points_array(points: Sequence[tuple[float, float]]) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == 2:
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise CalibrationError(f"Se esperaban puntos con forma (N, 2), recibido: {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise CalibrationError("Las coordenadas de entrada contienen valores no finitos.")
    return arr


def normalized_to_pixels(
    points: Sequence[tuple[float, float]],
    resolution: tuple[int, int],
) -> list[tuple[float, float]]:
    """Convierte puntos normalizados ``[0, 1]`` a píxeles de ``resolution``."""
    width, height = resolution
    if width <= 0 or height <= 0:
        raise CalibrationError(f"Resolución inválida: {resolution}.")
    arr = _as_points_array(points)
    if len(arr) == 0:
        return []
    scaled = arr * np.array([float(width), float(height)], dtype=np.float64)
    return [(float(x), float(y)) for x, y in scaled]


def pixels_to_normalized(
    points: Sequence[tuple[float, float]],
    resolution: tuple[int, int],
) -> list[tuple[float, float]]:
    """Convierte puntos en píxeles de ``resolution`` a coordenadas normalizadas ``[0, 1]``."""
    width, height = resolution
    if width <= 0 or height <= 0:
        raise CalibrationError(f"Resolución inválida: {resolution}.")
    arr = _as_points_array(points)
    if len(arr) == 0:
        return []
    norm = arr / np.array([float(width), float(height)], dtype=np.float64)
    return [(float(x), float(y)) for x, y in norm]


def _apply_homography(matrix: np.ndarray, points: np.ndarray) -> list[tuple[float, float]]:
    if len(points) == 0:
        return []
    ones = np.ones((len(points), 1), dtype=np.float64)
    hom = np.hstack((points, ones))
    proj = (matrix @ hom.T).T
    w = proj[:, 2]
    if not np.all(np.isfinite(proj)) or np.any(w <= _HOMOGENEOUS_W_EPS):
        raise CalibrationError(
            "Transformación degenerada: punto sobre o detrás de la línea de horizonte "
            "(denominador homogéneo w <= 0) o valor no finito."
        )
    xy = proj[:, :2] / w[:, None]
    if not np.all(np.isfinite(xy)):
        raise CalibrationError("La transformación produjo coordenadas no finitas.")
    return [(float(x), float(y)) for x, y in xy]


class CoordinateMapper:
    """Reutiliza matrices de homografía cacheadas para mapear puntos, polígonos y vehículos."""

    def __init__(
        self,
        calibration: CameraCalibration,
        aspect_ratio_tolerance: float = 0.01,
    ) -> None:
        if not calibration.is_valid:
            raise CalibrationError(
                f"[{calibration.camera_id}] La calibración no es válida (estado={calibration.status.value})."
            )
        assert calibration.homography_matrix is not None
        assert calibration.inverse_homography_matrix is not None

        self.calibration = calibration
        self.aspect_ratio_tolerance = aspect_ratio_tolerance
        self._h_ref = calibration.homography_matrix.astype(np.float64, copy=True)
        self._h_inv_ref = calibration.inverse_homography_matrix.astype(np.float64, copy=True)
        self._h_cache: dict[tuple[int, int], np.ndarray] = {
            calibration.reference_resolution: self._h_ref
        }
        self._h_inv_cache: dict[tuple[int, int], np.ndarray] = {
            calibration.reference_resolution: self._h_inv_ref
        }
        self._warned_resolutions: set[tuple[int, int]] = set()

    def _check_aspect_ratio(self, resolution: tuple[int, int]) -> None:
        ref_w, ref_h = self.calibration.reference_resolution
        cur_w, cur_h = resolution
        if cur_w <= 0 or cur_h <= 0:
            raise CalibrationError(
                f"[{self.calibration.camera_id}] Resolución inválida: {resolution}."
            )
        if resolution == self.calibration.reference_resolution or resolution in self._warned_resolutions:
            return

        ref_ar = ref_w / ref_h
        cur_ar = cur_w / cur_h
        rel_diff = abs(cur_ar - ref_ar) / ref_ar
        if rel_diff > self.aspect_ratio_tolerance:
            logger.warning(
                "Cambio de relación de aspecto detectado | camera_id=%s | ref=%s (%.3f) | "
                "actual=%s (%.3f) | diff=%.1f%% — revise la calibración y los polígonos.",
                self.calibration.camera_id,
                self.calibration.reference_resolution,
                ref_ar,
                resolution,
                cur_ar,
                rel_diff * 100.0,
            )
            self._warned_resolutions.add(resolution)

    def _get_forward_matrix(self, frame_resolution: tuple[int, int]) -> np.ndarray:
        self._check_aspect_ratio(frame_resolution)
        cached = self._h_cache.get(frame_resolution)
        if cached is not None:
            return cached

        ref_w, ref_h = self.calibration.reference_resolution
        cur_w, cur_h = frame_resolution
        scale_to_ref = np.diag([ref_w / cur_w, ref_h / cur_h, 1.0])
        h_scaled = self._h_ref @ scale_to_ref
        self._h_cache[frame_resolution] = h_scaled
        return h_scaled

    def _get_inverse_matrix(self, frame_resolution: tuple[int, int]) -> np.ndarray:
        self._check_aspect_ratio(frame_resolution)
        cached = self._h_inv_cache.get(frame_resolution)
        if cached is not None:
            return cached

        ref_w, ref_h = self.calibration.reference_resolution
        cur_w, cur_h = frame_resolution
        scale_to_cur = np.diag([cur_w / ref_w, cur_h / ref_h, 1.0])
        h_inv_scaled = scale_to_cur @ self._h_inv_ref
        self._h_inv_cache[frame_resolution] = h_inv_scaled
        return h_inv_scaled

    def image_to_plane(
        self,
        points: Sequence[tuple[float, float]],
        frame_resolution: tuple[int, int] | None = None,
    ) -> list[tuple[float, float]]:
        """Proyecta puntos en píxeles de imagen al plano de referencia."""
        res = frame_resolution if frame_resolution is not None else self.calibration.reference_resolution
        h_mat = self._get_forward_matrix(res)
        return _apply_homography(h_mat, _as_points_array(points))

    def plane_to_image(
        self,
        points: Sequence[tuple[float, float]],
        frame_resolution: tuple[int, int] | None = None,
    ) -> list[tuple[float, float]]:
        """Proyecta puntos del plano de referencia de vuelta a píxeles de imagen."""
        res = frame_resolution if frame_resolution is not None else self.calibration.reference_resolution
        h_inv = self._get_inverse_matrix(res)
        return _apply_homography(h_inv, _as_points_array(points))

    def transform_polygon_normalized(
        self,
        polygon_normalized: Sequence[tuple[float, float]],
        camera_id: str | None = None,
    ) -> list[tuple[float, float]]:
        """Proyecta un polígono normalizado al plano de referencia derivándolo de la calibración."""
        if camera_id is not None and camera_id != self.calibration.camera_id:
            raise CalibrationError(
                f"El espacio pertenece a '{camera_id}', pero la calibración es de "
                f"'{self.calibration.camera_id}'."
            )
        ref_pixels = normalized_to_pixels(polygon_normalized, self.calibration.reference_resolution)
        return self.image_to_plane(ref_pixels, frame_resolution=self.calibration.reference_resolution)

    def transform_vehicle(self, vehicle: TrackedVehicle) -> ProjectedVehicle:
        """Proyecta ``vehicle.bottom_center`` al plano sin modificar ``TrackedVehicle``.

        Verifica estrictamente que la calibración sea válida, corresponda al mismo
        ``camera_id`` y que ``vehicle.frame_resolution`` sea válida.
        """
        if not self.calibration.is_valid:
            raise CalibrationError(
                f"[{self.calibration.camera_id}] No se puede proyectar vehículo con calibración inválida."
            )
        if vehicle.camera_id != self.calibration.camera_id:
            raise CalibrationError(
                f"camera_id incompatible: vehículo='{vehicle.camera_id}', "
                f"calibración='{self.calibration.camera_id}'."
            )
        cur_w, cur_h = vehicle.frame_resolution
        if cur_w <= 0 or cur_h <= 0:
            raise CalibrationError(
                f"[{vehicle.camera_id}] frame_resolution inválida en TrackedVehicle: {vehicle.frame_resolution}."
            )

        bottom_center = vehicle.bottom_center
        plane_pt = self.image_to_plane([bottom_center], frame_resolution=vehicle.frame_resolution)[0]
        spec = self.calibration.plane_spec
        within_bounds = (
            0.0 <= plane_pt[0] <= float(spec.output_width)
            and 0.0 <= plane_pt[1] <= float(spec.output_height)
        )

        # Estimaciones adicionales de contacto con el suelo (no son contacto físico comprobado).
        candidates = _build_estimated_contact_candidates(vehicle.bbox)
        h_mat = self._get_forward_matrix(vehicle.frame_resolution)
        est_points: list[EstimatedContactPoint] = []
        for label, region, img_pt, weight in candidates:
            try:
                proj_pt = _apply_homography(h_mat, _as_points_array([img_pt]))[0]
            except CalibrationError:
                continue
            pt_in_bounds = (
                0.0 <= proj_pt[0] <= float(spec.output_width)
                and 0.0 <= proj_pt[1] <= float(spec.output_height)
            )
            est_points.append(
                EstimatedContactPoint(
                    label=label,
                    source_region=region,
                    image_point=img_pt,
                    plane_point=proj_pt,
                    weight=weight,
                    within_plane_bounds=pt_in_bounds,
                )
            )

        projection_ratio = len(est_points) / float(len(candidates)) if candidates else 1.0
        if est_points:
            total_w = sum(p.weight for p in est_points)
            centroid_x = sum(p.plane_point[0] * p.weight for p in est_points) / total_w
            centroid_y = sum(p.plane_point[1] * p.weight for p in est_points) / total_w
            contact_centroid: tuple[float, float] | None = (float(centroid_x), float(centroid_y))
        else:
            contact_centroid = plane_pt

        return ProjectedVehicle(
            track_id=vehicle.track_id,
            camera_id=vehicle.camera_id,
            frame_id=vehicle.frame_id,
            timestamp=vehicle.timestamp,
            class_id=vehicle.class_id,
            class_name=vehicle.class_name,
            confidence=vehicle.confidence,
            frame_resolution=vehicle.frame_resolution,
            original_bbox=vehicle.bbox,
            original_bottom_center=bottom_center,
            plane_position=plane_pt,
            plane_unit=spec.unit,
            within_plane_bounds=within_bounds,
            estimated_ground_contact_points=tuple(est_points),
            estimated_contact_centroid_plane=contact_centroid,
            contact_projection_ratio=projection_ratio,
        )

    def project_vehicles(self, vehicles: Sequence[TrackedVehicle]) -> VehicleProjectionBatch:
        """Proyecta un lote de vehículos registrando explícitamente los no proyectables.

        Los errores de configuración (calibración inválida, ``camera_id`` incompatible
        o resolución inválida) siguen lanzando ``CalibrationError``.
        """
        if not self.calibration.is_valid:
            raise CalibrationError(
                f"[{self.calibration.camera_id}] No se pueden proyectar vehículos con calibración inválida."
            )

        projected: list[ProjectedVehicle] = []
        unprojectable: list[UnprojectableVehicle] = []

        for vehicle in vehicles:
            if vehicle.camera_id != self.calibration.camera_id:
                raise CalibrationError(
                    f"camera_id incompatible: vehículo='{vehicle.camera_id}', "
                    f"calibración='{self.calibration.camera_id}'."
                )
            cur_w, cur_h = vehicle.frame_resolution
            if cur_w <= 0 or cur_h <= 0:
                raise CalibrationError(
                    f"[{vehicle.camera_id}] frame_resolution inválida en TrackedVehicle: {vehicle.frame_resolution}."
                )
            try:
                projected.append(self.transform_vehicle(vehicle))
            except CalibrationError as exc:
                logger.debug(
                    "Vehículo no proyectable sobre el plano | camera_id=%s | track_id=%d | motivo=%s",
                    vehicle.camera_id,
                    vehicle.track_id,
                    exc,
                )
                unprojectable.append(
                    UnprojectableVehicle(
                        track_id=vehicle.track_id,
                        camera_id=vehicle.camera_id,
                        frame_id=vehicle.frame_id,
                        timestamp=vehicle.timestamp,
                        class_id=vehicle.class_id,
                        class_name=vehicle.class_name,
                        confidence=vehicle.confidence,
                        frame_resolution=vehicle.frame_resolution,
                        original_bbox=vehicle.bbox,
                        reason=str(exc),
                    )
                )

        return VehicleProjectionBatch(
            projected=tuple(projected),
            unprojectable=tuple(unprojectable),
        )

    def try_transform_vehicle(self, vehicle: TrackedVehicle) -> ProjectedVehicle | None:
        """Proyecta un vehículo retornando ``None`` si cae sobre/detrás del horizonte (``w <= 0``).

        Los errores de configuración (``camera_id`` incompatible o calibración inválida)
        siguen lanzando ``CalibrationError`` explícitamente.
        """
        if not self.calibration.is_valid:
            raise CalibrationError(
                f"[{self.calibration.camera_id}] No se puede proyectar vehículo con calibración inválida."
            )
        if vehicle.camera_id != self.calibration.camera_id:
            raise CalibrationError(
                f"camera_id incompatible: vehículo='{vehicle.camera_id}', "
                f"calibración='{self.calibration.camera_id}'."
            )
        cur_w, cur_h = vehicle.frame_resolution
        if cur_w <= 0 or cur_h <= 0:
            raise CalibrationError(
                f"[{vehicle.camera_id}] frame_resolution inválida en TrackedVehicle: {vehicle.frame_resolution}."
            )
        try:
            return self.transform_vehicle(vehicle)
        except CalibrationError as exc:
            logger.debug(
                "Vehículo no proyectable sobre el plano | camera_id=%s | track_id=%d | motivo=%s",
                vehicle.camera_id,
                vehicle.track_id,
                exc,
            )
            return None
