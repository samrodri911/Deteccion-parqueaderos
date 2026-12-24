"""Transformación de perspectiva para generar una vista superior aproximada del suelo."""

from collections.abc import Sequence

import cv2
import numpy as np

from app.calibration.calibration_models import CameraCalibration
from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import CalibrationError


class PerspectiveTransformer:
    """Genera vistas superiores aproximadas del plano del suelo usando ``cv2.warpPerspective``.

    Nota: la vista superior representa únicamente el plano calibrado del suelo;
    los objetos elevados (vehículos, postes, paredes) se distorsionan por paralaje
    y las oclusiones físicas no se eliminan.
    """

    def __init__(self, calibration: CameraCalibration) -> None:
        if not calibration.is_valid:
            raise CalibrationError(
                f"[{calibration.camera_id}] La calibración no es válida para transformar perspectiva."
            )
        self.calibration = calibration
        self.mapper = CoordinateMapper(calibration)
        self._warp_matrix_cache: dict[tuple[tuple[int, int], tuple[int, int]], np.ndarray] = {}

    def _resolve_output_size(self, output_size: tuple[int, int] | None) -> tuple[int, int]:
        if output_size is None:
            return self.calibration.plane_spec.canvas_size
        out_w, out_h = output_size
        if out_w <= 0 or out_h <= 0:
            raise CalibrationError(f"output_size inválido: {output_size}.")
        return (int(out_w), int(out_h))

    def _get_warp_matrix(
        self,
        input_resolution: tuple[int, int],
        output_size: tuple[int, int],
    ) -> np.ndarray:
        key = (input_resolution, output_size)
        cached = self._warp_matrix_cache.get(key)
        if cached is not None:
            return cached

        ref_w, ref_h = self.calibration.reference_resolution
        in_w, in_h = input_resolution
        out_w, out_h = output_size
        spec = self.calibration.plane_spec

        scale_in = np.diag([ref_w / in_w, ref_h / in_h, 1.0])
        scale_out = np.diag([out_w / spec.output_width, out_h / spec.output_height, 1.0])
        assert self.calibration.homography_matrix is not None
        warp_mat = scale_out @ self.calibration.homography_matrix @ scale_in
        self._warp_matrix_cache[key] = warp_mat
        return warp_mat

    def warp_image(
        self,
        image: np.ndarray,
        output_size: tuple[int, int] | None = None,
    ) -> np.ndarray:
        """Transforma una imagen al plano superior aproximado."""
        if image is None or image.size == 0 or image.ndim not in (2, 3):
            raise CalibrationError("Imagen inválida para warpPerspective.")
        in_h, in_w = image.shape[:2]
        out_w, out_h = self._resolve_output_size(output_size)
        warp_mat = self._get_warp_matrix((in_w, in_h), (out_w, out_h))
        return cv2.warpPerspective(image, warp_mat, (out_w, out_h))

    def plane_point_to_canvas(
        self,
        point: tuple[float, float],
        output_size: tuple[int, int] | None = None,
    ) -> tuple[float, float]:
        """Escala un punto en unidades del plano de referencia a píxeles del canvas superior."""
        out_w, out_h = self._resolve_output_size(output_size)
        spec = self.calibration.plane_spec
        return (
            point[0] * (out_w / spec.output_width),
            point[1] * (out_h / spec.output_height),
        )

    def project_polygon_to_canvas(
        self,
        polygon_normalized: Sequence[tuple[float, float]],
        output_size: tuple[int, int] | None = None,
        camera_id: str | None = None,
    ) -> list[tuple[float, float]]:
        """Deriva los vértices de un espacio en píxeles de la vista superior."""
        plane_poly = self.mapper.transform_polygon_normalized(
            polygon_normalized,
            camera_id=camera_id,
        )
        return [self.plane_point_to_canvas(pt, output_size=output_size) for pt in plane_poly]
