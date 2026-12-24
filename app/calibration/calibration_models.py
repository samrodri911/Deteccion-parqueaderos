"""Modelos de calibración y plano de referencia por cámara.

Este módulo no importa OpenCV para mantener los contratos desacoplados.
"""

from dataclasses import dataclass
from enum import Enum

import numpy as np

from app.common.enums import PlaneUnit
from app.common.exceptions import CalibrationError


class CalibrationStatus(str, Enum):
    """Estado de validez de la calibración de una cámara."""

    VALID = "valid"
    INVALID = "invalid"
    UNCALIBRATED = "uncalibrated"


@dataclass(frozen=True)
class ReferencePlaneSpec:
    """Especificación explícita del plano de referencia destino.

    Convención por defecto:
        - ``origin = "top_left"``: ``(0, 0)`` en la esquina superior izquierda.
        - Orientación: eje ``+X`` hacia la derecha, eje ``+Y`` hacia abajo.
        - ``unit = PlaneUnit.ARBITRARY`` cuando no existen medidas físicas reales;
          nunca asumir metros sin referencias métricas medidas del suelo.
        - ``pixels_per_unit`` escala coordenadas del plano a píxeles de canvas
          al generar la vista superior (p. ej. ``1.0`` para ``ARBITRARY`` o
          ``50.0`` px/m para ``METERS``).
    """

    output_width: int
    output_height: int
    unit: PlaneUnit = PlaneUnit.ARBITRARY
    origin: str = "top_left"
    pixels_per_unit: float = 1.0

    def __post_init__(self) -> None:
        if self.output_width <= 0 or self.output_height <= 0:
            raise CalibrationError(
                f"Dimensiones de plano inválidas: ({self.output_width}, {self.output_height})."
            )
        if self.pixels_per_unit <= 0 or not np.isfinite(self.pixels_per_unit):
            raise CalibrationError(
                f"pixels_per_unit debe ser finito y > 0 (recibido: {self.pixels_per_unit})."
            )
        if self.origin != "top_left":
            raise CalibrationError(
                f"Origen no soportado '{self.origin}'. Convención soportada: 'top_left'."
            )

    @property
    def canvas_size(self) -> tuple[int, int]:
        """Tamaño en píxeles ``(width_px, height_px)`` para la vista superior."""
        w = max(1, int(round(self.output_width * self.pixels_per_unit)))
        h = max(1, int(round(self.output_height * self.pixels_per_unit)))
        return (w, h)


def default_destination_quad(
    width: float,
    height: float,
) -> tuple[tuple[float, float], ...]:
    """Retorna los 4 vértices destino en orden horario: TL, TR, BR, BL."""
    return (
        (0.0, 0.0),
        (float(width), 0.0),
        (float(width), float(height)),
        (0.0, float(height)),
    )


def destination_quad_with_margin(
    inner_width: float,
    inner_height: float,
    margin_x: float = 0.0,
    margin_y: float = 0.0,
) -> tuple[tuple[float, float], ...]:
    """Retorna los 4 vértices destino (TL, TR, BR, BL) desplazados por un margen interior."""
    return (
        (float(margin_x), float(margin_y)),
        (float(margin_x + inner_width), float(margin_y)),
        (float(margin_x + inner_width), float(margin_y + inner_height)),
        (float(margin_x), float(margin_y + inner_height)),
    )


@dataclass(frozen=True)
class CameraCalibration:
    """Resultado completo e inmutable de la calibración de una cámara fija.

    Nota: la homografía modela exclusivamente la relación entre el plano del
    suelo del parqueadero y el plano de la imagen. No es una reconstrucción 3D.
    """

    camera_id: str
    reference_resolution: tuple[int, int]  # (width, height)
    image_points_normalized: tuple[tuple[float, float], ...]
    plane_points: tuple[tuple[float, float], ...]
    plane_spec: ReferencePlaneSpec
    homography_matrix: np.ndarray | None
    inverse_homography_matrix: np.ndarray | None
    reprojection_error_plane_mean: float | None = None
    reprojection_error_plane_max: float | None = None
    reprojection_error_image_mean: float | None = None
    reprojection_error_image_max: float | None = None
    condition_number: float | None = None
    status: CalibrationStatus = CalibrationStatus.UNCALIBRATED
    warnings: tuple[str, ...] = ()
    notes: str = ""
    validation_image_points_normalized: tuple[tuple[float, float], ...] = ()
    validation_plane_points: tuple[tuple[float, float], ...] = ()
    validation_error_plane_mean: float | None = None
    validation_error_plane_max: float | None = None
    validation_error_image_mean: float | None = None
    validation_error_image_max: float | None = None

    @property
    def is_valid(self) -> bool:
        """Indica si la calibración dispone de homografías directa e inversa válidas."""
        return (
            self.status == CalibrationStatus.VALID
            and self.homography_matrix is not None
            and self.inverse_homography_matrix is not None
        )
