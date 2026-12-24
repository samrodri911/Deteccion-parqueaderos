"""Contratos de datos para fotogramas crudos y procesados.

Este módulo no importa OpenCV para facilitar su consumo en la Fase 2 (YOLO).
"""

from dataclasses import dataclass

import numpy as np

from app.common.enums import ColorSpace, SourceType


@dataclass(frozen=True)
class FrameTiming:
    """Tiempos de captura y procesamiento de un fotograma en milisegundos."""

    capture_ms: float
    processing_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        """Tiempo total transcurrido entre captura y fin de procesamiento."""
        return self.capture_ms + self.processing_ms


@dataclass(frozen=True)
class RawFrame:
    """Fotograma recién capturado desde una fuente de video."""

    camera_id: str
    source_name: str
    source_type: SourceType
    frame_id: int
    timestamp: float
    image: np.ndarray
    resolution: tuple[int, int]  # (width, height)
    capture_ms: float


@dataclass(frozen=True)
class ProcessedFrame:
    """Contrato de salida estable de la Fase 1 para futuros consumidores (Fase 2).

    Propiedad y mutabilidad de arrays NumPy:
        - ``original_image`` conserva siempre el fotograma BGR original capturado.
        - ``processed_image`` es siempre un buffer independiente de ``original_image``;
          modificar ``processed_image`` (por ejemplo, dibujar overlays o preprocesar
          para un modelo en Fase 2) nunca altera ``original_image``.
        - Ambos arrays son ``np.ndarray`` propiedad del consumidor una vez emitido
          el ``ProcessedFrame``; el pipeline no reutiliza esos buffers en frames
          posteriores.
    """

    camera_id: str
    source_name: str
    source_type: SourceType
    frame_id: int
    timestamp: float
    original_image: np.ndarray
    processed_image: np.ndarray
    original_resolution: tuple[int, int]  # (width, height)
    processed_resolution: tuple[int, int]  # (width, height)
    color_space: ColorSpace
    timing: FrameTiming
