"""Contratos de datos para seguimiento de vehículos.

Este módulo no importa OpenCV, PyTorch ni Ultralytics para mantener los objetos
de dominio totalmente independientes del tracker interno.
"""

from dataclasses import dataclass
from enum import Enum

from app.common.exceptions import ConfigurationError, TrackingError


class TrackState(str, Enum):
    """Estados reales mapeados desde ByteTrack (Tracked, Lost, Removed)."""

    ACTIVE = "active"
    LOST = "lost"
    REMOVED = "removed"


@dataclass(frozen=True)
class TrackerConfig:
    """Parámetros configurables para ByteTrack.

    Interpretación temporal:
        ``track_buffer`` se expresa en fotogramas equivalentes a 30 FPS
        (p. ej. ``30`` ≈ 1.0 s), y ``frame_rate`` representa la frecuencia
        EFECTIVA de actualizaciones por segundo
        (``source_fps / (frame_step * inference_interval)``).
        El adaptador convierte ambos parámetros una sola vez al límite
        interno de actualizaciones toleradas sin detección
        (``max(1, round((track_buffer / 30.0) * frame_rate))``).
    """

    track_high_thresh: float = 0.35
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.35
    match_thresh: float = 0.8
    track_buffer: int = 30
    frame_rate: float = 30.0
    fuse_score: bool = True

    def __post_init__(self) -> None:
        for name, value in (
            ("track_high_thresh", self.track_high_thresh),
            ("track_low_thresh", self.track_low_thresh),
            ("new_track_thresh", self.new_track_thresh),
            ("match_thresh", self.match_thresh),
        ):
            if not (0.0 < value <= 1.0):
                raise ConfigurationError(
                    f"{name} debe estar en (0, 1] (recibido: {value})."
                )
        if self.track_low_thresh >= self.track_high_thresh:
            raise ConfigurationError(
                "track_low_thresh debe ser menor que track_high_thresh."
            )
        if self.track_buffer < 1:
            raise ConfigurationError(
                f"track_buffer debe ser >= 1 (recibido: {self.track_buffer})."
            )
        if self.frame_rate <= 0:
            raise ConfigurationError(
                f"frame_rate debe ser > 0 (recibido: {self.frame_rate})."
            )


@dataclass(frozen=True)
class TrackedVehicle:
    """Vehículo seguido con identidad persistente dentro de una cámara/sesión.

    Conserva los datos necesarios para la calibración geométrica y homografía de
    la Fase 3: ``camera_id``, ``track_id``, ``timestamp``, ``frame_resolution``,
    ``bbox``, ``center`` y ``bottom_center`` (en píxeles del fotograma original).
    """

    track_id: int
    camera_id: str
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    frame_id: int
    timestamp: float
    frame_resolution: tuple[int, int]  # (orig_width, orig_height)
    track_state: TrackState

    def __post_init__(self) -> None:
        if self.track_id < 1:
            raise TrackingError(f"track_id inválido: {self.track_id}.")
        orig_w, orig_h = self.frame_resolution
        if orig_w <= 0 or orig_h <= 0:
            raise TrackingError(
                f"frame_resolution inválida: {self.frame_resolution}."
            )
        x1, y1, x2, y2 = self.bbox
        if not (0.0 <= x1 < x2 <= float(orig_w) and 0.0 <= y1 < y2 <= float(orig_h)):
            raise TrackingError(
                f"bbox inválida {self.bbox} para resolución {self.frame_resolution}."
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise TrackingError(
                f"confidence debe estar en [0, 1] (recibido: {self.confidence})."
            )

    @property
    def width(self) -> float:
        """Ancho de la caja delimitadora en píxeles."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        """Alto de la caja delimitadora en píxeles."""
        return self.bbox[3] - self.bbox[1]

    @property
    def center(self) -> tuple[float, float]:
        """Centro geométrico ``(cx, cy)`` en píxeles del fotograma original."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Punto inferior central ``((x1 + x2) / 2, y2)`` para proyección al suelo en Fase 3."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])


@dataclass(frozen=True)
class TrackedPedestrian:
    """Peatón/persona (COCO ID 0) seguido con identidad aislada de los vehículos.

    Nunca se mezcla con ``TrackedVehicle`` ni aporta evidencia de ocupación vehicular.
    """

    track_id: int
    camera_id: str
    confidence: float
    bbox: tuple[float, float, float, float]
    frame_id: int
    timestamp: float
    frame_resolution: tuple[int, int]  # (orig_width, orig_height)
    track_state: TrackState
    first_seen_timestamp: float
    dwell_seconds: float
    displacement_px: float
    speed_px_per_sec: float
    is_stationary: bool
    class_id: int = 0
    class_name: str = "person"

    def __post_init__(self) -> None:
        if self.track_id < 1:
            raise TrackingError(f"track_id de peatón inválido: {self.track_id}.")
        if self.class_id != 0:
            raise TrackingError(f"TrackedPedestrian requiere class_id=0 (recibido: {self.class_id}).")
        orig_w, orig_h = self.frame_resolution
        if orig_w <= 0 or orig_h <= 0:
            raise TrackingError(
                f"frame_resolution inválida: {self.frame_resolution}."
            )
        x1, y1, x2, y2 = self.bbox
        if not (0.0 <= x1 < x2 <= float(orig_w) and 0.0 <= y1 < y2 <= float(orig_h)):
            raise TrackingError(
                f"bbox inválida {self.bbox} para resolución {self.frame_resolution}."
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise TrackingError(
                f"confidence debe estar en [0, 1] (recibido: {self.confidence})."
            )

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])
