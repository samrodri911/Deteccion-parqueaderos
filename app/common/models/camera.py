"""Modelos de configuración y metadatos de fuentes de video.

Este módulo no importa OpenCV para mantener los contratos desacoplados.
"""

from dataclasses import dataclass

from app.common.enums import CameraStatus, SourceType
from app.common.exceptions import ConfigurationError


@dataclass(frozen=True)
class CameraConfig:
    """Configuración declarativa de una fuente de captura."""

    camera_id: str
    name: str
    source: str | int
    source_type: SourceType
    frame_step: int = 1
    target_fps: float | None = None
    pace_sleep: bool = False
    use_grab_skip: bool = True
    max_reconnect_attempts: int = 3
    reconnect_delay_seconds: float = 1.0

    def __post_init__(self) -> None:
        if not self.camera_id or not self.camera_id.strip():
            raise ConfigurationError("camera_id no puede estar vacío.")
        if not self.name or not self.name.strip():
            raise ConfigurationError(
                f"[{self.camera_id}] name no puede estar vacío."
            )
        if self.frame_step < 1:
            raise ConfigurationError(
                f"[{self.camera_id}] frame_step debe ser >= 1 (recibido: {self.frame_step})."
            )
        if self.target_fps is not None and self.target_fps <= 0:
            raise ConfigurationError(
                f"[{self.camera_id}] target_fps debe ser > 0 (recibido: {self.target_fps})."
            )
        if self.max_reconnect_attempts < 0:
            raise ConfigurationError(
                f"[{self.camera_id}] max_reconnect_attempts debe ser >= 0."
            )
        if self.reconnect_delay_seconds < 0:
            raise ConfigurationError(
                f"[{self.camera_id}] reconnect_delay_seconds debe ser >= 0."
            )


@dataclass
class VideoMetadata:
    """Metadatos técnicos separando valores declarados por OpenCV y medidos."""

    camera_id: str
    source_name: str
    source_type: SourceType

    # Valores declarados por el contenedor o backend de OpenCV (pueden faltar o ser inexactos).
    declared_width: int | None = None
    declared_height: int | None = None
    declared_fps: float | None = None
    declared_frame_count: int | None = None
    declared_duration_seconds: float | None = None

    # Valores medidos realmente durante la ejecución.
    measured_width: int | None = None
    measured_height: int | None = None
    measured_fps: float | None = None
    frames_read: int = 0
    frames_processed: int = 0
    frames_skipped: int = 0
    current_frame_pos: int | None = None
    status: CameraStatus = CameraStatus.IDLE

    @property
    def declared_resolution(self) -> tuple[int, int] | None:
        """Resolución declarada (width, height), si está disponible."""
        if self.declared_width is not None and self.declared_height is not None:
            return (self.declared_width, self.declared_height)
        return None

    @property
    def measured_resolution(self) -> tuple[int, int] | None:
        """Resolución medida (width, height) a partir del último frame válido."""
        if self.measured_width is not None and self.measured_height is not None:
            return (self.measured_width, self.measured_height)
        return None
