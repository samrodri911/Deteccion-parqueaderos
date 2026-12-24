"""Control de muestreo (frame_step), frecuencia (target_fps) y métricas reales."""

from collections.abc import Iterator
from dataclasses import dataclass
import logging
import time
from typing import Self

from app.camera.camera_source import BaseCameraSource
from app.common.exceptions import ConfigurationError
from app.common.models.camera import VideoMetadata
from app.common.models.frame import RawFrame

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReaderStats:
    """Resumen de métricas reales de captura y control de fotogramas."""

    camera_id: str
    frames_emitted: int
    frames_skipped_by_step: int
    frames_dropped_by_fps: int
    elapsed_seconds: float
    effective_fps: float
    mean_capture_ms: float


class FrameReader:
    """Lee fotogramas de una fuente aplicando muestreo y límite de frecuencia.

    Diferencia entre los dos mecanismos de control:
        - ``frame_step`` (muestreo por índice): emite exactamente 1 de cada ``N``
          fotogramas del origen (índices ``0, N, 2N, ...``), omitiendo los ``N-1``
          intermedios mediante ``source.skip_frame()``. Es determinista para videos
          locales.
        - ``target_fps`` (límite de frecuencia temporal): garantiza que el intervalo
          mínimo entre dos fotogramas emitidos sea al menos ``1.0 / target_fps``
          segundos (reloj monotónico).
            * Con ``pace_sleep=False`` (por defecto): si el siguiente fotograma
              llega antes de tiempo, se descarta para no acumular latencia (ideal
              para cámaras en vivo).
            * Con ``pace_sleep=True``: espera el tiempo restante con ``time.sleep``
              antes de emitir (útil para reproducir un video local a una cadencia
              controlada).

    Orden cuando ambos están configurados: primero se aplica ``frame_step`` y luego
    ``target_fps`` sobre los fotogramas resultantes.
    """

    def __init__(
        self,
        source: BaseCameraSource,
        frame_step: int | None = None,
        target_fps: float | None = None,
        pace_sleep: bool | None = None,
    ) -> None:
        self.source = source
        self.frame_step = (
            source.config.frame_step if frame_step is None else frame_step
        )
        self.target_fps = (
            source.config.target_fps if target_fps is None else target_fps
        )
        self.pace_sleep = (
            source.config.pace_sleep if pace_sleep is None else pace_sleep
        )

        if self.frame_step < 1:
            raise ConfigurationError(
                f"[{source.camera_id}] frame_step debe ser >= 1 (recibido: {self.frame_step})."
            )
        if self.target_fps is not None and self.target_fps <= 0:
            raise ConfigurationError(
                f"[{source.camera_id}] target_fps debe ser > 0 (recibido: {self.target_fps})."
            )

        if self.frame_step > 1 and self.target_fps is not None:
            logger.info(
                "frame_step=%d y target_fps=%.2f combinados | camera_id=%s | "
                "orden: primero muestreo por índice, luego límite de frecuencia (pace_sleep=%s).",
                self.frame_step,
                self.target_fps,
                source.camera_id,
                self.pace_sleep,
            )

        self._min_interval: float | None = (
            (1.0 / self.target_fps) if self.target_fps is not None else None
        )
        self._first_emit_ts: float | None = None
        self._last_emit_ts: float | None = None
        self._frames_emitted: int = 0
        self._frames_skipped_by_step: int = 0
        self._frames_dropped_by_fps: int = 0
        self._total_capture_ms: float = 0.0
        self._has_emitted_first: bool = False

    def _skip_step_frames(self) -> bool:
        """Omite ``frame_step - 1`` fotogramas antes de la siguiente lectura."""
        for _ in range(self.frame_step - 1):
            if not self.source.skip_frame():
                return False
            self._frames_skipped_by_step += 1
        return True

    def next_frame(self) -> RawFrame | None:
        """Retorna el siguiente fotograma según ``frame_step`` y ``target_fps``, o ``None`` en EOF."""
        while True:
            if self._has_emitted_first and self.frame_step > 1:
                if not self._skip_step_frames():
                    return None

            raw_frame = self.source.read_frame()
            if raw_frame is None:
                return None

            now = time.monotonic()
            if self._min_interval is not None and self._last_emit_ts is not None:
                elapsed_since_last = now - self._last_emit_ts
                remaining = self._min_interval - elapsed_since_last
                if remaining > 0:
                    if self.pace_sleep:
                        time.sleep(remaining)
                        now = time.monotonic()
                    else:
                        self._frames_dropped_by_fps += 1
                        self._has_emitted_first = True
                        continue

            if self._first_emit_ts is None:
                self._first_emit_ts = now
            self._last_emit_ts = now
            self._has_emitted_first = True
            self._frames_emitted += 1
            self._total_capture_ms += raw_frame.capture_ms
            return raw_frame

    def get_metadata(self) -> VideoMetadata:
        """Retorna metadatos de la fuente enriquecidos con ``measured_fps`` real."""
        meta = self.source.get_metadata()
        stats = self.get_stats()
        meta.measured_fps = stats.effective_fps if stats.effective_fps > 0 else None
        meta.frames_processed = stats.frames_emitted
        return meta

    def get_stats(self) -> ReaderStats:
        """Calcula métricas reales acumuladas de lectura."""
        elapsed = 0.0
        if self._first_emit_ts is not None and self._last_emit_ts is not None:
            elapsed = max(self._last_emit_ts - self._first_emit_ts, 0.0)

        if self._frames_emitted > 1 and elapsed > 0:
            effective_fps = (self._frames_emitted - 1) / elapsed
        else:
            effective_fps = 0.0

        mean_capture_ms = (
            self._total_capture_ms / self._frames_emitted
            if self._frames_emitted > 0
            else 0.0
        )
        return ReaderStats(
            camera_id=self.source.camera_id,
            frames_emitted=self._frames_emitted,
            frames_skipped_by_step=self._frames_skipped_by_step,
            frames_dropped_by_fps=self._frames_dropped_by_fps,
            elapsed_seconds=elapsed,
            effective_fps=effective_fps,
            mean_capture_ms=mean_capture_ms,
        )

    def __iter__(self) -> Iterator[RawFrame]:
        while True:
            frame = self.next_frame()
            if frame is None:
                break
            yield frame

    def __enter__(self) -> Self:
        self.source.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.source.close()
