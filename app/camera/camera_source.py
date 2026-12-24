"""Abstracción común de fuentes de captura y su implementación con OpenCV."""

from abc import ABC, abstractmethod
import logging
from pathlib import Path
import time
from typing import Self

import cv2
import numpy as np

from app.common.enums import CameraStatus, SourceType
from app.common.exceptions import (
    CameraDisconnectedError,
    CameraOpenError,
    FrameReadError,
)
from app.common.models.camera import CameraConfig, VideoMetadata
from app.common.models.frame import RawFrame
from app.config.logging_config import sanitize_source

logger = logging.getLogger(__name__)


class BaseCameraSource(ABC):
    """Interfaz común para fuentes de video (archivo, webcam, RTSP)."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._metadata = VideoMetadata(
            camera_id=config.camera_id,
            source_name=config.name,
            source_type=config.source_type,
        )

    @property
    def camera_id(self) -> str:
        """Identificador único de la cámara o fuente."""
        return self.config.camera_id

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Indica si la fuente está abierta y lista para leer."""

    @abstractmethod
    def open(self) -> None:
        """Abre la fuente de video y carga los metadatos declarados."""

    @abstractmethod
    def read_frame(self) -> RawFrame | None:
        """Lee el siguiente fotograma válido o retorna ``None`` al llegar a EOF."""

    @abstractmethod
    def skip_frame(self) -> bool:
        """Omite un fotograma sin devolver la imagen; retorna ``False`` en EOF o fallo."""

    @abstractmethod
    def close(self) -> None:
        """Libera los recursos de captura de forma segura e idempotente."""

    def get_metadata(self) -> VideoMetadata:
        """Retorna una instantánea de los metadatos declarados y medidos."""
        meta = self._metadata
        return VideoMetadata(
            camera_id=meta.camera_id,
            source_name=meta.source_name,
            source_type=meta.source_type,
            declared_width=meta.declared_width,
            declared_height=meta.declared_height,
            declared_fps=meta.declared_fps,
            declared_frame_count=meta.declared_frame_count,
            declared_duration_seconds=meta.declared_duration_seconds,
            measured_width=meta.measured_width,
            measured_height=meta.measured_height,
            measured_fps=meta.measured_fps,
            frames_read=meta.frames_read,
            frames_processed=meta.frames_processed,
            frames_skipped=meta.frames_skipped,
            current_frame_pos=meta.current_frame_pos,
            status=meta.status,
        )

    def __enter__(self) -> Self:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()


def _positive_int(value: float) -> int | None:
    return int(value) if value > 0 else None


def _positive_float(value: float) -> float | None:
    return float(value) if value > 0 and np.isfinite(value) else None


class OpenCVCameraSource(BaseCameraSource):
    """Fuente de captura respaldada por ``cv2.VideoCapture``."""

    def __init__(self, config: CameraConfig) -> None:
        super().__init__(config)
        self._cap: cv2.VideoCapture | None = None
        self._next_frame_id: int = 0

    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def _validate_source(self) -> None:
        if self.config.source_type == SourceType.VIDEO_FILE:
            video_path = Path(str(self.config.source))
            if not video_path.is_file():
                raise CameraOpenError(
                    self.camera_id,
                    f"El archivo de video no existe: '{video_path}'.",
                )
        elif self.config.source_type == SourceType.WEBCAM:
            if not isinstance(self.config.source, int) or self.config.source < 0:
                raise CameraOpenError(
                    self.camera_id,
                    f"Índice de webcam inválido: {self.config.source!r}.",
                )
        elif self.config.source_type == SourceType.RTSP:
            if not isinstance(self.config.source, str) or not self.config.source.strip():
                raise CameraOpenError(
                    self.camera_id,
                    "La URL RTSP no puede estar vacía.",
                )

    def _open_capture(self) -> cv2.VideoCapture:
        source = (
            str(self.config.source)
            if self.config.source_type != SourceType.WEBCAM
            else int(self.config.source)
        )
        return cv2.VideoCapture(source)

    def _load_declared_metadata(self, cap: cv2.VideoCapture) -> None:
        width = _positive_int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = _positive_int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = _positive_float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = _positive_int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        duration: float | None = None
        if (
            self.config.source_type == SourceType.VIDEO_FILE
            and fps is not None
            and frame_count is not None
        ):
            duration = frame_count / fps

        self._metadata.declared_width = width
        self._metadata.declared_height = height
        self._metadata.declared_fps = fps
        self._metadata.declared_frame_count = (
            frame_count if self.config.source_type == SourceType.VIDEO_FILE else None
        )
        self._metadata.declared_duration_seconds = duration

    def open(self) -> None:
        if self.is_open:
            return

        self._validate_source()
        safe_source = sanitize_source(self.config.source)
        logger.info(
            "Abriendo fuente | camera_id=%s | tipo=%s | origen=%s",
            self.camera_id,
            self.config.source_type.value,
            safe_source,
        )

        cap = self._open_capture()
        if not cap.isOpened():
            cap.release()
            self._metadata.status = CameraStatus.ERROR
            raise CameraOpenError(
                self.camera_id,
                f"No se pudo abrir la fuente ({self.config.source_type.value}): '{safe_source}'.",
            )

        self._cap = cap
        self._next_frame_id = 0
        self._load_declared_metadata(cap)
        self._metadata.status = CameraStatus.OPEN

        logger.info(
            "Fuente abierta | camera_id=%s | res_declarada=%s | fps_declarados=%s | frames_declarados=%s",
            self.camera_id,
            self._metadata.declared_resolution,
            self._metadata.declared_fps,
            self._metadata.declared_frame_count,
        )

    def _reconnect(self) -> bool:
        """Reconexión básica configurable para cámaras en vivo (RTSP/webcam)."""
        max_attempts = self.config.max_reconnect_attempts
        if max_attempts <= 0:
            return False

        self._metadata.status = CameraStatus.RECONNECTING
        safe_source = sanitize_source(self.config.source)

        for attempt in range(1, max_attempts + 1):
            logger.warning(
                "Intentando reconectar | camera_id=%s | intento=%d/%d | origen=%s",
                self.camera_id,
                attempt,
                max_attempts,
                safe_source,
            )
            if self._cap is not None:
                self._cap.release()
                self._cap = None

            if self.config.reconnect_delay_seconds > 0:
                time.sleep(self.config.reconnect_delay_seconds)

            cap = self._open_capture()
            if cap.isOpened():
                self._cap = cap
                self._load_declared_metadata(cap)
                self._metadata.status = CameraStatus.OPEN
                logger.info(
                    "Reconexión exitosa | camera_id=%s | intento=%d/%d",
                    self.camera_id,
                    attempt,
                    max_attempts,
                )
                return True
            cap.release()

        self._metadata.status = CameraStatus.ERROR
        return False

    def _ensure_open(self) -> cv2.VideoCapture:
        if self._cap is None or not self._cap.isOpened():
            raise CameraOpenError(
                self.camera_id,
                "La fuente no está abierta. Llama a open() antes de leer.",
            )
        return self._cap

    def read_frame(self) -> RawFrame | None:
        cap = self._ensure_open()
        start = time.perf_counter()
        ret, frame = cap.read()

        if not ret or frame is None or frame.size == 0:
            if self.config.source_type == SourceType.VIDEO_FILE:
                if not ret:
                    self._metadata.status = CameraStatus.EOF
                    logger.info("Fin de video alcanzado | camera_id=%s", self.camera_id)
                    return None
                raise FrameReadError(
                    self.camera_id,
                    "Se recibió un fotograma vacío o inválido desde el archivo.",
                )

            # Fuente en vivo (RTSP o webcam): intentar reconexión básica.
            if self._reconnect():
                cap = self._ensure_open()
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    self._metadata.status = CameraStatus.ERROR
                    raise CameraDisconnectedError(
                        self.camera_id,
                        "La fuente volvió a fallar inmediatamente después de reconectar.",
                    )
            else:
                self._metadata.status = CameraStatus.ERROR
                raise CameraDisconnectedError(
                    self.camera_id,
                    "Se agotaron los intentos de reconexión con la fuente.",
                )

        capture_ms = (time.perf_counter() - start) * 1000.0
        timestamp = time.time()
        height, width = frame.shape[:2]
        frame_id = self._next_frame_id
        self._next_frame_id += 1

        self._metadata.measured_width = width
        self._metadata.measured_height = height
        self._metadata.frames_read += 1
        self._metadata.current_frame_pos = frame_id

        return RawFrame(
            camera_id=self.camera_id,
            source_name=self.config.name,
            source_type=self.config.source_type,
            frame_id=frame_id,
            timestamp=timestamp,
            image=frame,
            resolution=(width, height),
            capture_ms=capture_ms,
        )

    def skip_frame(self) -> bool:
        """Omite un fotograma.

        Si ``config.use_grab_skip`` es ``True``, usa ``cap.grab()`` para avanzar
        sin decodificar la imagen; si es ``False``, usa ``cap.read()`` y descarta
        el buffer. La utilidad real depende del codec y backend (ver documentación
        de benchmarks en ``docs/architecture/phase1_decisions.md``).
        """
        cap = self._ensure_open()
        if self.config.use_grab_skip:
            ok = bool(cap.grab())
        else:
            ok, frame = cap.read()
            ok = bool(ok and frame is not None and frame.size > 0)

        if not ok:
            if self.config.source_type == SourceType.VIDEO_FILE:
                self._metadata.status = CameraStatus.EOF
            return False

        skipped_id = self._next_frame_id
        self._next_frame_id += 1
        self._metadata.frames_skipped += 1
        self._metadata.current_frame_pos = skipped_id
        return True

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            logger.info("Fuente cerrada | camera_id=%s", self.camera_id)
        self._metadata.status = CameraStatus.CLOSED
