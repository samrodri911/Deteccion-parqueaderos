"""Administrador sencillo de múltiples fuentes de captura independientes."""

import logging
from typing import Self

from app.camera.camera_source import BaseCameraSource, OpenCVCameraSource
from app.camera.frame_reader import FrameReader
from app.common.exceptions import CameraError, ConfigurationError
from app.common.models.camera import CameraConfig
from app.common.models.frame import RawFrame

logger = logging.getLogger(__name__)


class CameraManager:
    """Gestiona un conjunto de fuentes de captura de forma simple e independiente.

    Esta clase prepara el repositorio para múltiples cámaras sin introducir
    concurrencia prematura ni abstracciones complejas.
    """

    def __init__(self) -> None:
        self._sources: dict[str, BaseCameraSource] = {}
        self._readers: dict[str, FrameReader] = {}

    def add_camera(self, camera: CameraConfig | BaseCameraSource) -> BaseCameraSource:
        """Registra una cámara desde ``CameraConfig`` o una instancia ``BaseCameraSource``."""
        source = (
            OpenCVCameraSource(camera) if isinstance(camera, CameraConfig) else camera
        )
        if source.camera_id in self._sources:
            raise ConfigurationError(
                f"Ya existe una cámara registrada con camera_id='{source.camera_id}'."
            )

        self._sources[source.camera_id] = source
        self._readers[source.camera_id] = FrameReader(source)
        return source

    def remove_camera(self, camera_id: str) -> None:
        """Cierra y elimina una cámara registrada."""
        source = self._sources.pop(camera_id, None)
        self._readers.pop(camera_id, None)
        if source is not None:
            source.close()

    def get_camera(self, camera_id: str) -> BaseCameraSource:
        """Retorna la fuente registrada para ``camera_id``."""
        if camera_id not in self._sources:
            raise KeyError(f"Cámara no registrada: '{camera_id}'.")
        return self._sources[camera_id]

    def get_reader(self, camera_id: str) -> FrameReader:
        """Retorna el ``FrameReader`` asociado a ``camera_id``."""
        if camera_id not in self._readers:
            raise KeyError(f"Cámara no registrada: '{camera_id}'.")
        return self._readers[camera_id]

    def list_camera_ids(self) -> list[str]:
        """Lista los identificadores de las cámaras registradas."""
        return list(self._sources.keys())

    def open_all(self) -> dict[str, bool]:
        """Abre todas las fuentes de manera independiente sin abortar por un fallo."""
        results: dict[str, bool] = {}
        for camera_id, source in self._sources.items():
            try:
                source.open()
                results[camera_id] = True
            except CameraError as exc:
                logger.error("No se pudo abrir cámara | error=%s", exc)
                results[camera_id] = False
        return results

    def read_all(self) -> dict[str, RawFrame | None]:
        """Lee un fotograma de cada cámara abierta aislando errores por fuente."""
        frames: dict[str, RawFrame | None] = {}
        for camera_id, reader in self._readers.items():
            if not reader.source.is_open:
                frames[camera_id] = None
                continue
            try:
                frames[camera_id] = reader.next_frame()
            except CameraError as exc:
                logger.error("Error leyendo cámara | error=%s", exc)
                frames[camera_id] = None
        return frames

    def close_all(self) -> None:
        """Cierra todas las fuentes registradas de forma segura."""
        for source in self._sources.values():
            source.close()

    def __enter__(self) -> Self:
        self.open_all()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close_all()
