"""Interfaz base desacoplada para algoritmos de seguimiento multiobjeto."""

from abc import ABC, abstractmethod

from app.detection.detection_models import VehicleDetection
from app.tracking.tracking_models import TrackedVehicle


class BaseTracker(ABC):
    """Contrato común para trackers intercambiables (ByteTrack u otros)."""

    @abstractmethod
    def update(
        self,
        detections: list[VehicleDetection],
        frame_id: int,
        timestamp: float,
        frame_resolution: tuple[int, int],
        camera_id: str,
    ) -> list[TrackedVehicle]:
        """Actualiza el tracker con las detecciones del fotograma actual y retorna activos."""

    @abstractmethod
    def get_lost_tracks(self) -> list[TrackedVehicle]:
        """Retorna instantánea de trayectorias temporalmente perdidas (LOST)."""

    @abstractmethod
    def get_removed_tracks(self) -> list[TrackedVehicle]:
        """Retorna instantánea de trayectorias eliminadas en el último paso (REMOVED)."""

    @abstractmethod
    def reset(self) -> None:
        """Reinicia el estado interno del tracker para una nueva sesión."""
