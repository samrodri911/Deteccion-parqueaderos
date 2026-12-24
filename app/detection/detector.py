"""Interfaz base desacoplada para detectores de vehículos."""

from abc import ABC, abstractmethod

from app.common.models.frame import ProcessedFrame
from app.detection.detection_models import VehicleDetection


class BaseDetector(ABC):
    """Contrato común para detectores intercambiables (YOLO u otros)."""

    @property
    @abstractmethod
    def device(self) -> str:
        """Dispositivo real donde se ejecuta la inferencia (ej. 'cuda:0' o 'cpu')."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identificador o nombre del modelo cargado."""

    @abstractmethod
    def detect(self, frame: ProcessedFrame) -> list[VehicleDetection]:
        """Detecta vehículos en ``frame`` y retorna coordenadas del fotograma original."""
