"""Excepciones explícitas para diferenciar errores críticos y recuperables."""


class ParkingVisionError(Exception):
    """Excepción base del proyecto."""


class ConfigurationError(ParkingVisionError):
    """Error crítico en la configuración YAML o en variables de entorno."""


class CameraError(ParkingVisionError):
    """Excepción base asociada a una fuente de cámara específica."""

    def __init__(self, camera_id: str, message: str) -> None:
        self.camera_id = camera_id
        super().__init__(f"[{camera_id}] {message}")


class CameraOpenError(CameraError):
    """Error al inicializar o abrir una fuente de video."""


class FrameReadError(CameraError):
    """Error recuperable al leer un fotograma o al recibir un frame inválido."""


class CameraDisconnectedError(CameraError):
    """Error tras agotarse los intentos de reconexión de una cámara en vivo."""


class ImageProcessingError(ParkingVisionError):
    """Error de validación o transformación en el pipeline de imágenes."""


class DetectionError(ParkingVisionError):
    """Error en la inicialización o inferencia del detector de vehículos."""


class TrackingError(ParkingVisionError):
    """Error en la inicialización o actualización del tracker de vehículos."""


class CalibrationError(ParkingVisionError):
    """Error en la calibración de cámara, cálculo o aplicación de homografía."""


class GeometryError(ParkingVisionError):
    """Error en la validación, persistencia o análisis geométrico de espacios."""


class EvaluationError(ParkingVisionError):
    """Error en la evaluación de visibilidad, calidad o selección multicámara."""
