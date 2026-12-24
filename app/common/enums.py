"""Enumeraciones del dominio de captura y procesamiento (Fase 1)."""

from enum import Enum


class SourceType(str, Enum):
    """Tipos de fuente de video soportados."""

    VIDEO_FILE = "video_file"
    WEBCAM = "webcam"
    RTSP = "rtsp"


class CameraStatus(str, Enum):
    """Estados posibles del ciclo de vida de una fuente de video."""

    IDLE = "idle"
    OPEN = "open"
    RECONNECTING = "reconnecting"
    EOF = "eof"
    ERROR = "error"
    CLOSED = "closed"


class ColorSpace(str, Enum):
    """Espacios de color soportados para el fotograma procesado."""

    BGR = "bgr"
    RGB = "rgb"
    GRAY = "gray"


class CoordinateSystem(str, Enum):
    """Sistemas de coordenadas explícitos para evitar mezclas incompatibles."""

    IMAGE_PIXELS = "image_pixels"
    IMAGE_NORMALIZED = "image_normalized"
    REFERENCE_PLANE = "reference_plane"


class PlaneUnit(str, Enum):
    """Unidad del plano de referencia calibrado por homografía.

    Regla: usar ``METERS`` únicamente cuando existan distancias físicas reales
    medidas del plano del suelo.
    """

    ARBITRARY = "arbitrary"
    METERS = "meters"
