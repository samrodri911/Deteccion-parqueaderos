"""Funciones puras y mínimas de transformación de imágenes con OpenCV."""

import cv2
import numpy as np

from app.common.enums import ColorSpace
from app.common.exceptions import ImageProcessingError

_COLOR_CONVERSIONS: dict[tuple[ColorSpace, ColorSpace], int] = {
    (ColorSpace.BGR, ColorSpace.RGB): cv2.COLOR_BGR2RGB,
    (ColorSpace.BGR, ColorSpace.GRAY): cv2.COLOR_BGR2GRAY,
    (ColorSpace.RGB, ColorSpace.BGR): cv2.COLOR_RGB2BGR,
    (ColorSpace.RGB, ColorSpace.GRAY): cv2.COLOR_RGB2GRAY,
    (ColorSpace.GRAY, ColorSpace.BGR): cv2.COLOR_GRAY2BGR,
    (ColorSpace.GRAY, ColorSpace.RGB): cv2.COLOR_GRAY2RGB,
}


def validate_image(image: np.ndarray) -> None:
    """Valida que la imagen sea un ndarray no vacío de 2 o 3 dimensiones."""
    if not isinstance(image, np.ndarray):
        raise ImageProcessingError(
            f"Se esperaba un numpy.ndarray, se recibió {type(image).__name__}."
        )
    if image.size == 0 or image.ndim not in (2, 3):
        raise ImageProcessingError(
            f"Imagen vacía o con dimensiones inválidas: shape={image.shape}."
        )
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ImageProcessingError(
            f"Dimensiones espaciales inválidas: shape={image.shape}."
        )


def compute_target_size(
    current_width: int,
    current_height: int,
    target_width: int | None,
    target_height: int | None,
    keep_aspect_ratio: bool = True,
) -> tuple[int, int]:
    """Calcula el tamaño final ``(width, height)`` para redimensionamiento."""
    if target_width is None and target_height is None:
        return (current_width, current_height)

    if target_width is not None and target_width <= 0:
        raise ImageProcessingError(f"target_width debe ser > 0 (recibido: {target_width}).")
    if target_height is not None and target_height <= 0:
        raise ImageProcessingError(f"target_height debe ser > 0 (recibido: {target_height}).")

    if not keep_aspect_ratio:
        return (
            target_width if target_width is not None else current_width,
            target_height if target_height is not None else current_height,
        )

    if target_width is not None and target_height is not None:
        scale = min(target_width / current_width, target_height / current_height)
    elif target_width is not None:
        scale = target_width / current_width
    else:
        assert target_height is not None
        scale = target_height / current_height

    new_width = max(1, int(round(current_width * scale)))
    new_height = max(1, int(round(current_height * scale)))
    return (new_width, new_height)


def resize_image(
    image: np.ndarray,
    width: int | None = None,
    height: int | None = None,
    keep_aspect_ratio: bool = True,
) -> np.ndarray:
    """Redimensiona una imagen conservando opcionalmente la relación de aspecto."""
    validate_image(image)
    current_height, current_width = image.shape[:2]
    new_width, new_height = compute_target_size(
        current_width=current_width,
        current_height=current_height,
        target_width=width,
        target_height=height,
        keep_aspect_ratio=keep_aspect_ratio,
    )

    if (new_width, new_height) == (current_width, current_height):
        return image

    is_downscale = new_width < current_width or new_height < current_height
    interpolation = cv2.INTER_AREA if is_downscale else cv2.INTER_LINEAR
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)


def convert_color_space(
    image: np.ndarray,
    target: ColorSpace,
    source: ColorSpace = ColorSpace.BGR,
) -> np.ndarray:
    """Convierte entre espacios de color BGR, RGB y GRAY."""
    validate_image(image)
    if target == source:
        return image

    code = _COLOR_CONVERSIONS.get((source, target))
    if code is None:
        raise ImageProcessingError(
            f"Conversión de color no soportada: {source.value} -> {target.value}."
        )
    if source == ColorSpace.GRAY and image.ndim != 2:
        raise ImageProcessingError(
            f"Se esperaba imagen en escala de grises (2D), se recibió shape={image.shape}."
        )
    if source in (ColorSpace.BGR, ColorSpace.RGB) and (image.ndim != 3 or image.shape[2] != 3):
        raise ImageProcessingError(
            f"Se esperaba imagen de 3 canales para {source.value}, se recibió shape={image.shape}."
        )

    return cv2.cvtColor(image, code)


def apply_gaussian_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Aplica suavizado gaussiano opcional para reducir ruido de alta frecuencia."""
    validate_image(image)
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ImageProcessingError(
            f"kernel_size debe ser un entero impar >= 3 (recibido: {kernel_size})."
        )
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)


def adjust_brightness_contrast(
    image: np.ndarray,
    alpha: float = 1.0,
    beta: float = 0.0,
) -> np.ndarray:
    """Ajusta contraste (``alpha``) y brillo (``beta``) solo si difieren de la identidad."""
    validate_image(image)
    if alpha <= 0:
        raise ImageProcessingError(f"alpha debe ser > 0 (recibido: {alpha}).")
    if alpha == 1.0 and beta == 0.0:
        return image
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
