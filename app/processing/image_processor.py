"""Pipeline configurable de transformaciones básicas sobre matrices NumPy."""

import numpy as np

from app.common.enums import ColorSpace
from app.config.settings import ProcessingConfig
from app.processing.image_utils import (
    adjust_brightness_contrast,
    apply_gaussian_blur,
    convert_color_space,
    resize_image,
    validate_image,
)


class ImageProcessor:
    """Aplica únicamente las transformaciones configuradas y garantiza buffer propio."""

    def __init__(self, config: ProcessingConfig | None = None) -> None:
        self.config = config if config is not None else ProcessingConfig()

    def process(self, image: np.ndarray) -> np.ndarray:
        """Ejecuta el pipeline sobre una imagen BGR y retorna un array independiente.

        La copia defensiva solo se ejecuta cuando ninguna transformación creó un
        nuevo buffer, evitando copias innecesarias y garantizando que mutar el
        resultado nunca altere el fotograma original.
        """
        validate_image(image)
        result = image

        if self.config.resize_width is not None or self.config.resize_height is not None:
            result = resize_image(
                result,
                width=self.config.resize_width,
                height=self.config.resize_height,
                keep_aspect_ratio=self.config.keep_aspect_ratio,
            )

        if self.config.contrast_alpha != 1.0 or self.config.brightness_beta != 0.0:
            result = adjust_brightness_contrast(
                result,
                alpha=self.config.contrast_alpha,
                beta=self.config.brightness_beta,
            )

        if self.config.gaussian_blur_kernel is not None:
            result = apply_gaussian_blur(result, kernel_size=self.config.gaussian_blur_kernel)

        if self.config.color_space != ColorSpace.BGR:
            result = convert_color_space(
                result,
                target=self.config.color_space,
                source=ColorSpace.BGR,
            )

        if result is image:
            return image.copy()
        return result
