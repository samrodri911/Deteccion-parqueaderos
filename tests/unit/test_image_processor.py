"""Pruebas unitarias para ImageProcessor (aislamiento de memoria y pipeline)."""

import numpy as np

from app.common.enums import ColorSpace
from app.config.settings import ProcessingConfig
from app.processing.image_processor import ImageProcessor


def test_identity_pipeline_returns_independent_buffer() -> None:
    original = np.full((64, 64, 3), 100, dtype=np.uint8)
    processor = ImageProcessor(ProcessingConfig())

    processed = processor.process(original)
    assert processed is not original
    assert np.array_equal(processed, original)

    # Mutar processed nunca debe alterar original.
    processed[0, 0] = (0, 0, 255)
    assert tuple(original[0, 0]) == (100, 100, 100)


def test_combined_pipeline_transforms_and_preserves_original() -> None:
    original = np.full((200, 400, 3), 80, dtype=np.uint8)
    cfg = ProcessingConfig(
        resize_width=100,
        keep_aspect_ratio=True,
        color_space=ColorSpace.GRAY,
        gaussian_blur_kernel=3,
        brightness_beta=10.0,
        contrast_alpha=1.2,
    )
    processor = ImageProcessor(cfg)

    processed = processor.process(original)
    assert processed.ndim == 2
    assert processed.shape == (50, 100)
    assert original.shape == (200, 400, 3)
    assert tuple(original[0, 0]) == (80, 80, 80)
