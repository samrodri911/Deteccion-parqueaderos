"""Pruebas unitarias para image_utils."""

import numpy as np
import pytest

from app.common.enums import ColorSpace
from app.common.exceptions import ImageProcessingError
from app.processing.image_utils import (
    adjust_brightness_contrast,
    apply_gaussian_blur,
    convert_color_space,
    resize_image,
    validate_image,
)


def test_resize_keep_aspect_ratio() -> None:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    out = resize_image(img, width=160, height=None, keep_aspect_ratio=True)
    assert out.shape == (120, 160, 3)

    out_fit = resize_image(img, width=200, height=100, keep_aspect_ratio=True)
    assert out_fit.shape == (100, 133, 3)


def test_resize_without_aspect_ratio() -> None:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    out = resize_image(img, width=100, height=100, keep_aspect_ratio=False)
    assert out.shape == (100, 100, 3)


def test_color_space_conversions() -> None:
    bgr = np.zeros((10, 10, 3), dtype=np.uint8)
    bgr[:, :] = (10, 20, 30)  # B=10, G=20, R=30

    rgb = convert_color_space(bgr, target=ColorSpace.RGB, source=ColorSpace.BGR)
    assert rgb.shape == (10, 10, 3)
    assert tuple(rgb[0, 0]) == (30, 20, 10)

    gray = convert_color_space(bgr, target=ColorSpace.GRAY, source=ColorSpace.BGR)
    assert gray.ndim == 2
    assert gray.shape == (10, 10)


def test_gaussian_blur_validation() -> None:
    img = np.full((32, 32, 3), 100, dtype=np.uint8)
    blurred = apply_gaussian_blur(img, kernel_size=5)
    assert blurred.shape == img.shape

    with pytest.raises(ImageProcessingError):
        apply_gaussian_blur(img, kernel_size=4)
    with pytest.raises(ImageProcessingError):
        apply_gaussian_blur(img, kernel_size=1)


def test_brightness_contrast() -> None:
    img = np.full((10, 10, 3), 50, dtype=np.uint8)
    same = adjust_brightness_contrast(img, alpha=1.0, beta=0.0)
    assert same is img

    brighter = adjust_brightness_contrast(img, alpha=1.0, beta=20.0)
    assert int(brighter[0, 0, 0]) == 70

    with pytest.raises(ImageProcessingError):
        adjust_brightness_contrast(img, alpha=0.0, beta=10.0)


def test_validate_image_rejects_empty_and_invalid() -> None:
    with pytest.raises(ImageProcessingError):
        validate_image(np.array([], dtype=np.uint8))
    with pytest.raises(ImageProcessingError):
        validate_image("not-an-image")  # type: ignore[arg-type]
