"""Cálculo de visibilidad geométrica, perspectiva, máscaras ROI y calidad de imagen."""

from collections.abc import Sequence
import math

import cv2
import numpy as np
from shapely.geometry import Polygon, box

from app.calibration.calibration_models import CameraCalibration
from app.geometry.parking_space import ParkingSpace
from app.visibility.visibility_models import (
    CameraGeneralQuality,
    ImageQualityMetrics,
    PerspectiveMetrics,
    VisibilityMetrics,
)

_BORDER_EPS = 1e-3
_UNIT_SQUARE = box(0.0, 0.0, 1.0, 1.0)


def build_space_mask(
    space: ParkingSpace,
    resolution: tuple[int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Rasteriza el espacio en su bounding box local para reutilizar la máscara sin copiar frames.

    Retorna ``(roi_mask, (x1, y1, x2, y2))`` con ``roi_mask`` binaria ``uint8`` (0 o 255).
    """
    width, height = resolution
    px_pts = space.to_pixel_polygon(resolution)
    xs = [p[0] for p in px_pts]
    ys = [p[1] for p in px_pts]
    x1 = max(0, min(width - 1, int(math.floor(min(xs)))))
    y1 = max(0, min(height - 1, int(math.floor(min(ys)))))
    x2 = max(x1 + 1, min(width, int(math.ceil(max(xs)))))
    y2 = max(y1 + 1, min(height, int(math.ceil(max(ys)))))

    mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    shifted = np.asarray(
        [(int(round(x - x1)), int(round(y - y1))) for x, y in px_pts],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [shifted], 255)
    return mask, (x1, y1, x2, y2)


def _compute_border_contact_ratio(vertices: Sequence[tuple[float, float]]) -> float:
    """Fracción del perímetro normalizado apoyada sobre los bordes del FOV ``[0, 1]^2``."""
    n = len(vertices)
    if n < 2:
        return 0.0
    total_len = 0.0
    border_len = 0.0
    for i in range(n):
        x0, y0 = vertices[i]
        x1, y1 = vertices[(i + 1) % n]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        total_len += seg_len
        on_left = abs(x0) <= _BORDER_EPS and abs(x1) <= _BORDER_EPS
        on_right = abs(x0 - 1.0) <= _BORDER_EPS and abs(x1 - 1.0) <= _BORDER_EPS
        on_top = abs(y0) <= _BORDER_EPS and abs(y1) <= _BORDER_EPS
        on_bottom = abs(y0 - 1.0) <= _BORDER_EPS and abs(y1 - 1.0) <= _BORDER_EPS
        if on_left or on_right or on_top or on_bottom:
            border_len += seg_len
    return float(border_len / total_len) if total_len > 0.0 else 0.0


def evaluate_geometric_visibility(
    space: ParkingSpace,
    calibration: CameraCalibration | None,
    static_occluded_ratio: float = 0.0,
    dynamic_occluded_ratio_mean: float = 0.0,
) -> VisibilityMetrics:
    """Evalúa cobertura geométrica del FOV y deriva la visibilidad efectiva."""
    poly = Polygon(space.polygon_normalized)
    raw_area = float(poly.area) if poly.is_valid else 0.0
    if raw_area <= 0.0:
        fov_ratio = 0.0
        border_ratio = 0.0
        clipped = True
    else:
        inside_poly = poly.intersection(_UNIT_SQUARE)
        fov_ratio = max(0.0, min(1.0, float(inside_poly.area / raw_area)))
        border_ratio = _compute_border_contact_ratio(space.polygon_normalized)
        clipped = fov_ratio < 0.999 or border_ratio > 0.0

    eff_static = max(0.0, min(fov_ratio, fov_ratio - max(0.0, static_occluded_ratio)))
    eff_mean = max(0.0, min(eff_static, eff_static - max(0.0, dynamic_occluded_ratio_mean)))

    cal_valid = calibration is not None and calibration.is_valid
    cal_err = calibration.validation_error_image_mean if (calibration is not None and cal_valid) else None

    return VisibilityMetrics(
        fov_visible_ratio=fov_ratio,
        clipped_at_border=clipped,
        border_contact_ratio=border_ratio,
        effective_visible_ratio_static=eff_static,
        effective_visible_ratio_mean=eff_mean,
        calibration_valid=cal_valid,
        calibration_error_px=cal_err,
        space_origin=space.origin,
        enabled=space.enabled,
    )


def evaluate_perspective(
    space: ParkingSpace,
    resolution: tuple[int, int],
) -> PerspectiveMetrics:
    """Mide resolución geométrica del polígono y compresión aparente por perspectiva."""
    px_pts = space.to_pixel_polygon(resolution)
    poly = Polygon(px_pts)
    pixel_area = max(0.0, float(poly.area)) if poly.is_valid else 0.0

    n = len(px_pts)
    sides = [
        math.hypot(px_pts[(i + 1) % n][0] - px_pts[i][0], px_pts[(i + 1) % n][1] - px_pts[i][1])
        for i in range(n)
    ] if n >= 2 else [0.0]
    min_side_px = min(sides) if sides else 0.0

    if n == 4 and min(sides) > 1e-6:
        # Razón promedio de compresión entre lados opuestos (1.0 = sin compresión relativa).
        pair_a = min(sides[0], sides[2]) / max(sides[0], sides[2])
        pair_b = min(sides[1], sides[3]) / max(sides[1], sides[3])
        foreshortening = max(0.0, min(1.0, (pair_a + pair_b) / 2.0))
    elif pixel_area > 0.0 and n >= 3:
        mrr = poly.minimum_rotated_rectangle
        mrr_coords = list(mrr.exterior.coords)
        if len(mrr_coords) >= 4:
            e1 = math.hypot(mrr_coords[1][0] - mrr_coords[0][0], mrr_coords[1][1] - mrr_coords[0][1])
            e2 = math.hypot(mrr_coords[2][0] - mrr_coords[1][0], mrr_coords[2][1] - mrr_coords[1][1])
            foreshortening = max(0.0, min(1.0, min(e1, e2) / max(e1, e2))) if max(e1, e2) > 0 else 0.0
        else:
            foreshortening = 0.0
    else:
        foreshortening = 0.0

    cy_norm = float(sum(y for _, y in space.polygon_normalized) / max(1, len(space.polygon_normalized)))
    cy_norm = max(0.0, min(1.0, cy_norm))

    return PerspectiveMetrics(
        pixel_area=pixel_area,
        min_side_px=min_side_px,
        foreshortening_ratio=foreshortening,
        relative_depth=cy_norm,
    )


def _measure_gray_quality(gray: np.ndarray, mask: np.ndarray | None = None) -> ImageQualityMetrics:
    if gray.size == 0:
        return ImageQualityMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    high_freq = gray.astype(np.float64) - blur.astype(np.float64)

    if mask is not None:
        valid = mask > 0
        if not np.any(valid):
            return ImageQualityMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        pixels = gray[valid].astype(np.float64)
        lap_vals = lap[valid]
        noise_vals = high_freq[valid]
    else:
        pixels = gray.astype(np.float64).ravel()
        lap_vals = lap.ravel()
        noise_vals = high_freq.ravel()

    total = float(pixels.size)
    return ImageQualityMetrics(
        sharpness_laplacian=float(np.var(lap_vals)),
        mean_brightness=float(np.mean(pixels)),
        contrast_std=float(np.std(pixels)),
        overexposed_ratio=float(np.sum(pixels >= 245.0) / total),
        underexposed_ratio=float(np.sum(pixels <= 15.0) / total),
        noise_estimate=float(np.std(noise_vals)),
    )


def evaluate_roi_image_quality(
    frame_bgr: np.ndarray,
    roi_mask: np.ndarray,
    roi_bbox: tuple[int, int, int, int],
) -> ImageQualityMetrics:
    """Evalúa calidad óptica/radiométrica únicamente dentro de la máscara del espacio."""
    x1, y1, x2, y2 = roi_bbox
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return ImageQualityMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return _measure_gray_quality(gray, roi_mask)


def evaluate_camera_general_quality(
    camera_id: str,
    frames_bgr: Sequence[np.ndarray],
    declared_fps: float | None,
    calibration: CameraCalibration | None,
) -> CameraGeneralQuality:
    """Mide la calidad general de la fuente (separada de la calidad de cada espacio)."""
    cal_valid = calibration is not None and calibration.is_valid
    cal_err = calibration.validation_error_image_mean if (calibration is not None and cal_valid) else None

    if not frames_bgr:
        res = calibration.reference_resolution if calibration is not None else (0, 0)
        return CameraGeneralQuality(
            camera_id=camera_id,
            resolution=res,
            declared_fps=declared_fps,
            calibration_valid=cal_valid,
            calibration_error_px=cal_err,
            frame_sharpness_mean=0.0,
            frame_brightness_mean=0.0,
            frame_contrast_mean=0.0,
            frame_noise_mean=0.0,
            samples_evaluated=0,
        )

    h, w = frames_bgr[0].shape[:2]
    metrics_list = []
    for frame in frames_bgr:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        metrics_list.append(_measure_gray_quality(gray, mask=None))

    n = float(len(metrics_list))
    return CameraGeneralQuality(
        camera_id=camera_id,
        resolution=(w, h),
        declared_fps=declared_fps,
        calibration_valid=cal_valid,
        calibration_error_px=cal_err,
        frame_sharpness_mean=sum(m.sharpness_laplacian for m in metrics_list) / n,
        frame_brightness_mean=sum(m.mean_brightness for m in metrics_list) / n,
        frame_contrast_mean=sum(m.contrast_std for m in metrics_list) / n,
        frame_noise_mean=sum(m.noise_estimate for m in metrics_list) / n,
        samples_evaluated=len(metrics_list),
    )
