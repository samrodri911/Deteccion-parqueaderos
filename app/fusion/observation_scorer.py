"""Puntuación ortogonal y clasificación de observaciones cámara-espacio (Fase 4).

Cada sub-puntuación evalúa un aspecto claramente distinto para evitar
penalizaciones duplicadas:
    - ``score_visibility``: cobertura FOV, borde, origen del polígono y calibración.
    - ``score_occlusion``: oclusiones estáticas, dinámicas confirmadas y ambiguas.
    - ``score_perspective``: área en píxeles, lado mínimo y compresión de perspectiva.
    - ``score_image_quality``: nitidez, brillo, contraste, exposición y ruido en ROI.
    - ``score_temporal_stability``: consistencia de las métricas entre fotogramas.
"""

from app.geometry.parking_space import SpaceOrigin
from app.visibility.visibility_models import (
    CameraGeneralQuality,
    CameraSpaceEvaluation,
    EvaluationConfig,
    ImageQualityMetrics,
    ObservationQualityLevel,
    OcclusionMetrics,
    PerspectiveMetrics,
    TemporalQualityMetrics,
    VisibilityMetrics,
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _classify_level(score: float) -> ObservationQualityLevel:
    if score >= 0.80:
        return ObservationQualityLevel.EXCELLENT
    if score >= 0.65:
        return ObservationQualityLevel.GOOD
    if score >= 0.45:
        return ObservationQualityLevel.FAIR
    return ObservationQualityLevel.POOR


def score_visibility(
    vis: VisibilityMetrics,
    config: EvaluationConfig,
) -> tuple[float, list[str], list[str]]:
    """Evalúa cobertura geométrica del FOV, borde, origen del polígono y calibración."""
    del config
    reasons: list[str] = []
    limitations: list[str] = []

    score = vis.fov_visible_ratio
    if vis.fov_visible_ratio >= 0.99:
        reasons.append("espacio completo dentro del FOV")
    else:
        limitations.append(f"cobertura FOV parcial ({vis.fov_visible_ratio * 100:.0f}%)")

    if vis.border_contact_ratio > 0.0:
        penalty = min(0.25, vis.border_contact_ratio * 0.40)
        score *= 1.0 - penalty
        limitations.append(f"polígono recortado en borde ({vis.border_contact_ratio * 100:.0f}%)")

    origin_factor = {
        SpaceOrigin.OBSERVED: 1.0,
        SpaceOrigin.RECONSTRUCTED: 0.88,
        SpaceOrigin.AMBIGUOUS: 0.60,
    }[vis.space_origin]
    score *= origin_factor
    if vis.space_origin != SpaceOrigin.OBSERVED:
        limitations.append(f"geometría {vis.space_origin.value}")

    if not vis.calibration_valid:
        score *= 0.70
        limitations.append("sin calibración válida")
    elif vis.calibration_error_px is not None and vis.calibration_error_px > 10.0:
        score *= 0.90
        limitations.append(f"error medio de calibración elevado ({vis.calibration_error_px:.1f} px)")

    return (_clamp01(score), reasons, limitations)


def score_occlusion(occ: OcclusionMetrics) -> tuple[float, list[str], list[str]]:
    """Evalúa oclusiones estáticas, dinámicas confirmadas y solapamientos ambiguos."""
    reasons: list[str] = []
    limitations: list[str] = []

    score = 1.0
    if occ.static_occluded_ratio > 0.0:
        score -= occ.static_occluded_ratio * 0.90
        occs = ", ".join(occ.static_occluders)
        limitations.append(f"oclusión estática {occ.static_occluded_ratio * 100:.0f}% ({occs})")

    if occ.dynamic_occluded_ratio_mean > 0.0 or occ.dynamic_occlusion_frequency > 0.0:
        dyn_pen = 0.55 * occ.dynamic_occluded_ratio_mean + 0.25 * occ.dynamic_occlusion_frequency
        score -= dyn_pen
        limitations.append(
            f"oclusión dinámica media {occ.dynamic_occluded_ratio_mean * 100:.0f}% "
            f"(freq={occ.dynamic_occlusion_frequency * 100:.0f}%)"
        )

    if occ.ambiguous_overlap_ratio_mean > 0.0:
        # Penalización suave por incertidumbre (no se trata como oclusión confirmada).
        score -= 0.25 * occ.ambiguous_overlap_ratio_mean
        limitations.append(
            f"solapamiento ambiguo {occ.ambiguous_overlap_ratio_mean * 100:.0f}%"
        )

    if score >= 0.95:
        reasons.append("sin oclusiones relevantes")

    return (_clamp01(score), reasons, limitations)


def score_perspective(persp: PerspectiveMetrics) -> tuple[float, list[str], list[str]]:
    """Evalúa resolución geométrica (área/lado mínimo) y compresión de perspectiva."""
    reasons: list[str] = []
    limitations: list[str] = []

    area_score = _clamp01(persp.pixel_area / 6000.0)
    side_score = _clamp01(persp.min_side_px / 45.0)
    fore_score = _clamp01(persp.foreshortening_ratio)

    score = 0.45 * area_score + 0.30 * side_score + 0.25 * fore_score

    if persp.pixel_area >= 6000.0 and persp.min_side_px >= 45.0:
        reasons.append(f"buena resolución ({persp.pixel_area:.0f} px²)")
    elif persp.pixel_area < 2000.0 or persp.min_side_px < 25.0:
        limitations.append(
            f"espacio pequeño en imagen ({persp.pixel_area:.0f} px², lado mín={persp.min_side_px:.0f} px)"
        )

    if persp.foreshortening_ratio < 0.55:
        limitations.append(f"perspectiva comprimida (ratio={persp.foreshortening_ratio:.2f})")

    return (_clamp01(score), reasons, limitations)


def score_image_quality(iq: ImageQualityMetrics) -> tuple[float, list[str], list[str]]:
    """Evalúa calidad óptica/radiométrica dentro del ROI (sin duplicar área en píxeles)."""
    reasons: list[str] = []
    limitations: list[str] = []

    # Nitidez: rampa suave hasta varianza Laplaciana 250.
    sharp_score = _clamp01(iq.sharpness_laplacian / 250.0)

    # Brillo: óptimo en [60, 200].
    if 60.0 <= iq.mean_brightness <= 200.0:
        bright_score = 1.0
    elif iq.mean_brightness < 60.0:
        bright_score = _clamp01(iq.mean_brightness / 60.0)
        limitations.append(f"baja iluminación (brillo={iq.mean_brightness:.0f})")
    else:
        bright_score = _clamp01((255.0 - iq.mean_brightness) / 55.0)
        limitations.append(f"alta iluminación (brillo={iq.mean_brightness:.0f})")

    contrast_score = _clamp01(iq.contrast_std / 35.0)
    exposure_penalty = _clamp01(iq.overexposed_ratio + iq.underexposed_ratio)
    exposure_score = 1.0 - exposure_penalty
    if iq.overexposed_ratio > 0.15:
        limitations.append(f"sobreexposición ({iq.overexposed_ratio * 100:.0f}%)")
    if iq.underexposed_ratio > 0.15:
        limitations.append(f"subexposición ({iq.underexposed_ratio * 100:.0f}%)")

    # Ruido: óptimo <= 4, penaliza linealmente hasta 20.
    noise_score = 1.0 - _clamp01((iq.noise_estimate - 4.0) / 16.0)
    if iq.noise_estimate > 12.0:
        limitations.append(f"ruido visual elevado ({iq.noise_estimate:.1f})")

    if iq.sharpness_laplacian < 40.0:
        limitations.append(f"baja nitidez (Laplaciano={iq.sharpness_laplacian:.1f})")

    score = (
        0.30 * sharp_score
        + 0.25 * bright_score
        + 0.20 * contrast_score
        + 0.15 * exposure_score
        + 0.10 * noise_score
    )
    if score >= 0.78:
        reasons.append("buena calidad de imagen en ROI")
    return (_clamp01(score), reasons, limitations)


def score_temporal_stability(temp: TemporalQualityMetrics) -> tuple[float, list[str], list[str]]:
    """Evalúa consistencia temporal entre los fotogramas muestreados."""
    reasons: list[str] = []
    limitations: list[str] = []

    if temp.sample_count <= 0:
        return (0.0, [], ["sin muestras temporales"])

    score = _clamp01(temp.quality_consistency_score)
    if temp.sample_count == 1:
        score = min(score, 0.70)
        limitations.append("evaluado en un solo fotograma")
    elif score >= 0.80:
        reasons.append(f"estable en {temp.sample_count} muestras")
    elif score < 0.60:
        limitations.append(f"inestabilidad temporal (consistencia={score:.2f})")
    return (score, reasons, limitations)


def score_camera_space(
    camera_id: str,
    local_space_id: str,
    global_space_id: str,
    source_name: str,
    camera_general_quality: CameraGeneralQuality | None,
    visibility: VisibilityMetrics,
    occlusion: OcclusionMetrics,
    perspective: PerspectiveMetrics,
    image_quality: ImageQualityMetrics,
    temporal: TemporalQualityMetrics,
    config: EvaluationConfig,
) -> CameraSpaceEvaluation:
    """Combina las 5 sub-puntuaciones aplicando compuertas explícitas (hard gates)."""
    # Hard gate 1: sin fotogramas evaluados -> INSUFFICIENT_DATA.
    if temporal.sample_count <= 0:
        return CameraSpaceEvaluation(
            camera_id=camera_id,
            local_space_id=local_space_id,
            global_space_id=global_space_id,
            source_name=source_name,
            frame_indices=temporal.frame_indices,
            camera_general_quality=camera_general_quality,
            visibility=visibility,
            occlusion=occlusion,
            perspective=perspective,
            image_quality=image_quality,
            temporal=temporal,
            visibility_score=0.0,
            occlusion_score=0.0,
            perspective_score=0.0,
            image_quality_score=0.0,
            temporal_stability_score=0.0,
            overall_score=0.0,
            quality_level=ObservationQualityLevel.INSUFFICIENT_DATA,
            reasons=(),
            limitations=("sin fotogramas válidos para evaluar",),
        )

    # Hard gate 2: calibración obligatoria si así se configuró.
    if config.require_valid_calibration and not visibility.calibration_valid:
        return CameraSpaceEvaluation(
            camera_id=camera_id,
            local_space_id=local_space_id,
            global_space_id=global_space_id,
            source_name=source_name,
            frame_indices=temporal.frame_indices,
            camera_general_quality=camera_general_quality,
            visibility=visibility,
            occlusion=occlusion,
            perspective=perspective,
            image_quality=image_quality,
            temporal=temporal,
            visibility_score=0.0,
            occlusion_score=0.0,
            perspective_score=0.0,
            image_quality_score=0.0,
            temporal_stability_score=0.0,
            overall_score=0.0,
            quality_level=ObservationQualityLevel.INSUFFICIENT_DATA,
            reasons=(),
            limitations=("calibración válida requerida y no disponible",),
        )

    # Hard gate 3: espacio deshabilitado o fuera del FOV mínimo -> NOT_OBSERVABLE.
    if not visibility.enabled or visibility.fov_visible_ratio < config.min_visible_ratio:
        reason_msg = (
            "espacio deshabilitado"
            if not visibility.enabled
            else f"cobertura FOV insuficiente ({visibility.fov_visible_ratio * 100:.0f}% < {config.min_visible_ratio * 100:.0f}%)"
        )
        return CameraSpaceEvaluation(
            camera_id=camera_id,
            local_space_id=local_space_id,
            global_space_id=global_space_id,
            source_name=source_name,
            frame_indices=temporal.frame_indices,
            camera_general_quality=camera_general_quality,
            visibility=visibility,
            occlusion=occlusion,
            perspective=perspective,
            image_quality=image_quality,
            temporal=temporal,
            visibility_score=0.0,
            occlusion_score=0.0,
            perspective_score=0.0,
            image_quality_score=0.0,
            temporal_stability_score=0.0,
            overall_score=0.0,
            quality_level=ObservationQualityLevel.NOT_OBSERVABLE,
            reasons=(),
            limitations=(reason_msg,),
        )

    vis_s, vis_r, vis_l = score_visibility(visibility, config)
    occ_s, occ_r, occ_l = score_occlusion(occlusion)
    persp_s, persp_r, persp_l = score_perspective(perspective)
    iq_s, iq_r, iq_l = score_image_quality(image_quality)
    temp_s, temp_r, temp_l = score_temporal_stability(temporal)

    w = config.weights
    overall = _clamp01(
        w.visibility * vis_s
        + w.occlusion * occ_s
        + w.perspective * persp_s
        + w.image_quality * iq_s
        + w.temporal_stability * temp_s
    )
    level = _classify_level(overall)

    reasons = tuple(vis_r + occ_r + persp_r + iq_r + temp_r)
    limitations = tuple(vis_l + occ_l + persp_l + iq_l + temp_l)

    return CameraSpaceEvaluation(
        camera_id=camera_id,
        local_space_id=local_space_id,
        global_space_id=global_space_id,
        source_name=source_name,
        frame_indices=temporal.frame_indices,
        camera_general_quality=camera_general_quality,
        visibility=visibility,
        occlusion=occlusion,
        perspective=perspective,
        image_quality=image_quality,
        temporal=temporal,
        visibility_score=vis_s,
        occlusion_score=occ_s,
        perspective_score=persp_s,
        image_quality_score=iq_s,
        temporal_stability_score=temp_s,
        overall_score=overall,
        quality_level=level,
        reasons=reasons,
        limitations=limitations,
    )
