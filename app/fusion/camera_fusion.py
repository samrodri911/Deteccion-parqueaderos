"""Evaluación multicámara, muestreo temporal y selección de mejor cámara por espacio."""

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import ConfigurationError, EvaluationError
from app.detection.detection_models import VehicleDetection
from app.fusion.observation_scorer import score_camera_space
from app.geometry.geometry_manager import CameraGeometryConfig
from app.visibility.occlusion_analyzer import (
    evaluate_frame_dynamic_occlusion,
    evaluate_static_occlusion,
)
from app.visibility.visibility_analyzer import (
    build_space_mask,
    evaluate_camera_general_quality,
    evaluate_geometric_visibility,
    evaluate_perspective,
    evaluate_roi_image_quality,
)
from app.visibility.visibility_models import (
    AlternativeCameraOption,
    CameraSelectionResult,
    CameraSpaceEvaluation,
    CorrespondenceType,
    EvaluationConfig,
    EvaluationWeights,
    ImageQualityMetrics,
    ObservationQualityLevel,
    OcclusionMetrics,
    PhysicalSpaceMapping,
    SelectionConfidence,
    SpaceCameraRef,
    TemporalQualityMetrics,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CameraEvaluationInput:
    """Entrada de una cámara ya muestreada para evaluación sin releer el video."""

    geometry: CameraGeometryConfig
    source_name: str
    sampled_frames: Sequence[tuple[int, np.ndarray]]  # (frame_idx, image_bgr)
    declared_fps: float | None = None
    detections_by_frame: dict[int, Sequence[VehicleDetection]] | None = None


def sample_video_frames(
    video_path: str | Path,
    num_samples: int = 10,
) -> tuple[list[tuple[int, np.ndarray]], float | None]:
    """Muestrea ``num_samples`` fotogramas uniformemente sin cargar el video completo en memoria."""
    path = Path(video_path)
    if not path.is_file():
        raise EvaluationError(f"Video no encontrado para muestreo: '{path}'.")
    if num_samples <= 0:
        return ([], None)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise EvaluationError(f"No se pudo abrir el video para muestreo: '{path}'.")

    try:
        declared_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = declared_fps if declared_fps > 0.0 else None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames > 0:
            if num_samples == 1:
                indices = [0]
            else:
                step = max(1, (total_frames - 1) // max(1, num_samples - 1))
                indices = sorted(
                    {
                        min(total_frames - 1, int(round(i * (total_frames - 1) / float(num_samples - 1))))
                        for i in range(num_samples)
                    }
                )
                if len(indices) == 1 and total_frames > 1:
                    indices = [0, min(total_frames - 1, step)]
        else:
            indices = list(range(num_samples))

        samples: list[tuple[int, np.ndarray]] = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(idx))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                samples.append((idx, frame))
        return (samples, fps)
    finally:
        cap.release()


def load_multicamera_evaluation_config(
    yaml_path: str | Path,
) -> tuple[EvaluationConfig, list[PhysicalSpaceMapping]]:
    """Carga pesos, umbrales y correspondencias explícitas desde YAML."""
    path = Path(yaml_path)
    if not path.is_file():
        raise ConfigurationError(f"Archivo de configuración multicámara no encontrado: '{path}'.")

    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Error al parsear YAML '{path}': {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigurationError(f"'{path}' debe contener un diccionario raíz.")

    w_raw = raw.get("weights", {}) or {}
    weights = EvaluationWeights(
        visibility=float(w_raw.get("visibility", 0.30)),
        occlusion=float(w_raw.get("occlusion", 0.25)),
        perspective=float(w_raw.get("perspective", 0.20)),
        image_quality=float(w_raw.get("image_quality", 0.15)),
        temporal_stability=float(w_raw.get("temporal_stability", 0.10)),
    )
    cfg = EvaluationConfig(
        weights=weights,
        num_temporal_samples=int(raw.get("num_temporal_samples", 10)),
        min_visible_ratio=float(raw.get("min_visible_ratio", 0.15)),
        min_selection_score=float(raw.get("min_selection_score", 0.45)),
        require_valid_calibration=bool(raw.get("require_valid_calibration", False)),
        dynamic_occlusion_min_overlap=float(raw.get("dynamic_occlusion_min_overlap", 0.10)),
        use_detector_for_dynamic_occlusion=bool(raw.get("use_detector_for_dynamic_occlusion", True)),
    )

    mappings: list[PhysicalSpaceMapping] = []
    for entry in raw.get("space_mappings", []) or []:
        global_id = str(entry["global_space_id"])
        refs = tuple(
            SpaceCameraRef(
                camera_id=str(ref["camera_id"]),
                local_space_id=str(ref["local_space_id"]),
            )
            for ref in entry.get("camera_refs", [])
        )
        ctype = (
            CorrespondenceType.EXPLICIT_SHARED
            if len(refs) >= 2
            else (CorrespondenceType.SINGLE_CAMERA if len(refs) == 1 else CorrespondenceType.UNMAPPED)
        )
        mappings.append(
            PhysicalSpaceMapping(
                global_space_id=global_id,
                camera_refs=refs,
                correspondence_type=ctype,
                notes=str(entry.get("notes", "")),
            )
        )

    return (cfg, mappings)


def _compute_temporal_metrics(
    frame_indices: tuple[int, ...],
    sharpness_vals: Sequence[float],
    brightness_vals: Sequence[float],
    occlusion_vals: Sequence[float],
) -> TemporalQualityMetrics:
    n = len(frame_indices)
    if n == 0:
        return TemporalQualityMetrics(0, (), 0.0, 0.0, 0.0, 0.0)

    sharp_arr = np.asarray(sharpness_vals, dtype=np.float64)
    bright_arr = np.asarray(brightness_vals, dtype=np.float64)
    occ_arr = np.asarray(occlusion_vals, dtype=np.float64)

    sharp_mean = float(np.mean(sharp_arr))
    sharp_cv = float(np.std(sharp_arr) / sharp_mean) if sharp_mean > 1e-6 else 0.0
    bright_std = float(np.std(bright_arr))
    occ_std = float(np.std(occ_arr))

    # Penalización acotada de variabilidad: CV nitidez, std brillo y std oclusión.
    penalty = min(1.0, 0.35 * min(1.0, sharp_cv) + 0.30 * min(1.0, bright_std / 40.0) + 0.35 * min(1.0, occ_std / 0.35))
    consistency = max(0.0, min(1.0, 1.0 - penalty))

    return TemporalQualityMetrics(
        sample_count=n,
        frame_indices=frame_indices,
        sharpness_cv=sharp_cv,
        brightness_std=bright_std,
        occlusion_std=occ_std,
        quality_consistency_score=consistency,
    )


class MultiCameraEvaluator:
    """Evalúa individualmente cada par (cámara, espacio) reutilizando métricas estáticas."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config if config is not None else EvaluationConfig()

    def evaluate_camera(
        self,
        cam_input: CameraEvaluationInput,
        local_to_global: dict[tuple[str, str], str] | None = None,
    ) -> list[CameraSpaceEvaluation]:
        """Evalúa todos los espacios de una cámara sobre los fotogramas muestreados."""
        t0 = time.perf_counter()
        geom = cam_input.geometry
        cam_id = geom.camera_id
        frames_only = [img for _, img in cam_input.sampled_frames]
        frame_indices = tuple(idx for idx, _ in cam_input.sampled_frames)

        general_quality = evaluate_camera_general_quality(
            camera_id=cam_id,
            frames_bgr=frames_only,
            declared_fps=cam_input.declared_fps,
            calibration=geom.calibration,
        )

        mapper: CoordinateMapper | None = None
        if geom.calibration is not None and geom.calibration.is_valid:
            mapper = CoordinateMapper(geom.calibration)

        resolution = (
            (frames_only[0].shape[1], frames_only[0].shape[0])
            if frames_only
            else geom.reference_resolution
        )
        det_map = cam_input.detections_by_frame or {}

        results: list[CameraSpaceEvaluation] = []
        for space in geom.spaces:
            global_id = (
                local_to_global.get((cam_id, space.space_id), f"{cam_id}:{space.space_id}")
                if local_to_global is not None
                else f"{cam_id}:{space.space_id}"
            )

            # 1. Métricas estáticas (calculadas una sola vez por espacio).
            static_ratio, static_occluders = evaluate_static_occlusion(space, geom.zones)
            perspective = evaluate_perspective(space, resolution)
            roi_mask, roi_bbox = build_space_mask(space, resolution)

            # 2. Métricas dinámicas sobre los fotogramas muestreados.
            iq_samples: list[ImageQualityMetrics] = []
            dyn_occ_vals: list[float] = []
            amb_occ_vals: list[float] = []
            dyn_occ_hits = 0
            amb_occ_hits = 0

            for f_idx, frame_bgr in cam_input.sampled_frames:
                iq_samples.append(evaluate_roi_image_quality(frame_bgr, roi_mask, roi_bbox))
                frame_dets = det_map.get(f_idx, ())
                dyn = evaluate_frame_dynamic_occlusion(
                    space=space,
                    detections=frame_dets,
                    frame_resolution=resolution,
                    mapper=mapper,
                    min_overlap=self.config.dynamic_occlusion_min_overlap,
                )
                dyn_occ_vals.append(dyn.confirmed_occluded_ratio)
                amb_occ_vals.append(dyn.ambiguous_overlap_ratio)
                if dyn.confirmed_occluded_ratio >= self.config.dynamic_occlusion_min_overlap:
                    dyn_occ_hits += 1
                if dyn.ambiguous_overlap_ratio >= self.config.dynamic_occlusion_min_overlap:
                    amb_occ_hits += 1

            n_samples = len(iq_samples)
            if n_samples > 0:
                nf = float(n_samples)
                iq_agg = ImageQualityMetrics(
                    sharpness_laplacian=sum(m.sharpness_laplacian for m in iq_samples) / nf,
                    mean_brightness=sum(m.mean_brightness for m in iq_samples) / nf,
                    contrast_std=sum(m.contrast_std for m in iq_samples) / nf,
                    overexposed_ratio=sum(m.overexposed_ratio for m in iq_samples) / nf,
                    underexposed_ratio=sum(m.underexposed_ratio for m in iq_samples) / nf,
                    noise_estimate=sum(m.noise_estimate for m in iq_samples) / nf,
                )
                occ_metrics = OcclusionMetrics(
                    static_occluded_ratio=static_ratio,
                    static_occluders=static_occluders,
                    dynamic_occluded_ratio_mean=sum(dyn_occ_vals) / nf,
                    dynamic_occluded_ratio_max=max(dyn_occ_vals),
                    dynamic_occlusion_frequency=dyn_occ_hits / nf,
                    ambiguous_overlap_ratio_mean=sum(amb_occ_vals) / nf,
                    ambiguous_overlap_frequency=amb_occ_hits / nf,
                    samples_evaluated=n_samples,
                )
                temporal = _compute_temporal_metrics(
                    frame_indices=frame_indices,
                    sharpness_vals=[m.sharpness_laplacian for m in iq_samples],
                    brightness_vals=[m.mean_brightness for m in iq_samples],
                    occlusion_vals=dyn_occ_vals,
                )
            else:
                iq_agg = ImageQualityMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                occ_metrics = OcclusionMetrics(
                    static_occluded_ratio=static_ratio,
                    static_occluders=static_occluders,
                    dynamic_occluded_ratio_mean=0.0,
                    dynamic_occluded_ratio_max=0.0,
                    dynamic_occlusion_frequency=0.0,
                    ambiguous_overlap_ratio_mean=0.0,
                    ambiguous_overlap_frequency=0.0,
                    samples_evaluated=0,
                )
                temporal = TemporalQualityMetrics(0, (), 0.0, 0.0, 0.0, 0.0)

            visibility = evaluate_geometric_visibility(
                space=space,
                calibration=geom.calibration,
                static_occluded_ratio=static_ratio,
                dynamic_occluded_ratio_mean=occ_metrics.dynamic_occluded_ratio_mean,
            )

            results.append(
                score_camera_space(
                    camera_id=cam_id,
                    local_space_id=space.space_id,
                    global_space_id=global_id,
                    source_name=cam_input.source_name,
                    camera_general_quality=general_quality,
                    visibility=visibility,
                    occlusion=occ_metrics,
                    perspective=perspective,
                    image_quality=iq_agg,
                    temporal=temporal,
                    config=self.config,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Evaluación completada | camera_id=%s | espacios=%d | muestras=%d | %.1f ms",
            cam_id,
            len(results),
            len(frame_indices),
            elapsed_ms,
        )
        return results

    def evaluate_all(
        self,
        camera_inputs: Sequence[CameraEvaluationInput],
        mappings: Sequence[PhysicalSpaceMapping] | None = None,
    ) -> dict[str, list[CameraSpaceEvaluation]]:
        """Evalúa múltiples cámaras agrupando por ``global_space_id`` según mapeos explícitos.

        Nunca fusiona espacios por coincidencia accidental de ``local_space_id``.
        """
        local_to_global: dict[tuple[str, str], str] = {}
        if mappings:
            for mapping in mappings:
                for ref in mapping.camera_refs:
                    local_to_global[(ref.camera_id, ref.local_space_id)] = mapping.global_space_id

        grouped: dict[str, list[CameraSpaceEvaluation]] = {}
        for cam_input in camera_inputs:
            for ev in self.evaluate_camera(cam_input, local_to_global=local_to_global):
                grouped.setdefault(ev.global_space_id, []).append(ev)
        return grouped


class CameraSelectionService:
    """Selecciona la mejor cámara y alternativas por espacio físico con opción de abstención."""

    def __init__(self, config: EvaluationConfig | None = None) -> None:
        self.config = config if config is not None else EvaluationConfig()

    def select_best_camera(
        self,
        global_space_id: str,
        evaluations: Sequence[CameraSpaceEvaluation],
        correspondence_type: CorrespondenceType = CorrespondenceType.SINGLE_CAMERA,
    ) -> CameraSelectionResult:
        """Elige la cámara principal si alguna supera ``min_selection_score``."""
        if not evaluations:
            return CameraSelectionResult(
                global_space_id=global_space_id,
                correspondence_type=CorrespondenceType.UNMAPPED,
                has_reliable_camera=False,
                selected_camera_id=None,
                selected_local_space_id=None,
                selected_score=None,
                quality_level=ObservationQualityLevel.INSUFFICIENT_DATA,
                reasons=(),
                limitations=("no existen evaluaciones disponibles para este espacio",),
                alternatives=(),
                margin_over_second=None,
                selection_confidence=SelectionConfidence.NONE,
            )

        eligible = [
            ev
            for ev in evaluations
            if ev.quality_level
            not in (ObservationQualityLevel.NOT_OBSERVABLE, ObservationQualityLevel.INSUFFICIENT_DATA)
        ]
        ranked = sorted(
            eligible,
            key=lambda ev: (-ev.overall_score, -ev.visibility_score, -ev.occlusion_score, ev.camera_id),
        )

        if not ranked:
            all_lims = tuple(dict.fromkeys(lim for ev in evaluations for lim in ev.limitations))
            first_level = evaluations[0].quality_level
            return CameraSelectionResult(
                global_space_id=global_space_id,
                correspondence_type=correspondence_type,
                has_reliable_camera=False,
                selected_camera_id=None,
                selected_local_space_id=None,
                selected_score=None,
                quality_level=first_level,
                reasons=(),
                limitations=all_lims or ("ninguna cámara puede observar este espacio",),
                alternatives=(),
                margin_over_second=None,
                selection_confidence=SelectionConfidence.NONE,
            )

        best = ranked[0]
        alternatives = tuple(
            AlternativeCameraOption(
                camera_id=ev.camera_id,
                local_space_id=ev.local_space_id,
                overall_score=ev.overall_score,
                quality_level=ev.quality_level,
            )
            for ev in ranked[1:]
        )
        margin = (best.overall_score - ranked[1].overall_score) if len(ranked) >= 2 else None

        if best.overall_score < self.config.min_selection_score:
            return CameraSelectionResult(
                global_space_id=global_space_id,
                correspondence_type=correspondence_type,
                has_reliable_camera=False,
                selected_camera_id=None,
                selected_local_space_id=None,
                selected_score=best.overall_score,
                quality_level=best.quality_level,
                reasons=(),
                limitations=best.limitations
                + (
                    f"mejor puntuación ({best.overall_score:.2f}) inferior al umbral "
                    f"mínimo ({self.config.min_selection_score:.2f})",
                ),
                alternatives=alternatives,
                margin_over_second=margin,
                selection_confidence=SelectionConfidence.NONE,
            )

        if best.overall_score >= 0.75 and (margin is None or margin >= 0.10):
            confidence = SelectionConfidence.HIGH
        elif best.overall_score >= 0.55:
            confidence = SelectionConfidence.MEDIUM
        else:
            confidence = SelectionConfidence.LOW

        reasons = list(best.reasons)
        if margin is not None:
            reasons.append(f"ventaja de +{margin:.2f} sobre la segunda cámara ({ranked[1].camera_id})")
        else:
            reasons.append("única cámara elegible para este espacio")

        return CameraSelectionResult(
            global_space_id=global_space_id,
            correspondence_type=correspondence_type,
            has_reliable_camera=True,
            selected_camera_id=best.camera_id,
            selected_local_space_id=best.local_space_id,
            selected_score=best.overall_score,
            quality_level=best.quality_level,
            reasons=tuple(reasons),
            limitations=best.limitations,
            alternatives=alternatives,
            margin_over_second=margin,
            selection_confidence=confidence,
        )

    def select_all(
        self,
        evaluations_by_global_space: dict[str, Sequence[CameraSpaceEvaluation]],
        mappings: Sequence[PhysicalSpaceMapping] | None = None,
    ) -> dict[str, CameraSelectionResult]:
        """Selecciona la mejor cámara para cada espacio global evaluado."""
        corr_by_id = {m.global_space_id: m.correspondence_type for m in (mappings or ())}
        selections: dict[str, CameraSelectionResult] = {}
        for global_id, evals in evaluations_by_global_space.items():
            ctype = corr_by_id.get(
                global_id,
                CorrespondenceType.EXPLICIT_SHARED if len({e.camera_id for e in evals}) >= 2 else CorrespondenceType.SINGLE_CAMERA,
            )
            selections[global_id] = self.select_best_camera(global_id, evals, correspondence_type=ctype)
        return selections
