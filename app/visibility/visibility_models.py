"""Contratos tipados para evaluación multicámara de visibilidad y calidad (Fase 4).

Este módulo no importa OpenCV para mantener los contratos desacoplados.
No clasifica espacios como libres u ocupados (``FREE``/``OCCUPIED``/``UNKNOWN``).
"""

from dataclasses import dataclass, field
from enum import Enum
import math

from app.common.exceptions import ConfigurationError
from app.geometry.parking_space import SpaceOrigin


class ObservationQualityLevel(str, Enum):
    """Clasificación legible de la calidad de observación cámara-espacio."""

    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    NOT_OBSERVABLE = "not_observable"
    INSUFFICIENT_DATA = "insufficient_data"


class SelectionConfidence(str, Enum):
    """Nivel de confianza de la selección de cámara para un espacio."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


class CorrespondenceType(str, Enum):
    """Relación geométrica conocida entre las cámaras que observan un espacio."""

    EXPLICIT_SHARED = "explicit_shared"
    SINGLE_CAMERA = "single_camera"
    UNMAPPED = "unmapped"


@dataclass(frozen=True)
class CameraGeneralQuality:
    """Calidad general de la fuente de video (independiente de cada espacio)."""

    camera_id: str
    resolution: tuple[int, int]
    declared_fps: float | None
    calibration_valid: bool
    calibration_error_px: float | None
    frame_sharpness_mean: float
    frame_brightness_mean: float
    frame_contrast_mean: float
    frame_noise_mean: float
    samples_evaluated: int


@dataclass(frozen=True)
class VisibilityMetrics:
    """Separa visibilidad geométrica (FOV) de visibilidad efectiva (tras oclusiones).

    ``effective_visible_ratio_mean`` se reporta como información descriptiva;
    para evitar doble penalización, ``score_visibility`` utiliza únicamente
    la cobertura FOV, el borde, el origen del polígono y la calibración.
    """

    fov_visible_ratio: float
    clipped_at_border: bool
    border_contact_ratio: float
    effective_visible_ratio_static: float
    effective_visible_ratio_mean: float
    calibration_valid: bool
    calibration_error_px: float | None
    space_origin: SpaceOrigin
    enabled: bool


@dataclass(frozen=True)
class OcclusionMetrics:
    """Métricas separadas de oclusiones estáticas, dinámicas confirmadas y ambiguas."""

    static_occluded_ratio: float
    static_occluders: tuple[str, ...]
    dynamic_occluded_ratio_mean: float
    dynamic_occluded_ratio_max: float
    dynamic_occlusion_frequency: float
    ambiguous_overlap_ratio_mean: float
    ambiguous_overlap_frequency: float
    samples_evaluated: int


@dataclass(frozen=True)
class PerspectiveMetrics:
    """Resolución geométrica y compresión de perspectiva del espacio en píxeles."""

    pixel_area: float
    min_side_px: float
    foreshortening_ratio: float
    relative_depth: float


@dataclass(frozen=True)
class ImageQualityMetrics:
    """Calidad óptica/radiométrica dentro del ROI del espacio (sin duplicar área)."""

    sharpness_laplacian: float
    mean_brightness: float
    contrast_std: float
    overexposed_ratio: float
    underexposed_ratio: float
    noise_estimate: float


@dataclass(frozen=True)
class TemporalQualityMetrics:
    """Estabilidad temporal de la observación a lo largo de los fotogramas muestreados."""

    sample_count: int
    frame_indices: tuple[int, ...]
    sharpness_cv: float
    brightness_std: float
    occlusion_std: float
    quality_consistency_score: float


@dataclass(frozen=True)
class EvaluationWeights:
    """Pesos iniciales configurables para la puntuación global de observación.

    IMPORTANTE: son **hipótesis iniciales** transparentes y configurables vía YAML,
    no parámetros validados científicamente con ground truth multicámara.
    """

    visibility: float = 0.30
    occlusion: float = 0.25
    perspective: float = 0.20
    image_quality: float = 0.15
    temporal_stability: float = 0.10

    def __post_init__(self) -> None:
        values = (
            self.visibility,
            self.occlusion,
            self.perspective,
            self.image_quality,
            self.temporal_stability,
        )
        if any(not math.isfinite(v) or v < 0.0 for v in values):
            raise ConfigurationError(f"Los pesos de evaluación deben ser finitos y >= 0: {values}.")
        total = sum(values)
        if abs(total - 1.0) > 1e-6:
            raise ConfigurationError(
                f"Los pesos de evaluación deben sumar 1.0 (suma actual={total:.6f})."
            )


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuración externa de evaluación y selección multicámara."""

    weights: EvaluationWeights = field(default_factory=EvaluationWeights)
    num_temporal_samples: int = 10
    min_visible_ratio: float = 0.15
    min_selection_score: float = 0.45
    require_valid_calibration: bool = False
    dynamic_occlusion_min_overlap: float = 0.10
    use_detector_for_dynamic_occlusion: bool = True

    def __post_init__(self) -> None:
        if self.num_temporal_samples < 0:
            raise ConfigurationError(
                f"num_temporal_samples debe ser >= 0 (recibido: {self.num_temporal_samples})."
            )
        if not (0.0 <= self.min_visible_ratio <= 1.0):
            raise ConfigurationError(
                f"min_visible_ratio debe estar en [0, 1] (recibido: {self.min_visible_ratio})."
            )
        if not (0.0 <= self.min_selection_score <= 1.0):
            raise ConfigurationError(
                f"min_selection_score debe estar en [0, 1] (recibido: {self.min_selection_score})."
            )
        if not (0.0 < self.dynamic_occlusion_min_overlap <= 1.0):
            raise ConfigurationError(
                "dynamic_occlusion_min_overlap debe estar en (0, 1] "
                f"(recibido: {self.dynamic_occlusion_min_overlap})."
            )


@dataclass(frozen=True)
class CameraSpaceEvaluation:
    """Evaluación completa y trazable de una combinación (cámara, espacio)."""

    camera_id: str
    local_space_id: str
    global_space_id: str
    source_name: str
    frame_indices: tuple[int, ...]
    camera_general_quality: CameraGeneralQuality | None
    visibility: VisibilityMetrics
    occlusion: OcclusionMetrics
    perspective: PerspectiveMetrics
    image_quality: ImageQualityMetrics
    temporal: TemporalQualityMetrics
    visibility_score: float
    occlusion_score: float
    perspective_score: float
    image_quality_score: float
    temporal_stability_score: float
    overall_score: float
    quality_level: ObservationQualityLevel
    reasons: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class SpaceCameraRef:
    """Referencia explícita a un espacio local dentro de una cámara concreta."""

    camera_id: str
    local_space_id: str


@dataclass(frozen=True)
class PhysicalSpaceMapping:
    """Correspondencia explícita entre cámaras para un mismo espacio físico.

    Nunca se asume equivalencia únicamente por compartir el mismo ``space_id`` local.
    """

    global_space_id: str
    camera_refs: tuple[SpaceCameraRef, ...]
    correspondence_type: CorrespondenceType = CorrespondenceType.EXPLICIT_SHARED
    notes: str = ""


@dataclass(frozen=True)
class AlternativeCameraOption:
    """Cámara alternativa evaluada para un mismo espacio físico."""

    camera_id: str
    local_space_id: str
    overall_score: float
    quality_level: ObservationQualityLevel


@dataclass(frozen=True)
class CameraSelectionResult:
    """Resultado trazable de la selección de mejor cámara para un espacio físico."""

    global_space_id: str
    correspondence_type: CorrespondenceType
    has_reliable_camera: bool
    selected_camera_id: str | None
    selected_local_space_id: str | None
    selected_score: float | None
    quality_level: ObservationQualityLevel
    reasons: tuple[str, ...]
    limitations: tuple[str, ...]
    alternatives: tuple[AlternativeCameraOption, ...]
    margin_over_second: float | None
    selection_confidence: SelectionConfidence
