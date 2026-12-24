"""Módulo de evaluación de visibilidad, calidad de imagen y oclusiones (Fase 4)."""

from app.visibility.occlusion_analyzer import (
    FrameDynamicOcclusion,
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
    CameraGeneralQuality,
    CameraSelectionResult,
    CameraSpaceEvaluation,
    CorrespondenceType,
    EvaluationConfig,
    EvaluationWeights,
    ImageQualityMetrics,
    ObservationQualityLevel,
    OcclusionMetrics,
    PerspectiveMetrics,
    PhysicalSpaceMapping,
    SelectionConfidence,
    SpaceCameraRef,
    TemporalQualityMetrics,
    VisibilityMetrics,
)

__all__ = [
    "AlternativeCameraOption",
    "CameraGeneralQuality",
    "CameraSelectionResult",
    "CameraSpaceEvaluation",
    "CorrespondenceType",
    "EvaluationConfig",
    "EvaluationWeights",
    "FrameDynamicOcclusion",
    "ImageQualityMetrics",
    "ObservationQualityLevel",
    "OcclusionMetrics",
    "PerspectiveMetrics",
    "PhysicalSpaceMapping",
    "SelectionConfidence",
    "SpaceCameraRef",
    "TemporalQualityMetrics",
    "VisibilityMetrics",
    "build_space_mask",
    "evaluate_camera_general_quality",
    "evaluate_frame_dynamic_occlusion",
    "evaluate_geometric_visibility",
    "evaluate_perspective",
    "evaluate_roi_image_quality",
    "evaluate_static_occlusion",
]
