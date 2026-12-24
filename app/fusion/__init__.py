"""Módulo de puntuación y selección multicámara por espacio (Fase 4)."""

from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    CameraSelectionService,
    MultiCameraEvaluator,
    load_multicamera_evaluation_config,
    sample_video_frames,
)
from app.fusion.observation_scorer import (
    score_camera_space,
    score_image_quality,
    score_occlusion,
    score_perspective,
    score_temporal_stability,
    score_visibility,
)

__all__ = [
    "CameraEvaluationInput",
    "CameraSelectionService",
    "MultiCameraEvaluator",
    "load_multicamera_evaluation_config",
    "sample_video_frames",
    "score_camera_space",
    "score_image_quality",
    "score_occlusion",
    "score_perspective",
    "score_temporal_stability",
    "score_visibility",
]
