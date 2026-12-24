"""Carga y validación de configuración general desde YAML y secretos desde .env."""

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
from typing import Any

from dotenv import load_dotenv
import yaml

from app.common.enums import ColorSpace, SourceType
from app.common.exceptions import ConfigurationError
from app.common.models.camera import CameraConfig
from app.detection.detection_models import DetectorConfig
from app.tracking.tracking_models import TrackerConfig
from app.visualization.detection_viewer import ViewerConfig

_ENV_PLACEHOLDER_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class ProcessingConfig:
    """Parámetros configurables del pipeline de preprocesamiento con OpenCV."""

    resize_width: int | None = None
    resize_height: int | None = None
    keep_aspect_ratio: bool = True
    color_space: ColorSpace = ColorSpace.BGR
    gaussian_blur_kernel: int | None = None
    brightness_beta: float = 0.0
    contrast_alpha: float = 1.0

    def __post_init__(self) -> None:
        if self.resize_width is not None and self.resize_width <= 0:
            raise ConfigurationError(
                f"resize_width debe ser > 0 (recibido: {self.resize_width})."
            )
        if self.resize_height is not None and self.resize_height <= 0:
            raise ConfigurationError(
                f"resize_height debe ser > 0 (recibido: {self.resize_height})."
            )
        if self.gaussian_blur_kernel is not None:
            if self.gaussian_blur_kernel < 3 or self.gaussian_blur_kernel % 2 == 0:
                raise ConfigurationError(
                    "gaussian_blur_kernel debe ser un entero impar >= 3 "
                    f"(recibido: {self.gaussian_blur_kernel})."
                )
        if self.contrast_alpha <= 0:
            raise ConfigurationError(
                f"contrast_alpha debe ser > 0 (recibido: {self.contrast_alpha})."
            )


@dataclass(frozen=True)
class AppConfig:
    """Configuración raíz de la aplicación (Fase 1 y secciones opcionales de Fase 2)."""

    log_level: str = "INFO"
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    cameras: list[CameraConfig] = field(default_factory=list)
    detection: DetectorConfig | None = None
    tracking: TrackerConfig | None = None
    visualization: ViewerConfig | None = None


def _resolve_env_placeholders(value: str) -> str:
    """Reemplaza placeholders ``${VAR_NAME}`` usando variables de entorno."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        env_value = os.getenv(var_name)
        if env_value is None or env_value == "":
            raise ConfigurationError(
                f"Falta la variable de entorno requerida: '{var_name}'."
            )
        return env_value

    return _ENV_PLACEHOLDER_PATTERN.sub(_replace, value)


def _parse_processing_config(raw: dict[str, Any]) -> ProcessingConfig:
    color_raw = str(raw.get("color_space", ColorSpace.BGR.value)).lower()
    try:
        color_space = ColorSpace(color_raw)
    except ValueError as exc:
        valid = ", ".join(cs.value for cs in ColorSpace)
        raise ConfigurationError(
            f"color_space inválido '{color_raw}'. Valores válidos: {valid}."
        ) from exc

    return ProcessingConfig(
        resize_width=raw.get("resize_width"),
        resize_height=raw.get("resize_height"),
        keep_aspect_ratio=bool(raw.get("keep_aspect_ratio", True)),
        color_space=color_space,
        gaussian_blur_kernel=raw.get("gaussian_blur_kernel"),
        brightness_beta=float(raw.get("brightness_beta", 0.0)),
        contrast_alpha=float(raw.get("contrast_alpha", 1.0)),
    )


def _parse_camera_config(raw: dict[str, Any], index: int) -> CameraConfig:
    if not isinstance(raw, dict):
        raise ConfigurationError(f"La entrada cameras[{index}] debe ser un objeto YAML.")

    camera_id = raw.get("camera_id")
    name = raw.get("name", camera_id)
    source_type_raw = raw.get("source_type")
    source = raw.get("source")

    if camera_id is None or source_type_raw is None or source is None:
        raise ConfigurationError(
            f"cameras[{index}] requiere los campos 'camera_id', 'source_type' y 'source'."
        )

    try:
        source_type = SourceType(str(source_type_raw).lower())
    except ValueError as exc:
        valid = ", ".join(st.value for st in SourceType)
        raise ConfigurationError(
            f"[{camera_id}] source_type inválido '{source_type_raw}'. Valores válidos: {valid}."
        ) from exc

    if isinstance(source, str):
        source = _resolve_env_placeholders(source)
    elif source_type == SourceType.WEBCAM and isinstance(source, int):
        pass
    else:
        raise ConfigurationError(
            f"[{camera_id}] Tipo de 'source' no compatible para '{source_type.value}'."
        )

    return CameraConfig(
        camera_id=str(camera_id),
        name=str(name),
        source=source,
        source_type=source_type,
        frame_step=int(raw.get("frame_step", 1)),
        target_fps=(
            float(raw["target_fps"]) if raw.get("target_fps") is not None else None
        ),
        pace_sleep=bool(raw.get("pace_sleep", False)),
        use_grab_skip=bool(raw.get("use_grab_skip", True)),
        max_reconnect_attempts=int(raw.get("max_reconnect_attempts", 3)),
        reconnect_delay_seconds=float(raw.get("reconnect_delay_seconds", 1.0)),
    )


def load_config(
    yaml_path: str | Path,
    env_path: str | Path | None = None,
) -> AppConfig:
    """Carga configuración general desde YAML y secretos opcionales desde ``.env``."""
    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path), override=False)
    else:
        load_dotenv(override=False)

    path = Path(yaml_path)
    if not path.is_file():
        raise ConfigurationError(f"Archivo de configuración no encontrado: '{path}'.")

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Error al parsear YAML '{path}': {exc}") from exc

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ConfigurationError(f"El archivo YAML '{path}' debe contener un diccionario raíz.")

    processing_raw = data.get("processing", {})
    if not isinstance(processing_raw, dict):
        raise ConfigurationError("La sección 'processing' debe ser un objeto YAML.")

    cameras_raw = data.get("cameras", [])
    if not isinstance(cameras_raw, list):
        raise ConfigurationError("La sección 'cameras' debe ser una lista YAML.")

    cameras = [
        _parse_camera_config(item, idx) for idx, item in enumerate(cameras_raw)
    ]
    seen_ids: set[str] = set()
    for cam in cameras:
        if cam.camera_id in seen_ids:
            raise ConfigurationError(f"camera_id duplicado en configuración: '{cam.camera_id}'.")
        seen_ids.add(cam.camera_id)

    detection_cfg: DetectorConfig | None = None
    if "detection" in data and data["detection"] is not None:
        detection_raw = data["detection"]
        if not isinstance(detection_raw, dict):
            raise ConfigurationError("La sección 'detection' debe ser un objeto YAML.")
        detection_cfg = _parse_detection_config(detection_raw)

    tracking_cfg: TrackerConfig | None = None
    if "tracking" in data and data["tracking"] is not None:
        tracking_raw = data["tracking"]
        if not isinstance(tracking_raw, dict):
            raise ConfigurationError("La sección 'tracking' debe ser un objeto YAML.")
        tracking_cfg = _parse_tracking_config(tracking_raw)

    visualization_cfg: ViewerConfig | None = None
    if "visualization" in data and data["visualization"] is not None:
        vis_raw = data["visualization"]
        if not isinstance(vis_raw, dict):
            raise ConfigurationError("La sección 'visualization' debe ser un objeto YAML.")
        visualization_cfg = _parse_visualization_config(vis_raw)

    return AppConfig(
        log_level=str(data.get("log_level", "INFO")),
        processing=_parse_processing_config(processing_raw),
        cameras=cameras,
        detection=detection_cfg,
        tracking=tracking_cfg,
        visualization=visualization_cfg,
    )


def _parse_detection_config(raw: dict[str, Any]) -> DetectorConfig:
    classes_raw = raw.get("allowed_classes", [2, 3, 5, 7])
    if not isinstance(classes_raw, (list, tuple)):
        raise ConfigurationError("'detection.allowed_classes' debe ser una lista de enteros.")
    return DetectorConfig(
        model_path=str(raw.get("model_path", "models/yolo11s.pt")),
        confidence_threshold=float(raw.get("confidence_threshold", 0.25)),
        iou_threshold=float(raw.get("iou_threshold", 0.45)),
        imgsz=int(raw.get("imgsz", 640)),
        device=str(raw.get("device", "auto")),
        allowed_classes=tuple(int(c) for c in classes_raw),
        inference_interval=int(raw.get("inference_interval", 1)),
    )


def _parse_tracking_config(raw: dict[str, Any]) -> TrackerConfig:
    return TrackerConfig(
        track_high_thresh=float(raw.get("track_high_thresh", 0.5)),
        track_low_thresh=float(raw.get("track_low_thresh", 0.1)),
        new_track_thresh=float(raw.get("new_track_thresh", 0.6)),
        match_thresh=float(raw.get("match_thresh", 0.8)),
        track_buffer=int(raw.get("track_buffer", 30)),
        frame_rate=float(raw.get("frame_rate", 30.0)),
        fuse_score=bool(raw.get("fuse_score", True)),
    )


def _parse_visualization_config(raw: dict[str, Any]) -> ViewerConfig:
    try:
        return ViewerConfig(
            show_boxes=bool(raw.get("show_boxes", True)),
            show_labels=bool(raw.get("show_labels", True)),
            show_confidence=bool(raw.get("show_confidence", True)),
            show_track_id=bool(raw.get("show_track_id", True)),
            show_center=bool(raw.get("show_center", True)),
            show_bottom_center=bool(raw.get("show_bottom_center", True)),
            show_hud=bool(raw.get("show_hud", True)),
            color_by=str(raw.get("color_by", "track_id")),
        )
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
