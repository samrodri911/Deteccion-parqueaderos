"""Detector de vehículos basado en Ultralytics YOLO.

Los objetos internos de Ultralytics (``YOLO``, ``Results``, ``Boxes``) permanecen
estrictamente encapsulados dentro de este módulo.
"""

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.common.enums import ColorSpace
from app.common.exceptions import DetectionError
from app.common.models.frame import ProcessedFrame
from app.detection.detection_models import (
    COCO_PERSON_CLASS_ID,
    COCO_PERSON_CLASS_NAME,
    COCO_VEHICLE_CLASSES,
    DetectorConfig,
    PedestrianDetection,
    SceneDetectionBatch,
    VehicleDetection,
)
from app.detection.detector import BaseDetector
from app.evaluation.metrics import compute_iou

logger = logging.getLogger(__name__)


def _resolve_device(requested: str) -> str:
    """Resuelve el dispositivo de inferencia ('auto', 'cuda', 'cuda:0', 'cpu')."""
    normalized = requested.strip().lower()
    if normalized != "auto":
        if normalized.startswith("cuda"):
            import torch

            if not torch.cuda.is_available():
                raise DetectionError(
                    f"Se solicitó '{requested}', pero CUDA no está disponible en PyTorch."
                )
        return normalized

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        logger.warning("PyTorch no disponible al resolver 'auto'; se usará CPU.")
    return "cpu"


def _prepare_input_image(frame: ProcessedFrame) -> np.ndarray:
    """Adapta ``frame.processed_image`` al formato BGR que espera Ultralytics."""
    image = frame.processed_image
    if frame.color_space == ColorSpace.BGR:
        return image
    if frame.color_space == ColorSpace.RGB:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if frame.color_space == ColorSpace.GRAY:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    raise DetectionError(f"Espacio de color no soportado para YOLO: {frame.color_space}.")


def _clamp_and_scale_bbox(
    xyxy: tuple[float, float, float, float],
    processed_resolution: tuple[int, int],
    original_resolution: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """Reescala ``(x1, y1, x2, y2)`` al fotograma original y aplica clamping."""
    proc_w, proc_h = processed_resolution
    orig_w, orig_h = original_resolution
    scale_x = orig_w / proc_w
    scale_y = orig_h / proc_h

    x1 = max(0.0, min(float(orig_w), xyxy[0] * scale_x))
    y1 = max(0.0, min(float(orig_h), xyxy[1] * scale_y))
    x2 = max(0.0, min(float(orig_w), xyxy[2] * scale_x))
    y2 = max(0.0, min(float(orig_h), xyxy[3] * scale_y))

    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


class YOLODetector(BaseDetector):
    """Implementación desacoplada de detección de vehículos mediante Ultralytics YOLO."""

    def __init__(
        self,
        config: DetectorConfig | None = None,
        _model: Any | None = None,
    ) -> None:
        self.config = config if config is not None else DetectorConfig()
        self._device = _resolve_device(self.config.device)
        self._call_count = 0
        self._last_did_infer = False
        self._last_pedestrians: list[PedestrianDetection] = []

        if _model is not None:
            self._model = _model
        else:
            try:
                from ultralytics import YOLO

                self._model = YOLO(self.config.model_path)
            except Exception as exc:
                raise DetectionError(
                    f"No se pudo cargar el modelo YOLO '{self.config.model_path}': {exc}"
                ) from exc

        inner_model = getattr(self._model, "model", None)
        self._is_end2end = bool(getattr(inner_model, "end2end", False))
        self._names: dict[int, str] = dict(
            getattr(self._model, "names", COCO_VEHICLE_CLASSES)
        )

        logger.info(
            "Detector YOLO inicializado | modelo=%s | device=%s | imgsz=%d | "
            "conf=%.2f | iou=%.2f | end2end=%s | clases=%s | interval=%d",
            self.model_name,
            self._device,
            self.config.imgsz,
            self.config.confidence_threshold,
            self.config.iou_threshold,
            self._is_end2end,
            list(self.config.allowed_classes),
            self.config.inference_interval,
        )

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_name(self) -> str:
        return Path(self.config.model_path).name

    @property
    def is_end2end(self) -> bool:
        """Indica si el modelo cargado reporta cabezal end-to-end (NMS-free)."""
        return self._is_end2end

    @property
    def last_did_infer(self) -> bool:
        """Indica si la última llamada a ``detect()`` ejecutó inferencia real."""
        return self._last_did_infer

    @property
    def last_pedestrians(self) -> list[PedestrianDetection]:
        """Retorna una copia de las personas detectadas en la última inferencia."""
        return list(self._last_pedestrians)

    def should_run_inference(self) -> bool:
        """Indica si la próxima llamada ejecutará inferencia según ``inference_interval``."""
        return (self._call_count % self.config.inference_interval) == 0

    def _build_predict_kwargs(self) -> dict[str, Any]:
        classes = list(self.config.allowed_classes)
        conf = self.config.confidence_threshold
        if self.config.detect_pedestrians:
            if COCO_PERSON_CLASS_ID not in classes:
                classes.append(COCO_PERSON_CLASS_ID)
            conf = min(self.config.confidence_threshold, self.config.pedestrian_confidence_threshold)

        kwargs: dict[str, Any] = {
            "imgsz": self.config.imgsz,
            "conf": conf,
            "classes": classes,
            "device": self._device,
            "verbose": False,
        }
        # Solo omitimos `iou` cuando el cabezal cargado es realmente end-to-end (NMS-free).
        if not self._is_end2end:
            kwargs["iou"] = self.config.iou_threshold
        return kwargs

    def _infer_scene(self, frame: ProcessedFrame) -> SceneDetectionBatch:
        run_now = self.should_run_inference()
        self._call_count += 1
        self._last_did_infer = run_now
        if not run_now:
            self._last_pedestrians = []
            return SceneDetectionBatch()

        input_image = _prepare_input_image(frame)
        predict_kwargs = self._build_predict_kwargs()

        try:
            results = self._model.predict(input_image, **predict_kwargs)
        except Exception as exc:
            raise DetectionError(
                f"Error durante inferencia YOLO en camera_id='{frame.camera_id}', "
                f"frame_id={frame.frame_id}: {exc}"
            ) from exc

        if not results:
            self._last_pedestrians = []
            return SceneDetectionBatch()

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            self._last_pedestrians = []
            return SceneDetectionBatch()

        xyxy_arr = boxes.xyxy.cpu().numpy()
        conf_arr = boxes.conf.cpu().numpy()
        cls_arr = boxes.cls.cpu().numpy()

        vehicles: list[VehicleDetection] = []
        pedestrians: list[PedestrianDetection] = []
        for raw_box, raw_conf, raw_cls in zip(xyxy_arr, conf_arr, cls_arr):
            class_id = int(raw_cls)
            confidence = max(0.0, min(1.0, float(raw_conf)))
            scaled_bbox = _clamp_and_scale_bbox(
                (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3])),
                processed_resolution=frame.processed_resolution,
                original_resolution=frame.original_resolution,
            )
            if scaled_bbox is None:
                continue

            if class_id == COCO_PERSON_CLASS_ID:
                if not self.config.detect_pedestrians:
                    continue
                if confidence < self.config.pedestrian_confidence_threshold:
                    continue
                pedestrians.append(
                    PedestrianDetection(
                        camera_id=frame.camera_id,
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        confidence=confidence,
                        bbox=scaled_bbox,
                        frame_resolution=frame.original_resolution,
                        class_id=COCO_PERSON_CLASS_ID,
                        class_name=self._names.get(COCO_PERSON_CLASS_ID, COCO_PERSON_CLASS_NAME),
                    )
                )
                continue

            if class_id not in self.config.allowed_classes:
                continue
            if confidence < self.config.confidence_threshold:
                continue

            class_name = self._names.get(
                class_id, COCO_VEHICLE_CLASSES.get(class_id, f"class_{class_id}")
            )
            vehicles.append(
                VehicleDetection(
                    camera_id=frame.camera_id,
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=scaled_bbox,
                    frame_resolution=frame.original_resolution,
                )
            )

        # Supresión de falsos fantasmas vehiculares verticales sobre peatones claros.
        if self.config.detect_pedestrians and pedestrians and vehicles:
            filtered_vehicles: list[VehicleDetection] = []
            iou_thr = self.config.suppress_vehicle_ghost_on_person_iou
            for veh in vehicles:
                is_ghost_on_person = (
                    veh.confidence < 0.40
                    and veh.height > 1.10 * veh.width
                    and any(
                        ped.confidence >= max(0.35, veh.confidence + 0.15)
                        and compute_iou(veh.bbox, ped.bbox) >= iou_thr
                        for ped in pedestrians
                    )
                )
                if not is_ghost_on_person:
                    filtered_vehicles.append(veh)
            vehicles = filtered_vehicles

        self._last_pedestrians = list(pedestrians)
        return SceneDetectionBatch(
            vehicles=tuple(vehicles),
            pedestrians=tuple(pedestrians),
        )

    def detect_scene(self, frame: ProcessedFrame) -> SceneDetectionBatch:
        """Ejecuta una sola pasada YOLO retornando vehículos y peatones separados."""
        return self._infer_scene(frame)

    def detect(self, frame: ProcessedFrame) -> list[VehicleDetection]:
        """Ejecuta inferencia y retorna únicamente ``VehicleDetection`` (nunca personas)."""
        return list(self._infer_scene(frame).vehicles)
