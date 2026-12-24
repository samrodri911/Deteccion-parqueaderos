"""Métricas de rendimiento del pipeline y funciones puras de calidad con ground truth.

Este módulo no importa OpenCV ni Ultralytics.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from app.detection.detection_models import VehicleDetection
from app.tracking.tracking_models import TrackedVehicle

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class QualityMetrics:
    """Métricas de detección por fotograma cuando existen anotaciones de referencia."""

    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float
    mean_iou: float


def compute_iou(box_a: BBox, box_b: BBox) -> float:
    """Calcula Intersection over Union (IoU) entre dos cajas ``(x1, y1, x2, y2)``."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area

    if union <= 0.0:
        return 0.0
    return inter_area / union


def evaluate_frame_detections(
    predictions: Sequence[tuple[int, BBox, float]],
    ground_truths: Sequence[tuple[int, BBox]],
    iou_threshold: float = 0.5,
) -> QualityMetrics:
    """Evalúa detecciones contra anotaciones ground truth de un fotograma.

    Args:
        predictions: lista de ``(class_id, bbox, confidence)``.
        ground_truths: lista de ``(class_id, bbox)``.
        iou_threshold: IoU mínimo para considerar un emparejamiento válido.
    """
    sorted_preds = sorted(predictions, key=lambda item: item[2], reverse=True)
    matched_gt: set[int] = set()
    matched_ious: list[float] = []
    tp = 0
    fp = 0

    for pred_cls, pred_box, _conf in sorted_preds:
        best_iou = 0.0
        best_gt_idx: int | None = None
        for gt_idx, (gt_cls, gt_box) in enumerate(ground_truths):
            if gt_idx in matched_gt or gt_cls != pred_cls:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx is not None:
            matched_gt.add(best_gt_idx)
            matched_ious.append(best_iou)
            tp += 1
        else:
            fp += 1

    fn = len(ground_truths) - len(matched_gt)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    mean_iou = sum(matched_ious) / len(matched_ious) if matched_ious else 0.0

    return QualityMetrics(
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        mean_iou=mean_iou,
    )


@dataclass
class PipelineMetricsSummary:
    """Resumen cuantitativo de rendimiento y estabilidad de seguimiento."""

    frames_processed: int
    inference_runs: int
    tracking_runs: int
    mean_capture_ms: float
    mean_processing_ms: float
    mean_inference_ms: float
    mean_tracking_ms: float
    mean_total_ms: float
    capture_fps: float
    inference_fps: float
    tracking_fps: float
    pipeline_fps: float
    total_detections: int
    mean_detections_per_frame: float
    detections_by_class: dict[str, int]
    unique_track_ids: int
    mean_track_length_frames: float
    max_track_length_frames: int
    short_tracks_under_3_frames: int
    total_lost_events: int
    total_removed_events: int
    gpu_peak_memory_mb: float | None = None


@dataclass
class PipelineMetricsTracker:
    """Acumula métricas separadas por etapa sin mezclar captura, inferencia y tracking."""

    _frames: int = 0
    _inference_runs: int = 0
    _tracking_runs: int = 0
    _capture_ms_sum: float = 0.0
    _processing_ms_sum: float = 0.0
    _inference_ms_sum: float = 0.0
    _tracking_ms_sum: float = 0.0
    _total_detections: int = 0
    _detections_by_class: Counter[str] = field(default_factory=Counter)
    _track_lengths: Counter[int] = field(default_factory=Counter)
    _lost_events: int = 0
    _removed_events: int = 0

    def record(
        self,
        capture_ms: float,
        processing_ms: float,
        inference_ms: float | None = None,
        tracking_ms: float | None = None,
        detections: Sequence[VehicleDetection] = (),
        tracked_vehicles: Sequence[TrackedVehicle] = (),
        lost_count: int = 0,
        removed_count: int = 0,
    ) -> None:
        """Registra las métricas de un fotograma procesado."""
        self._frames += 1
        self._capture_ms_sum += capture_ms
        self._processing_ms_sum += processing_ms

        if inference_ms is not None:
            self._inference_runs += 1
            self._inference_ms_sum += inference_ms
            self._total_detections += len(detections)
            for det in detections:
                self._detections_by_class[det.class_name] += 1

        if tracking_ms is not None:
            self._tracking_runs += 1
            self._tracking_ms_sum += tracking_ms
            for tv in tracked_vehicles:
                self._track_lengths[tv.track_id] += 1
            self._lost_events += lost_count
            self._removed_events += removed_count

    def summary(self, gpu_peak_memory_mb: float | None = None) -> PipelineMetricsSummary:
        """Calcula promedios, FPS diferenciados y estabilidad de trayectorias."""
        n = self._frames
        mean_cap = self._capture_ms_sum / n if n > 0 else 0.0
        mean_proc = self._processing_ms_sum / n if n > 0 else 0.0
        mean_inf = (
            self._inference_ms_sum / self._inference_runs
            if self._inference_runs > 0
            else 0.0
        )
        mean_trk = (
            self._tracking_ms_sum / self._tracking_runs
            if self._tracking_runs > 0
            else 0.0
        )
        total_ms_sum = (
            self._capture_ms_sum
            + self._processing_ms_sum
            + self._inference_ms_sum
            + self._tracking_ms_sum
        )
        mean_total = total_ms_sum / n if n > 0 else 0.0

        lengths = list(self._track_lengths.values())
        unique_ids = len(lengths)
        mean_len = sum(lengths) / unique_ids if unique_ids > 0 else 0.0
        max_len = max(lengths) if unique_ids > 0 else 0
        short_tracks = sum(1 for length in lengths if length < 3)

        mean_dets = (
            self._total_detections / self._inference_runs
            if self._inference_runs > 0
            else 0.0
        )

        return PipelineMetricsSummary(
            frames_processed=n,
            inference_runs=self._inference_runs,
            tracking_runs=self._tracking_runs,
            mean_capture_ms=mean_cap,
            mean_processing_ms=mean_proc,
            mean_inference_ms=mean_inf,
            mean_tracking_ms=mean_trk,
            mean_total_ms=mean_total,
            capture_fps=(1000.0 / mean_cap) if mean_cap > 0 else 0.0,
            inference_fps=(1000.0 / mean_inf) if mean_inf > 0 else 0.0,
            tracking_fps=(1000.0 / mean_trk) if mean_trk > 0 else 0.0,
            pipeline_fps=(1000.0 / mean_total) if mean_total > 0 else 0.0,
            total_detections=self._total_detections,
            mean_detections_per_frame=mean_dets,
            detections_by_class=dict(self._detections_by_class),
            unique_track_ids=unique_ids,
            mean_track_length_frames=mean_len,
            max_track_length_frames=max_len,
            short_tracks_under_3_frames=short_tracks,
            total_lost_events=self._lost_events,
            total_removed_events=self._removed_events,
            gpu_peak_memory_mb=gpu_peak_memory_mb,
        )
