"""Pruebas unitarias para métricas de calidad y rendimiento."""

import pytest

from app.detection.detection_models import VehicleDetection
from app.evaluation.metrics import (
    PipelineMetricsTracker,
    compute_iou,
    evaluate_frame_detections,
)
from app.tracking.tracking_models import TrackState, TrackedVehicle


def test_compute_iou_cases() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == pytest.approx(0.0)
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50.0 / 150.0)


def test_evaluate_frame_detections_precision_recall_f1() -> None:
    preds = [
        (2, (0, 0, 100, 100), 0.9),      # TP (car)
        (2, (200, 200, 300, 300), 0.8),  # FP (sin GT)
        (3, (10, 10, 50, 50), 0.7),      # FP (clase incorrecta vs GT 5)
    ]
    gts = [
        (2, (5, 5, 100, 100)),
        (5, (10, 10, 50, 50)),
    ]
    metrics = evaluate_frame_detections(preds, gts, iou_threshold=0.5)
    assert metrics.true_positives == 1
    assert metrics.false_positives == 2
    assert metrics.false_negatives == 1
    assert metrics.precision == pytest.approx(1 / 3)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(2 * (1 / 3) * 0.5 / ((1 / 3) + 0.5))
    assert metrics.mean_iou > 0.8


def test_pipeline_metrics_tracker_separates_stage_fps() -> None:
    tracker = PipelineMetricsTracker()
    det = VehicleDetection(
        camera_id="cam_01",
        frame_id=0,
        timestamp=0.0,
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(10, 10, 50, 50),
        frame_resolution=(100, 100),
    )
    tv1 = TrackedVehicle(
        track_id=1,
        camera_id="cam_01",
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=(10, 10, 50, 50),
        frame_id=0,
        timestamp=0.0,
        frame_resolution=(100, 100),
        track_state=TrackState.ACTIVE,
    )
    tv1_b = TrackedVehicle(
        track_id=1,
        camera_id="cam_01",
        class_id=2,
        class_name="car",
        confidence=0.88,
        bbox=(12, 10, 52, 50),
        frame_id=1,
        timestamp=0.1,
        frame_resolution=(100, 100),
        track_state=TrackState.ACTIVE,
    )
    tracker.record(
        capture_ms=2.0,
        processing_ms=1.0,
        inference_ms=10.0,
        tracking_ms=1.0,
        detections=[det],
        tracked_vehicles=[tv1],
        lost_count=0,
        removed_count=0,
    )
    tracker.record(
        capture_ms=2.0,
        processing_ms=1.0,
        inference_ms=10.0,
        tracking_ms=1.0,
        detections=[det],
        tracked_vehicles=[tv1_b],
        lost_count=1,
        removed_count=0,
    )
    summary = tracker.summary(gpu_peak_memory_mb=256.0)
    assert summary.frames_processed == 2
    assert summary.inference_fps == pytest.approx(100.0)
    assert summary.tracking_fps == pytest.approx(1000.0)
    assert summary.capture_fps == pytest.approx(500.0)
    assert summary.pipeline_fps == pytest.approx(1000.0 / 14.0)
    assert summary.unique_track_ids == 1
    assert summary.mean_track_length_frames == pytest.approx(2.0)
    assert summary.total_lost_events == 1
    assert summary.detections_by_class == {"car": 2}
    assert summary.gpu_peak_memory_mb == 256.0
