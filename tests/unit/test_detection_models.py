"""Pruebas unitarias para los modelos de detección y seguimiento."""

import pytest

from app.common.exceptions import ConfigurationError, DetectionError, TrackingError
from app.detection.detection_models import (
    COCO_VEHICLE_CLASSES,
    DetectorConfig,
    VehicleDetection,
)
from app.tracking.tracking_models import TrackState, TrackedVehicle, TrackerConfig


def test_coco_vehicle_classes_mapping() -> None:
    assert COCO_VEHICLE_CLASSES == {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }


def test_vehicle_detection_geometry_properties() -> None:
    det = VehicleDetection(
        camera_id="cam_01",
        frame_id=5,
        timestamp=100.0,
        class_id=2,
        class_name="car",
        confidence=0.87,
        bbox=(10.0, 20.0, 110.0, 120.0),
        frame_resolution=(640, 480),
    )
    assert det.width == 100.0
    assert det.height == 100.0
    assert det.center == (60.0, 70.0)
    assert det.bottom_center == (60.0, 120.0)


def test_vehicle_detection_rejects_out_of_bounds_bbox() -> None:
    with pytest.raises(DetectionError):
        VehicleDetection(
            camera_id="cam_01",
            frame_id=0,
            timestamp=0.0,
            class_id=2,
            class_name="car",
            confidence=0.9,
            bbox=(-1.0, 10.0, 50.0, 50.0),
            frame_resolution=(100, 100),
        )
    with pytest.raises(DetectionError):
        VehicleDetection(
            camera_id="cam_01",
            frame_id=0,
            timestamp=0.0,
            class_id=2,
            class_name="car",
            confidence=0.9,
            bbox=(10.0, 10.0, 120.0, 50.0),
            frame_resolution=(100, 100),
        )


def test_tracked_vehicle_geometry_and_validation() -> None:
    tv = TrackedVehicle(
        track_id=3,
        camera_id="cam_02",
        class_id=7,
        class_name="truck",
        confidence=0.75,
        bbox=(50.0, 40.0, 250.0, 200.0),
        frame_id=12,
        timestamp=200.5,
        frame_resolution=(1280, 720),
        track_state=TrackState.ACTIVE,
    )
    assert tv.center == (150.0, 120.0)
    assert tv.bottom_center == (150.0, 200.0)
    assert tv.width == 200.0
    assert tv.height == 160.0

    with pytest.raises(TrackingError):
        TrackedVehicle(
            track_id=0,
            camera_id="cam_02",
            class_id=7,
            class_name="truck",
            confidence=0.75,
            bbox=(50.0, 40.0, 250.0, 200.0),
            frame_id=12,
            timestamp=200.5,
            frame_resolution=(1280, 720),
            track_state=TrackState.ACTIVE,
        )


def test_configs_validate_invalid_values() -> None:
    with pytest.raises(ConfigurationError):
        DetectorConfig(confidence_threshold=0.0)
    with pytest.raises(ConfigurationError):
        DetectorConfig(inference_interval=0)
    with pytest.raises(ConfigurationError):
        TrackerConfig(track_low_thresh=0.6, track_high_thresh=0.5)
    with pytest.raises(ConfigurationError):
        TrackerConfig(track_buffer=0)
