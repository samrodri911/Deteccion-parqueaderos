"""Pruebas unitarias para DetectionViewer sin requerir ventana GUI."""

import numpy as np

from app.common.enums import ColorSpace, SourceType
from app.common.models.frame import FrameTiming, ProcessedFrame
from app.tracking.tracking_models import TrackState, TrackedVehicle
from app.visualization.detection_viewer import DetectionViewer, ViewerConfig


def test_detection_viewer_render_does_not_mutate_original() -> None:
    original = np.zeros((240, 320, 3), dtype=np.uint8)
    original_copy = original.copy()
    frame = ProcessedFrame(
        camera_id="cam_01",
        source_name="test",
        source_type=SourceType.VIDEO_FILE,
        frame_id=1,
        timestamp=0.1,
        original_image=original,
        processed_image=original.copy(),
        original_resolution=(320, 240),
        processed_resolution=(320, 240),
        color_space=ColorSpace.BGR,
        timing=FrameTiming(capture_ms=1.0, processing_ms=0.5),
    )
    tv = TrackedVehicle(
        track_id=1,
        camera_id="cam_01",
        class_id=2,
        class_name="car",
        confidence=0.92,
        bbox=(40.0, 60.0, 180.0, 180.0),
        frame_id=1,
        timestamp=0.1,
        frame_resolution=(320, 240),
        track_state=TrackState.ACTIVE,
    )

    viewer = DetectionViewer(config=ViewerConfig(color_by="track_id"))
    canvas = viewer.render(
        frame,
        [tv],
        fps_info={"capture_fps": 100.0, "inference_fps": 60.0, "tracking_fps": 500.0, "pipeline_fps": 50.0},
    )
    assert canvas.shape == original.shape
    assert np.any(canvas != 0)
    assert np.array_equal(original, original_copy)


def test_detection_viewer_disabled_overlays() -> None:
    original = np.zeros((120, 160, 3), dtype=np.uint8)
    frame = ProcessedFrame(
        camera_id="cam_01",
        source_name="test",
        source_type=SourceType.VIDEO_FILE,
        frame_id=0,
        timestamp=0.0,
        original_image=original,
        processed_image=original.copy(),
        original_resolution=(160, 120),
        processed_resolution=(160, 120),
        color_space=ColorSpace.BGR,
        timing=FrameTiming(capture_ms=1.0, processing_ms=0.5),
    )
    tv = TrackedVehicle(
        track_id=2,
        camera_id="cam_01",
        class_id=3,
        class_name="motorcycle",
        confidence=0.8,
        bbox=(20.0, 20.0, 80.0, 80.0),
        frame_id=0,
        timestamp=0.0,
        frame_resolution=(160, 120),
        track_state=TrackState.ACTIVE,
    )
    viewer = DetectionViewer(
        config=ViewerConfig(
            show_boxes=False,
            show_labels=False,
            show_center=False,
            show_bottom_center=False,
            show_hud=False,
            color_by="class",
        )
    )
    canvas = viewer.render(frame, [tv])
    assert np.array_equal(canvas, original)
