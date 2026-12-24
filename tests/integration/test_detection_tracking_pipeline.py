"""Prueba de integración end-to-end Fase 1 -> YOLODetector (mock) -> ByteTrack real."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from app.camera.camera_source import OpenCVCameraSource
from app.camera.frame_reader import FrameReader
from app.common.enums import SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackState, TrackedVehicle, TrackerConfig


class _MovingBoxModel:
    """Modelo simulado que devuelve un automóvil desplazándose suavemente."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(end2end=False)
        self.names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        self._step = 0

    def predict(self, image: np.ndarray, **kwargs) -> list[SimpleNamespace]:
        x1 = 40.0 + self._step * 4.0
        self._step += 1
        xyxy = MagicMock()
        xyxy.cpu.return_value.numpy.return_value = np.asarray([[x1, 80.0, x1 + 80.0, 150.0]], dtype=np.float32)
        conf = MagicMock()
        conf.cpu.return_value.numpy.return_value = np.asarray([0.92], dtype=np.float32)
        cls = MagicMock()
        cls.cpu.return_value.numpy.return_value = np.asarray([2.0], dtype=np.float32)

        class _Boxes:
            def __init__(self) -> None:
                self.xyxy = xyxy
                self.conf = conf
                self.cls = cls

            def __len__(self) -> int:
                return 1

        return [SimpleNamespace(boxes=_Boxes())]


def test_phase1_to_phase2_pipeline_produces_phase3_ready_vehicles(sample_video_path: Path) -> None:
    cam_cfg = CameraConfig(
        camera_id="cam_int_p2",
        name="Integración Fase 2",
        source=str(sample_video_path),
        source_type=SourceType.VIDEO_FILE,
        frame_step=2,
    )
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    detector = YOLODetector(DetectorConfig(device="cpu"), _model=_MovingBoxModel())

    all_tracked: list[TrackedVehicle] = []
    with FrameReader(OpenCVCameraSource(cam_cfg)) as reader:
        meta = reader.get_metadata()
        effective_fps = compute_effective_frame_rate(meta.declared_fps, frame_step=2)
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=effective_fps, track_buffer=30))

        for raw in reader:
            processed = processor.process(raw)
            dets = detector.detect(processed)
            tracked = tracker.update(
                detections=dets,
                frame_id=processed.frame_id,
                timestamp=processed.timestamp,
                frame_resolution=processed.original_resolution,
                camera_id=processed.camera_id,
            )
            all_tracked.extend(tracked)

    assert len(all_tracked) == 15
    assert {tv.track_id for tv in all_tracked} == {1}
    assert all(tv.track_state == TrackState.ACTIVE for tv in all_tracked)
    assert all(tv.camera_id == "cam_int_p2" for tv in all_tracked)
    assert all(tv.frame_resolution == (320, 240) for tv in all_tracked)
    assert all(tv.bottom_center[1] == 150.0 for tv in all_tracked)
