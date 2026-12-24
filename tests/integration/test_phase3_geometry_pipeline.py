"""Prueba de integración Fase 1 -> Fase 2 (ByteTrack real) -> Fase 3 (Geometría)."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.calibration.perspective_transform import PerspectiveTransformer
from app.camera.camera_source import OpenCVCameraSource
from app.camera.frame_reader import FrameReader
from app.common.enums import SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    load_camera_geometry,
    save_camera_geometry,
)
from app.geometry.parking_space import ParkingSpace
from app.geometry.spatial_analyzer import analyze_vehicle_relations
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig


class _StaticVehicleModel:
    """Simula un vehículo estacionado dentro del espacio S01."""

    def __init__(self) -> None:
        self.model = SimpleNamespace(end2end=False)
        self.names = {2: "car"}

    def predict(self, image: np.ndarray, **kwargs) -> list[SimpleNamespace]:
        xyxy = MagicMock()
        xyxy.cpu.return_value.numpy.return_value = np.asarray([[60.0, 90.0, 120.0, 170.0]], dtype=np.float32)
        conf = MagicMock()
        conf.cpu.return_value.numpy.return_value = np.asarray([0.95], dtype=np.float32)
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


def test_full_phase1_to_phase3_pipeline(sample_video_path: Path, tmp_path: Path) -> None:
    res = (320, 240)
    cal = calibrate_camera(
        camera_id="cam_int_p3",
        reference_resolution=res,
        image_points=[(20.0, 60.0), (300.0, 60.0), (310.0, 230.0), (10.0, 230.0)],
        plane_points=default_destination_quad(400, 300),
        plane_spec=ReferencePlaneSpec(400, 300),
    )
    s1 = ParkingSpace("S01", "cam_int_p3", ((0.15, 0.30), (0.45, 0.30), (0.45, 0.85), (0.15, 0.85)), res)
    s2 = ParkingSpace("S02", "cam_int_p3", ((0.50, 0.30), (0.85, 0.30), (0.85, 0.85), (0.50, 0.85)), res)

    yaml_path = tmp_path / "geom.yaml"
    save_camera_geometry(CameraGeometryConfig("cam_int_p3", res, cal, [s1, s2]), yaml_path)
    loaded = load_camera_geometry(yaml_path)
    assert loaded.calibration is not None and loaded.calibration.is_valid

    mapper = CoordinateMapper(loaded.calibration)
    transformer = PerspectiveTransformer(loaded.calibration)

    cam_cfg = CameraConfig("cam_int_p3", "Int P3", str(sample_video_path), SourceType.VIDEO_FILE, frame_step=5)
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    detector = YOLODetector(DetectorConfig(device="cpu"), _model=_StaticVehicleModel())

    relations_seen = []
    warped_shape = None
    with FrameReader(OpenCVCameraSource(cam_cfg)) as reader:
        eff_fps = compute_effective_frame_rate(reader.get_metadata().declared_fps, frame_step=5)
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))
        for raw in reader:
            processed = processor.process(raw)
            if warped_shape is None:
                warped_shape = transformer.warp_image(processed.original_image).shape
            dets = detector.detect(processed)
            tracked = tracker.update(
                dets, processed.frame_id, processed.timestamp, processed.original_resolution, processed.camera_id
            )
            for tv in tracked:
                pv = mapper.transform_vehicle(tv)
                rels = analyze_vehicle_relations(pv, loaded.spaces, mapper=mapper)
                relations_seen.append(rels)

    assert warped_shape == (300, 400, 3)
    assert len(relations_seen) > 0
    last_by_id = {r.space_id: r for r in relations_seen[-1]}
    assert last_by_id["S01"].point_inside is True
    assert last_by_id["S02"].point_inside is False
