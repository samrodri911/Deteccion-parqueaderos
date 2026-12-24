"""Prueba de integración end-to-end del pipeline de la Fase 1."""

from pathlib import Path

from app.camera.camera_source import OpenCVCameraSource
from app.camera.frame_reader import FrameReader
from app.common.enums import CameraStatus, ColorSpace, SourceType
from app.common.models.camera import CameraConfig
from app.common.models.frame import ProcessedFrame
from app.config.settings import ProcessingConfig
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor


def test_end_to_end_pipeline_produces_phase2_ready_frames(sample_video_path: Path) -> None:
    cam_cfg = CameraConfig(
        camera_id="cam_int",
        name="Integración",
        source=str(sample_video_path),
        source_type=SourceType.VIDEO_FILE,
        frame_step=3,
    )
    proc_cfg = ProcessingConfig(
        resize_width=160,
        keep_aspect_ratio=True,
        color_space=ColorSpace.RGB,
    )
    processor = FrameProcessor(ImageProcessor(proc_cfg))

    emitted: list[ProcessedFrame] = []
    with FrameReader(OpenCVCameraSource(cam_cfg)) as reader:
        for raw in reader:
            processed = processor.process(raw)
            emitted.append(processed)
            # Simula un consumidor de Fase 2 que dibuja/altera processed_image.
            processed.processed_image[0, 0] = (0, 255, 0)
            assert tuple(processed.original_image[0, 0]) != (0, 255, 0)

        meta = reader.get_metadata()
        stats = reader.get_stats()

    assert len(emitted) == 10
    assert [f.frame_id for f in emitted] == [0, 3, 6, 9, 12, 15, 18, 21, 24, 27]
    assert all(f.original_resolution == (320, 240) for f in emitted)
    assert all(f.processed_resolution == (160, 120) for f in emitted)
    assert all(f.color_space == ColorSpace.RGB for f in emitted)
    assert meta.status == CameraStatus.EOF
    assert stats.frames_emitted == 10
    assert stats.frames_skipped_by_step == 20
