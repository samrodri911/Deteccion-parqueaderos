"""Pruebas unitarias para FrameProcessor y el contrato ProcessedFrame."""

import numpy as np

from app.common.enums import ColorSpace, SourceType
from app.common.models.frame import RawFrame
from app.config.settings import ProcessingConfig
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor


def test_frame_processor_builds_complete_contract() -> None:
    image = np.full((120, 160, 3), 50, dtype=np.uint8)
    raw = RawFrame(
        camera_id="cam_01",
        source_name="Entrada",
        source_type=SourceType.VIDEO_FILE,
        frame_id=7,
        timestamp=1234.5,
        image=image,
        resolution=(160, 120),
        capture_ms=2.5,
    )

    processor = FrameProcessor(
        ImageProcessor(ProcessingConfig(resize_width=80, color_space=ColorSpace.RGB))
    )
    result = processor.process(raw)

    assert result.camera_id == "cam_01"
    assert result.source_name == "Entrada"
    assert result.source_type == SourceType.VIDEO_FILE
    assert result.frame_id == 7
    assert result.timestamp == 1234.5
    assert result.original_resolution == (160, 120)
    assert result.processed_resolution == (80, 60)
    assert result.color_space == ColorSpace.RGB
    assert result.timing.capture_ms == 2.5
    assert result.timing.processing_ms >= 0.0
    assert result.timing.total_ms >= 2.5

    # Mutar processed_image no debe afectar original_image.
    result.processed_image[0, 0] = (255, 0, 0)
    assert tuple(result.original_image[0, 0]) == (50, 50, 50)
