"""Orquestación de ``RawFrame`` -> ``ProcessedFrame`` preservando el original."""

import time

from app.common.models.frame import FrameTiming, ProcessedFrame, RawFrame
from app.processing.image_processor import ImageProcessor


class FrameProcessor:
    """Transforma un ``RawFrame`` en el contrato estable ``ProcessedFrame``."""

    def __init__(self, image_processor: ImageProcessor | None = None) -> None:
        self.image_processor = (
            image_processor if image_processor is not None else ImageProcessor()
        )

    def process(self, raw_frame: RawFrame) -> ProcessedFrame:
        """Procesa el fotograma preservando ``original_image`` sin mutaciones."""
        start = time.perf_counter()
        processed_image = self.image_processor.process(raw_frame.image)
        processing_ms = (time.perf_counter() - start) * 1000.0

        proc_height, proc_width = processed_image.shape[:2]

        return ProcessedFrame(
            camera_id=raw_frame.camera_id,
            source_name=raw_frame.source_name,
            source_type=raw_frame.source_type,
            frame_id=raw_frame.frame_id,
            timestamp=raw_frame.timestamp,
            original_image=raw_frame.image,
            processed_image=processed_image,
            original_resolution=raw_frame.resolution,
            processed_resolution=(proc_width, proc_height),
            color_space=self.image_processor.config.color_space,
            timing=FrameTiming(
                capture_ms=raw_frame.capture_ms,
                processing_ms=processing_ms,
            ),
        )
