"""Fixtures compartidas para generar videos sintéticos reproducibles sin hardware."""

from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_video_path(tmp_path: Path) -> Path:
    """Genera un video AVI (MJPG) pequeño y determinista de 30 frames (320x240, 15 FPS)."""
    video_path = tmp_path / "sample.avi"
    width, height, fps, num_frames = 320, 240, 15.0, 30
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError("No se pudo inicializar cv2.VideoWriter para la fixture de prueba.")

    try:
        for i in range(num_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :] = (i * 8 % 256, 80, 160)
            cv2.putText(
                frame,
                f"F{i:02d}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()

    return video_path


@pytest.fixture
def corrupt_video_path(tmp_path: Path) -> Path:
    """Crea un archivo corrupto con bytes aleatorios no reproducibles."""
    path = tmp_path / "corrupt.mp4"
    path.write_bytes(b"esto-no-es-un-video-valido-1234567890" * 16)
    return path
