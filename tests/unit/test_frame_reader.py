"""Pruebas unitarias para FrameReader (frame_step, target_fps y métricas)."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from app.camera.camera_source import BaseCameraSource, OpenCVCameraSource
from app.camera.frame_reader import FrameReader
from app.common.enums import SourceType
from app.common.exceptions import ConfigurationError
from app.common.models.camera import CameraConfig
from app.common.models.frame import RawFrame


class _FakeSource(BaseCameraSource):
    """Fuente determinista en memoria para probar control temporal sin hardware."""

    def __init__(self, total_frames: int = 10) -> None:
        super().__init__(
            CameraConfig(
                camera_id="fake",
                name="Fake",
                source="memory://fake",
                source_type=SourceType.VIDEO_FILE,
            )
        )
        self._total = total_frames
        self._idx = 0
        self._open = False

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> None:
        self._open = True

    def read_frame(self) -> RawFrame | None:
        if self._idx >= self._total:
            return None
        idx = self._idx
        self._idx += 1
        img = np.full((16, 16, 3), idx, dtype=np.uint8)
        return RawFrame(
            camera_id=self.camera_id,
            source_name=self.config.name,
            source_type=self.config.source_type,
            frame_id=idx,
            timestamp=float(idx),
            image=img,
            resolution=(16, 16),
            capture_ms=1.0,
        )

    def skip_frame(self) -> bool:
        if self._idx >= self._total:
            return False
        self._idx += 1
        return True

    def close(self) -> None:
        self._open = False


@pytest.mark.parametrize("use_grab_skip", [True, False])
def test_frame_step_emits_expected_ids(sample_video_path: Path, use_grab_skip: bool) -> None:
    cfg = CameraConfig(
        camera_id="cam_step",
        name="Step Test",
        source=str(sample_video_path),
        source_type=SourceType.VIDEO_FILE,
        frame_step=5,
        use_grab_skip=use_grab_skip,
    )
    with FrameReader(OpenCVCameraSource(cfg)) as reader:
        frames = list(reader)
        stats = reader.get_stats()

    assert [f.frame_id for f in frames] == [0, 5, 10, 15, 20, 25]
    assert stats.frames_emitted == 6
    assert stats.frames_skipped_by_step == 24  # 30 totales - 6 emitidos


def test_target_fps_drop_mode() -> None:
    source = _FakeSource(total_frames=6)
    # Emula reloj avanzando 0.05s por lectura (20 FPS), con target_fps=10 (intervalo 0.10s)
    timestamps = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25]
    with patch("app.camera.frame_reader.time.monotonic", side_effect=timestamps):
        with FrameReader(source, frame_step=1, target_fps=10.0, pace_sleep=False) as reader:
            frames = list(reader)
            stats = reader.get_stats()

    assert [f.frame_id for f in frames] == [0, 2, 4]
    assert stats.frames_dropped_by_fps == 3
    assert stats.effective_fps == pytest.approx(10.0, abs=0.01)


def test_target_fps_pace_sleep_mode() -> None:
    source = _FakeSource(total_frames=3)
    sleep_calls: list[float] = []
    # frame 0 en t=0.00; frame 1 llega en t=0.02 (duerme 0.08 -> t=0.10); frame 2 llega en t=0.12 (duerme 0.08 -> t=0.20)
    monotonic_values = [0.00, 0.02, 0.10, 0.12, 0.20]

    def _fake_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    with (
        patch("app.camera.frame_reader.time.monotonic", side_effect=monotonic_values),
        patch("app.camera.frame_reader.time.sleep", side_effect=_fake_sleep),
    ):
        with FrameReader(source, frame_step=1, target_fps=10.0, pace_sleep=True) as reader:
            frames = list(reader)
            stats = reader.get_stats()

    assert [f.frame_id for f in frames] == [0, 1, 2]
    assert stats.frames_dropped_by_fps == 0
    assert len(sleep_calls) == 2
    assert sleep_calls[0] == pytest.approx(0.08, abs=1e-6)
    assert sleep_calls[1] == pytest.approx(0.08, abs=1e-6)


def test_frame_step_and_target_fps_combined() -> None:
    source = _FakeSource(total_frames=10)
    # frame_step=2 produce candidatos [0, 2, 4, 6, 8]; target_fps=10 (0.10s) descarta los de t=0.05 y t=0.15
    monotonic_values = [0.00, 0.05, 0.10, 0.15, 0.20]
    with patch("app.camera.frame_reader.time.monotonic", side_effect=monotonic_values):
        with FrameReader(source, frame_step=2, target_fps=10.0, pace_sleep=False) as reader:
            frames = list(reader)
            stats = reader.get_stats()

    assert [f.frame_id for f in frames] == [0, 4, 8]
    assert stats.frames_skipped_by_step == 5  # índices [1, 3, 5, 7, 9]
    assert stats.frames_dropped_by_fps == 2


def test_invalid_reader_params_raise() -> None:
    source = _FakeSource()
    with pytest.raises(ConfigurationError):
        FrameReader(source, frame_step=0)
    with pytest.raises(ConfigurationError):
        FrameReader(source, target_fps=0)
