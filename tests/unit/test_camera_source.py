"""Pruebas unitarias para OpenCVCameraSource."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import CameraStatus, SourceType
from app.common.exceptions import (
    CameraDisconnectedError,
    CameraOpenError,
)
from app.common.models.camera import CameraConfig


def test_open_read_all_and_eof(sample_video_path: Path) -> None:
    cfg = CameraConfig(
        camera_id="cam_test",
        name="Video de prueba",
        source=str(sample_video_path),
        source_type=SourceType.VIDEO_FILE,
    )
    with OpenCVCameraSource(cfg) as source:
        assert source.is_open
        meta_open = source.get_metadata()
        assert meta_open.status == CameraStatus.OPEN
        assert meta_open.declared_resolution == (320, 240)
        assert meta_open.declared_fps == pytest.approx(15.0, abs=0.5)
        assert meta_open.declared_frame_count == 30
        assert meta_open.declared_duration_seconds == pytest.approx(2.0, abs=0.1)

        frames = []
        while True:
            frame = source.read_frame()
            if frame is None:
                break
            frames.append(frame)

        assert len(frames) == 30
        assert frames[0].frame_id == 0
        assert frames[-1].frame_id == 29
        assert frames[0].resolution == (320, 240)
        assert frames[0].capture_ms >= 0.0

        meta_eof = source.get_metadata()
        assert meta_eof.status == CameraStatus.EOF
        assert meta_eof.measured_resolution == (320, 240)
        assert meta_eof.frames_read == 30

    assert not source.is_open
    assert source.get_metadata().status == CameraStatus.CLOSED


def test_missing_video_raises_camera_open_error(tmp_path: Path) -> None:
    cfg = CameraConfig(
        camera_id="cam_missing",
        name="Inexistente",
        source=str(tmp_path / "does_not_exist.mp4"),
        source_type=SourceType.VIDEO_FILE,
    )
    source = OpenCVCameraSource(cfg)
    with pytest.raises(CameraOpenError):
        source.open()


def test_corrupt_video_raises_camera_open_error(corrupt_video_path: Path) -> None:
    cfg = CameraConfig(
        camera_id="cam_corrupt",
        name="Corrupto",
        source=str(corrupt_video_path),
        source_type=SourceType.VIDEO_FILE,
    )
    source = OpenCVCameraSource(cfg)
    with pytest.raises(CameraOpenError):
        source.open()
    assert source.get_metadata().status == CameraStatus.ERROR


def test_read_before_open_raises_camera_open_error(sample_video_path: Path) -> None:
    cfg = CameraConfig(
        camera_id="cam_closed",
        name="Cerrada",
        source=str(sample_video_path),
        source_type=SourceType.VIDEO_FILE,
    )
    source = OpenCVCameraSource(cfg)
    with pytest.raises(CameraOpenError):
        source.read_frame()


def test_rtsp_reconnect_success() -> None:
    cfg = CameraConfig(
        camera_id="cam_rtsp",
        name="RTSP Test",
        source="rtsp://user:secret@127.0.0.1:554/stream",
        source_type=SourceType.RTSP,
        max_reconnect_attempts=2,
        reconnect_delay_seconds=0.0,
    )

    dummy_frame = np.full((120, 160, 3), 127, dtype=np.uint8)

    cap_initial = MagicMock()
    cap_initial.isOpened.return_value = True
    cap_initial.get.side_effect = [160.0, 120.0, 0.0, -1.0]
    cap_initial.read.return_value = (False, None)

    cap_reconnected = MagicMock()
    cap_reconnected.isOpened.return_value = True
    cap_reconnected.get.side_effect = [160.0, 120.0, 10.0, -1.0]
    cap_reconnected.read.return_value = (True, dummy_frame)

    with patch("app.camera.camera_source.cv2.VideoCapture", side_effect=[cap_initial, cap_reconnected]):
        with OpenCVCameraSource(cfg) as source:
            assert source.get_metadata().declared_fps is None
            frame = source.read_frame()
            assert frame is not None
            assert frame.resolution == (160, 120)
            assert source.get_metadata().status == CameraStatus.OPEN


def test_rtsp_reconnect_exhausted_raises_disconnected() -> None:
    cfg = CameraConfig(
        camera_id="cam_rtsp_fail",
        name="RTSP Fail",
        source="rtsp://user:secret@127.0.0.1:554/stream",
        source_type=SourceType.RTSP,
        max_reconnect_attempts=2,
        reconnect_delay_seconds=0.0,
    )

    cap_initial = MagicMock()
    cap_initial.isOpened.return_value = True
    cap_initial.get.return_value = 0.0
    cap_initial.read.return_value = (False, None)

    cap_failed = MagicMock()
    cap_failed.isOpened.return_value = False

    with patch(
        "app.camera.camera_source.cv2.VideoCapture",
        side_effect=[cap_initial, cap_failed, cap_failed],
    ):
        source = OpenCVCameraSource(cfg)
        source.open()
        with pytest.raises(CameraDisconnectedError):
            source.read_frame()
        assert source.get_metadata().status == CameraStatus.ERROR
        source.close()
        assert source.get_metadata().status == CameraStatus.CLOSED


def test_invalid_webcam_index_raises() -> None:
    cfg = CameraConfig(
        camera_id="cam_web_bad",
        name="Webcam inválida",
        source=-1,
        source_type=SourceType.WEBCAM,
    )
    source = OpenCVCameraSource(cfg)
    with pytest.raises(CameraOpenError):
        source.open()
