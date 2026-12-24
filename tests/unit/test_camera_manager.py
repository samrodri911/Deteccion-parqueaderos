"""Pruebas unitarias para CameraManager."""

from pathlib import Path

import pytest

from app.camera.camera_manager import CameraManager
from app.common.enums import SourceType
from app.common.exceptions import ConfigurationError
from app.common.models.camera import CameraConfig


def test_manager_multiple_sources_and_error_isolation(
    sample_video_path: Path,
    tmp_path: Path,
) -> None:
    good_cfg = CameraConfig(
        camera_id="cam_ok",
        name="OK",
        source=str(sample_video_path),
        source_type=SourceType.VIDEO_FILE,
    )
    bad_cfg = CameraConfig(
        camera_id="cam_bad",
        name="Missing",
        source=str(tmp_path / "missing.mp4"),
        source_type=SourceType.VIDEO_FILE,
    )

    with CameraManager() as manager:
        manager.add_camera(good_cfg)
        manager.add_camera(bad_cfg)
        assert manager.list_camera_ids() == ["cam_ok", "cam_bad"]

        open_results = manager.open_all()
        assert open_results == {"cam_ok": True, "cam_bad": False}

        batch = manager.read_all()
        assert batch["cam_ok"] is not None
        assert batch["cam_bad"] is None

        manager.remove_camera("cam_bad")
        assert manager.list_camera_ids() == ["cam_ok"]

    assert not manager.get_camera("cam_ok").is_open


def test_manager_rejects_duplicate_camera_id(sample_video_path: Path) -> None:
    cfg = CameraConfig(
        camera_id="dup",
        name="Dup",
        source=str(sample_video_path),
        source_type=SourceType.VIDEO_FILE,
    )
    manager = CameraManager()
    manager.add_camera(cfg)
    with pytest.raises(ConfigurationError):
        manager.add_camera(cfg)
    manager.close_all()
