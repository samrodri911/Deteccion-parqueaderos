"""Pruebas unitarias para carga YAML/.env y sanitización de credenciales en logs."""

from pathlib import Path

import pytest

from app.common.enums import ColorSpace, SourceType
from app.common.exceptions import ConfigurationError
from app.config.logging_config import sanitize_source
from app.config.settings import load_config


def test_sanitize_source_masks_rtsp_credentials() -> None:
    masked = sanitize_source("rtsp://admin:supersecret@192.168.1.50:554/h264/ch1")
    assert "admin" not in masked
    assert "supersecret" not in masked
    assert masked == "rtsp://***:***@192.168.1.50:554/h264/ch1"

    assert sanitize_source("rtsp://192.168.1.50:554/stream") == "rtsp://192.168.1.50:554/stream"
    assert sanitize_source(0) == "0"
    assert sanitize_source("data/videos/test.mp4") == "data/videos/test.mp4"


def test_load_config_resolves_env_secret(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_RTSP_URL", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("TEST_RTSP_URL=rtsp://user:pass@10.0.0.2:554/main\n", encoding="utf-8")

    yaml_file = tmp_path / "cameras.yaml"
    yaml_file.write_text(
        """
log_level: DEBUG
processing:
  resize_width: 640
  color_space: rgb
cameras:
  - camera_id: cam_rtsp
    name: Entrada
    source_type: rtsp
    source: "${TEST_RTSP_URL}"
    frame_step: 2
    target_fps: 10
""",
        encoding="utf-8",
    )

    cfg = load_config(yaml_file, env_path=env_file)
    assert cfg.log_level == "DEBUG"
    assert cfg.processing.resize_width == 640
    assert cfg.processing.color_space == ColorSpace.RGB
    assert len(cfg.cameras) == 1
    cam = cfg.cameras[0]
    assert cam.source_type == SourceType.RTSP
    assert cam.source == "rtsp://user:pass@10.0.0.2:554/main"
    assert cam.frame_step == 2
    assert cam.target_fps == 10.0


def test_load_config_missing_env_var_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MISSING_SECRET_URL", raising=False)
    yaml_file = tmp_path / "cameras.yaml"
    yaml_file.write_text(
        """
cameras:
  - camera_id: cam_rtsp
    name: Entrada
    source_type: rtsp
    source: "${MISSING_SECRET_URL}"
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(yaml_file)


def test_load_config_invalid_processing_raises(tmp_path: Path) -> None:
    yaml_file = tmp_path / "bad.yaml"
    yaml_file.write_text(
        """
processing:
  gaussian_blur_kernel: 4
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError):
        load_config(yaml_file)
