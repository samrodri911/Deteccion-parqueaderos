"""Pruebas de regresión para sincronización multicámara con FPS mixtos y lanzador .venv."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from app.calibration.calibration_models import (
    CalibrationStatus,
    CameraCalibration,
    ReferencePlaneSpec,
)
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.parking_space import ParkingSpace, SpaceOrigin
from app.occupancy.occupancy_engine import OccupancyEngine
from app.occupancy.occupancy_models import (
    CameraFrameInput,
    OccupancyConfig,
    OccupancyStatus,
)
from app.visibility.visibility_models import (
    CameraSpaceEvaluation,
    ImageQualityMetrics,
    ObservationQualityLevel,
    OcclusionMetrics,
    PerspectiveMetrics,
    TemporalQualityMetrics,
    VisibilityMetrics,
)

RES = (1000, 1000)


def _identity_cal(cam_id: str) -> CameraCalibration:
    return CameraCalibration(
        camera_id=cam_id,
        reference_resolution=RES,
        image_points_normalized=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        plane_points=((0.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0), (0.0, 1000.0)),
        plane_spec=ReferencePlaneSpec(output_width=1000, output_height=1000),
        homography_matrix=np.eye(3, dtype=np.float64),
        inverse_homography_matrix=np.eye(3, dtype=np.float64),
        status=CalibrationStatus.VALID,
    )


def _make_geom(cam_id: str, space_id: str = "A01") -> CameraGeometryConfig:
    sp = ParkingSpace(
        space_id=space_id,
        camera_id=cam_id,
        polygon_normalized=((0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)),
        reference_resolution=RES,
        origin=SpaceOrigin.OBSERVED,
    )
    return CameraGeometryConfig(
        camera_id=cam_id,
        reference_resolution=RES,
        calibration=_identity_cal(cam_id),
        spaces=(sp,),
        zones=(),
    )


def _make_eval(cam_id: str, space_id: str = "A01", score: float = 0.88) -> CameraSpaceEvaluation:
    return CameraSpaceEvaluation(
        camera_id=cam_id,
        local_space_id=space_id,
        global_space_id=f"{cam_id}:{space_id}",
        source_name="test",
        frame_indices=(0,),
        camera_general_quality=None,
        visibility=VisibilityMetrics(1.0, False, 0.0, 1.0, 1.0, True, 0.0, SpaceOrigin.OBSERVED, True),
        occlusion=OcclusionMetrics(0.0, (), 0.0, 0.0, 0.0, 0.0, 0.0, 1),
        perspective=PerspectiveMetrics(10000.0, 100.0, 1.0, 0.5),
        image_quality=ImageQualityMetrics(120.0, 120.0, 40.0, 0.0, 0.0, 2.0),
        temporal=TemporalQualityMetrics(1, (0,), 0.0, 0.0, 0.0, 0.9),
        visibility_score=score,
        occlusion_score=score,
        perspective_score=score,
        image_quality_score=score,
        temporal_stability_score=score,
        overall_score=score,
        quality_level=ObservationQualityLevel.EXCELLENT if score >= 0.80 else ObservationQualityLevel.GOOD,
    )


def test_mixed_fps_independent_cameras_never_drop_to_unknown() -> None:
    """Dos cámaras independientes con distinto FPS (24.938 vs 30.0) no deben desincronizarse."""
    geom_a = _make_geom("cam_006", "R01")
    geom_b = _make_geom("cam_005", "A01")
    p4 = {
        ("cam_006", "R01"): _make_eval("cam_006", "R01"),
        ("cam_005", "A01"): _make_eval("cam_005", "A01"),
    }
    engine = OccupancyEngine(OccupancyConfig(), [geom_a, geom_b], p4, mappings=None)

    # Simular deriva acumulada (24.938 FPS vs 30.0 FPS durante 80 pasos, > 13 s).
    for step in range(80):
        ts_006 = step * (5.0 / 24.938373)
        ts_005 = step * (5.0 / 30.0)
        global_ts = max(ts_006, ts_005)
        inputs = {
            "cam_006": CameraFrameInput(camera_id="cam_006", frame_id=step * 5, timestamp=ts_006),
            "cam_005": CameraFrameInput(camera_id="cam_005", frame_id=step * 5, timestamp=ts_005),
        }
        states = engine.process_timestep(inputs, timestamp=global_ts, frame_id=step)

    st_006 = states["cam_006:R01"]
    st_005 = states["cam_005:A01"]
    assert st_006.status == OccupancyStatus.FREE
    assert st_005.status == OccupancyStatus.FREE
    assert not any("fuera de sincronización" in r for r in st_005.discarded_observations)
    assert not any("fuera de sincronización" in r for r in st_006.discarded_observations)


def test_disconnected_camera_still_transitions_to_unknown() -> None:
    """Si una cámara deja de entregar frames por > max_hold, sí debe pasar a UNKNOWN."""
    geom_a = _make_geom("cam_a", "S01")
    geom_b = _make_geom("cam_b", "S02")
    p4 = {
        ("cam_a", "S01"): _make_eval("cam_a", "S01"),
        ("cam_b", "S02"): _make_eval("cam_b", "S02"),
    }
    cfg = OccupancyConfig()
    engine = OccupancyEngine(cfg, [geom_a, geom_b], p4, mappings=None)

    for step in range(16):
        ts = step * 0.2
        states = engine.process_timestep(
            {
                "cam_a": CameraFrameInput(camera_id="cam_a", frame_id=step, timestamp=ts),
                "cam_b": CameraFrameInput(camera_id="cam_b", frame_id=step, timestamp=ts),
            },
            timestamp=ts,
            frame_id=step,
        )
    assert states["cam_a:S01"].status == OccupancyStatus.FREE
    assert states["cam_b:S02"].status == OccupancyStatus.FREE

    # cam_b se desconecta durante 8 s mientras cam_a sigue viva.
    for step in range(16, 56):
        ts = step * 0.2
        states = engine.process_timestep(
            {
                "cam_a": CameraFrameInput(camera_id="cam_a", frame_id=step, timestamp=ts),
            },
            timestamp=ts,
            frame_id=step,
        )

    assert states["cam_a:S01"].status == OccupancyStatus.FREE
    assert states["cam_b:S02"].status == OccupancyStatus.UNKNOWN


def test_run_web_app_resolves_project_venv_and_reexecs(tmp_path: Path) -> None:
    """Verifica que run_web_app.py detecta .venv y redirige si se lanzó con otro Python."""
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "run_web_app.py"
    spec = importlib.util.spec_from_file_location("run_web_app_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fake_venv_py = tmp_path / ".venv" / "Scripts" / "python.exe"
    fake_venv_py.parent.mkdir(parents=True)
    fake_venv_py.write_bytes(b"")

    resolved = mod.resolve_project_venv_python(tmp_path)
    assert resolved == fake_venv_py

    with (
        patch.dict("os.environ", {}, clear=False),
        patch.object(sys, "executable", str(tmp_path / "global_python.exe")),
        patch("subprocess.call", return_value=0) as mock_call,
    ):
        os.environ.pop("PARKING_SKIP_VENV_REEXEC", None)
        try:
            mod.ensure_running_in_project_venv(tmp_path)
        except SystemExit as exc:
            assert exc.code == 0
        assert mock_call.called
        called_cmd = mock_call.call_args.args[0]
        assert called_cmd[0] == str(fake_venv_py)
