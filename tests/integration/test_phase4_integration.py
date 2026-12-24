"""Prueba de integración del flujo completo de Fase 4 (muestreo, evaluación, selección y visualización)."""

from pathlib import Path

import cv2
import numpy as np

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    CameraSelectionService,
    MultiCameraEvaluator,
    load_multicamera_evaluation_config,
    sample_video_frames,
)
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType
from app.visualization.evaluation_viewer import (
    render_camera_evaluation_overlay,
    render_selection_map,
    render_space_comparison_card,
)


def _create_synthetic_video(path: Path, width: int = 320, height: int = 240, num_frames: int = 20) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, (width, height))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((height, width, 3), 120 + (i % 10), dtype=np.uint8)
        for y in range(0, height, 16):
            for x in range(0, width, 16):
                if ((x // 16) + (y // 16)) % 2 == 0:
                    frame[y : y + 16, x : x + 16] = 170
        writer.write(frame)
    writer.release()


def test_phase4_end_to_end_synthetic_pipeline_and_config_loading(tmp_path: Path) -> None:
    cfg, mappings = load_multicamera_evaluation_config(
        Path("data/configurations/multicamera_evaluation.example.yaml")
    )
    assert abs(
        cfg.weights.visibility
        + cfg.weights.occlusion
        + cfg.weights.perspective
        + cfg.weights.image_quality
        + cfg.weights.temporal_stability
        - 1.0
    ) < 1e-6
    assert isinstance(mappings, list)

    video_path = tmp_path / "synthetic_cam.avi"
    _create_synthetic_video(video_path)
    samples, fps = sample_video_frames(video_path, num_samples=5)
    assert len(samples) == 5
    assert fps is not None and fps > 0.0

    res = (320, 240)
    cal = calibrate_camera(
        camera_id="syn_cam",
        reference_resolution=res,
        image_points=[(0.0, 0.0), (320.0, 0.0), (320.0, 240.0), (0.0, 240.0)],
        plane_points=default_destination_quad(320, 240),
        plane_spec=ReferencePlaneSpec(320, 240),
    )
    spaces = [
        ParkingSpace("S01", "syn_cam", ((0.1, 0.2), (0.4, 0.2), (0.4, 0.7), (0.1, 0.7)), res),
        ParkingSpace("S02", "syn_cam", ((0.5, 0.2), (0.8, 0.2), (0.8, 0.7), (0.5, 0.7)), res),
    ]
    zones = [
        GroundZone("OBS1", "syn_cam", ZoneType.OBSTACLE, ((0.5, 0.2), (0.65, 0.2), (0.65, 0.5), (0.5, 0.5)), res, label="Poste")
    ]
    geom = CameraGeometryConfig("syn_cam", res, cal, spaces, zones)

    grouped = MultiCameraEvaluator(cfg).evaluate_all(
        [CameraEvaluationInput(geom, str(video_path), samples, declared_fps=fps)]
    )
    selections = CameraSelectionService(cfg).select_all(grouped)
    assert len(selections) == 2

    evals_list = [evs[0] for evs in grouped.values()]
    sel_by_local = {sel.selected_local_space_id or gid.split(":")[-1]: sel for gid, sel in selections.items()}

    ov = render_camera_evaluation_overlay(samples[0][1], spaces, evals_list, zones=zones)
    smap = render_selection_map(cal, spaces, sel_by_local, zones=zones)
    card = render_space_comparison_card("syn_cam:S01", grouped["syn_cam:S01"], selections["syn_cam:S01"])
    assert ov.shape[1] == 320 and ov.shape[0] > 240
    assert smap.shape[1] == 320 and smap.shape[0] > 240
    assert card.shape[1] == 860 and card.shape[0] > 200
