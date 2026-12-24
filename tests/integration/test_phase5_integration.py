"""Prueba de integración extremo a extremo de la Fase 5 (Fases 3 + 4 + 5 + viewer)."""

from pathlib import Path

import numpy as np

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.fusion.camera_fusion import CameraEvaluationInput, MultiCameraEvaluator
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.parking_space import ParkingSpace
from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import CameraFrameInput, OccupancyStatus
from app.tracking.tracking_models import TrackState, TrackedVehicle
from app.visualization.occupancy_viewer import (
    render_camera_occupancy_overlay,
    render_occupancy_timeline,
    render_schematic_occupancy_map,
)


def _cal(cam_id: str, res: tuple[int, int] = (640, 360)):
    w, h = res
    return calibrate_camera(
        camera_id=cam_id,
        reference_resolution=res,
        image_points=[(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))],
        plane_points=default_destination_quad(w, h),
        plane_spec=ReferencePlaneSpec(w, h),
    )


def _textured(size: tuple[int, int] = (640, 360)) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), 130, dtype=np.uint8)
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            img[y : y + 16, x : x + 16] = 175 if ((x // 16) + (y // 16)) % 2 == 0 else 85
    return img


def test_phase5_integration_without_mappings_and_with_viewer() -> None:
    cfg = load_occupancy_config(Path("data/configurations/occupancy_engine.example.yaml"))
    res = (640, 360)
    frame = _textured(res)

    # Dos cámaras con el mismo space_id "A01" SIN mapeo explícito -> deben permanecer separadas.
    sp1 = ParkingSpace("A01", "cam_a", ((0.1, 0.2), (0.4, 0.2), (0.4, 0.7), (0.1, 0.7)), res)
    sp2 = ParkingSpace("A01", "cam_b", ((0.1, 0.2), (0.4, 0.2), (0.4, 0.7), (0.1, 0.7)), res)
    g1 = CameraGeometryConfig("cam_a", res, _cal("cam_a", res), [sp1])
    g2 = CameraGeometryConfig("cam_b", res, _cal("cam_b", res), [sp2])

    evaluator = MultiCameraEvaluator()
    p4 = {}
    for g in (g1, g2):
        for ev in evaluator.evaluate_camera(CameraEvaluationInput(g, "syn", [(0, frame), (1, frame)])):
            p4[(ev.camera_id, ev.local_space_id)] = ev

    engine = OccupancyEngine(cfg, [g1, g2], p4, mappings=None)
    car_a = TrackedVehicle(1, "cam_a", 2, "car", 0.92, (80.0, 90.0, 240.0, 240.0), 0, 0.0, res, TrackState.ACTIVE)

    timestamps = []
    hist_a = []
    for k in range(6):
        ts = k * 0.4
        car_k = TrackedVehicle(1, "cam_a", 2, "car", 0.92, (80.0, 90.0, 240.0, 240.0), k, ts, res, TrackState.ACTIVE)
        states = engine.process_timestep(
            {
                "cam_a": CameraFrameInput("cam_a", k, ts, (car_k,)),
                "cam_b": CameraFrameInput("cam_b", k, ts, ()),
            },
            timestamp=ts,
            frame_id=k,
        )
        timestamps.append(ts)
        hist_a.append(states["cam_a:A01"].status)

    final_states = engine.get_current_states()
    assert final_states["cam_a:A01"].status == OccupancyStatus.OCCUPIED
    assert final_states["cam_b:A01"].status == OccupancyStatus.FREE
    assert len(engine.get_transition_history()) >= 2

    ov = render_camera_occupancy_overlay(frame, [sp1], {"A01": final_states["cam_a:A01"]}, tracked_vehicles=[car_a], timestamp=2.0)
    smap = render_schematic_occupancy_map(g1.calibration, [sp1], {"A01": final_states["cam_a:A01"]}, timestamp=2.0)
    tl = render_occupancy_timeline(["A01"], timestamps, {"A01": hist_a}, title="Test timeline")
    assert ov.shape[1] == res[0] and ov.shape[0] > res[1]
    assert smap.shape[1] == res[0] and smap.shape[0] > res[1]
    assert tl.shape[1] == 1100 and tl.shape[0] > 80
