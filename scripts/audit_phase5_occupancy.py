"""Auditoría temporal real del motor inteligente de ocupación (Fase 5).

Procesa parking_005.avi (25 espacios) y parking_006.mp4 (11 espacios) con
frame_step=5 sin modificar ninguna de las Fases 1–4 ni los videos originales.
No calcula Precision/Recall/F1 porque no existe ground truth anotado.
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector
from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    MultiCameraEvaluator,
    load_multicamera_evaluation_config,
    sample_video_frames,
)
from app.geometry.geometry_manager import load_camera_geometry
from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import (
    CameraFrameInput,
    OccupancyStatus,
    VehicleMatchRole,
)
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig
from app.visualization.geometry_viewer import render_side_by_side_comparison
from app.visualization.occupancy_viewer import (
    render_camera_occupancy_overlay,
    render_occupancy_timeline,
    render_schematic_occupancy_map,
)

AUDIT_DIR = PROJECT_ROOT / "outputs" / "phase5_audit"
CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
FRAME_STEP = 5


def _run_camera_audit(
    cam_id: str,
    video_rel: str,
    detector: YOLODetector,
    processor: FrameProcessor,
    eval_cfg: Any,
    occ_cfg: Any,
    snapshot_targets_s: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    geom = load_camera_geometry(CONFIG_DIR / f"{cam_id}_geometry.yaml")
    assert geom.calibration is not None
    video_path = PROJECT_ROOT / video_rel

    # 1. Evaluación previa de Fase 4 (sin reimplementar visibilidad).
    samples, declared_fps = sample_video_frames(video_path, num_samples=eval_cfg.num_temporal_samples)
    evaluator = MultiCameraEvaluator(eval_cfg)
    p4_list = evaluator.evaluate_camera(
        CameraEvaluationInput(geom, video_rel, samples, declared_fps=declared_fps)
    )
    p4_map = {(ev.camera_id, ev.local_space_id): ev for ev in p4_list}

    # 2. Motor de ocupación Fase 5.
    engine = OccupancyEngine(occ_cfg, [geom], p4_map, mappings=None)

    cam_cfg = CameraConfig(
        camera_id=cam_id,
        name=cam_id,
        source=str(video_path),
        source_type=SourceType.VIDEO_FILE,
        frame_step=FRAME_STEP,
    )
    eff_fps = compute_effective_frame_rate(declared_fps or 30.0, frame_step=FRAME_STEP)
    tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))

    space_ids = [sp.space_id for sp in geom.spaces]
    timestamps: list[float] = []
    history: dict[str, list[OccupancyStatus]] = {sid: [] for sid in space_ids}
    captured_snapshots: set[str] = set()
    best_traffic_snapshot: tuple[int, float, np.ndarray] | None = None
    final_frame_data: tuple[np.ndarray, dict[str, Any], dict[str, Any], list[Any], float] | None = None

    engine_ms_total = 0.0
    det_ms_total = 0.0
    steps = 0
    lane_passing_events = 0
    t_wall0 = time.perf_counter()

    with OpenCVCameraSource(cam_cfg) as src:
        while True:
            raw = src.read_frame()
            if raw is None:
                break
            if raw.frame_id % FRAME_STEP != 0:
                continue

            ts = float(raw.frame_id) / float(declared_fps or 30.0)
            processed = processor.process(raw)

            td0 = time.perf_counter()
            dets = detector.detect(processed)
            tracked = tracker.update(
                dets, processed.frame_id, ts, processed.original_resolution, cam_id
            )
            det_ms_total += (time.perf_counter() - td0) * 1000.0

            te0 = time.perf_counter()
            states_global = engine.process_timestep(
                {
                    cam_id: CameraFrameInput(
                        camera_id=cam_id,
                        frame_id=processed.frame_id,
                        timestamp=ts,
                        tracked_vehicles=tuple(tracked),
                        raw_detections=tuple(dets),
                    )
                },
                timestamp=ts,
                frame_id=processed.frame_id,
            )
            engine_ms_total += (time.perf_counter() - te0) * 1000.0
            steps += 1

            local_states = {sid: states_global[f"{cam_id}:{sid}"] for sid in space_ids}
            cam_obs = {
                local_id: obs
                for (cid, local_id), obs in engine.get_last_camera_observations().items()
                if cid == cam_id
            }

            timestamps.append(ts)
            for sid in space_ids:
                history[sid].append(local_states[sid].status)

            passing_tids = {
                ev.track_id
                for obs in cam_obs.values()
                for ev in obs.vehicle_evidences
                if ev.role == VehicleMatchRole.PASSING_IN_LANE
            }
            if passing_tids:
                lane_passing_events += 1
                if best_traffic_snapshot is None or len(passing_tids) > best_traffic_snapshot[0]:
                    tr_img = render_camera_occupancy_overlay(
                        processed.original_image, geom.spaces, local_states,
                        tracked_vehicles=tracked, camera_observations=cam_obs,
                        zones=geom.zones, timestamp=ts,
                    )
                    best_traffic_snapshot = (len(passing_tids), ts, tr_img)

            for snap_name, target_s in snapshot_targets_s.items():
                if snap_name not in captured_snapshots and ts >= target_s:
                    ov = render_camera_occupancy_overlay(
                        processed.original_image, geom.spaces, local_states,
                        tracked_vehicles=tracked, camera_observations=cam_obs,
                        zones=geom.zones, timestamp=ts,
                    )
                    cv2.imwrite(str(AUDIT_DIR / snap_name), ov)
                    captured_snapshots.add(snap_name)

            final_frame_data = (processed.original_image, local_states, cam_obs, tracked, ts)

    if final_frame_data is not None:
        f_img, f_states, f_obs, f_tracked, f_ts = final_frame_data
        ov_final = render_camera_occupancy_overlay(
            f_img, geom.spaces, f_states, tracked_vehicles=f_tracked,
            camera_observations=f_obs, zones=geom.zones, timestamp=f_ts,
        )
        map_final = render_schematic_occupancy_map(
            geom.calibration, geom.spaces, f_states, zones=geom.zones, timestamp=f_ts,
        )
        sbs = render_side_by_side_comparison(ov_final, map_final)
        final_name = (
            "parking_005_t49s_final_schematic.png"
            if cam_id == "parking_005"
            else "parking_006_t45s_after_R01_L02_parked.png"
        )
        cv2.imwrite(str(AUDIT_DIR / final_name), sbs)

    if cam_id == "parking_006" and best_traffic_snapshot is not None:
        cv2.imwrite(str(AUDIT_DIR / "parking_006_traffic_passing_lane_center.png"), best_traffic_snapshot[2])

    timeline_img = render_occupancy_timeline(
        space_ids,
        timestamps,
        history,
        title=f"Linea de tiempo de ocupacion [{cam_id}] (frame_step={FRAME_STEP}, {steps} pasos)",
    )
    cv2.imwrite(str(AUDIT_DIR / f"{cam_id}_timeline.png"), timeline_img)

    final_states = engine.get_current_states()
    counts = {OccupancyStatus.FREE.value: 0, OccupancyStatus.OCCUPIED.value: 0, OccupancyStatus.UNKNOWN.value: 0}
    state_details = []
    for sid in space_ids:
        st = final_states[f"{cam_id}:{sid}"]
        counts[st.status.value] += 1
        state_details.append({
            "space_id": sid,
            "status": st.status.value,
            "confidence": round(st.confidence, 3),
            "contributing_vehicles": [[c, t] for c, t in st.contributing_vehicles],
            "instant_effective_visibility": round(st.instant_effective_visibility, 3),
            "reasons": list(st.reasons),
        })

    transitions = [
        {
            "space_id": tr.global_space_id,
            "from": tr.previous_status.value,
            "to": tr.new_status.value,
            "timestamp_s": round(tr.timestamp, 2),
            "frame_id": tr.frame_id,
            "confidence": round(tr.confidence, 3),
            "reason": tr.reason,
        }
        for tr in engine.get_transition_history()
    ]

    wall_s = time.perf_counter() - t_wall0
    cam_report = {
        "source": video_rel,
        "steps_processed": steps,
        "frame_step": FRAME_STEP,
        "effective_fps": round(eff_fps, 2),
        "final_counts": counts,
        "transition_count": len(transitions),
        "lane_passing_frames_detected": lane_passing_events,
        "timings": {
            "wall_total_s": round(wall_s, 2),
            "det_and_track_ms_total": round(det_ms_total, 1),
            "occupancy_engine_ms_total": round(engine_ms_total, 1),
            "occupancy_engine_ms_per_step": round(engine_ms_total / max(1, steps), 3),
        },
        "final_states": state_details,
        "transitions": transitions,
    }

    # Muestra para revisión humana manual (sin inventar ground truth).
    review_samples = []
    for sid in space_ids[:5]:
        st = final_states[f"{cam_id}:{sid}"]
        review_samples.append({
            "camera_id": cam_id,
            "space_id": sid,
            "timestamp_s": round(st.timestamp, 2),
            "system_status": st.status.value,
            "manual_label": None,  # Completar manualmente: "FREE" | "OCCUPIED" | "UNKNOWN"
            "notes": "",
        })

    print(
        f"[{cam_id}] steps={steps} | final={counts} | transitions={len(transitions)} | "
        f"lane_passing_frames={lane_passing_events} | "
        f"engine={engine_ms_total/max(1,steps):.2f}ms/step | wall={wall_s:.1f}s"
    )
    return cam_report, review_samples


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    eval_cfg, _ = load_multicamera_evaluation_config(CONFIG_DIR / "multicamera_evaluation.example.yaml")
    occ_cfg = load_occupancy_config(CONFIG_DIR / "occupancy_engine.example.yaml")

    detector = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.25))
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))

    report: dict[str, Any] = {
        "note": (
            "Evaluación técnica y visual sobre videos reales parking_005.avi y parking_006.mp4. "
            "No existen etiquetas ground truth anotadas por espacio y frame; por tanto NO se "
            "reportan Precision, Recall ni F1. confidence refleja solidez de evidencia, no "
            "probabilidad calibrada estadísticamente."
        ),
        "config": asdict(occ_cfg),
        "cameras": {},
    }
    all_review_samples: list[dict[str, Any]] = []

    r5, s5 = _run_camera_audit(
        "parking_005",
        "videos parking/videos parking/parking_005.avi",
        detector,
        processor,
        eval_cfg,
        occ_cfg,
        snapshot_targets_s={
            "parking_005_t05s_stabilized.png": 5.0,
            "parking_005_t30s_edge_partial_check.png": 30.0,
        },
    )
    report["cameras"]["parking_005"] = r5
    all_review_samples.extend(s5)

    r6, s6 = _run_camera_audit(
        "parking_006",
        "videos parking/videos parking/parking_006.mp4",
        detector,
        processor,
        eval_cfg,
        occ_cfg,
        snapshot_targets_s={
            "parking_006_t04s_initial_R01_L02_free.png": 4.0,
        },
    )
    report["cameras"]["parking_006"] = r6
    all_review_samples.extend(s6)

    (AUDIT_DIR / "phase5_audit_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (AUDIT_DIR / "manual_review_sample_template.json").write_text(
        json.dumps(
            {
                "instructions": "Completar manual_label ('FREE', 'OCCUPIED', 'UNKNOWN') inspeccionando los videos originales.",
                "samples": all_review_samples,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Reporte guardado en: {AUDIT_DIR / 'phase5_audit_report.json'}")


if __name__ == "__main__":
    main()
