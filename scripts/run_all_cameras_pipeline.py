"""Ejecución unificada de las Fases 3, 4 y 5 sobre las 6 cámaras válidas.

Lee las geometrías actualizadas en ``data/configurations/parking_00X_geometry.yaml``
y genera reportes e imágenes de auditoría en ``outputs/all_cameras_audit/``.

Nota: no existen anotaciones ground truth para estos videos, por lo que no se
calculan ni reportan Precision, Recall o F1.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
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
from app.geometry.spatial_analyzer import validate_spaces
from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import CameraFrameInput, OccupancyStatus
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig
from app.visualization.evaluation_viewer import render_camera_evaluation_overlay
from app.visualization.geometry_viewer import render_spaces_overlay
from app.visualization.occupancy_viewer import (
    render_camera_occupancy_overlay,
    render_occupancy_timeline,
    render_schematic_occupancy_map,
)

CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
VIDEOS_DIR = PROJECT_ROOT / "videos parking" / "videos parking"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "all_cameras_audit"

CAMERA_SPECS: list[tuple[str, str, int, float | None]] = [
    ("parking_005", "parking_005.avi", 5, None),
    ("parking_006", "parking_006.mp4", 5, None),
    ("parking_007", "parking_007.mp4", 5, 60.0),
    ("parking_008", "parking_008.mp4", 10, 60.0),
    ("parking_009", "parking_009.avi", 3, None),
    ("parking_010", "parking_010.mp4", 2, None),
]


def _compose_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Combina dos imágenes horizontalmente ajustando la altura de la derecha."""
    target_h = left.shape[0]
    scale = target_h / max(1, right.shape[0])
    target_w = max(1, int(round(right.shape[1] * scale)))
    resized_right = cv2.resize(right, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sep = np.full((target_h, 8, 3), (24, 26, 30), dtype=np.uint8)
    return np.hstack((left, sep, resized_right))


def main() -> None:
    t_total = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    eval_cfg, _ = load_multicamera_evaluation_config(CONFIG_DIR / "multicamera_evaluation.example.yaml")
    occ_cfg = load_occupancy_config(CONFIG_DIR / "occupancy_engine.example.yaml")

    detector = YOLODetector(
        DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.10)
    )
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    evaluator = MultiCameraEvaluator(eval_cfg)

    report: dict[str, Any] = {
        "note": (
            "No existen anotaciones ground truth para estos videos. "
            "No se reportan metricas de Precision, Recall ni F1."
        ),
        "cameras": {},
    }

    for cam_id, video_name, frame_step, max_seconds in CAMERA_SPECS:
        t_cam = time.perf_counter()
        geom_path = CONFIG_DIR / f"{cam_id}_geometry.yaml"
        video_path = VIDEOS_DIR / video_name
        geom = load_camera_geometry(geom_path)
        assert geom.calibration is not None and geom.calibration.is_valid, f"{cam_id}: calibracion invalida"

        # Fase 3: validación y overlay geométrico
        val_report = validate_spaces(geom.spaces)
        samples, declared_fps = sample_video_frames(video_path, num_samples=eval_cfg.num_temporal_samples)
        phase3_img = render_spaces_overlay(
            samples[0][1], geom.spaces, overlaps=val_report.overlaps, zones=geom.zones
        )
        cv2.imwrite(str(OUTPUT_DIR / f"{cam_id}_phase3_geometry.png"), phase3_img)

        # Fase 4: evaluación de calidad y visibilidad por espacio
        cam_input = CameraEvaluationInput(geom, video_name, samples, declared_fps=declared_fps)
        p4_list = evaluator.evaluate_camera(cam_input)
        p4_map = {(ev.camera_id, ev.local_space_id): ev for ev in p4_list}
        phase4_img = render_camera_evaluation_overlay(samples[0][1], geom.spaces, p4_list, zones=geom.zones)
        cv2.imwrite(str(OUTPUT_DIR / f"{cam_id}_phase4_evaluation.png"), phase4_img)

        scores = [ev.overall_score for ev in p4_list]
        level_dist: dict[str, int] = {}
        for ev in p4_list:
            key = ev.quality_level.value
            level_dist[key] = level_dist.get(key, 0) + 1

        # Fase 5: motor inteligente de ocupación (estabilización temporal)
        cam_cfg = CameraConfig(cam_id, cam_id, str(video_path), SourceType.VIDEO_FILE, frame_step=frame_step)
        timestamps: list[float] = []
        states_history: dict[str, list[OccupancyStatus]] = {sp.space_id: [] for sp in geom.spaces}

        with OpenCVCameraSource(cam_cfg) as src:
            meta = src.get_metadata()
            fps = meta.declared_fps or declared_fps or 25.0
            eff_fps = compute_effective_frame_rate(fps, frame_step=frame_step)
            tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))
            engine = OccupancyEngine(occ_cfg, [geom], p4_map, mappings=None)

            last_img: np.ndarray | None = None
            last_tracked: list[Any] = []
            last_obs: dict[str, Any] = {}
            last_ts = 0.0
            steps = 0

            while True:
                raw = src.read_frame()
                if raw is None:
                    break
                if raw.frame_id % frame_step != 0:
                    continue
                ts = float(raw.frame_id) / float(fps)
                if max_seconds is not None and ts > max_seconds:
                    break
                processed = processor.process(raw)
                dets = detector.detect(processed)
                tracked = tracker.update(
                    dets, processed.frame_id, ts, processed.original_resolution, cam_id
                )
                lost = tracker.get_lost_tracks()
                engine.process_timestep(
                    {cam_id: CameraFrameInput(cam_id, processed.frame_id, ts, tuple(tracked + lost), tuple(dets))},
                    timestamp=ts,
                    frame_id=processed.frame_id,
                )
                cur_states = engine.get_current_states()
                timestamps.append(ts)
                for sp in geom.spaces:
                    states_history[sp.space_id].append(cur_states[f"{cam_id}:{sp.space_id}"].status)

                steps += 1
                last_img = processed.original_image
                last_tracked = tracked
                last_obs = {
                    lid: o for (cid, lid), o in engine.get_last_camera_observations().items() if cid == cam_id
                }
                last_ts = ts

        final_global = engine.get_current_states()
        local_states = {sp.space_id: final_global[f"{cam_id}:{sp.space_id}"] for sp in geom.spaces}
        counts = {
            OccupancyStatus.OCCUPIED.value: 0,
            OccupancyStatus.FREE.value: 0,
            OccupancyStatus.UNKNOWN.value: 0,
        }
        for st in local_states.values():
            counts[st.status.value] += 1

        if last_img is not None:
            cam_occ_img = render_camera_occupancy_overlay(
                last_img,
                geom.spaces,
                local_states,
                tracked_vehicles=last_tracked,
                camera_observations=last_obs,
                zones=geom.zones,
                timestamp=last_ts,
            )
            schematic_img = render_schematic_occupancy_map(
                geom.calibration,
                geom.spaces,
                local_states,
                zones=geom.zones,
                timestamp=last_ts,
            )
            combined_img = _compose_side_by_side(cam_occ_img, schematic_img)
            cv2.imwrite(str(OUTPUT_DIR / f"{cam_id}_phase5_occupancy_final.png"), combined_img)

        timeline_img = render_occupancy_timeline(
            [sp.space_id for sp in geom.spaces],
            timestamps,
            states_history,
            title=f"Timeline de ocupacion [{cam_id}] ({len(geom.spaces)} espacios, {steps} pasos, t=0..{last_ts:.1f}s)",
        )
        cv2.imwrite(str(OUTPUT_DIR / f"{cam_id}_phase5_timeline.png"), timeline_img)

        elapsed_s = round(time.perf_counter() - t_cam, 2)
        transitions = len(engine.get_transition_history())
        report["cameras"][cam_id] = {
            "source": video_name,
            "resolution": list(geom.reference_resolution),
            "frame_step": frame_step,
            "max_seconds": max_seconds,
            "spaces_count": len(geom.spaces),
            "zones_count": len(geom.zones),
            "overlaps_count": len(val_report.overlaps),
            "phase4": {
                "score_min": round(min(scores), 3) if scores else None,
                "score_mean": round(sum(scores) / len(scores), 3) if scores else None,
                "score_max": round(max(scores), 3) if scores else None,
                "quality_distribution": level_dist,
            },
            "phase5": {
                "steps": steps,
                "window_end_s": round(last_ts, 2),
                "final_counts": counts,
                "transitions": transitions,
                "elapsed_s": elapsed_s,
            },
        }
        print(
            f"[{cam_id}] spaces={len(geom.spaces):2d} zones={len(geom.zones)} overlaps={len(val_report.overlaps):2d} | "
            f"p4={report['cameras'][cam_id]['phase4']['score_mean']:.2f} "
            f"(min={report['cameras'][cam_id]['phase4']['score_min']:.2f}, max={report['cameras'][cam_id]['phase4']['score_max']:.2f}) | "
            f"p5 O={counts['OCCUPIED']:2d} F={counts['FREE']:2d} ?={counts['UNKNOWN']:2d} "
            f"trans={transitions:3d} ({steps} pasos, {last_ts:.1f}s, wall={elapsed_s:.1f}s)"
        )

    report["total_wall_s"] = round(time.perf_counter() - t_total, 2)
    out_json = OUTPUT_DIR / "all_cameras_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"DONE -> {out_json} ({report['total_wall_s']}s)")


if __name__ == "__main__":
    main()
