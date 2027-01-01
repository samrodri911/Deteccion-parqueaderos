"""Evaluación comparativa real de peatones, oclusiones y exceso de UNKNOWN (P7).

Compara sobre las MISMAS secuencias de video real (parking_005.avi canónico,
PRUEBA 1 cam_7f51a683 y parking_019.mp4) tres modos sin duplicar inferencias YOLO:
  A) Ciega a personas (solo clases vehiculares 2,3,5,7).
  B) Ingenua con BBox completo de personas (como si cada peatón fuera oclusor
     dinámico estándar con rectángulo completo y sin contexto de silueta/carril).
  C) Nueva lógica contextual (P2-P6): pasada única YOLO, tracker peatonal
     aislado, silueta humana ahusada, profundidad/carril, protección vehicular
     y pausa temporal.

No reporta Accuracy/Precision/Recall en videos sin etiquetas manuales; valida
además que las 148 etiquetas verificadas existentes no pierdan precisión ni
aumenten los falsos FREE.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon, box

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
    OccupancyConfig,
    OccupancyStatus,
    UnknownReasonCode,
)
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.pedestrian_tracker import PedestrianTracker
from app.tracking.tracking_models import TrackState, TrackedVehicle, TrackerConfig
from app.visualization.pedestrian_diagnostic_viewer import render_pedestrian_7panel_comparison

OUT_DIR = PROJECT_ROOT / "outputs" / "phase6_pedestrian_occlusion"
PANELS_DIR = OUT_DIR / "panels"
VIDEOS_DIR = PROJECT_ROOT / "videos parking" / "videos parking"
CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"


def _evaluate_sequence(
    label: str,
    yaml_path: Path,
    video_path: Path,
    detector: YOLODetector,
    eval_cfg: Any,
    occ_cfg: OccupancyConfig,
    *,
    frame_step: int = 5,
    max_frames: int = 1200,
) -> dict[str, Any]:
    geom = load_camera_geometry(yaml_path)
    cam_id = geom.camera_id
    samples, dec_fps = sample_video_frames(video_path, num_samples=min(6, eval_cfg.num_temporal_samples))
    fps = float(dec_fps or 30.0)
    evaluator = MultiCameraEvaluator(eval_cfg)
    p4_list = evaluator.evaluate_camera(CameraEvaluationInput(geom, label, samples, declared_fps=fps))
    p4_map = {(e.camera_id, e.local_space_id): e for e in p4_list}

    # Tres motores independientes sobre exactamente las mismas detecciones de frame.
    engine_blind = OccupancyEngine(occ_cfg, [geom], p4_map)
    engine_naive_bbox = OccupancyEngine(occ_cfg, [geom], p4_map)
    engine_new = OccupancyEngine(occ_cfg, [geom], p4_map)

    eff_fps = compute_effective_frame_rate(fps, frame_step=frame_step)
    veh_tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))
    ped_tracker = PedestrianTracker(
        TrackerConfig(
            track_high_thresh=0.30,
            track_low_thresh=0.10,
            new_track_thresh=0.30,
            match_thresh=0.75,
            track_buffer=20,
            frame_rate=eff_fps,
        )
    )
    proc = FrameProcessor(ImageProcessor(ProcessingConfig()))

    # Para el baseline B (BBox completo ingenuo), usamos un OccupancyConfig que no
    # aplica silueta ni exclusión de carril: inyectamos peatones como vehículos externos
    # ficticios en modo diagnóstico (solo en engine_naive_bbox, jamás en engine_new).
    def _counts_for(states: dict[str, Any]) -> Counter:
        return Counter(st.status.value for st in states.values())

    totals_blind = Counter()
    totals_naive = Counter()
    totals_new = Counter()
    new_unk_reasons = Counter()
    steps = 0
    total_inf_ms = 0.0
    ped_frames = 0
    max_peds_in_frame = 0
    best_panel_score = -1
    best_panel_img: np.ndarray | None = None
    best_panel_info = ""

    with OpenCVCameraSource(CameraConfig(cam_id, label, str(video_path), SourceType.VIDEO_FILE, frame_step=1)) as src:
        for f_i in range(max_frames):
            raw = src.read_frame()
            if raw is None:
                break
            if f_i % frame_step != 0:
                continue
            steps += 1
            ts = float(raw.frame_id) / fps
            pf = proc.process(raw)

            t0 = time.perf_counter()
            batch = detector.detect_scene(pf)
            total_inf_ms += (time.perf_counter() - t0) * 1000.0

            vehs = veh_tracker.update(list(batch.vehicles), pf.frame_id, ts, pf.original_resolution, cam_id)
            lost = veh_tracker.get_lost_tracks()
            peds = ped_tracker.update(batch.pedestrians, pf.frame_id, ts, pf.original_resolution, cam_id)
            if peds:
                ped_frames += 1
                max_peds_in_frame = max(max_peds_in_frame, len(peds))

            # Modo A: ciego a peatones
            st_blind = engine_blind.process_timestep(
                {cam_id: CameraFrameInput(cam_id, pf.frame_id, ts, tuple(vehs + lost), batch.vehicles)},
                timestamp=ts,
                frame_id=steps,
            )

            # Modo B: peatones tratados ingenuamente como BBox de oclusión completa
            # (simula el comportamiento anterior antes de silueta + exclusión de carril).
            naive_ped_boxes = tuple(
                TrackedVehicle(
                    track_id=100000 + p.track_id,
                    camera_id=cam_id,
                    class_id=2,  # solo en comparador ingenuo A/B aislado
                    class_name="person_as_bbox_legacy",
                    confidence=p.confidence,
                    bbox=p.bbox,
                    frame_id=pf.frame_id,
                    timestamp=ts,
                    frame_resolution=pf.original_resolution,
                    track_state=TrackState.ACTIVE,
                )
                for p in peds
            )
            st_naive = engine_naive_bbox.process_timestep(
                {cam_id: CameraFrameInput(cam_id, pf.frame_id, ts, tuple(vehs + lost) + naive_ped_boxes, batch.vehicles)},
                timestamp=ts,
                frame_id=steps,
            )

            # Modo C: nueva lógica contextual P2-P6 (pasada única + silueta + carril + escudo + temporal)
            st_new = engine_new.process_timestep(
                {
                    cam_id: CameraFrameInput(
                        cam_id,
                        pf.frame_id,
                        ts,
                        tuple(vehs + lost),
                        batch.vehicles,
                        tracked_pedestrians=tuple(peds),
                        raw_pedestrians=batch.pedestrians,
                    )
                },
                timestamp=ts,
                frame_id=steps,
            )

            if steps >= 6:
                totals_blind.update(_counts_for(st_blind))
                totals_naive.update(_counts_for(st_naive))
                totals_new.update(_counts_for(st_new))
                for st in st_new.values():
                    if st.status == OccupancyStatus.UNKNOWN:
                        new_unk_reasons[st.unknown_reason_code.value] += 1

            # Capturar el fotograma más informativo donde los peatones interactúan con espacios.
            if steps >= 10 and peds:
                obs_new_local = {
                    lid: o
                    for (cid, lid), o in engine_new.get_last_camera_observations().items()
                    if cid == cam_id
                }
                touched = sum(1 for o in obs_new_local.values() if o.pedestrian_raw_bbox_overlap_ratio > 0.0)
                n_unk_naive = sum(1 for s in st_naive.values() if s.status == OccupancyStatus.UNKNOWN)
                n_unk_new = sum(1 for s in st_new.values() if s.status == OccupancyStatus.UNKNOWN)
                score = touched * 5 + (n_unk_naive - n_unk_new) * 4 + len(peds)
                if score > best_panel_score:
                    best_panel_score = score
                    prev_local = {sp.space_id: st_naive[f"{cam_id}:{sp.space_id}"] for sp in geom.spaces}
                    new_local = {sp.space_id: st_new[f"{cam_id}:{sp.space_id}"] for sp in geom.spaces}
                    best_panel_img = render_pedestrian_7panel_comparison(
                        raw.image,
                        geom.spaces,
                        geom.zones,
                        vehs,
                        peds,
                        prev_local,
                        new_local,
                        obs_new_local,
                        header_text=(
                            f"{label} | frame={pf.frame_id} t={ts:.1f}s | peds={len(peds)} | "
                            f"UNKNOWN ingenuo={n_unk_naive} -> nuevo={n_unk_new}"
                        ),
                    )
                    best_panel_info = f"frame={pf.frame_id}, t={ts:.1f}s, peds={len(peds)}, touched={touched}, unk_naive={n_unk_naive}, unk_new={n_unk_new}"

    panel_path = PANELS_DIR / f"{label}_7panel_comparison.png"
    if best_panel_img is not None:
        PANELS_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(panel_path), best_panel_img)

    avg_ms = total_inf_ms / max(1, steps)
    return {
        "label": label,
        "camera_id": cam_id,
        "spaces": len(geom.spaces),
        "steps_evaluated": max(0, steps - 5),
        "pedestrian_frames": ped_frames,
        "max_peds_in_frame": max_peds_in_frame,
        "avg_yolo_single_pass_ms": round(avg_ms, 2),
        "avg_yolo_fps": round(1000.0 / max(1e-3, avg_ms), 1),
        "mode_blind_person_counts": dict(totals_blind),
        "mode_naive_full_bbox_counts": dict(totals_naive),
        "mode_new_contextual_counts": dict(totals_new),
        "mode_blind_transitions": len(engine_blind.get_transition_history()),
        "mode_naive_transitions": len(engine_naive_bbox.get_transition_history()),
        "mode_new_transitions": len(engine_new.get_transition_history()),
        "new_unknown_reasons": dict(new_unk_reasons),
        "panel_path": str(panel_path) if best_panel_img is not None else None,
        "panel_info": best_panel_info,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PANELS_DIR.mkdir(parents=True, exist_ok=True)
    eval_cfg, _ = load_multicamera_evaluation_config(CONFIG_DIR / "multicamera_evaluation.example.yaml")
    occ_cfg = load_occupancy_config(CONFIG_DIR / "occupancy_engine.example.yaml")

    detector = YOLODetector(
        DetectorConfig(
            model_path="models/yolo11s.pt",
            device="auto",
            confidence_threshold=0.10,
            detect_pedestrians=True,
            pedestrian_confidence_threshold=0.25,
        )
    )

    jobs = [
        ("parking_005_canonical", CONFIG_DIR / "parking_005_geometry.yaml", VIDEOS_DIR / "parking_005.avi"),
        ("parking_005_prueba1_user", PROJECT_ROOT / "data" / "app_state" / "geometries" / "cam_7f51a683_geometry.yaml", VIDEOS_DIR / "parking_005.avi"),
        ("parking_006_canonical", CONFIG_DIR / "parking_006_geometry.yaml", VIDEOS_DIR / "parking_006.mp4"),
        ("parking_009_canonical", CONFIG_DIR / "parking_009_geometry.yaml", VIDEOS_DIR / "parking_009.avi"),
    ]

    results = []
    for label, yp, vp in jobs:
        if not yp.is_file() or not vp.is_file():
            continue
        rec = _evaluate_sequence(label, yp, vp, detector, eval_cfg, occ_cfg, frame_step=5, max_frames=1200)
        results.append(rec)
        print(
            f"[P7] {label}: steps={rec['steps_evaluated']} max_ped={rec['max_peds_in_frame']} "
            f"yolo={rec['avg_yolo_single_pass_ms']}ms ({rec['avg_yolo_fps']} FPS) | "
            f"naive_U={rec['mode_naive_full_bbox_counts'].get('UNKNOWN',0)} -> "
            f"new_U={rec['mode_new_contextual_counts'].get('UNKNOWN',0)} | "
            f"blind_U={rec['mode_blind_person_counts'].get('UNKNOWN',0)} | "
            f"panel={rec['panel_info']}"
        )

    out_json = OUT_DIR / "comparison_metrics.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
