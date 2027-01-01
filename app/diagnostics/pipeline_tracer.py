"""Trazador externo no intrusivo de extremo a extremo (Etapa 1).

Garantías de aislamiento (Condición #3):
  1. El detector diagnóstico (``conf=0.10``) es una instancia completamente
     independiente del detector de producción (``conf=0.25``) y solo se ejecuta
     en los fotogramas muestreados para estudiar detecciones descartadas.
  2. Sus detecciones ``[0.10, 0.25)`` jamás entran a ``ByteTrackTracker`` ni a
     ``OccupancyEngine``.
  3. Las lecturas internas de Fase 3/5 usan un ``CoordinateMapper`` dedicado de
     diagnóstico y copias primitivas de solo lectura de la memoria temporal.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from shapely.geometry import Polygon

from app.calibration.coordinate_mapper import CoordinateMapper
from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig, VehicleDetection
from app.detection.yolo_detector import YOLODetector
from app.evaluation.metrics import compute_iou
from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    MultiCameraEvaluator,
    load_multicamera_evaluation_config,
    sample_video_frames,
)
from app.geometry.geometry_manager import CameraGeometryConfig, load_camera_geometry
from app.geometry.spatial_analyzer import analyze_vehicle_relations
from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import CameraFrameInput
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig

CAMERA_RUN_SPECS: dict[str, tuple[str, int, float | None, list[int]]] = {
    "parking_005": ("parking_005.avi", 5, None, [60, 750, 1470]),
    "parking_006": ("parking_006.mp4", 5, None, [100, 325, 550, 1150]),
    "parking_007": ("parking_007.mp4", 5, 60.0, [45, 450, 870]),
    "parking_008": ("parking_008.mp4", 10, 60.0, [150, 810, 1650]),
    "parking_009": ("parking_009.avi", 3, None, [30, 132]),
    "parking_010": ("parking_010.mp4", 2, None, [24, 96, 184]),
}


def _find_untracked_detections(
    prod_dets: list[VehicleDetection],
    active_tracks: list[Any],
    iou_thresh: float = 0.45,
) -> list[VehicleDetection]:
    untracked: list[VehicleDetection] = []
    for d in prod_dets:
        matched = any(compute_iou(d.bbox, tv.bbox) >= iou_thresh for tv in active_tracks)
        if not matched:
            untracked.append(d)
    return untracked


def _find_low_conf_only_detections(
    low_dets: list[VehicleDetection],
    prod_dets: list[VehicleDetection],
    iou_thresh: float = 0.45,
) -> list[VehicleDetection]:
    low_only: list[VehicleDetection] = []
    for d in low_dets:
        if d.confidence >= 0.25:
            continue
        matched = any(
            pd.confidence >= 0.25 and compute_iou(d.bbox, pd.bbox) >= iou_thresh
            for pd in prod_dets
        )
        if not matched:
            low_only.append(d)
    return low_only


def _serialize_det(d: VehicleDetection) -> dict[str, Any]:
    return {
        "class_name": d.class_name,
        "confidence": round(float(d.confidence), 4),
        "bbox": [round(float(v), 1) for v in d.bbox],
        "bottom_center": [round(float(d.bottom_center[0]), 1), round(float(d.bottom_center[1]), 1)],
    }


def _snapshot_frame_trace(
    geom: CameraGeometryConfig,
    frame_id: int,
    timestamp: float,
    prod_dets: list[VehicleDetection],
    low_dets: list[VehicleDetection],
    active_tracks: list[Any],
    lost_tracks: list[Any],
    engine: OccupancyEngine,
    diag_mapper: CoordinateMapper,
    p4_map: dict[tuple[str, str], Any],
) -> dict[str, Any]:
    cam_id = geom.camera_id
    untracked = _find_untracked_detections(prod_dets, active_tracks)
    low_only = _find_low_conf_only_detections(low_dets, prod_dets)

    # Proyección independiente de solo lectura (NO usa ni altera el mapper de engine).
    proj_batch = diag_mapper.project_vehicles(active_tracks)
    proj_by_tid = {pv.track_id: pv for pv in proj_batch.projected}
    unproj_by_tid = {u.track_id: u.reason for u in proj_batch.unprojectable}

    # Instantánea primitiva cinemática (sin mutar _motion_tracker._entries).
    kin_snap: dict[int, dict[str, Any]] = {}
    for (cid, tid), entry in engine._motion_tracker._entries.items():
        if cid != cam_id or not entry.samples:
            continue
        t0, p0 = entry.samples[0]
        t1, p1 = entry.samples[-1]
        age = max(0.0, t1 - t0)
        disp = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        kin_snap[tid] = {
            "samples": len(entry.samples),
            "age_s": round(age, 3),
            "displacement_plane": round(disp, 2),
            "speed_plane_s": round(disp / age if age > 1e-6 else 0.0, 2),
        }

    # Precalcular polígonos de plano para evaluar pertenencia individual de los 5 puntos.
    plane_polys = {
        sp.space_id: Polygon(sp.to_plane_polygon(diag_mapper)) for sp in geom.spaces
    }

    last_obs = engine.get_last_camera_observations()
    cur_states = engine.get_current_states()
    space_traces: dict[str, Any] = {}

    for sp in geom.spaces:
        sid = sp.space_id
        gid = f"{cam_id}:{sid}"
        obs = last_obs.get((cam_id, sid))
        st = cur_states.get(gid)
        mem = engine._stabilizer._memory.get(gid)
        p4 = p4_map.get((cam_id, sid))
        sp_plane_poly = plane_polys[sid]

        # Puntos de contacto de los vehículos que evidencian este espacio
        contact_details: list[dict[str, Any]] = []
        if obs is not None:
            for ev in obs.vehicle_evidences:
                pv = proj_by_tid.get(ev.track_id)
                if pv is None:
                    continue
                pts_info = []
                for cp in pv.estimated_ground_contact_points:
                    from shapely.geometry import Point

                    inside = bool(sp_plane_poly.covers(Point(cp.plane_point)))
                    pts_info.append({
                        "label": cp.label,
                        "image_point": [round(cp.image_point[0], 1), round(cp.image_point[1], 1)],
                        "plane_point": [round(cp.plane_point[0], 1), round(cp.plane_point[1], 1)],
                        "weight": cp.weight,
                        "inside_space": inside,
                    })
                contact_details.append({
                    "track_id": ev.track_id,
                    "role": ev.role.value,
                    "class_name": ev.class_name,
                    "detection_confidence": round(ev.detection_confidence, 4),
                    "contact_inside_ratio": round(ev.contact_inside_ratio, 3),
                    "bbox_overlap_ratio": round(ev.bbox_overlap_ratio, 3),
                    "point_inside": ev.point_inside,
                    "in_driving_lane": ev.in_driving_lane,
                    "is_moving": ev.is_moving,
                    "association_score": round(ev.association_score, 3),
                    "notes": ev.notes,
                    "kinematics": kin_snap.get(ev.track_id),
                    "contact_points": pts_info,
                })

        # Detecciones sin track y detecciones de baja confianza que intersectan este espacio
        sp_px_poly = Polygon(sp.to_pixel_polygon(geom.reference_resolution))
        sp_area = max(1.0, float(sp_px_poly.area))
        from shapely.geometry import box

        untracked_hits = []
        for ud in untracked:
            inter = sp_px_poly.intersection(box(*ud.bbox)).area / sp_area
            if inter >= 0.08:
                untracked_hits.append({**_serialize_det(ud), "overlap_ratio": round(inter, 3)})

        low_conf_hits = []
        for ld in low_only:
            inter = sp_px_poly.intersection(box(*ld.bbox)).area / sp_area
            if inter >= 0.08:
                low_conf_hits.append({**_serialize_det(ld), "overlap_ratio": round(inter, 3)})

        space_traces[sid] = {
            "space_id": sid,
            "final_status": st.status.value if st else "UNKNOWN",
            "final_confidence": round(st.confidence, 4) if st else 0.0,
            "evidence_sufficient": bool(st.evidence_sufficient) if st else False,
            "contributing_vehicles": [[c, t] for c, t in st.contributing_vehicles] if st else [],
            "state_reasons": list(st.reasons) if st else [],
            "instant_status": obs.instant_status.value if obs else "UNKNOWN",
            "occupied_evidence": round(obs.occupied_evidence, 4) if obs else 0.0,
            "free_evidence": round(obs.free_evidence, 4) if obs else 0.0,
            "static_visible_ratio": round(obs.static_visible_ratio, 3) if obs else 0.0,
            "dynamic_occluded_ratio": round(obs.dynamic_occluded_ratio, 3) if obs else 0.0,
            "instant_effective_visible_ratio": round(obs.instant_effective_visible_ratio, 3) if obs else 0.0,
            "negative_evidence_eligible": bool(obs.negative_evidence_eligible) if obs else False,
            "discarded_reasons": list(obs.discarded_reasons) if obs else [],
            "p4_overall_score": round(p4.overall_score, 3) if p4 else 0.0,
            "p4_quality_level": p4.quality_level.value if p4 else "insufficient_data",
            "p4_pixel_area": round(p4.perspective.pixel_area, 1) if p4 else 0.0,
            "p4_min_side_px": round(p4.perspective.min_side_px, 1) if p4 else 0.0,
            "p4_foreshortening": round(p4.perspective.foreshortening_ratio, 3) if p4 else 0.0,
            "stabilizer_memory": {
                "ema_occ": round(mem.ema_occ, 4),
                "ema_free": round(mem.ema_free, 4),
                "occ_streak_frames": mem.occ_streak_frames,
                "free_streak_frames": mem.free_streak_frames,
                "occ_first_ts": round(mem.occ_first_ts, 3) if mem.occ_first_ts is not None else None,
                "free_first_ts": round(mem.free_first_ts, 3) if mem.free_first_ts is not None else None,
                "last_reliable_timestamp": round(mem.last_reliable_timestamp, 3) if mem.last_reliable_timestamp is not None else None,
            } if mem is not None else None,
            "vehicle_evidences": contact_details,
            "untracked_prod_hits": untracked_hits,
            "low_conf_only_hits": low_conf_hits,
        }

    return {
        "camera_id": cam_id,
        "frame_id": frame_id,
        "timestamp_s": round(timestamp, 3),
        "counts": {
            "prod_detections": len(prod_dets),
            "low_conf_only_detections": len(low_only),
            "active_tracks": len(active_tracks),
            "lost_tracks": len(lost_tracks),
            "untracked_prod_detections": len(untracked),
            "unprojectable_tracks": len(unproj_by_tid),
        },
        "active_tracks": [
            {
                "track_id": tv.track_id,
                "class_name": tv.class_name,
                "confidence": round(tv.confidence, 4),
                "bbox": [round(float(v), 1) for v in tv.bbox],
                "bottom_center": [round(float(tv.bottom_center[0]), 1), round(float(tv.bottom_center[1]), 1)],
                "unprojectable_reason": unproj_by_tid.get(tv.track_id),
            }
            for tv in active_tracks
        ],
        "lost_tracks": [
            {
                "track_id": tv.track_id,
                "class_name": tv.class_name,
                "confidence": round(tv.confidence, 4),
                "bbox": [round(float(v), 1) for v in tv.bbox],
            }
            for tv in lost_tracks
        ],
        "untracked_prod_detections": [_serialize_det(d) for d in untracked],
        "low_conf_only_detections": [_serialize_det(d) for d in low_only],
        "spaces": space_traces,
    }


def verify_production_equivalence(
    config_dir: Path,
    videos_dir: Path,
    camera_id: str = "parking_009",
) -> dict[str, Any]:
    """Verifica que el trazador externo produce exactamente el mismo estado que producción."""
    video_name, frame_step, max_seconds, target_fids = CAMERA_RUN_SPECS[camera_id]
    geom = load_camera_geometry(config_dir / f"{camera_id}_geometry.yaml")
    video_path = videos_dir / video_name
    eval_cfg, _ = load_multicamera_evaluation_config(config_dir / "multicamera_evaluation.example.yaml")
    occ_cfg = load_occupancy_config(config_dir / "occupancy_engine.example.yaml")

    samples, declared_fps = sample_video_frames(video_path, num_samples=eval_cfg.num_temporal_samples)
    evaluator = MultiCameraEvaluator(eval_cfg)
    p4_list = evaluator.evaluate_camera(CameraEvaluationInput(geom, video_name, samples, declared_fps=declared_fps))
    p4_map = {(e.camera_id, e.local_space_id): e for e in p4_list}

    prod_det = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.10))
    diag_det = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.10))
    proc = FrameProcessor(ImageProcessor(ProcessingConfig()))
    diag_mapper = CoordinateMapper(geom.calibration)

    def _run_once(with_tracer: bool) -> tuple[dict[str, tuple], int]:
        eng = OccupancyEngine(occ_cfg, [geom], p4_map)
        cam_cfg = CameraConfig(camera_id, camera_id, str(video_path), SourceType.VIDEO_FILE, frame_step=frame_step)
        with OpenCVCameraSource(cam_cfg) as src:
            fps = src.get_metadata().declared_fps or declared_fps or 25.0
            trk = ByteTrackTracker(TrackerConfig(frame_rate=compute_effective_frame_rate(fps, frame_step=frame_step)))
            while True:
                raw = src.read_frame()
                if raw is None:
                    break
                if raw.frame_id % frame_step != 0:
                    continue
                ts = float(raw.frame_id) / float(fps)
                if max_seconds is not None and ts > max_seconds:
                    break
                pf = proc.process(raw)
                dets = prod_det.detect(pf)
                active = trk.update(dets, pf.frame_id, ts, pf.original_resolution, camera_id)
                lost = trk.get_lost_tracks()
                eng.process_timestep({camera_id: CameraFrameInput(camera_id, pf.frame_id, ts, tuple(active + lost), tuple(dets))}, ts, pf.frame_id)
                if with_tracer and pf.frame_id in target_fids:
                    low_dets = diag_det.detect(pf)
                    _snapshot_frame_trace(geom, pf.frame_id, ts, dets, low_dets, active, lost, eng, diag_mapper, p4_map)
        summary = {
            gid: (st.status.value, round(st.confidence, 6), tuple(st.contributing_vehicles), tuple(st.reasons))
            for gid, st in sorted(eng.get_current_states().items())
        }
        return summary, len(eng.get_transition_history())

    clean_res, clean_tr = _run_once(with_tracer=False)
    traced_res, traced_tr = _run_once(with_tracer=True)
    identical = (clean_res == traced_res) and (clean_tr == traced_tr)
    if not identical:
        raise AssertionError(f"El trazador alteró la salida de producción en {camera_id}")
    return {"camera_id": camera_id, "identical": identical, "spaces_checked": len(clean_res), "transitions": clean_tr}


def run_and_cache_traces(
    config_dir: Path,
    videos_dir: Path,
    cache_file: Path,
    recompute: bool = False,
) -> dict[str, Any]:
    """Ejecuta el pipeline sobre las 6 cámaras una vez y cachea las trazas de los 18 cortes."""
    if cache_file.is_file() and not recompute:
        return json.loads(cache_file.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    eval_cfg, _ = load_multicamera_evaluation_config(config_dir / "multicamera_evaluation.example.yaml")
    occ_cfg = load_occupancy_config(config_dir / "occupancy_engine.example.yaml")
    evaluator = MultiCameraEvaluator(eval_cfg)

    prod_det = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.10))
    diag_det = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.10))
    proc = FrameProcessor(ImageProcessor(ProcessingConfig()))

    equiv = verify_production_equivalence(config_dir, videos_dir, camera_id="parking_009")

    frames_traces: list[dict[str, Any]] = []
    camera_summaries: dict[str, Any] = {}

    for cam_id, (video_name, frame_step, max_seconds, target_fids) in CAMERA_RUN_SPECS.items():
        tc0 = time.perf_counter()
        geom = load_camera_geometry(config_dir / f"{cam_id}_geometry.yaml")
        video_path = videos_dir / video_name
        samples, declared_fps = sample_video_frames(video_path, num_samples=eval_cfg.num_temporal_samples)
        p4_list = evaluator.evaluate_camera(CameraEvaluationInput(geom, video_name, samples, declared_fps=declared_fps))
        p4_map = {(e.camera_id, e.local_space_id): e for e in p4_list}

        diag_mapper = CoordinateMapper(geom.calibration)
        engine = OccupancyEngine(occ_cfg, [geom], p4_map)
        cam_cfg = CameraConfig(cam_id, cam_id, str(video_path), SourceType.VIDEO_FILE, frame_step=frame_step)
        target_set = set(target_fids)
        captured_fids: set[int] = set()
        steps = 0

        with OpenCVCameraSource(cam_cfg) as src:
            fps = src.get_metadata().declared_fps or declared_fps or 25.0
            eff_fps = compute_effective_frame_rate(fps, frame_step=frame_step)
            tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))

            while True:
                raw = src.read_frame()
                if raw is None:
                    break
                if raw.frame_id % frame_step != 0:
                    continue
                ts = float(raw.frame_id) / float(fps)
                if max_seconds is not None and ts > max_seconds:
                    break
                pf = proc.process(raw)
                dets = prod_det.detect(pf)
                active = tracker.update(dets, pf.frame_id, ts, pf.original_resolution, cam_id)
                lost = tracker.get_lost_tracks()
                engine.process_timestep(
                    {cam_id: CameraFrameInput(cam_id, pf.frame_id, ts, tuple(active + lost), tuple(dets))},
                    ts,
                    pf.frame_id,
                )
                steps += 1

                # Si un frame_id objetivo exacto cae entre pasos, capturar el primero >= target
                for tf in target_fids:
                    if tf not in captured_fids and pf.frame_id >= tf:
                        low_dets = diag_det.detect(pf)
                        tr = _snapshot_frame_trace(
                            geom=geom,
                            frame_id=tf,  # alineado con la lámina neutra de referencia
                            timestamp=ts,
                            prod_dets=dets,
                            low_dets=low_dets,
                            active_tracks=active,
                            lost_tracks=tracker.get_lost_tracks(),
                            engine=engine,
                            diag_mapper=diag_mapper,
                            p4_map=p4_map,
                        )
                        tr["actual_processed_frame_id"] = pf.frame_id
                        frames_traces.append(tr)
                        captured_fids.add(tf)

        camera_summaries[cam_id] = {
            "source": video_name,
            "steps_processed": steps,
            "frame_step": frame_step,
            "max_seconds": max_seconds,
            "transitions": len(engine.get_transition_history()),
            "elapsed_s": round(time.perf_counter() - tc0, 2),
        }
        print(f"TRACED {cam_id}: {steps} pasos, {len(captured_fids)}/{len(target_set)} cortes en {camera_summaries[cam_id]['elapsed_s']}s")

    payload = {
        "equivalence_check": equiv,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "camera_summaries": camera_summaries,
        "frames_traces": frames_traces,
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
