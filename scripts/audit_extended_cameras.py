"""Calibración y auditoría (Fases 3 + 4 + 5) del resto de cámaras reales viables.

Incluye:
  - Par multicámara REAL MEVA: parking_001.avi + parking_002.avi (MEVA_P2_01..04)
  - parking_007.mp4 (854x480)
  - parking_008.mp4 (960x720)
  - parking_009.avi (1280x960)
  - parking_010.mp4 (1920x1080)

Excluye explícitamente (sin cajones identificables):
  - parking_003.avi (explanada sin cajones delimitados)
  - parking_004.avi (rotonda/vía sin cajones delimitados)
  - parking_011.avi (barrera de control de acceso, cero cajones)
"""

import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.calibration.calibration_models import ReferencePlaneSpec
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import pixels_to_normalized
from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import CoordinateSystem, PlaneUnit, SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector
from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    CameraSelectionService,
    MultiCameraEvaluator,
    load_multicamera_evaluation_config,
    sample_video_frames,
)
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    load_camera_geometry,
    save_camera_geometry,
)
from app.geometry.parking_space import GroundZone, ParkingSpace, SpaceOrigin, ZoneType
from app.geometry.space_grid import build_spaces_from_dividers
from app.geometry.spatial_analyzer import clip_polygon_to_unit_square
from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import CameraFrameInput, OccupancyStatus
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig
from app.visualization.evaluation_viewer import render_space_comparison_card
from app.visualization.geometry_viewer import render_spaces_overlay
from app.visualization.occupancy_viewer import render_camera_occupancy_overlay

CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "extended_cameras_audit"
VIDEOS_DIR = PROJECT_ROOT / "videos parking" / "videos parking"


def _make_space(
    space_id: str,
    cam_id: str,
    res: tuple[int, int],
    px_pts: list[tuple[float, float]],
    origin: SpaceOrigin = SpaceOrigin.OBSERVED,
    notes: str = "",
) -> ParkingSpace:
    norm = clip_polygon_to_unit_square(pixels_to_normalized(px_pts, res))
    return ParkingSpace(
        space_id=space_id,
        camera_id=cam_id,
        polygon_normalized=norm,
        reference_resolution=res,
        origin=origin,
        notes=notes,
    )


def _make_zone(
    zone_id: str,
    cam_id: str,
    ztype: ZoneType,
    label: str,
    res: tuple[int, int],
    px_pts: list[tuple[float, float]],
) -> GroundZone:
    norm = clip_polygon_to_unit_square(pixels_to_normalized(px_pts, res))
    return GroundZone(
        zone_id=zone_id,
        camera_id=cam_id,
        zone_type=ztype,
        polygon_normalized=norm,
        reference_resolution=res,
        label=label,
    )


def _build_all_geometries() -> list[tuple[CameraGeometryConfig, str, float | None]]:
    """Retorna (CameraGeometryConfig, nombre_video, max_seconds_para_fase5)."""
    configs: list[tuple[CameraGeometryConfig, str, float | None]] = []

    # 1. parking_001.avi (1920x1072) — MEVA G328 (Parking 2 bahía sur)
    res1 = (1920, 1072)
    cal1 = calibrate_camera(
        "parking_001", res1,
        image_points=[(830, 770), (1570, 770), (1610, 940), (790, 940)],
        plane_points=[(100, 200), (700, 200), (700, 400), (100, 400)],
        plane_spec=ReferencePlaneSpec(800, 520, PlaneUnit.ARBITRARY),
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        notes="MEVA G328 Parking 2 bahía sur (sin líneas pintadas; unidades arbitrarias).",
    )
    sp1 = [
        _make_space("P2_01", "parking_001", res1, [(850, 800), (998, 800), (998, 922), (850, 922)], SpaceOrigin.RECONSTRUCTED, "SUV oscuro compartido con parking_002"),
        _make_space("P2_02", "parking_001", res1, [(1005, 800), (1152, 800), (1152, 922), (1005, 922)], SpaceOrigin.RECONSTRUCTED, "SUV beige compartido con parking_002"),
        _make_space("P2_03", "parking_001", res1, [(1225, 800), (1400, 800), (1400, 918), (1225, 918)], SpaceOrigin.RECONSTRUCTED, "GMC vino tinto compartido con parking_002"),
        _make_space("P2_04", "parking_001", res1, [(1405, 800), (1565, 800), (1565, 916), (1405, 916)], SpaceOrigin.RECONSTRUCTED, "Hummer negro compartido con parking_002"),
    ]
    z1 = [_make_zone("LANE_P2", "parking_001", ZoneType.DRIVING_LANE, "Carril P2", res1, [(400, 725), (1570, 725), (1570, 795), (400, 795)])]
    configs.append((CameraGeometryConfig("parking_001", res1, cal1, sp1, z1), "parking_001.avi", 15.0))

    # 2. parking_002.avi (1920x1080) — MEVA G424 (Parking 2 vista cercana)
    res2 = (1920, 1080)
    cal2 = calibrate_camera(
        "parking_002", res2,
        image_points=[(100, 780), (1450, 780), (1450, 1060), (100, 1060)],
        plane_points=[(100, 150), (850, 150), (850, 450), (100, 450)],
        plane_spec=ReferencePlaneSpec(950, 550, PlaneUnit.ARBITRARY),
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        notes="MEVA G424 Parking 2 bahía sur (comparte MEVA_P2_01..04 con parking_001).",
    )
    # Divisores compartidos sin superposiciones (0 overlaps) alineados al asfalto/losa de concreto.
    divs2 = [
        ((0, 965), (0, 1078)),
        ((275, 920), (310, 1078)),
        ((665, 835), (815, 1078)),
        ((1030, 770), (1185, 1030)),
        ((1330, 745), (1495, 995)),
    ]
    raw_sp2 = build_spaces_from_dividers(
        "parking_002", res2, divs2,
        space_ids=["P2_01", "P2_02", "P2_03", "P2_04"],
        origins=[SpaceOrigin.AMBIGUOUS, SpaceOrigin.RECONSTRUCTED, SpaceOrigin.RECONSTRUCTED, SpaceOrigin.RECONSTRUCTED],
        notes_list=[
            "SUV oscuro parcialmente visible en borde inferior izquierdo",
            "SUV beige parcialmente recortada en borde inferior",
            "GMC vino tinto completo",
            "Hummer negro completo",
        ],
    )
    sp2 = [
        ParkingSpace(s.space_id, s.camera_id, clip_polygon_to_unit_square(s.polygon_normalized), res2, s.enabled, s.origin, s.notes)
        for s in raw_sp2
    ]
    z2 = [_make_zone("LANE_P2", "parking_002", ZoneType.DRIVING_LANE, "Carril P2", res2, [(0, 665), (1450, 645), (1450, 735), (0, 795)])]
    configs.append((CameraGeometryConfig("parking_002", res2, cal2, sp2, z2), "parking_002.avi", 15.0))

    # 3. parking_007.mp4 (854x480) — Multi-row outdoor lot (líneas blancas nítidas)
    res7 = (854, 480)
    cal7 = calibrate_camera(
        "parking_007", res7,
        image_points=[(30, 295), (328, 295), (388, 370), (15, 370)],
        plane_points=[(100, 150), (600, 150), (600, 350), (100, 350)],
        plane_spec=ReferencePlaneSpec(700, 500, PlaneUnit.ARBITRARY),
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        notes="Fila intermedia izquierda con líneas blancas visibles (854x480).",
    )
    divs7 = [
        ((28, 292), (10, 372)),
        ((95, 292), (82, 372)),
        ((152, 292), (158, 372)),
        ((210, 292), (235, 372)),
        ((268, 292), (310, 372)),
        ((328, 292), (388, 372)),
    ]
    sp7 = build_spaces_from_dividers(
        "parking_007", res7, divs7,
        space_ids=[f"M{i:02d}" for i in range(1, 6)],
        origins=[SpaceOrigin.OBSERVED] * 5,
        notes_list=["Cajón con líneas blancas visibles en parking_007"] * 5,
    )
    z7 = [_make_zone("LANE_MID", "parking_007", ZoneType.DRIVING_LANE, "Carril", res7, [(0, 375), (650, 375), (650, 415), (0, 415)])]
    configs.append((CameraGeometryConfig("parking_007", res7, cal7, sp7, z7), "parking_007.mp4", 15.0))

    # 4. parking_008.mp4 (960x720) — Residential Lot 2 (primer plano)
    res8 = (960, 720)
    cal8 = calibrate_camera(
        "parking_008", res8,
        image_points=[(100, 420), (450, 395), (560, 560), (150, 620)],
        plane_points=[(100, 150), (700, 150), (700, 450), (100, 450)],
        plane_spec=ReferencePlaneSpec(800, 600, PlaneUnit.ARBITRARY),
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        notes="Bahía delantera con líneas blancas visibles (960x720).",
    )
    divs8 = [
        ((88, 435), (240, 680)),
        ((175, 420), (375, 625)),
        ((265, 405), (505, 535)),
        ((360, 390), (600, 470)),
    ]
    sp8 = build_spaces_from_dividers(
        "parking_008", res8, divs8,
        space_ids=["F01", "F02", "F03"],
        origins=[SpaceOrigin.OBSERVED, SpaceOrigin.OBSERVED, SpaceOrigin.OBSERVED],
        notes_list=["Ocupado por camioneta blanca", "Ocupado por sedán plateado", "Cajón vacío observado"],
    )
    z8 = [
        _make_zone("OBS_PALM", "parking_008", ZoneType.OBSTACLE, "Isla", res8, [(500, 370), (675, 370), (685, 425), (495, 425)]),
        _make_zone("LANE_MAIN", "parking_008", ZoneType.DRIVING_LANE, "Carril", res8, [(40, 365), (500, 345), (500, 405), (40, 420)]),
    ]
    configs.append((CameraGeometryConfig("parking_008", res8, cal8, sp8, z8), "parking_008.mp4", 15.0))

    # 5. parking_009.avi (1280x960) — UFPArk (líneas blancas muy nítidas en ambos lados)
    res9 = (1280, 960)
    cal9 = calibrate_camera(
        "parking_009", res9,
        image_points=[(462, 215), (712, 222), (1005, 955), (250, 955)],
        plane_points=[(350, 100), (650, 100), (650, 780), (350, 780)],
        plane_spec=ReferencePlaneSpec(1000, 880, PlaneUnit.ARBITRARY),
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        notes="UFPArk ESTACIONAMENTO I (1280x960, líneas blancas rectas en ambos lados).",
    )
    l_divs9 = [
        ((275, 212), (462, 215)),
        ((232, 290), (440, 290)),
        ((186, 375), (416, 375)),
        ((134, 470), (390, 470)),
        ((72, 585), (358, 585)),
        ((2, 725), (318, 725)),
        ((0, 900), (266, 900)),
    ]
    r_divs9 = [
        ((712, 222), (905, 225)),
        ((734, 285), (945, 285)),
        ((762, 360), (998, 360)),
        ((796, 448), (1062, 448)),
        ((838, 552), (1140, 552)),
        ((888, 678), (1235, 678)),
        ((948, 828), (1278, 828)),
    ]
    sp9_l = build_spaces_from_dividers(
        "parking_009", res9, l_divs9,
        space_ids=[f"L{i:02d}" for i in range(1, len(l_divs9))],
        origins=[SpaceOrigin.OBSERVED] * (len(l_divs9) - 1),
        notes_list=["Costado izquierdo UFPArk"] * (len(l_divs9) - 1),
    )
    sp9_r = build_spaces_from_dividers(
        "parking_009", res9, r_divs9,
        space_ids=[f"R{i:02d}" for i in range(1, len(r_divs9))],
        origins=[SpaceOrigin.OBSERVED] * (len(r_divs9) - 1),
        notes_list=["Costado derecho UFPArk"] * (len(r_divs9) - 1),
    )
    sp9 = [
        ParkingSpace(s.space_id, s.camera_id, clip_polygon_to_unit_square(s.polygon_normalized), res9, s.enabled, s.origin, s.notes)
        for s in (sp9_l + sp9_r)
    ]
    z9 = [_make_zone("LANE_CENTER", "parking_009", ZoneType.DRIVING_LANE, "Carril central", res9, [(462, 215), (712, 222), (1005, 955), (250, 955)])]
    configs.append((CameraGeometryConfig("parking_009", res9, cal9, sp9, z9), "parking_009.avi", None))

    # 6. parking_010.mp4 (1920x1080) — Corporate timelapse (10 cajones nítidos)
    res10 = (1920, 1080)
    cal10 = calibrate_camera(
        "parking_010", res10,
        image_points=[(82, 775), (1184, 675), (1285, 804), (40, 922)],
        plane_points=[(100, 300), (1100, 300), (1100, 500), (100, 500)],
        plane_spec=ReferencePlaneSpec(1200, 650, PlaneUnit.ARBITRARY),
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        notes="Fila principal con líneas blancas sobre borde amarillo (1920x1080).",
    )
    divs10 = [
        ((82, 775), (40, 922)),
        ((182, 767), (155, 922)),
        ((285, 758), (272, 916)),
        ((390, 749), (389, 907)),
        ((497, 740), (509, 898)),
        ((610, 730), (634, 886)),
        ((724, 720), (762, 874)),
        ((837, 710), (892, 860)),
        ((952, 699), (1022, 844)),
        ((1068, 687), (1153, 825)),
        ((1184, 675), (1285, 804)),
    ]
    sp10 = build_spaces_from_dividers(
        "parking_010", res10, divs10,
        space_ids=[f"F{i:02d}" for i in range(1, 11)],
        origins=[SpaceOrigin.OBSERVED] * 10,
        notes_list=["Cajón visible en fila principal de parking_010"] * 10,
    )
    z10 = [_make_zone("AMB_CONST", "parking_010", ZoneType.AMBIGUOUS_AREA, "Obra", res10, [(100, 420), (1400, 380), (1400, 580), (100, 620)])]
    configs.append((CameraGeometryConfig("parking_010", res10, cal10, sp10, z10), "parking_010.mp4", None))

    return configs


def _write_meva_mapping_yaml() -> Path:
    path = CONFIG_DIR / "meva_multicamera_evaluation.yaml"
    payload = {
        "num_temporal_samples": 10,
        "min_visible_ratio": 0.15,
        "min_selection_score": 0.45,
        "require_valid_calibration": False,
        "dynamic_occlusion_min_overlap": 0.10,
        "use_detector_for_dynamic_occlusion": True,
        "weights": {
            "visibility": 0.30,
            "occlusion": 0.25,
            "perspective": 0.20,
            "image_quality": 0.15,
            "temporal_stability": 0.10,
        },
        "space_mappings": [
            {
                "global_space_id": f"MEVA_P2_0{i}",
                "notes": "Bahía sur Parking 2 observada por MEVA G328 (parking_001) y G424 (parking_002)",
                "camera_refs": [
                    {"camera_id": "parking_001", "local_space_id": f"P2_0{i}"},
                    {"camera_id": "parking_002", "local_space_id": f"P2_0{i}"},
                ],
            }
            for i in range(1, 5)
        ],
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


def _run_phase5_window(
    geom: CameraGeometryConfig,
    video_path: Path,
    p4_map: dict[tuple[str, str], Any],
    detector: YOLODetector,
    processor: FrameProcessor,
    occ_cfg: Any,
    max_seconds: float | None,
    frame_step: int = 5,
) -> tuple[dict[str, Any], np.ndarray | None, dict[str, Any], list[Any], dict[str, Any]]:
    cam_id = geom.camera_id
    cam_cfg = CameraConfig(cam_id, cam_id, str(video_path), SourceType.VIDEO_FILE, frame_step=frame_step)
    with OpenCVCameraSource(cam_cfg) as src:
        meta = src.get_metadata()
        fps = meta.declared_fps or 25.0
        eff_fps = compute_effective_frame_rate(fps, frame_step=frame_step)
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))
        engine = OccupancyEngine(occ_cfg, [geom], p4_map, mappings=None)

        last_img = None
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
            tracked = tracker.update(dets, processed.frame_id, ts, processed.original_resolution, cam_id)
            engine.process_timestep(
                {cam_id: CameraFrameInput(cam_id, processed.frame_id, ts, tuple(tracked), tuple(dets))},
                timestamp=ts,
                frame_id=processed.frame_id,
            )
            steps += 1
            last_img = processed.original_image
            last_tracked = tracked
            last_obs = {lid: o for (cid, lid), o in engine.get_last_camera_observations().items() if cid == cam_id}
            last_ts = ts

    final_global = engine.get_current_states()
    local_states = {sp.space_id: final_global[f"{cam_id}:{sp.space_id}"] for sp in geom.spaces}
    counts = {OccupancyStatus.FREE.value: 0, OccupancyStatus.OCCUPIED.value: 0, OccupancyStatus.UNKNOWN.value: 0}
    for st in local_states.values():
        counts[st.status.value] += 1
    summary = {
        "steps": steps,
        "window_end_s": round(last_ts, 2),
        "final_counts": counts,
        "transitions": len(engine.get_transition_history()),
    }
    return summary, last_img, local_states, last_tracked, last_obs


def main() -> None:
    t0 = time.perf_counter()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    meva_yaml = _write_meva_mapping_yaml()
    eval_cfg, meva_mappings = load_multicamera_evaluation_config(meva_yaml)
    occ_cfg = load_occupancy_config(CONFIG_DIR / "occupancy_engine.example.yaml")

    detector = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.25))
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    evaluator = MultiCameraEvaluator(eval_cfg)
    selector = CameraSelectionService(eval_cfg)

    all_geoms = _build_all_geometries()
    saved_geoms: dict[str, CameraGeometryConfig] = {}
    meva_eval_inputs: list[CameraEvaluationInput] = []
    report: dict[str, Any] = {
        "excluded_videos": {
            "parking_003.avi": "Explanada abierta sin cajones ni líneas pintadas identificables.",
            "parking_004.avi": "Rotonda y acceso vehicular sin cajones de estacionamiento.",
            "parking_011.avi": "Barrera de control de acceso (0 cajones de parqueo).",
        },
        "cameras": {},
        "meva_multicamera_selection": {},
    }

    for geom, video_name, max_s in all_geoms:
        cam_id = geom.camera_id
        yaml_path = CONFIG_DIR / f"{cam_id}_geometry.yaml"
        save_report = save_camera_geometry(geom, yaml_path, allow_warnings=True)
        loaded = load_camera_geometry(yaml_path)
        assert loaded.calibration is not None and loaded.calibration.is_valid
        saved_geoms[cam_id] = loaded

        video_path = VIDEOS_DIR / video_name
        samples, declared_fps = sample_video_frames(video_path, num_samples=eval_cfg.num_temporal_samples)
        cam_input = CameraEvaluationInput(loaded, video_name, samples, declared_fps=declared_fps)
        if cam_id in ("parking_001", "parking_002"):
            meva_eval_inputs.append(cam_input)

        # Guardar overlay de geometría sobre el frame 0
        geo_ov = render_spaces_overlay(samples[0][1], loaded.spaces, overlaps=save_report.overlaps, zones=loaded.zones)
        cv2.imwrite(str(AUDIT_DIR / f"{cam_id}_geometry_overlay.png"), geo_ov)

        # Fase 4 individual
        p4_list = evaluator.evaluate_camera(cam_input)
        p4_map = {(ev.camera_id, ev.local_space_id): ev for ev in p4_list}

        # Fase 5 (ventana temporal real)
        p5_sum, last_img, local_states, last_tracked, last_obs = _run_phase5_window(
            loaded, video_path, p4_map, detector, processor, occ_cfg, max_seconds=max_s
        )
        if last_img is not None:
            occ_ov = render_camera_occupancy_overlay(
                last_img, loaded.spaces, local_states,
                tracked_vehicles=last_tracked, camera_observations=last_obs,
                zones=loaded.zones, timestamp=p5_sum["window_end_s"],
            )
            cv2.imwrite(str(AUDIT_DIR / f"{cam_id}_occupancy_overlay.png"), occ_ov)

        scores = [ev.overall_score for ev in p4_list]
        report["cameras"][cam_id] = {
            "source": video_name,
            "resolution": list(loaded.reference_resolution),
            "spaces_count": len(loaded.spaces),
            "overlaps": len(save_report.overlaps),
            "phase4_score_mean": round(sum(scores) / len(scores), 3),
            "phase5": p5_sum,
        }
        print(
            f"[{cam_id}] spaces={len(loaded.spaces):2d} | overlaps={len(save_report.overlaps)} | "
            f"p4_mean={sum(scores)/len(scores):.2f} | "
            f"p5={p5_sum['final_counts']} ({p5_sum['steps']} pasos, t={p5_sum['window_end_s']}s)"
        )

    # Selección multicámara REAL entre parking_001 y parking_002 (MEVA_P2_01..04)
    grouped_meva = evaluator.evaluate_all(meva_eval_inputs, mappings=meva_mappings)
    selections_meva = selector.select_all(grouped_meva, mappings=meva_mappings)
    cards = []
    for gid in sorted(selections_meva.keys()):
        sel = selections_meva[gid]
        report["meva_multicamera_selection"][gid] = {
            "selected_camera": sel.selected_camera_id,
            "selected_score": round(sel.selected_score, 3) if sel.selected_score is not None else None,
            "margin_over_second": round(sel.margin_over_second, 3) if sel.margin_over_second is not None else None,
            "confidence": sel.selection_confidence.value,
            "reasons": list(sel.reasons),
        }
        cards.append(render_space_comparison_card(gid, grouped_meva[gid], sel))
        print(
            f"  [MEVA {gid}] ganadora={sel.selected_camera_id} "
            f"(score={sel.selected_score:.2f}, margen={sel.margin_over_second:.2f}, conf={sel.selection_confidence.value})"
        )

    if cards:
        sep = np.full((12, cards[0].shape[1], 3), (18, 20, 24), dtype=np.uint8)
        stacked = cards[0]
        for c in cards[1:]:
            stacked = np.vstack((stacked, sep, c))
        cv2.imwrite(str(AUDIT_DIR / "meva_multicamera_comparison.png"), stacked)

    report["total_wall_s"] = round(time.perf_counter() - t0, 2)
    out_json = AUDIT_DIR / "extended_cameras_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reporte guardado en: {out_json} ({report['total_wall_s']}s)")


if __name__ == "__main__":
    main()
