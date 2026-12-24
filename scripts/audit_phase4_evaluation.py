"""Auditoría real de evaluación por espacio y selección (Fase 4).

Evalúa con muestreo temporal real (10 fotogramas por video) los 25 espacios
de parking_005.avi y los 11 espacios de parking_006.mp4 utilizando YOLO solo
como evidencia auxiliar para oclusiones dinámicas.

IMPORTANTE: parking_005 y parking_006 son dos parqueaderos físicos distintos;
NO se fusionan ni comparan como si compartieran espacios físicos.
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
from app.geometry.geometry_manager import load_camera_geometry
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.visualization.evaluation_viewer import (
    render_camera_evaluation_overlay,
    render_selection_map,
    render_space_comparison_card,
)

AUDIT_DIR = PROJECT_ROOT / "outputs" / "phase4_audit"
CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"


def _serialize_eval(ev: Any) -> dict[str, Any]:
    return {
        "camera_id": ev.camera_id,
        "local_space_id": ev.local_space_id,
        "global_space_id": ev.global_space_id,
        "source_name": ev.source_name,
        "quality_level": ev.quality_level.value,
        "overall_score": round(ev.overall_score, 4),
        "scores": {
            "visibility": round(ev.visibility_score, 4),
            "occlusion": round(ev.occlusion_score, 4),
            "perspective": round(ev.perspective_score, 4),
            "image_quality": round(ev.image_quality_score, 4),
            "temporal_stability": round(ev.temporal_stability_score, 4),
        },
        "visibility": {
            "fov_visible_ratio": round(ev.visibility.fov_visible_ratio, 4),
            "effective_visible_ratio_static": round(ev.visibility.effective_visible_ratio_static, 4),
            "effective_visible_ratio_mean": round(ev.visibility.effective_visible_ratio_mean, 4),
            "clipped_at_border": ev.visibility.clipped_at_border,
            "border_contact_ratio": round(ev.visibility.border_contact_ratio, 4),
            "space_origin": ev.visibility.space_origin.value,
            "calibration_valid": ev.visibility.calibration_valid,
            "calibration_error_px": (
                round(ev.visibility.calibration_error_px, 2)
                if ev.visibility.calibration_error_px is not None
                else None
            ),
        },
        "occlusion": {
            "static_occluded_ratio": round(ev.occlusion.static_occluded_ratio, 4),
            "static_occluders": list(ev.occlusion.static_occluders),
            "dynamic_occluded_ratio_mean": round(ev.occlusion.dynamic_occluded_ratio_mean, 4),
            "dynamic_occluded_ratio_max": round(ev.occlusion.dynamic_occluded_ratio_max, 4),
            "dynamic_occlusion_frequency": round(ev.occlusion.dynamic_occlusion_frequency, 4),
            "ambiguous_overlap_ratio_mean": round(ev.occlusion.ambiguous_overlap_ratio_mean, 4),
            "ambiguous_overlap_frequency": round(ev.occlusion.ambiguous_overlap_frequency, 4),
            "samples_evaluated": ev.occlusion.samples_evaluated,
        },
        "perspective": {
            "pixel_area": round(ev.perspective.pixel_area, 1),
            "min_side_px": round(ev.perspective.min_side_px, 1),
            "foreshortening_ratio": round(ev.perspective.foreshortening_ratio, 4),
            "relative_depth": round(ev.perspective.relative_depth, 4),
        },
        "image_quality": {
            "sharpness_laplacian": round(ev.image_quality.sharpness_laplacian, 2),
            "mean_brightness": round(ev.image_quality.mean_brightness, 2),
            "contrast_std": round(ev.image_quality.contrast_std, 2),
            "overexposed_ratio": round(ev.image_quality.overexposed_ratio, 4),
            "underexposed_ratio": round(ev.image_quality.underexposed_ratio, 4),
            "noise_estimate": round(ev.image_quality.noise_estimate, 2),
        },
        "temporal": {
            "sample_count": ev.temporal.sample_count,
            "frame_indices": list(ev.temporal.frame_indices),
            "sharpness_cv": round(ev.temporal.sharpness_cv, 4),
            "brightness_std": round(ev.temporal.brightness_std, 2),
            "occlusion_std": round(ev.temporal.occlusion_std, 4),
            "quality_consistency_score": round(ev.temporal.quality_consistency_score, 4),
        },
        "reasons": list(ev.reasons),
        "limitations": list(ev.limitations),
    }


def _stack_cards(card_a: np.ndarray, card_b: np.ndarray) -> np.ndarray:
    sep = np.full((14, max(card_a.shape[1], card_b.shape[1]), 3), (18, 20, 24), dtype=np.uint8)
    return np.vstack((card_a, sep, card_b))


def main() -> None:
    t_total_start = time.perf_counter()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    eval_cfg, mappings = load_multicamera_evaluation_config(
        CONFIG_DIR / "multicamera_evaluation.example.yaml"
    )
    evaluator = MultiCameraEvaluator(eval_cfg)
    selector = CameraSelectionService(eval_cfg)

    detector = YOLODetector(
        DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.25)
    )
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))

    targets = [
        ("parking_005", "videos parking/videos parking/parking_005.avi", ("B05", "A04")),
        ("parking_006", "videos parking/videos parking/parking_006.mp4", ("R01", "R08")),
    ]

    report: dict[str, Any] = {
        "note": (
            "Evaluación real sobre parking_005.avi (25 espacios) y parking_006.mp4 (11 espacios). "
            "Ambos videos corresponden a parqueaderos físicos distintos (1 cámara por espacio). "
            "Los escenarios multicámara compartidos se validan en pruebas automatizadas controladas. "
            "Los pesos son hipótesis iniciales configurables vía YAML."
        ),
        "config": {
            "num_temporal_samples": eval_cfg.num_temporal_samples,
            "min_visible_ratio": eval_cfg.min_visible_ratio,
            "min_selection_score": eval_cfg.min_selection_score,
            "weights": asdict(eval_cfg.weights),
        },
        "cameras": {},
        "timings_ms": {},
    }

    from app.common.enums import SourceType
    from app.common.models.frame import RawFrame

    for cam_id, video_rel, (card_id_a, card_id_b) in targets:
        geom = load_camera_geometry(CONFIG_DIR / f"{cam_id}_geometry.yaml")
        assert geom.calibration is not None

        t0 = time.perf_counter()
        samples, declared_fps = sample_video_frames(
            PROJECT_ROOT / video_rel, num_samples=eval_cfg.num_temporal_samples
        )
        t_sample_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        dets_by_frame = {}
        for f_idx, frame_bgr in samples:
            raw = RawFrame(
                camera_id=cam_id,
                source_name=video_rel,
                source_type=SourceType.VIDEO_FILE,
                frame_id=f_idx,
                timestamp=float(f_idx) / (declared_fps or 30.0),
                image=frame_bgr,
                resolution=(frame_bgr.shape[1], frame_bgr.shape[0]),
                capture_ms=0.0,
            )
            processed = processor.process(raw)
            dets_by_frame[f_idx] = detector.detect(processed)
        t_det_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        cam_input = CameraEvaluationInput(
            geometry=geom,
            source_name=video_rel,
            sampled_frames=samples,
            declared_fps=declared_fps,
            detections_by_frame=dets_by_frame,
        )
        grouped = evaluator.evaluate_all([cam_input], mappings=mappings)
        selections = selector.select_all(grouped, mappings=mappings)
        t_eval_ms = (time.perf_counter() - t2) * 1000.0

        evals_list = [evs[0] for evs in grouped.values()]
        sel_by_local = {
            sel.selected_local_space_id or gid.split(":")[-1]: sel
            for gid, sel in selections.items()
        }

        # Renderizar visualizaciones de auditoría.
        ov_img = render_camera_evaluation_overlay(
            samples[0][1], geom.spaces, evals_list, zones=geom.zones
        )
        sel_map_img = render_selection_map(
            geom.calibration, geom.spaces, sel_by_local, zones=geom.zones
        )

        gid_a = f"{cam_id}:{card_id_a}"
        gid_b = f"{cam_id}:{card_id_b}"
        card_a = render_space_comparison_card(gid_a, grouped[gid_a], selections[gid_a])
        card_b = render_space_comparison_card(gid_b, grouped[gid_b], selections[gid_b])
        cards_sheet = _stack_cards(card_a, card_b)

        cv2.imwrite(str(AUDIT_DIR / f"{cam_id}_camera_evaluation.png"), ov_img)
        cv2.imwrite(str(AUDIT_DIR / f"{cam_id}_selection_map.png"), sel_map_img)
        cv2.imwrite(str(AUDIT_DIR / f"{cam_id}_comparison_{card_id_a}_vs_{card_id_b}.png"), cards_sheet)

        level_counts: dict[str, int] = {}
        for ev in evals_list:
            k = ev.quality_level.value
            level_counts[k] = level_counts.get(k, 0) + 1
        scores = [ev.overall_score for ev in evals_list]

        gen_q = evals_list[0].camera_general_quality if evals_list else None
        report["cameras"][cam_id] = {
            "source": video_rel,
            "spaces_evaluated": len(evals_list),
            "level_counts": level_counts,
            "score_min": round(min(scores), 4),
            "score_mean": round(sum(scores) / len(scores), 4),
            "score_max": round(max(scores), 4),
            "reliable_selections": sum(1 for s in selections.values() if s.has_reliable_camera),
            "abstained_selections": sum(1 for s in selections.values() if not s.has_reliable_camera),
            "camera_general_quality": asdict(gen_q) if gen_q is not None else None,
            "evaluations": [_serialize_eval(ev) for ev in evals_list],
        }
        report["timings_ms"][cam_id] = {
            "sample_frames_ms": round(t_sample_ms, 1),
            "aux_yolo_inference_ms": round(t_det_ms, 1),
            "evaluation_and_selection_ms": round(t_eval_ms, 1),
        }
        print(
            f"[{cam_id}] spaces={len(evals_list)} | levels={level_counts} | "
            f"score(min/mean/max)={min(scores):.2f}/{sum(scores)/len(scores):.2f}/{max(scores):.2f} | "
            f"reliable={report['cameras'][cam_id]['reliable_selections']} | "
            f"abstained={report['cameras'][cam_id]['abstained_selections']} | "
            f"eval_ms={t_eval_ms:.1f}ms | det_ms={t_det_ms:.1f}ms"
        )

    report["timings_ms"]["total_ms"] = round((time.perf_counter() - t_total_start) * 1000.0, 1)
    out_json = AUDIT_DIR / "phase4_audit_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reporte guardado en: {out_json}")


if __name__ == "__main__":
    main()
