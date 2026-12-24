"""Demostración reproducible de la Fase 3 sobre dos videos reales con perspectivas distintas.

No modifica ni mueve los videos originales. Guarda configuraciones YAML, imágenes
de superposición, vistas superiores y reporte JSON en outputs/phase3_eval/.
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper, pixels_to_normalized
from app.calibration.perspective_transform import PerspectiveTransformer
from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import CoordinateSystem, PlaneUnit, SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    load_camera_geometry,
    save_camera_geometry,
)
from app.geometry.parking_space import ParkingSpace
from app.geometry.spatial_analyzer import analyze_vehicle_relations, validate_spaces
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig
from app.visualization.geometry_viewer import render_spaces_overlay, render_top_down_view

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase3_eval"

# Dos perspectivas reales distintas (calibración en unidades ARBITRARIAS: sin escala métrica real).
DEMOS = (
    {
        "camera_id": "parking_006",
        "video": "videos parking/videos parking/parking_006.mp4",
        "plane_size": (900, 500),
        # Puntos sobre el plano del suelo (orden TL, TR, BR, BL)
        "image_points_norm": ((0.12, 0.42), (0.88, 0.42), (0.98, 0.92), (0.02, 0.92)),
        "spaces_norm": {
            "S01": ((0.12, 0.48), (0.30, 0.48), (0.26, 0.80), (0.06, 0.80)),
            "S02": ((0.30, 0.48), (0.50, 0.48), (0.49, 0.80), (0.26, 0.80)),  # borde compartido con S01
            "S03": ((0.46, 0.48), (0.68, 0.48), (0.70, 0.80), (0.45, 0.80)),  # superposición intencional con S02
            "S04": ((0.70, 0.48), (0.90, 0.48), (0.94, 0.80), (0.72, 0.80)),
        },
    },
    {
        "camera_id": "parking_005",
        "video": "videos parking/videos parking/parking_005.avi",
        "plane_size": (960, 540),
        "image_points_norm": ((0.18, 0.35), (0.84, 0.35), (0.96, 0.94), (0.04, 0.94)),
        "spaces_norm": {
            "A01": ((0.20, 0.42), (0.36, 0.42), (0.34, 0.72), (0.14, 0.72)),
            "A02": ((0.36, 0.42), (0.52, 0.42), (0.52, 0.72), (0.34, 0.72)),  # borde compartido con A01
            "A03": ((0.54, 0.42), (0.72, 0.42), (0.76, 0.72), (0.55, 0.72)),
        },
    },
)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    detector = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.25))
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    summary: dict[str, object] = {
        "note": (
            "Calibraciones de demostración en unidades ARBITRARIAS (sin referencias físicas medidas). "
            "No representan distancias en metros."
        ),
        "demos": [],
    }

    for spec_cfg in DEMOS:
        cam_id = spec_cfg["camera_id"]
        video_path = spec_cfg["video"]
        plane_w, plane_h = spec_cfg["plane_size"]

        cam_cfg = CameraConfig(
            camera_id=cam_id,
            name=cam_id,
            source=video_path,
            source_type=SourceType.VIDEO_FILE,
        )
        with OpenCVCameraSource(cam_cfg) as source:
            meta = source.get_metadata()
            raw_frame = source.read_frame()
            assert raw_frame is not None
            res = raw_frame.resolution
            processed = processor.process(raw_frame)

        # 1. Calibrar cámara sobre el plano del suelo (unidades arbitrarias)
        plane_spec = ReferencePlaneSpec(output_width=plane_w, output_height=plane_h, unit=PlaneUnit.ARBITRARY)
        calibration = calibrate_camera(
            camera_id=cam_id,
            reference_resolution=res,
            image_points=spec_cfg["image_points_norm"],
            plane_points=default_destination_quad(plane_w, plane_h),
            plane_spec=plane_spec,
            input_coordinate_system=CoordinateSystem.IMAGE_NORMALIZED,
            notes="Demo Fase 3 en unidades arbitrarias sobre plano del suelo.",
        )

        # 2. Definir espacios y guardar/recargar YAML
        spaces = [
            ParkingSpace(
                space_id=sp_id,
                camera_id=cam_id,
                polygon_normalized=poly,
                reference_resolution=res,
            )
            for sp_id, poly in spec_cfg["spaces_norm"].items()
        ]
        yaml_path = OUTPUT_DIR / f"{cam_id}_geometry.yaml"
        save_report = save_camera_geometry(
            CameraGeometryConfig(cam_id, res, calibration, spaces),
            yaml_path,
            allow_warnings=True,
        )
        loaded = load_camera_geometry(yaml_path)
        assert loaded.calibration is not None and loaded.calibration.is_valid

        # 3. Detectar + seguir un fotograma (Fase 2) y proyectar bottom_center (Fase 3)
        mapper = CoordinateMapper(loaded.calibration)
        transformer = PerspectiveTransformer(loaded.calibration)
        eff_fps = compute_effective_frame_rate(meta.declared_fps)
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))

        dets = detector.detect(processed)
        tracked = tracker.update(dets, processed.frame_id, processed.timestamp, processed.original_resolution, cam_id)
        projected = [mapper.transform_vehicle(tv) for tv in tracked]

        relations_out = []
        for pv in projected:
            rels = analyze_vehicle_relations(pv, loaded.spaces, mapper=mapper)
            inside = [r.space_id for r in rels if r.point_inside]
            relations_out.append(
                {
                    "track_id": pv.track_id,
                    "class_name": pv.class_name,
                    "bottom_center_px": [round(v, 1) for v in pv.original_bottom_center],
                    "plane_position_arbitrary": [round(v, 1) for v in pv.plane_position],
                    "within_plane_bounds": pv.within_plane_bounds,
                    "candidate_spaces_inside": inside,
                }
            )

        # 4. Generar visualizaciones y guardarlas en outputs/phase3_eval/
        overlay = render_spaces_overlay(
            processed.original_image,
            loaded.spaces,
            projected_vehicles=projected,
            overlaps=save_report.overlaps,
        )
        warped = transformer.warp_image(processed.original_image)
        top_down = render_top_down_view(warped, loaded.calibration, loaded.spaces, projected_vehicles=projected)

        overlay_path = OUTPUT_DIR / f"{cam_id}_overlay.png"
        top_down_path = OUTPUT_DIR / f"{cam_id}_top_down.png"
        cv2.imwrite(str(overlay_path), overlay)
        cv2.imwrite(str(top_down_path), top_down)

        demo_entry = {
            "camera_id": cam_id,
            "video": video_path,
            "resolution": list(res),
            "yaml": str(yaml_path.relative_to(PROJECT_ROOT)),
            "overlay_image": str(overlay_path.relative_to(PROJECT_ROOT)),
            "top_down_image": str(top_down_path.relative_to(PROJECT_ROOT)),
            "calibration": {
                "unit": loaded.calibration.plane_spec.unit.value,
                "condition_number": loaded.calibration.condition_number,
                "reprojection_error_image_max_px": loaded.calibration.reprojection_error_image_max,
                "reprojection_error_plane_max": loaded.calibration.reprojection_error_plane_max,
            },
            "validation": {
                "is_valid": save_report.is_valid,
                "shared_edges": [list(p) for p in save_report.shared_edges],
                "shared_vertices": [list(p) for p in save_report.shared_vertices],
                "overlaps": [
                    {
                        "space_id_a": ov.space_id_a,
                        "space_id_b": ov.space_id_b,
                        "intersection_area_norm": round(ov.intersection_area, 6),
                        "overlap_pct_a": round(ov.overlap_pct_a, 2),
                        "overlap_pct_b": round(ov.overlap_pct_b, 2),
                    }
                    for ov in save_report.overlaps
                ],
            },
            "vehicles_detected": len(dets),
            "vehicles_tracked": len(tracked),
            "projected_vehicles": relations_out,
        }
        summary["demos"].append(demo_entry)
        print(
            f"[{cam_id}] res={res} | cond={loaded.calibration.condition_number:.2e} | "
            f"reproj_img_max={loaded.calibration.reprojection_error_image_max:.4f}px | "
            f"shared_edges={demo_entry['validation']['shared_edges']} | "
            f"overlaps={len(save_report.overlaps)} | dets={len(dets)} | tracked={len(tracked)}"
        )

    report_path = OUTPUT_DIR / "phase3_demo_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reporte guardado en: {report_path}")


if __name__ == "__main__":
    main()
