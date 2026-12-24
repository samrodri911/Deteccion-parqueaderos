"""Auditoría visual y validación geométrica de la Subfase 3.1 sobre videos reales.

Prioriza la geometría real medida sobre las líneas blancas del pavimento:
    - Reserva puntos físicos reales independientes (no usados para estimar H)
      como puntos de validación fuera de muestra.
    - Mantiene las configuraciones reales libres de superposiciones artificiales
      y separa la prueba sintética de superposición en su propia carpeta.
    - Genera las 7 vistas diagnósticas por video + comparativa ANTES vs DESPUÉS.
"""

import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.calibration.calibration_models import (
    ReferencePlaneSpec,
    destination_quad_with_margin,
)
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
from app.visualization.geometry_viewer import (
    render_calibration_points,
    render_side_by_side_comparison,
    render_spaces_overlay,
    render_top_down_view,
)

BEFORE_DIR = PROJECT_ROOT / "outputs" / "phase3_eval"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "phase3_1_audit"
CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"


def _build_parking_005_spec() -> dict[str, Any]:
    """parking_005.avi (1920x1080): 4 plazas contiguas superiores + 2 inferiores vacías.

    Puntos medidos sobre las intersecciones reales de las líneas blancas del asfalto:
        - P1..P4: bloque rectangular de 4 cajones regulares (u0 a u4, borde de
          bordillo `curb` a extremos exteriores pintados).
        - V1..V6: 6 intersecciones reales intermedias (u1, u2, u3) NO usadas para
          estimar la homografía.
    """
    # Bloque de 4 cajones superiores de ancho 120u cada uno (total 480u) y largo 220u
    # en unidades ARBITRARIAS (sin escala métrica física medida).
    # Ubicado dentro de un canvas de 1200x800 con márgenes para mostrar las filas
    # inferiores y los vehículos detectados sin recorte.
    inner_w, inner_h = 400.0, 180.0
    mx, my = 200.0, 60.0
    out_w, out_h = 1100, 760

    # Esquinas reales medidas (px) intersectando cada línea divisoria u0..u4 con
    # la recta del bordillo (`curb`) y la recta paralela exterior (`bot_line`).
    u0_top, u0_bot = (237.9, 342.8), (372.2, 408.5)
    u1_top, u1_bot = (395.9, 328.8), (539.3, 392.0)
    u2_top, u2_bot = (543.1, 315.8), (700.4, 376.1)
    u3_top, u3_bot = (686.5, 303.2), (851.0, 361.3)
    u4_top, u4_bot = (825.6, 290.9), (1001.9, 346.4)

    cal_img_px = [u0_top, u4_top, u4_bot, u0_bot]
    cal_plane = list(destination_quad_with_margin(inner_w, inner_h, mx, my))

    # Puntos de validación INDEPENDIENTES (no usados para estimar H):
    val_img_px = [u1_top, u2_top, u3_top, u1_bot, u2_bot, u3_bot]
    val_plane = [
        (mx + inner_w * 0.25, my),
        (mx + inner_w * 0.50, my),
        (mx + inner_w * 0.75, my),
        (mx + inner_w * 0.25, my + inner_h),
        (mx + inner_w * 0.50, my + inner_h),
        (mx + inner_w * 0.75, my + inner_h),
    ]

    # Cajones individuales reales (4 en fila superior con bordes compartidos exactos
    # + 2 en primer plano izquierdo vacíos entre b0-b1 y b1-b2).
    # No se fuerzan cajones ocultos ni se invade el poste de iluminación.
    spaces_px = {
        "A01": [u0_top, u1_top, u1_bot, u0_bot],
        "A02": [u1_top, u2_top, u2_bot, u1_bot],
        "A03": [u2_top, u3_top, u3_bot, u2_bot],
        "A04": [u3_top, u4_top, u4_bot, u3_bot],
    }

    return {
        "camera_id": "parking_005",
        "video": "videos parking/videos parking/parking_005.avi",
        "resolution": (1920, 1080),
        "plane_spec": ReferencePlaneSpec(
            output_width=out_w,
            output_height=out_h,
            unit=PlaneUnit.ARBITRARY,
            origin="top_left",
            pixels_per_unit=1.0,
        ),
        "cal_img_px": cal_img_px,
        "cal_plane": cal_plane,
        "val_img_px": val_img_px,
        "val_plane": val_plane,
        "spaces_px": spaces_px,
        "notes": (
            "Calibración sobre 4 cajones contiguos planos de la fila superior (u0..u4) "
            "en unidades ARBITRARIAS (sin escala métrica física). "
            "Validada independientemente con las 6 intersecciones intermedias (u1, u2, u3)."
        ),
    }


def _build_parking_006_spec() -> dict[str, Any]:
    """parking_006.mp4 (1214x640): cajones callejeros en ángulo medidos sobre asfalto.

    Se evitan completamente las aceras elevadas de ladrillo.
    Se calibran 2 cajones vacíos contiguos de la fila izquierda (l2 a l0) con
    l1 como validación independiente real (2 puntos fuera de muestra).
    Solo se delimitan los cajones cuyas líneas pintadas en asfalto son visibles
    con fiabilidad (L01, L02 a la izquierda; R01 a la derecha entre r0 y r4).
    """
    inner_w, inner_h = 220.0, 260.0
    mx, my = 80.0, 220.0
    out_w, out_h = 1040, 700

    # Líneas blancas medidas sobre la calzada izquierda (intersección con borde de
    # acera y borde exterior del carril).
    l0_curb, l0_road = (92.4, 534.5), (334.7, 486.6)
    l1_curb, l1_road = (71.8, 388.6), (254.6, 359.3)
    l2_curb, l2_road = (60.6, 309.3), (212.7, 292.9)

    # Cajón vacío derecho completo visible entre r0 y r4:
    r0_curb, r0_road = (893.1, 353.7), (778.5, 521.1)
    r4_curb, r4_road = (1068.4, 398.0), (1059.7, 501.3)

    cal_img_px = [l2_curb, l2_road, l0_road, l0_curb]
    cal_plane = list(destination_quad_with_margin(inner_w, inner_h, mx, my))

    # Punto medio real de la fila izquierda (l1) como validación independiente:
    val_img_px = [l1_curb, l1_road]
    val_plane = [
        (mx, my + inner_h * 0.5),
        (mx + inner_w, my + inner_h * 0.5),
    ]

    spaces_px = {
        "L01": [l2_curb, l2_road, l1_road, l1_curb],
        "L02": [l1_curb, l1_road, l0_road, l0_curb],
        # R01 es el único cajón derecho con ambas líneas pintadas completas en el asfalto.
        "R01": [r0_road, r0_curb, r4_curb, r4_road],
    }

    return {
        "camera_id": "parking_006",
        "video": "videos parking/videos parking/parking_006.mp4",
        "resolution": (1214, 640),
        "plane_spec": ReferencePlaneSpec(
            output_width=out_w,
            output_height=out_h,
            unit=PlaneUnit.ARBITRARY,
            origin="top_left",
            pixels_per_unit=1.0,
        ),
        "cal_img_px": cal_img_px,
        "cal_plane": cal_plane,
        "val_img_px": val_img_px,
        "val_plane": val_plane,
        "spaces_px": spaces_px,
        "notes": (
            "Calibración sobre el plano del asfalto usando 2 cajones vacíos contiguos "
            "de la fila izquierda (l2..l0) en unidades ARBITRARIAS (sin aceras elevadas). "
            "Validación independiente con las 2 referencias de l1. "
            "Limitación: los cajones derechos r1..r3 tienen líneas parcialmente ocluidas por "
            "vehículos estacionados, por lo que no se fuerzan polígonos incompletos."
        ),
    }


def _generate_synthetic_overlap_test(raw_image_6: np.ndarray, res_6: tuple[int, int]) -> dict[str, Any]:
    """Guarda el caso sintético de superposición en carpeta independiente (no mezcla con reales)."""
    out_dir = AUDIT_DIR / "synthetic_overlap_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    spaces = [
        ParkingSpace("SYN_01", "synthetic_cam", ((0.20, 0.50), (0.38, 0.50), (0.38, 0.78), (0.20, 0.78)), res_6),
        ParkingSpace("SYN_02", "synthetic_cam", ((0.34, 0.50), (0.52, 0.50), (0.52, 0.78), (0.34, 0.78)), res_6),
    ]
    yaml_path = out_dir / "overlap_test_geometry.yaml"
    report = save_camera_geometry(
        CameraGeometryConfig("synthetic_cam", res_6, None, spaces),
        yaml_path,
        allow_warnings=True,
    )
    img = render_spaces_overlay(raw_image_6, spaces, overlaps=report.overlaps)
    img_path = out_dir / "overlap_test_overlay.png"
    cv2.imwrite(str(img_path), img)
    return {
        "yaml": str(yaml_path.relative_to(PROJECT_ROOT)),
        "image": str(img_path.relative_to(PROJECT_ROOT)),
        "overlaps": [
            {
                "space_id_a": ov.space_id_a,
                "space_id_b": ov.space_id_b,
                "overlap_pct_a": round(ov.overlap_pct_a, 2),
                "overlap_pct_b": round(ov.overlap_pct_b, 2),
            }
            for ov in report.overlaps
        ],
    }


def _build_before_after_sheet(
    before_overlay_path: Path,
    before_top_path: Path,
    after_overlay: np.ndarray,
    after_top: np.ndarray,
    out_path: Path,
) -> None:
    if not (before_overlay_path.is_file() and before_top_path.is_file()):
        return
    b_ov = cv2.imread(str(before_overlay_path))
    b_td = cv2.imread(str(before_top_path))
    row_before = render_side_by_side_comparison(b_ov, b_td)
    row_after = render_side_by_side_comparison(after_overlay, after_top)

    # Igualar ancho de ambas filas.
    target_w = max(row_before.shape[1], row_after.shape[1])

    def _fit_w(img: np.ndarray, title: str, color: tuple[int, int, int]) -> np.ndarray:
        h, w = img.shape[:2]
        if w != target_w:
            scale = target_w / float(w)
            img = cv2.resize(img, (target_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        bar = np.zeros((38, target_w, 3), dtype=np.uint8)
        cv2.putText(bar, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        return np.vstack((bar, img))

    sheet = np.vstack((
        _fit_w(row_before, "ANTES (Fase 3 inicial - outputs/phase3_eval)", (80, 120, 255)),
        _fit_w(row_after, "DESPUES (Subfase 3.1 - geometria real + validacion independiente)", (80, 255, 120)),
    ))
    cv2.imwrite(str(out_path), sheet)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    detector = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.25))
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    report_data: dict[str, Any] = {
        "note": (
            "Auditoría visual Subfase 3.1. Calibraciones en unidades ARBITRARIAS "
            "(sin escala métrica real). Puntos de validación son independientes."
        ),
        "cameras": [],
    }

    raw_for_syn = None
    res_for_syn = None

    for spec in (_build_parking_005_spec(), _build_parking_006_spec()):
        cam_id = spec["camera_id"]
        cam_out = AUDIT_DIR / cam_id
        cam_out.mkdir(parents=True, exist_ok=True)

        cam_cfg = CameraConfig(cam_id, cam_id, spec["video"], SourceType.VIDEO_FILE)
        with OpenCVCameraSource(cam_cfg) as source:
            meta = source.get_metadata()
            raw_frame = source.read_frame()
            assert raw_frame is not None
            res = raw_frame.resolution
            processed = processor.process(raw_frame)

        if cam_id == "parking_006":
            raw_for_syn = processed.original_image
            res_for_syn = res

        calibration = calibrate_camera(
            camera_id=cam_id,
            reference_resolution=res,
            image_points=spec["cal_img_px"],
            plane_points=spec["cal_plane"],
            plane_spec=spec["plane_spec"],
            input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
            notes=spec["notes"],
            validation_image_points=spec["val_img_px"],
            validation_plane_points=spec["val_plane"],
        )

        spaces = [
            ParkingSpace(
                space_id=sp_id,
                camera_id=cam_id,
                polygon_normalized=tuple(pixels_to_normalized(pts, res)),
                reference_resolution=res,
            )
            for sp_id, pts in spec["spaces_px"].items()
        ]

        yaml_path = CONFIG_DIR / f"{cam_id}_geometry.yaml"
        save_report = save_camera_geometry(
            CameraGeometryConfig(cam_id, res, calibration, spaces),
            yaml_path,
            allow_warnings=True,
        )
        # Guardar también copia en outputs/phase3_1_audit/
        save_camera_geometry(
            CameraGeometryConfig(cam_id, res, calibration, spaces),
            cam_out / f"{cam_id}_geometry.yaml",
            allow_warnings=True,
        )

        loaded = load_camera_geometry(yaml_path)
        assert loaded.calibration is not None and loaded.calibration.is_valid

        mapper = CoordinateMapper(loaded.calibration)
        transformer = PerspectiveTransformer(loaded.calibration)
        eff_fps = compute_effective_frame_rate(meta.declared_fps)
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))

        dets = detector.detect(processed)
        tracked = tracker.update(dets, processed.frame_id, processed.timestamp, processed.original_resolution, cam_id)
        projected = []
        skipped_horizon = 0
        for tv in tracked:
            pv = mapper.try_transform_vehicle(tv)
            if pv is None:
                skipped_horizon += 1
            else:
                projected.append(pv)

        # Generar las 7 imágenes diagnósticas obligatorias.
        img_01 = processed.original_image
        img_02 = render_calibration_points(img_01, loaded.calibration)
        img_03 = render_spaces_overlay(img_01, loaded.spaces, projected_vehicles=projected, overlaps=save_report.overlaps)
        img_04 = transformer.warp_image(img_01)
        img_05 = render_top_down_view(img_04, loaded.calibration, loaded.spaces, projected_vehicles=None)
        img_06 = render_top_down_view(img_04, loaded.calibration, loaded.spaces, projected_vehicles=projected)
        img_07 = render_side_by_side_comparison(img_03, img_06)

        cv2.imwrite(str(cam_out / "01_original.png"), img_01)
        cv2.imwrite(str(cam_out / "02_calibration_and_validation_points.png"), img_02)
        cv2.imwrite(str(cam_out / "03_real_parking_polygons.png"), img_03)
        cv2.imwrite(str(cam_out / "04_top_down_warped_clean.png"), img_04)
        cv2.imwrite(str(cam_out / "05_top_down_projected_polygons.png"), img_05)
        cv2.imwrite(str(cam_out / "06_top_down_vehicles_bottom_center.png"), img_06)
        cv2.imwrite(str(cam_out / "07_side_by_side_comparison.png"), img_07)

        # Comparativa antes vs después
        _build_before_after_sheet(
            BEFORE_DIR / f"{cam_id}_overlay.png",
            BEFORE_DIR / f"{cam_id}_top_down.png",
            img_03,
            img_06,
            AUDIT_DIR / f"before_vs_after_{cam_id}.png",
        )

        # Relaciones geométricas
        veh_info = []
        for pv in projected:
            rels = analyze_vehicle_relations(pv, loaded.spaces, mapper=mapper)
            inside = [r.space_id for r in rels if r.point_inside]
            veh_info.append({
                "track_id": pv.track_id,
                "class_name": pv.class_name,
                "bottom_center_px": [round(v, 1) for v in pv.original_bottom_center],
                "plane_position": [round(v, 1) for v in pv.plane_position],
                "within_plane_bounds": pv.within_plane_bounds,
                "candidate_spaces_inside": inside,
            })

        cal = loaded.calibration
        entry = {
            "camera_id": cam_id,
            "resolution": list(res),
            "yaml": str(yaml_path.relative_to(PROJECT_ROOT)),
            "calibration": {
                "unit": cal.plane_spec.unit.value,
                "output_size": [cal.plane_spec.output_width, cal.plane_spec.output_height],
                "condition_number": cal.condition_number,
                "reprojection_error_image_max_px": cal.reprojection_error_image_max,
                "validation_points_count": len(cal.validation_image_points_normalized),
                "validation_error_image_mean_px": cal.validation_error_image_mean,
                "validation_error_image_max_px": cal.validation_error_image_max,
                "validation_error_plane_mean": cal.validation_error_plane_mean,
                "validation_error_plane_max": cal.validation_error_plane_max,
                "warnings": list(cal.warnings),
            },
            "spaces_count": len(loaded.spaces),
            "shared_edges": [list(p) for p in save_report.shared_edges],
            "overlaps": len(save_report.overlaps),
            "vehicles_detected": len(dets),
            "vehicles_tracked": len(tracked),
            "vehicles_skipped_horizon": skipped_horizon,
            "projected_vehicles": veh_info,
        }
        report_data["cameras"].append(entry)
        print(
            f"[{cam_id}] spaces={len(loaded.spaces)} | shared_edges={entry['shared_edges']} | "
            f"overlaps={len(save_report.overlaps)} | cond={cal.condition_number:.2e} | "
            f"val_img_mean={cal.validation_error_image_mean:.2f}px | "
            f"val_img_max={cal.validation_error_image_max:.2f}px | "
            f"dets={len(dets)} | tracked={len(tracked)} | horizon_skip={skipped_horizon}"
        )

    assert raw_for_syn is not None and res_for_syn is not None
    report_data["synthetic_overlap_test"] = _generate_synthetic_overlap_test(raw_for_syn, res_for_syn)

    report_path = AUDIT_DIR / "phase3_1_audit_report.json"
    report_path.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reporte guardado en: {report_path}")


if __name__ == "__main__":
    main()
