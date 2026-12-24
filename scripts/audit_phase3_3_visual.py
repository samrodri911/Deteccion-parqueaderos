"""Auditoría visual y validación geométrica final — Subfase 3.3.

Conserva intactas las Fases 1 y 2 (sin modificar YOLO, ByteTrack ni umbrales)
y preserva outputs/phase3_eval/, outputs/phase3_1_audit/ y outputs/phase3_2_audit/.
Guarda todos los resultados nuevos en outputs/phase3_3_audit/.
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
from app.geometry.parking_space import GroundZone, ParkingSpace, SpaceOrigin, ZoneType
from app.geometry.space_grid import build_spaces_from_dividers
from app.geometry.spatial_analyzer import (
    analyze_vehicle_relations,
    clip_polygon_to_unit_square,
)
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig
from app.visualization.geometry_viewer import (
    render_schematic_top_down_view,
    render_side_by_side_comparison,
    render_spaces_overlay,
)

PREV_AUDIT_DIR = PROJECT_ROOT / "outputs" / "phase3_2_audit"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "phase3_3_audit"
CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"


def _plane_dividers_to_spaces(
    camera_id: str,
    res: tuple[int, int],
    mapper: CoordinateMapper,
    xs_front_back: list[tuple[float, float]],
    y_front: float,
    y_back: float,
    prefix: str,
    origins: list[SpaceOrigin],
    notes: list[str],
    clip_to_fov: bool = False,
    start_index: int = 1,
) -> list[ParkingSpace]:
    """Convierte divisores medidos en el plano rectificado a ParkingSpace normalizados."""
    div_plane = [((xf, y_front), (xb, y_back)) for xf, xb in xs_front_back]
    flat_plane = [pt for seg in div_plane for pt in seg]
    flat_px = mapper.plane_to_image(flat_plane, res)
    div_px = [(flat_px[2 * i], flat_px[2 * i + 1]) for i in range(len(div_plane))]
    ids = [f"{prefix}{start_index + i:02d}" for i in range(len(div_px) - 1)]
    raw_spaces = build_spaces_from_dividers(
        camera_id=camera_id,
        reference_resolution=res,
        divider_segments_px=div_px,
        space_ids=ids,
        origins=origins,
        notes_list=notes,
    )
    if not clip_to_fov:
        return raw_spaces
    clipped: list[ParkingSpace] = []
    for sp in raw_spaces:
        clipped_poly = clip_polygon_to_unit_square(sp.polygon_normalized)
        clipped.append(
            ParkingSpace(
                space_id=sp.space_id,
                camera_id=sp.camera_id,
                polygon_normalized=clipped_poly,
                reference_resolution=sp.reference_resolution,
                enabled=sp.enabled,
                origin=sp.origin,
                notes=sp.notes,
            )
        )
    return clipped


def _plane_poly_to_norm_zone(
    zone_id: str,
    camera_id: str,
    zone_type: ZoneType,
    label: str,
    plane_pts: list[tuple[float, float]],
    mapper: CoordinateMapper,
    res: tuple[int, int],
) -> GroundZone:
    px_pts = mapper.plane_to_image(plane_pts, res)
    norm_pts = clip_polygon_to_unit_square(pixels_to_normalized(px_pts, res))
    return GroundZone(
        zone_id=zone_id,
        camera_id=camera_id,
        zone_type=zone_type,
        polygon_normalized=norm_pts,
        reference_resolution=res,
        label=label,
    )


def _build_parking_005_geometry() -> tuple[CameraGeometryConfig, dict[str, Any]]:
    """Conserva cobertura de 25 espacios corrigiendo recorte geométrico de B08/C06*/D01..D02."""
    cam_id = "parking_005"
    res = (1920, 1080)

    u0_top, u0_bot = (237.9, 342.8), (372.2, 408.5)
    u4_top, u4_bot = (825.6, 290.9), (1001.9, 346.4)

    temp_spec = ReferencePlaneSpec(output_width=1160, output_height=1100, unit=PlaneUnit.ARBITRARY)
    temp_cal = calibrate_camera(
        camera_id=cam_id,
        reference_resolution=res,
        image_points=[u0_top, u4_top, u4_bot, u0_bot],
        plane_points=list(destination_quad_with_margin(400.0, 180.0, 200.0, 60.0)),
        plane_spec=temp_spec,
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
    )
    temp_mapper = CoordinateMapper(temp_cal)

    plane_spec = ReferencePlaneSpec(
        output_width=1140,
        output_height=1090,
        unit=PlaneUnit.ARBITRARY,
        origin="top_left",
        pixels_per_unit=1.0,
    )
    c_p1 = temp_mapper.plane_to_image([(101.0, 59.0)], res)[0]
    c_p2 = temp_mapper.plane_to_image([(798.0, 59.0)], res)[0]
    c_p3 = temp_mapper.plane_to_image([(813.0, 592.0)], res)[0]
    c_p4 = temp_mapper.plane_to_image([(101.0, 592.0)], res)[0]

    val_plane_ref = [
        (300.0, 59.0),
        (599.0, 59.0),
        (303.0, 592.0),
        (506.0, 592.0),
        (203.0, 740.0),
        (207.0, 975.0),
    ]
    val_img_ref = temp_mapper.plane_to_image(val_plane_ref, res)
    val_plane_target = [
        (300.0, 59.0),
        (600.0, 59.0),
        (300.0, 592.0),
        (500.0, 592.0),
        (200.0, 740.0),
        (200.0, 975.0),
    ]

    cal_multi = calibrate_camera(
        camera_id=cam_id,
        reference_resolution=res,
        image_points=[c_p1, c_p2, c_p3, c_p4],
        plane_points=[(100.0, 59.0), (800.0, 59.0), (800.0, 592.0), (100.0, 592.0)],
        plane_spec=plane_spec,
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        validation_image_points=val_img_ref,
        validation_plane_points=val_plane_target,
        warn_reprojection_error_px=8.0,
        notes=(
            "Calibración multi-fila (Fila A y espina B/C, unidades ARBITRARIAS). "
            "Subfase 3.3: recorte geométrico exacto con Shapely contra [0, 1]^2 "
            "para preservar rectas las líneas divisorias en B08, C06* y D01..D02."
        ),
    )

    spaces: list[ParkingSpace] = []

    a_xs = [101.0, 200.0, 300.0, 399.0, 498.0, 599.0, 698.0, 798.0, 893.0, 995.0]
    spaces.extend(
        _plane_dividers_to_spaces(
            cam_id, res, temp_mapper,
            [(x, x) for x in a_xs],
            y_front=238.0, y_back=59.0,
            prefix="A",
            origins=[SpaceOrigin.OBSERVED] * (len(a_xs) - 1),
            notes=["Líneas blancas superiores visibles"] * (len(a_xs) - 1),
        )
    )

    b_xs = [101.0, 202.0, 303.0, 405.0, 506.0, 611.0, 711.0, 813.0, 909.0]
    b_origins = [SpaceOrigin.OBSERVED] * (len(b_xs) - 1)
    b_notes = ["Bahía central cara norte (visible)"] * (len(b_xs) - 1)
    b_origins[3] = SpaceOrigin.RECONSTRUCTED
    b_origins[4] = SpaceOrigin.RECONSTRUCTED
    b_notes[3] = "Esquina SE junto a base del poste de luz (registrada como obstáculo)"
    b_notes[4] = "Esquina SO junto a base del poste de luz (registrada como obstáculo)"
    b_notes[7] = "Recortado geométricamente contra el borde derecho del FOV preservando la arista divisoria"
    spaces.extend(
        _plane_dividers_to_spaces(
            cam_id, res, temp_mapper,
            [(x, x) for x in b_xs],
            y_front=592.0, y_back=418.0,
            prefix="B",
            origins=b_origins,
            notes=b_notes,
            clip_to_fov=True,
        )
    )

    c_xs = [101.0, 203.0, 303.0, 407.0, 509.0, 611.0, 715.0]
    c_origins = [
        SpaceOrigin.OBSERVED,
        SpaceOrigin.RECONSTRUCTED,
        SpaceOrigin.OBSERVED,
        SpaceOrigin.OBSERVED,
        SpaceOrigin.OBSERVED,
        SpaceOrigin.RECONSTRUCTED,
    ]
    c_notes = [
        "Líneas visibles en asfalto",
        "Ocupado por hatchback blanco #3; esquina superior oculta bajo carrocería",
        "Líneas visibles en asfalto",
        "Líneas visibles en asfalto",
        "Líneas visibles en asfalto",
        "Ocupado por sedán gris #2; recortado geométricamente en borde derecho del FOV",
    ]
    spaces.extend(
        _plane_dividers_to_spaces(
            cam_id, res, temp_mapper,
            [(x, x) for x in c_xs],
            y_front=760.0, y_back=592.0,
            prefix="C",
            origins=c_origins,
            notes=c_notes,
            clip_to_fov=True,
        )
    )

    d_xs = [101.0, 207.0, 316.0]
    d_origins = [SpaceOrigin.OBSERVED, SpaceOrigin.RECONSTRUCTED]
    d_notes = [
        "Cajón inferior izquierdo visible",
        "Ocupado por sedán plateado #1; recortado geométricamente en borde inferior del FOV",
    ]
    spaces.extend(
        _plane_dividers_to_spaces(
            cam_id, res, temp_mapper,
            [(x, x) for x in d_xs],
            y_front=1065.0, y_back=940.0,
            prefix="D",
            origins=d_origins,
            notes=d_notes,
            clip_to_fov=True,
        )
    )

    zones = [
        _plane_poly_to_norm_zone(
            "LANE_NORTH", cam_id, ZoneType.DRIVING_LANE, "Carril norte",
            [(80.0, 248.0), (960.0, 248.0), (960.0, 408.0), (80.0, 408.0)],
            temp_mapper, res,
        ),
        _plane_poly_to_norm_zone(
            "LANE_SOUTH", cam_id, ZoneType.DRIVING_LANE, "Carril sur",
            [(80.0, 770.0), (650.0, 770.0), (500.0, 930.0), (80.0, 930.0)],
            temp_mapper, res,
        ),
        _plane_poly_to_norm_zone(
            "OBS_POLE", cam_id, ZoneType.OBSTACLE, "Poste",
            [(508.0, 560.0), (552.0, 560.0), (552.0, 602.0), (508.0, 602.0)],
            temp_mapper, res,
        ),
        _plane_poly_to_norm_zone(
            "CURB_EAST_ISLAND", cam_id, ZoneType.SIDEWALK_CURB, "Jardinera",
            [(908.0, 435.0), (985.0, 435.0), (985.0, 575.0), (908.0, 575.0)],
            temp_mapper, res,
        ),
    ]

    info = {
        "row_counts": {"A": 9, "B": 8, "C": 6, "D": 2},
        "note": "Recorte geométrico exacto en B08/C06*/D01..D02 sin inclinar aristas divisorias.",
    }
    return CameraGeometryConfig(cam_id, res, cal_multi, spaces, zones), info


def _build_parking_006_geometry() -> tuple[CameraGeometryConfig, dict[str, Any]]:
    """Corrige profundidad, cajón vacío frontal R01 y margen superior para R08* (1214x640)."""
    cam_id = "parking_006"
    res = (1214, 640)

    l0_curb, l0_road = (92.4, 534.5), (334.7, 486.6)
    l1_curb, l1_road = (71.8, 388.6), (254.6, 359.3)
    l2_curb, l2_road = (60.6, 309.3), (212.7, 292.9)

    # Desplazamiento +120 u en Y respecto a Subfase 3.2 para que R08* y zonas
    # queden completamente dentro del canvas con margen superior limpio.
    y_shift = 120.0
    plane_spec = ReferencePlaneSpec(
        output_width=1220,
        output_height=880,
        unit=PlaneUnit.ARBITRARY,
        origin="top_left",
        pixels_per_unit=1.0,
    )
    cal = calibrate_camera(
        camera_id=cam_id,
        reference_resolution=res,
        image_points=[l2_curb, l2_road, l0_road, l0_curb],
        plane_points=list(destination_quad_with_margin(220.0, 260.0, 80.0, 220.0 + y_shift)),
        plane_spec=plane_spec,
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        validation_image_points=[l1_curb, l1_road],
        validation_plane_points=[(80.0, 350.0 + y_shift), (300.0, 350.0 + y_shift)],
        notes=(
            "Calibración sobre el plano del asfalto izquierdo (l2..l0) en unidades "
            "ARBITRARIAS. Canvas ampliado 1220x880 (margin_y=340) para alojar R01..R08 "
            "sin recortes. Limitación: pendiente/comba transversal de la calle produce "
            "error de validación independiente ~7 px en l1."
        ),
    )
    mapper = CoordinateMapper(cal)

    spaces: list[ParkingSpace] = []

    # Costado IZQUIERDO (borde interior en x=104 para no invadir el andén).
    left_ys = [108.0 + y_shift, 220.0 + y_shift, 350.0 + y_shift, 480.0 + y_shift]
    left_div_plane = [((104.0, y), (300.0, y)) for y in left_ys]
    left_flat_px = mapper.plane_to_image([pt for seg in left_div_plane for pt in seg], res)
    left_div_px = [(left_flat_px[2 * i], left_flat_px[2 * i + 1]) for i in range(len(left_div_plane))]
    spaces.extend(
        build_spaces_from_dividers(
            cam_id, res, left_div_px,
            space_ids=["L01", "L02", "L03"],
            origins=[SpaceOrigin.RECONSTRUCTED, SpaceOrigin.OBSERVED, SpaceOrigin.OBSERVED],
            notes_list=[
                "Extremo superior próximo a la copa del árbol; borde ajustado al asfalto",
                "Cajón vacío visible entre l2 y l1; borde ajustado al asfalto (sin invadir andén)",
                "Cajón vacío visible entre l1 y l0; borde ajustado al asfalto (sin invadir andén)",
            ],
        )
    )

    # Costado DERECHO (8 cajones diagonales R01..R08 sobre 9 líneas blancas reales).
    # Pendiente paralela medida en el plano rectificado: dy/dx = -0.233.
    # Profundidad extendida a x_curb = 1080 (hasta el bordillo del asfalto, sin invadir acera).
    # Incluye el cajón vacío de primer plano R01 (entre y@660=565+120 y y@660=655+120).
    slope = -0.233
    x_road = 640.0
    x_curb = 1080.0
    y_at_660_base = [38.0, 100.0, 165.0, 233.0, 310.0, 390.0, 475.0, 565.0, 655.0]
    right_lines_plane = [
        (
            (x_road, (y0 + y_shift) + slope * (x_road - 660.0)),
            (x_curb, (y0 + y_shift) + slope * (x_curb - 660.0)),
        )
        for y0 in y_at_660_base
    ]
    r_flat_px = mapper.plane_to_image([pt for seg in right_lines_plane for pt in seg], res)
    r_div_px = [
        (r_flat_px[2 * i], r_flat_px[2 * i + 1])
        for i in range(len(right_lines_plane))
    ]
    r_ids = ["R08", "R07", "R06", "R05", "R04", "R03", "R02", "R01"]
    r_origins = [
        SpaceOrigin.RECONSTRUCTED,  # R08 SUV blanca #3
        SpaceOrigin.OBSERVED,       # R07 vacío visible antes de #3
        SpaceOrigin.RECONSTRUCTED,  # R06 parcialmente ocluido tras #5
        SpaceOrigin.RECONSTRUCTED,  # R05 auto oscuro #5
        SpaceOrigin.RECONSTRUCTED,  # R04 minivan oscura #2
        SpaceOrigin.RECONSTRUCTED,  # R03 sedán azul #1
        SpaceOrigin.OBSERVED,       # R02 Mustang negro #4 (ambas líneas visibles)
        SpaceOrigin.OBSERVED,       # R01 cajón vacío real en primer plano derecho
    ]
    r_notes = [
        "Ocupado por SUV blanca #3; borde derecho reconstruido por paralelismo",
        "Cajón derecho vacío observado entre SUV #3 y fila ocupada",
        "Cajón parcialmente ocluido por carrocería de vehículos vecinos en f0",
        "Ocupado por auto oscuro #5; borde derecho reconstruido por paralelismo",
        "Ocupado por minivan oscura #2; borde derecho reconstruido por paralelismo",
        "Ocupado por sedán azul #1; borde derecho reconstruido por paralelismo",
        "Cajón derecho con ambas líneas blancas visibles (ocupado por Mustang #4)",
        "Cajón vacío observado en primer plano derecho (entre Mustang #4 y auto parcial)",
    ]
    raw_right = build_spaces_from_dividers(
        cam_id, res, r_div_px,
        space_ids=r_ids,
        origins=r_origins,
        notes_list=r_notes,
    )
    for sp in raw_right:
        spaces.append(
            ParkingSpace(
                space_id=sp.space_id,
                camera_id=sp.camera_id,
                polygon_normalized=clip_polygon_to_unit_square(sp.polygon_normalized),
                reference_resolution=sp.reference_resolution,
                enabled=sp.enabled,
                origin=sp.origin,
                notes=sp.notes,
            )
        )

    zones = [
        _plane_poly_to_norm_zone(
            "LANE_CENTER", cam_id, ZoneType.DRIVING_LANE, "Carril central",
            [(305.0, 20.0 + y_shift), (595.0, 20.0 + y_shift), (595.0, 620.0 + y_shift), (305.0, 620.0 + y_shift)],
            mapper, res,
        ),
        _plane_poly_to_norm_zone(
            "AMB_LEFT_FAR", cam_id, ZoneType.AMBIGUOUS_AREA, "Fondo izq (ambiguo)",
            [(104.0, 20.0 + y_shift), (300.0, 20.0 + y_shift), (300.0, 105.0 + y_shift), (104.0, 105.0 + y_shift)],
            mapper, res,
        ),
        _plane_poly_to_norm_zone(
            "AMB_RIGHT_FG", cam_id, ZoneType.AMBIGUOUS_AREA, "Borde inf. der",
            [(760.0, 645.0 + y_shift), (1120.0, 560.0 + y_shift), (1160.0, 680.0 + y_shift), (790.0, 720.0 + y_shift)],
            mapper, res,
        ),
    ]

    info = {
        "row_counts": {"L": 3, "R": 8},
        "note": (
            "R01 vacío en primer plano derecho, R02..R08 alineados con dy/dx=-0.233 "
            "hasta x_curb=1080. Canvas 1220x880 con margin_y=340 para evitar recortes en R08*."
        ),
    }
    return CameraGeometryConfig(cam_id, res, cal, spaces, zones), info


def _build_before_after(
    prev_cam_img: Path,
    prev_sch_img: Path,
    cur_cam_img: np.ndarray,
    cur_sch_img: np.ndarray,
    out_path: Path,
) -> None:
    if not (prev_cam_img.is_file() and prev_sch_img.is_file()):
        return
    p_cam = cv2.imread(str(prev_cam_img))
    p_sch = cv2.imread(str(prev_sch_img))
    row_before = render_side_by_side_comparison(p_cam, p_sch)
    row_after = render_side_by_side_comparison(cur_cam_img, cur_sch_img)
    target_w = max(row_before.shape[1], row_after.shape[1])

    def _fit(img: np.ndarray, label: str, col: tuple[int, int, int]) -> np.ndarray:
        h, w = img.shape[:2]
        if w != target_w:
            scale = target_w / float(w)
            img = cv2.resize(img, (target_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        bar = np.full((38, target_w, 3), (22, 24, 28), dtype=np.uint8)
        cv2.putText(bar, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)
        return np.vstack((bar, img))

    sheet = np.vstack((
        _fit(row_before, "ANTES (Subfase 3.2 - recorte R07*, texto doble, sin contacto est.)", (80, 140, 255)),
        _fit(row_after, "DESPUES (Subfase 3.3 - R01..R08 completos, recorte Shapely, contacto est.)", (80, 255, 120)),
    ))
    cv2.imwrite(str(out_path), sheet)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    detector = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.25))
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    report_all: dict[str, Any] = {
        "note": (
            "Subfase 3.3: validación geométrica final con estimaciones de contacto "
            "con el suelo (estimated_ground_contact_points), registro de no proyectables, "
            "recorte geométrico Shapely y esquema sin recortes. Fases 1 y 2 intactas."
        ),
        "cameras": [],
    }

    configs = [
        (_build_parking_005_geometry(), "videos parking/videos parking/parking_005.avi"),
        (_build_parking_006_geometry(), "videos parking/videos parking/parking_006.mp4"),
    ]

    for (geom_cfg, extra_info), video_path in configs:
        cam_id = geom_cfg.camera_id
        cam_out = AUDIT_DIR / cam_id
        cam_out.mkdir(parents=True, exist_ok=True)

        assert geom_cfg.calibration is not None
        yaml_path = CONFIG_DIR / f"{cam_id}_geometry.yaml"
        save_report = save_camera_geometry(geom_cfg, yaml_path, allow_warnings=True)
        save_camera_geometry(geom_cfg, cam_out / f"{cam_id}_geometry.yaml", allow_warnings=True)
        loaded = load_camera_geometry(yaml_path)
        assert loaded.calibration is not None and loaded.calibration.is_valid

        with OpenCVCameraSource(CameraConfig(cam_id, cam_id, video_path, SourceType.VIDEO_FILE)) as src:
            meta = src.get_metadata()
            raw_frame = src.read_frame()
            assert raw_frame is not None
            processed = processor.process(raw_frame)

        mapper = CoordinateMapper(loaded.calibration)
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=compute_effective_frame_rate(meta.declared_fps)))

        raw_dets = detector.detect(processed)
        tracked = tracker.update(raw_dets, processed.frame_id, processed.timestamp, processed.original_resolution, cam_id)
        batch = mapper.project_vehicles(tracked)

        # Generar las 6 imágenes de auditoría obligatorias por video.
        img_01 = render_spaces_overlay(
            processed.original_image, loaded.spaces,
            projected_vehicles=batch.projected, raw_detections=raw_dets,
            overlaps=save_report.overlaps, zones=loaded.zones,
            show_contact_points=False,
        )
        img_02 = render_spaces_overlay(
            processed.original_image, loaded.spaces,
            projected_vehicles=batch.projected, raw_detections=raw_dets,
            overlaps=save_report.overlaps, zones=loaded.zones,
            show_contact_points=True,
        )
        img_03 = render_schematic_top_down_view(
            loaded.calibration, loaded.spaces, zones=loaded.zones,
        )
        img_04 = render_schematic_top_down_view(
            loaded.calibration, loaded.spaces,
            projected_vehicles=batch.projected,
            unprojectable_vehicles=batch.unprojectable,
            zones=loaded.zones,
            show_estimated_contacts=True,
        )
        img_05 = render_side_by_side_comparison(img_02, img_04)

        cv2.imwrite(str(cam_out / "01_camera_spaces_and_vehicles.png"), img_01)
        cv2.imwrite(str(cam_out / "02_camera_vehicle_ground_references.png"), img_02)
        cv2.imwrite(str(cam_out / "03_schematic_spaces.png"), img_03)
        cv2.imwrite(str(cam_out / "04_schematic_vehicles.png"), img_04)
        cv2.imwrite(str(cam_out / "05_side_by_side_camera_vs_schematic.png"), img_05)

        _build_before_after(
            PREV_AUDIT_DIR / cam_id / "02_vehicle_detections_vs_tracks.png",
            PREV_AUDIT_DIR / cam_id / "04_top_down_schematic_vehicles.png",
            img_02,
            img_04,
            cam_out / f"06_before_vs_after_{cam_id}.png",
        )

        # Reporte cuantitativo de relaciones geométricas (sin clasificar ocupación).
        veh_report = []
        for pv in batch.projected:
            rels = analyze_vehicle_relations(pv, loaded.spaces, mapper=mapper)
            inside = [r.space_id for r in rels if r.point_inside]
            ratios = {
                r.space_id: round(r.contact_points_inside_ratio, 3)
                for r in rels
                if r.contact_points_inside_ratio is not None and r.contact_points_inside_ratio > 0.0
            }
            veh_report.append({
                "track_id": pv.track_id,
                "class_name": pv.class_name,
                "confidence": round(pv.confidence, 3),
                "plane_position": [round(v, 1) for v in pv.plane_position],
                "estimated_contact_centroid_plane": (
                    [round(v, 1) for v in pv.estimated_contact_centroid_plane]
                    if pv.estimated_contact_centroid_plane is not None
                    else None
                ),
                "contact_projection_ratio": round(pv.contact_projection_ratio, 3),
                "within_plane_bounds": pv.within_plane_bounds,
                "candidate_spaces_inside": inside,
                "contact_ratios_by_space": ratios,
            })

        obs_n = sum(1 for s in loaded.spaces if s.origin == SpaceOrigin.OBSERVED)
        rec_n = sum(1 for s in loaded.spaces if s.origin == SpaceOrigin.RECONSTRUCTED)
        cal = loaded.calibration
        entry = {
            "camera_id": cam_id,
            "spaces_total": len(loaded.spaces),
            "spaces_observed": obs_n,
            "spaces_reconstructed": rec_n,
            "zones_count": len(loaded.zones),
            "overlaps": len(save_report.overlaps),
            "shared_edges_count": len(save_report.shared_edges),
            "validation_error_image_mean_px": cal.validation_error_image_mean,
            "validation_error_image_max_px": cal.validation_error_image_max,
            "yolo_detections": len(raw_dets),
            "bytetrack_tracks": len(tracked),
            "projected_vehicles": veh_report,
            "unprojectable_vehicles": [
                {
                    "track_id": u.track_id,
                    "class_name": u.class_name,
                    "confidence": round(u.confidence, 3),
                    "reason": u.reason,
                }
                for u in batch.unprojectable
            ],
            "extra": extra_info,
        }
        report_all["cameras"].append(entry)
        print(
            f"[{cam_id}] spaces={len(loaded.spaces)} (obs={obs_n}, rec={rec_n}) | "
            f"zones={len(loaded.zones)} | overlaps={len(save_report.overlaps)} | "
            f"val_img_mean={cal.validation_error_image_mean:.2f}px | "
            f"val_img_max={cal.validation_error_image_max:.2f}px | "
            f"proj={len(batch.projected)} | unproj={len(batch.unprojectable)} | "
            f"inside={[v['candidate_spaces_inside'] for v in veh_report]} | "
            f"contact_ratios={[v['contact_ratios_by_space'] for v in veh_report]}"
        )

    out_json = AUDIT_DIR / "phase3_3_audit_report.json"
    out_json.write_text(json.dumps(report_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reporte guardado en: {out_json}")


if __name__ == "__main__":
    main()
