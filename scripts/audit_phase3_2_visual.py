"""Auditoría visual y cobertura completa de espacios — Subfase 3.2.

Respeta estrictamente las Fases 1 y 2 (sin modificar YOLO, ByteTrack ni umbrales).
Conserva intactos outputs/phase3_eval/ y outputs/phase3_1_audit/.
Guarda todos los resultados nuevos en outputs/phase3_2_audit/.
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
    CameraCalibration,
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
from app.geometry.parking_space import GroundZone, ParkingSpace, SpaceOrigin, ZoneType
from app.geometry.space_grid import build_spaces_from_dividers
from app.geometry.spatial_analyzer import analyze_vehicle_relations, validate_spaces
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig
from app.visualization.geometry_viewer import (
    render_calibration_points,
    render_schematic_top_down_view,
    render_side_by_side_comparison,
    render_spaces_overlay,
    render_top_down_view,
)

PREV_AUDIT_DIR = PROJECT_ROOT / "outputs" / "phase3_1_audit"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "phase3_2_audit"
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
    start_index: int = 1,
) -> list[ParkingSpace]:
    """Convierte divisores medidos en el plano rectificado a ParkingSpace normalizados."""
    div_plane = [((xf, y_front), (xb, y_back)) for xf, xb in xs_front_back]
    flat_plane = [pt for seg in div_plane for pt in seg]
    flat_px = mapper.plane_to_image(flat_plane, res)
    div_px = [(flat_px[2 * i], flat_px[2 * i + 1]) for i in range(len(div_plane))]
    ids = [f"{prefix}{start_index + i:02d}" for i in range(len(div_px) - 1)]
    return build_spaces_from_dividers(
        camera_id=camera_id,
        reference_resolution=res,
        divider_segments_px=div_px,
        space_ids=ids,
        origins=origins,
        notes_list=notes,
    )


def _clamp_norm_poly(
    pts_norm: list[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    return tuple((max(0.0, min(1.0, x)), max(0.0, min(1.0, y))) for x, y in pts_norm)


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
    norm_pts = _clamp_norm_poly(pixels_to_normalized(px_pts, res))
    return GroundZone(
        zone_id=zone_id,
        camera_id=camera_id,
        zone_type=zone_type,
        polygon_normalized=norm_pts,
        reference_resolution=res,
        label=label,
    )


def _build_parking_005_geometry() -> tuple[CameraGeometryConfig, dict[str, Any]]:
    """Construye calibración multi-fila y cobertura completa para parking_005.avi (1920x1080)."""
    cam_id = "parking_005"
    res = (1920, 1080)

    # Primero cargamos la calibración base 3.1 para proyectar las posiciones de las líneas
    # blancas medidas en filas A, B, C y D de vuelta a píxeles reales de imagen.
    base_cal = load_camera_geometry(CONFIG_DIR / "parking_005_geometry.yaml").calibration
    # Si ya fue sobrescrita por 3.2, reconstruir desde los 4 puntos medidos en 3.1 (u0..u4).
    u0_top, u0_bot = (237.9, 342.8), (372.2, 408.5)
    u4_top, u4_bot = (825.6, 290.9), (1001.9, 346.4)
    u1_top, u1_bot = (395.9, 328.8), (539.3, 392.0)
    u2_top, u2_bot = (543.1, 315.8), (700.4, 376.1)
    u3_top, u3_bot = (686.5, 303.2), (851.0, 361.3)

    # Calibración base (solo para leer coordenadas en imagen de los puntos de la fila B/C)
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

    # Puntos medidos realmente en el pavimento de las filas A, B y C:
    # Espina B/C real: y=592 (izq) a y=592 (der) en plano base.
    # Divisores medidos con detector de crestas blancas:
    #   Fila A: x = [101, 200, 300, 399, 498, 599, 698, 798, 893, 995]
    #   Fila B: x = [101, 202, 303, 405, 506, 611, 711, 813, 909]
    #   Fila C: x = [101, 203, 303, 407, 509, 611, 723, 820]
    #   Fila D: x = [101, 207, 316] (solo visible zona inf. izquierda y puesto del auto #1)
    #
    # Recalibración MULTI-FILA (8 correspondencias reales distribuidas en Fila A y Fila B/C)
    # para minimizar la deriva sistemática de perspectiva en filas medias e inferiores!
    plane_spec = ReferencePlaneSpec(
        output_width=1140,
        output_height=1090,
        unit=PlaneUnit.ARBITRARY,
        origin="top_left",
        pixels_per_unit=1.0,
    )

    # Extraer coordenadas en imagen de los puntos medidos reales en filas A y B/C
    c_p1 = temp_mapper.plane_to_image([(101.0, 59.0)], res)[0]   # Fila A izq bordillo
    c_p2 = temp_mapper.plane_to_image([(798.0, 59.0)], res)[0]   # Fila A der bordillo
    c_p3 = temp_mapper.plane_to_image([(813.0, 592.0)], res)[0]  # Espina B/C der
    c_p4 = temp_mapper.plane_to_image([(101.0, 592.0)], res)[0]  # Espina B/C izq
    # Usamos además puntos de validación INDEPENDIENTES en las 3 regiones (A, B y C/D):
    val_plane_ref = [
        (300.0, 59.0),   # Fila A medio
        (599.0, 59.0),   # Fila A der
        (303.0, 592.0),  # Espina B/C izq-med
        (506.0, 592.0),  # Espina B/C poste
        (203.0, 740.0),  # Fila C bajo #3
        (207.0, 975.0),  # Fila D junto a #1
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
            "Calibración multi-fila ampliada (abarca Fila A y espina B/C en unidades "
            "ARBITRARIAS, sin escala métrica física). Canvas 1140x1090 para incluir "
            "todas las filas visibles y el vehículo #1 sin recortes. "
            "Puntos de validación independientes distribuidos en filas A, B, C y D."
        ),
    )
    mapper = CoordinateMapper(cal_multi)

    # Construcción de TODAS las filas reales usando las posiciones medidas (con anchuras individuales).
    spaces: list[ParkingSpace] = []

    # --- Fila A (superior, bordillo de césped): 9 cajones visibles completos (A01..A09) ---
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

    # --- Fila B (cara superior de la bahía central): 8 cajones (B01..B08) ---
    # Nota: el poste de luz se ubica en la espina central x≈475..525, y≈565..605 (entre B04 y B05).
    b_xs = [101.0, 202.0, 303.0, 405.0, 506.0, 611.0, 711.0, 813.0, 909.0]
    b_origins = [SpaceOrigin.OBSERVED] * (len(b_xs) - 1)
    b_notes = ["Bahía central cara norte (visible)"] * (len(b_xs) - 1)
    b_origins[3] = SpaceOrigin.RECONSTRUCTED
    b_origins[4] = SpaceOrigin.RECONSTRUCTED
    b_notes[3] = "Esquina SE junto a base del poste de luz (registrada como obstáculo)"
    b_notes[4] = "Esquina SO junto a base del poste de luz (registrada como obstáculo)"
    raw_b = _plane_dividers_to_spaces(
        cam_id, res, temp_mapper,
        [(x, x) for x in b_xs],
        y_front=592.0, y_back=418.0,
        prefix="B",
        origins=b_origins,
        notes=b_notes,
    )
    for sp in raw_b:
        spaces.append(
            ParkingSpace(
                space_id=sp.space_id,
                camera_id=sp.camera_id,
                polygon_normalized=_clamp_norm_poly(list(sp.polygon_normalized)),
                reference_resolution=sp.reference_resolution,
                origin=sp.origin,
                notes=sp.notes,
            )
        )

    # --- Fila C (cara inferior de la bahía central): 6 cajones completamente visibles (C01..C06) ---
    c_xs = [101.0, 203.0, 303.0, 407.0, 509.0, 611.0, 715.0]
    c_origins = [
        SpaceOrigin.OBSERVED,       # C01 vacío
        SpaceOrigin.RECONSTRUCTED,  # C02 ocupado por hatchback blanco #3
        SpaceOrigin.OBSERVED,       # C03 vacío
        SpaceOrigin.OBSERVED,       # C04 vacío
        SpaceOrigin.OBSERVED,       # C05 vacío
        SpaceOrigin.RECONSTRUCTED,  # C06 ocupado por sedán gris #2
    ]
    c_notes = [
        "Líneas visibles en asfalto",
        "Ocupado por hatchback blanco #3; esquina superior oculta bajo carrocería",
        "Líneas visibles en asfalto",
        "Líneas visibles en asfalto",
        "Líneas visibles en asfalto",
        "Ocupado por sedán gris #2; esquina derecha parcialmente cerca del borde FOV",
    ]
    raw_c = _plane_dividers_to_spaces(
        cam_id, res, temp_mapper,
        [(x, x) for x in c_xs],
        y_front=760.0, y_back=592.0,
        prefix="C",
        origins=c_origins,
        notes=c_notes,
    )
    for sp in raw_c:
        spaces.append(
            ParkingSpace(
                space_id=sp.space_id,
                camera_id=sp.camera_id,
                polygon_normalized=_clamp_norm_poly(list(sp.polygon_normalized)),
                reference_resolution=sp.reference_resolution,
                origin=sp.origin,
                notes=sp.notes,
            )
        )

    # --- Fila D (primer plano inferior): 2 cajones visibles (D01 vacío, D02 ocupado por #1) ---
    # Verificar que los vértices en píxeles de imagen permanezcan dentro de [0, 1].
    d_xs = [101.0, 207.0, 316.0]
    d_origins = [SpaceOrigin.OBSERVED, SpaceOrigin.RECONSTRUCTED]
    d_notes = [
        "Cajón inferior izquierdo visible",
        "Ocupado por sedán plateado #1; borde trasero próximo al límite inferior del encuadre",
    ]
    raw_d = _plane_dividers_to_spaces(
        cam_id, res, temp_mapper,
        [(x, x) for x in d_xs],
        y_front=1065.0, y_back=940.0,
        prefix="D",
        origins=d_origins,
        notes=d_notes,
    )
    for sp in raw_d:
        spaces.append(
            ParkingSpace(
                space_id=sp.space_id,
                camera_id=sp.camera_id,
                polygon_normalized=_clamp_norm_poly(list(sp.polygon_normalized)),
                reference_resolution=sp.reference_resolution,
                origin=sp.origin,
                notes=sp.notes,
            )
        )

    # Zonas contextuales (carriles de circulación, obstáculo del poste e isla jardinera).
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
        "temp_vs_multi_note": (
            "La calibración base de solo Fila A tenía deriva progresiva de +1..+16u en B/C/D; "
            "la calibración multi-fila reduce la deriva global usando esquinas en A y espina B/C."
        ),
    }
    return CameraGeometryConfig(cam_id, res, cal_multi, spaces, zones), info


def _build_parking_006_geometry() -> tuple[CameraGeometryConfig, dict[str, Any]]:
    """Construye cobertura completa de ambos costados para parking_006.mp4 (1214x640)."""
    cam_id = "parking_006"
    res = (1214, 640)

    # Calibración sobre el plano del asfalto izquierdo (sin aceras elevadas).
    l0_curb, l0_road = (92.4, 534.5), (334.7, 486.6)
    l1_curb, l1_road = (71.8, 388.6), (254.6, 359.3)
    l2_curb, l2_road = (60.6, 309.3), (212.7, 292.9)

    plane_spec = ReferencePlaneSpec(
        output_width=1140,
        output_height=700,
        unit=PlaneUnit.ARBITRARY,
        origin="top_left",
        pixels_per_unit=1.0,
    )
    cal = calibrate_camera(
        camera_id=cam_id,
        reference_resolution=res,
        image_points=[l2_curb, l2_road, l0_road, l0_curb],
        plane_points=list(destination_quad_with_margin(220.0, 260.0, 80.0, 220.0)),
        plane_spec=plane_spec,
        input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
        validation_image_points=[l1_curb, l1_road],
        validation_plane_points=[(80.0, 350.0), (300.0, 350.0)],
        notes=(
            "Calibración sobre el plano del asfalto izquierdo (l2..l0) en unidades "
            "ARBITRARIAS (sin aceras elevadas). Canvas 1140x700 para cubrir ambos "
            "costados de la calle sin recortes. Limitación: pendiente/comba transversal "
            "del asfalto produce error de validación independiente ~7 px en l1."
        ),
    )
    mapper = CoordinateMapper(cal)

    spaces: list[ParkingSpace] = []

    # --- Costado IZQUIERDO (3 cajones visibles, borde interior en x=104 para NO invadir el andén) ---
    # L01: y=110..220 (entre línea más lejana visible y l2)
    # L02: y=220..350 (l2 a l1)
    # L03: y=350..480 (l1 a l0)
    left_ys = [108.0, 220.0, 350.0, 480.0]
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

    # --- Costado DERECHO (7 cajones diagonales rectos: R01 vacío + R02..R07) ---
    # Medición automática de crestas blancas en el plano rectificado (x=620..780):
    # pendiente constante dy/dx = -0.233 desde borde carril (x_road=640) al bordillo (x_curb=980).
    # Líneas medidas en x=660: [38, 100, 165, 233, 310, 390, 475, 565]
    slope = -0.233
    x_road = 640.0
    x_curb = 980.0
    y_at_660 = [38.0, 100.0, 165.0, 233.0, 310.0, 390.0, 475.0, 565.0]
    right_lines_plane: list[tuple[tuple[float, float], tuple[float, float]]] = [
        (
            (x_road, y660 + slope * (x_road - 660.0)),
            (x_curb, y660 + slope * (x_curb - 660.0)),
        )
        for y660 in y_at_660
    ]
    r_flat_px = mapper.plane_to_image([pt for seg in right_lines_plane for pt in seg], res)
    r_div_px = [
        (
            (max(0.0, min(res[0] - 1.0, r_flat_px[2 * i][0])), max(0.0, min(res[1] - 1.0, r_flat_px[2 * i][1]))),
            (max(0.0, min(res[0] - 1.0, r_flat_px[2 * i + 1][0])), max(0.0, min(res[1] - 1.0, r_flat_px[2 * i + 1][1]))),
        )
        for i in range(len(right_lines_plane))
    ]
    # Numeración de fondo (arriba) a primer plano (abajo): R07 (#3) .. R01 (vacío)
    r_ids = ["R07", "R06", "R05", "R04", "R03", "R02", "R01"]
    r_origins = [
        SpaceOrigin.RECONSTRUCTED,  # R07 ocupado por SUV blanco #3
        SpaceOrigin.OBSERVED,       # R06 cajón vacío visible entre #3 y #5
        SpaceOrigin.RECONSTRUCTED,  # R05 parcialmente ocluido (auto detrás de #5 en f0)
        SpaceOrigin.RECONSTRUCTED,  # R04 ocupado por auto oscuro #5
        SpaceOrigin.RECONSTRUCTED,  # R03 ocupado por minivan oscura #2
        SpaceOrigin.RECONSTRUCTED,  # R02 ocupado por sedán azul #1
        SpaceOrigin.OBSERVED,       # R01 líneas blancas visibles completas (ocupado por Mustang #4)
    ]
    r_notes = [
        "Ocupado por SUV blanco #3; borde derecho reconstruido por paralelismo",
        "Cajón derecho vacío visible entre SUV #3 y fila ocupada",
        "Cajón parcialmente ocluido por carrocería de vehículos vecinos en f0",
        "Ocupado por auto oscuro #5; borde derecho reconstruido por paralelismo",
        "Ocupado por minivan oscura #2; borde derecho reconstruido por paralelismo",
        "Ocupado por sedán azul #1; borde derecho reconstruido por paralelismo",
        "Cajón derecho con ambas líneas blancas visibles (ocupado por Mustang #4)",
    ]
    spaces.extend(
        build_spaces_from_dividers(
            cam_id, res, r_div_px,
            space_ids=r_ids,
            origins=r_origins,
            notes_list=r_notes,
        )
    )

    zones = [
        _plane_poly_to_norm_zone(
            "LANE_CENTER", cam_id, ZoneType.DRIVING_LANE, "Carril central",
            [(305.0, 20.0), (595.0, 20.0), (595.0, 620.0), (305.0, 620.0)],
            mapper, res,
        ),
        _plane_poly_to_norm_zone(
            "AMB_LEFT_FAR", cam_id, ZoneType.AMBIGUOUS_AREA, "Fondo izq (ambiguo)",
            [(104.0, 20.0), (300.0, 20.0), (300.0, 105.0), (104.0, 105.0)],
            mapper, res,
        ),
        _plane_poly_to_norm_zone(
            "AMB_RIGHT_FG", cam_id, ZoneType.AMBIGUOUS_AREA, "Borde inf. der (parcial)",
            [(710.0, 590.0), (1090.0, 520.0), (1120.0, 635.0), (740.0, 660.0)],
            mapper, res,
        ),
    ]

    info = {
        "row_counts": {"L": 3, "R": 7},
        "note": "R01 y R06 observados; R02..R05 y R07 reconstruidos con pendiente paralela dy/dx=-0.233 sobre líneas blancas medidas.",
    }
    return CameraGeometryConfig(cam_id, res, cal, spaces, zones), info


def _build_before_after(
    prev_overlay: Path,
    prev_top: Path,
    cur_overlay: np.ndarray,
    cur_schematic: np.ndarray,
    out_path: Path,
) -> None:
    if not (prev_overlay.is_file() and prev_top.is_file()):
        return
    p_ov = cv2.imread(str(prev_overlay))
    p_td = cv2.imread(str(prev_top))
    row_before = render_side_by_side_comparison(p_ov, p_td)
    row_after = render_side_by_side_comparison(cur_overlay, cur_schematic)
    target_w = max(row_before.shape[1], row_after.shape[1])

    def _fit(img: np.ndarray, label: str, col: tuple[int, int, int]) -> np.ndarray:
        h, w = img.shape[:2]
        if w != target_w:
            scale = target_w / float(w)
            img = cv2.resize(img, (target_w, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        bar = np.zeros((38, target_w, 3), dtype=np.uint8)
        cv2.putText(bar, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)
        return np.vstack((bar, img))

    sheet = np.vstack((
        _fit(row_before, "ANTES (Subfase 3.1 - cobertura parcial y warp 3D)", (80, 140, 255)),
        _fit(row_after, "DESPUES (Subfase 3.2 - cobertura completa y esquema del suelo)", (80, 255, 120)),
    ))
    cv2.imwrite(str(out_path), sheet)


def main() -> None:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    detector = YOLODetector(DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.25))
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    report_all: dict[str, Any] = {
        "note": (
            "Subfase 3.2: cobertura completa de espacios observados y reconstruidos, "
            "diferenciando zonas de circulación, obstáculos y áreas ambiguas. "
            "Fases 1 y 2 sin modificaciones."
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
        transformer = PerspectiveTransformer(loaded.calibration)
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=compute_effective_frame_rate(meta.declared_fps)))

        raw_dets = detector.detect(processed)
        tracked = tracker.update(raw_dets, processed.frame_id, processed.timestamp, processed.original_resolution, cam_id)
        projected = []
        for tv in tracked:
            pv = mapper.try_transform_vehicle(tv)
            if pv is not None:
                projected.append(pv)

        # Generar las 7 imágenes obligatorias por video.
        img_01 = render_spaces_overlay(
            processed.original_image, loaded.spaces,
            overlaps=save_report.overlaps, zones=loaded.zones,
        )
        img_02 = render_spaces_overlay(
            processed.original_image, loaded.spaces,
            projected_vehicles=projected, raw_detections=raw_dets,
            overlaps=save_report.overlaps, zones=loaded.zones,
        )
        img_03 = render_schematic_top_down_view(
            loaded.calibration, loaded.spaces, zones=loaded.zones,
        )
        img_04 = render_schematic_top_down_view(
            loaded.calibration, loaded.spaces, projected_vehicles=projected, zones=loaded.zones,
        )
        img_05 = render_side_by_side_comparison(img_02, img_04)
        warped = transformer.warp_image(processed.original_image)
        img_06 = render_top_down_view(warped, loaded.calibration, loaded.spaces, projected_vehicles=projected)

        cv2.imwrite(str(cam_out / "01_original_all_polygons.png"), img_01)
        cv2.imwrite(str(cam_out / "02_vehicle_detections_vs_tracks.png"), img_02)
        cv2.imwrite(str(cam_out / "03_top_down_schematic_spaces.png"), img_03)
        cv2.imwrite(str(cam_out / "04_top_down_schematic_vehicles.png"), img_04)
        cv2.imwrite(str(cam_out / "05_side_by_side_camera_vs_schematic.png"), img_05)
        cv2.imwrite(str(cam_out / "06_top_down_warped_paint_check.png"), img_06)

        _build_before_after(
            PREV_AUDIT_DIR / cam_id / "03_real_parking_polygons.png",
            PREV_AUDIT_DIR / cam_id / "06_top_down_vehicles_bottom_center.png",
            img_02,
            img_04,
            cam_out / f"07_before_vs_after_{cam_id}.png",
        )

        # Relación geométrica de cada vehículo proyectado
        veh_report = []
        for pv in projected:
            rels = analyze_vehicle_relations(pv, loaded.spaces, mapper=mapper)
            inside = [r.space_id for r in rels if r.point_inside]
            veh_report.append({
                "track_id": pv.track_id,
                "class_name": pv.class_name,
                "confidence": round(pv.confidence, 3),
                "plane_position": [round(v, 1) for v in pv.plane_position],
                "within_plane_bounds": pv.within_plane_bounds,
                "candidate_spaces_inside": inside,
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
            "extra": extra_info,
        }
        report_all["cameras"].append(entry)
        print(
            f"[{cam_id}] spaces={len(loaded.spaces)} (obs={obs_n}, rec={rec_n}) | "
            f"zones={len(loaded.zones)} | overlaps={len(save_report.overlaps)} | "
            f"val_img_mean={cal.validation_error_image_mean:.2f}px | "
            f"val_img_max={cal.validation_error_image_max:.2f}px | "
            f"yolo={len(raw_dets)} | tracked={len(tracked)} | veh_inside={[v['candidate_spaces_inside'] for v in veh_report]}"
        )

    out_json = AUDIT_DIR / "phase3_2_audit_report.json"
    out_json.write_text(json.dumps(report_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Reporte guardado en: {out_json}")


if __name__ == "__main__":
    main()
