"""Visualización desacoplada de polígonos, zonas, calibración y vista superior (Fase 3 / 3.2)."""

from collections.abc import Sequence
import math

import cv2
import numpy as np

from app.calibration.calibration_models import CameraCalibration
from app.calibration.coordinate_mapper import CoordinateMapper, normalized_to_pixels
from app.calibration.perspective_transform import PerspectiveTransformer
from app.detection.detection_models import VehicleDetection
from app.geometry.parking_space import (
    GroundZone,
    OverlapWarning,
    ParkingSpace,
    ProjectedVehicle,
    SpaceOrigin,
    UnprojectableVehicle,
    ZoneType,
)
from app.geometry.spatial_analyzer import polygon_center

TOP_BANNER_HEIGHT = 36
BOTTOM_LEGEND_HEIGHT = 30

_SPACE_PALETTE: tuple[tuple[int, int, int], ...] = (
    (60, 200, 90),
    (255, 170, 30),
    (200, 120, 255),
    (0, 210, 255),
    (255, 220, 40),
    (120, 180, 255),
)
_RECONSTRUCTED_COLOR = (0, 165, 255)  # Naranja claro para distinguir inferidos
_OVERLAP_COLOR = (0, 60, 255)
_DISABLED_COLOR = (130, 130, 130)
_SELECTED_COLOR = (255, 255, 0)

_ZONE_COLORS: dict[ZoneType, tuple[int, int, int]] = {
    ZoneType.DRIVING_LANE: (110, 110, 110),
    ZoneType.SIDEWALK_CURB: (160, 150, 130),
    ZoneType.OBSTACLE: (40, 40, 220),
    ZoneType.AMBIGUOUS_AREA: (60, 200, 255),
}


def _draw_top_banner(
    canvas: np.ndarray,
    text: str,
    text_color: tuple[int, int, int] = (255, 255, 255),
    banner_h: int = 34,
) -> None:
    """Dibuja una banda superior oscura semitransparente con texto legible."""
    h, w = canvas.shape[:2]
    bh = min(banner_h, h)
    roi = canvas[0:bh, 0:w]
    dark = np.zeros_like(roi)
    cv2.addWeighted(dark, 0.72, roi, 0.28, 0, dst=roi)
    cv2.putText(
        canvas,
        text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        text_color,
        1,
        cv2.LINE_AA,
    )


def _draw_bottom_legend(canvas: np.ndarray, text: str) -> None:
    """Dibuja una leyenda compacta en la parte inferior."""
    h, w = canvas.shape[:2]
    bh = min(28, h)
    roi = canvas[h - bh : h, 0:w]
    dark = np.zeros_like(roi)
    cv2.addWeighted(dark, 0.72, roi, 0.28, 0, dst=roi)
    cv2.putText(
        canvas,
        text,
        (10, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )


def _build_bar(
    width: int,
    height: int,
    text: str,
    text_color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.50,
) -> np.ndarray:
    """Crea una banda sólida independiente para encabezado o leyenda (sin tapar el mapa)."""
    bar = np.full((height, width, 3), (22, 24, 28), dtype=np.uint8)
    baseline_y = int(round((height + 10) / 2))
    cv2.putText(
        bar,
        text,
        (10, baseline_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        text_color,
        1,
        cv2.LINE_AA,
    )
    return bar


def _draw_badge(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.45,
    bg_color: tuple[int, int, int] = (18, 20, 24),
    bg_alpha: float = 0.72,
    pad: int = 3,
) -> None:
    """Dibuja texto nítido sobre una cápsula oscura semitransparente (sin bordes duplicados)."""
    h, w = canvas.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = max(pad, min(int(origin[0]), max(pad, w - tw - pad - 1)))
    y = max(th + pad, min(int(origin[1]), max(th + pad, h - baseline - pad - 1)))

    x1 = max(0, x - pad)
    y1 = max(0, y - th - pad)
    x2 = min(w, x + tw + pad)
    y2 = min(h, y + baseline + pad)
    if x2 > x1 and y2 > y1:
        roi = canvas[y1:y2, x1:x2]
        bg = np.full_like(roi, bg_color)
        cv2.addWeighted(bg, bg_alpha, roi, 1.0 - bg_alpha, 0, dst=roi)
    cv2.putText(
        canvas,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def _draw_label(
    canvas: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.46,
) -> None:
    _draw_badge(canvas, text, origin, color=color, scale=scale)


def _bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _draw_dashed_polygon(
    canvas: np.ndarray,
    points: Sequence[tuple[float, float]],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: float = 10.0,
    gap_px: float = 6.0,
) -> None:
    """Dibuja un polígono cerrado con trazos discontinuos para espacios reconstruidos."""
    n = len(points)
    if n < 2:
        return
    step = dash_px + gap_px
    for i in range(n):
        p0 = points[i]
        p1 = points[(i + 1) % n]
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length <= 1e-3:
            continue
        ux, uy = dx / length, dy / length
        dist = 0.0
        while dist < length:
            end = min(length, dist + dash_px)
            a = (int(round(p0[0] + ux * dist)), int(round(p0[1] + uy * dist)))
            b = (int(round(p0[0] + ux * end)), int(round(p0[1] + uy * end)))
            cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)
            dist += step


def _space_color(
    space: ParkingSpace,
    idx: int,
    overlapping_ids: set[str],
) -> tuple[int, int, int]:
    if not space.enabled:
        return _DISABLED_COLOR
    if space.space_id in overlapping_ids:
        return _OVERLAP_COLOR
    if space.origin == SpaceOrigin.RECONSTRUCTED:
        return _RECONSTRUCTED_COLOR
    return _SPACE_PALETTE[idx % len(_SPACE_PALETTE)]


def _compute_ground_fov_polygon_plane(
    mapper: CoordinateMapper,
    samples_per_edge: int = 32,
) -> list[tuple[float, float]]:
    """Proyecta los bordes visibles del fotograma bajo el horizonte al plano de referencia."""
    w, h = mapper.calibration.reference_resolution
    edge_points: list[tuple[float, float]] = []
    for i in range(samples_per_edge):
        t = i / float(samples_per_edge)
        edge_points.append((t * w, 0.0))
    for i in range(samples_per_edge):
        t = i / float(samples_per_edge)
        edge_points.append((float(w), t * h))
    for i in range(samples_per_edge):
        t = i / float(samples_per_edge)
        edge_points.append(((1.0 - t) * w, float(h)))
    for i in range(samples_per_edge):
        t = i / float(samples_per_edge)
        edge_points.append((0.0, (1.0 - t) * h))

    # Filtrar puntos por debajo de la línea de horizonte (w > 1e-3).
    h_mat = mapper.calibration.homography_matrix
    assert h_mat is not None
    fov_plane: list[tuple[float, float]] = []
    for px, py in edge_points:
        vec = h_mat @ np.array([px, py, 1.0], dtype=np.float64)
        if np.isfinite(vec).all() and vec[2] > 1e-3:
            xp = float(vec[0] / vec[2])
            yp = float(vec[1] / vec[2])
            if math.isfinite(xp) and math.isfinite(yp):
                fov_plane.append((xp, yp))
    return fov_plane


def render_spaces_overlay(
    image: np.ndarray,
    spaces: Sequence[ParkingSpace],
    projected_vehicles: Sequence[ProjectedVehicle] | None = None,
    overlaps: Sequence[OverlapWarning] | None = None,
    show_ids: bool = True,
    show_centers: bool = True,
    alpha: float = 0.25,
    selected_space_id: str | None = None,
    zones: Sequence[GroundZone] | None = None,
    raw_detections: Sequence[VehicleDetection] | None = None,
    show_contact_points: bool = False,
) -> np.ndarray:
    """Dibuja espacios (diferenciando observados y reconstruidos), zonas y vehículos."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    overlay = canvas.copy()

    overlapping_ids: set[str] = set()
    if overlaps:
        for ov in overlaps:
            overlapping_ids.add(ov.space_id_a)
            overlapping_ids.add(ov.space_id_b)

    # 1. Zonas contextuales discretas (obstáculos, áreas ambiguas, carriles).
    zone_render_data: list[tuple[GroundZone, np.ndarray, list[tuple[float, float]], tuple[int, int, int]]] = []
    if zones:
        for zone in zones:
            if zone.zone_type == ZoneType.DRIVING_LANE:
                continue  # Mantener la imagen original limpia; los carriles se resaltan en vista esquemática.
            z_color = _ZONE_COLORS.get(zone.zone_type, (180, 180, 180))
            z_px = zone.to_pixel_polygon((width, height))
            z_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in z_px], dtype=np.int32)
            cv2.fillPoly(overlay, [z_arr], z_color)
            zone_render_data.append((zone, z_arr, z_px, z_color))

    # 2. Relleno de espacios.
    space_render_data: list[tuple[ParkingSpace, np.ndarray, list[tuple[float, float]], tuple[int, int, int]]] = []
    for idx, space in enumerate(spaces):
        color = _space_color(space, idx, overlapping_ids)
        px_pts = space.to_pixel_polygon((width, height))
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in px_pts], dtype=np.int32)
        cv2.fillPoly(overlay, [pts_arr], color)
        space_render_data.append((space, pts_arr, px_pts, color))

    # Mezclar solo rellenos antes de dibujar bordes y etiquetas nítidos.
    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, dst=canvas)

    for zone, _z_arr, z_px, z_color in zone_render_data:
        _draw_dashed_polygon(canvas, z_px, z_color, thickness=2, dash_px=6.0, gap_px=5.0)
        if zone.label and len(z_px) >= 3:
            cx, cy = polygon_center(z_px)
            _draw_label(canvas, zone.label, (int(round(cx)) - 22, int(round(cy))), z_color, scale=0.44)

    has_reconstructed = False
    for space, pts_arr, px_pts, color in space_render_data:
        is_selected = selected_space_id is not None and space.space_id == selected_space_id
        border_color = _SELECTED_COLOR if is_selected else color
        thickness = 3 if is_selected else 2
        if space.origin == SpaceOrigin.RECONSTRUCTED and not is_selected:
            has_reconstructed = True
            _draw_dashed_polygon(canvas, px_pts, border_color, thickness=thickness)
        else:
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=border_color, thickness=thickness, lineType=cv2.LINE_AA)

        if is_selected:
            for v_idx, (vx, vy) in enumerate(px_pts, start=1):
                vi = (int(round(vx)), int(round(vy)))
                cv2.circle(canvas, vi, 5, _SELECTED_COLOR, -1)
                _draw_label(canvas, str(v_idx), (vi[0] + 5, max(14, vi[1] - 4)), _SELECTED_COLOR, scale=0.45)

        if show_centers or show_ids:
            cx, cy = polygon_center(px_pts)
            ci = (int(round(cx)), int(round(cy)))
            if show_centers:
                cv2.circle(canvas, ci, 3, border_color, -1)
            if show_ids:
                suffix = "*" if space.origin == SpaceOrigin.RECONSTRUCTED else ""
                if not space.enabled:
                    suffix += " (off)"
                _draw_label(
                    canvas,
                    f"{space.space_id}{suffix}",
                    (ci[0] - 16, max(18, ci[1] - 4)),
                    (255, 255, 255),
                    scale=0.46,
                )

    # 3. Detecciones YOLO crudas no emparejadas con un vehículo seguido (evita doble caja/etiqueta).
    if raw_detections:
        tracked_boxes = [pv.original_bbox for pv in (projected_vehicles or ())]
        for det in raw_detections:
            if tracked_boxes and max(_bbox_iou(det.bbox, tb) for tb in tracked_boxes) >= 0.5:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in det.bbox)
            bx, by = (int(round(v)) for v in det.bottom_center)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 190, 0), 1)
            cv2.circle(canvas, (bx, by), 4, (255, 190, 0), -1)
            _draw_badge(canvas, f"YOLO {det.confidence:.2f}", (x1, max(16, y1 - 5)), (255, 220, 120), scale=0.40)

    # 4. Vehículos seguidos / proyectados (ByteTrack).
    if projected_vehicles:
        for pv in projected_vehicles:
            bx, by = (int(round(v)) for v in pv.original_bottom_center)
            x1, y1, x2, y2 = (int(round(v)) for v in pv.original_bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
            if show_contact_points and pv.estimated_ground_contact_points:
                for cp in pv.estimated_ground_contact_points:
                    cx_i, cy_i = (int(round(v)) for v in cp.image_point)
                    if cp.label == "bottom_center":
                        continue
                    cv2.circle(canvas, (cx_i, cy_i), 4, (255, 220, 80), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (cx_i, cy_i), 4, (20, 20, 20), 1, cv2.LINE_AA)
            cv2.circle(canvas, (bx, by), 6, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (bx, by), 6, (255, 255, 255), 1, cv2.LINE_AA)
            _draw_badge(
                canvas,
                f"#{pv.track_id} ({pv.confidence:.2f})",
                (x1, max(18, y1 - 5)),
                (0, 255, 255),
                scale=0.44,
            )

    if overlaps:
        summary = ", ".join(
            f"{ov.space_id_a}-{ov.space_id_b} ({ov.overlap_pct_a:.1f}%/{ov.overlap_pct_b:.1f}%)"
            for ov in overlaps[:3]
        )
        _draw_top_banner(canvas, f"ADVERTENCIA superposicion: {summary}", text_color=(80, 120, 255))

    if has_reconstructed:
        legend = "Solido: observado | Discontinuo (*): reconstruido"
        if projected_vehicles:
            legend += " | Rojo: bottom_center"
        if show_contact_points:
            legend += " | Cian: contacto est."
        _draw_bottom_legend(canvas, legend)

    return canvas


def render_calibration_points(
    image: np.ndarray,
    calibration: CameraCalibration,
) -> np.ndarray:
    """Visualiza puntos de calibración del suelo y puntos de validación independientes."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    res = (width, height)

    cal_px = normalized_to_pixels(calibration.image_points_normalized, res)
    if len(cal_px) >= 3:
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in cal_px], dtype=np.int32)
        overlay = canvas.copy()
        cv2.fillPoly(overlay, [pts_arr], (255, 0, 255))
        cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0, dst=canvas)
        cv2.polylines(canvas, [pts_arr], isClosed=True, color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)

    for idx, (px, py) in enumerate(cal_px, start=1):
        pt = (int(round(px)), int(round(py)))
        cv2.circle(canvas, pt, 7, (255, 0, 255), -1)
        cv2.circle(canvas, pt, 7, (255, 255, 255), 1)
        _draw_label(canvas, f"P{idx} ({int(round(px))},{int(round(py))})", (pt[0] + 10, max(42, pt[1] - 6)), (255, 160, 255), scale=0.46)

    if calibration.validation_image_points_normalized and calibration.validation_plane_points and calibration.is_valid:
        mapper = CoordinateMapper(calibration)
        val_px = normalized_to_pixels(calibration.validation_image_points_normalized, res)
        reproj_px = mapper.plane_to_image(calibration.validation_plane_points, frame_resolution=res)
        for idx, ((vx, vy), (rx, ry)) in enumerate(zip(val_px, reproj_px), start=1):
            err_px = float(np.hypot(rx - vx, ry - vy))
            vpt = (int(round(vx)), int(round(vy)))
            rpt = (int(round(rx)), int(round(ry)))
            cv2.circle(canvas, vpt, 7, (0, 255, 0), 2)
            cv2.drawMarker(canvas, rpt, (0, 180, 255), markerType=cv2.MARKER_CROSS, markerSize=14, thickness=2)
            cv2.line(canvas, vpt, rpt, (0, 180, 255), 1, cv2.LINE_AA)
            _draw_label(canvas, f"V{idx} {err_px:.1f}px", (vpt[0] + 8, min(height - 10, vpt[1] + 16)), (0, 255, 120), scale=0.43)

    val_info = (
        f"val_img_max={calibration.validation_error_image_max:.2f}px (mean={calibration.validation_error_image_mean:.2f}px)"
        if calibration.validation_error_image_max is not None and calibration.validation_error_image_mean is not None
        else "sin puntos de validacion independientes"
    )
    cond_info = f"cond={calibration.condition_number:.2e}" if calibration.condition_number is not None else "cond=N/A"
    _draw_top_banner(
        canvas,
        f"Calibracion [{calibration.camera_id}] | {len(cal_px)} pts suelo | {cond_info} | {val_info}",
    )
    return canvas


def render_schematic_top_down_view(
    calibration: CameraCalibration,
    spaces: Sequence[ParkingSpace],
    projected_vehicles: Sequence[ProjectedVehicle] | None = None,
    zones: Sequence[GroundZone] | None = None,
    show_ids: bool = True,
    grid_step: int = 100,
    unprojectable_vehicles: Sequence[UnprojectableVehicle] | None = None,
    show_estimated_contacts: bool = True,
) -> np.ndarray:
    """Renderiza una vista superior puramente geométrica del suelo (sin deformar objetos 3D).

    El banner superior y la leyenda inferior se apilan **fuera** del área del mapa
    para garantizar que ningún polígono o marcador cercano a los bordes se recorte.
    """
    transformer = PerspectiveTransformer(calibration)
    out_w, out_h = calibration.plane_spec.canvas_size
    output_size = (out_w, out_h)

    # Fondo neutro: fuera del FOV de la cámara.
    canvas = np.full((out_h, out_w, 3), (36, 38, 42), dtype=np.uint8)

    # Polígono del campo visual de la cámara sobre el plano del suelo.
    fov_plane = _compute_ground_fov_polygon_plane(transformer.mapper)
    if len(fov_plane) >= 3:
        fov_canvas = [transformer.plane_point_to_canvas(p, output_size) for p in fov_plane]
        fov_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in fov_canvas], dtype=np.int32)
        cv2.fillPoly(canvas, [fov_arr], (66, 70, 76))
        cv2.polylines(canvas, [fov_arr], isClosed=True, color=(120, 128, 138), thickness=2, lineType=cv2.LINE_AA)

    # Rejilla sutil en unidades del plano de referencia.
    if grid_step > 0:
        px_step = max(20, int(round(grid_step * calibration.plane_spec.pixels_per_unit)))
        for gx in range(0, out_w, px_step):
            cv2.line(canvas, (gx, 0), (gx, out_h), (82, 86, 92), 1)
        for gy in range(0, out_h, px_step):
            cv2.line(canvas, (0, gy), (out_w, gy), (82, 86, 92), 1)

    # Zonas contextuales del suelo (carriles, bordillos, obstáculos, ambiguas).
    if zones:
        z_overlay = canvas.copy()
        z_data = []
        for zone in zones:
            if zone.camera_id != calibration.camera_id:
                continue
            z_color = _ZONE_COLORS.get(zone.zone_type, (120, 120, 120))
            z_px = transformer.project_polygon_to_canvas(
                zone.polygon_normalized, output_size=output_size, camera_id=zone.camera_id
            )
            z_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in z_px], dtype=np.int32)
            cv2.fillPoly(z_overlay, [z_arr], z_color)
            z_data.append((zone, z_arr, z_px, z_color))
        cv2.addWeighted(z_overlay, 0.35, canvas, 0.65, 0, dst=canvas)
        for zone, z_arr, z_px, z_color in z_data:
            if zone.zone_type in (ZoneType.OBSTACLE, ZoneType.AMBIGUOUS_AREA):
                _draw_dashed_polygon(canvas, z_px, z_color, thickness=2, dash_px=6.0, gap_px=4.0)
            else:
                cv2.polylines(canvas, [z_arr], isClosed=True, color=z_color, thickness=1, lineType=cv2.LINE_AA)
            if zone.label and len(z_px) >= 3:
                cx, cy = polygon_center(z_px)
                if 0.0 <= cx < out_w and 0.0 <= cy < out_h:
                    (tw, _), _ = cv2.getTextSize(zone.label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
                    _draw_badge(
                        canvas,
                        zone.label,
                        (int(round(cx - tw / 2)), int(round(cy)) + 4),
                        (225, 225, 225),
                        scale=0.42,
                    )

    # Espacios de estacionamiento.
    s_overlay = canvas.copy()
    s_data = []
    for idx, space in enumerate(spaces):
        if space.camera_id != calibration.camera_id:
            continue
        color = _space_color(space, idx, set())
        poly_px = transformer.project_polygon_to_canvas(
            space.polygon_normalized, output_size=output_size, camera_id=space.camera_id
        )
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in poly_px], dtype=np.int32)
        cv2.fillPoly(s_overlay, [pts_arr], color)
        s_data.append((space, pts_arr, poly_px, color))
    cv2.addWeighted(s_overlay, 0.30, canvas, 0.70, 0, dst=canvas)

    observed_count = 0
    reconstructed_count = 0
    for space, pts_arr, poly_px, color in s_data:
        if space.origin == SpaceOrigin.RECONSTRUCTED:
            reconstructed_count += 1
            _draw_dashed_polygon(canvas, poly_px, color, thickness=2, dash_px=8.0, gap_px=5.0)
        else:
            observed_count += 1
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        if show_ids and len(poly_px) >= 3:
            cx, cy = polygon_center(poly_px)
            if 0.0 <= cx < float(out_w) and 0.0 <= cy < float(out_h):
                suffix = "*" if space.origin == SpaceOrigin.RECONSTRUCTED else ""
                label = f"{space.space_id}{suffix}"
                (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                # Desplazar ligeramente a la izquierda si se dibujan vehículos para evitar colisiones.
                lx = int(round(cx - tw / 2))
                if projected_vehicles:
                    lx = max(6, int(round(cx - tw - 16))) if cx > out_w * 0.5 else lx
                _draw_badge(
                    canvas,
                    label,
                    (lx, int(round(cy)) + 4),
                    (255, 255, 255),
                    scale=0.44,
                )

    # Vehículos proyectados como marcadores 2D de contacto con el suelo.
    out_of_view_count = 0
    if projected_vehicles:
        for pv in projected_vehicles:
            if pv.camera_id != calibration.camera_id:
                continue
            cx, cy = transformer.plane_point_to_canvas(pv.plane_position, output_size=output_size)
            if not (0.0 <= cx < float(out_w) and 0.0 <= cy < float(out_h)):
                out_of_view_count += 1
                continue

            if show_estimated_contacts and pv.estimated_ground_contact_points:
                for cp in pv.estimated_ground_contact_points:
                    px, py = transformer.plane_point_to_canvas(cp.plane_point, output_size=output_size)
                    if 0.0 <= px < float(out_w) and 0.0 <= py < float(out_h):
                        cv2.circle(canvas, (int(round(px)), int(round(py))), 4, (255, 220, 80), -1, cv2.LINE_AA)
                if pv.estimated_contact_centroid_plane is not None:
                    mx, my = transformer.plane_point_to_canvas(
                        pv.estimated_contact_centroid_plane, output_size=output_size
                    )
                    if 0.0 <= mx < float(out_w) and 0.0 <= my < float(out_h):
                        cv2.drawMarker(
                            canvas,
                            (int(round(mx)), int(round(my))),
                            (255, 220, 80),
                            markerType=cv2.MARKER_DIAMOND,
                            markerSize=10,
                            thickness=1,
                        )

            pt_i = (int(round(cx)), int(round(cy)))
            cv2.circle(canvas, pt_i, 10, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(canvas, pt_i, 5, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt_i, 5, (255, 255, 255), 1, cv2.LINE_AA)
            lx = min(max(6, pt_i[0] + 13), max(6, out_w - 86))
            ly = min(max(18, pt_i[1] + 5), max(18, out_h - 8))
            _draw_badge(canvas, f"#{pv.track_id} {pv.class_name}", (lx, ly), (0, 255, 255), scale=0.45)

    unit_label = (
        "unidades arbitrarias"
        if calibration.plane_spec.unit.value == "arbitrary"
        else f"metros ({calibration.plane_spec.pixels_per_unit:.1f} px/m)"
    )
    extra = f" | fuera_vista={out_of_view_count}" if projected_vehicles is not None else ""
    if unprojectable_vehicles:
        extra += f" | no_proyectables={len(unprojectable_vehicles)}"

    top_bar = _build_bar(
        out_w,
        TOP_BANNER_HEIGHT,
        f"Esquema superior del suelo [{calibration.camera_id}] ({unit_label}) | "
        f"obs={observed_count} rec={reconstructed_count}{extra}",
        scale=0.50,
    )
    legend = "Solo plano del suelo (sin deformacion 3D) | Solido: observado | Trazos (*): reconstruido"
    if projected_vehicles is not None:
        legend += " | Rojo: bottom_center"
        if show_estimated_contacts:
            legend += " | Cian: contacto est."
    bottom_bar = _build_bar(out_w, BOTTOM_LEGEND_HEIGHT, legend, text_color=(225, 225, 225), scale=0.44)
    return np.vstack((top_bar, canvas, bottom_bar))


def render_top_down_view(
    warped_image: np.ndarray,
    calibration: CameraCalibration,
    spaces: Sequence[ParkingSpace],
    projected_vehicles: Sequence[ProjectedVehicle] | None = None,
    show_ids: bool = True,
) -> np.ndarray:
    """Vista superior proyectada sobre imagen warped (solo diagnóstico de pintura del suelo)."""
    transformer = PerspectiveTransformer(calibration)
    canvas = warped_image.copy()
    out_h, out_w = canvas.shape[:2]
    output_size = (out_w, out_h)

    for idx, space in enumerate(spaces):
        if space.camera_id != calibration.camera_id:
            continue
        color = _space_color(space, idx, set())
        poly_px = transformer.project_polygon_to_canvas(
            space.polygon_normalized,
            output_size=output_size,
            camera_id=space.camera_id,
        )
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in poly_px], dtype=np.int32)
        if space.origin == SpaceOrigin.RECONSTRUCTED:
            _draw_dashed_polygon(canvas, poly_px, color, thickness=2)
        else:
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        if show_ids and len(poly_px) >= 3:
            cx, cy = polygon_center(poly_px)
            if 0.0 <= cx < float(out_w) and 0.0 <= cy < float(out_h):
                ci = (int(round(cx)) - 14, max(48, int(round(cy))))
                suffix = "*" if space.origin == SpaceOrigin.RECONSTRUCTED else ""
                _draw_label(canvas, f"{space.space_id}{suffix}", ci, (255, 255, 255), scale=0.45)

    out_of_view_count = 0
    if projected_vehicles:
        for pv in projected_vehicles:
            if pv.camera_id != calibration.camera_id:
                continue
            cx, cy = transformer.plane_point_to_canvas(pv.plane_position, output_size=output_size)
            if not (0.0 <= cx < float(out_w) and 0.0 <= cy < float(out_h)):
                out_of_view_count += 1
                continue
            pt_i = (int(round(cx)), int(round(cy)))
            cv2.circle(canvas, pt_i, 7, (0, 0, 255), -1)
            cv2.circle(canvas, pt_i, 7, (255, 255, 255), 2)
            label_x = min(max(6, pt_i[0] + 10), max(6, out_w - 60))
            label_y = min(max(46, pt_i[1] - 4), max(46, out_h - 10))
            _draw_label(canvas, f"#{pv.track_id}", (label_x, label_y), (0, 255, 255), scale=0.50)

    unit_label = (
        "unidades arbitrarias"
        if calibration.plane_spec.unit.value == "arbitrary"
        else f"metros ({calibration.plane_spec.pixels_per_unit:.1f} px/m)"
    )
    extra = f" | fuera_vista={out_of_view_count}" if projected_vehicles is not None else ""
    _draw_top_banner(
        canvas,
        f"Diagnostico pintura [{calibration.camera_id}] ({unit_label}) - objetos 3D deformados{extra}",
    )
    return canvas


def render_side_by_side_comparison(
    left_image: np.ndarray,
    right_image: np.ndarray,
    separator_px: int = 6,
) -> np.ndarray:
    """Combina horizontalmente la vista original anotada y la vista superior a igual altura."""
    target_h = left_image.shape[0]
    rh, rw = right_image.shape[:2]
    if rh != target_h:
        scale = target_h / float(rh)
        new_w = max(1, int(round(rw * scale)))
        right_resized = cv2.resize(right_image, (new_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        right_resized = right_image

    sep = np.full((target_h, separator_px, 3), 240, dtype=np.uint8)
    return np.hstack((left_image, sep, right_resized))


def render_detected_lines_overlay(
    image: np.ndarray,
    segments: list[object],
    dismissed_ids: set[int] | frozenset[int] = frozenset(),
    alpha: float = 0.75,
) -> np.ndarray:
    """Dibuja guías lineales detectadas (M2) con color según rol estructural."""
    overlay = image.copy()
    for seg in segments:
        seg_id = getattr(seg, "segment_id", -1)
        if seg_id in dismissed_ids:
            continue
        role_val = getattr(getattr(seg, "role", None), "value", "other_guide")
        if role_val == "row_rail_candidate":
            color = (0, 220, 255)  # amarillo-cian
            thick = 2
        elif role_val == "divider_candidate":
            color = (255, 190, 0)  # cian-azul brillante
            thick = 1
        else:
            color = (160, 160, 160)
            thick = 1
        p1 = tuple(int(round(v)) for v in getattr(seg, "p1_px"))
        p2 = tuple(int(round(v)) for v in getattr(seg, "p2_px"))
        cv2.line(overlay, p1, p2, color, thick, cv2.LINE_AA)
    return cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0.0)


def render_proposals_overlay(
    image: np.ndarray,
    proposals: list[object],
    resolution: tuple[int, int],
    selected_space_id: str | None = None,
) -> np.ndarray:
    """Renderiza propuestas ``PROPOSED`` e ``INVALID`` diferenciándolas por nivel de confianza."""
    canvas = image.copy()
    for prop in proposals:
        status_val = getattr(getattr(prop, "status", None), "value", "proposed")
        if status_val == "rejected":
            continue
        tier_val = getattr(getattr(prop, "confidence_tier", None), "value", "medium")
        space = getattr(prop, "space")
        poly_px = space.to_pixel_polygon(resolution)
        if len(poly_px) < 3:
            continue
        if status_val == "invalid":
            color = (0, 0, 255)
            badge = "!"
        elif space.space_id == selected_space_id:
            color = (0, 255, 255)
            badge = tier_val[0].upper()
        elif tier_val == "high":
            color = (0, 235, 160)
            badge = "H"
        elif tier_val == "low":
            color = (0, 140, 255)
            badge = "L"
        else:
            color = (255, 200, 0)
            badge = "M"
        _draw_dashed_polygon(canvas, poly_px, color, thickness=2)
        cx, cy = polygon_center(poly_px)
        tag = f"{space.space_id}[{badge}]"
        _draw_label(canvas, tag, (int(round(cx)) - 18, int(round(cy))), color, scale=0.42)
    return canvas


def render_perspective_families_overlay(
    image: np.ndarray,
    segments: list[object],
    families: list[object],
) -> np.ndarray:
    """Dibuja segmentos coloreados por familia proyectiva y rayos tenues hacia su punto de fuga."""
    palette = [
        (0, 255, 130),
        (255, 180, 0),
        (255, 80, 220),
        (0, 210, 255),
    ]
    h, w = image.shape[:2]
    ray_layer = image.copy()
    canvas = image.copy()

    fam_by_id = {int(getattr(f, "family_id", -1)): f for f in families}
    drawn_rays: dict[int, int] = {}

    for seg in segments:
        fid = int(getattr(seg, "family_id", -1))
        color = palette[fid % len(palette)] if fid >= 0 else (140, 140, 140)
        p1 = tuple(int(round(v)) for v in getattr(seg, "p1_px"))
        p2 = tuple(int(round(v)) for v in getattr(seg, "p2_px"))
        thick = 2 if fid >= 0 else 1
        cv2.line(canvas, p1, p2, color, thick, cv2.LINE_AA)

        # Rayos guía tenues hacia el punto de fuga para hasta 4 segmentos representativos por familia.
        if fid >= 0 and fid in fam_by_id and drawn_rays.get(fid, 0) < 4:
            vp_h = getattr(fam_by_id[fid], "vanishing_point_homog", None)
            if vp_h is not None:
                vx, vy, vw = float(vp_h[0]), float(vp_h[1]), float(vp_h[2])
                mx, my = getattr(seg, "midpoint_px")
                rx, ry = vx - vw * mx, vy - vw * my
                rn = (rx * rx + ry * ry) ** 0.5
                if rn > 1e-6:
                    dx, dy = rx / rn, ry / rn
                    end_pt = (int(round(mx + dx * 220.0)), int(round(my + dy * 220.0)))
                    cv2.line(ray_layer, (int(round(mx)), int(round(my))), end_pt, color, 1, cv2.LINE_AA)
                    drawn_rays[fid] = drawn_rays.get(fid, 0) + 1

    canvas = cv2.addWeighted(ray_layer, 0.30, canvas, 0.70, 0.0)
    for fid, fam in fam_by_id.items():
        vp_px = getattr(fam, "vanishing_point_px", None)
        if vp_px is not None:
            px, py = vp_px
            if 0.0 <= px < float(w) and 0.0 <= py < float(h):
                color = palette[fid % len(palette)]
                cv2.circle(canvas, (int(round(px)), int(round(py))), 7, color, 2, cv2.LINE_AA)
                cv2.drawMarker(canvas, (int(round(px)), int(round(py))), color, cv2.MARKER_TILTED_CROSS, 12, 2)
    return canvas


def render_rejected_lines_overlay(
    image: np.ndarray,
    rejected_segments: list[object],
) -> np.ndarray:
    """Visualiza segmentos descartados codificados por ``LineRejectionReason``."""
    color_map = {
        "outside_search_roi": (140, 140, 140),
        "inside_excluded_ground_zone": (255, 0, 255),
        "dark_crack_or_joint": (0, 0, 255),
        "asymmetric_step_edge": (0, 130, 255),
        "too_short_after_clip": (120, 120, 200),
        "incompatible_perspective_family": (255, 220, 0),
        "contextual_row_rejection": (0, 255, 255),
    }
    canvas = image.copy()
    for seg in rejected_segments:
        r_val = getattr(getattr(seg, "reason", None), "value", "unknown")
        color = color_map.get(r_val, (180, 180, 180))
        p1 = tuple(int(round(v)) for v in getattr(seg, "p1_px"))
        p2 = tuple(int(round(v)) for v in getattr(seg, "p2_px"))
        cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
    return canvas


def render_snap_preview(
    image: np.ndarray,
    snap_result: object,
) -> np.ndarray:
    """Dibuja la retícula del destino de snapping (M4) o el motivo de rechazo."""
    canvas = image.copy()
    snapped = bool(getattr(snap_result, "snapped", False))
    rejected = getattr(snap_result, "rejected_reason", None)
    px, py = getattr(snap_result, "point_px", (0.0, 0.0))
    pt = (int(round(px)), int(round(py)))

    guide = getattr(snap_result, "guide_segment_px", None)
    if snapped and guide is not None:
        g1 = (int(round(guide[0][0])), int(round(guide[0][1])))
        g2 = (int(round(guide[1][0])), int(round(guide[1][1])))
        cv2.line(canvas, g1, g2, (0, 255, 160), 1, cv2.LINE_AA)

    if snapped:
        kind = getattr(getattr(snap_result, "target_kind", None), "value", "snap")
        cv2.circle(canvas, pt, 8, (0, 255, 160), 2, cv2.LINE_AA)
        cv2.drawMarker(canvas, pt, (0, 255, 160), cv2.MARKER_CROSS, 12, 1)
        _draw_label(canvas, kind, (pt[0] + 10, max(18, pt[1] - 6)), (0, 255, 160), scale=0.40)
    elif rejected:
        cv2.circle(canvas, pt, 7, (0, 80, 255), 2, cv2.LINE_AA)
        _draw_label(canvas, str(rejected), (pt[0] + 10, max(18, pt[1] - 6)), (0, 120, 255), scale=0.40)
    return canvas


def render_calibration_diagnosis_overlay(
    image: np.ndarray,
    diagnosis: object,
) -> np.ndarray:
    """Visualiza el convex hull de calibración y los vectores de error de reproyección (M6)."""
    canvas = image.copy()
    hull_pts = getattr(diagnosis, "calibration_hull_px", ())
    if hull_pts and len(hull_pts) >= 3:
        arr = np.asarray([(int(round(x)), int(round(y))) for x, y in hull_pts], dtype=np.int32)
        cv2.polylines(canvas, [arr], isClosed=True, color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)

    for res in getattr(diagnosis, "point_residuals", ()):
        ox, oy = getattr(res, "image_point_px")
        rx, ry = getattr(res, "reprojected_point_px")
        err = float(getattr(res, "error_px"))
        is_val = bool(getattr(res, "is_validation_point"))
        color = (0, 165, 255) if is_val else (255, 0, 255)
        p_orig = (int(round(ox)), int(round(oy)))
        p_rep = (int(round(rx)), int(round(ry)))
        cv2.circle(canvas, p_orig, 5, color, -1)
        cv2.line(canvas, p_orig, p_rep, (0, 255, 255), 2, cv2.LINE_AA)
        tag = f"V:{err:.1f}px" if is_val else f"C:{err:.1f}px"
        _draw_label(canvas, tag, (p_orig[0] + 7, max(18, p_orig[1] - 4)), color, scale=0.40)
    return canvas
