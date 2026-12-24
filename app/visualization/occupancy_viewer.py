"""Visualización de auditoría del motor inteligente de ocupación (Fase 5).

Cumple AGENTS.md §12.3: diferencia estados por color Y etiqueta textual
(``[F]`` libre, ``[O]`` ocupado, ``[?]`` desconocido).
"""

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from app.calibration.calibration_models import CameraCalibration
from app.calibration.perspective_transform import PerspectiveTransformer
from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType
from app.geometry.spatial_analyzer import polygon_center
from app.occupancy.occupancy_models import (
    CameraSpaceObservation,
    OccupancyStatus,
    ParkingSpaceState,
    VehicleMatchRole,
)
from app.tracking.tracking_models import TrackedVehicle
from app.visualization.geometry_viewer import (
    BOTTOM_LEGEND_HEIGHT,
    TOP_BANNER_HEIGHT,
    _build_bar,
    _compute_ground_fov_polygon_plane,
    _draw_badge,
    _draw_dashed_polygon,
)

_STATUS_COLORS: dict[OccupancyStatus, tuple[int, int, int]] = {
    OccupancyStatus.FREE: (60, 205, 85),       # Verde
    OccupancyStatus.OCCUPIED: (55, 65, 235),   # Rojo
    OccupancyStatus.UNKNOWN: (35, 195, 250),   # Amarillo/ámbar
}

_STATUS_TAGS: dict[OccupancyStatus, str] = {
    OccupancyStatus.FREE: "F",
    OccupancyStatus.OCCUPIED: "O",
    OccupancyStatus.UNKNOWN: "?",
}

_ROLE_COLORS: dict[VehicleMatchRole, tuple[int, int, int]] = {
    VehicleMatchRole.PARKED_CANDIDATE: (55, 65, 235),
    VehicleMatchRole.BOUNDARY_STRADDLING: (40, 165, 255),
    VehicleMatchRole.PASSING_IN_LANE: (220, 190, 60),
    VehicleMatchRole.EXTERNAL_OCCLUDER: (160, 160, 160),
    VehicleMatchRole.AMBIGUOUS_OVERLAP: (40, 205, 250),
}

_ROLE_SHORT: dict[VehicleMatchRole, str] = {
    VehicleMatchRole.PARKED_CANDIDATE: "ESTAC",
    VehicleMatchRole.BOUNDARY_STRADDLING: "LIMITE",
    VehicleMatchRole.PASSING_IN_LANE: "CARRIL",
    VehicleMatchRole.EXTERNAL_OCCLUDER: "OCLUSOR",
    VehicleMatchRole.AMBIGUOUS_OVERLAP: "AMBIG",
}


def render_camera_occupancy_overlay(
    image: np.ndarray,
    spaces: Sequence[ParkingSpace],
    states_by_local_id: Mapping[str, ParkingSpaceState],
    tracked_vehicles: Sequence[TrackedVehicle] | None = None,
    camera_observations: Mapping[str, CameraSpaceObservation] | None = None,
    zones: Sequence[GroundZone] | None = None,
    timestamp: float | None = None,
) -> np.ndarray:
    """Dibuja estados ``[F]/[O]/[?]``, vehículos asociados y descartados sobre la cámara."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    overlay = canvas.copy()

    if zones:
        for zone in zones:
            if zone.zone_type not in (ZoneType.OBSTACLE, ZoneType.AMBIGUOUS_AREA):
                continue
            z_px = zone.to_pixel_polygon((width, height))
            z_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in z_px], dtype=np.int32)
            col = (40, 40, 220) if zone.zone_type == ZoneType.OBSTACLE else (60, 200, 255)
            cv2.fillPoly(overlay, [z_arr], col)

    render_items = []
    counts = {OccupancyStatus.FREE: 0, OccupancyStatus.OCCUPIED: 0, OccupancyStatus.UNKNOWN: 0}
    for space in spaces:
        st = states_by_local_id.get(space.space_id)
        status = st.status if st is not None else OccupancyStatus.UNKNOWN
        counts[status] += 1
        color = _STATUS_COLORS[status]
        px_pts = space.to_pixel_polygon((width, height))
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in px_pts], dtype=np.int32)
        cv2.fillPoly(overlay, [pts_arr], color)
        render_items.append((space, st, status, px_pts, pts_arr, color))

    cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0, dst=canvas)

    if zones:
        for zone in zones:
            if zone.zone_type not in (ZoneType.OBSTACLE, ZoneType.AMBIGUOUS_AREA):
                continue
            z_px = zone.to_pixel_polygon((width, height))
            col = (40, 40, 220) if zone.zone_type == ZoneType.OBSTACLE else (60, 200, 255)
            _draw_dashed_polygon(canvas, z_px, col, thickness=2, dash_px=6.0, gap_px=4.0)

    for space, st, status, px_pts, pts_arr, color in render_items:
        if status == OccupancyStatus.UNKNOWN:
            _draw_dashed_polygon(canvas, px_pts, color, thickness=2, dash_px=7.0, gap_px=5.0)
        else:
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

        cx, cy = polygon_center(px_pts)
        tag = _STATUS_TAGS[status]
        if st is not None and status == OccupancyStatus.OCCUPIED and st.contributing_vehicles:
            trk_str = ",".join(f"#{tid}" for _, tid in st.contributing_vehicles[:2])
            label = f"[{tag}] {space.space_id} {trk_str}"
        elif st is not None and status == OccupancyStatus.FREE:
            label = f"[{tag}] {space.space_id} {st.confidence:.2f}"
        else:
            label = f"[{tag}] {space.space_id}"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
        _draw_badge(canvas, label, (int(round(cx - tw / 2)), int(round(cy)) + 4), (255, 255, 255), scale=0.39)

    # Dibujar vehículos y su rol dominante más relevante en el frame actual.
    role_priority = {
        VehicleMatchRole.PARKED_CANDIDATE: 5,
        VehicleMatchRole.BOUNDARY_STRADDLING: 4,
        VehicleMatchRole.PASSING_IN_LANE: 3,
        VehicleMatchRole.AMBIGUOUS_OVERLAP: 2,
        VehicleMatchRole.EXTERNAL_OCCLUDER: 1,
    }
    best_role_by_tid: dict[int, VehicleMatchRole] = {}
    if camera_observations:
        for obs in camera_observations.values():
            for ev in obs.vehicle_evidences:
                prev = best_role_by_tid.get(ev.track_id)
                if prev is None or role_priority[ev.role] > role_priority[prev]:
                    best_role_by_tid[ev.track_id] = ev.role

    if tracked_vehicles:
        for tv in tracked_vehicles:
            role = best_role_by_tid.get(tv.track_id)
            vcol = _ROLE_COLORS.get(role, (180, 180, 180)) if role is not None else (180, 180, 180)
            x1, y1, x2, y2 = (int(round(v)) for v in tv.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), vcol, 2)
            rtag = _ROLE_SHORT.get(role, "DESC") if role is not None else "DESC"
            _draw_badge(canvas, f"#{tv.track_id} {rtag}", (x1, max(16, y1 - 4)), vcol, scale=0.39)

    cam_id = spaces[0].camera_id if spaces else "N/A"
    t_str = f" | t={timestamp:.1f}s" if timestamp is not None else ""
    top_bar = _build_bar(
        width,
        TOP_BANNER_HEIGHT,
        f"Ocupacion [{cam_id}]{t_str} | [O] OCCUPIED={counts[OccupancyStatus.OCCUPIED]} | "
        f"[F] FREE={counts[OccupancyStatus.FREE]} | [?] UNKNOWN={counts[OccupancyStatus.UNKNOWN]}",
        scale=0.46,
    )
    bottom_bar = _build_bar(
        width,
        BOTTOM_LEGEND_HEIGHT,
        "Verde [F]: FREE | Rojo [O]: OCCUPIED | Ambar [?]: UNKNOWN | Cajas vehiculos: ESTAC / CARRIL / LIMITE / OCLUSOR / AMBIG",
        text_color=(225, 225, 225),
        scale=0.40,
    )
    return np.vstack((top_bar, canvas, bottom_bar))


def render_schematic_occupancy_map(
    calibration: CameraCalibration,
    spaces: Sequence[ParkingSpace],
    states_by_local_id: Mapping[str, ParkingSpaceState],
    zones: Sequence[GroundZone] | None = None,
    timestamp: float | None = None,
) -> np.ndarray:
    """Vista superior esquemática del suelo coloreada por estado estabilizado ``[F]/[O]/[?]``."""
    transformer = PerspectiveTransformer(calibration)
    out_w, out_h = calibration.plane_spec.canvas_size
    output_size = (out_w, out_h)
    canvas = np.full((out_h, out_w, 3), (36, 38, 42), dtype=np.uint8)

    fov_plane = _compute_ground_fov_polygon_plane(transformer.mapper)
    if len(fov_plane) >= 3:
        fov_canvas = [transformer.plane_point_to_canvas(p, output_size) for p in fov_plane]
        fov_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in fov_canvas], dtype=np.int32)
        cv2.fillPoly(canvas, [fov_arr], (62, 66, 72))
        cv2.polylines(canvas, [fov_arr], isClosed=True, color=(120, 128, 138), thickness=2, lineType=cv2.LINE_AA)

    if zones:
        z_overlay = canvas.copy()
        for zone in zones:
            if zone.camera_id != calibration.camera_id:
                continue
            z_px = transformer.project_polygon_to_canvas(
                zone.polygon_normalized, output_size=output_size, camera_id=zone.camera_id
            )
            z_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in z_px], dtype=np.int32)
            col = (40, 40, 220) if zone.zone_type == ZoneType.OBSTACLE else (105, 108, 115)
            cv2.fillPoly(z_overlay, [z_arr], col)
        cv2.addWeighted(z_overlay, 0.30, canvas, 0.70, 0, dst=canvas)

    s_overlay = canvas.copy()
    items = []
    counts = {OccupancyStatus.FREE: 0, OccupancyStatus.OCCUPIED: 0, OccupancyStatus.UNKNOWN: 0}
    for space in spaces:
        if space.camera_id != calibration.camera_id:
            continue
        st = states_by_local_id.get(space.space_id)
        status = st.status if st is not None else OccupancyStatus.UNKNOWN
        counts[status] += 1
        color = _STATUS_COLORS[status]
        poly_px = transformer.project_polygon_to_canvas(
            space.polygon_normalized, output_size=output_size, camera_id=space.camera_id
        )
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in poly_px], dtype=np.int32)
        cv2.fillPoly(s_overlay, [pts_arr], color)
        items.append((space, status, poly_px, pts_arr, color))

    cv2.addWeighted(s_overlay, 0.38, canvas, 0.62, 0, dst=canvas)
    for space, status, poly_px, pts_arr, color in items:
        if status == OccupancyStatus.UNKNOWN:
            _draw_dashed_polygon(canvas, poly_px, color, thickness=2, dash_px=6.0, gap_px=4.0)
        else:
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        cx, cy = polygon_center(poly_px)
        label = f"[{_STATUS_TAGS[status]}] {space.space_id}"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.39, 1)
        _draw_badge(canvas, label, (int(round(cx - tw / 2)), int(round(cy)) + 4), (255, 255, 255), scale=0.39)

    t_str = f" | t={timestamp:.1f}s" if timestamp is not None else ""
    top_bar = _build_bar(
        out_w,
        TOP_BANNER_HEIGHT,
        f"Mapa ocupacion [{calibration.camera_id}]{t_str} | O={counts[OccupancyStatus.OCCUPIED]} F={counts[OccupancyStatus.FREE]} ?={counts[OccupancyStatus.UNKNOWN]}",
        scale=0.45,
    )
    bottom_bar = _build_bar(
        out_w,
        BOTTOM_LEGEND_HEIGHT,
        "Verde [F]: FREE | Rojo [O]: OCCUPIED | Ambar [?]: UNKNOWN (sin deformacion 3D)",
        text_color=(225, 225, 225),
        scale=0.40,
    )
    return np.vstack((top_bar, canvas, bottom_bar))


def render_occupancy_timeline(
    space_ids: Sequence[str],
    timestamps: Sequence[float],
    states_history: Mapping[str, Sequence[OccupancyStatus]],
    title: str,
    width: int = 1100,
) -> np.ndarray:
    """Genera un diagrama temporal de barras horizontales por espacio."""
    row_h = 24
    header_h = 52
    footer_h = 34
    left_pad = 86
    right_pad = 24
    plot_w = width - left_pad - right_pad
    height = header_h + max(1, len(space_ids)) * row_h + footer_h
    canvas = np.full((height, width, 3), (28, 30, 34), dtype=np.uint8)

    cv2.putText(canvas, title, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    t_min = timestamps[0] if timestamps else 0.0
    t_max = timestamps[-1] if timestamps else 1.0
    t_span = max(1e-6, t_max - t_min)

    # Marcas de tiempo
    for tick in range(6):
        frac = tick / 5.0
        tx = int(round(left_pad + frac * plot_w))
        t_val = t_min + frac * t_span
        cv2.putText(canvas, f"{t_val:.0f}s", (tx - 10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (195, 200, 210), 1, cv2.LINE_AA)
        cv2.line(canvas, (tx, header_h - 2), (tx, height - footer_h), (50, 54, 62), 1)

    n_steps = len(timestamps)
    for r_i, sp_id in enumerate(space_ids):
        y0 = header_h + r_i * row_h + 3
        y1 = y0 + row_h - 6
        cv2.putText(canvas, sp_id, (14, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 240), 1, cv2.LINE_AA)
        series = states_history.get(sp_id, ())
        if not series or n_steps == 0:
            continue
        for s_i, status in enumerate(series):
            x0 = int(round(left_pad + (s_i / max(1, n_steps)) * plot_w))
            x1 = max(x0 + 1, int(round(left_pad + ((s_i + 1) / max(1, n_steps)) * plot_w)))
            cv2.rectangle(canvas, (x0, y0), (x1, y1), _STATUS_COLORS[status], -1)

    cv2.putText(
        canvas,
        "Verde: FREE | Rojo: OCCUPIED | Ambar: UNKNOWN (retencion o evidencia insuficiente)",
        (14, height - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (220, 220, 225),
        1,
        cv2.LINE_AA,
    )
    return canvas
