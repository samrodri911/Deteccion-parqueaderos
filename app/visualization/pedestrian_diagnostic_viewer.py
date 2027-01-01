"""Visualizador diagnóstico de 7 paneles para interacción peatones/ocupación (P6/P7)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import cv2
import numpy as np

from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType
from app.geometry.spatial_analyzer import polygon_center
from app.occupancy.occupancy_models import (
    CameraSpaceObservation,
    OccupancyStatus,
    ParkingSpaceState,
)
from app.tracking.tracking_models import TrackedPedestrian, TrackedVehicle
from app.visibility.pedestrian_occlusion import build_pedestrian_silhouette_polygon

_STATUS_BGR: dict[OccupancyStatus, tuple[int, int, int]] = {
    OccupancyStatus.FREE: (65, 200, 85),
    OccupancyStatus.OCCUPIED: (55, 65, 235),
    OccupancyStatus.UNKNOWN: (35, 195, 250),
}
_STATUS_TAG: dict[OccupancyStatus, str] = {
    OccupancyStatus.FREE: "F",
    OccupancyStatus.OCCUPIED: "O",
    OccupancyStatus.UNKNOWN: "?",
}


def _tile(img: np.ndarray, title: str, tw: int = 560, th: int = 330) -> np.ndarray:
    resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (tw, 28), (15, 19, 27), -1)
    cv2.putText(
        resized,
        title,
        (9, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (240, 245, 252),
        1,
        cv2.LINE_AA,
    )
    return resized


def _draw_states(
    frame: np.ndarray,
    spaces: Sequence[ParkingSpace],
    states: Mapping[str, ParkingSpaceState],
    obs_map: Mapping[str, CameraSpaceObservation] | None = None,
    pedestrians: Sequence[TrackedPedestrian] = (),
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    ov = canvas.copy()
    for sp in spaces:
        st = states.get(sp.space_id)
        status = st.status if st is not None else OccupancyStatus.UNKNOWN
        pts = np.asarray([(int(round(x)), int(round(y))) for x, y in sp.to_pixel_polygon((w, h))], dtype=np.int32)
        cv2.fillPoly(ov, [pts], _STATUS_BGR[status])
    cv2.addWeighted(ov, 0.30, canvas, 0.70, 0, dst=canvas)

    for sp in spaces:
        st = states.get(sp.space_id)
        status = st.status if st is not None else OccupancyStatus.UNKNOWN
        pts_list = sp.to_pixel_polygon((w, h))
        pts = np.asarray([(int(round(x)), int(round(y))) for x, y in pts_list], dtype=np.int32)
        cv2.polylines(canvas, [pts], True, _STATUS_BGR[status], 2, cv2.LINE_AA)
        cx, cy = polygon_center(pts_list)
        tag = _STATUS_TAG[status]
        label = f"[{tag}] {sp.space_id}"
        if obs_map is not None and sp.space_id in obs_map and status == OccupancyStatus.UNKNOWN:
            rc = obs_map[sp.space_id].unknown_reason_code.value[:8]
            label = f"[?] {sp.space_id} ({rc})"
        cv2.putText(
            canvas,
            label,
            (int(round(cx)) - 28, int(round(cy)) + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            label,
            (int(round(cx)) - 28, int(round(cy)) + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (15, 20, 26),
            1,
            cv2.LINE_AA,
        )

    for p in pedestrians:
        x1, y1, x2, y2 = (int(round(v)) for v in p.bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 160, 20), 2)
    return canvas


def render_pedestrian_7panel_comparison(
    frame_bgr: np.ndarray,
    spaces: Sequence[ParkingSpace],
    zones: Sequence[GroundZone],
    vehicles: Sequence[TrackedVehicle],
    pedestrians: Sequence[TrackedPedestrian],
    prev_states: Mapping[str, ParkingSpaceState],
    new_states: Mapping[str, ParkingSpaceState],
    new_obs: Mapping[str, CameraSpaceObservation],
    header_text: str,
) -> np.ndarray:
    """Genera el panel comparativo de 7 vistas exigido en la sección 10."""
    h, w = frame_bgr.shape[:2]

    # 1. Original
    v1 = frame_bgr.copy()

    # 2. Detecciones de vehículos
    v2 = frame_bgr.copy()
    for v in vehicles:
        x1, y1, x2, y2 = (int(round(c)) for c in v.bbox)
        cv2.rectangle(v2, (x1, y1), (x2, y2), (55, 205, 255), 2)
        cv2.putText(
            v2,
            f"V#{v.track_id} {v.class_name} {v.confidence:.2f}",
            (x1, max(16, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (55, 205, 255),
            1,
            cv2.LINE_AA,
        )

    # 3. Detecciones de personas (BBox + silueta ahusada + punto de apoyo)
    v3 = frame_bgr.copy()
    for p in pedestrians:
        x1, y1, x2, y2 = (int(round(c)) for c in p.bbox)
        cv2.rectangle(v3, (x1, y1), (x2, y2), (255, 150, 20), 1)
        sil = build_pedestrian_silhouette_polygon(p.bbox)
        spts = np.asarray([(int(round(x)), int(round(y))) for x, y in sil.exterior.coords], dtype=np.int32)
        cv2.polylines(v3, [spts], True, (255, 230, 50), 2, cv2.LINE_AA)
        fx, fy = (int(round(c)) for c in p.bottom_center)
        cv2.circle(v3, (fx, fy), 4, (50, 255, 120), -1)
        lbl = f"P#{p.track_id}{' EST' if p.is_stationary else ''} {p.dwell_seconds:.1f}s"
        cv2.putText(v3, lbl, (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 230, 50), 1, cv2.LINE_AA)

    # 4. Polígonos de espacios y GroundZones
    v4 = frame_bgr.copy()
    for z in zones:
        zpts = np.asarray([(int(round(x)), int(round(y))) for x, y in z.to_pixel_polygon((w, h))], dtype=np.int32)
        zcol = (60, 60, 220) if z.zone_type == ZoneType.OBSTACLE else (200, 140, 40)
        cv2.polylines(v4, [zpts], True, zcol, 2, cv2.LINE_AA)
    for sp in spaces:
        pts = np.asarray([(int(round(x)), int(round(y))) for x, y in sp.to_pixel_polygon((w, h))], dtype=np.int32)
        cv2.polylines(v4, [pts], True, (80, 230, 140), 2, cv2.LINE_AA)

    # 5. Espacios afectados por oclusión (peatonal vs vehicular)
    v5 = frame_bgr.copy()
    ov5 = v5.copy()
    for sp in spaces:
        obs = new_obs.get(sp.space_id)
        pts = np.asarray([(int(round(x)), int(round(y))) for x, y in sp.to_pixel_polygon((w, h))], dtype=np.int32)
        if obs is not None and (obs.pedestrian_raw_bbox_overlap_ratio > 0.0 or obs.vehicle_occluded_ratio > 0.0):
            if obs.pedestrian_occluded_ratio >= 0.15 or obs.pedestrian_shields_vehicle:
                col = (25, 130, 255)  # Naranja: oclusión peatonal relevante / escudo vehicular
            elif obs.vehicle_occluded_ratio >= 0.15:
                col = (50, 60, 235)   # Rojo: oclusión vehicular
            else:
                col = (250, 210, 80)  # Cian: toque de BBox peatonal descartado/menor
            cv2.fillPoly(ov5, [pts], col)
            cv2.polylines(v5, [pts], True, col, 2, cv2.LINE_AA)
        else:
            cv2.polylines(v5, [pts], True, (90, 140, 100), 1, cv2.LINE_AA)
    cv2.addWeighted(ov5, 0.35, v5, 0.65, 0, dst=v5)
    for p in pedestrians:
        sil = build_pedestrian_silhouette_polygon(p.bbox)
        spts = np.asarray([(int(round(x)), int(round(y))) for x, y in sil.exterior.coords], dtype=np.int32)
        cv2.fillPoly(v5, [spts], (255, 220, 40))

    # 6. Estados anteriores (lógica ingenua BBox peatonal)
    v6 = _draw_states(frame_bgr, spaces, prev_states, pedestrians=pedestrians)

    # 7. Estados nuevos (lógica contextual P2-P6)
    v7 = _draw_states(frame_bgr, spaces, new_states, obs_map=new_obs, pedestrians=pedestrians)

    # 8. Tarjeta de resumen textual
    v8 = np.full((330, 560, 3), (20, 24, 32), dtype=np.uint8)
    prev_f = sum(1 for s in prev_states.values() if s.status == OccupancyStatus.FREE)
    prev_o = sum(1 for s in prev_states.values() if s.status == OccupancyStatus.OCCUPIED)
    prev_u = sum(1 for s in prev_states.values() if s.status == OccupancyStatus.UNKNOWN)
    new_f = sum(1 for s in new_states.values() if s.status == OccupancyStatus.FREE)
    new_o = sum(1 for s in new_states.values() if s.status == OccupancyStatus.OCCUPIED)
    new_u = sum(1 for s in new_states.values() if s.status == OccupancyStatus.UNKNOWN)
    lines = [
        "RESUMEN COMPARATIVO",
        "",
        f"Vehiculos activos: {len(vehicles)}",
        f"Personas detectadas: {len(pedestrians)}",
        "",
        f"ANTERIOR (BBox ingenuo):",
        f"  FREE={prev_f}  OCCUPIED={prev_o}  UNKNOWN={prev_u}",
        "",
        f"NUEVO (Contextual P2-P6):",
        f"  FREE={new_f}  OCCUPIED={new_o}  UNKNOWN={new_u}",
        "",
        f"Delta UNKNOWN: {new_u - prev_u:+d}",
    ]
    y = 48
    for i, ln in enumerate(lines):
        col = (240, 245, 252) if i not in (0, 5, 8) else (90, 200, 255)
        cv2.putText(v8, ln, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, col, 1, cv2.LINE_AA)
        y += 24

    row1 = np.hstack([
        _tile(v1, "1. Frame original"),
        _tile(v2, f"2. Vehiculos ({len(vehicles)})"),
        _tile(v3, f"3. Personas + silueta ({len(pedestrians)})"),
        _tile(v4, "4. Espacios y GroundZones"),
    ])
    row2 = np.hstack([
        _tile(v5, "5. Espacios afectados por oclusion"),
        _tile(v6, f"6. Estados ANTERIORES (U={prev_u})"),
        _tile(v7, f"7. Estados NUEVOS (U={new_u})"),
        v8,
    ])
    grid = np.vstack([row1, row2])
    banner = np.full((36, grid.shape[1], 3), (12, 16, 24), dtype=np.uint8)
    cv2.putText(banner, header_text, (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 248, 255), 1, cv2.LINE_AA)
    return np.vstack([banner, grid])
