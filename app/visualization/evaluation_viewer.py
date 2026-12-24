"""Visualización y auditoría de evaluaciones multicámara (Fase 4).

Reutiliza utilidades visuales de ``geometry_viewer.py`` y permanece
completamente desacoplado de la lógica de evaluación y selección.
"""

from collections.abc import Sequence

import cv2
import numpy as np

from app.calibration.calibration_models import CameraCalibration
from app.calibration.perspective_transform import PerspectiveTransformer
from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType
from app.geometry.spatial_analyzer import polygon_center
from app.visibility.visibility_models import (
    CameraSelectionResult,
    CameraSpaceEvaluation,
    ObservationQualityLevel,
)
from app.visualization.geometry_viewer import (
    BOTTOM_LEGEND_HEIGHT,
    TOP_BANNER_HEIGHT,
    _build_bar,
    _compute_ground_fov_polygon_plane,
    _draw_badge,
    _draw_dashed_polygon,
)

_LEVEL_COLORS: dict[ObservationQualityLevel, tuple[int, int, int]] = {
    ObservationQualityLevel.EXCELLENT: (60, 210, 80),
    ObservationQualityLevel.GOOD: (110, 220, 170),
    ObservationQualityLevel.FAIR: (40, 210, 250),
    ObservationQualityLevel.POOR: (40, 120, 255),
    ObservationQualityLevel.NOT_OBSERVABLE: (120, 120, 120),
    ObservationQualityLevel.INSUFFICIENT_DATA: (220, 80, 220),
}

_CAMERA_PALETTE: tuple[tuple[int, int, int], ...] = (
    (220, 165, 50),
    (70, 200, 100),
    (200, 120, 240),
    (50, 210, 255),
    (120, 160, 255),
)


def render_camera_evaluation_overlay(
    image: np.ndarray,
    spaces: Sequence[ParkingSpace],
    evaluations: Sequence[CameraSpaceEvaluation],
    zones: Sequence[GroundZone] | None = None,
) -> np.ndarray:
    """Superpone la calidad de observación, visibilidad efectiva y oclusiones por espacio."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    overlay = canvas.copy()
    ev_by_id = {ev.local_space_id: ev for ev in evaluations}

    if zones:
        for zone in zones:
            if zone.zone_type not in (ZoneType.OBSTACLE, ZoneType.AMBIGUOUS_AREA):
                continue
            z_px = zone.to_pixel_polygon((width, height))
            z_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in z_px], dtype=np.int32)
            col = (40, 40, 220) if zone.zone_type == ZoneType.OBSTACLE else (60, 200, 255)
            cv2.fillPoly(overlay, [z_arr], col)

    render_items = []
    for space in spaces:
        ev = ev_by_id.get(space.space_id)
        color = _LEVEL_COLORS.get(ev.quality_level, (140, 140, 140)) if ev else (140, 140, 140)
        px_pts = space.to_pixel_polygon((width, height))
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in px_pts], dtype=np.int32)
        cv2.fillPoly(overlay, [pts_arr], color)
        render_items.append((space, ev, px_pts, pts_arr, color))

    cv2.addWeighted(overlay, 0.30, canvas, 0.70, 0, dst=canvas)

    if zones:
        for zone in zones:
            if zone.zone_type not in (ZoneType.OBSTACLE, ZoneType.AMBIGUOUS_AREA):
                continue
            z_px = zone.to_pixel_polygon((width, height))
            col = (40, 40, 220) if zone.zone_type == ZoneType.OBSTACLE else (60, 200, 255)
            _draw_dashed_polygon(canvas, z_px, col, thickness=2, dash_px=6.0, gap_px=4.0)

    counts: dict[str, int] = {}
    for space, ev, px_pts, pts_arr, color in render_items:
        cv2.polylines(canvas, [pts_arr], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        cx, cy = polygon_center(px_pts)
        if ev is not None:
            key = ev.quality_level.value
            counts[key] = counts.get(key, 0) + 1
            eff_pct = int(round(ev.visibility.effective_visible_ratio_mean * 100.0))
            label = f"{space.space_id} {ev.overall_score:.2f} ({eff_pct}%)"
        else:
            label = space.space_id
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        _draw_badge(canvas, label, (int(round(cx - tw / 2)), int(round(cy)) + 4), (255, 255, 255), scale=0.40)

    cam_id = evaluations[0].camera_id if evaluations else (spaces[0].camera_id if spaces else "N/A")
    summary = " | ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    top_bar = _build_bar(width, TOP_BANNER_HEIGHT, f"Evaluacion camara [{cam_id}] | {summary}", scale=0.48)
    bottom_bar = _build_bar(
        width,
        BOTTOM_LEGEND_HEIGHT,
        "Verde: excellent/good | Amarillo: fair | Naranja: poor | Gris: not_observable | (% = visibilidad efectiva media)",
        text_color=(225, 225, 225),
        scale=0.42,
    )
    return np.vstack((top_bar, canvas, bottom_bar))


def render_selection_map(
    calibration: CameraCalibration,
    spaces: Sequence[ParkingSpace],
    selections_by_local_id: dict[str, CameraSelectionResult],
    zones: Sequence[GroundZone] | None = None,
) -> np.ndarray:
    """Dibuja el mapa del suelo coloreado por la cámara seleccionada para cada espacio."""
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
            z_col = (40, 40, 220) if zone.zone_type == ZoneType.OBSTACLE else (110, 110, 110)
            cv2.fillPoly(z_overlay, [z_arr], z_col)
        cv2.addWeighted(z_overlay, 0.30, canvas, 0.70, 0, dst=canvas)

    # Color consistente por cámara seleccionada.
    cam_color_map: dict[str, tuple[int, int, int]] = {}
    unique_cams = sorted(
        {
            sel.selected_camera_id
            for sel in selections_by_local_id.values()
            if sel.selected_camera_id is not None
        }
    )
    for idx, cid in enumerate(unique_cams):
        cam_color_map[cid] = _CAMERA_PALETTE[idx % len(_CAMERA_PALETTE)]

    s_overlay = canvas.copy()
    items = []
    reliable_count = 0
    unreliable_count = 0
    for space in spaces:
        if space.camera_id != calibration.camera_id:
            continue
        sel = selections_by_local_id.get(space.space_id)
        if sel is not None and sel.has_reliable_camera and sel.selected_camera_id is not None:
            color = cam_color_map[sel.selected_camera_id]
            reliable_count += 1
            tag = f"{space.space_id}: {sel.selected_score:.2f}"
        else:
            color = (40, 40, 210)
            unreliable_count += 1
            tag = f"{space.space_id}: N/A"
        poly_px = transformer.project_polygon_to_canvas(
            space.polygon_normalized, output_size=output_size, camera_id=space.camera_id
        )
        pts_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in poly_px], dtype=np.int32)
        cv2.fillPoly(s_overlay, [pts_arr], color)
        items.append((poly_px, pts_arr, color, tag, sel))

    cv2.addWeighted(s_overlay, 0.38, canvas, 0.62, 0, dst=canvas)
    for poly_px, pts_arr, color, tag, sel in items:
        if sel is not None and not sel.has_reliable_camera:
            _draw_dashed_polygon(canvas, poly_px, color, thickness=2, dash_px=6.0, gap_px=4.0)
        else:
            cv2.polylines(canvas, [pts_arr], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        cx, cy = polygon_center(poly_px)
        (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        _draw_badge(canvas, tag, (int(round(cx - tw / 2)), int(round(cy)) + 4), (255, 255, 255), scale=0.38)

    cam_legend = " | ".join(f"{cid}" for cid in unique_cams) if unique_cams else "ninguna"
    top_bar = _build_bar(
        out_w,
        TOP_BANNER_HEIGHT,
        f"Mapa de seleccion [{calibration.camera_id}] | confiables={reliable_count} | sin_camara={unreliable_count}",
        scale=0.48,
    )
    bottom_bar = _build_bar(
        out_w,
        BOTTOM_LEGEND_HEIGHT,
        f"Camaras: {cam_legend} | Rojo discontinuo: ninguna camara supera el umbral minimo",
        text_color=(225, 225, 225),
        scale=0.42,
    )
    return np.vstack((top_bar, canvas, bottom_bar))


def render_space_comparison_card(
    global_space_id: str,
    evaluations: Sequence[CameraSpaceEvaluation],
    selection: CameraSelectionResult,
    width: int = 860,
) -> np.ndarray:
    """Genera una tarjeta comparativa legible de todas las cámaras que observan un espacio."""
    row_h = 205
    header_h = 62
    footer_h = 46
    num_rows = max(1, len(evaluations))
    height = header_h + num_rows * row_h + footer_h
    card = np.full((height, width, 3), (30, 32, 36), dtype=np.uint8)

    sel_txt = (
        f"Seleccionada: {selection.selected_camera_id} ({selection.selected_score:.2f}, "
        f"{selection.quality_level.value}, conf={selection.selection_confidence.value})"
        if selection.has_reliable_camera and selection.selected_camera_id is not None and selection.selected_score is not None
        else f"Sin camara confiable ({selection.quality_level.value})"
    )
    cv2.putText(card, f"Espacio: {global_space_id}", (18, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(card, sel_txt, (18, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 235, 130) if selection.has_reliable_camera else (80, 140, 255), 1, cv2.LINE_AA)
    cv2.line(card, (16, header_h - 4), (width - 16, header_h - 4), (70, 74, 82), 1)

    metrics_spec = (
        ("Visibilidad", "visibility_score"),
        ("Oclusion", "occlusion_score"),
        ("Perspectiva", "perspective_score"),
        ("Calidad img", "image_quality_score"),
        ("Estabilidad", "temporal_stability_score"),
    )

    for idx, ev in enumerate(sorted(evaluations, key=lambda e: -e.overall_score)):
        y0 = header_h + idx * row_h + 12
        is_winner = selection.selected_camera_id == ev.camera_id and selection.selected_local_space_id == ev.local_space_id
        border_col = (70, 220, 100) if is_winner else (75, 80, 90)
        cv2.rectangle(card, (16, y0), (width - 16, y0 + row_h - 20), (42, 45, 52), -1)
        cv2.rectangle(card, (16, y0), (width - 16, y0 + row_h - 20), border_col, 2 if is_winner else 1)

        title = (
            f"{ev.camera_id} / {ev.local_space_id}  |  score={ev.overall_score:.2f}  "
            f"[{ev.quality_level.value}]  |  FOV={ev.visibility.fov_visible_ratio * 100:.0f}%  "
            f"Efectiva={ev.visibility.effective_visible_ratio_mean * 100:.0f}%"
        )
        cv2.putText(card, title, (28, y0 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        bar_x = 148
        bar_w = 310
        for m_i, (label, attr) in enumerate(metrics_spec):
            val = float(getattr(ev, attr))
            by = y0 + 44 + m_i * 22
            cv2.putText(card, label, (28, by + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 210, 215), 1, cv2.LINE_AA)
            cv2.rectangle(card, (bar_x, by), (bar_x + bar_w, by + 13), (62, 66, 74), -1)
            fill_w = int(round(bar_w * max(0.0, min(1.0, val))))
            bar_col = (70, 205, 90) if val >= 0.75 else ((40, 210, 245) if val >= 0.50 else (50, 120, 245))
            cv2.rectangle(card, (bar_x, by), (bar_x + fill_w, by + 13), bar_col, -1)
            cv2.putText(card, f"{val:.2f}", (bar_x + bar_w + 10, by + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)

        # Panel derecho: motivos y limitaciones.
        rx = 520
        ry = y0 + 48
        cv2.putText(card, "Motivos:", (rx, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (120, 230, 140), 1, cv2.LINE_AA)
        for r_txt in ev.reasons[:2]:
            ry += 17
            cv2.putText(card, f"+ {r_txt[:42]}", (rx, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (220, 225, 220), 1, cv2.LINE_AA)
        ry += 22
        cv2.putText(card, "Limitaciones:", (rx, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (90, 180, 255), 1, cv2.LINE_AA)
        for l_txt in (ev.limitations[:2] or ("ninguna relevante",)):
            ry += 17
            cv2.putText(card, f"- {l_txt[:42]}", (rx, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (215, 215, 220), 1, cv2.LINE_AA)

        if ev.camera_general_quality is not None:
            gq = ev.camera_general_quality
            gtxt = f"Fuente: {gq.resolution[0]}x{gq.resolution[1]} | Lap={gq.frame_sharpness_mean:.0f} | Brillo={gq.frame_brightness_mean:.0f} | Muestras={gq.samples_evaluated}"
            cv2.putText(card, gtxt, (28, y0 + row_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (180, 185, 195), 1, cv2.LINE_AA)

    margin_txt = f"Margen sobre 2da: +{selection.margin_over_second:.2f}" if selection.margin_over_second is not None else "Unica camara elegible para este espacio"
    cv2.putText(card, f"{margin_txt}  |  Nota: pesos iniciales configurables (hipotesis).", (18, height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 195, 205), 1, cv2.LINE_AA)
    return card
