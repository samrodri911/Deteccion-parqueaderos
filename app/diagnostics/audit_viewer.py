"""Visualizador de auditoría multicapa y láminas comparativas de 7 paneles (Etapa 1)."""

from __future__ import annotations

import textwrap
from typing import Any

import cv2
import numpy as np

from app.diagnostics.models import SpaceGeometryAuditRecord
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.spatial_analyzer import polygon_center

_STATUS_COLOR = {
    "FREE": (60, 205, 85),
    "OCCUPIED": (55, 65, 235),
    "UNKNOWN": (35, 195, 250),
}


def _put_wrapped(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    max_chars: int = 50,
    line_h: int = 19,
    scale: float = 0.44,
    color: tuple[int, int, int] = (232, 236, 240),
) -> int:
    for line in textwrap.wrap(text, width=max_chars) or [""]:
        cv2.putText(canvas, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += line_h
    return y


def _draw_panel_box(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    title: str,
    accent: tuple[int, int, int] = (110, 175, 255),
) -> None:
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (34, 38, 46), -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (78, 86, 100), 1)
    cv2.rectangle(canvas, (x, y), (x + w, y + 28), (44, 50, 62), -1)
    cv2.putText(canvas, title, (x + 10, y + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, accent, 1, cv2.LINE_AA)


def _crop_space_roi(
    image: np.ndarray,
    space_px: list[tuple[float, float]],
    target_w: int,
    target_h: int,
    pad_ratio: float = 1.4,
) -> tuple[np.ndarray, float, float, float, float]:
    h, w = image.shape[:2]
    xs = [p[0] for p in space_px]
    ys = [p[1] for p in space_px]
    bw = max(30.0, max(xs) - min(xs))
    bh = max(30.0, max(ys) - min(ys))
    cx = (min(xs) + max(xs)) / 2.0
    cy = (min(ys) + max(ys)) / 2.0
    half_w = max(bw * pad_ratio, bh * pad_ratio * (target_w / max(1, target_h)))
    half_h = max(bh * pad_ratio, bw * pad_ratio * (target_h / max(1, target_w)))
    x1 = max(0, int(round(cx - half_w)))
    y1 = max(0, int(round(cy - half_h)))
    x2 = min(w, int(round(cx + half_w)))
    y2 = min(h, int(round(cy + half_h)))
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        crop = image
        x1, y1, x2, y2 = 0, 0, w, h
    resized = cv2.resize(crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sx = target_w / max(1.0, x2 - x1)
    sy = target_h / max(1.0, y2 - y1)
    return resized, float(x1), float(y1), sx, sy


def render_multilayer_frame_audit(
    image: np.ndarray,
    geom: CameraGeometryConfig,
    frame_trace: dict[str, Any],
) -> np.ndarray:
    """Renderiza todas las capas diagnósticas sobre el fotograma original."""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    overlay = canvas.copy()

    # Capa 1: Zonas (AMBIGUOUS_AREA / OBSTACLE)
    for z in geom.zones:
        z_px = z.to_pixel_polygon((w, h))
        z_arr = np.asarray([(int(round(x)), int(round(y))) for x, y in z_px], dtype=np.int32)
        if z.zone_type.value == "obstacle":
            cv2.fillPoly(overlay, [z_arr], (40, 40, 200))
        elif z.zone_type.value == "ambiguous_area":
            cv2.fillPoly(overlay, [z_arr], (40, 180, 220))
    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, dst=canvas)

    # Capa 2: Envolvente convexa de calibración (cian)
    if geom.calibration is not None:
        hull_pts = np.asarray(
            [(int(round(x * w)), int(round(y * h))) for x, y in geom.calibration.image_points_normalized],
            dtype=np.int32,
        )
        hull = cv2.convexHull(hull_pts)
        cv2.polylines(canvas, [hull], True, (255, 220, 40), 2, cv2.LINE_AA)

    # Capa 3: Polígonos de espacios y estado final
    spaces_tr = frame_trace["spaces"]
    for sp in geom.spaces:
        st_tr = spaces_tr[sp.space_id]
        col = _STATUS_COLOR.get(st_tr["final_status"], (200, 200, 200))
        px = sp.to_pixel_polygon((w, h))
        arr = np.asarray([(int(round(x)), int(round(y))) for x, y in px], dtype=np.int32)
        cv2.polylines(canvas, [arr], True, col, 2, cv2.LINE_AA)
        cx, cy = polygon_center(px)
        tag = f"{sp.space_id}[{st_tr['final_status'][0]}]{st_tr['final_confidence']:.2f}"
        cv2.putText(canvas, tag, (int(cx) - 24, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    # Capa 4: Detecciones diagnósticas [0.10, 0.25) (gris punteado)
    for d in frame_trace.get("low_conf_only_detections", []):
        x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (170, 170, 170), 1)
        cv2.putText(canvas, f"LOW:{d['confidence']:.2f}", (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (200, 200, 200), 1)

    # Capa 5: Detecciones producción sin track (naranja)
    for d in frame_trace.get("untracked_prod_detections", []):
        x1, y1, x2, y2 = (int(round(v)) for v in d["bbox"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 165, 255), 2)
        cv2.putText(canvas, f"NOTRK:{d['confidence']:.2f}", (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 190, 255), 1)

    # Capa 6: Tracks activos + bottom_center
    for tv in frame_trace.get("active_tracks", []):
        x1, y1, x2, y2 = (int(round(v)) for v in tv["bbox"])
        bx, by = (int(round(v)) for v in tv["bottom_center"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (80, 235, 255), 1)
        cv2.circle(canvas, (bx, by), 4, (0, 0, 255), -1)
        cv2.putText(canvas, f"#{tv['track_id']} {tv['confidence']:.2f}", (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (80, 235, 255), 1)

    c = frame_trace["counts"]
    bar = np.full((34, w, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(
        bar,
        f"AUDITORIA MULTICAPA [{geom.camera_id}] f={frame_trace['frame_id']} t={frame_trace['timestamp_s']:.1f}s | "
        f"prod_det={c['prod_detections']} untracked={c['untracked_prod_detections']} low_0.10={c['low_conf_only_detections']} "
        f"active_trk={c['active_tracks']} lost={c['lost_tracks']}",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46 if w >= 1100 else 0.36,
        (240, 244, 248),
        1,
        cv2.LINE_AA,
    )
    leg = np.full((26, w, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(
        leg,
        "Cian hull: region calibrada | Gris: YOLO [0.10,0.25) | Naranja: YOLO >=0.25 SIN TRACK | Celeste: Track ACTIVE + punto rojo bottom_center | Verde/Rojo/Ambar: [F]/[O]/[?]",
        (10, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38 if w >= 1100 else 0.30,
        (210, 215, 220),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((bar, canvas, leg))


def render_seven_panel_case_comparison(
    image: np.ndarray,
    geom: CameraGeometryConfig,
    frame_trace: dict[str, Any],
    space_id: str,
    geom_audit: SpaceGeometryAuditRecord,
    annotation: dict[str, Any],
    diagnosis: dict[str, Any],
) -> np.ndarray:
    """Genera una lámina comparativa de 7 paneles (1600×980) para un caso auditado."""
    W, H = 1600, 980
    canvas = np.full((H, W, 3), (20, 22, 28), dtype=np.uint8)
    sp = next(s for s in geom.spaces if s.space_id == space_id)
    h, w = image.shape[:2]
    sp_px = sp.to_pixel_polygon((w, h))
    sp_trace = frame_trace["spaces"][space_id]

    # Header
    match_ok = diagnosis["match"]
    h_col = (70, 220, 100) if match_ok else (70, 90, 245)
    title = (
        f"CASO AUDITADO: {geom.camera_id}:{space_id} | f={frame_trace['frame_id']} (t={frame_trace['timestamp_s']:.1f}s) | "
        f"GT={annotation['manual_status']} vs PRED={sp_trace['final_status']} ({sp_trace['final_confidence']:.2f}) | "
        f"{'COINCIDE' if match_ok else diagnosis['error_type'].upper()}"
    )
    cv2.rectangle(canvas, (0, 0), (W, 50), (28, 32, 40), -1)
    cv2.putText(canvas, title, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, h_col, 2, cv2.LINE_AA)

    # Row 1: Panels 1, 2, 3 (each 510×320)
    pw, ph, gap = 512, 320, 14
    y_r1 = 64
    xs_r1 = [18, 18 + pw + gap, 18 + 2 * (pw + gap)]

    # Panel 1: Original + foco + referencia manual
    _draw_panel_box(canvas, xs_r1[0], y_r1, pw, ph, "1. Original + Referencia manual")
    crop1, ox, oy, sx, sy = _crop_space_roi(image, sp_px, pw - 12, ph - 82)
    pts1 = np.asarray([(int((px - ox) * sx), int((py - oy) * sy)) for px, py in sp_px], dtype=np.int32)
    cv2.polylines(crop1, [pts1], True, (255, 255, 0), 2, cv2.LINE_AA)
    canvas[y_r1 + 34 : y_r1 + 34 + (ph - 82), xs_r1[0] + 6 : xs_r1[0] + 6 + (pw - 12)] = crop1
    _put_wrapped(
        canvas,
        f"GT={annotation['manual_status']} | vis={annotation['space_visibility']} | ocl={annotation['has_occlusion']} | {annotation['notes'][:60]}",
        xs_r1[0] + 10, y_r1 + ph - 30, max_chars=66, scale=0.38, color=(255, 235, 130),
    )

    # Panel 2: YOLO + ByteTrack
    _draw_panel_box(canvas, xs_r1[1], y_r1, pw, ph, "2. Deteccion YOLO + Seguimiento ByteTrack")
    crop2, ox2, oy2, sx2, sy2 = _crop_space_roi(image, sp_px, pw - 12, ph - 82)
    for d in sp_trace.get("low_conf_only_hits", []):
        bx1, by1, bx2, by2 = d["bbox"]
        cv2.rectangle(crop2, (int((bx1 - ox2) * sx2), int((by1 - oy2) * sy2)), (int((bx2 - ox2) * sx2), int((by2 - oy2) * sy2)), (180, 180, 180), 1)
    for d in sp_trace.get("untracked_prod_hits", []):
        bx1, by1, bx2, by2 = d["bbox"]
        cv2.rectangle(crop2, (int((bx1 - ox2) * sx2), int((by1 - oy2) * sy2)), (int((bx2 - ox2) * sx2), int((by2 - oy2) * sy2)), (0, 165, 255), 2)
    for tv in frame_trace.get("active_tracks", []):
        bx1, by1, bx2, by2 = tv["bbox"]
        rx1, ry1 = int((bx1 - ox2) * sx2), int((by1 - oy2) * sy2)
        rx2, ry2 = int((bx2 - ox2) * sx2), int((by2 - oy2) * sy2)
        if rx2 < 0 or ry2 < 0 or rx1 > pw or ry1 > ph:
            continue
        cv2.rectangle(crop2, (rx1, ry1), (rx2, ry2), (80, 235, 255), 2)
        cv2.putText(crop2, f"#{tv['track_id']} {tv['confidence']:.2f}", (max(2, rx1), max(14, ry1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 235, 255), 1)
    canvas[y_r1 + 34 : y_r1 + 34 + (ph - 82), xs_r1[1] + 6 : xs_r1[1] + 6 + (pw - 12)] = crop2
    _put_wrapped(
        canvas,
        f"act_ev={len(sp_trace['vehicle_evidences'])} | sin_track={len(sp_trace['untracked_prod_hits'])} | low_0.10={len(sp_trace['low_conf_only_hits'])}",
        xs_r1[1] + 10, y_r1 + ph - 30, max_chars=66, scale=0.38, color=(190, 235, 255),
    )

    # Panel 3: Geometría / Calibración / Zonas
    _draw_panel_box(canvas, xs_r1[2], y_r1, pw, ph, "3. Geometria, Calibracion y Zonas")
    yy = y_r1 + 52
    for line in (
        f"Categoria: {geom_audit.primary_category.value}",
        f"Impacto ocupacion: {geom_audit.occupancy_impact.value}",
        f"Precision poligono img: {geom_audit.image_polygon_accuracy}",
        f"Validez homografia: {geom_audit.homography_projection_validity}",
        f"Fiabilidad coords plano: {geom_audit.transformed_coords_reliability}",
        f"Dentro hull cal: {'SI' if geom_audit.inside_calibration_hull else 'NO'} (dist={geom_audit.normalized_distance_to_hull:.2f})",
        f"Area: {geom_audit.pixel_area:.0f} px2 | Lado min: {geom_audit.min_side_px:.1f} px | Fore: {geom_audit.foreshortening_ratio:.2f}",
        f"Escala plano vs mediana: {geom_audit.plane_area_ratio_vs_median:.2f}x",
        f"Solapamiento max vecino: {geom_audit.max_neighbor_overlap_pct:.1f}%",
        f"Conflictos zona: {', '.join(geom_audit.zone_conflicts) or 'ninguno'}",
    ):
        yy = _put_wrapped(canvas, line, xs_r1[2] + 12, yy, max_chars=60, line_h=20, scale=0.40)

    # Row 2: Panels 4, 5, 6 (each 512×320)
    y_r2 = y_r1 + ph + gap
    _draw_panel_box(canvas, xs_r1[0], y_r2, pw, ph, "4. Relacion Vehiculo-Espacio + 5 pts contacto")
    crop4, ox4, oy4, sx4, sy4 = _crop_space_roi(image, sp_px, pw - 12, ph - 82)
    pts4 = np.asarray([(int((px - ox4) * sx4), int((py - oy4) * sy4)) for px, py in sp_px], dtype=np.int32)
    cv2.polylines(crop4, [pts4], True, (255, 255, 255), 2, cv2.LINE_AA)
    for ev in sp_trace.get("vehicle_evidences", []):
        for cp in ev.get("contact_points", []):
            ix, iy = cp["image_point"]
            ccol = (50, 230, 80) if cp["inside_space"] else (50, 60, 240)
            cv2.circle(crop4, (int((ix - ox4) * sx4), int((iy - oy4) * sy4)), 5, ccol, -1)
    canvas[y_r2 + 34 : y_r2 + 34 + (ph - 82), xs_r1[0] + 6 : xs_r1[0] + 6 + (pw - 12)] = crop4
    _put_wrapped(
        canvas,
        "Verde: punto contacto DENTRO del poligono proyectado | Rojo: FUERA",
        xs_r1[0] + 10, y_r2 + ph - 30, max_chars=66, scale=0.38, color=(210, 230, 210),
    )

    # Panel 5: Visibilidad Fase 4
    _draw_panel_box(canvas, xs_r1[1], y_r2, pw, ph, "5. Evaluacion de Visibilidad (Fase 4)")
    yy = y_r2 + 52
    for line in (
        f"Score global Fase 4: {sp_trace['p4_overall_score']:.3f} ({sp_trace['p4_quality_level']})",
        f"Area efectiva: {sp_trace['p4_pixel_area']:.0f} px2 (lado min={sp_trace['p4_min_side_px']:.1f} px)",
        f"Compresion perspectiva: {sp_trace['p4_foreshortening']:.3f}",
        f"Visibilidad estatica (sin din.): {sp_trace['static_visible_ratio'] * 100:.1f}%",
        f"Oclusion dinamica (frame actual): {sp_trace['dynamic_occluded_ratio'] * 100:.1f}%",
        f"Visibilidad efectiva instantanea: {sp_trace['instant_effective_visible_ratio'] * 100:.1f}%",
        f"Elegible para FREE (neg_eligible): {'SI' if sp_trace['negative_evidence_eligible'] else 'NO'}",
    ):
        yy = _put_wrapped(canvas, line, xs_r1[1] + 12, yy, max_chars=60, line_h=24, scale=0.42)

    # Panel 6: Evidencias y Memoria Fase 5
    _draw_panel_box(canvas, xs_r1[2], y_r2, pw, ph, "6. Evidencias y Estabilizador (Fase 5)")
    yy = y_r2 + 52
    mem = sp_trace.get("stabilizer_memory") or {}
    lines6 = [
        f"Instant status: {sp_trace['instant_status']} | occ_ev={sp_trace['occupied_evidence']:.2f} | free_ev={sp_trace['free_evidence']:.2f}",
        f"EMA occ={mem.get('ema_occ', 0.0):.2f} | EMA free={mem.get('ema_free', 0.0):.2f}",
        f"Racha occ={mem.get('occ_streak_frames', 0)}f | Racha free={mem.get('free_streak_frames', 0)}f",
        f"Last reliable ts: {mem.get('last_reliable_timestamp')}",
        "--- Vehiculos evaluados ---",
    ]
    for ev in sp_trace.get("vehicle_evidences", [])[:4]:
        lines6.append(
            f"#{ev['track_id']} {ev['role']} assoc={ev['association_score']:.2f} c={ev['contact_inside_ratio']:.2f} ov={ev['bbox_overlap_ratio']:.2f}"
        )
    if not sp_trace.get("vehicle_evidences"):
        lines6.append("(ningun track activo asociado a este espacio)")
    for line in lines6:
        yy = _put_wrapped(canvas, line, xs_r1[2] + 12, yy, max_chars=62, line_h=22, scale=0.39)

    # Row 3: Panel 7 (full width decision & root cause)
    y_r3 = y_r2 + ph + gap
    _draw_panel_box(canvas, 18, y_r3, W - 36, H - y_r3 - 18, "7. Decision Final vs Referencia Manual y Atribucion de Causas", accent=h_col)
    yy = y_r3 + 56
    _put_wrapped(
        canvas,
        f"GT manual: {annotation['manual_status']}   |   Prediccion sistema: {sp_trace['final_status']} (conf={sp_trace['final_confidence']:.2f})   |   Resultado: {'COINCIDE' if match_ok else 'ERROR (' + diagnosis['error_type'] + ')'}",
        34, yy, max_chars=140, scale=0.52, color=h_col,
    )
    yy += 38
    _put_wrapped(
        canvas,
        f"Causa primaria: {diagnosis['primary_cause']}    |    Causa secundaria: {diagnosis['secondary_cause'] or 'ninguna'}",
        34, yy, max_chars=140, scale=0.50, color=(255, 225, 130),
    )
    yy += 36
    _put_wrapped(
        canvas,
        f"Evidencia tecnica: {diagnosis['explanation']}",
        34, yy, max_chars=140, scale=0.45, color=(232, 236, 240),
    )
    yy += 46
    _put_wrapped(
        canvas,
        f"Razones estado Fase 5: {' ; '.join(sp_trace.get('state_reasons', [])[:4])}",
        34, yy, max_chars=145, scale=0.40, color=(190, 200, 215),
    )
    return canvas
