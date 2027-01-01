"""Interfaz visual moderna del Asistente Paso a Paso de Configuración de Parqueaderos.

Diseño UX/UI v2 (ratón-primero, sin jerga técnica en la vista principal):
- Cabecera (48 px): nombre de cámara y progreso de los 5 pasos.
- Lienzo central protagonista (≥ 72 % del área en pasos 1, 3, 4 y 5) con
  preservación exacta de la relación de aspecto del video.
- Panel lateral derecho contextual (284 px): máximo 4 acciones principales +
  sección colapsable «▸ Herramientas avanzadas».
- Barra inferior (48 px): Deshacer, Rehacer, estado del último cambio y
  navegación Anterior / Continuar.
- Renderizado UTF-8 con Pillow cacheado (nunca convierte el frame completo a PIL).
"""

import logging
import math
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from app.geometry.assistant_session import (
    AssistantSession,
    AssistantStage,
    EditingTool,
)
from app.geometry.parking_space import SpaceOrigin, ValidationSeverity, ZoneType
from app.geometry.projective_tools import SmartProjectiveQuad
from app.geometry.row_detector import RowReadinessStatus
from app.visualization.ui_widgets import (
    BG_APP,
    BG_BAR,
    BG_CANVAS_LETTERBOX,
    BG_CARD,
    BG_PANEL,
    BORDER_SUBTLE,
    COLOR_ACCENT,
    COLOR_ERR,
    COLOR_OK,
    COLOR_WARN,
    COLOR_ZONE_EXCL,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    CanvasViewportLayout,
    ConfirmationPrompt,
    HitBoxRegistry,
    UIButton,
    compute_canvas_layout,
    draw_button,
    draw_confirmation_modal,
    draw_rounded_rect,
    draw_text_utf8,
    draw_tooltip,
    draw_wrapped_text,
)
from app.visualization.viewport import Viewport2D
from app.visualization.wizard_copy import (
    CALIBRATION_EDGE_LABELS,
    HANDLE_HINTS,
    STEP_COPY,
    TOOLTIPS,
    describe_row_status,
    describe_space_review_reason,
)

logger = logging.getLogger(__name__)

_STAGES_ORDER: tuple[AssistantStage, ...] = (
    AssistantStage.STAGE_1_PARKING_AREA,
    AssistantStage.STAGE_2_CALIBRATION,
    AssistantStage.STAGE_3_ROW_DETECTION,
    AssistantStage.STAGE_4_SPACE_EDITING,
    AssistantStage.STAGE_5_REVIEW_AND_SAVE,
)


def _row_color(status: RowReadinessStatus) -> tuple[int, int, int]:
    if status == RowReadinessStatus.READY_TO_ACCEPT:
        return COLOR_OK
    if status == RowReadinessStatus.NEEDS_REVIEW:
        return COLOR_WARN
    return COLOR_ERR


def _mid_pt(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
    return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))


def _draw_handle_circle(
    img: np.ndarray,
    pt: tuple[float, float],
    color_bgr: tuple[int, int, int] = COLOR_ACCENT,
    radius: int = 9,
) -> None:
    cx, cy = int(round(pt[0])), int(round(pt[1]))
    cv2.circle(img, (cx, cy), radius, (248, 250, 252), -1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), radius, color_bgr, 2, cv2.LINE_AA)


def _draw_edge_pill(
    img: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color_bgr: tuple[int, int, int] = COLOR_ACCENT,
) -> tuple[float, float]:
    mx, my = _mid_pt(p0, p1)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return (mx, my)
    ux, uy = dx / length, dy / length
    half = 11.0
    a = (int(round(mx - ux * half)), int(round(my - uy * half)))
    b = (int(round(mx + ux * half)), int(round(my + uy * half)))
    cv2.line(img, a, b, (248, 250, 252), 7, cv2.LINE_AA)
    cv2.line(img, a, b, color_bgr, 3, cv2.LINE_AA)
    return (mx, my)


class VisualAnnotationAssistant:
    """Asistente interactivo paso a paso conectado a ``AssistantSession``."""

    def __init__(
        self,
        session: AssistantSession,
        *,
        window_name: str = "Asistente de Configuración de Parqueaderos",
    ) -> None:
        self.session = session
        self.window_name = window_name
        self.viewport = Viewport2D(session.width, session.height)
        self.registry = HitBoxRegistry()
        self.layout: CanvasViewportLayout = compute_canvas_layout(
            session.width,
            session.height,
            split_view_enabled=session.split_view_enabled,
        )

        # Estado visual y de interacción con el ratón.
        self._hover_screen_pt: tuple[int, int] | None = None
        self._hover_hint: str = ""
        self._drag_kind: str | None = None
        self._drag_payload: object = None
        self._drag_start_img: tuple[float, float] | None = None
        self._drag_current_img: tuple[float, float] | None = None
        self._pan_last_screen: tuple[int, int] | None = None

        # Sub-flujos guiados sin jerga.
        self._step1_mode: str = "adjust"  # "adjust" | "move" | "add_excl" | "add_area"
        self._step2_diagonal: bool = False
        self._manual_row_step: int = 0  # 0=off, 1=frente, 2=fondo
        self._manual_row_front: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._manual_row_preview_back: tuple[tuple[float, float], tuple[float, float]] | None = None
        self._stage4_click_action: str | None = None  # "split_div" | "merge_div"
        self._show_discarded_rows: bool = False
        self._show_detected_lines: bool = False
        self._modal: ConfirmationPrompt | None = None
        self._pending_modal_action: tuple[str, object] | None = None
        self._last_canvas: np.ndarray | None = None

    def _screen_to_image(self, sx: float, sy: float) -> tuple[float, float] | None:
        return self.layout.screen_to_image(sx, sy, self.viewport)

    def _all_spaces_for_hit_test(self) -> list[tuple[str, list[tuple[float, float]]]]:
        res = self.session.resolution
        items: list[tuple[str, list[tuple[float, float]]]] = []
        for sp in self.session.accepted_spaces:
            items.append((sp.space_id, sp.to_pixel_polygon(res)))
        for p in self.session.all_pending_proposals:
            items.append((p.space.space_id, p.space.to_pixel_polygon(res)))
        return items

    def _selected_space_polygon_px(self) -> list[tuple[float, float]] | None:
        sid = self.session.selected_space_id
        if sid is None:
            return None
        for item_id, pts in self._all_spaces_for_hit_test():
            if item_id == sid:
                return pts
        return None

    # ------------------------------------------------------------------
    # Renderizado de overlays sobre el fotograma original
    # ------------------------------------------------------------------
    def _draw_main_overlay(self) -> np.ndarray:
        frame = self.session.image.copy()
        s = self.session
        res = s.resolution

        # Líneas detectadas (solo bajo Avanzadas).
        if self._show_detected_lines:
            for seg in s.line_result.segments:
                cv2.line(
                    frame,
                    (int(seg.p1_px[0]), int(seg.p1_px[1])),
                    (int(seg.p2_px[0]), int(seg.p2_px[1])),
                    (255, 200, 90),
                    1,
                    cv2.LINE_AA,
                )

        # PASO 1: oscurecimiento exterior (scrim) + asas claras + exclusiones.
        if s.stage == AssistantStage.STAGE_1_PARKING_AREA:
            mask = np.zeros((s.height, s.width), dtype=np.uint8)
            for roi in s.all_search_rois:
                if len(roi.polygon_normalized) >= 3:
                    pts = np.asarray(roi.to_pixel_polygon(res), dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 255)
            outside = mask == 0
            frame[outside] = (frame[outside].astype(np.float32) * 0.45).astype(np.uint8)

            # Zonas excluidas dentro de la vista.
            for z in s.zones:
                zpts = np.asarray(z.to_pixel_polygon(res), dtype=np.int32)
                ov = frame.copy()
                cv2.fillPoly(ov, [zpts], COLOR_ZONE_EXCL)
                cv2.addWeighted(ov, 0.34, frame, 0.66, 0.0, frame)
                cv2.polylines(frame, [zpts], True, COLOR_ZONE_EXCL, 2, cv2.LINE_AA)
                cx, cy = int(np.mean(zpts[:, 0])), int(np.mean(zpts[:, 1]))
                draw_text_utf8(frame, "⊘ Sin parqueo", cx, cy - 8, size=13, bold=True, color_bgr=TEXT_PRIMARY, align="center")

            # Polígono principal + asas grandes de esquina, lado y centro.
            if s.search_roi is not None and len(s.search_roi.polygon_normalized) >= 3:
                rpts = s.search_roi.to_pixel_polygon(res)
                arr = np.asarray(rpts, dtype=np.int32)
                cv2.polylines(frame, [arr], True, COLOR_ACCENT, 3, cv2.LINE_AA)
                for i in range(len(rpts)):
                    _draw_edge_pill(frame, rpts[i], rpts[(i + 1) % len(rpts)], COLOR_ACCENT)
                for vx, vy in rpts:
                    _draw_handle_circle(frame, (vx, vy), COLOR_ACCENT, radius=10)
                cx = sum(p[0] for p in rpts) / len(rpts)
                cy = sum(p[1] for p in rpts) / len(rpts)
                _draw_handle_circle(frame, (cx, cy), COLOR_WARN, radius=12)
                draw_text_utf8(frame, "Mover", int(cx), int(cy) + 16, size=12, bold=True, color_bgr=TEXT_PRIMARY, align="center")

            # Áreas adicionales.
            for eroi in s.extra_search_rois:
                epts = np.asarray(eroi.to_pixel_polygon(res), dtype=np.int32)
                cv2.polylines(frame, [epts], True, COLOR_OK, 2, cv2.LINE_AA)

            # Vista previa de arrastre en Paso 1.
            if self._drag_kind in ("add_excl_rect", "add_area_rect") and self._drag_start_img and self._drag_current_img:
                x1, y1 = self._drag_start_img
                x2, y2 = self._drag_current_img
                col = COLOR_ZONE_EXCL if self._drag_kind == "add_excl_rect" else COLOR_OK
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, 2, cv2.LINE_AA)

        # PASO 2: rejilla con etiquetas Fondo / Derecha / Frente / Izquierda.
        elif s.stage == AssistantStage.STAGE_2_CALIBRATION and s.calibration_grid is not None:
            grid = s.calibration_grid
            for p1, p2 in grid.project_grid_lines(nx=8, ny=6):
                cv2.line(
                    frame,
                    (int(round(p1[0])), int(round(p1[1]))),
                    (int(round(p2[0])), int(round(p2[1]))),
                    (118, 224, 152),
                    1,
                    cv2.LINE_AA,
                )
            q = grid.initial_proposal.quad_px if s.compare_before_calibration else grid.quad_px
            col_q = COLOR_WARN if grid.abstained else COLOR_OK
            q_arr = np.asarray(q, dtype=np.int32)
            cv2.polylines(frame, [q_arr], True, col_q, 3, cv2.LINE_AA)
            for i in range(4):
                p0, p1 = q[i], q[(i + 1) % 4]
                mx, my = _draw_edge_pill(frame, p0, p1, col_q)
                lbl = CALIBRATION_EDGE_LABELS[i]
                tw, th = draw_text_utf8(frame, lbl, int(mx), int(my) - 24, size=13, bold=True, color_bgr=TEXT_PRIMARY, align="center")
                _ = (tw, th)
            for qx, qy in q:
                _draw_handle_circle(frame, (qx, qy), col_q, radius=10)
            if s.compare_before_calibration:
                draw_rounded_rect(frame, (18, 56, 305, 88), (22, 26, 32), COLOR_WARN, alpha=0.9)
                draw_text_utf8(frame, "Mostrando: ajuste automático inicial", 30, 62, size=13, bold=True, color_bgr=COLOR_WARN)

        # PASO 3: filas como tarjetas seleccionables con motivo humano y asas.
        elif s.stage == AssistantStage.STAGE_3_ROW_DETECTION and s.row_detection is not None:
            for row in s.row_detection.rows:
                active = row.row_id in s.active_row_ids
                is_sel = row.row_id == s.selected_row_id
                if not active and not self._show_discarded_rows and not is_sel:
                    continue
                col = COLOR_ACCENT if is_sel else (_row_color(row.readiness) if active else (112, 118, 128))
                f0, f1 = row.front_rail_px
                b0, b1 = row.back_rail_px
                band = np.asarray([f0, f1, b1, b0], dtype=np.int32)
                ov = frame.copy()
                cv2.fillPoly(ov, [band], col)
                cv2.addWeighted(ov, 0.28 if is_sel else (0.20 if active else 0.08), frame, 0.72 if is_sel else (0.80 if active else 0.92), 0.0, frame)
                cv2.polylines(frame, [band], True, col, 3 if is_sel else 2, cv2.LINE_AA)
                cx = int(0.25 * (f0[0] + f1[0] + b0[0] + b1[0]))
                cy = int(0.25 * (f0[1] + f1[1] + b0[1] + b1[1]))
                icon, _short, _reason = describe_row_status(row)
                lbl = f"{icon} {row.row_id} ({row.estimated_stall_count} plazas)"
                draw_text_utf8(frame, lbl, cx, cy - 10, size=14, bold=True, color_bgr=TEXT_PRIMARY, align="center")
                if is_sel:
                    for pt in (f0, f1, b0, b1):
                        _draw_handle_circle(frame, pt, COLOR_ACCENT, radius=9)
                    _draw_edge_pill(frame, f0, f1, COLOR_ACCENT)
                    _draw_edge_pill(frame, b0, b1, COLOR_ACCENT)

            # Vista previa de creación manual en 2 trazos.
            if self._manual_row_front is not None:
                f0, f1 = self._manual_row_front
                cv2.line(frame, (int(f0[0]), int(f0[1])), (int(f1[0]), int(f1[1])), COLOR_ACCENT, 3, cv2.LINE_AA)
                _draw_handle_circle(frame, f0, COLOR_ACCENT, 8)
                _draw_handle_circle(frame, f1, COLOR_ACCENT, 8)
                if self._manual_row_preview_back is not None:
                    b0, b1 = self._manual_row_preview_back
                    band = np.asarray([f0, f1, b1, b0], dtype=np.int32)
                    ov = frame.copy()
                    cv2.fillPoly(ov, [band], COLOR_ACCENT)
                    cv2.addWeighted(ov, 0.22, frame, 0.78, 0.0, frame)
                    cv2.polylines(frame, [band], True, COLOR_ACCENT, 2, cv2.LINE_AA)

        # PASOS 4 y 5: plazas con código semántico + edición directa unificada.
        elif s.stage in (AssistantStage.STAGE_4_SPACE_EDITING, AssistantStage.STAGE_5_REVIEW_AND_SAVE):
            buckets = s.classify_save_buckets()
            review_ids = {p.space.space_id for p in buckets["review"]}
            conflict_ids = {p.space.space_id for p in buckets["conflicts"]}

            for sid, pts_px in self._all_spaces_for_hit_test():
                pts = np.asarray(pts_px, dtype=np.int32)
                is_sel = sid == s.selected_space_id
                if sid in conflict_ids:
                    col = COLOR_ERR
                    prefix = "✕ "
                elif sid in review_ids:
                    col = COLOR_WARN
                    prefix = "! "
                else:
                    col = COLOR_OK
                    prefix = "✓ "
                if is_sel:
                    col = COLOR_ACCENT
                cv2.polylines(frame, [pts], True, col, 3 if is_sel else 2, cv2.LINE_AA)
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                draw_text_utf8(frame, f"{prefix}{sid}", cx, cy - 8, size=12, bold=is_sel, color_bgr=TEXT_PRIMARY, align="center")

                # Si está seleccionada en Paso 4 -> dibujar 4 esquinas y 4 lados arrastrables.
                if is_sel and s.stage == AssistantStage.STAGE_4_SPACE_EDITING:
                    for i in range(len(pts_px)):
                        _draw_edge_pill(frame, pts_px[i], pts_px[(i + 1) % len(pts_px)], COLOR_ACCENT)
                    for vx, vy in pts_px:
                        _draw_handle_circle(frame, (vx, vy), COLOR_ACCENT, radius=8)

            # Asas discretas en divisores compartidos (Paso 4).
            if s.stage == AssistantStage.STAGE_4_SPACE_EDITING:
                for row in s.editable_rows:
                    for i in range(len(row.divider_cuts)):
                        pf, pb = row.divider_endpoints_px(i)
                        mid = _mid_pt(pf, pb)
                        cv2.circle(frame, (int(mid[0]), int(mid[1])), 5, (245, 248, 252), -1, cv2.LINE_AA)
                        cv2.circle(frame, (int(mid[0]), int(mid[1])), 5, COLOR_OK, 2, cv2.LINE_AA)

            # Vista previa de creación de plaza manual / propagación.
            if self._drag_kind == "smart_quad" and self._drag_start_img and self._drag_current_img:
                vp1 = s.line_result.families[0].vanishing_point_homog if len(s.line_result.families) >= 1 else None
                vp2 = s.line_result.families[1].vanishing_point_homog if len(s.line_result.families) >= 2 else None
                alpha = s.calibration_grid.stall_angle_deg if s.calibration_grid else 90.0
                sq = SmartProjectiveQuad(calibration=s.calibration, vp1_homog=vp1, vp2_homog=vp2, oblique_angle_deg=alpha)
                res_q = sq.build_from_drag(self._drag_start_img, self._drag_current_img, s.resolution)
                if res_q.is_valid:
                    q_arr = np.asarray(res_q.corners_px, dtype=np.int32)
                    cv2.polylines(frame, [q_arr], True, COLOR_ACCENT, 2, cv2.LINE_AA)

        return self.viewport.render_view(frame)

    # ------------------------------------------------------------------
    # Composición de la ventana en 4 zonas
    # ------------------------------------------------------------------
    def render(self) -> np.ndarray:
        s = self.session
        self.registry.clear()
        self.layout = compute_canvas_layout(
            s.width,
            s.height,
            split_view_enabled=s.split_view_enabled,
        )
        tw, th = self.layout.window_size
        canvas = np.full((th, tw, 3), BG_APP, dtype=np.uint8)

        # 1. Cabecera superior (48 px): cámara + progreso de 5 pasos.
        draw_rounded_rect(canvas, (0, 0, tw, self.layout.top_bar_h), BG_BAR, BORDER_SUBTLE, thickness=1)
        draw_text_utf8(canvas, f"Parqueadero: {s.camera_id}", 16, 14, size=14, bold=True, color_bgr=TEXT_PRIMARY)

        step_x = 290
        step_w = 132
        cur_idx = _STAGES_ORDER.index(s.stage)
        for idx, st in enumerate(_STAGES_ORDER):
            copy = STEP_COPY[st]
            done = idx < cur_idx
            active = idx == cur_idx
            prefix = "✓ " if done else f"{copy.step_number}. "
            btn = UIButton(
                button_id=f"stage:{st.value}",
                label=f"{prefix}{copy.short_tab_label}",
                rect=(step_x, 8, step_x + step_w, 40),
                active=active,
                accent_bgr=COLOR_OK if done else COLOR_ACCENT,
                tooltip=f"Ir al paso {copy.step_number}: {copy.title}",
            )
            hovered = self._is_hovered(btn.rect)
            draw_button(canvas, self.registry, btn, font_size=13, hovered=hovered)
            step_x += step_w + 8

        # 2. Lienzo central conservando relación de aspecto (letterbox oscuro).
        mx, my, mw, mh = self.layout.main_box
        draw_rounded_rect(canvas, (mx, my, mx + mw, my + mh), BG_CANVAS_LETTERBOX)
        main_img = self._draw_main_overlay()
        fx, fy, fw, fh = self.layout.fitted_rect
        resized_main = cv2.resize(main_img, (fw, fh), interpolation=cv2.INTER_AREA)
        canvas[fy : fy + fh, fx : fx + fw] = resized_main

        # Pregunta / pista visual breve flotante sobre la parte superior del lienzo.
        copy = STEP_COPY[s.stage]
        hint_text = self._hover_hint or copy.canvas_banner_hint
        if s.stage == AssistantStage.STAGE_1_PARKING_AREA and s.search_roi is not None:
            min_y = min(p[1] for p in s.search_roi.polygon_normalized)
            if min_y < 0.16:
                hint_text = "Consejo: baja el borde superior si incluye cielo, árboles o techos"
        if self._manual_row_step == 1:
            hint_text = "Paso 1/2: Arrastra una línea por el frente de la fila"
        elif self._manual_row_step == 2:
            hint_text = "Paso 2/2: Lleva el cursor al fondo de los autos y haz clic"
        banner_w = min(mw - 24, max(360, len(hint_text) * 8 + 36))
        bx1 = mx + (mw - banner_w) // 2
        draw_rounded_rect(canvas, (bx1, my + 10, bx1 + banner_w, my + 40), (20, 24, 30), BORDER_SUBTLE, alpha=0.88)
        draw_text_utf8(canvas, hint_text, bx1 + banner_w // 2, my + 16, size=13, color_bgr=TEXT_PRIMARY, align="center")

        # Píldora flotante de zoom.
        zx = mx + mw - 216
        zy = my + mh - 42
        draw_rounded_rect(canvas, (zx, zy, zx + 206, zy + 32), (20, 24, 30), BORDER_SUBTLE, alpha=0.90)
        draw_button(canvas, self.registry, UIButton("zoom:out", "-", (zx + 4, zy + 4, zx + 34, zy + 28), tooltip=TOOLTIPS["zoom:out"]), font_size=14)
        draw_text_utf8(canvas, f"{int(round(self.viewport.zoom * 100))}%", zx + 64, zy + 7, size=12, color_bgr=TEXT_PRIMARY, align="center")
        draw_button(canvas, self.registry, UIButton("zoom:in", "+", (zx + 94, zy + 4, zx + 124, zy + 28), tooltip=TOOLTIPS["zoom:in"]), font_size=14)
        draw_button(canvas, self.registry, UIButton("zoom:fit", "Encajar", (zx + 130, zy + 4, zx + 200, zy + 28), tooltip=TOOLTIPS["zoom:fit"]), font_size=12)

        # 3. Vista desde arriba (exclusiva del Paso 2 o si se activa en Avanzadas).
        if self.layout.split_box is not None and s.calibration_grid is not None:
            sx, sy, sw, sh = self.layout.split_box
            draw_rounded_rect(canvas, (sx, sy, sx + sw, sy + sh), BG_CANVAS_LETTERBOX, BORDER_SUBTLE)
            preview = s.calibration_grid.render_rectified_preview(s.image, preview_size=(sw - 16, sh - 52))
            # Ocultar banda técnica interna ('ARBITRARIO') para mantener lenguaje cotidiano.
            preview = preview[26:, :]
            # Líneas de referencia paralelas fijas para comprobar si se ven rectas.
            ph, pw_p = preview.shape[:2]
            for frac in (0.25, 0.5, 0.75):
                gx = int(pw_p * frac)
                cv2.line(preview, (gx, 0), (gx, ph), (220, 220, 220), 1, cv2.LINE_AA)
            draw_text_utf8(canvas, "Vista desde arriba (aproximada)", sx + 12, sy + 12, size=14, bold=True, color_bgr=TEXT_PRIMARY)
            canvas[sy + 38 : sy + 38 + ph, sx + 8 : sx + 8 + pw_p] = preview
            draw_text_utf8(
                canvas,
                "Proporción visual (no en metros)",
                sx + sw // 2,
                sy + sh - 28,
                size=12,
                color_bgr=TEXT_MUTED,
                align="center",
            )

        # 4. Panel lateral derecho contextual.
        px, py, pw, ph_p = self.layout.panel_box
        draw_rounded_rect(canvas, (px, py, px + pw, py + ph_p), BG_PANEL, BORDER_SUBTLE, thickness=1)
        self._render_side_panel(canvas, px + 14, py + 16, pw - 28, ph_p - 28)

        # 5. Barra inferior (48 px): Deshacer, Rehacer, feedback, Anterior, Continuar.
        by0 = th - self.layout.bottom_bar_h
        draw_rounded_rect(canvas, (0, by0, tw, th), BG_BAR, BORDER_SUBTLE, thickness=1)
        draw_button(canvas, self.registry, UIButton("action:undo", "↶ Deshacer", (12, by0 + 8, 120, by0 + 40), tooltip=TOOLTIPS["action:undo"]), font_size=13)
        draw_button(canvas, self.registry, UIButton("action:redo", "↷ Rehacer", (128, by0 + 8, 228, by0 + 40), tooltip=TOOLTIPS["action:redo"]), font_size=13)
        draw_text_utf8(canvas, s.status_message_es[:74], 246, by0 + 15, size=13, color_bgr=TEXT_SECONDARY)

        # Botón primario derecho (conserva IDs s1:next..s4:next / s5:save por compatibilidad).
        next_id_map = {
            AssistantStage.STAGE_1_PARKING_AREA: "s1:next",
            AssistantStage.STAGE_2_CALIBRATION: "s2:next",
            AssistantStage.STAGE_3_ROW_DETECTION: "s3:next",
            AssistantStage.STAGE_4_SPACE_EDITING: "s4:next",
            AssistantStage.STAGE_5_REVIEW_AND_SAVE: "s5:save",
        }
        draw_button(
            canvas,
            self.registry,
            UIButton(
                next_id_map[s.stage],
                copy.next_button_label,
                (tw - 208, by0 + 7, tw - 12, by0 + 41),
                primary=True,
                accent_bgr=COLOR_OK if s.stage == AssistantStage.STAGE_5_REVIEW_AND_SAVE else COLOR_ACCENT,
            ),
            font_size=13,
        )
        if copy.prev_button_label is not None:
            draw_button(
                canvas,
                self.registry,
                UIButton("nav:prev", copy.prev_button_label, (tw - 364, by0 + 7, tw - 218, by0 + 41)),
                font_size=13,
            )

        # Tooltip flotante al pasar el cursor sobre un botón.
        if self._hover_screen_pt is not None and self._modal is None:
            hov_btn = self.registry.hit_test_hover(*self._hover_screen_pt)
            if hov_btn is not None and hov_btn.tooltip:
                draw_tooltip(canvas, hov_btn.tooltip, *self._hover_screen_pt)

        # Modal de confirmación (si está activo).
        if self._modal is not None:
            draw_confirmation_modal(canvas, self.registry, self._modal)

        self._last_canvas = canvas
        return canvas

    def _is_hovered(self, rect: tuple[int, int, int, int]) -> bool:
        if self._hover_screen_pt is None:
            return False
        hx, hy = self._hover_screen_pt
        return rect[0] <= hx <= rect[2] and rect[1] <= hy <= rect[3]

    def _render_side_panel(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        pw: int,
        ph: int,
    ) -> None:
        s = self.session
        copy = STEP_COPY[s.stage]
        y_end = y + ph

        draw_text_utf8(canvas, f"PASO {copy.step_number} DE 5", x, y, size=11, bold=True, color_bgr=COLOR_ACCENT)
        y += 20
        draw_text_utf8(canvas, copy.title, x, y, size=17, bold=True, color_bgr=TEXT_PRIMARY)
        y += 28
        y = draw_wrapped_text(canvas, copy.guiding_question, x, y, pw, size=13, bold=True, color_bgr=TEXT_PRIMARY) + 6
        y = draw_wrapped_text(canvas, copy.instruction_lines[0], x, y, pw, size=12, color_bgr=TEXT_SECONDARY) + 10

        def _btn(bid: str, lbl: str, *, active: bool = False, accent: tuple[int, int, int] = COLOR_ACCENT, h: int = 36) -> None:
            nonlocal y
            b = UIButton(bid, lbl, (x, y, x + pw, y + h), active=active, accent_bgr=accent, tooltip=TOOLTIPS.get(bid, ""))
            draw_button(canvas, self.registry, b, font_size=13, hovered=self._is_hovered(b.rect))
            y += h + 8

        if s.stage == AssistantStage.STAGE_1_PARKING_AREA:
            _btn("s1:add_lane", "+ Excluir carril u obstáculo", active=(self._step1_mode == "add_excl"))
            _btn("s1:add_area", "+ Añadir otra área de parqueo", active=(self._step1_mode == "add_area"))
            _btn("s1:move_zone", "Mover toda la zona", active=(self._step1_mode == "move"))
            _btn("s1:auto_roi", "↺ Volver a detectar zona")

        elif s.stage == AssistantStage.STAGE_2_CALIBRATION:
            grid = s.calibration_grid
            stab = grid.stability_summary() if grid else None
            badge_col = COLOR_OK if (stab and not stab.abstained) else COLOR_WARN
            badge_txt = "✓ Perspectiva alineada" if (stab and not stab.abstained) else "! Revisa la rejilla manual"
            draw_rounded_rect(canvas, (x, y, x + pw, y + 32), BG_CARD, badge_col, thickness=1)
            draw_text_utf8(canvas, badge_txt, x + 10, y + 7, size=13, bold=True, color_bgr=badge_col)
            y += 42
            draw_text_utf8(canvas, "Tipo de plazas:", x, y, size=12, color_bgr=TEXT_MUTED)
            y += 20
            hw = (pw - 8) // 2
            b_st = UIButton("s2:straight", "Rectas", (x, y, x + hw, y + 34), active=not self._step2_diagonal, tooltip=TOOLTIPS["s2:straight"])
            b_dg = UIButton("s2:diagonal", "En diagonal", (x + hw + 8, y, x + pw, y + 34), active=self._step2_diagonal, tooltip=TOOLTIPS["s2:diagonal"])
            draw_button(canvas, self.registry, b_st, hovered=self._is_hovered(b_st.rect))
            draw_button(canvas, self.registry, b_dg, hovered=self._is_hovered(b_dg.rect))
            y += 42
            if self._step2_diagonal and grid is not None:
                draw_button(canvas, self.registry, UIButton("s2:ang_minus", "Menos -5°", (x, y, x + hw, y + 32)))
                draw_button(canvas, self.registry, UIButton("s2:ang_plus", "Más +5°", (x + hw + 8, y, x + pw, y + 32)))
                y += 40
            _btn("s2:compare", "⇄ Comparar antes / después", active=s.compare_before_calibration)
            _btn("s2:auto_cal", "↺ Restablecer automático")

        elif s.stage == AssistantStage.STAGE_3_ROW_DETECTION:
            rows = s.row_detection.rows if s.row_detection else ()
            draw_rounded_rect(canvas, (x, y, x + pw, y + 32), BG_CARD, BORDER_SUBTLE)
            draw_text_utf8(canvas, f"{len(s.active_row_ids)} activas de {len(rows)} detectadas", x + 10, y + 7, size=13, bold=True, color_bgr=TEXT_PRIMARY)
            y += 42
            _btn("s3:manual_band", "+ Añadir fila manualmente", active=(self._manual_row_step > 0))
            _btn("s3:redetect", "↺ Volver a buscar filas")

            sel_row = next((r for r in rows if r.row_id == s.selected_row_id), None)
            if sel_row is not None:
                y += 6
                icon, title_r, reason_r = describe_row_status(sel_row)
                rcol = _row_color(sel_row.readiness)
                draw_rounded_rect(canvas, (x, y, x + pw, y + 150), BG_CARD, rcol, thickness=1)
                draw_text_utf8(canvas, f"{icon} {sel_row.row_id} — {title_r}", x + 10, y + 10, size=13, bold=True, color_bgr=rcol)
                draw_wrapped_text(canvas, reason_r, x + 10, y + 34, pw - 20, size=12, color_bgr=TEXT_SECONDARY)
                cy = y + 80
                draw_button(canvas, self.registry, UIButton("s3:cnt_minus", "-", (x + 10, cy, x + 44, cy + 28)))
                draw_text_utf8(canvas, f"{sel_row.estimated_stall_count} plazas", x + pw // 2, cy + 5, size=13, bold=True, color_bgr=TEXT_PRIMARY, align="center")
                draw_button(canvas, self.registry, UIButton("s3:cnt_plus", "+", (x + pw - 44, cy, x + pw - 10, cy + 28)))
                cy += 36
                hw = (pw - 26) // 2
                draw_button(canvas, self.registry, UIButton("s3:use_row", "Usar fila", (x + 10, cy, x + 10 + hw, cy + 28), active=(sel_row.row_id in s.active_row_ids), accent_bgr=COLOR_OK))
                draw_button(canvas, self.registry, UIButton("s3:discard_row", "Eliminar", (x + 16 + hw, cy, x + pw - 10, cy + 28), accent_bgr=COLOR_ERR))
                cy += 34
                tw3 = (pw - 32) // 3
                draw_button(canvas, self.registry, UIButton("s3:slant_l", "Incl. ◀", (x + 10, cy, x + 10 + tw3, cy + 26)), font_size=11)
                draw_button(canvas, self.registry, UIButton("s3:slant_r", "Incl. ▶", (x + 16 + tw3, cy, x + 16 + 2 * tw3, cy + 26)), font_size=11)
                draw_button(canvas, self.registry, UIButton("s3:flip", "Invertir", (x + 22 + 2 * tw3, cy, x + pw - 10, cy + 26)), font_size=11)
                y += 192

        elif s.stage == AssistantStage.STAGE_4_SPACE_EDITING:
            _btn("s4:tool_div", "↖ Seleccionar y ajustar", active=(s.tool == EditingTool.DIVIDERS and self._stage4_click_action is None))
            _btn("s4:tool_quad", "+ Añadir una plaza", active=(s.tool == EditingTool.SMART_QUAD))
            _btn("s4:tool_prop", "⇉ Completar siguientes", active=(s.tool == EditingTool.PROPAGATE))
            if s.selected_space_id is not None:
                y += 6
                draw_rounded_rect(canvas, (x, y, x + pw, y + 138), BG_CARD, COLOR_ACCENT, thickness=1)
                draw_text_utf8(canvas, f"Plaza: {s.selected_space_id}", x + 10, y + 8, size=13, bold=True, color_bgr=COLOR_ACCENT)
                cy = y + 36
                hw = (pw - 26) // 2
                draw_button(canvas, self.registry, UIButton("s4:confirm_space", "✓ Confirmar", (x + 10, cy, x + 10 + hw, cy + 30), accent_bgr=COLOR_OK))
                draw_button(canvas, self.registry, UIButton("s4:delete_space", "Eliminar", (x + 16 + hw, cy, x + pw - 10, cy + 30), accent_bgr=COLOR_ERR))
                cy += 38
                draw_button(canvas, self.registry, UIButton("s4:split_div", "Dividir en dos", (x + 10, cy, x + pw - 10, cy + 28), active=(self._stage4_click_action == "split_div")))
                cy += 34
                draw_button(canvas, self.registry, UIButton("s4:merge_div", "Unir con vecina", (x + 10, cy, x + pw - 10, cy + 28), active=(self._stage4_click_action == "merge_div")))
                y += 146

        elif s.stage == AssistantStage.STAGE_5_REVIEW_AND_SAVE:
            buckets = s.classify_save_buckets()
            total = len(buckets["ready"]) + len(buckets["review"]) + len(buckets["conflicts"])
            draw_rounded_rect(canvas, (x, y, x + pw, y + 112), BG_CARD, BORDER_SUBTLE)
            draw_text_utf8(canvas, f"Total de plazas: {total}", x + 12, y + 10, size=14, bold=True, color_bgr=TEXT_PRIMARY)
            draw_text_utf8(canvas, f"✓ Listas para guardar: {len(buckets['ready'])}", x + 12, y + 38, size=13, color_bgr=COLOR_OK)
            draw_text_utf8(canvas, f"! Requieren revisión: {len(buckets['review'])}", x + 12, y + 62, size=13, color_bgr=COLOR_WARN)
            draw_text_utf8(canvas, f"✕ Con conflicto: {len(buckets['conflicts'])}", x + 12, y + 86, size=13, color_bgr=COLOR_ERR)
            y += 122
            if buckets["review"]:
                _btn("s5:next_review", f"Revisar pendiente ({len(buckets['review'])})", accent=COLOR_WARN)
            _btn("s5:accept_all", "✓ Confirmar revisadas", accent=COLOR_OK)
            _btn("s5:reject", "Descartar seleccionada", accent=COLOR_ERR)
            y += 4
            draw_text_utf8(canvas, "Destino seguro (borrador):", x, y, size=11, color_bgr=TEXT_MUTED)
            y += 16
            draw_wrapped_text(canvas, str(s.output_yaml.name), x, y, pw, size=12, color_bgr=TEXT_SECONDARY)

        # Acordeón colapsable «Herramientas avanzadas» pegado abajo del panel.
        adv_h = 32
        adv_items_h = 84 if s.advanced_panel_open else 0
        ay = y_end - adv_h - adv_items_h
        if ay > y + 8:
            arrow = "▾" if s.advanced_panel_open else "▸"
            draw_button(canvas, self.registry, UIButton("adv:toggle", f"{arrow} Herramientas avanzadas", (x, ay, x + pw, ay + adv_h)), font_size=12)
            if s.advanced_panel_open:
                cy = ay + adv_h + 6
                draw_button(canvas, self.registry, UIButton("adv:lines", f"{'✓ ' if self._show_detected_lines else ''}Ver líneas detectadas", (x, cy, x + pw, cy + 28)), font_size=12)
                cy += 34
                draw_button(canvas, self.registry, UIButton("action:split", f"{'✓ ' if s.split_view_enabled else ''}Vista desde arriba", (x, cy, x + pw, cy + 28)), font_size=12)

    # ------------------------------------------------------------------
    # Acciones de botones y ratón
    # ------------------------------------------------------------------
    def _handle_button(self, button_id: str) -> None:
        s = self.session
        s.telemetry.clicks += 1

        if self._modal is not None:
            action = self._pending_modal_action
            self._modal = None
            self._pending_modal_action = None
            if button_id == "modal:confirm" and action is not None:
                kind, payload = action
                if kind == "discard_row":
                    s.discard_detected_row(str(payload))
                elif kind == "reset_roi":
                    s.run_auto_roi()
                elif kind == "save_ready":
                    s.save_draft(include_pending=False, include_ready_auto=True)
            elif button_id == "modal:review_first":
                s.focus_next_review_item()
            return

        if button_id.startswith("stage:"):
            s.go_to_stage(AssistantStage(button_id.split(":", 1)[1]))
        elif button_id == "nav:prev":
            idx = _STAGES_ORDER.index(s.stage)
            if idx > 0:
                s.go_to_stage(_STAGES_ORDER[idx - 1])
        elif button_id == "action:undo":
            s.undo()
        elif button_id == "action:redo":
            s.redo()
        elif button_id == "action:split":
            s.split_view_enabled = not s.split_view_enabled
            s.manual_split_override = s.split_view_enabled
        elif button_id == "adv:toggle":
            s.advanced_panel_open = not s.advanced_panel_open
        elif button_id == "adv:lines":
            self._show_detected_lines = not self._show_detected_lines
        elif button_id == "zoom:in":
            self.viewport.zoom_at(s.width * 0.5, s.height * 0.5, 1.25)
        elif button_id == "zoom:out":
            self.viewport.zoom_at(s.width * 0.5, s.height * 0.5, 0.8)
        elif button_id == "zoom:fit":
            self.viewport.reset()
        elif button_id in ("action:save", "s5:save"):
            buckets = s.classify_save_buckets()
            if (buckets["review"] or buckets["conflicts"]) and s.stage == AssistantStage.STAGE_5_REVIEW_AND_SAVE and buckets["ready"]:
                # Transparencia: informar qué se guarda y qué queda pendiente.
                self._pending_modal_action = ("save_ready", None)
                self._modal = ConfirmationPrompt(
                    prompt_id="save_summary",
                    title="Resumen antes de guardar",
                    body_lines=(
                        f"Se guardarán {len(buckets['ready'])} plazas listas en el borrador.",
                        f"Quedan fuera {len(buckets['review'])} por revisar y {len(buckets['conflicts'])} con conflicto.",
                        f"Archivo seguro: {s.output_yaml.name}",
                    ),
                    confirm_label=f"Guardar {len(buckets['ready'])} listas",
                    cancel_label="Cancelar",
                    extra_button_label="Revisar pendientes",
                    extra_button_id="modal:review_first",
                    accent_bgr=COLOR_OK,
                )
            else:
                s.save_draft(include_pending=False, include_ready_auto=True)
        elif button_id == "s1:auto_roi":
            if s.roi_user_modified:
                self._pending_modal_action = ("reset_roi", None)
                self._modal = ConfirmationPrompt(
                    prompt_id="reset_roi",
                    title="¿Restaurar la zona automática?",
                    body_lines=("Se perderán los ajustes manuales hechos en la zona actual.",),
                    confirm_label="Sí, restaurar",
                    accent_bgr=COLOR_WARN,
                )
            else:
                s.run_auto_roi()
        elif button_id == "s1:add_lane":
            self._step1_mode = "add_excl" if self._step1_mode != "add_excl" else "adjust"
            s.status_message_es = "Arrastra un rectángulo sobre el carril u obstáculo a excluir."
        elif button_id == "s1:add_area":
            self._step1_mode = "add_area" if self._step1_mode != "add_area" else "adjust"
            s.status_message_es = "Arrastra un rectángulo para añadir otra zona de parqueo."
        elif button_id == "s1:move_zone":
            self._step1_mode = "move" if self._step1_mode != "move" else "adjust"
            s.status_message_es = "Arrastra el interior para mover toda la zona."
        elif button_id == "s1:next":
            s.go_to_stage(AssistantStage.STAGE_2_CALIBRATION)
        elif button_id == "s2:straight":
            self._step2_diagonal = False
            if s.calibration_grid:
                s.calibration_grid.set_stall_angle(90.0)
        elif button_id == "s2:diagonal":
            self._step2_diagonal = True
            if s.calibration_grid and abs(s.calibration_grid.stall_angle_deg - 90.0) < 2.0:
                s.calibration_grid.set_stall_angle(65.0)
        elif button_id == "s2:ang_minus" and s.calibration_grid:
            s.calibration_grid.set_stall_angle(s.calibration_grid.stall_angle_deg - 5.0)
        elif button_id == "s2:ang_plus" and s.calibration_grid:
            s.calibration_grid.set_stall_angle(s.calibration_grid.stall_angle_deg + 5.0)
        elif button_id == "s2:ang_90" and s.calibration_grid:
            s.calibration_grid.set_stall_angle(90.0)
        elif button_id == "s2:compare":
            s.compare_before_calibration = not s.compare_before_calibration
        elif button_id == "s2:auto_cal":
            s.run_auto_calibration()
        elif button_id == "s2:next":
            s.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)
        elif button_id == "s3:redetect":
            s.run_auto_row_detection()
        elif button_id == "s3:manual_band":
            self._manual_row_step = 1
            self._manual_row_front = None
            self._manual_row_preview_back = None
            s.status_message_es = "Paso 1/2: Arrastra una línea por el frente de la fila."
        elif button_id == "s3:cnt_minus" and s.selected_row_id:
            s.adjust_row_stall_count(s.selected_row_id, -1)
        elif button_id == "s3:cnt_plus" and s.selected_row_id:
            s.adjust_row_stall_count(s.selected_row_id, +1)
        elif button_id == "s3:slant_l" and s.selected_row_id:
            s.push_undo()
            s.slant_row_dividers(s.selected_row_id, -0.06)
        elif button_id == "s3:slant_r" and s.selected_row_id:
            s.push_undo()
            s.slant_row_dividers(s.selected_row_id, +0.06)
        elif button_id == "s3:flip" and s.selected_row_id:
            s.push_undo()
            s.flip_row_orientation(s.selected_row_id)
        elif button_id == "s3:use_row" and s.selected_row_id:
            s.toggle_row_active(s.selected_row_id)
        elif button_id == "s3:discard_row" and s.selected_row_id:
            self._pending_modal_action = ("discard_row", s.selected_row_id)
            self._modal = ConfirmationPrompt(
                prompt_id="discard_row",
                title=f"¿Eliminar la fila {s.selected_row_id}?",
                body_lines=("Puedes recuperar esta acción después con Deshacer.",),
                confirm_label="Eliminar fila",
                accent_bgr=COLOR_ERR,
            )
        elif button_id == "s3:next":
            self._manual_row_step = 0
            s.generate_editable_rows()
            s.go_to_stage(AssistantStage.STAGE_4_SPACE_EDITING)
        elif button_id == "s4:tool_div":
            s.tool = EditingTool.DIVIDERS
            self._stage4_click_action = None
        elif button_id == "s4:tool_quad":
            s.tool = EditingTool.SMART_QUAD
            self._stage4_click_action = None
        elif button_id == "s4:tool_prop":
            s.tool = EditingTool.PROPAGATE
            self._stage4_click_action = None
        elif button_id == "s4:split_div":
            self._stage4_click_action = "split_div"
            s.status_message_es = "Haz clic dentro de una plaza para dividirla en dos."
        elif button_id == "s4:merge_div":
            self._stage4_click_action = "merge_div"
            s.status_message_es = "Haz clic sobre la línea entre dos plazas para unirlas."
        elif button_id == "s4:confirm_space" and s.selected_space_id:
            s.confirm_space(s.selected_space_id)
        elif button_id == "s4:delete_space" and s.selected_space_id:
            s.reject_selected()
        elif button_id == "s4:next":
            s.go_to_stage(AssistantStage.STAGE_5_REVIEW_AND_SAVE)
        elif button_id == "s5:accept_all":
            s.accept_all_valid()
        elif button_id == "s5:next_review":
            hit = s.focus_next_review_item()
            if hit is not None:
                _sid, (cx, cy) = hit
                self.viewport.reset()
                self.viewport.zoom_at(cx, cy, 1.65)
        elif button_id == "s5:reject":
            s.reject_selected()

    def handle_mouse(self, event: int, sx: int, sy: int, flags: int, _param=None) -> None:
        s = self.session
        self._hover_screen_pt = (sx, sy)

        if event == cv2.EVENT_MOUSEWHEEL:
            img_pt = self._screen_to_image(sx, sy)
            if img_pt is not None:
                fx, fy, fw, fh = self.layout.fitted_rect
                lx = (sx - fx) * (self.viewport.image_width / max(1, fw))
                ly = (sy - fy) * (self.viewport.image_height / max(1, fh))
                # En Windows OpenCV, el signo viene en los 16 bits altos de flags.
                raw_delta = (int(flags) >> 16) & 0xFFFF
                delta = raw_delta - 0x10000 if raw_delta >= 0x8000 else raw_delta
                if delta == 0:
                    delta = int(flags)
                self.viewport.zoom_at(lx, ly, 1.2 if delta > 0 else 1.0 / 1.2)
            return

        if event == cv2.EVENT_MBUTTONDOWN:
            self._pan_last_screen = (sx, sy)
            return
        if event == cv2.EVENT_MBUTTONUP:
            self._pan_last_screen = None
            return
        if event == cv2.EVENT_MOUSEMOVE and self._pan_last_screen is not None:
            fx, fy, fw, fh = self.layout.fitted_rect
            dx = (sx - self._pan_last_screen[0]) * (self.viewport.image_width / max(1, fw))
            dy = (sy - self._pan_last_screen[1]) * (self.viewport.image_height / max(1, fh))
            self.viewport.pan_by_screen_delta(dx, dy)
            self._pan_last_screen = (sx, sy)
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            hit = self.registry.hit_test(sx, sy)
            if hit is not None:
                self._handle_button(hit)
                return
            if self._modal is not None:
                return

            img_pt = self._screen_to_image(sx, sy)
            if img_pt is None:
                return
            s.telemetry.clicks += 1

            # --- PASO 1 ---
            if s.stage == AssistantStage.STAGE_1_PARKING_AREA:
                if self._step1_mode in ("add_excl", "add_area"):
                    self._drag_kind = "add_excl_rect" if self._step1_mode == "add_excl" else "add_area_rect"
                    self._drag_start_img = img_pt
                    self._drag_current_img = img_pt
                    return
                if s.search_roi is not None:
                    rpts = s.search_roi.to_pixel_polygon(s.resolution)
                    for i, pt in enumerate(rpts):
                        if math.hypot(img_pt[0] - pt[0], img_pt[1] - pt[1]) <= 20.0:
                            s.push_undo()
                            self._drag_kind = "roi_corner"
                            self._drag_payload = i
                            return
                    for i in range(len(rpts)):
                        mx, my = _mid_pt(rpts[i], rpts[(i + 1) % len(rpts)])
                        if math.hypot(img_pt[0] - mx, img_pt[1] - my) <= 22.0:
                            s.push_undo()
                            self._drag_kind = "roi_edge"
                            self._drag_payload = i
                            self._drag_start_img = img_pt
                            return
                    cx = sum(p[0] for p in rpts) / len(rpts)
                    cy = sum(p[1] for p in rpts) / len(rpts)
                    if self._step1_mode == "move" or math.hypot(img_pt[0] - cx, img_pt[1] - cy) <= 24.0:
                        s.push_undo()
                        self._drag_kind = "roi_move"
                        self._drag_start_img = img_pt
                        return

            # --- PASO 2 ---
            elif s.stage == AssistantStage.STAGE_2_CALIBRATION and s.calibration_grid is not None:
                for i, qp in enumerate(s.calibration_grid.quad_px):
                    if math.hypot(img_pt[0] - qp[0], img_pt[1] - qp[1]) <= 22.0:
                        self._drag_kind = "cal_corner"
                        self._drag_payload = i
                        return
                for i in range(4):
                    mx, my = _mid_pt(s.calibration_grid.quad_px[i], s.calibration_grid.quad_px[(i + 1) % 4])
                    if math.hypot(img_pt[0] - mx, img_pt[1] - my) <= 24.0:
                        self._drag_kind = "cal_edge"
                        self._drag_payload = i
                        self._drag_start_img = img_pt
                        return

            # --- PASO 3 ---
            elif s.stage == AssistantStage.STAGE_3_ROW_DETECTION:
                tol_scale = 1.0 / max(1.0, self.viewport.zoom)
                if self._manual_row_step == 1:
                    self._drag_kind = "manual_row_front"
                    self._drag_start_img = img_pt
                    self._drag_current_img = img_pt
                    return
                if self._manual_row_step == 2 and self._manual_row_front is not None:
                    f0, f1 = self._manual_row_front
                    f_mid = _mid_pt(f0, f1)
                    dx, dy = img_pt[0] - f_mid[0], img_pt[1] - f_mid[1]
                    back_rail = ((f0[0] + dx, f0[1] + dy), (f1[0] + dx, f1[1] + dy))
                    try:
                        s.add_manual_row_band(self._manual_row_front, back_rail, expected_count=5)
                        self._manual_row_step = 0
                        self._manual_row_front = None
                        self._manual_row_preview_back = None
                    except Exception as exc:
                        s.status_message_es = str(exc)
                    return
                if s.row_detection is not None:
                    # Arrastrar esquinas, curvatura (f_bend/b_bend), bordes o centro de la fila seleccionada.
                    sel = next((r for r in s.row_detection.rows if r.row_id == s.selected_row_id), None)
                    if sel is not None:
                        f0, f1 = sel.front_rail_px
                        b0, b1 = sel.back_rail_px
                        for key, pt in (("f0", f0), ("f1", f1), ("b0", b0), ("b1", b1)):
                            if math.hypot(img_pt[0] - pt[0], img_pt[1] - pt[1]) <= 20.0 * tol_scale:
                                s.push_undo()
                                self._drag_kind = "row_corner"
                                self._drag_payload = (sel.row_id, key)
                                return
                        f_mid = _mid_pt(f0, f1)
                        b_mid = _mid_pt(b0, b1)
                        for key, pt in (("f_bend", f_mid), ("b_bend", b_mid)):
                            if math.hypot(img_pt[0] - pt[0], img_pt[1] - pt[1]) <= 16.0 * tol_scale:
                                s.push_undo()
                                self._drag_kind = "row_corner"
                                self._drag_payload = (sel.row_id, key)
                                return
                        for key, a, b in (("front", f0, f1), ("back", b0, b1)):
                            mx, my = _mid_pt(a, b)
                            if math.hypot(img_pt[0] - mx, img_pt[1] - my) <= 24.0 * tol_scale:
                                s.push_undo()
                                self._drag_kind = "row_edge"
                                self._drag_payload = (sel.row_id, key)
                                self._drag_start_img = img_pt
                                return
                        rcx = 0.25 * (f0[0] + f1[0] + b0[0] + b1[0])
                        rcy = 0.25 * (f0[1] + f1[1] + b0[1] + b1[1])
                        if math.hypot(img_pt[0] - rcx, img_pt[1] - rcy) <= 24.0 * tol_scale:
                            s.push_undo()
                            self._drag_kind = "row_move"
                            self._drag_payload = sel.row_id
                            self._drag_start_img = img_pt
                            return
                    # Seleccionar fila al hacer clic.
                    pt_obj = Point(img_pt)
                    for row in s.row_detection.rows:
                        poly = Polygon([row.front_rail_px[0], row.front_rail_px[1], row.back_rail_px[1], row.back_rail_px[0]])
                        if poly.is_valid and poly.contains(pt_obj):
                            s.selected_row_id = row.row_id
                            return

            # --- PASO 4 ---
            elif s.stage == AssistantStage.STAGE_4_SPACE_EDITING:
                tol_scale = 1.0 / max(1.0, self.viewport.zoom)
                if self._stage4_click_action == "split_div":
                    for row in s.editable_rows:
                        if s.insert_row_divider(row.row_id, img_pt):
                            self._stage4_click_action = None
                            return
                    return
                if self._stage4_click_action == "merge_div":
                    for row in s.editable_rows:
                        di = row.hit_test_divider(img_pt, tol_px=18.0 * tol_scale)
                        if di is not None and s.remove_row_divider(row.row_id, di):
                            self._stage4_click_action = None
                            return
                    return
                if s.tool == EditingTool.SMART_QUAD:
                    self._drag_kind = "smart_quad"
                    self._drag_start_img = img_pt
                    self._drag_current_img = img_pt
                    return
                if s.tool == EditingTool.PROPAGATE and s.selected_space_id is not None:
                    self._drag_kind = "propagate"
                    self._drag_start_img = img_pt
                    self._drag_current_img = img_pt
                    return

                # Edición unificada: esquinas/lados de plaza seleccionada -> divisores compartidos -> seleccionar plaza.
                sel_poly = self._selected_space_polygon_px()
                if sel_poly is not None and s.selected_space_id is not None:
                    for vi, pt in enumerate(sel_poly):
                        if math.hypot(img_pt[0] - pt[0], img_pt[1] - pt[1]) <= 18.0 * tol_scale:
                            s.push_undo()
                            self._drag_kind = "space_corner"
                            self._drag_payload = (s.selected_space_id, vi)
                            return
                    for si in range(len(sel_poly)):
                        mx, my = _mid_pt(sel_poly[si], sel_poly[(si + 1) % len(sel_poly)])
                        if math.hypot(img_pt[0] - mx, img_pt[1] - my) <= 18.0 * tol_scale:
                            s.push_undo()
                            self._drag_kind = "space_side"
                            self._drag_payload = (s.selected_space_id, si)
                            self._drag_start_img = img_pt
                            return

                for r_idx, row in enumerate(s.editable_rows):
                    di = row.hit_test_divider(img_pt, tol_px=14.0 * tol_scale)
                    if di is not None:
                        s.push_undo()
                        self._drag_kind = "divider"
                        self._drag_payload = (r_idx, di)
                        return

                pt_obj = Point(img_pt)
                for sid, pts_px in self._all_spaces_for_hit_test():
                    if Polygon(pts_px).contains(pt_obj):
                        s.selected_space_id = sid
                        return

            # --- PASO 5 ---
            elif s.stage == AssistantStage.STAGE_5_REVIEW_AND_SAVE:
                pt_obj = Point(img_pt)
                for sid, pts_px in self._all_spaces_for_hit_test():
                    if Polygon(pts_px).contains(pt_obj):
                        s.selected_space_id = sid
                        s.status_message_es = f"Plaza {sid} seleccionada."
                        return

        elif event == cv2.EVENT_MOUSEMOVE:
            img_pt = self._screen_to_image(sx, sy)
            if self._manual_row_step == 2 and self._manual_row_front is not None and img_pt is not None:
                f0, f1 = self._manual_row_front
                f_mid = _mid_pt(f0, f1)
                dx, dy = img_pt[0] - f_mid[0], img_pt[1] - f_mid[1]
                self._manual_row_preview_back = ((f0[0] + dx, f0[1] + dy), (f1[0] + dx, f1[1] + dy))

            if self._drag_kind is None or img_pt is None:
                return
            if self._drag_kind == "roi_corner":
                s.move_roi_corner(int(self._drag_payload), img_pt)
            elif self._drag_kind == "roi_edge" and self._drag_start_img:
                s.move_roi_edge(int(self._drag_payload), (img_pt[0] - self._drag_start_img[0], img_pt[1] - self._drag_start_img[1]))
                self._drag_start_img = img_pt
            elif self._drag_kind == "roi_move" and self._drag_start_img:
                s.translate_roi((img_pt[0] - self._drag_start_img[0], img_pt[1] - self._drag_start_img[1]))
                self._drag_start_img = img_pt
            elif self._drag_kind == "cal_corner" and s.calibration_grid:
                s.calibration_grid.move_corner(int(self._drag_payload), img_pt)
            elif self._drag_kind == "cal_edge" and s.calibration_grid and self._drag_start_img:
                s.calibration_grid.move_edge(int(self._drag_payload), (img_pt[0] - self._drag_start_img[0], img_pt[1] - self._drag_start_img[1]))
                self._drag_start_img = img_pt
            elif self._drag_kind == "row_move" and self._drag_start_img:
                s.translate_row(str(self._drag_payload), (img_pt[0] - self._drag_start_img[0], img_pt[1] - self._drag_start_img[1]))
                self._drag_start_img = img_pt
            elif self._drag_kind == "row_corner" and s.row_detection:
                rid, key = self._drag_payload
                s.move_row_corner(str(rid), str(key), img_pt)
            elif self._drag_kind == "row_edge" and s.row_detection and self._drag_start_img:
                rid, key = self._drag_payload
                dx, dy = img_pt[0] - self._drag_start_img[0], img_pt[1] - self._drag_start_img[1]
                s.move_row_rail(str(rid), str(key), (dx, dy))
                self._drag_start_img = img_pt
            elif self._drag_kind == "space_corner":
                sid, vi = self._drag_payload
                s.move_space_vertex(sid, vi, img_pt)
            elif self._drag_kind == "space_side" and self._drag_start_img:
                sid, si = self._drag_payload
                s.move_space_side(sid, si, (img_pt[0] - self._drag_start_img[0], img_pt[1] - self._drag_start_img[1]))
                self._drag_start_img = img_pt
            elif self._drag_kind == "divider":
                r_idx, d_idx = self._drag_payload
                erow = s.editable_rows[r_idx]
                erow.move_divider(d_idx, img_pt, detected_segments=s.line_result.segments, snap_config=s.snap_config, zoom_scale=self.viewport.zoom)
                s._sync_detected_row_from_editable(erow)
                s.invalidate_validation()
            elif self._drag_kind in ("smart_quad", "propagate", "add_excl_rect", "add_area_rect", "manual_row_front"):
                self._drag_current_img = img_pt

        elif event == cv2.EVENT_LBUTTONUP and self._drag_kind is not None:
            s.telemetry.drags += 1
            if self._drag_kind == "add_excl_rect" and self._drag_start_img and self._drag_current_img:
                x1, y1 = self._drag_start_img
                x2, y2 = self._drag_current_img
                if abs(x2 - x1) > 12 and abs(y2 - y1) > 12:
                    s.add_ground_zone(ZoneType.DRIVING_LANE, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
                self._step1_mode = "adjust"
            elif self._drag_kind == "add_area_rect" and self._drag_start_img and self._drag_current_img:
                x1, y1 = self._drag_start_img
                x2, y2 = self._drag_current_img
                if abs(x2 - x1) > 20 and abs(y2 - y1) > 20:
                    s.add_extra_search_roi([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
                self._step1_mode = "adjust"
            elif self._drag_kind == "manual_row_front" and self._drag_start_img and self._drag_current_img:
                dist = math.hypot(
                    self._drag_current_img[0] - self._drag_start_img[0],
                    self._drag_current_img[1] - self._drag_start_img[1],
                )
                if dist < 20.0:
                    s.status_message_es = "Trazo demasiado corto: arrastra al menos 20 px por el frente de la fila."
                else:
                    self._manual_row_front = (self._drag_start_img, self._drag_current_img)
                    self._manual_row_step = 2
                    s.status_message_es = "Paso 2/2: Lleva el cursor al fondo de la fila y haz clic."
            elif self._drag_kind == "smart_quad" and self._drag_start_img and self._drag_current_img:
                s.create_smart_quad(self._drag_start_img, self._drag_current_img)
                s.tool = EditingTool.DIVIDERS
            elif self._drag_kind == "propagate" and self._drag_current_img and s.selected_space_id:
                s.propagate_from_space(s.selected_space_id, self._drag_current_img)
                s.tool = EditingTool.DIVIDERS
            self._drag_kind = None
            self._drag_payload = None
            self._drag_start_img = None
            self._drag_current_img = None

    def handle_key(self, key: int) -> bool:
        s = self.session
        if key == 27:
            # ESC cancela primero cualquier herramienta o modal activo sin cerrar la ventana.
            if self._modal is not None:
                self._modal = None
                self._pending_modal_action = None
                return True
            if self._manual_row_step > 0:
                self._manual_row_step = 0
                self._manual_row_front = None
                self._manual_row_preview_back = None
                s.status_message_es = "Creación de fila cancelada."
                return True
            if self._stage4_click_action is not None:
                self._stage4_click_action = None
                s.status_message_es = "Acción cancelada."
                return True
            if self._step1_mode != "adjust":
                self._step1_mode = "adjust"
                s.status_message_es = "Modo de ajuste restaurado."
                return True
            return False
        if key == ord("q"):
            return False
        s.telemetry.key_presses += 1
        if key == ord("z"):
            s.undo()
        elif key == ord("y"):
            s.redo()
        elif key == ord("s"):
            s.save_draft(include_pending=False, include_ready_auto=True)
        elif ord("1") <= key <= ord("5"):
            s.go_to_stage(_STAGES_ORDER[key - ord("1")])
        return True

    def run(self) -> Path | None:
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self.handle_mouse)
        try:
            while True:
                canvas = self.render()
                cv2.imshow(self.window_name, canvas)
                key = cv2.waitKey(25) & 0xFF
                if key == 255:
                    continue
                if not self.handle_key(key):
                    break
        finally:
            cv2.destroyWindow(self.window_name)
        return Path(self.session.telemetry.saved_draft_path) if self.session.telemetry.saved_draft_path else None
