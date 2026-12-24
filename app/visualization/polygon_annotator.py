"""Herramienta interactiva sencilla con OpenCV para anotar polígonos y calibración."""

import logging
from pathlib import Path

import cv2
import numpy as np

from app.calibration.calibration_models import (
    CameraCalibration,
    ReferencePlaneSpec,
    destination_quad_with_margin,
)
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import normalized_to_pixels, pixels_to_normalized
from app.calibration.perspective_transform import PerspectiveTransformer
from app.common.enums import CoordinateSystem, PlaneUnit
from app.common.exceptions import CalibrationError, GeometryError
from app.geometry.geometry_manager import (
    CameraGeometryConfig,
    save_camera_geometry,
)
from app.geometry.parking_space import GroundZone, ParkingSpace
from app.geometry.spatial_analyzer import is_point_inside, validate_spaces
from app.visualization.geometry_viewer import (
    render_schematic_top_down_view,
    render_spaces_overlay,
    render_top_down_view,
)

logger = logging.getLogger(__name__)


class PolygonAnnotator:
    """Editor visual OpenCV para definir espacios (polígonos) y puntos de calibración.

    Controles:
        - Clic izquierdo: añadir vértice (polígono) o punto del suelo (calibración).
        - ``Shift + clic izquierdo`` (sin vértices pendientes): seleccionar espacio bajo el cursor.
        - Clic derecho / ``u`` / ``Backspace``: deshacer último punto pendiente o quitar el
          último vértice del espacio seleccionado (si tiene >3 vértices).
        - ``x``: cancelar el polígono en dibujo sin salir.
        - ``c`` / ``Enter``: cerrar polígono actual (≥3 vértices).
        - ``Tab`` / ``n``: ciclar selección entre espacios existentes.
        - ``d``: eliminar espacio seleccionado (o el último si no hay selección).
        - ``z``: deshacer última operación sobre espacios (creación/eliminación/edición).
        - ``e``: activar / desactivar espacio seleccionado (o el último).
        - ``k``: alternar modo ``POLIGONOS`` <-> ``CALIBRACION``.
        - ``w``: previsualizar vista superior aproximada (con margen visible).
        - ``s``: validar y guardar configuración en YAML.
        - ``q`` / ``ESC``: salir limpiamente.
    """

    def __init__(
        self,
        reference_image: np.ndarray,
        camera_id: str,
        output_yaml: str | Path,
        initial_spaces: list[ParkingSpace] | None = None,
        initial_calibration: CameraCalibration | None = None,
        initial_zones: list[GroundZone] | None = None,
        plane_width: int = 900,
        plane_height: int = 600,
        margin_ratio: float = 0.15,
    ) -> None:
        self.image = reference_image
        self.height, self.width = reference_image.shape[:2]
        self.resolution = (self.width, self.height)
        self.camera_id = camera_id
        self.output_yaml = Path(output_yaml)
        self.margin_ratio = max(0.0, min(0.4, margin_ratio))
        self.plane_spec = (
            initial_calibration.plane_spec
            if initial_calibration is not None
            else ReferencePlaneSpec(
                output_width=plane_width,
                output_height=plane_height,
                unit=PlaneUnit.ARBITRARY,
            )
        )

        self.spaces: list[ParkingSpace] = list(initial_spaces) if initial_spaces else []
        self.zones: list[GroundZone] = list(initial_zones) if initial_zones else []
        self.calibration: CameraCalibration | None = initial_calibration
        self._top_down_mode: str = "schematic"  # "schematic" | "warped"
        self._current_poly_px: list[tuple[float, float]] = []
        self._cal_points_px: list[tuple[float, float]] = (
            normalized_to_pixels(initial_calibration.image_points_normalized, self.resolution)
            if initial_calibration is not None
            else []
        )
        self._cal_points_dirty: bool = False
        self._undo_stack: list[list[ParkingSpace]] = []
        self._selected_space_id: str | None = self.spaces[0].space_id if self.spaces else None
        self._mode: str = "polygon"  # "polygon" | "calibration"
        self._status_message: str = (
            "POLIGONOS: clic=vertice, c=cerrar, Tab=sel, d=borrar, z=deshacer, k=cal, w=vista, s=guardar"
        )
        self._window_name = f"Anotador Fase 3 - {camera_id}"

    @property
    def selected_space_id(self) -> str | None:
        return self._selected_space_id

    def _push_undo_state(self) -> None:
        self._undo_stack.append(list(self.spaces))
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)

    def _next_space_id(self) -> str:
        existing = {s.space_id for s in self.spaces}
        idx = len(self.spaces) + 1
        while f"S{idx:02d}" in existing:
            idx += 1
        return f"S{idx:02d}"

    def _select_space_at(self, x: float, y: float) -> bool:
        for space in reversed(self.spaces):
            px_poly = space.to_pixel_polygon(self.resolution)
            if len(px_poly) >= 3 and is_point_inside((x, y), px_poly):
                self._selected_space_id = space.space_id
                self._status_message = f"Seleccionado espacio {space.space_id}."
                return True
        return False

    def _cycle_selection(self) -> None:
        if not self.spaces:
            self._selected_space_id = None
            self._status_message = "No hay espacios definidos para seleccionar."
            return
        ids = [s.space_id for s in self.spaces]
        if self._selected_space_id not in ids:
            self._selected_space_id = ids[0]
        else:
            idx = (ids.index(self._selected_space_id) + 1) % len(ids)
            self._selected_space_id = ids[idx]
        self._status_message = f"Seleccionado espacio {self._selected_space_id}."

    def _selected_index(self) -> int | None:
        if not self.spaces:
            return None
        if self._selected_space_id is not None:
            for idx, sp in enumerate(self.spaces):
                if sp.space_id == self._selected_space_id:
                    return idx
        return len(self.spaces) - 1

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            if (
                self._mode == "polygon"
                and not self._current_poly_px
                and (flags & cv2.EVENT_FLAG_SHIFTKEY)
            ):
                if self._select_space_at(float(x), float(y)):
                    return
            if self._mode == "polygon":
                self._current_poly_px.append((float(x), float(y)))
            else:
                self._cal_points_px.append((float(x), float(y)))
                self._cal_points_dirty = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._undo_last_point()

    def _undo_last_point(self) -> None:
        if self._mode == "polygon":
            if self._current_poly_px:
                self._current_poly_px.pop()
                self._status_message = f"Vertice pendiente eliminado ({len(self._current_poly_px)} restantes)."
                return
            # Si no hay polígono abierto, quitar el último vértice del espacio seleccionado (>3).
            idx = self._selected_index()
            if idx is not None and len(self.spaces[idx].polygon_normalized) > 3:
                sp = self.spaces[idx]
                updated = ParkingSpace(
                    space_id=sp.space_id,
                    camera_id=sp.camera_id,
                    polygon_normalized=sp.polygon_normalized[:-1],
                    reference_resolution=sp.reference_resolution,
                    enabled=sp.enabled,
                    origin=sp.origin,
                    notes=sp.notes,
                )
                candidate = list(self.spaces)
                candidate[idx] = updated
                report = validate_spaces(candidate)
                if report.is_valid:
                    self._push_undo_state()
                    self.spaces[idx] = updated
                    self._status_message = (
                        f"Vertice eliminado de {sp.space_id} ({len(updated.polygon_normalized)} vertices)."
                    )
                else:
                    self._status_message = f"No se pudo quitar vertice: {report.errors[-1].message}"
        elif self._mode == "calibration" and self._cal_points_px:
            self._cal_points_px.pop()
            self._cal_points_dirty = True
            self._status_message = f"Punto de calibracion eliminado ({len(self._cal_points_px)} restantes)."

    def _cancel_current_polygon(self) -> None:
        if self._current_poly_px:
            self._current_poly_px.clear()
            self._status_message = "Poligono en dibujo cancelado."

    def _delete_selected_space(self) -> None:
        idx = self._selected_index()
        if idx is None:
            self._status_message = "No hay espacios para eliminar."
            return
        self._push_undo_state()
        removed = self.spaces.pop(idx)
        self._selected_space_id = self.spaces[min(idx, len(self.spaces) - 1)].space_id if self.spaces else None
        self._status_message = f"Eliminado {removed.space_id} (z para deshacer)."

    def _undo_spaces_action(self) -> None:
        if not self._undo_stack:
            self._status_message = "Nada para deshacer."
            return
        self.spaces = self._undo_stack.pop()
        self._selected_space_id = self.spaces[-1].space_id if self.spaces else None
        self._status_message = f"Accion deshecha (espacios={len(self.spaces)})."

    def _toggle_selected_enabled(self) -> None:
        idx = self._selected_index()
        if idx is None:
            return
        self._push_undo_state()
        sp = self.spaces[idx]
        self.spaces[idx] = ParkingSpace(
            space_id=sp.space_id,
            camera_id=sp.camera_id,
            polygon_normalized=sp.polygon_normalized,
            reference_resolution=sp.reference_resolution,
            enabled=not sp.enabled,
            origin=sp.origin,
            notes=sp.notes,
        )
        self._status_message = f"{sp.space_id} enabled={self.spaces[idx].enabled}."

    def _close_current_polygon(self) -> None:
        if len(self._current_poly_px) < 3:
            self._status_message = "Se requieren al menos 3 vertices para cerrar un poligono."
            return
        norm_pts = tuple(pixels_to_normalized(self._current_poly_px, self.resolution))
        space = ParkingSpace(
            space_id=self._next_space_id(),
            camera_id=self.camera_id,
            polygon_normalized=norm_pts,
            reference_resolution=self.resolution,
            enabled=True,
        )
        candidate = [*self.spaces, space]
        report = validate_spaces(candidate)
        if not report.is_valid:
            self._status_message = f"ERROR: {report.errors[-1].message}"
            return
        self._push_undo_state()
        self.spaces.append(space)
        self._selected_space_id = space.space_id
        self._current_poly_px.clear()
        if report.overlaps:
            detail = ", ".join(
                f"{ov.space_id_a}-{ov.space_id_b} ({ov.overlap_pct_a:.1f}%/{ov.overlap_pct_b:.1f}%)"
                for ov in report.overlaps[:2]
            )
            self._status_message = f"Agregado {space.space_id} | ADVERTENCIA: {detail}"
        else:
            self._status_message = f"Agregado {space.space_id} (total={len(self.spaces)})."

    def _try_compute_calibration(self) -> CameraCalibration | None:
        # Si la calibración existente no fue editada, conservarla (incluyendo puntos de validación).
        if not self._cal_points_dirty and self.calibration is not None and self.calibration.is_valid:
            return self.calibration

        if len(self._cal_points_px) < 4:
            self._status_message = "Marca 4 esquinas no colineales del suelo en orden horario (TL, TR, BR, BL)."
            return None
        if len(self._cal_points_px) != 4:
            self._status_message = "Para calibracion interactiva usa exactamente 4 esquinas TL, TR, BR, BL."
            return None

        mx = self.plane_spec.output_width * self.margin_ratio
        my = self.plane_spec.output_height * self.margin_ratio
        inner_w = self.plane_spec.output_width - 2.0 * mx
        inner_h = self.plane_spec.output_height - 2.0 * my
        dest = destination_quad_with_margin(inner_w, inner_h, mx, my)
        try:
            cal = calibrate_camera(
                camera_id=self.camera_id,
                reference_resolution=self.resolution,
                image_points=self._cal_points_px,
                plane_points=dest,
                plane_spec=self.plane_spec,
                input_coordinate_system=CoordinateSystem.IMAGE_PIXELS,
                notes="Calibracion interactiva sobre plano del suelo (unidades arbitrarias).",
            )
            self.calibration = cal
            self._cal_points_dirty = False
            self._status_message = (
                f"Calibracion OK | cond={cal.condition_number:.1e} | "
                f"reproj_img={cal.reprojection_error_image_max:.2f}px (sin pts validacion)"
            )
            return cal
        except CalibrationError as exc:
            self._status_message = f"ERROR calibracion: {exc}"
            return None

    def _save_to_yaml(self) -> bool:
        if self._cal_points_dirty and len(self._cal_points_px) == 4:
            self._try_compute_calibration()
        cfg = CameraGeometryConfig(
            camera_id=self.camera_id,
            reference_resolution=self.resolution,
            calibration=self.calibration,
            spaces=self.spaces,
            zones=self.zones,
        )
        try:
            report = save_camera_geometry(cfg, self.output_yaml, allow_warnings=True)
            if report.overlaps:
                detail = ", ".join(
                    f"{ov.space_id_a}-{ov.space_id_b} ({ov.overlap_pct_a:.1f}%/{ov.overlap_pct_b:.1f}%)"
                    for ov in report.overlaps[:2]
                )
                self._status_message = f"Guardado {self.output_yaml.name} | ADVERTENCIA: {detail}"
            else:
                self._status_message = f"Guardado {self.output_yaml.name} (0 advertencias)."
            return True
        except GeometryError as exc:
            self._status_message = f"ERROR al guardar: {exc}"
            return False

    def _render(self) -> np.ndarray:
        report = validate_spaces(self.spaces)
        canvas = render_spaces_overlay(
            self.image,
            self.spaces,
            overlaps=report.overlaps,
            selected_space_id=self._selected_space_id,
        )

        # Polígono en edición
        if self._current_poly_px:
            pts = np.asarray([(int(x), int(y)) for x, y in self._current_poly_px], dtype=np.int32)
            for px, py in self._current_poly_px:
                cv2.circle(canvas, (int(px), int(py)), 5, (0, 255, 255), -1)
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], isClosed=False, color=(0, 255, 255), thickness=2)

        # Puntos de calibración del suelo (cargados o marcados)
        for idx, (px, py) in enumerate(self._cal_points_px, start=1):
            pt = (int(round(px)), int(round(py)))
            cv2.circle(canvas, pt, 6, (255, 0, 255), -1)
            cv2.putText(canvas, f"P{idx}", (pt[0] + 8, max(20, pt[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)

        # Barra inferior oscura legible
        bar_h = 54
        roi = canvas[max(0, self.height - bar_h):self.height, 0:self.width]
        dark = np.zeros_like(roi)
        cv2.addWeighted(dark, 0.72, roi, 0.28, 0, dst=roi)

        sel_lbl = self._selected_space_id or "ninguno"
        header = (
            f"Modo: {self._mode.upper()} | Espacios: {len(self.spaces)} | "
            f"Sel: {sel_lbl} | Pts cal: {len(self._cal_points_px)}"
        )
        cv2.putText(canvas, header, (10, self.height - 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, self._status_message, (10, self.height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def handle_key(self, key: int) -> bool:
        """Procesa una tecla; retorna ``False`` cuando el usuario solicita salir."""
        if key in (ord("q"), 27):
            return False
        if key in (ord("u"), 8):  # u o Backspace
            self._undo_last_point()
        elif key == ord("x"):
            self._cancel_current_polygon()
        elif key in (ord("c"), 13):
            self._close_current_polygon()
        elif key in (9, ord("n")):  # Tab o n
            self._cycle_selection()
        elif key == ord("d"):
            self._delete_selected_space()
        elif key == ord("z"):
            self._undo_spaces_action()
        elif key == ord("e"):
            self._toggle_selected_enabled()
        elif key == ord("k"):
            self._mode = "calibration" if self._mode == "polygon" else "polygon"
            self._status_message = f"Modo cambiado a {self._mode.upper()}."
        elif key == ord("t"):
            self._top_down_mode = "warped" if self._top_down_mode == "schematic" else "schematic"
            self._status_message = f"Vista superior: {self._top_down_mode.upper()} (pulsa w)."
        elif key == ord("w"):
            cal = self._try_compute_calibration()
            if cal is not None and cal.is_valid:
                if self._top_down_mode == "schematic":
                    top_down = render_schematic_top_down_view(cal, self.spaces, zones=self.zones)
                else:
                    transformer = PerspectiveTransformer(cal)
                    warped = transformer.warp_image(self.image)
                    top_down = render_top_down_view(warped, cal, self.spaces)
                cv2.imshow(f"Vista superior - {self.camera_id}", top_down)
        elif key == ord("s"):
            self._save_to_yaml()
        return True

    def run(self) -> CameraGeometryConfig:
        """Ejecuta el bucle interactivo y retorna la configuración en memoria."""
        cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self._window_name, self._on_mouse)

        try:
            while True:
                cv2.imshow(self._window_name, self._render())
                key = cv2.waitKey(20) & 0xFF
                if not self.handle_key(key):
                    break
        finally:
            cv2.destroyAllWindows()

        return CameraGeometryConfig(
            camera_id=self.camera_id,
            reference_resolution=self.resolution,
            calibration=self.calibration,
            spaces=self.spaces,
            zones=self.zones,
        )
