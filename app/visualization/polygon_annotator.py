"""Herramienta interactiva OpenCV para anotación semiautomática de espacios y calibración.

Integra de forma desacoplada y cacheada:
- ``M0`` Protección contra sobrescritura accidental de configuraciones canónicas.
- ``M1`` Zoom/Pan (``Viewport2D``), arrastre de vértices y lados, inserción/borrado,
  Undo/Redo, copiar/pegar/duplicar y mediciones en HUD.
- ``M2`` Detección opcional de líneas (``LSD`` / ``HoughLinesP``) cacheada.
- ``M3`` Generación semiautomática de filas y propagación de vecinos en estado ``PROPOSED``.
- ``M4`` Snapping inteligente dependiente del zoom con guarda antideformación.
- ``M5`` Validación geométrica detallada en 4 niveles cacheada por ``_geometry_revision``.
- ``M6`` Asesor de calibración con diagnósticos independientes y puntos de validación.
"""

from dataclasses import dataclass
import logging
import math
from pathlib import Path

import cv2
import numpy as np

from app.calibration.calibration_advisor import (
    CameraCalibrationDiagnosis,
    diagnose_camera_calibration,
)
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
from app.geometry.geometry_validator import (
    DetailedGeometryValidationReport,
    GeometryValidatorConfig,
    validate_geometry_detailed,
)
from app.geometry.line_detector import (
    LineDetectionResult,
    LineDetectorConfig,
    detect_parking_lines,
)
from app.geometry.line_filtering import SearchROI
from app.geometry.parking_space import (
    GeometryValidationReport,
    GroundZone,
    ParkingSpace,
    ValidationSeverity,
)
from app.geometry.row_generator import (
    ProposalStatus,
    SpaceProposal,
    propose_neighbors_from_seeds,
    propose_row_from_band,
)
from app.geometry.snapping import SnapConfig, SnapResult, compute_snap_point
from app.geometry.spatial_analyzer import is_point_inside, validate_spaces
from app.geometry.versioning import resolve_safe_output_path
from app.visualization.geometry_viewer import (
    render_calibration_diagnosis_overlay,
    render_detected_lines_overlay,
    render_proposals_overlay,
    render_schematic_top_down_view,
    render_snap_preview,
    render_spaces_overlay,
    render_top_down_view,
)
from app.visualization.viewport import Viewport2D

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _EditorSnapshot:
    spaces: tuple[ParkingSpace, ...]
    proposals: tuple[SpaceProposal, ...]
    cal_points_px: tuple[tuple[float, float], ...]
    selected_space_id: str | None


def _dist_point_to_segment(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, tuple[float, float]]:
    px, py = pt
    x1, y1 = a
    x2, y2 = b
    dx, dy = x2 - x1, y2 - y1
    lsq = dx * dx + dy * dy
    if lsq < 1e-9:
        return math.hypot(px - x1, py - y1), a
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / lsq))
    proj = (x1 + t * dx, y1 + t * dy)
    return math.hypot(px - proj[0], py - proj[1]), proj


def _interior_angle_deg(
    prev_pt: tuple[float, float],
    cur_pt: tuple[float, float],
    next_pt: tuple[float, float],
) -> float:
    v1x, v1y = prev_pt[0] - cur_pt[0], prev_pt[1] - cur_pt[1]
    v2x, v2y = next_pt[0] - cur_pt[0], next_pt[1] - cur_pt[1]
    n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cos_a))


class PolygonAnnotator:
    """Editor visual OpenCV semiautomático para espacios, propuestas y calibración.

    Controles principales:
        - Clic izquierdo: añadir vértice (polígono/calibración/banda M3) o arrastrar vértice/lado.
        - Rueda ratón / ``+`` / ``-`` / ``0``: zoom centrado en cursor y reinicio de vista.
        - Botón central (arrastrar): pan sobre la imagen ampliada.
        - Clic derecho / ``u`` / ``Backspace``: deshacer punto pendiente o quitar último vértice (>3).
        - ``x``: cancelar dibujo pendiente o rechazar propuesta seleccionada.
        - ``c`` / ``Enter``: cerrar polígono actual (>=3 vértices).
        - ``m``: alternar submodo ``DRAW`` <-> ``EDIT`` (arrastrar vértices/aristas).
        - ``i``: insertar vértice en la arista más cercana al cursor sobre el espacio seleccionado.
        - ``Tab`` / ``n``: ciclar selección entre espacios y propuestas.
        - ``d``: eliminar espacio/propuesta seleccionada.
        - ``D``: propagar vecino propuesto desde el espacio seleccionado (M3).
        - ``z`` / ``y``: Undo / Redo completo.
        - ``p``: pegar copia desplazada del espacio copiado (``copy_selected_space()`` / Ctrl+C).
        - ``l`` / ``L``: activar/ocultar guías de líneas (M2) / alternar LSD <-> Hough.
        - ``g``: activar/desactivar snapping inteligente (M4).
        - ``r``: iniciar/cerrar asistente de fila por 2 rieles (M3 -> 4 clics).
        - ``a`` / ``A``: aceptar propuesta seleccionada / aceptar todas las válidas.
        - ``v``: alternar overlay de validación M5 y mediciones HUD.
        - ``h``: alternar overlay del asesor de calibración M6.
        - ``k``: alternar modo ``POLIGONOS`` <-> ``CALIBRACION``.
        - ``t`` / ``w``: alternar vista superior esquemática/warped y previsualizar.
        - ``s``: validar y guardar configuración en YAML (protegido contra sobrescritura canónica).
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
        *,
        allow_canonical_overwrite: bool = False,
        snap_config: SnapConfig | None = None,
        validator_config: GeometryValidatorConfig | None = None,
        line_detector_config: LineDetectorConfig | None = None,
    ) -> None:
        self.image = reference_image
        self.height, self.width = reference_image.shape[:2]
        self.resolution = (self.width, self.height)
        self.camera_id = camera_id
        self.output_yaml = Path(output_yaml)
        self.allow_canonical_overwrite = bool(allow_canonical_overwrite)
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

        self.viewport = Viewport2D(self.width, self.height)
        self.snap_config = snap_config if snap_config is not None else SnapConfig(enabled=True)
        self.validator_config = validator_config if validator_config is not None else GeometryValidatorConfig()
        self.line_detector_config = (
            line_detector_config if line_detector_config is not None else LineDetectorConfig(method="lsd")
        )

        self.spaces: list[ParkingSpace] = list(initial_spaces) if initial_spaces else []
        self.proposals: list[SpaceProposal] = []
        self.zones: list[GroundZone] = list(initial_zones) if initial_zones else []
        self.search_rois: list[SearchROI] = []
        self.calibration: CameraCalibration | None = initial_calibration
        self._top_down_mode: str = "schematic"  # "schematic" | "warped"
        self._current_poly_px: list[tuple[float, float]] = []
        self._cal_points_px: list[tuple[float, float]] = (
            normalized_to_pixels(initial_calibration.image_points_normalized, self.resolution)
            if initial_calibration is not None
            else []
        )
        self._cal_points_dirty: bool = False
        self._undo_stack: list[_EditorSnapshot] = []
        self._redo_stack: list[_EditorSnapshot] = []
        self._clipboard_space: ParkingSpace | None = None
        self._selected_space_id: str | None = self.spaces[0].space_id if self.spaces else None

        self._mode: str = "polygon"  # "polygon" | "calibration" | "row_band"
        self._edit_submode: str = "draw"  # "draw" | "edit"
        self._band_points_px: list[tuple[float, float]] = []

        # Estado de cursor y arrastre interactivo.
        self._cursor_img_px: tuple[float, float] = (self.width * 0.5, self.height * 0.5)
        self._last_screen_pt: tuple[float, float] = (0.0, 0.0)
        self._dragging_vertex: tuple[str, int] | None = None  # (space_id, vertex_idx)
        self._dragging_edge: tuple[str, int, tuple[float, float]] | None = None
        self._panning: bool = False
        self._last_snap_result: SnapResult | None = None

        # Toggles de capas asistidas.
        self._show_lines: bool = False
        self._show_validation_hud: bool = False
        self._show_cal_advisor: bool = False
        self._snap_enabled: bool = self.snap_config.enabled
        self._dismissed_line_ids: set[int] = set()

        # Caché por dirty flag (evita recalcular Shapely O(N^2) y LSD en cada render).
        self._geometry_revision: int = 1
        self._cached_revision: int = -1
        self._cached_basic_report: GeometryValidationReport | None = None
        self._cached_detailed_report: DetailedGeometryValidationReport | None = None
        self._cached_cal_diagnosis: CameraCalibrationDiagnosis | None = None
        self._lines_cache: LineDetectionResult | None = None
        self._lines_cache_method: str | None = None

        self._status_message: str = (
            "POLIGONOS: clic=vertice, c=cerrar, m=editar, l=lineas, g=snap, r=fila, a=aceptar, s=guardar"
        )
        self._window_name = f"Anotador Semiautomatico - {camera_id}"

    @property
    def selected_space_id(self) -> str | None:
        return self._selected_space_id

    @property
    def validation_recompute_count(self) -> int:
        return self._cached_revision

    def _mark_dirty(self) -> None:
        self._geometry_revision += 1

    def _ensure_caches_fresh(self) -> None:
        if self._cached_revision == self._geometry_revision:
            return
        self._cached_basic_report = validate_spaces(self.spaces)
        cfg = CameraGeometryConfig(
            camera_id=self.camera_id,
            reference_resolution=self.resolution,
            calibration=self.calibration,
            spaces=self.spaces,
            zones=self.zones,
        )
        self._cached_detailed_report = validate_geometry_detailed(cfg, self.validator_config)
        self._cached_cal_diagnosis = diagnose_camera_calibration(cfg)
        self._cached_revision = self._geometry_revision

    def _get_lines_cached(self, force: bool = False) -> LineDetectionResult:
        if (
            not force
            and self._lines_cache is not None
            and self._lines_cache_method == self.line_detector_config.method
        ):
            return self._lines_cache
        self._lines_cache = detect_parking_lines(
            self.image,
            self.line_detector_config,
            search_rois=self.search_rois,
            exclusion_zones=self.zones,
        )
        self._lines_cache_method = self.line_detector_config.method
        return self._lines_cache

    def _make_snapshot(self) -> _EditorSnapshot:
        return _EditorSnapshot(
            spaces=tuple(self.spaces),
            proposals=tuple(self.proposals),
            cal_points_px=tuple(self._cal_points_px),
            selected_space_id=self._selected_space_id,
        )

    def _restore_snapshot(self, snap: _EditorSnapshot) -> None:
        self.spaces = list(snap.spaces)
        self.proposals = list(snap.proposals)
        self._cal_points_px = list(snap.cal_points_px)
        self._selected_space_id = snap.selected_space_id
        self._mark_dirty()

    def _push_undo_state(self) -> None:
        self._undo_stack.append(self._make_snapshot())
        if len(self._undo_stack) > 60:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _next_space_id(self, prefix: str = "S") -> str:
        existing = {s.space_id for s in self.spaces} | {p.space.space_id for p in self.proposals}
        idx = len(self.spaces) + len(self.proposals) + 1
        while f"{prefix}{idx:02d}" in existing:
            idx += 1
        return f"{prefix}{idx:02d}"

    def _all_space_objects(self) -> list[ParkingSpace]:
        return [*self.spaces, *(p.space for p in self.proposals if p.status != ProposalStatus.REJECTED)]

    def _find_space_location(self, space_id: str | None) -> tuple[str, int] | None:
        if space_id is None:
            return None
        for idx, sp in enumerate(self.spaces):
            if sp.space_id == space_id:
                return ("accepted", idx)
        for idx, prop in enumerate(self.proposals):
            if prop.space.space_id == space_id and prop.status != ProposalStatus.REJECTED:
                return ("proposed", idx)
        return None

    def _get_selected_space(self) -> ParkingSpace | None:
        loc = self._find_space_location(self._selected_space_id)
        if loc is None:
            return None
        kind, idx = loc
        return self.spaces[idx] if kind == "accepted" else self.proposals[idx].space

    def _replace_space_by_id(self, space_id: str, new_space: ParkingSpace) -> bool:
        loc = self._find_space_location(space_id)
        if loc is None:
            return False
        kind, idx = loc
        if kind == "accepted":
            self.spaces[idx] = new_space
        else:
            old = self.proposals[idx]
            self.proposals[idx] = SpaceProposal(
                space=new_space,
                status=ProposalStatus.PROPOSED,
                confidence=old.confidence,
                generation_method=old.generation_method,
                used_detected_lines=old.used_detected_lines,
                validation_severity=ValidationSeverity.VALID,
                notes_es=old.notes_es,
            )
        self._mark_dirty()
        return True

    def _select_space_at(self, img_x: float, img_y: float) -> bool:
        for sp in reversed(self._all_space_objects()):
            px_poly = sp.to_pixel_polygon(self.resolution)
            if len(px_poly) >= 3 and is_point_inside((img_x, img_y), px_poly):
                self._selected_space_id = sp.space_id
                self._status_message = f"Seleccionado {sp.space_id}."
                return True
        return False

    def _cycle_selection(self) -> None:
        all_ids = [s.space_id for s in self._all_space_objects()]
        if not all_ids:
            self._selected_space_id = None
            self._status_message = "No hay espacios definidos para seleccionar."
            return
        if self._selected_space_id not in all_ids:
            self._selected_space_id = all_ids[0]
        else:
            idx = (all_ids.index(self._selected_space_id) + 1) % len(all_ids)
            self._selected_space_id = all_ids[idx]
        self._status_message = f"Seleccionado espacio {self._selected_space_id}."

    def _selected_index(self) -> int | None:
        if not self.spaces:
            return None
        if self._selected_space_id is not None:
            for idx, sp in enumerate(self.spaces):
                if sp.space_id == self._selected_space_id:
                    return idx
        return len(self.spaces) - 1

    def _hit_test_vertex(self, img_pt: tuple[float, float], radius_screen_px: float = 8.0) -> tuple[str, int] | None:
        tol_img = radius_screen_px / max(0.1, self.viewport.zoom)
        sel = self._get_selected_space()
        ordered = [sel, *[s for s in self._all_space_objects() if sel is None or s.space_id != sel.space_id]]
        for sp in ordered:
            if sp is None:
                continue
            pts = sp.to_pixel_polygon(self.resolution)
            for idx, (vx, vy) in enumerate(pts):
                if math.hypot(img_pt[0] - vx, img_pt[1] - vy) <= tol_img:
                    return (sp.space_id, idx)
        return None

    def _hit_test_edge(self, img_pt: tuple[float, float], radius_screen_px: float = 8.0) -> tuple[str, int, tuple[float, float]] | None:
        tol_img = radius_screen_px / max(0.1, self.viewport.zoom)
        sp = self._get_selected_space()
        if sp is None:
            return None
        pts = sp.to_pixel_polygon(self.resolution)
        n = len(pts)
        for i in range(n):
            d, proj = _dist_point_to_segment(img_pt, pts[i], pts[(i + 1) % n])
            if d <= tol_img:
                return (sp.space_id, i, proj)
        return None

    def _compute_snap(
        self,
        img_pt: tuple[float, float],
        *,
        exclude_space_id: str | None = None,
        active_polygon_px: list[tuple[float, float]] | None = None,
        editing_vertex_index: int | None = None,
    ) -> SnapResult:
        cfg = SnapConfig(
            enabled=self._snap_enabled,
            tolerance_screen_px=self.snap_config.tolerance_screen_px,
            min_resulting_edge_px=self.snap_config.min_resulting_edge_px,
            snap_to_vertices=self.snap_config.snap_to_vertices,
            snap_to_intersections=self.snap_config.snap_to_intersections,
            snap_to_row_rails=self.snap_config.snap_to_row_rails,
            snap_to_projected_neighbors=self.snap_config.snap_to_projected_neighbors,
            snap_to_segments=self.snap_config.snap_to_segments,
        )
        neighbors = [
            s.to_pixel_polygon(self.resolution)
            for s in self._all_space_objects()
            if s.space_id != exclude_space_id
        ]
        segs = (
            self._lines_cache.active_segments(self._dismissed_line_ids)
            if self._show_lines and self._lines_cache is not None
            else ()
        )
        inters = (
            self._lines_cache.intersections_px
            if self._show_lines and self._lines_cache is not None
            else ()
        )
        return compute_snap_point(
            img_pt,
            zoom_scale=self.viewport.zoom,
            config=cfg,
            neighbor_polygons_px=neighbors,
            detected_segments=segs,
            intersections_px=inters,
            active_polygon_px=active_polygon_px,
            editing_vertex_index=editing_vertex_index,
        )

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        img_pt = self.viewport.screen_to_image(float(x), float(y))

        if event == cv2.EVENT_MOUSEWHEEL:
            factor = 1.25 if flags > 0 else 0.8
            self.viewport.zoom_at(float(x), float(y), factor)
            self._cursor_img_px = self.viewport.screen_to_image(float(x), float(y))
            return

        if event == cv2.EVENT_MBUTTONDOWN:
            self._panning = True
            self._last_screen_pt = (float(x), float(y))
            return
        if event == cv2.EVENT_MBUTTONUP:
            self._panning = False
            return

        if event == cv2.EVENT_MOUSEMOVE:
            if self._panning:
                dx = float(x) - self._last_screen_pt[0]
                dy = float(y) - self._last_screen_pt[1]
                self.viewport.pan_by_screen_delta(dx, dy)
                self._last_screen_pt = (float(x), float(y))
                return
            self._cursor_img_px = img_pt
            if self._dragging_vertex is not None:
                sp_id, v_idx = self._dragging_vertex
                loc = self._find_space_location(sp_id)
                if loc is not None:
                    sp = self.spaces[loc[1]] if loc[0] == "accepted" else self.proposals[loc[1]].space
                    pts = sp.to_pixel_polygon(self.resolution)
                    snap = self._compute_snap(
                        img_pt,
                        exclude_space_id=sp_id,
                        active_polygon_px=pts,
                        editing_vertex_index=v_idx,
                    )
                    self._last_snap_result = snap
                    pts[v_idx] = snap.point_px
                    norm = tuple(pixels_to_normalized(pts, self.resolution))
                    norm = tuple((max(0.0, min(1.0, u)), max(0.0, min(1.0, v))) for u, v in norm)
                    self._replace_space_by_id(
                        sp_id,
                        ParkingSpace(
                            space_id=sp.space_id,
                            camera_id=sp.camera_id,
                            polygon_normalized=norm,
                            reference_resolution=sp.reference_resolution,
                            enabled=sp.enabled,
                            origin=sp.origin,
                            notes=sp.notes,
                        ),
                    )
                return
            if self._dragging_edge is not None:
                sp_id, e_idx, last_pt = self._dragging_edge
                dx = img_pt[0] - last_pt[0]
                dy = img_pt[1] - last_pt[1]
                loc = self._find_space_location(sp_id)
                if loc is not None:
                    sp = self.spaces[loc[1]] if loc[0] == "accepted" else self.proposals[loc[1]].space
                    pts = sp.to_pixel_polygon(self.resolution)
                    n = len(pts)
                    pts[e_idx] = (
                        max(0.0, min(float(self.width), pts[e_idx][0] + dx)),
                        max(0.0, min(float(self.height), pts[e_idx][1] + dy)),
                    )
                    j = (e_idx + 1) % n
                    pts[j] = (
                        max(0.0, min(float(self.width), pts[j][0] + dx)),
                        max(0.0, min(float(self.height), pts[j][1] + dy)),
                    )
                    norm = tuple(pixels_to_normalized(pts, self.resolution))
                    self._replace_space_by_id(
                        sp_id,
                        ParkingSpace(
                            space_id=sp.space_id,
                            camera_id=sp.camera_id,
                            polygon_normalized=norm,
                            reference_resolution=sp.reference_resolution,
                            enabled=sp.enabled,
                            origin=sp.origin,
                            notes=sp.notes,
                        ),
                    )
                    self._dragging_edge = (sp_id, e_idx, img_pt)
                return
            if self._mode == "polygon" and self._snap_enabled:
                self._last_snap_result = self._compute_snap(
                    img_pt,
                    active_polygon_px=self._current_poly_px if self._current_poly_px else None,
                )
            else:
                self._last_snap_result = None
            return

        if event == cv2.EVENT_LBUTTONUP:
            self._dragging_vertex = None
            self._dragging_edge = None
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if self._mode == "row_band":
                self._band_points_px.append(img_pt)
                if len(self._band_points_px) == 4:
                    self._run_row_proposal_from_band()
                else:
                    self._status_message = (
                        f"FILA M3: punto {len(self._band_points_px)}/4 (2 riel frontal, 2 riel trasero)."
                    )
                return

            if self._mode == "calibration":
                self._cal_points_px.append(img_pt)
                self._cal_points_dirty = True
                self._mark_dirty()
                return

            # Modo polygon: Shift+clic selecciona espacio.
            if not self._current_poly_px and (flags & cv2.EVENT_FLAG_SHIFTKEY):
                if self._select_space_at(img_pt[0], img_pt[1]):
                    return

            # Submodo EDIT: arrastrar vértice o lado, o seleccionar espacio.
            if self._edit_submode == "edit" and not self._current_poly_px:
                v_hit = self._hit_test_vertex(img_pt)
                if v_hit is not None:
                    self._push_undo_state()
                    self._selected_space_id = v_hit[0]
                    self._dragging_vertex = v_hit
                    return
                e_hit = self._hit_test_edge(img_pt)
                if e_hit is not None:
                    self._push_undo_state()
                    self._dragging_edge = e_hit
                    return
                self._select_space_at(img_pt[0], img_pt[1])
                return

            # En DRAW sin dibujo abierto, permitir arrastrar un vértice ya cercano del seleccionado.
            if not self._current_poly_px and self._selected_space_id is not None:
                v_hit = self._hit_test_vertex(img_pt, radius_screen_px=6.0)
                if v_hit is not None and v_hit[0] == self._selected_space_id:
                    self._push_undo_state()
                    self._dragging_vertex = v_hit
                    return

            # Añadir vértice con snapping opcional y prevención de microaristas/doble clic.
            pt_to_add = img_pt
            if self._snap_enabled and (self._show_lines or self.spaces or self.proposals):
                snap = self._compute_snap(
                    img_pt,
                    active_polygon_px=self._current_poly_px if self._current_poly_px else None,
                )
                self._last_snap_result = snap
                if snap.snapped:
                    pt_to_add = snap.point_px

            if self._current_poly_px:
                lx, ly = self._current_poly_px[-1]
                if math.hypot(pt_to_add[0] - lx, pt_to_add[1] - ly) < 3.0:
                    self._status_message = "Vértice ignorado (<3 px del anterior) para evitar microarista."
                    return
            self._current_poly_px.append(pt_to_add)
        elif event == cv2.EVENT_RBUTTONDOWN:
            if self._edit_submode == "edit" and (flags & cv2.EVENT_FLAG_CTRLKEY):
                self._delete_vertex_near(img_pt)
            else:
                self._undo_last_point()

    def _delete_vertex_near(self, img_pt: tuple[float, float]) -> None:
        v_hit = self._hit_test_vertex(img_pt)
        if v_hit is None:
            return
        sp_id, v_idx = v_hit
        loc = self._find_space_location(sp_id)
        if loc is None:
            return
        sp = self.spaces[loc[1]] if loc[0] == "accepted" else self.proposals[loc[1]].space
        if len(sp.polygon_normalized) <= 3:
            self._status_message = f"{sp_id} requiere al menos 3 vértices."
            return
        self._push_undo_state()
        new_norm = sp.polygon_normalized[:v_idx] + sp.polygon_normalized[v_idx + 1 :]
        self._replace_space_by_id(
            sp_id,
            ParkingSpace(
                space_id=sp.space_id,
                camera_id=sp.camera_id,
                polygon_normalized=new_norm,
                reference_resolution=sp.reference_resolution,
                enabled=sp.enabled,
                origin=sp.origin,
                notes=sp.notes,
            ),
        )
        self._status_message = f"Vértice #{v_idx} eliminado de {sp_id}."

    def insert_vertex_on_selected(self, img_pt: tuple[float, float] | None = None) -> bool:
        """Inserta un nuevo vértice en la arista más cercana al cursor del espacio seleccionado."""
        sp = self._get_selected_space()
        if sp is None:
            self._status_message = "Selecciona un espacio para insertar vértice."
            return False
        probe = img_pt if img_pt is not None else self._cursor_img_px
        pts = sp.to_pixel_polygon(self.resolution)
        n = len(pts)
        best_i = 0
        best_d = float("inf")
        best_p = probe
        for i in range(n):
            d, proj = _dist_point_to_segment(probe, pts[i], pts[(i + 1) % n])
            if d < best_d:
                best_d = d
                best_i = i
                best_p = proj
        self._push_undo_state()
        pts.insert(best_i + 1, best_p)
        norm = tuple(pixels_to_normalized(pts, self.resolution))
        self._replace_space_by_id(
            sp.space_id,
            ParkingSpace(
                space_id=sp.space_id,
                camera_id=sp.camera_id,
                polygon_normalized=norm,
                reference_resolution=sp.reference_resolution,
                enabled=sp.enabled,
                origin=sp.origin,
                notes=sp.notes,
            ),
        )
        self._status_message = f"Vértice insertado en {sp.space_id} ({len(pts)} vértices)."
        return True

    def copy_selected_space(self) -> bool:
        sp = self._get_selected_space()
        if sp is None:
            return False
        self._clipboard_space = sp
        self._status_message = f"Copiado {sp.space_id} al portapapeles (p para pegar)."
        return True

    def paste_space(self, offset_px: tuple[float, float] = (24.0, 12.0)) -> bool:
        if self._clipboard_space is None:
            self._status_message = "Portapapeles vacío."
            return False
        src = self._clipboard_space
        pts = src.to_pixel_polygon(self.resolution)
        shifted = [
            (
                max(0.0, min(float(self.width), x + offset_px[0])),
                max(0.0, min(float(self.height), y + offset_px[1])),
            )
            for x, y in pts
        ]
        new_id = self._next_space_id(prefix="P")
        new_sp = ParkingSpace(
            space_id=new_id,
            camera_id=self.camera_id,
            polygon_normalized=tuple(pixels_to_normalized(shifted, self.resolution)),
            reference_resolution=self.resolution,
            enabled=True,
            origin=src.origin,
            notes=f"Copia pegada de {src.space_id}",
        )
        self._push_undo_state()
        self.proposals.append(
            SpaceProposal(
                space=new_sp,
                status=ProposalStatus.PROPOSED,
                confidence=0.7,
                generation_method="clipboard_paste",
                notes_es=new_sp.notes,
            )
        )
        self._selected_space_id = new_id
        self._mark_dirty()
        self._status_message = f"Pegado {new_id} como PROPOSED (a=aceptar)."
        return True

    def duplicate_selected_as_neighbor(self, count: int = 1) -> bool:
        sp = self._get_selected_space()
        if sp is None:
            self._status_message = "Selecciona un espacio semilla para propagar vecino."
            return False
        res = propose_neighbors_from_seeds(
            seed_spaces=[sp],
            count=count,
            direction="forward",
            existing_spaces=self._all_space_objects(),
            id_prefix="P",
        )
        if not res.proposals:
            self._status_message = res.intervention_reason or "No se pudo propagar vecino."
            return False
        self._push_undo_state()
        self.proposals.extend(res.proposals)
        self._selected_space_id = res.proposals[0].space.space_id
        self._mark_dirty()
        self._status_message = f"Generadas {len(res.proposals)} propuesta(s) vecina(s) en estado PROPOSED."
        return True

    def _run_row_proposal_from_band(self) -> None:
        if len(self._band_points_px) < 4:
            return
        front_rail = self._band_points_px[:2]
        back_rail = self._band_points_px[2:4]
        self._band_points_px.clear()
        self._mode = "polygon"

        lines = self._get_lines_cached()
        seed = self._get_selected_space()
        res = propose_row_from_band(
            camera_id=self.camera_id,
            resolution=self.resolution,
            front_rail_px=front_rail,
            back_rail_px=back_rail,
            line_result=lines,
            seed_spaces=[seed] if seed is not None else (),
            existing_spaces=self._all_space_objects(),
            calibration=self.calibration,
            validator_cfg=self.validator_config,
        )
        if res.requires_user_intervention or not res.proposals:
            self._status_message = res.intervention_reason or "Evidencia insuficiente para generar fila."
            return
        self._push_undo_state()
        self.proposals.extend(res.proposals)
        self._selected_space_id = res.proposals[0].space.space_id
        self._mark_dirty()
        self._status_message = (
            f"Fila M3: {len(res.proposals)} propuesta(s) PROPOSED "
            f"(div_obs={res.detected_divider_count}, div_inf={res.inferred_divider_count})."
        )

    def accept_selected_proposal(self) -> bool:
        loc = self._find_space_location(self._selected_space_id)
        if loc is None or loc[0] != "proposed":
            self._status_message = "La selección actual no es una propuesta pendiente."
            return False
        self._push_undo_state()
        prop = self.proposals.pop(loc[1])
        self.spaces.append(prop.space)
        self._selected_space_id = prop.space.space_id
        self._mark_dirty()
        self._status_message = f"Aceptada propuesta {prop.space.space_id} -> ACCEPTED."
        return True

    def accept_all_valid_proposals(self) -> int:
        accepted = 0
        remaining: list[SpaceProposal] = []
        self._push_undo_state()
        for prop in self.proposals:
            if prop.status == ProposalStatus.PROPOSED:
                self.spaces.append(prop.space)
                accepted += 1
            elif prop.status != ProposalStatus.REJECTED:
                remaining.append(prop)
        self.proposals = remaining
        self._mark_dirty()
        self._status_message = f"Aceptadas {accepted} propuesta(s) válidas en lote."
        return accepted

    def reject_selected_proposal(self) -> bool:
        loc = self._find_space_location(self._selected_space_id)
        if loc is None or loc[0] != "proposed":
            return False
        self._push_undo_state()
        removed = self.proposals.pop(loc[1])
        self._selected_space_id = self.spaces[-1].space_id if self.spaces else None
        self._mark_dirty()
        self._status_message = f"Propuesta {removed.space.space_id} rechazada."
        return True

    def _undo_last_point(self) -> None:
        if self._mode == "row_band" and self._band_points_px:
            self._band_points_px.pop()
            self._status_message = f"Punto de banda eliminado ({len(self._band_points_px)}/4)."
            return
        if self._mode == "polygon":
            if self._current_poly_px:
                self._current_poly_px.pop()
                self._status_message = f"Vertice pendiente eliminado ({len(self._current_poly_px)} restantes)."
                return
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
                    self._mark_dirty()
                    self._status_message = (
                        f"Vertice eliminado de {sp.space_id} ({len(updated.polygon_normalized)} vertices)."
                    )
                else:
                    self._status_message = f"No se pudo quitar vertice: {report.errors[-1].message}"
        elif self._mode == "calibration" and self._cal_points_px:
            self._cal_points_px.pop()
            self._cal_points_dirty = True
            self._mark_dirty()
            self._status_message = f"Punto de calibracion eliminado ({len(self._cal_points_px)} restantes)."

    def _cancel_current_polygon(self) -> None:
        if self._current_poly_px:
            self._current_poly_px.clear()
            self._status_message = "Poligono en dibujo cancelado."
        elif self._mode == "row_band":
            self._band_points_px.clear()
            self._mode = "polygon"
            self._status_message = "Asistente de fila M3 cancelado."
        elif self.reject_selected_proposal():
            return

    def _delete_selected_space(self) -> None:
        loc = self._find_space_location(self._selected_space_id)
        if loc is not None and loc[0] == "proposed":
            self.reject_selected_proposal()
            return
        idx = self._selected_index()
        if idx is None:
            self._status_message = "No hay espacios para eliminar."
            return
        self._push_undo_state()
        removed = self.spaces.pop(idx)
        self._selected_space_id = self.spaces[min(idx, len(self.spaces) - 1)].space_id if self.spaces else None
        self._mark_dirty()
        self._status_message = f"Eliminado {removed.space_id} (z para deshacer, y rehacer)."

    def _undo_spaces_action(self) -> None:
        if not self._undo_stack:
            self._status_message = "Nada para deshacer."
            return
        self._redo_stack.append(self._make_snapshot())
        self._restore_snapshot(self._undo_stack.pop())
        self._status_message = f"Accion deshecha (espacios={len(self.spaces)}, prop={len(self.proposals)})."

    def _redo_spaces_action(self) -> None:
        if not self._redo_stack:
            self._status_message = "Nada para rehacer."
            return
        self._undo_stack.append(self._make_snapshot())
        self._restore_snapshot(self._redo_stack.pop())
        self._status_message = f"Accion rehecha (espacios={len(self.spaces)}, prop={len(self.proposals)})."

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
        self._mark_dirty()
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
        self._mark_dirty()
        if report.overlaps:
            detail = ", ".join(
                f"{ov.space_id_a}-{ov.space_id_b} ({ov.overlap_pct_a:.1f}%/{ov.overlap_pct_b:.1f}%)"
                for ov in report.overlaps[:2]
            )
            self._status_message = f"Agregado {space.space_id} | ADVERTENCIA: {detail}"
        else:
            self._status_message = f"Agregado {space.space_id} (total={len(self.spaces)})."

    def _try_compute_calibration(self) -> CameraCalibration | None:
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
            self._mark_dirty()
            self._status_message = (
                f"Calibracion OK | cond={cal.condition_number:.1e} | "
                f"reproj_img={cal.reprojection_error_image_max:.2f}px"
            )
            return cal
        except CalibrationError as exc:
            self._status_message = f"ERROR calibracion: {exc}"
            return None

    def _save_to_yaml(self) -> bool:
        if self._cal_points_dirty and len(self._cal_points_px) == 4:
            self._try_compute_calibration()
        try:
            safe_path = resolve_safe_output_path(
                self.output_yaml,
                allow_canonical_overwrite=self.allow_canonical_overwrite,
            )
        except GeometryError as exc:
            self._status_message = f"PROTEGIDO: {exc}"
            return False

        cfg = CameraGeometryConfig(
            camera_id=self.camera_id,
            reference_resolution=self.resolution,
            calibration=self.calibration,
            spaces=self.spaces,
            zones=self.zones,
        )
        try:
            report = save_camera_geometry(cfg, safe_path, allow_warnings=True)
            pending = len(self.proposals)
            extra_prop = f" | {pending} propuesta(s) pendientes sin guardar" if pending else ""
            if report.overlaps:
                detail = ", ".join(
                    f"{ov.space_id_a}-{ov.space_id_b} ({ov.overlap_pct_a:.1f}%/{ov.overlap_pct_b:.1f}%)"
                    for ov in report.overlaps[:2]
                )
                self._status_message = f"Guardado {safe_path.name} | ADVERTENCIA: {detail}{extra_prop}"
            else:
                self._status_message = f"Guardado {safe_path.name} (0 advertencias){extra_prop}."
            return True
        except GeometryError as exc:
            self._status_message = f"ERROR al guardar: {exc}"
            return False

    def _draw_measurements_hud(self, canvas: np.ndarray) -> None:
        sp = self._get_selected_space()
        pts = self._current_poly_px if self._current_poly_px else (sp.to_pixel_polygon(self.resolution) if sp else [])
        n = len(pts)
        if n < 2:
            return
        for i in range(n if not self._current_poly_px else n - 1):
            p1, p2 = pts[i], pts[(i + 1) % n]
            length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            mx, my = int(round(0.5 * (p1[0] + p2[0]))), int(round(0.5 * (p1[1] + p2[1])))
            cv2.putText(canvas, f"{length:.0f}px", (mx + 2, my - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 0), 1, cv2.LINE_AA)
        if n >= 3:
            ang = _interior_angle_deg(pts[-2], pts[-1], pts[0])
            pt = (int(round(pts[-1][0])), int(round(pts[-1][1])))
            cv2.putText(canvas, f"{ang:.0f}deg", (pt[0] + 6, pt[1] + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 220, 255), 1, cv2.LINE_AA)

    def _render(self) -> np.ndarray:
        self._ensure_caches_fresh()
        assert self._cached_basic_report is not None

        base = self.image
        if self._show_lines:
            lines = self._get_lines_cached()
            base = render_detected_lines_overlay(base, list(lines.segments), self._dismissed_line_ids)

        canvas = render_spaces_overlay(
            base,
            self.spaces,
            overlaps=self._cached_basic_report.overlaps,
            selected_space_id=self._selected_space_id,
        )
        if self.proposals:
            canvas = render_proposals_overlay(
                canvas, self.proposals, self.resolution, selected_space_id=self._selected_space_id
            )
        if self._show_cal_advisor and self._cached_cal_diagnosis is not None:
            canvas = render_calibration_diagnosis_overlay(canvas, self._cached_cal_diagnosis)

        # ROIs de búsqueda independientes por cámara (sin mezclar con spaces ni zones).
        for roi in self.search_rois:
            if not roi.enabled:
                continue
            r_pts = roi.to_pixel_polygon(self.resolution)
            if len(r_pts) >= 3:
                arr = np.asarray([(int(round(x)), int(round(y))) for x, y in r_pts], dtype=np.int32)
                cv2.polylines(canvas, [arr], isClosed=True, color=(255, 255, 200), thickness=2, lineType=cv2.LINE_AA)

        # Polígono en edición o banda M3.
        if self._current_poly_px:
            pts = np.asarray([(int(round(x)), int(round(y))) for x, y in self._current_poly_px], dtype=np.int32)
            for px, py in self._current_poly_px:
                cv2.circle(canvas, (int(round(px)), int(round(py))), 5, (0, 255, 255), -1)
            if len(pts) >= 2:
                cv2.polylines(canvas, [pts], isClosed=False, color=(0, 255, 255), thickness=2)

        if self._band_points_px:
            for idx, (bx, by) in enumerate(self._band_points_px, start=1):
                bi = (int(round(bx)), int(round(by)))
                cv2.circle(canvas, bi, 6, (0, 200, 255), -1)
                cv2.putText(canvas, f"B{idx}", (bi[0] + 6, bi[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)

        if self._show_validation_hud:
            self._draw_measurements_hud(canvas)

        if self._last_snap_result is not None and self._snap_enabled:
            canvas = render_snap_preview(canvas, self._last_snap_result)

        for idx, (px, py) in enumerate(self._cal_points_px, start=1):
            pt = (int(round(px)), int(round(py)))
            cv2.circle(canvas, pt, 6, (255, 0, 255), -1)
            cv2.putText(canvas, f"P{idx}", (pt[0] + 8, max(20, pt[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2)

        # Aplicar zoom/pan ANTES de pintar la barra de estado fija.
        view = self.viewport.render_view(canvas)

        bar_h = 56
        roi = view[max(0, self.height - bar_h) : self.height, 0 : self.width]
        dark = np.zeros_like(roi)
        cv2.addWeighted(dark, 0.74, roi, 0.26, 0, dst=roi)

        sel_lbl = self._selected_space_id or "ninguno"
        val_lbl = ""
        if self._show_validation_hud and self._cached_detailed_report is not None:
            c = self._cached_detailed_report.counts_by_status
            val_lbl = f" | M5 E:{c.get('error',0)} W:{c.get('warning',0)} I:{c.get('info',0)} V:{c.get('valid',0)}"
        header = (
            f"Modo:{self._mode.upper()}/{self._edit_submode.upper()} | "
            f"Zoom:{self.viewport.zoom:.1f}x | Acc:{len(self.spaces)} Prop:{len(self.proposals)} | "
            f"Sel:{sel_lbl} | Snap:{'ON' if self._snap_enabled else 'OFF'}{val_lbl}"
        )
        cv2.putText(view, header, (10, self.height - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(view, self._status_message, (10, self.height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1, cv2.LINE_AA)
        return view

    def handle_key(self, key: int) -> bool:
        """Procesa una tecla; retorna ``False`` cuando el usuario solicita salir."""
        if key in (ord("q"), 27):
            return False
        if key in (ord("u"), 8):
            self._undo_last_point()
        elif key == ord("x"):
            self._cancel_current_polygon()
        elif key in (ord("c"), 13):
            self._close_current_polygon()
        elif key == 3:  # Ctrl+C
            self.copy_selected_space()
        elif key in (9, ord("n")):
            self._cycle_selection()
        elif key == ord("d"):
            self._delete_selected_space()
        elif key == ord("D"):
            self.duplicate_selected_as_neighbor(count=1)
        elif key == ord("z"):
            self._undo_spaces_action()
        elif key == ord("y"):
            self._redo_spaces_action()
        elif key == ord("p"):
            self.paste_space()
        elif key == ord("e"):
            self._toggle_selected_enabled()
        elif key == ord("m"):
            self._edit_submode = "edit" if self._edit_submode == "draw" else "draw"
            self._status_message = f"Submodo: {self._edit_submode.upper()}."
        elif key == ord("i"):
            self.insert_vertex_on_selected()
        elif key == ord("g"):
            self._snap_enabled = not self._snap_enabled
            self._status_message = f"Snapping M4: {'ACTIVADO' if self._snap_enabled else 'DESACTIVADO'}."
        elif key == ord("l"):
            self._show_lines = not self._show_lines
            if self._show_lines:
                res = self._get_lines_cached()
                self._status_message = f"Lineas M2 ({res.method}): {res.merged_count} segmentos ({res.elapsed_ms:.0f} ms)."
            else:
                self._status_message = "Guias de lineas M2 ocultas."
        elif key == ord("L"):
            new_m = "hough" if self.line_detector_config.method == "lsd" else "lsd"
            self.line_detector_config = LineDetectorConfig(
                method=new_m,
                use_clahe=self.line_detector_config.use_clahe,
                use_tophat_paint_filter=self.line_detector_config.use_tophat_paint_filter,
            )
            self._show_lines = True
            res = self._get_lines_cached(force=True)
            self._status_message = f"Metodo M2 -> {new_m.upper()}: {res.merged_count} seg ({res.elapsed_ms:.0f} ms)."
        elif key == ord("r"):
            self._mode = "row_band" if self._mode != "row_band" else "polygon"
            self._band_points_px.clear()
            self._status_message = (
                "FILA M3: marca 2 pts del riel frontal y 2 pts del riel trasero."
                if self._mode == "row_band"
                else "Asistente de fila M3 cerrado."
            )
        elif key == ord("a"):
            self.accept_selected_proposal()
        elif key == ord("A"):
            self.accept_all_valid_proposals()
        elif key == ord("v"):
            self._show_validation_hud = not self._show_validation_hud
            self._status_message = f"Validacion M5 + HUD: {'ON' if self._show_validation_hud else 'OFF'}."
        elif key == ord("h"):
            self._show_cal_advisor = not self._show_cal_advisor
            self._status_message = f"Asesor calibracion M6: {'ON' if self._show_cal_advisor else 'OFF'}."
        elif key == ord("o"):
            if len(self._current_poly_px) >= 3:
                norm_roi = tuple(pixels_to_normalized(self._current_poly_px, self.resolution))
                norm_roi = tuple((max(0.0, min(1.0, x)), max(0.0, min(1.0, y))) for x, y in norm_roi)
                roi_id = f"ROI_{len(self.search_rois) + 1:02d}"
                self.search_rois.append(
                    SearchROI(
                        roi_id=roi_id,
                        camera_id=self.camera_id,
                        polygon_normalized=norm_roi,
                        reference_resolution=self.resolution,
                    )
                )
                self._current_poly_px.clear()
                self._lines_cache = None
                self._status_message = f"Creada {roi_id} para deteccion de lineas (O=limpiar ROIs)."
            else:
                self._status_message = "Dibuja >=3 puntos y pulsa 'o' para crear SearchROI (O=limpiar ROIs)."
        elif key == ord("O"):
            self.search_rois.clear()
            self._lines_cache = None
            self._status_message = "ROIs de busqueda limpiadas (espacios y zonas intactos)."
        elif key in (ord("+"), ord("=")):
            self.viewport.zoom_at(self.width * 0.5, self.height * 0.5, 1.25)
        elif key == ord("-"):
            self.viewport.zoom_at(self.width * 0.5, self.height * 0.5, 0.8)
        elif key == ord("0"):
            self.viewport.reset()
        elif key == ord("k"):
            self._mode = "calibration" if self._mode != "calibration" else "polygon"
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
        """Ejecuta el bucle interactivo y retorna la configuración aceptada en memoria."""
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
