"""Servicio puente entre la API web y el Asistente de 5 Etapas ``AssistantSession``.

Toda la lógica geométrica (Auto-ROI, homografía proyectiva, detección de filas,
divisores compartidos, quads proyectivos, propagación +N y validación Shapely)
permanece en el backend existente. La interfaz web actúa como cliente visual.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

from app.api.schemas import (
    CalibrationSpaceDTO,
    CalibrationStabilityDTO,
    CalibrationValidationIssueDTO,
    CalibrationWizardStateDTO,
    CalibrationZoneDTO,
    DetectedRowDTO,
    EditableDividerDTO,
    EditableRowDTO,
)
from app.calibration.coordinate_mapper import pixels_to_normalized
from app.calibration.perspective_transform import PerspectiveTransformer
from app.common.enums import PlaneUnit
from app.common.exceptions import ParkingVisionError
from app.geometry.assistant_session import AssistantSession, AssistantStage
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.line_filtering import ConfidenceTier, SearchROI
from app.geometry.parking_space import (
    ParkingSpace,
    SpaceOrigin,
    ValidationSeverity,
    ZoneType,
)
from app.geometry.row_generator import ProposalStatus, SpaceProposal
from app.services.persistence import AppPersistence, CameraRecord
from app.services.source_service import encode_jpeg, extract_reference_frame

logger = logging.getLogger(__name__)

_STAGE_META: dict[AssistantStage, tuple[int, str, str]] = {
    AssistantStage.STAGE_1_PARKING_AREA: (
        1,
        "Zona de parqueo",
        "Ajusta el área iluminada para cubrir los espacios y excluye carriles u obstáculos si hace falta.",
    ),
    AssistantStage.STAGE_2_CALIBRATION: (
        2,
        "Corregir perspectiva",
        "Arrastra las 4 esquinas de la malla hasta que las líneas del suelo queden paralelas en la vista superior.",
    ),
    AssistantStage.STAGE_3_ROW_DETECTION: (
        3,
        "Detectar filas",
        "Activa las filas correctas, ajusta el número de plazas o traza una fila manual con frente y fondo.",
    ),
    AssistantStage.STAGE_4_SPACE_EDITING: (
        4,
        "Crear y ajustar plazas",
        "Arrastra divisiones compartidas, mueve esquinas o crea plazas nuevas con las herramientas de ratón.",
    ),
    AssistantStage.STAGE_5_REVIEW_AND_SAVE: (
        5,
        "Revisar y guardar",
        "Confirma las plazas dudosas, corrige cualquier conflicto y guarda la configuración del parqueadero.",
    ),
}


@dataclass
class _ManagedSession:
    session: AssistantSession
    camera_name: str
    reference_timestamp_sec: float
    has_unsaved_changes: bool = False
    saved_yaml_path: str | None = None
    lock: threading.RLock = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.lock is None:
            self.lock = threading.RLock()


class CalibrationService:
    """Administra sesiones ``AssistantSession`` activas por cámara."""

    def __init__(self, persistence: AppPersistence) -> None:
        self.persistence = persistence
        self._sessions: dict[str, _ManagedSession] = {}
        self._registry_lock = threading.RLock()

    def _get_or_init(
        self,
        camera: CameraRecord,
        *,
        force_reload: bool = False,
        timestamp_sec: float | None = None,
    ) -> _ManagedSession:
        with self._registry_lock:
            existing = self._sessions.get(camera.camera_id)
            if existing is not None and not force_reload and timestamp_sec is None:
                return existing

            target_ts = (
                float(timestamp_sec)
                if timestamp_sec is not None
                else (existing.reference_timestamp_sec if existing is not None else 0.0)
            )
            frame_bgr, actual_ts = extract_reference_frame(
                camera.raw_source,
                camera.source_type,
                timestamp_sec=target_ts,
            )

            init_spaces = ()
            init_cal = None
            init_zones = ()
            yaml_path = (
                Path(camera.geometry_yaml_path)
                if camera.geometry_yaml_path and Path(camera.geometry_yaml_path).is_file()
                else self.persistence.geometries_dir / f"{camera.camera_id}_geometry.yaml"
            )
            if yaml_path.is_file():
                try:
                    geom = load_camera_geometry(yaml_path)
                    init_spaces = tuple(geom.spaces)
                    init_cal = geom.calibration
                    init_zones = tuple(geom.zones)
                except Exception as exc:
                    logger.warning("No se pudo precargar YAML previo para %s: %s", camera.camera_id, exc)

            # Garantizar que nunca se escriba en data/configurations/
            target_out = self.persistence.geometries_dir / f"{camera.camera_id}_geometry.yaml"
            session = AssistantSession(
                reference_image=frame_bgr,
                camera_id=camera.camera_id,
                output_yaml=target_out,
                initial_spaces=init_spaces,
                initial_calibration=init_cal,
                initial_zones=init_zones,
                allow_canonical_overwrite=False,
                draft_dir=self.persistence.geometries_dir,
            )
            managed = _ManagedSession(
                session=session,
                camera_name=camera.name,
                reference_timestamp_sec=actual_ts,
                has_unsaved_changes=False,
                saved_yaml_path=str(yaml_path) if yaml_path.is_file() else None,
            )
            self._sessions[camera.camera_id] = managed
            return managed

    def start_or_get(
        self,
        camera_id: str,
        *,
        force_reload: bool = False,
        timestamp_sec: float | None = None,
    ) -> CalibrationWizardStateDTO:
        camera = self.persistence.get_camera(camera_id)
        managed = self._get_or_init(camera, force_reload=force_reload, timestamp_sec=timestamp_sec)
        with managed.lock:
            return self._build_dto(camera, managed)

    def get_state(self, camera_id: str) -> CalibrationWizardStateDTO:
        return self.start_or_get(camera_id, force_reload=False)

    def get_reference_jpeg(self, camera_id: str) -> bytes:
        camera = self.persistence.get_camera(camera_id)
        managed = self._get_or_init(camera)
        with managed.lock:
            return encode_jpeg(managed.session.image, quality=85)

    def get_rectified_preview_jpeg(self, camera_id: str) -> bytes:
        camera = self.persistence.get_camera(camera_id)
        managed = self._get_or_init(camera)
        with managed.lock:
            cal = managed.session.calibration
            out_size = (720, 480)
            if cal is None or not cal.is_valid:
                blank = np.full((out_size[1], out_size[0], 3), 24, dtype=np.uint8)
                cv2.putText(
                    blank,
                    "Ajusta las 4 esquinas para ver la vista superior",
                    (40, out_size[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (140, 175, 220),
                    2,
                    cv2.LINE_AA,
                )
                return encode_jpeg(blank, quality=82)
            transformer = PerspectiveTransformer(cal)
            warped = transformer.warp_image(managed.session.image, output_size=out_size)
            if managed.session.calibration_grid is not None:
                pts_canvas = np.asarray(
                    [
                        transformer.plane_point_to_canvas(pt, output_size=out_size)
                        for pt in managed.session.calibration_grid.plane_points
                    ],
                    dtype=np.int32,
                )
                cv2.polylines(warped, [pts_canvas], True, (80, 220, 145), 2, cv2.LINE_AA)
            return encode_jpeg(warped, quality=84)

    def close_session(self, camera_id: str) -> None:
        with self._registry_lock:
            self._sessions.pop(camera_id, None)

    def _pt(self, raw: Any) -> tuple[float, float]:
        return (float(raw[0]), float(raw[1]))

    def _pts(self, raw: Any) -> list[tuple[float, float]]:
        return [(float(p[0]), float(p[1])) for p in raw]

    def apply_action(
        self,
        camera_id: str,
        action: str,
        payload: dict[str, Any],
    ) -> CalibrationWizardStateDTO:
        camera = self.persistence.get_camera(camera_id)
        managed = self._get_or_init(camera)
        with managed.lock:
            s = managed.session
            act = action.strip().lower()
            dirty = False

            if act == "set_stage":
                stage = AssistantStage(str(payload["stage"]))
                s.go_to_stage(stage)
            elif act == "undo":
                dirty = s.undo()
            elif act == "redo":
                dirty = s.redo()
            # --- Paso 1: Zona de parqueo y exclusiones ---
            elif act == "auto_roi":
                s.run_auto_roi()
                dirty = True
            elif act == "move_roi_corner":
                s.push_undo()
                s.move_roi_corner(int(payload["index"]), self._pt(payload["point_px"]))
                dirty = True
            elif act == "set_roi_polygon":
                pts_px = self._pts(payload["polygon_px"])
                if len(pts_px) >= 3:
                    s.push_undo()
                    norm = tuple(
                        (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
                        for x, y in pixels_to_normalized(pts_px, s.resolution)
                    )
                    s.search_roi = SearchROI(
                        roi_id=f"{s.camera_id}_auto_roi",
                        camera_id=s.camera_id,
                        polygon_normalized=norm,
                        reference_resolution=s.resolution,
                    )
                    s.roi_user_modified = True
                    s._line_result = None
                    s.status_message_es = "Zona de parqueo actualizada."
                    dirty = True
            elif act == "add_zone":
                zt = ZoneType(str(payload.get("zone_type", ZoneType.DRIVING_LANE.value)))
                pts_px = self._pts(payload["polygon_px"])
                label = str(payload.get("label", ""))
                if s.add_ground_zone(zt, pts_px, label=label) is not None:
                    dirty = True
            elif act == "remove_zone":
                dirty = s.remove_ground_zone(str(payload["zone_id"]))
            # --- Paso 2: Calibración proyectiva ---
            elif act == "auto_calibrate":
                s.run_auto_calibration()
                dirty = True
            elif act == "move_cal_corner":
                if s.calibration_grid is not None:
                    res = s.calibration_grid.move_corner(int(payload["index"]), self._pt(payload["point_px"]))
                    s.status_message_es = res.message_es
                    s.invalidate_validation()
                    dirty = res.accepted_change
            elif act == "move_cal_edge":
                if s.calibration_grid is not None:
                    res = s.calibration_grid.move_edge(int(payload["index"]), self._pt(payload["delta_px"]))
                    s.status_message_es = res.message_es
                    s.invalidate_validation()
                    dirty = res.accepted_change
            elif act == "set_stall_angle":
                if s.calibration_grid is not None:
                    res = s.calibration_grid.set_stall_angle(float(payload["angle_deg"]))
                    s.status_message_es = res.message_es
                    s.invalidate_validation()
                    dirty = res.accepted_change
            elif act == "set_metric_dimensions":
                if s.calibration_grid is not None:
                    wm = payload.get("width_m")
                    hm = payload.get("height_m")
                    res = s.calibration_grid.set_metric_dimensions(
                        float(wm) if wm is not None else None,
                        float(hm) if hm is not None else None,
                    )
                    s.status_message_es = res.message_es
                    s.invalidate_validation()
                    dirty = res.accepted_change
            elif act == "reset_calibration":
                if s.calibration_grid is not None:
                    res = s.calibration_grid.reset_to_auto()
                    s.status_message_es = res.message_es
                    s.invalidate_validation()
                    dirty = True
            # --- Paso 3: Detección de filas ---
            elif act == "auto_detect_rows":
                s.run_auto_row_detection()
                dirty = True
            elif act == "toggle_row":
                s.toggle_row_active(str(payload["row_id"]))
                dirty = True
            elif act == "adjust_row_count":
                s.adjust_row_stall_count(str(payload["row_id"]), int(payload["delta"]))
                dirty = True
            elif act == "update_row_rails":
                front = (self._pt(payload["front_rail_px"][0]), self._pt(payload["front_rail_px"][1]))
                back = (self._pt(payload["back_rail_px"][0]), self._pt(payload["back_rail_px"][1]))
                dirty = s.update_detected_row_rails(str(payload["row_id"]), front, back)
            elif act == "discard_row":
                dirty = s.discard_detected_row(str(payload["row_id"]))
            elif act == "add_manual_row":
                front = (self._pt(payload["front_rail_px"][0]), self._pt(payload["front_rail_px"][1]))
                back = (self._pt(payload["back_rail_px"][0]), self._pt(payload["back_rail_px"][1]))
                cnt = int(payload["expected_count"]) if payload.get("expected_count") is not None else None
                s.add_manual_row_band(front, back, expected_count=cnt)
                dirty = True
            elif act == "select_row":
                s.select_row(str(payload["row_id"]) if payload.get("row_id") else None)
            elif act == "translate_row":
                s.push_undo()
                dirty = s.translate_row(str(payload["row_id"]), self._pt(payload["delta_px"]))
            elif act == "move_row_corner":
                s.push_undo()
                dirty = s.move_row_corner(
                    str(payload["row_id"]),
                    str(payload["corner_key"]),
                    self._pt(payload["point_px"]),
                )
            elif act == "move_row_rail":
                s.push_undo()
                dirty = s.move_row_rail(
                    str(payload["row_id"]),
                    str(payload["rail"]),
                    self._pt(payload["delta_px"]),
                )
            elif act == "move_row_divider_handle":
                s.push_undo()
                dirty = s.move_row_divider_handle(
                    str(payload["row_id"]),
                    int(payload["divider_index"]),
                    str(payload.get("endpoint", "whole")),
                    self._pt(payload["point_px"]),
                )
            elif act == "slant_row_dividers":
                dirty = s.slant_row_dividers(str(payload["row_id"]), float(payload["delta_t"]))
            elif act == "flip_row_orientation":
                dirty = s.flip_row_orientation(str(payload["row_id"]))
            elif act == "set_row_stall_count":
                dirty = s.set_row_stall_count(str(payload["row_id"]), int(payload["count"])) is not None
            elif act == "delete_row":
                dirty = s.delete_row(str(payload["row_id"]))
            # --- Paso 4: Edición y creación de plazas ---
            elif act == "generate_rows":
                s.generate_editable_rows()
                dirty = True
            elif act == "move_row_divider":
                rid = str(payload["row_id"])
                didx = int(payload["divider_index"])
                pt = self._pt(payload["point_px"])
                s.push_undo()
                dirty = s.move_row_divider_handle(rid, didx, "whole", pt)
            elif act == "add_row_divider":
                rid = str(payload.get("row_id") or "")
                pt = self._pt(payload["point_px"])
                dirty = bool(rid) and s.insert_row_divider(rid, pt)
                if not dirty:
                    pt_obj = Point(pt)
                    for erow in s.editable_rows:
                        band_pts = erow.band_polygon_px()
                        if len(band_pts) >= 3 and Polygon(band_pts).buffer(14.0).contains(pt_obj):
                            if s.insert_row_divider(erow.row_id, pt):
                                s.selected_row_id = erow.row_id
                                dirty = True
                                break
            elif act == "remove_row_divider":
                rid = str(payload["row_id"])
                didx = int(payload["divider_index"])
                dirty = s.remove_row_divider(rid, didx)
            elif act == "set_row_uniform_count":
                rid = str(payload["row_id"])
                count = int(payload["count"])
                dirty = s.set_row_stall_count(rid, count) is not None
            elif act == "create_smart_quad":
                prop, msg = s.create_smart_quad(
                    self._pt(payload["anchor_px"]),
                    self._pt(payload["opposite_px"]),
                )
                s.status_message_es = msg
                dirty = prop is not None
            elif act == "add_manual_polygon":
                pts_px = self._pts(payload["polygon_px"])
                if len(pts_px) < 3:
                    raise ParkingVisionError("Un espacio necesita al menos 3 vértices.")
                norm_pts = tuple(
                    (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
                    for x, y in pixels_to_normalized(pts_px, s.resolution)
                )
                poly = Polygon(norm_pts)
                if not poly.is_valid or poly.area < 1e-4:
                    raise ParkingVisionError("El polígono dibujado es inválido o demasiado pequeño.")
                s.push_undo()
                custom_id = str(payload.get("space_id") or "").strip()
                existing_ids = {sp.space_id for sp in s.accepted_spaces} | {
                    p.space.space_id for p in s.all_pending_proposals
                }
                if not custom_id:
                    idx = len(existing_ids) + 1
                    while f"E{idx:02d}" in existing_ids:
                        idx += 1
                    custom_id = f"E{idx:02d}"
                elif custom_id in existing_ids:
                    raise ParkingVisionError(f"Ya existe un espacio llamado '{custom_id}'.")
                sp = ParkingSpace(
                    space_id=custom_id,
                    camera_id=s.camera_id,
                    polygon_normalized=norm_pts,
                    reference_resolution=s.resolution,
                    enabled=True,
                    origin=SpaceOrigin.OBSERVED,
                    notes="Creado manualmente en el asistente web.",
                )
                s.accepted_spaces.append(sp)
                s.selected_space_id = custom_id
                s.invalidate_validation()
                s.status_message_es = f"Plaza {custom_id} creada."
                dirty = True
            elif act == "propagate_space":
                seed_id = str(payload["space_id"])
                target = self._pt(payload["target_px"])
                count = s.propagate_from_space(seed_id, target)
                dirty = count > 0
            elif act == "move_space_vertex":
                s.push_undo()
                dirty = s.move_space_vertex(
                    str(payload["space_id"]),
                    int(payload["vertex_index"]),
                    self._pt(payload["point_px"]),
                )
            elif act == "move_space_side":
                s.push_undo()
                dirty = s.move_space_side(
                    str(payload["space_id"]),
                    int(payload["side_index"]),
                    self._pt(payload["delta_px"]),
                )
            elif act == "select_space":
                s.selected_space_id = str(payload["space_id"]) if payload.get("space_id") else None
            elif act == "rename_space":
                old_id = str(payload["space_id"])
                new_id = str(payload["new_space_id"]).strip()
                if not new_id:
                    raise ParkingVisionError("El identificador de la plaza no puede estar vacío.")
                existing_ids = {sp.space_id for sp in s.accepted_spaces} | {
                    p.space.space_id for p in s.standalone_proposals
                }
                if new_id != old_id and new_id in existing_ids:
                    raise ParkingVisionError(f"Ya existe una plaza llamada '{new_id}'.")
                renamed = False
                for i, sp in enumerate(s.accepted_spaces):
                    if sp.space_id == old_id:
                        s.push_undo()
                        s.accepted_spaces[i] = ParkingSpace(
                            space_id=new_id,
                            camera_id=sp.camera_id,
                            polygon_normalized=sp.polygon_normalized,
                            reference_resolution=sp.reference_resolution,
                            enabled=sp.enabled,
                            origin=sp.origin,
                            notes=sp.notes,
                        )
                        renamed = True
                        break
                if not renamed:
                    for i, prop in enumerate(s.standalone_proposals):
                        if prop.space.space_id == old_id:
                            s.push_undo()
                            nsp = ParkingSpace(
                                space_id=new_id,
                                camera_id=prop.space.camera_id,
                                polygon_normalized=prop.space.polygon_normalized,
                                reference_resolution=prop.space.reference_resolution,
                                enabled=prop.space.enabled,
                                origin=prop.space.origin,
                                notes=prop.space.notes,
                            )
                            s.standalone_proposals[i] = SpaceProposal(
                                space=nsp,
                                status=prop.status,
                                confidence=prop.confidence,
                                generation_method=prop.generation_method,
                                validation_severity=prop.validation_severity,
                                notes_es=prop.notes_es,
                                confidence_tier=prop.confidence_tier,
                            )
                            renamed = True
                            break
                if renamed:
                    s.selected_space_id = new_id
                    s.status_message_es = f"Plaza renombrada a {new_id}."
                    dirty = True
            elif act == "delete_space":
                sid = str(payload.get("space_id") or s.selected_space_id or "")
                if sid:
                    s.selected_space_id = sid
                    # Si pertenece a una fila editable, separarla antes de borrarla.
                    if not any(sp.space_id == sid for sp in s.accepted_spaces) and not any(
                        p.space.space_id == sid for p in s.standalone_proposals
                    ):
                        s._find_and_detach_row_space(sid)
                    dirty = s.reject_selected()
            elif act == "confirm_space":
                dirty = s.confirm_space(str(payload["space_id"]))
            elif act == "accept_all_valid":
                n = s.accept_all_valid()
                dirty = n > 0
            # --- Paso 5: Guardado seguro ---
            elif act == "save":
                include_pending = bool(payload.get("include_pending", False))
                saved_path = s.save_draft(include_pending=include_pending, include_ready_auto=True)
                managed.saved_yaml_path = str(saved_path)
                managed.has_unsaved_changes = False
                self.persistence.update_camera(
                    camera_id,
                    geometry_yaml_path=str(saved_path),
                    width=int(s.width),
                    height=int(s.height),
                    status_hint="available",
                    last_error=None,
                )
                return self._build_dto(self.persistence.get_camera(camera_id), managed)
            else:
                raise ParkingVisionError(f"Acción de calibración desconocida: '{action}'.")

            if dirty:
                managed.has_unsaved_changes = True
            return self._build_dto(camera, managed)

    def _build_dto(self, camera: CameraRecord, managed: _ManagedSession) -> CalibrationWizardStateDTO:
        s = managed.session
        step_num, step_title, step_instr = _STAGE_META[s.stage]
        res = s.resolution

        roi_px = (
            [(round(x, 1), round(y, 1)) for x, y in s.search_roi.to_pixel_polygon(res)]
            if s.search_roi is not None
            else []
        )
        extra_rois_px = [
            [(round(x, 1), round(y, 1)) for x, y in r.to_pixel_polygon(res)]
            for r in s.extra_search_rois
        ]
        zones_dto = [
            CalibrationZoneDTO(
                zone_id=z.zone_id,
                zone_type=z.zone_type.value,
                label=z.label,
                polygon_px=[(round(x, 1), round(y, 1)) for x, y in z.to_pixel_polygon(res)],
                polygon_normalized=[(round(x, 5), round(y, 5)) for x, y in z.polygon_normalized],
            )
            for z in s.zones
        ]

        cal_quad_px: list[tuple[float, float]] = []
        grid_lines_px: list[list[tuple[float, float]]] = []
        stall_angle = 90.0
        plane_unit = PlaneUnit.ARBITRARY.value
        stability_dto: CalibrationStabilityDTO | None = None
        if s.calibration_grid is not None:
            cal_quad_px = [(round(x, 1), round(y, 1)) for x, y in s.calibration_grid.quad_px]
            grid_lines_px = [
                [(round(p0[0], 1), round(p0[1], 1)), (round(p1[0], 1), round(p1[1], 1))]
                for p0, p1 in s.calibration_grid.project_grid_lines(nx=6, ny=5)
            ]
            stall_angle = round(float(s.calibration_grid.stall_angle_deg), 1)
            plane_unit = s.calibration_grid.plane_spec.unit.value
            st = s.calibration_grid.stability_summary()
            stability_dto = CalibrationStabilityDTO(
                is_valid=st.is_valid,
                confidence_tier=st.confidence_tier.value,
                status_label_es=st.status_label_es,
                explanation_es=st.explanation_es,
                unit_label_es=st.unit_label_es,
                is_metric=st.is_metric,
                can_accept=st.can_accept,
                abstained=st.abstained,
                hull_area_ratio_of_frame=round(float(st.hull_area_ratio_of_frame), 3),
            )

        detected_rows_dto: list[DetectedRowDTO] = []
        abstained_notes: list[str] = []
        editable_by_id = {er.row_id: er for er in s.editable_rows}
        if s.row_detection is not None:
            abstained_notes = list(s.row_detection.abstained_notes_es)
            for r in s.row_detection.rows:
                er = editable_by_id.get(r.row_id)
                if er is not None:
                    f_pts = [(round(p[0], 1), round(p[1], 1)) for p in er.front_rail_points_px]
                    b_pts = [(round(p[0], 1), round(p[1], 1)) for p in er.back_rail_points_px]
                    cx, cy = er.center_px()
                    div_lines = [
                        [(round(pf[0], 1), round(pf[1], 1)), (round(pb[0], 1), round(pb[1], 1))]
                        for pf, pb in (er.divider_endpoints_px(i) for i in range(len(er.divider_cuts)))
                    ]
                    prev_polys = [
                        [(round(x, 1), round(y, 1)) for x, y in p.space.to_pixel_polygon(res)]
                        for p in er.to_space_proposals()
                    ]
                else:
                    f_pts = [(round(p[0], 1), round(p[1], 1)) for p in r.front_rail_px]
                    b_pts = [(round(p[0], 1), round(p[1], 1)) for p in r.back_rail_px]
                    all_c = f_pts + b_pts
                    cx = sum(p[0] for p in all_c) / max(1, len(all_c))
                    cy = sum(p[1] for p in all_c) / max(1, len(all_c))
                    div_lines = [
                        [(round(pf[0], 1), round(pf[1], 1)), (round(pb[0], 1), round(pb[1], 1))]
                        for pf, pb in (r.row_generation.accepted_dividers_px if r.row_generation else ())
                    ]
                    prev_polys = [
                        [(round(x, 1), round(y, 1)) for x, y in p.space.to_pixel_polygon(res)]
                        for p in r.proposals
                    ]
                detected_rows_dto.append(
                    DetectedRowDTO(
                        row_id=r.row_id,
                        active=r.row_id in s.active_row_ids,
                        readiness=r.readiness.value,
                        estimated_stall_count=r.estimated_stall_count,
                        observed_divider_count=r.observed_divider_count,
                        front_rail_px=[(round(p[0], 1), round(p[1], 1)) for p in r.front_rail_px],
                        back_rail_px=[(round(p[0], 1), round(p[1], 1)) for p in r.back_rail_px],
                        confidence_tier=r.confidence_tier.value,
                        human_reason_es=r.human_reason_es,
                        is_manual=r.row_id.startswith("M"),
                        preview_polygons_px=prev_polys,
                        divider_lines_px=div_lines,
                        front_points_px=f_pts,
                        back_points_px=b_pts,
                        center_px=(round(cx, 1), round(cy, 1)),
                    )
                )

        editable_rows_dto: list[EditableRowDTO] = []
        row_space_map: dict[str, str] = {}
        for row in s.editable_rows:
            divs: list[EditableDividerDTO] = []
            for idx, cut in enumerate(row.divider_cuts):
                pf, pb = row.divider_endpoints_px(idx)
                divs.append(
                    EditableDividerDTO(
                        index=idx,
                        t_front=round(float(cut.t_front), 4),
                        t_back=round(float(cut.t_back), 4),
                        p_front_px=(round(pf[0], 1), round(pf[1], 1)),
                        p_back_px=(round(pb[0], 1), round(pb[1], 1)),
                        observed=bool(cut.observed),
                        confidence_tier=cut.confidence_tier.value,
                    )
                )
            for p in row.to_space_proposals():
                row_space_map[p.space.space_id] = row.row_id
            rcx, rcy = row.center_px()
            editable_rows_dto.append(
                EditableRowDTO(
                    row_id=row.row_id,
                    front_rail_px=[(round(p[0], 1), round(p[1], 1)) for p in row.front_rail_px],
                    back_rail_px=[(round(p[0], 1), round(p[1], 1)) for p in row.back_rail_px],
                    dividers=divs,
                    stall_count=max(0, len(divs) - 1),
                    front_points_px=[(round(p[0], 1), round(p[1], 1)) for p in row.front_rail_points_px],
                    back_points_px=[(round(p[0], 1), round(p[1], 1)) for p in row.back_rail_points_px],
                    center_px=(round(rcx, 1), round(rcy, 1)),
                    band_polygon_px=[(round(p[0], 1), round(p[1], 1)) for p in row.band_polygon_px()],
                )
            )

        buckets = s.classify_save_buckets()
        accepted_ids = {sp.space_id for sp in s.accepted_spaces}
        spaces_dto: list[CalibrationSpaceDTO] = []
        for sp in buckets["ready"]:
            spaces_dto.append(
                CalibrationSpaceDTO(
                    space_id=sp.space_id,
                    polygon_px=[(round(x, 1), round(y, 1)) for x, y in sp.to_pixel_polygon(res)],
                    polygon_normalized=[(round(x, 5), round(y, 5)) for x, y in sp.polygon_normalized],
                    bucket="ready",
                    origin=sp.origin.value,
                    is_accepted=sp.space_id in accepted_ids,
                    row_id=row_space_map.get(sp.space_id),
                    notes_es=sp.notes,
                )
            )
        for prop in buckets["review"]:
            sp = prop.space
            spaces_dto.append(
                CalibrationSpaceDTO(
                    space_id=sp.space_id,
                    polygon_px=[(round(x, 1), round(y, 1)) for x, y in sp.to_pixel_polygon(res)],
                    polygon_normalized=[(round(x, 5), round(y, 5)) for x, y in sp.polygon_normalized],
                    bucket="review",
                    origin=sp.origin.value,
                    is_accepted=False,
                    row_id=row_space_map.get(sp.space_id),
                    notes_es=prop.notes_es or sp.notes,
                )
            )
        for prop in buckets["conflicts"]:
            sp = prop.space
            spaces_dto.append(
                CalibrationSpaceDTO(
                    space_id=sp.space_id,
                    polygon_px=[(round(x, 1), round(y, 1)) for x, y in sp.to_pixel_polygon(res)],
                    polygon_normalized=[(round(x, 5), round(y, 5)) for x, y in sp.polygon_normalized],
                    bucket="conflict",
                    origin=sp.origin.value,
                    is_accepted=False,
                    row_id=row_space_map.get(sp.space_id),
                    notes_es=prop.notes_es or "Conflicto geométrico detectado.",
                )
            )

        report = s.validation_report()
        issues_dto: list[CalibrationValidationIssueDTO] = []
        for iss in report.issues:
            if iss.severity in (ValidationSeverity.ERROR, ValidationSeverity.WARNING):
                issues_dto.append(
                    CalibrationValidationIssueDTO(
                        severity=iss.severity.value,
                        space_id=iss.space_id,
                        message_es=iss.message,
                    )
                )

        return CalibrationWizardStateDTO(
            camera_id=camera.camera_id,
            camera_name=camera.name,
            stage=s.stage.value,
            step_number=step_num,
            step_title_es=step_title,
            step_instruction_es=step_instr,
            status_message_es=s.status_message_es,
            reference_resolution=res,
            reference_timestamp_sec=round(managed.reference_timestamp_sec, 2),
            video_duration_sec=camera.duration_seconds,
            is_video_file=camera.source_type.value == "video_file",
            can_undo=len(s._undo_stack) > 0,
            can_redo=len(s._redo_stack) > 0,
            has_unsaved_changes=managed.has_unsaved_changes,
            reference_image_url=f"/api/calibration/{camera.camera_id}/reference.jpg",
            rectified_preview_url=f"/api/calibration/{camera.camera_id}/rectified-preview.jpg",
            search_roi_px=roi_px,
            extra_rois_px=extra_rois_px,
            zones=zones_dto,
            calibration_quad_px=cal_quad_px,
            projected_grid_lines_px=grid_lines_px,
            stall_angle_deg=stall_angle,
            plane_unit=plane_unit,
            stability=stability_dto,
            detected_rows=detected_rows_dto,
            selected_row_id=s.selected_row_id,
            abstained_row_notes_es=abstained_notes,
            editable_rows=editable_rows_dto,
            spaces=spaces_dto,
            selected_space_id=s.selected_space_id,
            bucket_counts={
                "ready": len(buckets["ready"]),
                "review": len(buckets["review"]),
                "conflicts": len(buckets["conflicts"]),
            },
            validation_issues=issues_dto[:40],
            saved_yaml_path=managed.saved_yaml_path,
        )
