"""Controlador de sesión desacoplado para el Asistente Visual de 5 Etapas (R6).

No importa ``cv2`` ni depende de ``imshow``; puede probarse de forma 100 %
headless simulando clics, arrastres y transiciones de etapa.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
import time

import numpy as np

from app.calibration.auto_calibrator import (
    AutoCalibrationConfig,
    AutoCalibrationProposal,
    InteractiveCalibrationGrid,
    build_parallelogram_plane_points,
    estimate_auto_calibration,
)
from app.calibration.calibration_models import CameraCalibration, ReferencePlaneSpec
from app.calibration.coordinate_mapper import normalized_to_pixels, pixels_to_normalized
from app.common.enums import PlaneUnit
from app.common.exceptions import GeometryError
from app.geometry.geometry_manager import CameraGeometryConfig, save_camera_geometry
from app.geometry.geometry_validator import (
    DetailedGeometryValidationReport,
    GeometryValidatorConfig,
    validate_geometry_detailed,
)
from app.geometry.line_detector import LineDetectionResult, LineDetectorConfig, detect_parking_lines
from app.geometry.line_filtering import ConfidenceTier, SearchROI
from app.geometry.parking_space import (
    GroundZone,
    ParkingSpace,
    SpaceOrigin,
    ValidationSeverity,
    ZoneType,
)
from app.geometry.projective_tools import (
    EditableRowModel,
    SharedDividerCut,
    SmartProjectiveQuad,
    propagate_quad_in_perspective,
)
from app.geometry.row_detector import (
    AutoROIProposal,
    DetectedRowCandidate,
    RowDetectionResult,
    RowDetectorConfig,
    RowReadinessStatus,
    detect_parking_rows,
    propose_parking_search_roi,
)
from app.geometry.row_generator import ProposalStatus, SpaceProposal, propose_row_from_band
from app.geometry.snapping import SnapConfig
from app.geometry.versioning import resolve_safe_output_path


class AssistantStage(str, Enum):
    """Cinco etapas visibles y clicables del nuevo flujo guiado."""

    STAGE_1_PARKING_AREA = "parking_area"
    STAGE_2_CALIBRATION = "calibration"
    STAGE_3_ROW_DETECTION = "row_detection"
    STAGE_4_SPACE_EDITING = "space_editing"
    STAGE_5_REVIEW_AND_SAVE = "review_save"


class EditingTool(str, Enum):
    """Subherramientas de ratón para la Etapa 4 (edición y creación de plazas)."""

    DIVIDERS = "dividers"
    SMART_QUAD = "smart_quad"
    PROPAGATE = "propagate"


@dataclass
class AutomationTelemetry:
    """Telemetría cuantitativa de esfuerzo humano y automatización real."""

    clicks: int = 0
    drags: int = 0
    key_presses: int = 0
    roi_ms: float = 0.0
    calibration_ms: float = 0.0
    row_detection_ms: float = 0.0
    auto_generated_spaces: int = 0
    accepted_without_edit: int = 0
    edited_spaces: int = 0
    rejected_spaces: int = 0
    manual_spaces: int = 0
    reconstructed_spaces: int = 0
    abstained_rows: int = 0
    saved_draft_path: str | None = None

    @property
    def total_user_actions(self) -> int:
        return self.clicks + self.drags + self.key_presses

    def to_dict(self) -> dict:
        data = asdict(self)
        data["total_user_actions"] = self.total_user_actions
        return data


@dataclass(frozen=True)
class _SessionSnapshot:
    spaces: tuple[ParkingSpace, ...]
    standalone_proposals: tuple[SpaceProposal, ...]
    zones: tuple[GroundZone, ...]
    roi_poly: tuple[tuple[float, float], ...] | None
    extra_rois: tuple[tuple[tuple[float, float], ...], ...]
    calibration_quad_px: tuple[tuple[float, float], ...] | None
    calibration_angle_deg: float | None
    row_detection: RowDetectionResult | None
    active_row_ids: frozenset[str]
    selected_row_id: str | None
    row_custom_counts: tuple[tuple[str, int], ...]
    editable_rows_state: tuple[
        tuple[
            str,
            tuple[tuple[float, float], ...],
            tuple[tuple[float, float], ...],
            tuple[tuple[float, float, bool, str], ...],
            frozenset[int],
        ],
        ...,
    ]


class AssistantSession:
    """Estado, flujo por etapas, Undo/Redo y persistencia segura del asistente."""

    def __init__(
        self,
        reference_image: np.ndarray,
        camera_id: str,
        output_yaml: str | Path,
        *,
        initial_spaces: Sequence[ParkingSpace] = (),
        initial_calibration: CameraCalibration | None = None,
        initial_zones: Sequence[GroundZone] = (),
        plane_width: int = 900,
        plane_height: int = 600,
        allow_canonical_overwrite: bool = False,
        draft_dir: Path | None = None,
        line_config: LineDetectorConfig | None = None,
        auto_cal_config: AutoCalibrationConfig | None = None,
        row_config: RowDetectorConfig | None = None,
        snap_config: SnapConfig | None = None,
        validator_config: GeometryValidatorConfig | None = None,
    ) -> None:
        self.image = reference_image
        self.height, self.width = reference_image.shape[:2]
        self.resolution = (self.width, self.height)
        self.camera_id = camera_id
        self.output_yaml = Path(output_yaml)
        self.allow_canonical_overwrite = bool(allow_canonical_overwrite)
        self.draft_dir = draft_dir if draft_dir is not None else Path("outputs/stage3_assistant_redesign/drafts")

        self.line_config = line_config if line_config is not None else LineDetectorConfig(method="lsd")
        self.auto_cal_config = (
            auto_cal_config
            if auto_cal_config is not None
            else AutoCalibrationConfig(default_plane_width=plane_width, default_plane_height=plane_height)
        )
        self.row_config = row_config if row_config is not None else RowDetectorConfig()
        self.snap_config = snap_config if snap_config is not None else SnapConfig(enabled=True)
        self.validator_config = validator_config if validator_config is not None else GeometryValidatorConfig()

        self.stage: AssistantStage = AssistantStage.STAGE_1_PARKING_AREA
        self.tool: EditingTool = EditingTool.DIVIDERS
        self.split_view_enabled: bool = False
        self.status_message_es: str = "Listo. Revise la zona de parqueo propuesta."

        self.zones: list[GroundZone] = list(initial_zones)
        self.extra_search_rois: list[SearchROI] = []
        self.accepted_spaces: list[ParkingSpace] = list(initial_spaces)
        self.standalone_proposals: list[SpaceProposal] = []
        self.editable_rows: list[EditableRowModel] = []
        self.selected_space_id: str | None = (
            self.accepted_spaces[0].space_id if self.accepted_spaces else None
        )
        self.selected_row_id: str | None = None
        self.advanced_panel_open: bool = False
        self.compare_before_calibration: bool = False
        self.manual_split_override: bool = False
        self.roi_user_modified: bool = False
        self._review_cursor: int = 0
        self._edited_space_ids: set[str] = set()
        self._confirmed_space_ids: set[str] = {s.space_id for s in self.accepted_spaces}
        self._row_custom_counts: dict[str, int] = {}

        self._line_result: LineDetectionResult | None = None
        self.auto_roi: AutoROIProposal | None = None
        self.search_roi: SearchROI | None = None
        self.calibration_grid: InteractiveCalibrationGrid | None = None
        self.row_detection: RowDetectionResult | None = None
        self.active_row_ids: set[str] = set()

        if initial_calibration is not None and initial_calibration.is_valid:
            quad_px = tuple(
                normalized_to_pixels(initial_calibration.image_points_normalized, self.resolution)
            )
            prop = AutoCalibrationProposal(
                camera_id=camera_id,
                reference_resolution=self.resolution,
                calibration=initial_calibration,
                quad_px=quad_px,
                plane_points=tuple(initial_calibration.plane_points),
                stall_angle_deg=self.auto_cal_config.default_stall_angle_deg,
                horizon_line_homog=None,
                horizon_roll_deg=None,
                vanishing_points_px=(None, None),
                selected_family_ids=None,
                abstained=False,
                confidence_tier=ConfidenceTier.HIGH,
                confidence_score=0.9,
                explanation_es="Calibración inicial cargada desde YAML.",
                rejected_family_reasons=(),
                elapsed_ms=0.0,
            )
            self.calibration_grid = InteractiveCalibrationGrid(prop, config=self.auto_cal_config)

        self.telemetry = AutomationTelemetry()
        self._undo_stack: list[_SessionSnapshot] = []
        self._redo_stack: list[_SessionSnapshot] = []
        self._cached_validation: DetailedGeometryValidationReport | None = None
        self._validation_dirty: bool = True

        # Inicializar Etapa 1 automáticamente.
        self.run_auto_roi()

    # ------------------------------------------------------------------
    # Propiedades convenientes
    # ------------------------------------------------------------------
    @property
    def all_search_rois(self) -> tuple[SearchROI, ...]:
        rois: list[SearchROI] = []
        if self.search_roi is not None:
            rois.append(self.search_roi)
        rois.extend(self.extra_search_rois)
        return tuple(rois)

    @property
    def line_result(self) -> LineDetectionResult:
        if self._line_result is None:
            self._line_result = detect_parking_lines(
                self.image,
                config=self.line_config,
                search_rois=self.all_search_rois,
                exclusion_zones=self.zones,
            )
        return self._line_result

    @property
    def calibration(self) -> CameraCalibration | None:
        return self.calibration_grid.calibration if self.calibration_grid is not None else None

    @property
    def all_pending_proposals(self) -> list[SpaceProposal]:
        out: list[SpaceProposal] = []
        for row in self.editable_rows:
            out.extend(row.to_space_proposals())
        out.extend(self.standalone_proposals)
        return out

    def invalidate_validation(self) -> None:
        self._validation_dirty = True

    def validation_report(self) -> DetailedGeometryValidationReport:
        if self._validation_dirty or self._cached_validation is None:
            all_spaces = list(self.accepted_spaces) + [p.space for p in self.all_pending_proposals]
            self._cached_validation = validate_geometry_detailed(
                CameraGeometryConfig(
                    camera_id=self.camera_id,
                    reference_resolution=self.resolution,
                    calibration=self.calibration,
                    spaces=all_spaces,
                    zones=self.zones,
                ),
                self.validator_config,
            )
            self._validation_dirty = False
        return self._cached_validation

    # ------------------------------------------------------------------
    # Undo / Redo
    # ------------------------------------------------------------------
    def _make_snapshot(self) -> _SessionSnapshot:
        rows_state = tuple(
            (
                r.row_id,
                r.front_rail_points_px,
                r.back_rail_points_px,
                tuple(
                    (c.t_front, c.t_back, c.observed, c.confidence_tier.value)
                    for c in r.divider_cuts
                ),
                frozenset(getattr(r, "_detached_indices", set())),
            )
            for r in self.editable_rows
        )
        return _SessionSnapshot(
            spaces=tuple(self.accepted_spaces),
            standalone_proposals=tuple(self.standalone_proposals),
            zones=tuple(self.zones),
            roi_poly=self.search_roi.polygon_normalized if self.search_roi is not None else None,
            extra_rois=tuple(r.polygon_normalized for r in self.extra_search_rois),
            calibration_quad_px=self.calibration_grid.quad_px if self.calibration_grid is not None else None,
            calibration_angle_deg=self.calibration_grid.stall_angle_deg if self.calibration_grid is not None else None,
            row_detection=self.row_detection,
            active_row_ids=frozenset(self.active_row_ids),
            selected_row_id=self.selected_row_id,
            row_custom_counts=tuple(sorted(self._row_custom_counts.items())),
            editable_rows_state=rows_state,
        )

    def push_undo(self) -> None:
        self._undo_stack.append(self._make_snapshot())
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _restore_snapshot(self, snap: _SessionSnapshot) -> None:
        self.accepted_spaces = list(snap.spaces)
        self.standalone_proposals = list(snap.standalone_proposals)
        self.zones = list(snap.zones)
        if snap.roi_poly is not None:
            self.search_roi = SearchROI(
                roi_id=f"{self.camera_id}_auto_roi",
                camera_id=self.camera_id,
                polygon_normalized=snap.roi_poly,
                reference_resolution=self.resolution,
            )
        self.extra_search_rois = [
            SearchROI(
                roi_id=f"{self.camera_id}_extra_roi_{i + 1}",
                camera_id=self.camera_id,
                polygon_normalized=poly,
                reference_resolution=self.resolution,
            )
            for i, poly in enumerate(snap.extra_rois)
        ]
        if self.calibration_grid is not None and snap.calibration_quad_px is not None:
            self.calibration_grid._quad_px = list(snap.calibration_quad_px)
            if snap.calibration_angle_deg is not None:
                self.calibration_grid._stall_angle_deg = float(snap.calibration_angle_deg)
            self.calibration_grid._recompute("Calibración restaurada.")
        self.row_detection = snap.row_detection
        self.active_row_ids = set(snap.active_row_ids)
        self.selected_row_id = snap.selected_row_id
        self._row_custom_counts = dict(snap.row_custom_counts)
        restored_rows: list[EditableRowModel] = []
        for rid, fr_pts, br_pts, cuts, detached in snap.editable_rows_state:
            rm = EditableRowModel(
                row_id=rid,
                camera_id=self.camera_id,
                reference_resolution=self.resolution,
                front_rail_px=(fr_pts[0], fr_pts[-1]),
                back_rail_px=(br_pts[0], br_pts[-1]),
                divider_cuts=[
                    SharedDividerCut(tf, tb, obs, ConfidenceTier(tier_v))
                    for tf, tb, obs, tier_v in cuts
                ],
            )
            rm.front_rail_points_px = fr_pts
            rm.back_rail_points_px = br_pts
            if detached:
                rm._detached_indices = set(detached)
            restored_rows.append(rm)
        self.editable_rows = restored_rows
        self._line_result = None
        self.invalidate_validation()

    def undo(self) -> bool:
        if not self._undo_stack:
            self.status_message_es = "No hay acciones para deshacer."
            return False
        self._redo_stack.append(self._make_snapshot())
        self._restore_snapshot(self._undo_stack.pop())
        self.status_message_es = "Acción deshecha."
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            self.status_message_es = "No hay acciones para rehacer."
            return False
        self._undo_stack.append(self._make_snapshot())
        self._restore_snapshot(self._redo_stack.pop())
        self.status_message_es = "Acción rehecha."
        return True

    # ------------------------------------------------------------------
    # Navegación y ejecución automática por etapa
    # ------------------------------------------------------------------
    def go_to_stage(self, stage: AssistantStage) -> None:
        self.stage = stage
        # Vista dividida exclusiva del Paso 2 (salvo que el usuario la fuerce en Avanzadas).
        if stage == AssistantStage.STAGE_2_CALIBRATION:
            self.split_view_enabled = True
            self.compare_before_calibration = False
            if self.calibration_grid is None:
                self.run_auto_calibration()
            self.status_message_es = self.calibration_grid.stability_summary().status_label_es
        else:
            if not self.manual_split_override:
                self.split_view_enabled = False
            if stage == AssistantStage.STAGE_1_PARKING_AREA:
                if self.search_roi is None:
                    self.run_auto_roi()
                self.status_message_es = "Ajusta la zona iluminada para incluir solo los parqueaderos."
            elif stage == AssistantStage.STAGE_3_ROW_DETECTION:
                if self.row_detection is None:
                    self.run_auto_row_detection()
                assert self.row_detection is not None
                self.status_message_es = (
                    f"{len(self.active_row_ids)} filas principales listas de "
                    f"{len(self.row_detection.rows)} detectadas."
                )
            elif stage == AssistantStage.STAGE_4_SPACE_EDITING:
                if not self.editable_rows and self.row_detection is not None:
                    self.generate_editable_rows()
                self.status_message_es = (
                    "Haz clic en una plaza para editarla o arrastra una división compartida."
                )
            elif stage == AssistantStage.STAGE_5_REVIEW_AND_SAVE:
                self.invalidate_validation()
                buckets = self.classify_save_buckets()
                self.status_message_es = (
                    f"{len(buckets['ready'])} listas · {len(buckets['review'])} por revisar · "
                    f"{len(buckets['conflicts'])} con conflicto."
                )

    def run_auto_roi(self) -> AutoROIProposal:
        t0 = time.perf_counter()
        self._line_result = detect_parking_lines(
            self.image,
            config=self.line_config,
            search_rois=(),
            exclusion_zones=self.zones,
        )
        prop = propose_parking_search_roi(
            self._line_result,
            self.camera_id,
            self.resolution,
            existing_zones=self.zones,
            config=self.row_config,
        )
        self.auto_roi = prop
        self.search_roi = prop.roi
        self.telemetry.roi_ms = (time.perf_counter() - t0) * 1000.0
        self.status_message_es = prop.explanation_es
        return prop

    def run_auto_calibration(self) -> AutoCalibrationProposal:
        t0 = time.perf_counter()
        det = detect_parking_lines(
            self.image,
            config=self.line_config,
            search_rois=(self.search_roi,) if self.search_roi is not None else (),
            exclusion_zones=self.zones,
        )
        self._line_result = det
        prop = estimate_auto_calibration(
            det,
            self.camera_id,
            self.resolution,
            search_roi=self.search_roi,
            config=self.auto_cal_config,
        )
        self.calibration_grid = InteractiveCalibrationGrid(prop, config=self.auto_cal_config)
        self.telemetry.calibration_ms = (time.perf_counter() - t0) * 1000.0
        self.invalidate_validation()
        self.status_message_es = prop.explanation_es
        return prop

    def run_auto_row_detection(self) -> RowDetectionResult:
        t0 = time.perf_counter()
        det = detect_parking_lines(
            self.image,
            config=self.line_config,
            search_rois=(self.search_roi,) if self.search_roi is not None else (),
            exclusion_zones=self.zones,
        )
        self._line_result = det
        cal_abstained = bool(
            self.calibration_grid is not None
            and self.calibration_grid.abstained
            and not getattr(self.calibration_grid, "_user_adjusted", False)
        )
        res = detect_parking_rows(
            det,
            self.camera_id,
            self.resolution,
            calibration=None if cal_abstained else self.calibration,
            search_roi=self.search_roi,
            exclusion_zones=self.zones,
            config=self.row_config,
            image_bgr=self.image,
        )
        # Conservar filas manuales creadas previamente por el usuario.
        manual_rows = tuple(
            r for r in (self.row_detection.rows if self.row_detection is not None else ())
            if r.row_id.startswith("M")
        )
        all_rows = tuple(res.rows) + manual_rows
        self.row_detection = RowDetectionResult(
            camera_id=res.camera_id,
            reference_resolution=res.reference_resolution,
            rows=all_rows,
            abstained_notes_es=res.abstained_notes_es,
            used_calibration=res.used_calibration,
            elapsed_ms=res.elapsed_ms,
        )
        self.active_row_ids = {
            r.row_id
            for r in all_rows
            if (r.row_id.startswith("M") or r.recommended_active)
            and r.readiness != RowReadinessStatus.INSUFFICIENT_EVIDENCE
        }
        # Garantizar al menos 1 fila sugerida si existe alguna válida no conflictiva.
        if not self.active_row_ids:
            for r in all_rows:
                if r.readiness != RowReadinessStatus.INSUFFICIENT_EVIDENCE and r.estimated_stall_count > 0:
                    self.active_row_ids.add(r.row_id)
                    break
        self.selected_row_id = next(iter(sorted(self.active_row_ids)), None)
        self.telemetry.row_detection_ms = (time.perf_counter() - t0) * 1000.0
        self.telemetry.abstained_rows = sum(
            1 for r in res.rows if r.readiness == RowReadinessStatus.INSUFFICIENT_EVIDENCE
        )
        if not all_rows:
            reason = res.abstained_notes_es[0] if res.abstained_notes_es else "Sin líneas de fila claras."
            self.status_message_es = f"Abstención honesta: {reason} Usa «+ Crear fila manual»."
        else:
            self.status_message_es = (
                f"Se detectaron {len(res.rows)} fila(s) ({len(self.active_row_ids)} activa(s))."
            )
        return self.row_detection

    def _sync_detected_row_from_editable(self, model: EditableRowModel, *, is_manual: bool = False) -> None:
        """Mantiene sincronizado el ``DetectedRowCandidate`` del Paso 3 con ``EditableRowModel``."""
        props = tuple(model.to_space_proposals())
        obs_cnt = sum(1 for c in model.divider_cuts if c.observed)
        inf_cnt = max(0, len(model.divider_cuts) - obs_cnt)
        candidate = DetectedRowCandidate(
            row_id=model.row_id,
            family_id=None,
            front_rail_px=model.front_rail_px,
            back_rail_px=model.back_rail_px,
            readiness=RowReadinessStatus.READY_TO_ACCEPT if is_manual else RowReadinessStatus.NEEDS_REVIEW,
            status_message_es=(
                f"Fila manual ({len(props)} plazas)."
                if is_manual
                else f"Fila ajustada ({len(props)} plazas)."
            ),
            estimated_stall_count=len(props),
            observed_divider_count=obs_cnt,
            inferred_divider_count=inf_cnt,
            divider_segment_ids=(),
            stub_segment_ids=(),
            abstained_spans_es=(),
            row_generation=None,
            proposals=props,
            confidence_tier=ConfidenceTier.HIGH if is_manual else ConfidenceTier.MEDIUM,
            recommended_active=True,
            human_reason_es=(
                "Creada manualmente por el usuario."
                if is_manual
                else "Límites o plazas ajustados manualmente."
            ),
        )
        if self.row_detection is None:
            self.row_detection = RowDetectionResult(
                camera_id=self.camera_id,
                reference_resolution=self.resolution,
                rows=(candidate,),
                abstained_notes_es=(),
                used_calibration=self.calibration is not None,
                elapsed_ms=0.0,
            )
            return
        rows = list(self.row_detection.rows)
        replaced = False
        for i, r in enumerate(rows):
            if r.row_id == model.row_id:
                rows[i] = candidate
                replaced = True
                break
        if not replaced:
            rows.append(candidate)
        self.row_detection = RowDetectionResult(
            camera_id=self.row_detection.camera_id,
            reference_resolution=self.row_detection.reference_resolution,
            rows=tuple(rows),
            abstained_notes_es=self.row_detection.abstained_notes_es,
            used_calibration=self.row_detection.used_calibration,
            elapsed_ms=self.row_detection.elapsed_ms,
        )

    def _find_editable_row(self, row_id: str) -> EditableRowModel | None:
        return next((r for r in self.editable_rows if r.row_id == row_id), None)

    def _ensure_editable_row(self, row_id: str) -> EditableRowModel | None:
        existing = self._find_editable_row(row_id)
        if existing is not None:
            return existing
        if self.row_detection is None:
            return None
        cand = next((r for r in self.row_detection.rows if r.row_id == row_id), None)
        if cand is None:
            return None
        model = EditableRowModel.from_row_candidate(cand, self.camera_id, self.resolution)
        if row_id in self._row_custom_counts:
            model.set_stall_count_perspective(self._row_custom_counts[row_id], self.calibration)
        self.editable_rows.append(model)
        return model

    def generate_editable_rows(self) -> list[EditableRowModel]:
        """Construye modelos editables preservando filas manuales/editadas y conteos."""
        if self.row_detection is None:
            self.run_auto_row_detection()
        assert self.row_detection is not None
        self.push_undo()

        existing_by_id = {r.row_id: r for r in self.editable_rows}
        next_rows: list[EditableRowModel] = []
        for r in self.row_detection.rows:
            if r.row_id not in self.active_row_ids:
                continue
            if r.readiness == RowReadinessStatus.INSUFFICIENT_EVIDENCE and not r.row_id.startswith("M"):
                continue
            prev = existing_by_id.get(r.row_id)
            if prev is not None and (r.row_id.startswith("M") or r.row_id in self._row_custom_counts):
                next_rows.append(prev)
            else:
                model = EditableRowModel.from_row_candidate(r, self.camera_id, self.resolution)
                if r.row_id in self._row_custom_counts:
                    model.set_stall_count_perspective(self._row_custom_counts[r.row_id], self.calibration)
                next_rows.append(model)
        # Mantener también cualquier fila manual que no estuviera en row_detection.
        seen_ids = {r.row_id for r in next_rows}
        for prev in self.editable_rows:
            if prev.row_id.startswith("M") and prev.row_id not in seen_ids:
                next_rows.append(prev)

        self.editable_rows = next_rows
        all_props = [p for row in self.editable_rows for p in row.to_space_proposals()]
        self.telemetry.auto_generated_spaces = len(all_props)
        self.telemetry.reconstructed_spaces = sum(
            1 for p in all_props if p.space.origin == SpaceOrigin.RECONSTRUCTED
        )
        self.invalidate_validation()
        self.status_message_es = (
            f"Generadas {len(all_props)} plazas editables en {len(self.editable_rows)} fila(s)."
        )
        return self.editable_rows

    def toggle_row_active(self, row_id: str) -> bool:
        if row_id in self.active_row_ids:
            self.active_row_ids.remove(row_id)
            self.status_message_es = f"Fila {row_id} desactivada."
            return False
        self.active_row_ids.add(row_id)
        self.status_message_es = f"Fila {row_id} activada."
        return True

    def add_ground_zone(
        self,
        zone_type: ZoneType,
        polygon_px: Sequence[tuple[float, float]],
        label: str = "",
    ) -> GroundZone | None:
        if len(polygon_px) < 3:
            return None
        self.push_undo()
        norm_pts = tuple(
            (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
            for x, y in pixels_to_normalized(polygon_px, self.resolution)
        )
        z = GroundZone(
            zone_id=f"{zone_type.value.upper()}_{len(self.zones) + 1:02d}",
            camera_id=self.camera_id,
            zone_type=zone_type,
            polygon_normalized=norm_pts,
            reference_resolution=self.resolution,
            label=label or zone_type.value,
        )
        self.zones.append(z)
        self._line_result = None  # Invalidar caché de líneas para reflejar la exclusión.
        self.invalidate_validation()
        self.status_message_es = f"Zona {z.zone_id} añadida al borrador."
        return z

    def add_manual_row_band(
        self,
        front_rail_px: tuple[tuple[float, float], tuple[float, float]],
        back_rail_px: tuple[tuple[float, float], tuple[float, float]],
        expected_count: int | None = None,
    ) -> EditableRowModel:
        """Añade una fila guía trazada manualmente y la sincroniza con Paso 3 y Paso 4."""
        import math
        from shapely.geometry import Polygon as _Poly

        f0, f1 = (float(front_rail_px[0][0]), float(front_rail_px[0][1])), (float(front_rail_px[1][0]), float(front_rail_px[1][1]))
        b0, b1 = (float(back_rail_px[0][0]), float(back_rail_px[0][1])), (float(back_rail_px[1][0]), float(back_rail_px[1][1]))
        f_len = math.hypot(f1[0] - f0[0], f1[1] - f0[1])
        b_len = math.hypot(b1[0] - b0[0], b1[1] - b0[1])
        if f_len < 20.0 or b_len < 20.0:
            msg = "Cada límite de la fila debe medir al menos 20 px. Arrastra una línea más larga."
            self.status_message_es = msg
            raise GeometryError(msg)

        # Deshacer cruce bow-tie automáticamente si se trazó en sentido inverso.
        if ((f1[0] - f0[0]) * (b1[0] - b0[0]) + (f1[1] - f0[1]) * (b1[1] - b0[1])) < 0.0:
            b0, b1 = b1, b0

        poly = _Poly([f0, f1, b1, b0])
        avg_len = max(1.0, 0.5 * (f_len + b_len))
        if not poly.is_valid or poly.area < 240.0 or (poly.area / avg_len) < 12.0:
            msg = "El frente y el fondo de la fila están demasiado juntos o se cruzan. Separa ambas líneas."
            self.status_message_es = msg
            raise GeometryError(msg)

        self.push_undo()
        existing_ids = {r.row_id for r in self.editable_rows} | {
            r.row_id for r in (self.row_detection.rows if self.row_detection is not None else ())
        }
        idx = 1
        while f"M{idx}" in existing_ids:
            idx += 1
        rid = f"M{idx}"
        count = max(1, min(40, int(expected_count))) if expected_count is not None else 4

        # Intentar usar divisores detectados si no se forzó un conteo específico.
        cuts: list[SharedDividerCut] = []
        if expected_count is None:
            gen = propose_row_from_band(
                camera_id=self.camera_id,
                resolution=self.resolution,
                front_rail_px=(f0, f1),
                back_rail_px=(b0, b1),
                line_result=self.line_result,
                calibration=self.calibration,
                expected_count=None,
                id_prefix=f"{rid}_",
            )
            if gen.accepted_dividers_px and len(gen.accepted_dividers_px) >= 2:
                n = len(gen.accepted_dividers_px)
                for i in range(n):
                    t = i / max(1, n - 1)
                    cuts.append(SharedDividerCut(t, t, observed=True, confidence_tier=ConfidenceTier.MEDIUM))

        model = EditableRowModel(
            row_id=rid,
            camera_id=self.camera_id,
            reference_resolution=self.resolution,
            front_rail_px=(f0, f1),
            back_rail_px=(b0, b1),
            divider_cuts=cuts or [SharedDividerCut(0.0, 0.0, False, ConfidenceTier.MEDIUM), SharedDividerCut(1.0, 1.0, False, ConfidenceTier.MEDIUM)],
        )
        if not cuts:
            model.set_stall_count_perspective(count, self.calibration)

        self.editable_rows.append(model)
        self.active_row_ids.add(rid)
        self.selected_row_id = rid
        self._row_custom_counts[rid] = max(1, len(model.divider_cuts) - 1)
        self._sync_detected_row_from_editable(model, is_manual=True)
        self.telemetry.manual_spaces += max(0, len(model.divider_cuts) - 1)
        self.invalidate_validation()
        self.status_message_es = (
            f"Fila manual {rid} creada ({max(0, len(model.divider_cuts) - 1)} plazas). "
            "Puedes moverla o ajustar sus extremos y divisores."
        )
        return model

    def create_smart_quad(
        self,
        anchor_px: tuple[float, float],
        opposite_px: tuple[float, float],
        *,
        oblique_angle_deg: float | None = None,
        orientation_offset_deg: float = 0.0,
    ) -> tuple[SpaceProposal | None, str]:
        alpha = (
            oblique_angle_deg
            if oblique_angle_deg is not None
            else (
                self.calibration_grid.stall_angle_deg
                if self.calibration_grid is not None
                else 90.0
            )
        )
        vp1 = (
            self.line_result.families[0].vanishing_point_homog
            if len(self.line_result.families) >= 1
            else None
        )
        vp2 = (
            self.line_result.families[1].vanishing_point_homog
            if len(self.line_result.families) >= 2
            else None
        )
        tool = SmartProjectiveQuad(
            calibration=self.calibration,
            vp1_homog=vp1,
            vp2_homog=vp2,
            oblique_angle_deg=alpha,
            orientation_offset_deg=orientation_offset_deg,
        )
        res = tool.build_from_drag(anchor_px, opposite_px, self.resolution)
        if not res.is_valid:
            return None, "Arrastre una caja más grande para crear la plaza."
        self.push_undo()
        sp_id = f"Q{len(self.accepted_spaces) + len(self.standalone_proposals) + 1:02d}"
        norm_pts = tuple(
            (max(0.0, min(1.0, x)), max(0.0, min(1.0, y)))
            for x, y in pixels_to_normalized(res.corners_px, self.resolution)
        )
        sp = ParkingSpace(
            space_id=sp_id,
            camera_id=self.camera_id,
            polygon_normalized=norm_pts,
            reference_resolution=self.resolution,
            enabled=True,
            origin=SpaceOrigin.OBSERVED,
            notes=res.active_constraint_label_es,
        )
        prop = SpaceProposal(
            space=sp,
            status=ProposalStatus.PROPOSED,
            confidence=0.72,
            generation_method=f"smart_quad_{res.constraint_mode}",
            validation_severity=ValidationSeverity.VALID,
            notes_es=res.active_constraint_label_es,
            confidence_tier=ConfidenceTier.MEDIUM,
        )
        self.standalone_proposals.append(prop)
        self.selected_space_id = sp_id
        self.telemetry.manual_spaces += 1
        self.invalidate_validation()
        self.status_message_es = res.active_constraint_label_es
        return prop, res.active_constraint_label_es

    def propagate_from_space(
        self,
        seed_space_id: str,
        drag_target_px: tuple[float, float],
    ) -> int:
        seed_poly: list[tuple[float, float]] | None = None
        for sp in self.accepted_spaces:
            if sp.space_id == seed_space_id:
                seed_poly = sp.to_pixel_polygon(self.resolution)
                break
        if seed_poly is None:
            for p in self.all_pending_proposals:
                if p.space.space_id == seed_space_id:
                    seed_poly = p.space.to_pixel_polygon(self.resolution)
                    break
        if seed_poly is None or len(seed_poly) != 4:
            self.status_message_es = "Seleccione una plaza de 4 vértices para propagar +N."
            return 0
        res = propagate_quad_in_perspective(
            seed_poly,
            drag_target_px,
            calibration=self.calibration,
            camera_id=self.camera_id,
            resolution=self.resolution,
            id_prefix="P",
            start_index=len(self.standalone_proposals) + 1,
        )
        self.status_message_es = res.message_es
        if res.count > 0:
            self.push_undo()
            self.standalone_proposals.extend(res.proposals)
            self.telemetry.reconstructed_spaces += res.count
            self.invalidate_validation()
        return res.count

    # ------------------------------------------------------------------
    # Etapa 5 — Aceptación, rechazo, triaje y guardado seguro en borrador
    # ------------------------------------------------------------------
    def accept_ready_rows(self) -> int:
        """Promueve únicamente propuestas válidas (nunca con ERROR M5)."""
        self.push_undo()
        existing_ids = {s.space_id for s in self.accepted_spaces}
        accepted_now = 0
        remaining_rows: list[EditableRowModel] = []
        for row in self.editable_rows:
            props = row.to_space_proposals()
            if not props:
                continue
            has_err = any(p.validation_severity == ValidationSeverity.ERROR for p in props)
            if has_err:
                remaining_rows.append(row)
                continue
            for p in props:
                if p.space.space_id not in existing_ids:
                    self.accepted_spaces.append(p.space)
                    existing_ids.add(p.space.space_id)
                    accepted_now += 1
                    if p.space.space_id in self._edited_space_ids:
                        self.telemetry.edited_spaces += 1
                    else:
                        self.telemetry.accepted_without_edit += 1
        self.editable_rows = remaining_rows
        self.invalidate_validation()
        self.status_message_es = f"Se aceptaron {accepted_now} plazas válidas."
        return accepted_now

    def accept_all_valid(self) -> int:
        total = self.accept_ready_rows()
        keep: list[SpaceProposal] = []
        existing_ids = {s.space_id for s in self.accepted_spaces}
        for p in self.standalone_proposals:
            if p.validation_severity == ValidationSeverity.ERROR:
                keep.append(p)
                continue
            if p.space.space_id not in existing_ids:
                self.accepted_spaces.append(p.space)
                existing_ids.add(p.space.space_id)
                total += 1
        self.standalone_proposals = keep
        self.invalidate_validation()
        self.status_message_es = f"Total aceptadas en este paso: {total} plazas válidas."
        return total

    def reject_selected(self) -> bool:
        if self.selected_space_id is None:
            return False
        self.push_undo()
        before_st = len(self.standalone_proposals)
        self.standalone_proposals = [
            p for p in self.standalone_proposals if p.space.space_id != self.selected_space_id
        ]
        if len(self.standalone_proposals) < before_st:
            self.telemetry.rejected_spaces += 1
            self.selected_space_id = None
            self.invalidate_validation()
            self.status_message_es = "Propuesta rechazada."
            return True
        before_ac = len(self.accepted_spaces)
        self.accepted_spaces = [
            s for s in self.accepted_spaces if s.space_id != self.selected_space_id
        ]
        if len(self.accepted_spaces) < before_ac:
            self.telemetry.rejected_spaces += 1
            self.selected_space_id = None
            self.invalidate_validation()
            self.status_message_es = "Plaza eliminada."
            return True
        return False

    def review_items(self) -> list[tuple[str, tuple[float, float]]]:
        """Lista plazas pendientes o dudosas ``(space_id, center_px)`` para salto rápido."""
        items: list[tuple[str, tuple[float, float]]] = []
        for p in self.all_pending_proposals:
            if (
                p.confidence_tier != ConfidenceTier.HIGH
                or p.validation_severity != ValidationSeverity.VALID
                or p.space.origin == SpaceOrigin.RECONSTRUCTED
            ):
                pts = p.space.to_pixel_polygon(self.resolution)
                cx = sum(pt[0] for pt in pts) / max(1, len(pts))
                cy = sum(pt[1] for pt in pts) / max(1, len(pts))
                items.append((p.space.space_id, (cx, cy)))
        return items

    def focus_next_review_item(self) -> tuple[str, tuple[float, float]] | None:
        items = self.review_items()
        if not items:
            self.status_message_es = "No hay plazas dudosas pendientes de revisión."
            return None
        sid, center = items[self._review_cursor % len(items)]
        self._review_cursor += 1
        self.selected_space_id = sid
        self.status_message_es = f"Revisando {sid} ({self._review_cursor}/{len(items)})."
        return sid, center

    def build_geometry_config(
        self,
        *,
        include_pending: bool = False,
        include_ready_auto: bool = True,
    ) -> CameraGeometryConfig:
        spaces = list(self.accepted_spaces)
        seen = {s.space_id for s in spaces}
        if include_pending:
            for p in self.all_pending_proposals:
                if p.validation_severity != ValidationSeverity.ERROR and p.space.space_id not in seen:
                    spaces.append(p.space)
                    seen.add(p.space.space_id)
        elif include_ready_auto:
            buckets = self.classify_save_buckets()
            for sp in buckets["ready"]:
                if sp.space_id not in seen:
                    spaces.append(sp)
                    seen.add(sp.space_id)
        return CameraGeometryConfig(
            camera_id=self.camera_id,
            reference_resolution=self.resolution,
            calibration=self.calibration,
            spaces=spaces,
            zones=list(self.zones),
        )

    def classify_save_buckets(self) -> dict[str, list]:
        """Separa las plazas en listas (válidas), por revisar (!) y conflictos (✕).

        - Nunca auto-confirma plazas ``RECONSTRUCTED``, ``LOW`` ni ``WARNING``.
        - Nunca permite guardar como válidas plazas con ``ValidationSeverity.ERROR``.
        """
        from shapely.geometry import Polygon as _Poly

        ready: list[ParkingSpace] = []
        review: list[SpaceProposal] = []
        conflicts: list[SpaceProposal] = []
        seen_ids: set[str] = set()

        for sp in self.accepted_spaces:
            poly = _Poly(sp.polygon_normalized)
            if not poly.is_valid or poly.area < 1e-4:
                conflicts.append(
                    SpaceProposal(
                        space=sp,
                        status=ProposalStatus.INVALID,
                        confidence=0.0,
                        validation_severity=ValidationSeverity.ERROR,
                        notes_es="Forma inválida o área demasiado pequeña.",
                        confidence_tier=ConfidenceTier.LOW,
                    )
                )
            else:
                ready.append(sp)
                seen_ids.add(sp.space_id)

        for p in self.all_pending_proposals:
            if p.space.space_id in seen_ids:
                continue
            poly = _Poly(p.space.polygon_normalized)
            if (
                p.validation_severity == ValidationSeverity.ERROR
                or not poly.is_valid
                or poly.area < 1e-4
            ):
                conflicts.append(p)
            elif (
                p.space.origin == SpaceOrigin.OBSERVED
                and p.validation_severity == ValidationSeverity.VALID
                and p.confidence_tier in (ConfidenceTier.HIGH, ConfidenceTier.MEDIUM)
            ):
                ready.append(p.space)
                seen_ids.add(p.space.space_id)
            else:
                review.append(p)
        return {"ready": ready, "review": review, "conflicts": conflicts}

    # ------------------------------------------------------------------
    # Manipulación directa UX (Pasos 1, 3 y 4)
    # ------------------------------------------------------------------
    def _clamp_norm_pt(self, px_pt: tuple[float, float]) -> tuple[float, float]:
        nx, ny = pixels_to_normalized([px_pt], self.resolution)[0]
        return (max(0.0, min(1.0, float(nx))), max(0.0, min(1.0, float(ny))))

    def move_roi_corner(self, corner_idx: int, new_img_px: tuple[float, float]) -> bool:
        if self.search_roi is None:
            return False
        pts = list(self.search_roi.polygon_normalized)
        if not (0 <= corner_idx < len(pts)):
            return False
        pts[corner_idx] = self._clamp_norm_pt(new_img_px)
        self.search_roi = SearchROI(
            roi_id=self.search_roi.roi_id,
            camera_id=self.camera_id,
            polygon_normalized=tuple(pts),
            reference_resolution=self.resolution,
        )
        self.roi_user_modified = True
        self._line_result = None
        return True

    def move_roi_edge(self, edge_idx: int, delta_img_px: tuple[float, float]) -> bool:
        if self.search_roi is None:
            return False
        pts_px = self.search_roi.to_pixel_polygon(self.resolution)
        n = len(pts_px)
        if n < 3:
            return False
        i0 = edge_idx % n
        i1 = (edge_idx + 1) % n
        dx, dy = float(delta_img_px[0]), float(delta_img_px[1])
        pts_px[i0] = (
            max(0.0, min(float(self.width), pts_px[i0][0] + dx)),
            max(0.0, min(float(self.height), pts_px[i0][1] + dy)),
        )
        pts_px[i1] = (
            max(0.0, min(float(self.width), pts_px[i1][0] + dx)),
            max(0.0, min(float(self.height), pts_px[i1][1] + dy)),
        )
        self.search_roi = SearchROI(
            roi_id=self.search_roi.roi_id,
            camera_id=self.camera_id,
            polygon_normalized=tuple(self._clamp_norm_pt(p) for p in pts_px),
            reference_resolution=self.resolution,
        )
        self.roi_user_modified = True
        self._line_result = None
        return True

    def translate_roi(self, delta_img_px: tuple[float, float]) -> bool:
        if self.search_roi is None:
            return False
        pts_px = self.search_roi.to_pixel_polygon(self.resolution)
        dx, dy = float(delta_img_px[0]), float(delta_img_px[1])
        xs = [p[0] for p in pts_px]
        ys = [p[1] for p in pts_px]
        # Acotar traslación para mantener el polígono íntegro dentro del fotograma.
        dx = max(-min(xs), min(self.width - max(xs), dx))
        dy = max(-min(ys), min(self.height - max(ys), dy))
        moved = [(p[0] + dx, p[1] + dy) for p in pts_px]
        self.search_roi = SearchROI(
            roi_id=self.search_roi.roi_id,
            camera_id=self.camera_id,
            polygon_normalized=tuple(self._clamp_norm_pt(p) for p in moved),
            reference_resolution=self.resolution,
        )
        self.roi_user_modified = True
        self._line_result = None
        return True

    def add_extra_search_roi(self, polygon_px: Sequence[tuple[float, float]]) -> SearchROI | None:
        if len(polygon_px) < 3:
            return None
        self.push_undo()
        norm_pts = tuple(self._clamp_norm_pt(p) for p in polygon_px)
        roi = SearchROI(
            roi_id=f"{self.camera_id}_extra_roi_{len(self.extra_search_rois) + 1}",
            camera_id=self.camera_id,
            polygon_normalized=norm_pts,
            reference_resolution=self.resolution,
        )
        self.extra_search_rois.append(roi)
        self.roi_user_modified = True
        self._line_result = None
        self.status_message_es = "Se añadió una nueva área de parqueo."
        return roi

    def remove_ground_zone(self, zone_id: str) -> bool:
        before = len(self.zones)
        self.zones = [z for z in self.zones if z.zone_id != zone_id]
        if len(self.zones) < before:
            self._line_result = None
            self.invalidate_validation()
            self.status_message_es = "Zona excluida eliminada."
            return True
        return False

    def select_row(self, row_id: str | None) -> None:
        self.selected_row_id = row_id
        if row_id is not None:
            self.status_message_es = f"Fila {row_id} seleccionada."

    def translate_row(self, row_id: str, delta_img_px: tuple[float, float]) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        if not model.translate(delta_img_px[0], delta_img_px[1]):
            return False
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Fila {row_id} desplazada."
        return True

    def move_row_corner(self, row_id: str, corner_key: str, new_img_px: tuple[float, float]) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        if not model.move_corner(corner_key, new_img_px):
            self.status_message_es = "Movimiento rechazado para evitar cruzar los límites de la fila."
            return False
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Límite de la fila {row_id} ajustado."
        return True

    def move_row_rail(self, row_id: str, rail: str, delta_img_px: tuple[float, float]) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        if not model.move_rail(rail, delta_img_px):
            self.status_message_es = "Movimiento rechazado para mantener la fila válida."
            return False
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Borde {'frontal' if rail == 'front' else 'trasero'} de {row_id} movido."
        return True

    def move_row_divider_handle(
        self,
        row_id: str,
        divider_idx: int,
        endpoint: str,
        cursor_img_px: tuple[float, float],
    ) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        out = model.move_divider_endpoint(divider_idx, endpoint, cursor_img_px)
        if out.changed:
            self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
            self.invalidate_validation()
            self.status_message_es = out.message_es
        return out.changed

    def insert_row_divider(self, row_id: str, cursor_img_px: tuple[float, float]) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        self.push_undo()
        inserted = model.insert_divider_at(cursor_img_px)
        if inserted is None:
            self.status_message_es = "No hay espacio suficiente para insertar otro divisor ahí."
            return False
        self._row_custom_counts[row_id] = max(1, len(model.divider_cuts) - 1)
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Divisor añadido en {row_id} ({self._row_custom_counts[row_id]} plazas)."
        return True

    def remove_row_divider(self, row_id: str, divider_idx: int) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        self.push_undo()
        if not model.remove_divider(divider_idx):
            self.status_message_es = "No se pueden eliminar los bordes exteriores de la fila."
            return False
        self._row_custom_counts[row_id] = max(1, len(model.divider_cuts) - 1)
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Divisor eliminado en {row_id} ({self._row_custom_counts[row_id]} plazas)."
        return True

    def slant_row_dividers(self, row_id: str, delta_t: float) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        self.push_undo()
        if not model.slant_dividers(delta_t):
            return False
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Orientación de divisores ajustada en {row_id}."
        return True

    def flip_row_orientation(self, row_id: str) -> bool:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        self.push_undo()
        model.flip_orientation()
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Frente y fondo invertidos en {row_id}."
        return True

    def set_row_stall_count(self, row_id: str, count: int) -> int | None:
        model = self._ensure_editable_row(row_id)
        if model is None:
            return None
        new_count = max(1, min(40, int(count)))
        self.push_undo()
        model.set_stall_count_perspective(new_count, self.calibration)
        self._row_custom_counts[row_id] = new_count
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        self.status_message_es = f"Fila {row_id} ajustada a {new_count} plazas."
        return new_count

    def update_detected_row_rails(
        self,
        row_id: str,
        front_rail_px: tuple[tuple[float, float], tuple[float, float]],
        back_rail_px: tuple[tuple[float, float], tuple[float, float]],
    ) -> bool:
        """Actualiza los límites de una fila sincronizando divisores y EditableRowModel."""
        model = self._ensure_editable_row(row_id)
        if model is None:
            return False
        from shapely.geometry import Polygon as _Poly

        f0, f1 = (float(front_rail_px[0][0]), float(front_rail_px[0][1])), (float(front_rail_px[1][0]), float(front_rail_px[1][1]))
        b0, b1 = (float(back_rail_px[0][0]), float(back_rail_px[0][1])), (float(back_rail_px[1][0]), float(back_rail_px[1][1]))
        if ((f1[0] - f0[0]) * (b1[0] - b0[0]) + (f1[1] - f0[1]) * (b1[1] - b0[1])) < 0.0:
            b0, b1 = b1, b0
        poly = _Poly([f0, f1, b1, b0])
        if not poly.is_valid or poly.area < 200.0:
            self.status_message_es = "Movimiento rechazado para evitar cruzar los límites de la fila."
            return False
        model.front_rail_points_px = (f0, f1)
        model.back_rail_points_px = (b0, b1)
        self._sync_detected_row_from_editable(model, is_manual=row_id.startswith("M"))
        self.invalidate_validation()
        return True

    def adjust_row_stall_count(self, row_id: str, delta: int) -> int | None:
        """Aumenta o reduce el número de plazas de una fila recalculando sus divisores."""
        model = self._ensure_editable_row(row_id)
        if model is None:
            return None
        current = max(1, len(model.divider_cuts) - 1)
        return self.set_row_stall_count(row_id, current + int(delta))

    def discard_detected_row(self, row_id: str) -> bool:
        """Elimina una fila de Paso 3 y Paso 4 preservando Undo."""
        had_det = self.row_detection is not None and any(r.row_id == row_id for r in self.row_detection.rows)
        had_edit = any(r.row_id == row_id for r in self.editable_rows)
        if not had_det and not had_edit:
            return False
        self.push_undo()
        self.active_row_ids.discard(row_id)
        self._row_custom_counts.pop(row_id, None)
        self.editable_rows = [r for r in self.editable_rows if r.row_id != row_id]
        if self.row_detection is not None:
            kept = tuple(r for r in self.row_detection.rows if r.row_id != row_id)
            self.row_detection = RowDetectionResult(
                camera_id=self.row_detection.camera_id,
                reference_resolution=self.row_detection.reference_resolution,
                rows=kept,
                abstained_notes_es=self.row_detection.abstained_notes_es,
                used_calibration=self.row_detection.used_calibration,
                elapsed_ms=self.row_detection.elapsed_ms,
            )
            if self.selected_row_id == row_id:
                self.selected_row_id = kept[0].row_id if kept else None
        elif self.selected_row_id == row_id:
            self.selected_row_id = self.editable_rows[0].row_id if self.editable_rows else None
        self.invalidate_validation()
        self.status_message_es = f"Se eliminó la fila {row_id}."
        return True

    def delete_row(self, row_id: str) -> bool:
        return self.discard_detected_row(row_id)

    def _find_and_detach_row_space(self, space_id: str) -> bool:
        """Si ``space_id`` pertenece a una fila editable, lo separa sin afectar a las vecinas."""
        for row in self.editable_rows:
            props = row.to_space_proposals()
            for idx, p in enumerate(props):
                if p.space.space_id == space_id:
                    detached = row.detach_space(idx)
                    if detached is not None:
                        self.standalone_proposals.append(
                            SpaceProposal(
                                space=detached,
                                status=ProposalStatus.PROPOSED,
                                confidence=p.confidence,
                                generation_method="detached_individual_edit",
                                validation_severity=p.validation_severity,
                                notes_es="Editada individualmente (separada de su fila).",
                                confidence_tier=p.confidence_tier,
                            )
                        )
                        return True
        return False

    def move_space_vertex(
        self,
        space_id: str,
        vertex_idx: int,
        new_img_px: tuple[float, float],
    ) -> bool:
        """Mueve una esquina individual (desacoplándola automáticamente si estaba en una fila)."""
        norm_pt = self._clamp_norm_pt(new_img_px)
        for i, sp in enumerate(self.accepted_spaces):
            if sp.space_id == space_id:
                pts = list(sp.polygon_normalized)
                if not (0 <= vertex_idx < len(pts)):
                    return False
                pts[vertex_idx] = norm_pt
                self.accepted_spaces[i] = ParkingSpace(
                    space_id=sp.space_id,
                    camera_id=sp.camera_id,
                    polygon_normalized=tuple(pts),
                    reference_resolution=sp.reference_resolution,
                    enabled=sp.enabled,
                    origin=sp.origin,
                    notes=sp.notes,
                )
                self._edited_space_ids.add(space_id)
                self.invalidate_validation()
                return True

        self._find_and_detach_row_space(space_id)
        for i, prop in enumerate(self.standalone_proposals):
            if prop.space.space_id == space_id:
                pts = list(prop.space.polygon_normalized)
                if not (0 <= vertex_idx < len(pts)):
                    return False
                pts[vertex_idx] = norm_pt
                new_sp = ParkingSpace(
                    space_id=prop.space.space_id,
                    camera_id=prop.space.camera_id,
                    polygon_normalized=tuple(pts),
                    reference_resolution=prop.space.reference_resolution,
                    enabled=prop.space.enabled,
                    origin=prop.space.origin,
                    notes=prop.space.notes,
                )
                self.standalone_proposals[i] = SpaceProposal(
                    space=new_sp,
                    status=prop.status,
                    confidence=prop.confidence,
                    generation_method=prop.generation_method,
                    validation_severity=ValidationSeverity.VALID,
                    notes_es=prop.notes_es,
                    confidence_tier=prop.confidence_tier,
                )
                self._edited_space_ids.add(space_id)
                self.invalidate_validation()
                return True
        return False

    def move_space_side(
        self,
        space_id: str,
        side_idx: int,
        delta_img_px: tuple[float, float],
    ) -> bool:
        """Mueve un lado completo de una plaza individual."""
        dx, dy = float(delta_img_px[0]), float(delta_img_px[1])
        self._find_and_detach_row_space(space_id)

        for target_list, is_prop in ((self.accepted_spaces, False), (self.standalone_proposals, True)):
            for i, item in enumerate(target_list):
                sp = item.space if is_prop else item
                if sp.space_id != space_id:
                    continue
                pts_px = sp.to_pixel_polygon(self.resolution)
                n = len(pts_px)
                if n < 3:
                    return False
                i0, i1 = side_idx % n, (side_idx + 1) % n
                pts_px[i0] = (
                    max(0.0, min(float(self.width), pts_px[i0][0] + dx)),
                    max(0.0, min(float(self.height), pts_px[i0][1] + dy)),
                )
                pts_px[i1] = (
                    max(0.0, min(float(self.width), pts_px[i1][0] + dx)),
                    max(0.0, min(float(self.height), pts_px[i1][1] + dy)),
                )
                new_sp = ParkingSpace(
                    space_id=sp.space_id,
                    camera_id=sp.camera_id,
                    polygon_normalized=tuple(self._clamp_norm_pt(p) for p in pts_px),
                    reference_resolution=sp.reference_resolution,
                    enabled=sp.enabled,
                    origin=sp.origin,
                    notes=sp.notes,
                )
                if is_prop:
                    self.standalone_proposals[i] = SpaceProposal(
                        space=new_sp,
                        status=item.status,
                        confidence=item.confidence,
                        generation_method=item.generation_method,
                        validation_severity=ValidationSeverity.VALID,
                        notes_es=item.notes_es,
                        confidence_tier=item.confidence_tier,
                    )
                else:
                    self.accepted_spaces[i] = new_sp
                self._edited_space_ids.add(space_id)
                self.invalidate_validation()
                return True
        return False

    def confirm_space(self, space_id: str) -> bool:
        """Confirma manualmente una plaza individual en revisión."""
        for i, p in enumerate(self.standalone_proposals):
            if p.space.space_id == space_id:
                if p.validation_severity == ValidationSeverity.ERROR:
                    self.status_message_es = "No se puede confirmar una plaza con conflicto geométrico."
                    return False
                self.push_undo()
                self.accepted_spaces.append(p.space)
                self._confirmed_space_ids.add(space_id)
                self.standalone_proposals.pop(i)
                self.invalidate_validation()
                self.status_message_es = f"Plaza {space_id} confirmada."
                return True
        if self._find_and_detach_row_space(space_id):
            return self.confirm_space(space_id)
        return False

    def save_draft(
        self,
        *,
        include_pending: bool = False,
        include_ready_auto: bool = True,
    ) -> Path:
        """Guarda YAML protegido (nunca sobrescribe canónicos salvo bandera explícita)."""
        safe_path = resolve_safe_output_path(
            self.output_yaml,
            allow_canonical_overwrite=self.allow_canonical_overwrite,
            draft_dir=self.draft_dir,
        )
        cfg = self.build_geometry_config(
            include_pending=include_pending,
            include_ready_auto=include_ready_auto,
        )
        save_camera_geometry(cfg, safe_path, allow_warnings=True)
        self.telemetry.saved_draft_path = str(safe_path)

        tel_path = safe_path.with_name(f"{safe_path.stem}_telemetry.json")
        tel_path.parent.mkdir(parents=True, exist_ok=True)
        tel_path.write_text(
            json.dumps(self.telemetry.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        self.status_message_es = f"Configuración guardada en {safe_path.name} ({len(cfg.spaces)} plazas)."
        return safe_path
