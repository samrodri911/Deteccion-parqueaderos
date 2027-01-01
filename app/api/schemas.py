"""Contratos Pydantic DTO desacoplados para la API REST y WebSocket (Fase 6).

Ningún objeto interno de OpenCV, YOLO, ByteTrack o Shapely se expone fuera
del backend. Todos los campos de texto destinados a la interfaz están en
español natural y los orígenes RTSP se sanitizan antes de serializar.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Point2D = tuple[float, float]


# ---------------------------------------------------------------------------
# Salud del servidor y catálogo
# ---------------------------------------------------------------------------
class HealthResponseDTO(BaseModel):
    status: str = "ok"
    app_name: str = "Monitor Inteligente de Parqueaderos"
    version: str = "6.0.0"
    cuda_available: bool
    device_label: str
    yolo_model_present: bool
    yolo_model_path: str
    canonical_integrity_ok: bool
    canonical_files_checked: int
    canonical_spaces_count: int
    canonical_zones_count: int
    active_sessions_count: int


class LocalVideoCatalogItemDTO(BaseModel):
    file_name: str
    relative_path: str
    absolute_path: str
    size_mb: float
    source_folder: str


class DemoCatalogItemDTO(BaseModel):
    demo_id: str
    title: str
    description: str
    video_path: str
    has_preconfigured_geometry: bool
    geometry_source_label: str
    spaces_count: int


class ImportDemoRequest(BaseModel):
    demo_id: str
    installation_id: str | None = None
    installation_name: str | None = None
    camera_name: str | None = None


# ---------------------------------------------------------------------------
# Instalaciones (parqueaderos)
# ---------------------------------------------------------------------------
class InstallationCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)


class InstallationUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=500)


class InstallationDTO(BaseModel):
    installation_id: str
    name: str
    description: str
    camera_count: int
    configured_camera_count: int
    configured_space_count: int
    session_status: str
    created_at: str
    updated_at: str


# ---------------------------------------------------------------------------
# Fuentes de video y cámaras
# ---------------------------------------------------------------------------
class CameraSourceDTO(BaseModel):
    camera_id: str
    installation_id: str
    name: str
    source_type: Literal["video_file", "webcam", "rtsp"]
    display_source: str
    has_credentials: bool
    operational_status: Literal[
        "unconfigured",
        "available",
        "disconnected",
        "calibration_pending",
        "calibration_invalid",
        "configured",
        "running",
        "reconnecting",
        "error",
    ]
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    frame_count: int | None = None
    duration_seconds: float | None = None
    has_valid_calibration: bool = False
    configured_spaces_count: int = 0
    geometry_yaml_path: str | None = None
    preview_url: str
    last_error: str | None = None
    created_at: str
    updated_at: str


class LocalVideoRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    file_path: str = Field(..., min_length=1)


class LiveCameraTestRequest(BaseModel):
    source_type: Literal["webcam", "rtsp"]
    source: str = Field(..., min_length=1)
    camera_name: str = "prueba"


class LiveCameraTestResponse(BaseModel):
    ok: bool
    source_type: Literal["webcam", "rtsp"]
    display_source: str
    has_credentials: bool
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    message_es: str
    preview_base64_jpeg: str | None = None


class LiveCameraRegisterRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    source_type: Literal["webcam", "rtsp"]
    source: str = Field(..., min_length=1)
    allow_disconnected: bool = False


# ---------------------------------------------------------------------------
# Asistente de Calibración (5 pasos sobre AssistantSession)
# ---------------------------------------------------------------------------
class CalibrationSessionInitRequest(BaseModel):
    force_reload: bool = False
    timestamp_sec: float | None = None


class CalibrationActionRequest(BaseModel):
    action: str = Field(..., min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class CalibrationZoneDTO(BaseModel):
    zone_id: str
    zone_type: str
    label: str
    polygon_px: list[Point2D]
    polygon_normalized: list[Point2D]


class CalibrationStabilityDTO(BaseModel):
    is_valid: bool
    confidence_tier: str
    status_label_es: str
    explanation_es: str
    unit_label_es: str
    is_metric: bool
    can_accept: bool
    abstained: bool
    hull_area_ratio_of_frame: float


class DetectedRowDTO(BaseModel):
    row_id: str
    active: bool
    readiness: str
    estimated_stall_count: int
    observed_divider_count: int
    front_rail_px: list[Point2D]
    back_rail_px: list[Point2D]
    confidence_tier: str
    human_reason_es: str
    is_manual: bool = False
    preview_polygons_px: list[list[Point2D]] = Field(default_factory=list)
    divider_lines_px: list[list[Point2D]] = Field(default_factory=list)
    front_points_px: list[Point2D] = Field(default_factory=list)
    back_points_px: list[Point2D] = Field(default_factory=list)
    center_px: Point2D = (0.0, 0.0)


class EditableDividerDTO(BaseModel):
    index: int
    t_front: float
    t_back: float
    p_front_px: Point2D
    p_back_px: Point2D
    observed: bool
    confidence_tier: str


class EditableRowDTO(BaseModel):
    row_id: str
    front_rail_px: list[Point2D]
    back_rail_px: list[Point2D]
    dividers: list[EditableDividerDTO]
    stall_count: int
    front_points_px: list[Point2D] = Field(default_factory=list)
    back_points_px: list[Point2D] = Field(default_factory=list)
    center_px: Point2D = (0.0, 0.0)
    band_polygon_px: list[Point2D] = Field(default_factory=list)


class CalibrationSpaceDTO(BaseModel):
    space_id: str
    polygon_px: list[Point2D]
    polygon_normalized: list[Point2D]
    bucket: Literal["ready", "review", "conflict"]
    origin: str
    is_accepted: bool
    row_id: str | None = None
    notes_es: str = ""


class CalibrationValidationIssueDTO(BaseModel):
    severity: str
    space_id: str | None = None
    message_es: str


class CalibrationWizardStateDTO(BaseModel):
    camera_id: str
    camera_name: str
    stage: str
    step_number: int
    step_title_es: str
    step_instruction_es: str
    status_message_es: str
    reference_resolution: tuple[int, int]
    reference_timestamp_sec: float
    video_duration_sec: float | None = None
    is_video_file: bool
    can_undo: bool
    can_redo: bool
    has_unsaved_changes: bool
    reference_image_url: str
    rectified_preview_url: str
    # Paso 1
    search_roi_px: list[Point2D]
    extra_rois_px: list[list[Point2D]]
    zones: list[CalibrationZoneDTO]
    # Paso 2
    calibration_quad_px: list[Point2D]
    projected_grid_lines_px: list[list[Point2D]]
    stall_angle_deg: float
    plane_unit: str
    stability: CalibrationStabilityDTO | None = None
    # Paso 3
    detected_rows: list[DetectedRowDTO]
    selected_row_id: str | None = None
    abstained_row_notes_es: list[str] = Field(default_factory=list)
    # Paso 4
    editable_rows: list[EditableRowDTO]
    spaces: list[CalibrationSpaceDTO]
    selected_space_id: str | None = None
    # Paso 5
    bucket_counts: dict[str, int]
    validation_issues: list[CalibrationValidationIssueDTO]
    saved_yaml_path: str | None = None


# ---------------------------------------------------------------------------
# Sesión de monitorización y ocupación en tiempo real
# ---------------------------------------------------------------------------
class SessionControlRequest(BaseModel):
    frame_step: int = Field(default=5, ge=1, le=30)
    loop_video: bool = True
    show_vehicle_boxes: bool = True


class OccupancySummaryDTO(BaseModel):
    total_spaces: int
    free_count: int
    occupied_count: int
    unknown_count: int
    decided_spaces: int
    occupancy_rate_over_decided: float | None = None
    occupancy_rate_over_total: float = 0.0


class SpaceOccupancyDTO(BaseModel):
    global_space_id: str
    local_space_id: str
    camera_id: str
    status: Literal["FREE", "OCCUPIED", "UNKNOWN"]
    status_label_es: str
    evidence_solidity_score: float
    instant_visibility: float
    contributing_cameras: list[str]
    associated_track_ids: list[int]
    polygon_normalized: list[Point2D]
    polygon_px: list[Point2D]
    reason_es: str
    last_change_timestamp: float | None = None
    frames_in_current_state: int = 0
    seconds_in_current_state: float = 0.0
    unknown_reason_code: str = "none"
    pedestrian_count: int = 0


class TransitionEventDTO(BaseModel):
    global_space_id: str
    local_space_id: str
    camera_id: str
    previous_status: str
    new_status: str
    timestamp: float
    evidence_solidity_score: float
    reason_es: str


class CameraRuntimeHealthDTO(BaseModel):
    camera_id: str
    name: str
    source_type: str
    status: str
    width: int | None = None
    height: int | None = None
    capture_fps: float = 0.0
    processing_fps: float = 0.0
    inference_ms: float = 0.0
    frames_processed: int = 0
    active_vehicles_count: int = 0
    active_pedestrians_count: int = 0
    has_valid_calibration: bool = False
    spaces_count: int = 0
    stream_url: str
    snapshot_url: str
    last_error: str | None = None


class SessionStateDTO(BaseModel):
    installation_id: str
    status: Literal["stopped", "starting", "running", "paused", "error"]
    started_at: str | None = None
    updated_at: str
    frame_step: int = 5
    loop_video: bool = True
    show_vehicle_boxes: bool = True
    summary: OccupancySummaryDTO
    cameras: list[CameraRuntimeHealthDTO]
    spaces: list[SpaceOccupancyDTO]
    recent_transitions: list[TransitionEventDTO]
    errors: list[str]


class WebSocketEnvelopeDTO(BaseModel):
    event: Literal[
        "initial_state",
        "occupancy_tick",
        "session_status",
        "transition_event",
        "error_event",
        "pong",
    ]
    timestamp: str
    payload: dict[str, Any]


# ---------------------------------------------------------------------------
# Vista Superior / Homografía
# ---------------------------------------------------------------------------
class ProjectedSpaceHomographyDTO(BaseModel):
    space_id: str
    global_space_id: str
    canvas_polygon_px: list[Point2D]
    status: Literal["FREE", "OCCUPIED", "UNKNOWN"]
    status_label_es: str
    evidence_solidity_score: float | None = None
    projection_reliable: bool
    outside_hull_ratio: float
    diagnosis_flags: list[str]
    diagnosis_summary_es: str


class ProjectedZoneHomographyDTO(BaseModel):
    zone_id: str
    zone_type: str
    label: str
    canvas_polygon_px: list[Point2D]


class ProjectedVehicleHomographyDTO(BaseModel):
    track_id: int
    vehicle_class: str
    canvas_contact_px: Point2D


class HomographyViewDTO(BaseModel):
    camera_id: str
    camera_name: str
    has_valid_calibration: bool
    invalid_reason_es: str | None = None
    canvas_width: int = 900
    canvas_height: int = 600
    plane_unit: str = "arbitrary"
    unit_label_es: str = "Escala visual arbitraria"
    parallax_disclaimer_es: str = (
        "Representación rectificada del nivel del suelo. Los objetos elevados pueden mostrar deformación por perspectiva."
    )
    rectified_image_url: str
    calibration_quad_canvas_px: list[Point2D] = Field(default_factory=list)
    spaces: list[ProjectedSpaceHomographyDTO] = Field(default_factory=list)
    zones: list[ProjectedZoneHomographyDTO] = Field(default_factory=list)
    projected_vehicles: list[ProjectedVehicleHomographyDTO] = Field(default_factory=list)
    recommendations_es: list[str] = Field(default_factory=list)
    is_live_session: bool = False
