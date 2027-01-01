"""Contratos tipados y configuración del motor inteligente de ocupación (Fase 5).

Este módulo no importa OpenCV, PyTorch ni Ultralytics para mantener el motor
desacoplado de las capas de captura e inferencia.
"""

from dataclasses import dataclass
from enum import Enum
import math

from app.common.exceptions import ConfigurationError, ParkingVisionError
from app.tracking.tracking_models import TrackState, TrackedPedestrian, TrackedVehicle
from app.detection.detection_models import PedestrianDetection, VehicleDetection
from app.visibility.visibility_models import ObservationQualityLevel


class OccupancyError(ParkingVisionError):
    """Error en la configuración o ejecución del motor de ocupación."""


class OccupancyStatus(str, Enum):
    """Estados oficiales de ocupación del sistema (AGENTS.md §2 Fase 5)."""

    FREE = "FREE"
    OCCUPIED = "OCCUPIED"
    UNKNOWN = "UNKNOWN"


class UnknownReasonCode(str, Enum):
    """Motivo estructurado de abstención ``UNKNOWN`` (sin depender solo de texto)."""

    NONE = "none"
    INSUFFICIENT_WARMUP_EVIDENCE = "insufficient_warmup_evidence"
    VEHICLE_OCCLUSION = "vehicle_occlusion"
    PEDESTRIAN_OCCLUSION = "pedestrian_occlusion"
    STATIC_OR_GEOMETRIC_OCCLUSION = "static_or_geometric_occlusion"
    AMBIGUOUS_VEHICLE_OVERLAP = "ambiguous_vehicle_overlap"
    LOW_CAMERA_OR_VISIBILITY_QUALITY = "low_camera_or_visibility_quality"
    CAMERA_CONTRADICTION = "camera_contradiction"
    HOLD_EXPIRED_WITHOUT_EVIDENCE = "hold_expired_without_evidence"
    SPACE_NOT_OBSERVABLE = "space_not_observable"


class VehicleMatchRole(str, Enum):
    """Rol geométrico y cinemático de una detección frente a un espacio."""

    PARKED_CANDIDATE = "parked_candidate"
    BOUNDARY_STRADDLING = "boundary_straddling"
    PASSING_IN_LANE = "passing_in_lane"
    EXTERNAL_OCCLUDER = "external_occluder"
    AMBIGUOUS_OVERLAP = "ambiguous_overlap"


@dataclass(frozen=True)
class OccupancyConfig:
    """Parámetros externos configurables del motor de ocupación.

    IMPORTANTE: todos los valores por defecto son **parámetros iniciales de
    partida** configurables vía YAML, no umbrales universalmente validados.
    """

    # Detección y ciclo de vida de tracks
    min_detection_confidence: float = 0.30
    lost_track_weight_factor: float = 0.50
    max_lost_track_grace_seconds: float = 1.0

    # Pesos de asociación geométrica vehículo-espacio (deben sumar 1.0)
    weight_contact_ratio: float = 0.50
    weight_point_inside: float = 0.25
    weight_bbox_overlap: float = 0.15
    weight_detection_confidence: float = 0.10

    # Umbrales geométricos y desambiguación de espacio anfitrión
    primary_contact_threshold: float = 0.45
    boundary_contact_threshold: float = 0.20
    min_parked_association_score: float = 0.48
    host_dominance_margin: float = 0.15
    min_bbox_overlap_for_interaction: float = 0.08
    stationary_high_overlap_bbox_threshold: float = 0.70
    stationary_high_overlap_contact_min: float = 0.30
    stationary_high_overlap_dominance_margin: float = 0.25

    # Cinemática y trayectoria de tracks (señal para circulación vs estacionamiento)
    motion_window_seconds: float = 1.5
    min_motion_eval_seconds: float = 0.35
    min_moving_displacement_plane: float = 35.0
    min_moving_speed_plane_per_sec: float = 40.0
    max_stationary_displacement_plane: float = 18.0

    # Ponderación asimétrica con Fase 4 (evidencia positiva vs negativa)
    min_free_camera_score: float = 0.55
    min_effective_visibility_for_free: float = 0.60
    max_ambiguous_overlap_for_free: float = 0.20
    external_occluder_box_shrink_ratio: float = 0.15

    # Fusión multicámara normalizada y resolución de contradicciones
    max_sync_time_delta_seconds: float = 1.0
    reliable_camera_threshold: float = 0.55
    contradiction_dominance_margin: float = 0.25

    # Estabilización temporal e histéresis (combina frames Y segundos)
    ema_tau_seconds: float = 1.0
    occupy_enter_threshold: float = 0.52
    occupy_keep_threshold: float = 0.38
    free_enter_threshold: float = 0.58
    min_frames_to_occupy: int = 3
    min_seconds_to_occupy: float = 0.6
    min_frames_to_free: int = 4
    min_seconds_to_free: float = 1.2
    max_hold_without_evidence_seconds: float = 5.0
    max_unknown_streak_grace_frames: int = 2

    # Oclusión contextual de peatones (separada de vehículos)
    min_pedestrian_silhouette_overlap: float = 0.06
    pedestrian_significant_occlusion_threshold: float = 0.32
    pedestrian_stationary_seconds: float = 3.0
    max_pedestrian_streak_pause_seconds: float = 3.5
    max_pedestrian_occupied_hold_seconds: float = 8.0
    pedestrian_vehicle_shield_min_silhouette: float = 0.14

    def __post_init__(self) -> None:
        weights = (
            self.weight_contact_ratio,
            self.weight_point_inside,
            self.weight_bbox_overlap,
            self.weight_detection_confidence,
        )
        if any(not math.isfinite(w) or w < 0.0 for w in weights):
            raise ConfigurationError(f"Pesos de asociación inválidos: {weights}.")
        w_sum = sum(weights)
        if abs(w_sum - 1.0) > 1e-6:
            raise ConfigurationError(
                f"Los pesos de asociación deben sumar 1.0 (suma actual={w_sum:.6f})."
            )
        if not (0.0 <= self.min_detection_confidence <= 1.0):
            raise ConfigurationError("min_detection_confidence debe estar en [0, 1].")
        if self.min_frames_to_occupy < 1 or self.min_frames_to_free < 1:
            raise ConfigurationError("min_frames_to_occupy y min_frames_to_free deben ser >= 1.")
        if self.ema_tau_seconds <= 0.0 or self.max_hold_without_evidence_seconds < 0.0:
            raise ConfigurationError("Parámetros temporales inválidos en OccupancyConfig.")
        if self.max_unknown_streak_grace_frames < 0:
            raise ConfigurationError("max_unknown_streak_grace_frames debe ser >= 0.")
        if not (0.0 <= self.external_occluder_box_shrink_ratio < 0.45):
            raise ConfigurationError("external_occluder_box_shrink_ratio debe estar en [0, 0.45).")


@dataclass(frozen=True)
class TrackKinematicSnapshot:
    """Resumen cinemático de un track dentro de una ventana temporal."""

    track_id: int
    camera_id: str
    observation_count: int
    age_seconds: float
    displacement_plane: float
    speed_plane_per_sec: float
    is_moving: bool
    is_stationary: bool


@dataclass(frozen=True)
class VehicleSpaceEvidence:
    """Evidencia geométrica y cinemática de un vehículo respecto a un espacio."""

    camera_id: str
    track_id: int
    class_name: str
    detection_confidence: float
    track_state: TrackState
    role: VehicleMatchRole
    point_inside: bool
    contact_inside_ratio: float
    bbox_overlap_ratio: float
    in_driving_lane: bool
    is_moving: bool
    association_score: float
    notes: str = ""


@dataclass(frozen=True)
class PedestrianSpaceEvidence:
    """Evidencia contextual de un peatón respecto a un espacio (nunca es ocupación vehicular)."""

    camera_id: str
    pedestrian_track_id: int
    confidence: float
    role: str
    foot_in_space: bool
    foot_in_driving_lane: bool
    raw_bbox_overlap_ratio: float
    silhouette_overlap_ratio: float
    weighted_occlusion_ratio: float
    dwell_seconds: float
    is_stationary: bool
    shields_vehicle: bool = False


@dataclass(frozen=True)
class SpaceDiagnosticSnapshot:
    """Diagnóstico estructurado y explicable por espacio."""

    status: OccupancyStatus
    unknown_reason_code: UnknownReasonCode
    has_vehicle_evidence: bool
    vehicle_occluded_ratio: float
    pedestrian_count: int
    pedestrian_raw_bbox_overlap_ratio: float
    pedestrian_occluded_ratio: float
    primary_camera_id: str | None
    remaining_visible_ratio: float
    temporal_summary: str
    last_valid_status: OccupancyStatus | None
    last_valid_timestamp: float | None


@dataclass(frozen=True)
class CameraFrameInput:
    """Entrada de observaciones estructuradas de una cámara en un instante dado."""

    camera_id: str
    frame_id: int
    timestamp: float
    tracked_vehicles: tuple[TrackedVehicle, ...] = ()
    raw_detections: tuple[VehicleDetection, ...] = ()
    tracked_pedestrians: tuple[TrackedPedestrian, ...] = ()
    raw_pedestrians: tuple[PedestrianDetection, ...] = ()


@dataclass(frozen=True)
class CameraSpaceObservation:
    """Evidencia instantánea producida por una cámara para un espacio concreto."""

    camera_id: str
    local_space_id: str
    global_space_id: str
    frame_id: int
    timestamp: float
    camera_quality_score: float
    quality_level: ObservationQualityLevel
    static_visible_ratio: float
    dynamic_occluded_ratio: float
    instant_effective_visible_ratio: float
    occupied_evidence: float
    free_evidence: float
    instant_status: OccupancyStatus
    vehicle_evidences: tuple[VehicleSpaceEvidence, ...] = ()
    discarded_reasons: tuple[str, ...] = ()
    positive_evidence_eligible: bool = True
    negative_evidence_eligible: bool = True
    vehicle_occluded_ratio: float = 0.0
    pedestrian_occluded_ratio: float = 0.0
    pedestrian_raw_bbox_overlap_ratio: float = 0.0
    pedestrian_evidences: tuple[PedestrianSpaceEvidence, ...] = ()
    pedestrian_shields_vehicle: bool = False
    unknown_reason_code: UnknownReasonCode = UnknownReasonCode.NONE


@dataclass(frozen=True)
class FusedSpaceObservation:
    """Consenso instantáneo normalizado entre las cámaras sincronizadas de un espacio."""

    global_space_id: str
    timestamp: float
    frame_id: int
    instant_status: OccupancyStatus
    occupied_score: float
    free_score: float
    evidence_quality_score: float
    has_contradiction: bool
    contradiction_details: tuple[str, ...]
    contributing_cameras: tuple[str, ...]
    discarded_cameras: tuple[tuple[str, str], ...]
    vehicle_evidences: tuple[VehicleSpaceEvidence, ...]
    reasons: tuple[str, ...]
    pedestrian_evidences: tuple[PedestrianSpaceEvidence, ...] = ()
    pedestrian_occluded_ratio: float = 0.0
    vehicle_occluded_ratio: float = 0.0
    pedestrian_shields_vehicle: bool = False
    primary_camera_id: str | None = None
    unknown_reason_code: UnknownReasonCode = UnknownReasonCode.NONE


@dataclass(frozen=True)
class StateTransitionEvent:
    """Registro trazable de un cambio de estado confirmado en un espacio."""

    global_space_id: str
    previous_status: OccupancyStatus
    new_status: OccupancyStatus
    timestamp: float
    frame_id: int
    confidence: float
    reason: str


@dataclass(frozen=True)
class ParkingSpaceState:
    """Estado estabilizado de un espacio físico (salida oficial de la Fase 5).

    ``confidence`` expresa la **solidez de la evidencia disponible** en ``[0, 1]``,
    NO una probabilidad calibrada estadísticamente.
    """

    space_id: str
    local_space_ids: tuple[tuple[str, str], ...]
    status: OccupancyStatus
    confidence: float
    timestamp: float
    frame_id: int
    contributing_cameras: tuple[str, ...]
    contributing_vehicles: tuple[tuple[str, int], ...]
    reasons: tuple[str, ...]
    discarded_observations: tuple[str, ...]
    evidence_quality_score: float
    evidence_sufficient: bool
    has_contradiction: bool
    contradiction_details: tuple[str, ...]
    instant_effective_visibility: float
    last_reliable_timestamp: float | None
    unknown_reason_code: UnknownReasonCode = UnknownReasonCode.NONE
    diagnostic: SpaceDiagnosticSnapshot | None = None
