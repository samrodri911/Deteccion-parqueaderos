"""Contratos tipados para la auditoría de precisión de la Etapa 1.

Este paquete vive separado de las Fases 1–5 para no alterar el comportamiento
de producción ni contaminar los modelos de dominio.
"""

from dataclasses import dataclass
from enum import Enum

from app.occupancy.occupancy_models import OccupancyStatus


class GeometryDiagnosticCategory(str, Enum):
    """Clasificación específica de problemas geométricos por espacio (6 categorías)."""

    INCORRECT_POLYGON_ANNOTATION = "incorrect_polygon_annotation"
    CORRECT_POLYGON_OUTSIDE_CALIBRATED_REGION = "correct_polygon_outside_calibrated_region"
    INSUFFICIENT_CALIBRATION = "insufficient_calibration"
    HOMOGRAPHY_EXTRAPOLATION = "homography_extrapolation"
    PROBLEMATIC_PERSPECTIVE_OR_DISTORTION = "problematic_perspective_or_distortion"
    VALID_GEOMETRY_NO_ISSUES = "valid_geometry_no_issues"


class OccupancyImpactLevel(str, Enum):
    """Indica si el hallazgo geométrico afecta ocupación o solo la vista transformada."""

    IMPACTS_OCCUPANCY = "impacts_occupancy"
    VISUAL_TRANSFORM_ONLY = "visual_transform_only"
    NO_RELEVANT_IMPACT = "no_relevant_impact"


class DiagnosticCause(str, Enum):
    """Taxonomía de causas primarias y secundarias de discrepancias."""

    NONE_CORRECT = "none_correct"
    DETECTION_MISSED_VEHICLE = "detection_missed_vehicle"
    DETECTION_LOW_CONF_FILTERED = "detection_low_conf_filtered"
    TRACKING_UNINITIALIZED_OR_LOST = "tracking_uninitialized_or_lost"
    TRACKING_ID_SWITCH_OR_FRAGMENTATION = "tracking_id_switch_or_fragmentation"
    GEOMETRY_POLYGON_ANNOTATION = "geometry_polygon_annotation"
    GEOMETRY_OUTDATED_GROUND_ZONE = "geometry_outdated_ground_zone"
    GEOMETRY_CALIBRATION_EXTRAPOLATION = "geometry_calibration_extrapolation"
    GEOMETRY_BBOX_PARALLAX_CONTACT_BIAS = "geometry_bbox_parallax_contact_bias"
    VISIBILITY_OPTIMISTIC_SCORE_INFLATION = "visibility_optimistic_score_inflation"
    VISIBILITY_BBOX_DYNAMIC_OCCLUSION_OVERESTIMATE = "visibility_bbox_dynamic_occlusion_overestimate"
    VISIBILITY_TRUE_PHYSICAL_OCCLUSION = "visibility_true_physical_occlusion"
    OCCUPANCY_STABILIZER_FREE_HOLD_LATENCY = "occupancy_stabilizer_free_hold_latency"
    OCCUPANCY_STRADDLING_HARD_CAP = "occupancy_straddling_hard_cap"
    OCCUPANCY_HOST_DISAMBIGUATION = "occupancy_host_disambiguation"
    UNDETERMINED = "undetermined"


@dataclass(frozen=True)
class SpaceGeometryAuditRecord:
    """Auditoría individual de un espacio separando los 4 ejes solicitados."""

    camera_id: str
    space_id: str
    origin: str
    vertex_count: int
    pixel_area: float
    min_side_px: float
    foreshortening_ratio: float
    image_polygon_accuracy: str
    homography_projection_validity: str
    transformed_coords_reliability: str
    real_space_coverage_note: str
    inside_calibration_hull: bool
    normalized_distance_to_hull: float
    has_homography_extrapolation: bool
    plane_area_ratio_vs_median: float
    has_perspective_distortion: bool
    needs_additional_calibration_points: bool
    max_neighbor_overlap_pct: float
    overlapping_neighbors: tuple[str, ...]
    zone_conflicts: tuple[str, ...]
    primary_category: GeometryDiagnosticCategory
    secondary_categories: tuple[GeometryDiagnosticCategory, ...]
    occupancy_impact: OccupancyImpactLevel
    evidence_summary: str


@dataclass(frozen=True)
class ReferenceAnnotation:
    """Etiqueta de referencia verificada manualmente sobre un fotograma crudo."""

    camera_id: str
    video_name: str
    frame_id: int
    timestamp_s: float
    space_id: str
    manual_status: OccupancyStatus
    space_visibility: str  # full | partial | occluded | distant_low_res
    has_occlusion: bool
    vehicles_present_description: str
    scenario_tag: str
    annotator: str
    notes: str = ""
