"""Modelos de espacios de estacionamiento, vehículos proyectados y reportes geométricos.

Este módulo no importa OpenCV para mantener los contratos desacoplados.
"""

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from app.common.enums import CoordinateSystem, PlaneUnit
from app.common.exceptions import GeometryError

if TYPE_CHECKING:
    from app.calibration.coordinate_mapper import CoordinateMapper


class ContactType(str, Enum):
    """Clasificación geométrica exacta del contacto entre dos polígonos."""

    DISJOINT = "disjoint"
    SHARED_VERTEX = "shared_vertex"
    SHARED_EDGE = "shared_edge"
    OVERLAP = "overlap"  # Intersección con área estrictamente positiva


class ValidationSeverity(str, Enum):
    """Clasifica hallazgos geométricos en cuatro niveles sin modificar los polígonos."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"
    VALID = "valid"


class SpaceOrigin(str, Enum):
    """Procedencia de la geometría de un espacio para no confundir inferencias con mediciones."""

    OBSERVED = "observed"
    RECONSTRUCTED = "reconstructed"
    AMBIGUOUS = "ambiguous"


class ZoneType(str, Enum):
    """Tipos de zona del suelo que no corresponden a espacios de estacionamiento."""

    DRIVING_LANE = "driving_lane"
    SIDEWALK_CURB = "sidewalk_curb"
    OBSTACLE = "obstacle"
    AMBIGUOUS_AREA = "ambiguous_area"


@dataclass(frozen=True)
class ParkingSpace:
    """Espacio de estacionamiento definido siempre en coordenadas normalizadas.

    Los vértices en píxeles o en el plano de referencia son siempre **datos
    derivados** bajo demanda, evitando desincronización si cambia la resolución
    o la calibración de la cámara.
    """

    space_id: str
    camera_id: str
    polygon_normalized: tuple[tuple[float, float], ...]
    reference_resolution: tuple[int, int]  # (width, height)
    enabled: bool = True
    origin: SpaceOrigin = SpaceOrigin.OBSERVED
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.space_id or not self.space_id.strip():
            raise GeometryError("space_id no puede estar vacío.")
        if not self.camera_id or not self.camera_id.strip():
            raise GeometryError(f"[{self.space_id}] camera_id no puede estar vacío.")
        ref_w, ref_h = self.reference_resolution
        if ref_w <= 0 or ref_h <= 0:
            raise GeometryError(
                f"[{self.space_id}] reference_resolution inválida: {self.reference_resolution}."
            )

    def to_pixel_polygon(
        self,
        resolution: tuple[int, int] | None = None,
    ) -> list[tuple[float, float]]:
        """Convierte ``polygon_normalized`` a píxeles de la resolución indicada."""
        width, height = resolution if resolution is not None else self.reference_resolution
        if width <= 0 or height <= 0:
            raise GeometryError(f"[{self.space_id}] Resolución inválida: ({width}, {height}).")
        return [(x * width, y * height) for x, y in self.polygon_normalized]

    def to_plane_polygon(
        self,
        mapper: "CoordinateMapper",
    ) -> list[tuple[float, float]]:
        """Deriva el polígono en el plano de referencia usando la calibración actual."""
        return mapper.transform_polygon_normalized(
            self.polygon_normalized,
            camera_id=self.camera_id,
        )


@dataclass(frozen=True)
class GroundZone:
    """Zona contextual del suelo distinta de un puesto de estacionamiento.

    Permite diferenciar carriles de circulación, bordillos/andenes, obstáculos
    (p. ej. bases de postes o jardineras) y áreas ambiguas sin evidencia suficiente.
    """

    zone_id: str
    camera_id: str
    zone_type: ZoneType
    polygon_normalized: tuple[tuple[float, float], ...]
    reference_resolution: tuple[int, int]
    label: str = ""

    def __post_init__(self) -> None:
        if not self.zone_id or not self.zone_id.strip():
            raise GeometryError("zone_id no puede estar vacío.")
        if not self.camera_id or not self.camera_id.strip():
            raise GeometryError(f"[{self.zone_id}] camera_id no puede estar vacío.")
        if len(self.polygon_normalized) < 3:
            raise GeometryError(
                f"[{self.zone_id}] Una zona requiere al menos 3 vértices "
                f"(recibidos: {len(self.polygon_normalized)})."
            )
        ref_w, ref_h = self.reference_resolution
        if ref_w <= 0 or ref_h <= 0:
            raise GeometryError(
                f"[{self.zone_id}] reference_resolution inválida: {self.reference_resolution}."
            )

    def to_pixel_polygon(
        self,
        resolution: tuple[int, int] | None = None,
    ) -> list[tuple[float, float]]:
        """Convierte ``polygon_normalized`` a píxeles de la resolución indicada."""
        width, height = resolution if resolution is not None else self.reference_resolution
        if width <= 0 or height <= 0:
            raise GeometryError(f"[{self.zone_id}] Resolución inválida: ({width}, {height}).")
        return [(x * width, y * height) for x, y in self.polygon_normalized]

    def to_plane_polygon(
        self,
        mapper: "CoordinateMapper",
    ) -> list[tuple[float, float]]:
        """Deriva el polígono de la zona en el plano de referencia."""
        return mapper.transform_polygon_normalized(
            self.polygon_normalized,
            camera_id=self.camera_id,
        )


@dataclass(frozen=True)
class EstimatedContactPoint:
    """Estimación puntual de contacto con el suelo derivada del bounding box 2D.

    IMPORTANTE: no representa un punto de contacto físico comprobado (p. ej. una
    rueda detectada), sino una referencia geométrica aproximada con peso de
    fiabilidad relativo para evaluación espacial.
    """

    label: str
    source_region: str  # "bbox_bottom_edge" | "bbox_lower_inset"
    image_point: tuple[float, float]
    plane_point: tuple[float, float]
    weight: float
    within_plane_bounds: bool


@dataclass(frozen=True)
class ProjectedVehicle:
    """Proyección geométrica independiente de un ``TrackedVehicle`` sobre el suelo.

    No modifica el ``TrackedVehicle`` original y conserva su trazabilidad
    completa (``track_id``, ``camera_id``, ``frame_id``, ``timestamp``).
    Mantiene ``original_bottom_center`` y ``plane_position`` por compatibilidad.
    """

    track_id: int
    camera_id: str
    frame_id: int
    timestamp: float
    class_id: int
    class_name: str
    confidence: float
    frame_resolution: tuple[int, int]
    original_bbox: tuple[float, float, float, float]
    original_bottom_center: tuple[float, float]
    plane_position: tuple[float, float]
    plane_unit: PlaneUnit
    within_plane_bounds: bool
    estimated_ground_contact_points: tuple[EstimatedContactPoint, ...] = ()
    estimated_contact_centroid_plane: tuple[float, float] | None = None
    contact_projection_ratio: float = 1.0


@dataclass(frozen=True)
class UnprojectableVehicle:
    """Registro explícito de un vehículo que no pudo proyectarse sobre el suelo."""

    track_id: int
    camera_id: str
    frame_id: int
    timestamp: float
    class_id: int
    class_name: str
    confidence: float
    frame_resolution: tuple[int, int]
    original_bbox: tuple[float, float, float, float]
    reason: str


@dataclass(frozen=True)
class VehicleProjectionBatch:
    """Resultado completo de proyectar un conjunto de vehículos sin descartes silenciosos."""

    projected: tuple[ProjectedVehicle, ...] = ()
    unprojectable: tuple[UnprojectableVehicle, ...] = ()


@dataclass(frozen=True)
class ValidationIssue:
    """Problema detectado durante la validación de espacios."""

    severity: ValidationSeverity
    code: str
    message: str
    space_ids: tuple[str, ...]


@dataclass(frozen=True)
class OverlapWarning:
    """Detalle cuantitativo de superposición real (área > 0) entre dos espacios."""

    space_id_a: str
    space_id_b: str
    intersection_area: float
    overlap_pct_a: float
    overlap_pct_b: float
    coordinate_system: CoordinateSystem


@dataclass(frozen=True)
class GeometryValidationReport:
    """Resultado completo de validación diferenciando errores, advertencias y contactos."""

    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()
    overlaps: tuple[OverlapWarning, ...] = ()
    shared_edges: tuple[tuple[str, str], ...] = ()
    shared_vertices: tuple[tuple[str, str], ...] = ()

    @property
    def is_valid(self) -> bool:
        """``True`` cuando no existen errores bloqueantes (puede haber advertencias)."""
        return len(self.errors) == 0


@dataclass(frozen=True)
class VehicleSpaceRelation:
    """Relación geométrica pura entre un vehículo proyectado y un espacio (sin decidir ocupación)."""

    track_id: int
    space_id: str
    camera_id: str
    coordinate_system: CoordinateSystem
    point_inside: bool
    point_on_boundary: bool
    distance_to_space: float
    distance_to_center: float
    bbox_intersection_area: float | None = None
    bbox_space_iou: float | None = None
    bbox_overlap_ratio: float | None = None
    contact_points_inside_ratio: float | None = None
