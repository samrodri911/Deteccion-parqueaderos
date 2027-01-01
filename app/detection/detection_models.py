"""Contratos de datos para detección de vehículos.

Este módulo no importa OpenCV, PyTorch ni Ultralytics para mantener los modelos
del dominio completamente desacoplados del framework de inferencia.
"""

from dataclasses import dataclass

from app.common.exceptions import ConfigurationError, DetectionError

# Identificadores oficiales COCO para categorías de vehículos.
COCO_VEHICLE_CLASSES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Identificador oficial COCO para peatones/personas (nunca es vehículo).
COCO_PERSON_CLASS_ID: int = 0
COCO_PERSON_CLASS_NAME: str = "person"


@dataclass(frozen=True)
class DetectorConfig:
    """Configuración del detector de vehículos (y opcionalmente peatones en una sola pasada)."""

    model_path: str = "models/yolo11s.pt"
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    imgsz: int = 640
    device: str = "auto"
    allowed_classes: tuple[int, ...] = (2, 3, 5, 7)
    inference_interval: int = 1
    detect_pedestrians: bool = False
    pedestrian_confidence_threshold: float = 0.25
    suppress_vehicle_ghost_on_person_iou: float = 0.45

    def __post_init__(self) -> None:
        if not self.model_path or not self.model_path.strip():
            raise ConfigurationError("model_path no puede estar vacío.")
        if not (0.0 < self.confidence_threshold <= 1.0):
            raise ConfigurationError(
                f"confidence_threshold debe estar en (0, 1] (recibido: {self.confidence_threshold})."
            )
        if not (0.0 < self.iou_threshold <= 1.0):
            raise ConfigurationError(
                f"iou_threshold debe estar en (0, 1] (recibido: {self.iou_threshold})."
            )
        if self.imgsz <= 0:
            raise ConfigurationError(f"imgsz debe ser > 0 (recibido: {self.imgsz}).")
        if not self.device or not self.device.strip():
            raise ConfigurationError("device no puede estar vacío.")
        if not self.allowed_classes:
            raise ConfigurationError("allowed_classes debe incluir al menos una clase.")
        if COCO_PERSON_CLASS_ID in self.allowed_classes:
            raise ConfigurationError(
                "La clase 'person' (COCO ID 0) no debe incluirse en allowed_classes de vehículos; "
                "habilite detect_pedestrians=True para mantener peatones y vehículos separados."
            )
        if not (0.0 < self.pedestrian_confidence_threshold <= 1.0):
            raise ConfigurationError(
                "pedestrian_confidence_threshold debe estar en (0, 1] "
                f"(recibido: {self.pedestrian_confidence_threshold})."
            )
        if not (0.0 < self.suppress_vehicle_ghost_on_person_iou <= 1.0):
            raise ConfigurationError(
                "suppress_vehicle_ghost_on_person_iou debe estar en (0, 1] "
                f"(recibido: {self.suppress_vehicle_ghost_on_person_iou})."
            )
        if self.inference_interval < 1:
            raise ConfigurationError(
                f"inference_interval debe ser >= 1 (recibido: {self.inference_interval})."
            )


@dataclass(frozen=True)
class PedestrianDetection:
    """Detección individual de un peatón/persona (COCO ID 0) en píxeles originales.

    Nunca se utiliza como evidencia de ocupación vehicular; se mantiene separada
    para evaluar oclusión contextual y proteger vehículos estacionados ocultos.
    """

    camera_id: str
    frame_id: int
    timestamp: float
    confidence: float
    bbox: tuple[float, float, float, float]
    frame_resolution: tuple[int, int]  # (orig_width, orig_height)
    class_id: int = COCO_PERSON_CLASS_ID
    class_name: str = COCO_PERSON_CLASS_NAME

    def __post_init__(self) -> None:
        if self.class_id != COCO_PERSON_CLASS_ID:
            raise DetectionError(
                f"PedestrianDetection requiere class_id={COCO_PERSON_CLASS_ID} (recibido: {self.class_id})."
            )
        orig_w, orig_h = self.frame_resolution
        if orig_w <= 0 or orig_h <= 0:
            raise DetectionError(
                f"frame_resolution inválida: {self.frame_resolution}."
            )
        x1, y1, x2, y2 = self.bbox
        if not (0.0 <= x1 < x2 <= float(orig_w) and 0.0 <= y1 < y2 <= float(orig_h)):
            raise DetectionError(
                f"bbox inválida {self.bbox} para resolución {self.frame_resolution}."
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise DetectionError(
                f"confidence debe estar en [0, 1] (recibido: {self.confidence})."
            )

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def center(self) -> tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Punto aproximado de apoyo de los pies sobre el suelo."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])


@dataclass(frozen=True)
class VehicleDetection:
    """Detección individual de un vehículo en píxeles del fotograma original.

    Formato de ``bbox``: ``(x1, y1, x2, y2)`` donde ``(x1, y1)`` es la esquina
    superior izquierda y ``(x2, y2)`` la esquina inferior derecha.
    """

    camera_id: str
    frame_id: int
    timestamp: float
    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    frame_resolution: tuple[int, int]  # (orig_width, orig_height)

    def __post_init__(self) -> None:
        orig_w, orig_h = self.frame_resolution
        if orig_w <= 0 or orig_h <= 0:
            raise DetectionError(
                f"frame_resolution inválida: {self.frame_resolution}."
            )
        x1, y1, x2, y2 = self.bbox
        if not (0.0 <= x1 < x2 <= float(orig_w) and 0.0 <= y1 < y2 <= float(orig_h)):
            raise DetectionError(
                f"bbox inválida {self.bbox} para resolución {self.frame_resolution}."
            )
        if not (0.0 <= self.confidence <= 1.0):
            raise DetectionError(
                f"confidence debe estar en [0, 1] (recibido: {self.confidence})."
            )

    @property
    def width(self) -> float:
        """Ancho de la caja delimitadora en píxeles."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        """Alto de la caja delimitadora en píxeles."""
        return self.bbox[3] - self.bbox[1]

    @property
    def center(self) -> tuple[float, float]:
        """Centro geométrico ``(cx, cy)`` de la caja en píxeles."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Punto inferior central ``((x1 + x2) / 2, y2)`` como aproximación al suelo."""
        return ((self.bbox[0] + self.bbox[2]) / 2.0, self.bbox[3])


@dataclass(frozen=True)
class SceneDetectionBatch:
    """Resultado estructurado de una sola pasada YOLO con clases separadas."""

    vehicles: tuple[VehicleDetection, ...] = ()
    pedestrians: tuple[PedestrianDetection, ...] = ()
