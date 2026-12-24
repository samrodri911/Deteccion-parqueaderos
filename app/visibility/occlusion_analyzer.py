"""Análisis de oclusiones estáticas (GroundZone) y dinámicas auxiliares (YOLO)."""

from collections.abc import Sequence
from dataclasses import dataclass

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from app.calibration.coordinate_mapper import (
    CoordinateMapper,
    _build_estimated_contact_candidates,
)
from app.common.exceptions import CalibrationError
from app.detection.detection_models import VehicleDetection
from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType

_STATIC_OCCLUDER_TYPES = (ZoneType.OBSTACLE, ZoneType.AMBIGUOUS_AREA)


@dataclass(frozen=True)
class FrameDynamicOcclusion:
    """Resultado de oclusión dinámica sobre un espacio en un único fotograma."""

    confirmed_occluded_ratio: float
    ambiguous_overlap_ratio: float
    confirmed_count: int
    ambiguous_count: int


def evaluate_static_occlusion(
    space: ParkingSpace,
    zones: Sequence[GroundZone],
) -> tuple[float, tuple[str, ...]]:
    """Calcula la fracción del espacio cubierta por obstáculos o áreas ambiguas declaradas.

    Nunca inventa obstáculos no presentes en ``zones``.
    """
    space_poly = Polygon(space.polygon_normalized)
    if not space_poly.is_valid or space_poly.area <= 0.0:
        return (0.0, ())

    occluder_polys = []
    occluder_ids: list[str] = []
    for zone in zones:
        if zone.camera_id != space.camera_id:
            continue
        if zone.zone_type not in _STATIC_OCCLUDER_TYPES:
            continue
        z_poly = Polygon(zone.polygon_normalized)
        if not z_poly.is_valid or z_poly.area <= 0.0:
            continue
        inter = space_poly.intersection(z_poly)
        if not inter.is_empty and float(inter.area) > 1e-9:
            occluder_polys.append(inter)
            occluder_ids.append(zone.zone_id)

    if not occluder_polys:
        return (0.0, ())

    merged = unary_union(occluder_polys)
    ratio = max(0.0, min(1.0, float(merged.area / space_poly.area)))
    return (ratio, tuple(occluder_ids))


def evaluate_frame_dynamic_occlusion(
    space: ParkingSpace,
    detections: Sequence[VehicleDetection],
    frame_resolution: tuple[int, int],
    mapper: CoordinateMapper | None = None,
    min_overlap: float = 0.10,
) -> FrameDynamicOcclusion:
    """Evalúa oclusión dinámica externa diferenciando vehículo propio y ambigüedad.

    Reglas (sin asumir profundidad 3D exacta):
        - Vehículo propio del espacio: ``mapper`` válido y
          ``contact_inside_ratio >= 0.50`` → se excluye como oclusor externo.
        - Oclusor externo confirmado: (``mapper`` válido y
          ``contact_inside_ratio <= 0.15`` y ``is_in_front``) o detección en
          primer plano claramente delante del borde inferior del espacio
          (``y2 > space_y_max + 0.15 * space_h``).
        - Solapamiento ambiguo: evidencia insuficiente para distinguir entre
          vehículo propio u oclusor externo (se registra por separado).
    """
    if not detections:
        return FrameDynamicOcclusion(0.0, 0.0, 0, 0)

    space_px = space.to_pixel_polygon(frame_resolution)
    space_poly = Polygon(space_px)
    if not space_poly.is_valid or space_poly.area <= 0.0:
        return FrameDynamicOcclusion(0.0, 0.0, 0, 0)

    space_ys = [y for _, y in space_px]
    space_y_min = min(space_ys)
    space_y_max = max(space_ys)
    space_h = max(1.0, space_y_max - space_y_min)

    plane_poly: Polygon | None = None
    if mapper is not None and mapper.calibration.is_valid and mapper.calibration.camera_id == space.camera_id:
        try:
            plane_verts = space.to_plane_polygon(mapper)
            cand = Polygon(plane_verts)
            if cand.is_valid and cand.area > 0.0:
                plane_poly = cand
        except CalibrationError:
            plane_poly = None

    confirmed_polys = []
    ambiguous_polys = []
    confirmed_count = 0
    ambiguous_count = 0

    for det in detections:
        if det.camera_id != space.camera_id:
            continue
        det_box = box(*det.bbox)
        inter = space_poly.intersection(det_box)
        if inter.is_empty or float(inter.area) <= 0.0:
            continue

        overlap_ratio = float(inter.area / space_poly.area)
        if overlap_ratio < min_overlap:
            continue

        det_y2 = det.bbox[3]
        is_in_front = det_y2 > space_y_max + 0.08 * space_h
        clearly_in_front = det_y2 > space_y_max + 0.15 * space_h

        contact_ratio: float | None = None
        if mapper is not None and plane_poly is not None:
            candidates = _build_estimated_contact_candidates(det.bbox)
            total_w = 0.0
            inside_w = 0.0
            for _lbl, _reg, img_pt, weight in candidates:
                try:
                    plane_pt = mapper.image_to_plane([img_pt], frame_resolution=frame_resolution)[0]
                except CalibrationError:
                    continue
                total_w += weight
                if plane_poly.covers(Point(plane_pt)):
                    inside_w += weight
            if total_w > 0.0:
                contact_ratio = inside_w / total_w

        # Caso 1: evidencia geométrica consistente de vehículo propio del espacio.
        if contact_ratio is not None and contact_ratio >= 0.50:
            continue

        # Caso 2: oclusor externo confirmado por estar en primer plano y fuera del espacio.
        if (contact_ratio is not None and contact_ratio <= 0.15 and is_in_front) or clearly_in_front:
            confirmed_polys.append(inter)
            confirmed_count += 1
        else:
            # Caso 3: solapamiento sin evidencia suficiente -> ambiguo (no oclusión confirmada).
            ambiguous_polys.append(inter)
            ambiguous_count += 1

    confirmed_ratio = (
        max(0.0, min(1.0, float(unary_union(confirmed_polys).area / space_poly.area)))
        if confirmed_polys
        else 0.0
    )
    ambiguous_ratio = (
        max(0.0, min(1.0, float(unary_union(ambiguous_polys).area / space_poly.area)))
        if ambiguous_polys
        else 0.0
    )

    return FrameDynamicOcclusion(
        confirmed_occluded_ratio=confirmed_ratio,
        ambiguous_overlap_ratio=ambiguous_ratio,
        confirmed_count=confirmed_count,
        ambiguous_count=ambiguous_count,
    )
