"""Operaciones geométricas, validación de espacios y relaciones con Shapely.

Limitación conocida en bordes compartidos:
    Dos espacios adyacentes pueden compartir una arista o un vértice exacto por
    diseño. Por ello, ``classify_polygon_contact`` diferencia explícitamente:
    - ``SHARED_VERTEX`` (intersección de dimensión 0, área 0)
    - ``SHARED_EDGE`` (intersección de dimensión 1, área 0)
    - ``OVERLAP`` (intersección con área > ``area_eps``)
    Solo ``OVERLAP`` genera una advertencia de superposición.

Este módulo no decide disponibilidad ni ocupación (``FREE``/``OCCUPIED``/``UNKNOWN``);
eso pertenece a una fase posterior.
"""

from collections.abc import Sequence
import math

from shapely.geometry import Point, Polygon, box

from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.enums import CoordinateSystem
from app.common.exceptions import GeometryError
from app.geometry.parking_space import (
    ContactType,
    GeometryValidationReport,
    OverlapWarning,
    ParkingSpace,
    ProjectedVehicle,
    ValidationIssue,
    ValidationSeverity,
    VehicleSpaceRelation,
)

Vertices = Sequence[tuple[float, float]]


def build_shapely_polygon(vertices: Vertices) -> Polygon:
    """Construye un polígono Shapely validando que tenga al menos 3 vértices finitos."""
    if len(vertices) < 3:
        raise GeometryError(f"Un polígono requiere al menos 3 vértices (recibidos: {len(vertices)}).")
    for x, y in vertices:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise GeometryError(f"El polígono contiene coordenadas no finitas: ({x}, {y}).")
    return Polygon(vertices)


def clip_polygon_to_unit_square(vertices: Vertices) -> tuple[tuple[float, float], ...]:
    """Recorta un polígono normalizado contra ``[0, 1] x [0, 1]`` preservando sus aristas.

    Evita deformar el ángulo de las líneas divisorias cuando un vértice cae
    ligeramente fuera del campo visual de la cámara.
    """
    poly = build_shapely_polygon(vertices)
    if not poly.is_valid:
        raise GeometryError("No se puede recortar un polígono inválido o autointersecado.")
    clipped = poly.intersection(box(0.0, 0.0, 1.0, 1.0))
    if clipped.is_empty or clipped.geom_type != "Polygon" or clipped.area <= 0.0:
        raise GeometryError("El recorte contra [0, 1] x [0, 1] no produjo un polígono válido.")
    coords = list(clipped.exterior.coords)
    if len(coords) > 1 and coords[0] == coords[-1]:
        coords = coords[:-1]
    return tuple((float(x), float(y)) for x, y in coords)


def is_point_inside(point: tuple[float, float], vertices: Vertices) -> bool:
    """Retorna ``True`` si el punto está estrictamente dentro del polígono."""
    poly = build_shapely_polygon(vertices)
    return bool(poly.contains(Point(point)))


def is_point_on_boundary(point: tuple[float, float], vertices: Vertices, tolerance: float = 1e-9) -> bool:
    """Retorna ``True`` si el punto se encuentra sobre el borde del polígono."""
    poly = build_shapely_polygon(vertices)
    return bool(poly.boundary.distance(Point(point)) <= tolerance)


def point_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Distancia euclidiana entre dos puntos 2D."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def point_to_polygon_distance(point: tuple[float, float], vertices: Vertices) -> float:
    """Distancia mínima de un punto al polígono (0.0 si está dentro o en el borde)."""
    poly = build_shapely_polygon(vertices)
    return float(poly.distance(Point(point)))


def polygon_area(vertices: Vertices) -> float:
    """Área del polígono en las unidades de sus coordenadas."""
    return float(build_shapely_polygon(vertices).area)


def polygon_perimeter(vertices: Vertices) -> float:
    """Perímetro del polígono en las unidades de sus coordenadas."""
    return float(build_shapely_polygon(vertices).length)


def polygon_center(vertices: Vertices) -> tuple[float, float]:
    """Centroide geométrico ``(cx, cy)`` del polígono."""
    centroid = build_shapely_polygon(vertices).centroid
    return (float(centroid.x), float(centroid.y))


def polygon_intersection_area(poly_a: Vertices, poly_b: Vertices) -> float:
    """Área de intersección entre dos polígonos."""
    pa = build_shapely_polygon(poly_a)
    pb = build_shapely_polygon(poly_b)
    return float(pa.intersection(pb).area)


def polygon_iou(poly_a: Vertices, poly_b: Vertices) -> float:
    """Calcula Intersection over Union (IoU) entre dos polígonos."""
    pa = build_shapely_polygon(poly_a)
    pb = build_shapely_polygon(poly_b)
    inter = float(pa.intersection(pb).area)
    union = float(pa.union(pb).area)
    if union <= 0.0:
        return 0.0
    return inter / union


def classify_polygon_contact(
    poly_a: Polygon,
    poly_b: Polygon,
    area_eps: float = 1e-9,
) -> tuple[ContactType, float]:
    """Diferencia entre disjunto, vértice compartido, borde compartido y superposición real."""
    if not poly_a.intersects(poly_b):
        return (ContactType.DISJOINT, 0.0)

    inter = poly_a.intersection(poly_b)
    area = float(inter.area)
    if area > area_eps:
        return (ContactType.OVERLAP, area)

    geom_type = inter.geom_type
    if geom_type in ("Point", "MultiPoint"):
        return (ContactType.SHARED_VERTEX, 0.0)
    if geom_type in ("LineString", "MultiLineString"):
        return (ContactType.SHARED_EDGE, 0.0)
    if geom_type == "GeometryCollection":
        has_line = any(g.geom_type in ("LineString", "MultiLineString") for g in inter.geoms)
        return (ContactType.SHARED_EDGE if has_line else ContactType.SHARED_VERTEX, 0.0)
    return (ContactType.DISJOINT, 0.0)


def _has_repeated_vertices(vertices: Vertices, eps: float = 1e-9) -> bool:
    for i in range(len(vertices)):
        for j in range(i + 1, len(vertices)):
            if point_distance(vertices[i], vertices[j]) <= eps:
                return True
    return False


def validate_spaces(
    spaces: Sequence[ParkingSpace],
    min_area_normalized: float = 1e-4,
    overlap_area_eps: float = 1e-9,
    min_proximity_normalized: float | None = None,
) -> GeometryValidationReport:
    """Valida espacios diferenciando errores bloqueantes y advertencias revisables.

    Nunca elimina, modifica ni fusiona polígonos automáticamente.
    """
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    overlaps: list[OverlapWarning] = []
    shared_edges: list[tuple[str, str]] = []
    shared_vertices: list[tuple[str, str]] = []

    seen_ids: set[str] = set()
    valid_polys: list[tuple[ParkingSpace, Polygon]] = []

    for space in spaces:
        if space.space_id in seen_ids:
            errors.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="duplicate_space_id",
                    message=f"Identificador de espacio duplicado: '{space.space_id}'.",
                    space_ids=(space.space_id,),
                )
            )
            continue
        seen_ids.add(space.space_id)

        verts = space.polygon_normalized
        if len(verts) < 3:
            errors.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="too_few_vertices",
                    message=f"[{space.space_id}] El polígono tiene menos de 3 vértices ({len(verts)}).",
                    space_ids=(space.space_id,),
                )
            )
            continue

        if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in verts):
            errors.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="non_finite_vertex",
                    message=f"[{space.space_id}] Contiene coordenadas no finitas.",
                    space_ids=(space.space_id,),
                )
            )
            continue

        if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in verts):
            errors.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="vertex_out_of_bounds",
                    message=f"[{space.space_id}] Tiene vértices fuera de los límites normalizados [0, 1].",
                    space_ids=(space.space_id,),
                )
            )
            continue

        if _has_repeated_vertices(verts):
            errors.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="repeated_vertex",
                    message=f"[{space.space_id}] Contiene vértices repetidos.",
                    space_ids=(space.space_id,),
                )
            )
            continue

        poly = Polygon(verts)
        if not poly.is_valid:
            errors.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="invalid_or_self_intersecting",
                    message=f"[{space.space_id}] Polígono inválido o autointersecado.",
                    space_ids=(space.space_id,),
                )
            )
            continue

        area = float(poly.area)
        if area <= 0.0 or area < min_area_normalized:
            errors.append(
                ValidationIssue(
                    severity=ValidationSeverity.ERROR,
                    code="area_too_small",
                    message=(
                        f"[{space.space_id}] Área normalizada insuficiente "
                        f"({area:.6f} < {min_area_normalized:.6f})."
                    ),
                    space_ids=(space.space_id,),
                )
            )
            continue

        valid_polys.append((space, poly))

    # Comparación por pares dentro de la misma cámara.
    for i in range(len(valid_polys)):
        space_a, poly_a = valid_polys[i]
        for j in range(i + 1, len(valid_polys)):
            space_b, poly_b = valid_polys[j]
            if space_a.camera_id != space_b.camera_id:
                continue

            contact, inter_area = classify_polygon_contact(poly_a, poly_b, area_eps=overlap_area_eps)
            if contact == ContactType.OVERLAP:
                pct_a = (inter_area / float(poly_a.area)) * 100.0
                pct_b = (inter_area / float(poly_b.area)) * 100.0
                overlaps.append(
                    OverlapWarning(
                        space_id_a=space_a.space_id,
                        space_id_b=space_b.space_id,
                        intersection_area=inter_area,
                        overlap_pct_a=pct_a,
                        overlap_pct_b=pct_b,
                        coordinate_system=CoordinateSystem.IMAGE_NORMALIZED,
                    )
                )
                warnings.append(
                    ValidationIssue(
                        severity=ValidationSeverity.WARNING,
                        code="space_overlap",
                        message=(
                            f"Superposición entre '{space_a.space_id}' ({pct_a:.1f}% de A) "
                            f"y '{space_b.space_id}' ({pct_b:.1f}% de B); área_norm={inter_area:.6f}."
                        ),
                        space_ids=(space_a.space_id, space_b.space_id),
                    )
                )
            elif contact == ContactType.SHARED_EDGE:
                shared_edges.append((space_a.space_id, space_b.space_id))
            elif contact == ContactType.SHARED_VERTEX:
                shared_vertices.append((space_a.space_id, space_b.space_id))
            elif min_proximity_normalized is not None:
                dist = float(poly_a.distance(poly_b))
                if 0.0 < dist < min_proximity_normalized:
                    warnings.append(
                        ValidationIssue(
                            severity=ValidationSeverity.WARNING,
                            code="spaces_too_close",
                            message=(
                                f"Espacios muy cercanos: '{space_a.space_id}' y '{space_b.space_id}' "
                                f"(distancia_norm={dist:.5f})."
                            ),
                            space_ids=(space_a.space_id, space_b.space_id),
                        )
                    )

    return GeometryValidationReport(
        errors=tuple(errors),
        warnings=tuple(warnings),
        overlaps=tuple(overlaps),
        shared_edges=tuple(shared_edges),
        shared_vertices=tuple(shared_vertices),
    )


def analyze_vehicle_relations(
    projected_vehicle: ProjectedVehicle,
    spaces: Sequence[ParkingSpace],
    mapper: CoordinateMapper,
    include_bbox_overlap: bool = True,
) -> list[VehicleSpaceRelation]:
    """Calcula relaciones geométricas puras entre un vehículo proyectado y los espacios activos.

    Usa ``projected_vehicle.plane_position`` (``bottom_center`` transformado) sobre
    los polígonos proyectados derivados dinámicamente de ``mapper``.
    La intersección bbox-polígono en píxeles es únicamente complementaria.
    """
    if projected_vehicle.camera_id != mapper.calibration.camera_id:
        raise GeometryError(
            f"camera_id incompatible entre vehículo ('{projected_vehicle.camera_id}') "
            f"y calibración ('{mapper.calibration.camera_id}')."
        )

    pt = Point(projected_vehicle.plane_position)
    x1, y1, x2, y2 = projected_vehicle.original_bbox
    bbox_poly = box(x1, y1, x2, y2) if include_bbox_overlap else None

    relations: list[VehicleSpaceRelation] = []
    for space in spaces:
        if not space.enabled or space.camera_id != projected_vehicle.camera_id:
            continue

        plane_verts = space.to_plane_polygon(mapper)
        plane_poly = build_shapely_polygon(plane_verts)
        if not plane_poly.is_valid:
            continue

        centroid = plane_poly.centroid
        on_boundary = bool(plane_poly.boundary.distance(pt) <= 1e-6)
        inside = bool(plane_poly.contains(pt)) and not on_boundary
        dist_space = float(plane_poly.distance(pt))
        dist_center = point_distance(
            projected_vehicle.plane_position,
            (float(centroid.x), float(centroid.y)),
        )

        bbox_inter_area: float | None = None
        bbox_iou: float | None = None
        bbox_ratio: float | None = None
        if bbox_poly is not None:
            px_verts = space.to_pixel_polygon(projected_vehicle.frame_resolution)
            px_poly = build_shapely_polygon(px_verts)
            if px_poly.is_valid and px_poly.area > 0.0:
                inter_area = float(px_poly.intersection(bbox_poly).area)
                union_area = float(px_poly.union(bbox_poly).area)
                bbox_inter_area = inter_area
                bbox_iou = (inter_area / union_area) if union_area > 0.0 else 0.0
                bbox_ratio = inter_area / float(px_poly.area)

        contact_ratio: float | None = None
        est_contacts = projected_vehicle.estimated_ground_contact_points
        if est_contacts:
            total_w = sum(p.weight for p in est_contacts)
            if total_w > 0.0:
                inside_w = sum(
                    p.weight for p in est_contacts if plane_poly.covers(Point(p.plane_point))
                )
                contact_ratio = float(inside_w / total_w)

        relations.append(
            VehicleSpaceRelation(
                track_id=projected_vehicle.track_id,
                space_id=space.space_id,
                camera_id=projected_vehicle.camera_id,
                coordinate_system=CoordinateSystem.REFERENCE_PLANE,
                point_inside=inside,
                point_on_boundary=on_boundary,
                distance_to_space=dist_space,
                distance_to_center=dist_center,
                bbox_intersection_area=bbox_inter_area,
                bbox_space_iou=bbox_iou,
                bbox_overlap_ratio=bbox_ratio,
                contact_points_inside_ratio=contact_ratio,
            )
        )

    return relations
