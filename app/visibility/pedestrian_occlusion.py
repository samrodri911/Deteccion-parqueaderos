"""Evaluación geométrica y contextual de oclusión causada por peatones.

Separa explícitamente la interacción de personas respecto a la oclusión por
vehículos:
- Usa una silueta humana ahusada (aprox. 48 % del área del BBox) en lugar del
  rectángulo completo para descartar esquinas vacías sobre el pavimento.
- Evalúa la posición proyectada de los pies en el plano del suelo (carril,
  fuera del espacio, detrás en profundidad o dentro del cajón).
- Pondera de forma diferenciada peatones en movimiento (cruce rápido) frente a
  peatones detenidos o grupos que ocultan una fracción significativa del cajón.
- Detecta cuándo un peatón se superpone con un vehículo estacionado para evitar
  falsos ``FREE`` durante oclusiones temporales.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import CalibrationError
from app.detection.detection_models import PedestrianDetection
from app.geometry.parking_space import ParkingSpace
from app.occupancy.occupancy_models import OccupancyConfig, PedestrianSpaceEvidence
from app.tracking.tracking_models import TrackedPedestrian


class PedestrianInteractionRole(str, Enum):
    """Rol contextual de un peatón frente a un espacio de estacionamiento."""

    OUTSIDE_OR_BEHIND = "outside_or_behind"
    NEAR_WITHOUT_OCCLUSION = "near_without_occlusion"
    IN_LANE_FOREGROUND = "in_lane_foreground"
    CROSSING_THROUGH_SPACE = "crossing_through_space"
    STATIONARY_BLOCKING_SPACE = "stationary_blocking_space"
    NEAR_OR_OVER_VEHICLE = "near_or_over_vehicle"


@dataclass(frozen=True)
class SpacePedestrianOcclusionSummary:
    """Resumen agregado de interacción peatonal sobre un único espacio."""

    effective_occluded_ratio: float
    union_silhouette_ratio: float
    raw_bbox_overlap_ratio: float
    pedestrian_count: int
    shields_vehicle: bool
    evidences: tuple[PedestrianSpaceEvidence, ...] = ()


def build_pedestrian_silhouette_polygon(
    bbox: tuple[float, float, float, float],
) -> Polygon:
    """Aproxima la silueta humana dentro del BBox (elimina esquinas vacías).

    Retorna un polígono simétrico de 10 vértices con ~48–52 % del área del BBox,
    separado por completo de la geometría de los espacios.
    """
    x1, y1, x2, y2 = bbox
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    pts = [
        (x1 + 0.36 * w, y1),             # corona izq
        (x1 + 0.64 * w, y1),             # corona der
        (x1 + 0.72 * w, y1 + 0.14 * h),  # cabeza/cuello der
        (x1 + 0.90 * w, y1 + 0.28 * h),  # hombro der
        (x1 + 0.80 * w, y1 + 0.62 * h),  # cadera der
        (x1 + 0.70 * w, y2),             # pie der
        (x1 + 0.30 * w, y2),             # pie izq
        (x1 + 0.20 * w, y1 + 0.62 * h),  # cadera izq
        (x1 + 0.10 * w, y1 + 0.28 * h),  # hombro izq
        (x1 + 0.28 * w, y1 + 0.14 * h),  # cabeza/cuello izq
    ]
    poly = Polygon(pts)
    return poly if poly.is_valid and poly.area > 0.0 else box(x1, y1, x2, y2)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _bbox_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return (ix2 - ix1) * (iy2 - iy1)


def evaluate_pedestrians_for_spaces(
    pedestrians: Sequence[TrackedPedestrian | PedestrianDetection],
    spaces: Sequence[ParkingSpace],
    space_px_polys: Mapping[str, Polygon],
    space_plane_polys: Mapping[str, Polygon],
    lane_plane_polys: Sequence[Polygon],
    vehicle_boxes_by_space: Mapping[str, Sequence[tuple[float, float, float, float]]],
    mapper: CoordinateMapper | None,
    frame_resolution: tuple[int, int],
    config: OccupancyConfig,
) -> dict[str, SpacePedestrianOcclusionSummary]:
    """Evalúa oclusión contextual de peatones para todos los espacios de una cámara."""
    if not pedestrians or not spaces:
        return {
            sp.space_id: SpacePedestrianOcclusionSummary(0.0, 0.0, 0.0, 0, False, ())
            for sp in spaces
        }

    evs_by_space: dict[str, list[PedestrianSpaceEvidence]] = {sp.space_id: [] for sp in spaces}
    sil_polys_by_space: dict[str, list[Polygon]] = {sp.space_id: [] for sp in spaces}
    raw_polys_by_space: dict[str, list[Polygon]] = {sp.space_id: [] for sp in spaces}
    weights_by_space: dict[str, list[tuple[float, float]]] = {sp.space_id: [] for sp in spaces}
    shield_by_space: dict[str, bool] = {sp.space_id: False for sp in spaces}

    for ped in pedestrians:
        if ped.confidence < 0.15:
            continue
        ped_tid = int(getattr(ped, "track_id", 0))
        dwell_s = float(getattr(ped, "dwell_seconds", 0.0))
        is_stationary = bool(
            getattr(ped, "is_stationary", False)
            and dwell_s >= config.pedestrian_stationary_seconds
        )
        foot_px = ped.bottom_center
        foot_plane_pt: Point | None = None
        if mapper is not None and mapper.calibration.is_valid:
            try:
                proj = mapper.image_to_plane([foot_px], frame_resolution=frame_resolution)[0]
                foot_plane_pt = Point(proj)
            except CalibrationError:
                foot_plane_pt = None

        foot_in_lane = bool(
            foot_plane_pt is not None
            and any(lp.covers(foot_plane_pt) for lp in lane_plane_polys)
        )
        raw_box = box(*ped.bbox)
        sil_poly = build_pedestrian_silhouette_polygon(ped.bbox)
        ped_area = max(1.0, (ped.bbox[2] - ped.bbox[0]) * (ped.bbox[3] - ped.bbox[1]))

        for sp in spaces:
            sp_poly = space_px_polys.get(sp.space_id)
            if sp_poly is None or not sp_poly.is_valid or sp_poly.area <= 0.0:
                continue
            sp_area = float(sp_poly.area)
            raw_inter = sp_poly.intersection(raw_box)
            if raw_inter.is_empty or float(raw_inter.area) <= 0.0:
                continue
            raw_ratio = _clamp01(float(raw_inter.area) / sp_area)

            sp_plane = space_plane_polys.get(sp.space_id)
            foot_in_space = bool(
                (foot_plane_pt is not None and sp_plane is not None and sp_plane.covers(foot_plane_pt))
                or sp_poly.covers(Point(foot_px))
            )

            _, sy_min, _, sy_max = sp_poly.bounds
            sp_h = max(1.0, sy_max - sy_min)

            # Orden de profundidad aproximado: persona detrás del borde superior del cajón.
            if not foot_in_space and ped.bbox[3] <= sy_min + 0.08 * sp_h:
                evs_by_space[sp.space_id].append(
                    PedestrianSpaceEvidence(
                        camera_id=sp.camera_id,
                        pedestrian_track_id=ped_tid,
                        confidence=float(ped.confidence),
                        role=PedestrianInteractionRole.OUTSIDE_OR_BEHIND.value,
                        foot_in_space=False,
                        foot_in_driving_lane=foot_in_lane,
                        raw_bbox_overlap_ratio=raw_ratio,
                        silhouette_overlap_ratio=0.0,
                        weighted_occlusion_ratio=0.0,
                        dwell_seconds=dwell_s,
                        is_stationary=is_stationary,
                        shields_vehicle=False,
                    )
                )
                continue

            sil_inter = sp_poly.intersection(sil_poly)
            sil_ratio = _clamp01(float(sil_inter.area) / sp_area) if not sil_inter.is_empty else 0.0

            # Proximidad sin oclusión real (esquina vacía del BBox tocando el polígono).
            if sil_ratio < config.min_pedestrian_silhouette_overlap:
                evs_by_space[sp.space_id].append(
                    PedestrianSpaceEvidence(
                        camera_id=sp.camera_id,
                        pedestrian_track_id=ped_tid,
                        confidence=float(ped.confidence),
                        role=PedestrianInteractionRole.NEAR_WITHOUT_OCCLUSION.value,
                        foot_in_space=foot_in_space,
                        foot_in_driving_lane=foot_in_lane,
                        raw_bbox_overlap_ratio=raw_ratio,
                        silhouette_overlap_ratio=sil_ratio,
                        weighted_occlusion_ratio=0.0,
                        dwell_seconds=dwell_s,
                        is_stationary=is_stationary,
                        shields_vehicle=False,
                    )
                )
                continue

            # Verificar superposición/proximidad directa con un vehículo asociado al espacio.
            veh_boxes = vehicle_boxes_by_space.get(sp.space_id, ())
            overlaps_veh = any(
                (_bbox_intersection_area(ped.bbox, vb) / ped_area) >= 0.20
                for vb in veh_boxes
            )

            shields_veh = False
            if overlaps_veh:
                role = PedestrianInteractionRole.NEAR_OR_OVER_VEHICLE
                weight = 0.25 if not is_stationary else 0.45
                shields_veh = True
            elif foot_in_space and is_stationary:
                role = PedestrianInteractionRole.STATIONARY_BLOCKING_SPACE
                weight = 0.85
            elif foot_in_space:
                role = PedestrianInteractionRole.CROSSING_THROUGH_SPACE
                weight = 0.40
            elif foot_in_lane and sil_ratio < 0.14:
                role = PedestrianInteractionRole.NEAR_WITHOUT_OCCLUSION
                weight = 0.0
            else:
                role = PedestrianInteractionRole.IN_LANE_FOREGROUND
                weight = 0.70 if is_stationary else 0.35

            if weight > 0.0 and not sil_inter.is_empty:
                sil_polys_by_space[sp.space_id].append(sil_inter)
                raw_polys_by_space[sp.space_id].append(raw_inter)
                weights_by_space[sp.space_id].append((sil_ratio, weight))
                if sil_ratio >= config.pedestrian_vehicle_shield_min_silhouette and (overlaps_veh or is_stationary or foot_in_space):
                    shield_by_space[sp.space_id] = True

            evs_by_space[sp.space_id].append(
                PedestrianSpaceEvidence(
                    camera_id=sp.camera_id,
                    pedestrian_track_id=ped_tid,
                    confidence=float(ped.confidence),
                    role=role.value,
                    foot_in_space=foot_in_space,
                    foot_in_driving_lane=foot_in_lane,
                    raw_bbox_overlap_ratio=raw_ratio,
                    silhouette_overlap_ratio=sil_ratio,
                    weighted_occlusion_ratio=_clamp01(sil_ratio * weight),
                    dwell_seconds=dwell_s,
                    is_stationary=is_stationary,
                    shields_vehicle=shields_veh,
                )
            )

    summaries: dict[str, SpacePedestrianOcclusionSummary] = {}
    for sp in spaces:
        sid = sp.space_id
        sp_area = max(1.0, float(space_px_polys[sid].area))
        evs = tuple(evs_by_space[sid])
        sil_list = sil_polys_by_space[sid]
        raw_list = raw_polys_by_space[sid]
        if not sil_list:
            summaries[sid] = SpacePedestrianOcclusionSummary(
                effective_occluded_ratio=0.0,
                union_silhouette_ratio=0.0,
                raw_bbox_overlap_ratio=max((e.raw_bbox_overlap_ratio for e in evs), default=0.0),
                pedestrian_count=len(evs),
                shields_vehicle=False,
                evidences=evs,
            )
            continue

        union_sil_ratio = _clamp01(float(unary_union(sil_list).area) / sp_area)
        union_raw_ratio = _clamp01(float(unary_union(raw_list).area) / sp_area)
        w_pairs = weights_by_space[sid]
        total_r = sum(r for r, _ in w_pairs)
        mean_weight = (sum(r * w for r, w in w_pairs) / total_r) if total_r > 1e-9 else 0.0

        # Curva de ocultabilidad a escala vehicular:
        # un peatón que tapa poco espacio no puede ocultar un automóvil completo.
        if union_sil_ratio < config.min_pedestrian_silhouette_overlap:
            eff_occ = 0.0
        elif union_sil_ratio < config.pedestrian_significant_occlusion_threshold:
            eff_occ = _clamp01(mean_weight * 0.45 * union_sil_ratio)
        elif union_sil_ratio >= 0.50:
            eff_occ = _clamp01(max(mean_weight, 0.85) * union_sil_ratio)
        else:
            # Transición suave en [significant_threshold, 0.50)
            span = max(0.01, 0.50 - config.pedestrian_significant_occlusion_threshold)
            alpha = (union_sil_ratio - config.pedestrian_significant_occlusion_threshold) / span
            eff_w = mean_weight + alpha * (max(mean_weight, 0.85) - mean_weight)
            eff_occ = _clamp01(eff_w * union_sil_ratio)

        summaries[sid] = SpacePedestrianOcclusionSummary(
            effective_occluded_ratio=eff_occ,
            union_silhouette_ratio=union_sil_ratio,
            raw_bbox_overlap_ratio=union_raw_ratio,
            pedestrian_count=len(evs),
            shields_vehicle=shield_by_space[sid],
            evidences=evs,
        )

    return summaries
