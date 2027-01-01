"""Reglas geométricas, cinemáticas, ponderación Fase 4 y fusión multicámara (Fase 5)."""

from collections import deque
from collections.abc import Mapping, Sequence
import math

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from app.calibration.coordinate_mapper import CoordinateMapper
from app.geometry.parking_space import (
    ParkingSpace,
    ProjectedVehicle,
    UnprojectableVehicle,
    ZoneType,
)
from app.geometry.spatial_analyzer import analyze_vehicle_relations
from app.occupancy.occupancy_models import (
    CameraFrameInput,
    CameraSpaceObservation,
    FusedSpaceObservation,
    OccupancyConfig,
    OccupancyStatus,
    TrackKinematicSnapshot,
    UnknownReasonCode,
    VehicleMatchRole,
    VehicleSpaceEvidence,
)
from app.tracking.tracking_models import TrackState, TrackedVehicle
from app.visibility.pedestrian_occlusion import evaluate_pedestrians_for_spaces
from app.visibility.visibility_models import (
    CameraSpaceEvaluation,
    ObservationQualityLevel,
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class _TrackHistoryEntry:
    __slots__ = ("samples", "last_active_timestamp")

    def __init__(self, timestamp: float, anchor: tuple[float, float], is_active: bool) -> None:
        self.samples: deque[tuple[float, tuple[float, float]]] = deque([(timestamp, anchor)])
        self.last_active_timestamp: float | None = timestamp if is_active else None


class TrackMotionTracker:
    """Mantiene trayectorias cortas por ``(camera_id, track_id)`` para inferir movimiento."""

    def __init__(self, config: OccupancyConfig) -> None:
        self.config = config
        self._entries: dict[tuple[str, int], _TrackHistoryEntry] = {}

    def update_and_snapshot(
        self,
        vehicle: TrackedVehicle,
        plane_anchor: tuple[float, float],
    ) -> tuple[TrackKinematicSnapshot | None, str | None]:
        """Actualiza la trayectoria del track y retorna su resumen cinemático o motivo de descarte."""
        key = (vehicle.camera_id, vehicle.track_id)
        if vehicle.track_state == TrackState.REMOVED:
            self._entries.pop(key, None)
            return (None, f"track #{vehicle.track_id} REMOVED descartado")

        is_active = vehicle.track_state == TrackState.ACTIVE
        entry = self._entries.get(key)
        if entry is None:
            entry = _TrackHistoryEntry(vehicle.timestamp, plane_anchor, is_active=is_active)
            self._entries[key] = entry
        else:
            # No añadir muestras con timestamp regresivo.
            if entry.samples and vehicle.timestamp >= entry.samples[-1][0]:
                entry.samples.append((vehicle.timestamp, plane_anchor))
            if is_active:
                entry.last_active_timestamp = vehicle.timestamp

        # Podar muestras fuera de la ventana cinemática.
        cutoff = vehicle.timestamp - self.config.motion_window_seconds
        while len(entry.samples) > 2 and entry.samples[0][0] < cutoff:
            entry.samples.popleft()

        if vehicle.track_state == TrackState.LOST:
            if entry.last_active_timestamp is None:
                return (None, f"track #{vehicle.track_id} LOST sin observación ACTIVE previa")
            lost_elapsed = vehicle.timestamp - entry.last_active_timestamp
            if lost_elapsed > self.config.max_lost_track_grace_seconds:
                return (
                    None,
                    f"track #{vehicle.track_id} LOST expirado ({lost_elapsed:.2f}s > {self.config.max_lost_track_grace_seconds:.2f}s)",
                )

        t0, p0 = entry.samples[0]
        t1, p1 = entry.samples[-1]
        age = max(0.0, t1 - t0)
        disp = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        speed = (disp / age) if age > 1e-6 else 0.0

        has_history = age >= self.config.min_motion_eval_seconds
        is_moving = has_history and (
            disp >= self.config.min_moving_displacement_plane
            or speed >= self.config.min_moving_speed_plane_per_sec
        )
        is_stationary = has_history and disp <= self.config.max_stationary_displacement_plane

        return (
            TrackKinematicSnapshot(
                track_id=vehicle.track_id,
                camera_id=vehicle.camera_id,
                observation_count=len(entry.samples),
                age_seconds=age,
                displacement_plane=disp,
                speed_plane_per_sec=speed,
                is_moving=is_moving,
                is_stationary=is_stationary,
            ),
            None,
        )

    def prune_stale(self, camera_id: str, current_timestamp: float) -> None:
        max_idle = max(self.config.motion_window_seconds, self.config.max_lost_track_grace_seconds) * 3.0
        to_remove = [
            k
            for k, entry in self._entries.items()
            if k[0] == camera_id and entry.samples and (current_timestamp - entry.samples[-1][0]) > max_idle
        ]
        for k in to_remove:
            del self._entries[k]


def _evaluate_vehicle_role_assignments(
    projected: ProjectedVehicle,
    track_state: TrackState,
    kinematics: TrackKinematicSnapshot,
    spaces: Sequence[ParkingSpace],
    space_px_polys: dict[str, Polygon],
    driving_lane_plane_polys: Sequence[Polygon],
    mapper: CoordinateMapper,
    config: OccupancyConfig,
) -> list[tuple[str, VehicleSpaceEvidence]]:
    """Asigna un rol geométrico-cinemático por espacio evitando ocupaciones duplicadas."""
    anchor = projected.estimated_contact_centroid_plane or projected.plane_position
    anchor_pt = Point(anchor)
    bottom_pt = Point(projected.plane_position)
    in_lane = any(lp.covers(anchor_pt) or lp.covers(bottom_pt) for lp in driving_lane_plane_polys)

    rels = analyze_vehicle_relations(projected, spaces, mapper=mapper, include_bbox_overlap=True)
    candidates = []
    for rel in rels:
        bbox_ratio = float(rel.bbox_overlap_ratio or 0.0)
        contact_ratio = (
            float(rel.contact_points_inside_ratio)
            if rel.contact_points_inside_ratio is not None
            else (1.0 if rel.point_inside else 0.0)
        )
        if not rel.point_inside and contact_ratio <= 0.0 and bbox_ratio < config.min_bbox_overlap_for_interaction:
            continue

        inside_val = 1.0 if rel.point_inside else (0.5 if rel.point_on_boundary else 0.0)
        bbox_val = min(1.0, bbox_ratio / 0.50)
        conf_val = projected.confidence * (
            config.lost_track_weight_factor if track_state == TrackState.LOST else 1.0
        )
        assoc = (
            config.weight_contact_ratio * contact_ratio
            + config.weight_point_inside * inside_val
            + config.weight_bbox_overlap * bbox_val
            + config.weight_detection_confidence * conf_val
        )
        if kinematics.is_moving:
            assoc *= 0.30

        candidates.append((rel, contact_ratio, bbox_ratio, _clamp01(assoc)))

    if not candidates:
        return []

    candidates.sort(key=lambda item: (-item[3], -item[1], -item[2], item[0].space_id))
    top_rel, top_contact, top_bbox, top_assoc = candidates[0]
    second_bbox = candidates[1][2] if len(candidates) >= 2 else 0.0
    second_assoc = candidates[1][3] if len(candidates) >= 2 else 0.0

    # Decisión de rol por espacio respetando las condiciones de ambigüedad y margen.
    assigned_host_id: str | None = None
    is_straddling_top = False
    promoted_stationary_high_overlap = False

    if (
        not kinematics.is_moving
        and top_assoc >= config.min_parked_association_score
        and top_contact >= config.primary_contact_threshold
    ):
        if (top_assoc - second_assoc) >= config.host_dominance_margin or len(candidates) == 1:
            assigned_host_id = top_rel.space_id
        else:
            is_straddling_top = True
    elif (
        # M3: promoción controlada únicamente si la cinemática CONFIRMA vehículo estacionario
        # fuera de carril y con solapamiento exclusivo dominante (nunca `not is_moving`).
        kinematics.is_stationary
        and not in_lane
        and top_bbox >= config.stationary_high_overlap_bbox_threshold
        and top_contact >= config.stationary_high_overlap_contact_min
    ):
        if (
            len(candidates) == 1
            or (top_bbox - second_bbox) >= config.stationary_high_overlap_dominance_margin
            or (top_assoc - second_assoc) >= config.host_dominance_margin
        ):
            assigned_host_id = top_rel.space_id
            promoted_stationary_high_overlap = True

    results: list[tuple[str, VehicleSpaceEvidence]] = []
    det_y2 = projected.original_bbox[3]

    for rel, contact_ratio, bbox_ratio, assoc in candidates:
        sp_poly = space_px_polys.get(rel.space_id)
        if sp_poly is not None:
            _x1, sy1, _x2, sy2 = sp_poly.bounds
            sp_h = max(1.0, sy2 - sy1)
            in_front = det_y2 > sy2 + 0.12 * sp_h
        else:
            in_front = False

        note = ""
        if assigned_host_id is not None and rel.space_id == assigned_host_id:
            role = VehicleMatchRole.PARKED_CANDIDATE
            note = (
                "espacio anfitrión promovido (estacionario + alto solapamiento)"
                if promoted_stationary_high_overlap
                else "espacio anfitrión dominante"
            )
        elif assigned_host_id is not None and rel.space_id != assigned_host_id:
            role = VehicleMatchRole.EXTERNAL_OCCLUDER
            note = f"solapamiento secundario (anfitrión={assigned_host_id})"
        elif kinematics.is_moving and (in_lane or contact_ratio < config.primary_contact_threshold):
            role = VehicleMatchRole.PASSING_IN_LANE
            note = f"en movimiento (desp={kinematics.displacement_plane:.1f}, v={kinematics.speed_plane_per_sec:.1f}/s)"
        elif in_lane and not kinematics.is_stationary and contact_ratio < config.primary_contact_threshold:
            # Pertenecer al carril sin historia cinemática suficiente -> AMBIGUO (no regla absoluta).
            role = VehicleMatchRole.AMBIGUOUS_OVERLAP
            note = "en carril pero sin historia cinemática suficiente"
        elif is_straddling_top and (
            rel.space_id == top_rel.space_id
            or (top_assoc - assoc) < config.host_dominance_margin
        ):
            role = VehicleMatchRole.BOUNDARY_STRADDLING
            note = f"margen insuficiente entre espacios ({top_assoc - second_assoc:.2f} < {config.host_dominance_margin:.2f})"
        elif not kinematics.is_moving and contact_ratio >= config.boundary_contact_threshold:
            role = VehicleMatchRole.BOUNDARY_STRADDLING
            note = "contacto parcial sobre el límite"
        elif in_front and contact_ratio <= 0.15:
            role = VehicleMatchRole.EXTERNAL_OCCLUDER
            note = "oclusor externo en primer plano"
        else:
            role = VehicleMatchRole.AMBIGUOUS_OVERLAP
            note = "solapamiento geométrico sin evidencia concluyente"

        results.append(
            (
                rel.space_id,
                VehicleSpaceEvidence(
                    camera_id=projected.camera_id,
                    track_id=projected.track_id,
                    class_name=projected.class_name,
                    detection_confidence=projected.confidence,
                    track_state=track_state,
                    role=role,
                    point_inside=rel.point_inside,
                    contact_inside_ratio=contact_ratio,
                    bbox_overlap_ratio=bbox_ratio,
                    in_driving_lane=in_lane,
                    is_moving=kinematics.is_moving,
                    association_score=assoc,
                    notes=note,
                ),
            )
        )
    return results


def evaluate_camera_frame_observations(
    frame_input: CameraFrameInput,
    spaces: Sequence[ParkingSpace],
    space_px_polys: dict[str, Polygon],
    driving_lane_plane_polys: Sequence[Polygon],
    mapper: CoordinateMapper,
    phase4_evals: dict[tuple[str, str], CameraSpaceEvaluation],
    motion_tracker: TrackMotionTracker,
    local_to_global: dict[tuple[str, str], str],
    config: OccupancyConfig,
    prior_confirmed_statuses: Mapping[str, OccupancyStatus] | None = None,
) -> dict[str, CameraSpaceObservation]:
    """Genera observaciones instantáneas asimétricas para todos los espacios de una cámara."""
    cam_id = frame_input.camera_id
    discarded_global: list[str] = []

    eligible_vehicles: list[TrackedVehicle] = []
    state_by_tid: dict[int, TrackState] = {}
    for tv in frame_input.tracked_vehicles:
        if tv.class_id == 0:
            discarded_global.append(
                f"track #{tv.track_id} clase person (0) excluido de lógica vehicular"
            )
            continue
        if tv.confidence < config.min_detection_confidence:
            discarded_global.append(
                f"track #{tv.track_id} conf={tv.confidence:.2f} < {config.min_detection_confidence:.2f}"
            )
            continue
        if tv.track_state == TrackState.REMOVED:
            discarded_global.append(f"track #{tv.track_id} REMOVED")
            continue
        eligible_vehicles.append(tv)
        state_by_tid[tv.track_id] = tv.track_state

    batch = mapper.project_vehicles(eligible_vehicles)
    for u in batch.unprojectable:
        discarded_global.append(f"track #{u.track_id} no proyectable: {u.reason}")

    evidences_by_space: dict[str, list[VehicleSpaceEvidence]] = {sp.space_id: [] for sp in spaces}
    occluder_polys_by_space: dict[str, list[Polygon]] = {sp.space_id: [] for sp in spaces}
    ambiguous_polys_by_space: dict[str, list[Polygon]] = {sp.space_id: [] for sp in spaces}
    veh_boxes_by_space: dict[str, list[tuple[float, float, float, float]]] = {sp.space_id: [] for sp in spaces}

    # Vehículos no proyectables también se verifican como oclusores/ambigüedades en píxeles.
    for u in batch.unprojectable:
        u_box = box(*u.original_bbox)
        for sp in spaces:
            sp_poly = space_px_polys[sp.space_id]
            inter = sp_poly.intersection(u_box)
            if not inter.is_empty and (float(inter.area) / float(sp_poly.area)) >= config.min_bbox_overlap_for_interaction:
                ambiguous_polys_by_space[sp.space_id].append(inter)

    for pv in batch.projected:
        tv = next(v for v in eligible_vehicles if v.track_id == pv.track_id)
        anchor = pv.estimated_contact_centroid_plane or pv.plane_position
        kin, disc_reason = motion_tracker.update_and_snapshot(tv, anchor)
        if kin is None:
            if disc_reason:
                discarded_global.append(disc_reason)
            continue

        assignments = _evaluate_vehicle_role_assignments(
            projected=pv,
            track_state=state_by_tid[pv.track_id],
            kinematics=kin,
            spaces=spaces,
            space_px_polys=space_px_polys,
            driving_lane_plane_polys=driving_lane_plane_polys,
            mapper=mapper,
            config=config,
        )
        v_box = box(*pv.original_bbox)
        bx1, by1, bx2, by2 = pv.original_bbox
        bw, bh = bx2 - bx1, by2 - by1
        sr = config.external_occluder_box_shrink_ratio
        shrunk_occ_box = (
            box(bx1 + sr * bw, by1 + sr * bh, bx2 - sr * bw, by2)
            if sr > 0.0
            else v_box
        )
        for sp_id, ev in assignments:
            evidences_by_space[sp_id].append(ev)
            if ev.role in (VehicleMatchRole.PARKED_CANDIDATE, VehicleMatchRole.BOUNDARY_STRADDLING):
                veh_boxes_by_space[sp_id].append(pv.original_bbox)
            if ev.role == VehicleMatchRole.PASSING_IN_LANE:
                inter = space_px_polys[sp_id].intersection(v_box)
                if not inter.is_empty:
                    occluder_polys_by_space[sp_id].append(inter)
            elif ev.role == VehicleMatchRole.EXTERNAL_OCCLUDER:
                # M6: contrae laterales y borde superior para descartar esquinas vacías de BBox 2D
                # sin afectar vehículos en circulación ni oclusiones centrales reales.
                inter = space_px_polys[sp_id].intersection(shrunk_occ_box)
                if not inter.is_empty:
                    occluder_polys_by_space[sp_id].append(inter)
            elif ev.role == VehicleMatchRole.AMBIGUOUS_OVERLAP:
                inter = space_px_polys[sp_id].intersection(v_box)
                if not inter.is_empty:
                    ambiguous_polys_by_space[sp_id].append(inter)

    motion_tracker.prune_stale(cam_id, frame_input.timestamp)

    # Evaluación contextual de peatones (silueta ahusada, pies en el suelo, carril y duración).
    ped_inputs = (
        frame_input.tracked_pedestrians
        if frame_input.tracked_pedestrians
        else frame_input.raw_pedestrians
    )
    space_plane_polys: dict[str, Polygon] = {}
    if ped_inputs:
        for sp in spaces:
            try:
                sp_plane_polys[sp.space_id] = Polygon(sp.to_plane_polygon(mapper))
            except Exception:
                pass
    ped_summaries = evaluate_pedestrians_for_spaces(
        pedestrians=ped_inputs,
        spaces=spaces,
        space_px_polys=space_px_polys,
        space_plane_polys=space_plane_polys,
        lane_plane_polys=driving_lane_plane_polys,
        vehicle_boxes_by_space=veh_boxes_by_space,
        mapper=mapper,
        frame_resolution=mapper.calibration.reference_resolution,
        config=config,
    )

    observations: dict[str, CameraSpaceObservation] = {}
    for sp in spaces:
        global_id = local_to_global.get((cam_id, sp.space_id), f"{cam_id}:{sp.space_id}")
        p4_eval = phase4_evals.get((cam_id, sp.space_id))
        cam_score = p4_eval.overall_score if p4_eval is not None else 0.5
        q_level = p4_eval.quality_level if p4_eval is not None else ObservationQualityLevel.INSUFFICIENT_DATA
        static_vis = p4_eval.visibility.effective_visible_ratio_static if p4_eval is not None else 1.0

        sp_poly = space_px_polys[sp.space_id]
        sp_area = max(1.0, float(sp_poly.area))
        veh_occ_ratio = (
            _clamp01(float(unary_union(occluder_polys_by_space[sp.space_id]).area) / sp_area)
            if occluder_polys_by_space[sp.space_id]
            else 0.0
        )
        ped_sum = ped_summaries[sp.space_id]
        ped_occ_ratio = ped_sum.effective_occluded_ratio
        dyn_occ_ratio = _clamp01(veh_occ_ratio + ped_occ_ratio * (1.0 - veh_occ_ratio))
        amb_ratio = (
            _clamp01(float(unary_union(ambiguous_polys_by_space[sp.space_id]).area) / sp_area)
            if ambiguous_polys_by_space[sp.space_id]
            else 0.0
        )
        instant_eff_vis = _clamp01(static_vis - dyn_occ_ratio)

        evs = tuple(evidences_by_space[sp.space_id])
        parked = [e for e in evs if e.role == VehicleMatchRole.PARKED_CANDIDATE]
        straddling = [e for e in evs if e.role == VehicleMatchRole.BOUNDARY_STRADDLING]
        prior_status = (
            prior_confirmed_statuses.get(sp.space_id)
            if prior_confirmed_statuses is not None
            else None
        )
        ped_shields_veh = bool(
            (prior_status == OccupancyStatus.OCCUPIED or parked or straddling)
            and ped_sum.union_silhouette_ratio >= config.pedestrian_vehicle_shield_min_silhouette
        )

        local_discarded = list(discarded_global)
        if not sp.enabled or q_level == ObservationQualityLevel.NOT_OBSERVABLE:
            observations[sp.space_id] = CameraSpaceObservation(
                camera_id=cam_id,
                local_space_id=sp.space_id,
                global_space_id=global_id,
                frame_id=frame_input.frame_id,
                timestamp=frame_input.timestamp,
                camera_quality_score=cam_score,
                quality_level=q_level,
                static_visible_ratio=static_vis,
                dynamic_occluded_ratio=dyn_occ_ratio,
                instant_effective_visible_ratio=instant_eff_vis,
                occupied_evidence=0.0,
                free_evidence=0.0,
                instant_status=OccupancyStatus.UNKNOWN,
                vehicle_evidences=evs,
                discarded_reasons=tuple(local_discarded + ["espacio no observable o deshabilitado"]),
                positive_evidence_eligible=False,
                negative_evidence_eligible=False,
                vehicle_occluded_ratio=veh_occ_ratio,
                pedestrian_occluded_ratio=ped_occ_ratio,
                pedestrian_raw_bbox_overlap_ratio=ped_sum.raw_bbox_overlap_ratio,
                pedestrian_evidences=ped_sum.evidences,
                pedestrian_shields_vehicle=ped_shields_veh,
                unknown_reason_code=UnknownReasonCode.SPACE_NOT_OBSERVABLE,
            )
            continue

        # Asimetría positiva vs negativa (Condición #3).
        pos_eligible = True
        cam_pos_factor = 0.45 + 0.55 * max(0.25, cam_score)
        if parked:
            best_parked = max(e.association_score for e in parked)
            occ_ev = _clamp01(best_parked * cam_pos_factor)
        elif straddling:
            # Evidencia parcial acotada: nunca ocupa por sí sola sobre el límite ambiguo.
            best_strad = max(e.association_score for e in straddling)
            occ_ev = min(config.occupy_enter_threshold - 0.05, _clamp01(best_strad * 0.65 * cam_pos_factor))
        else:
            occ_ev = 0.0

        neg_eligible = (
            q_level not in (ObservationQualityLevel.NOT_OBSERVABLE, ObservationQualityLevel.INSUFFICIENT_DATA)
            and cam_score >= config.min_free_camera_score
            and instant_eff_vis >= config.min_effective_visibility_for_free
            and amb_ratio <= config.max_ambiguous_overlap_for_free
            and not parked
            and not straddling
            and not ped_shields_veh
        )
        reason_code = UnknownReasonCode.NONE
        if neg_eligible:
            free_ev = _clamp01(cam_score * (0.40 + 0.60 * instant_eff_vis))
        else:
            free_ev = 0.0
            if not parked and not straddling:
                if ped_shields_veh:
                    local_discarded.append(
                        f"peatón ocultando plaza previamente ocupada (silueta={ped_sum.union_silhouette_ratio:.2f}); se evita falso FREE"
                    )
                    reason_code = UnknownReasonCode.PEDESTRIAN_OCCLUSION
                elif instant_eff_vis < config.min_effective_visibility_for_free:
                    local_discarded.append(
                        f"visibilidad instantánea insuficiente para FREE ({instant_eff_vis:.2f} < {config.min_effective_visibility_for_free:.2f})"
                    )
                    if ped_occ_ratio > max(veh_occ_ratio, 0.15):
                        reason_code = UnknownReasonCode.PEDESTRIAN_OCCLUSION
                    elif veh_occ_ratio >= 0.15:
                        reason_code = UnknownReasonCode.VEHICLE_OCCLUSION
                    else:
                        reason_code = UnknownReasonCode.STATIC_OR_GEOMETRIC_OCCLUSION
                if cam_score < config.min_free_camera_score:
                    local_discarded.append(
                        f"calidad cámara insuficiente para FREE ({cam_score:.2f} < {config.min_free_camera_score:.2f})"
                    )
                    if reason_code == UnknownReasonCode.NONE:
                        reason_code = UnknownReasonCode.LOW_CAMERA_OR_VISIBILITY_QUALITY
                if amb_ratio > config.max_ambiguous_overlap_for_free:
                    local_discarded.append(
                        f"solapamiento ambiguo ({amb_ratio:.2f}) impide declarar FREE"
                    )
                    if reason_code == UnknownReasonCode.NONE:
                        reason_code = UnknownReasonCode.AMBIGUOUS_VEHICLE_OVERLAP

        if occ_ev >= config.occupy_enter_threshold:
            instant_status = OccupancyStatus.OCCUPIED
            reason_code = UnknownReasonCode.NONE
        elif neg_eligible and free_ev >= config.free_enter_threshold:
            instant_status = OccupancyStatus.FREE
            reason_code = UnknownReasonCode.NONE
        else:
            instant_status = OccupancyStatus.UNKNOWN
            if reason_code == UnknownReasonCode.NONE:
                if straddling:
                    reason_code = UnknownReasonCode.AMBIGUOUS_VEHICLE_OVERLAP
                else:
                    reason_code = UnknownReasonCode.LOW_CAMERA_OR_VISIBILITY_QUALITY

        observations[sp.space_id] = CameraSpaceObservation(
            camera_id=cam_id,
            local_space_id=sp.space_id,
            global_space_id=global_id,
            frame_id=frame_input.frame_id,
            timestamp=frame_input.timestamp,
            camera_quality_score=cam_score,
            quality_level=q_level,
            static_visible_ratio=static_vis,
            dynamic_occluded_ratio=dyn_occ_ratio,
            instant_effective_visible_ratio=instant_eff_vis,
            occupied_evidence=occ_ev,
            free_evidence=free_ev,
            instant_status=instant_status,
            vehicle_evidences=evs,
            discarded_reasons=tuple(local_discarded),
            positive_evidence_eligible=pos_eligible,
            negative_evidence_eligible=neg_eligible,
            vehicle_occluded_ratio=veh_occ_ratio,
            pedestrian_occluded_ratio=ped_occ_ratio,
            pedestrian_raw_bbox_overlap_ratio=ped_sum.raw_bbox_overlap_ratio,
            pedestrian_evidences=ped_sum.evidences,
            pedestrian_shields_vehicle=ped_shields_veh,
            unknown_reason_code=reason_code,
        )

    return observations


def fuse_camera_observations(
    global_space_id: str,
    observations: Sequence[CameraSpaceObservation],
    timestamp: float,
    frame_id: int,
    config: OccupancyConfig,
) -> FusedSpaceObservation:
    """Fusiona observaciones sincronizadas sin inflar artificialmente la confianza."""
    synced: list[CameraSpaceObservation] = []
    discarded: list[tuple[str, str]] = []

    for obs in observations:
        dt = abs(timestamp - obs.timestamp)
        if dt > config.max_sync_time_delta_seconds:
            discarded.append((obs.camera_id, f"fuera de sincronización (Δt={dt:.2f}s)"))
            continue
        synced.append(obs)

    if not synced:
        return FusedSpaceObservation(
            global_space_id=global_space_id,
            timestamp=timestamp,
            frame_id=frame_id,
            instant_status=OccupancyStatus.UNKNOWN,
            occupied_score=0.0,
            free_score=0.0,
            evidence_quality_score=0.0,
            has_contradiction=False,
            contradiction_details=(),
            contributing_cameras=(),
            discarded_cameras=tuple(discarded),
            vehicle_evidences=(),
            reasons=("sin observaciones sincronizadas",),
        )

    # Pesos normalizados (promedio ponderado, NUNCA suma aditiva).
    # Penaliza suavemente cámaras afectadas por peatones para que otra cámara limpia domine.
    occ_items: list[tuple[CameraSpaceObservation, float]] = []
    free_items: list[tuple[CameraSpaceObservation, float]] = []
    for obs in synced:
        ped_pen = 1.0 - 0.45 * obs.pedestrian_occluded_ratio
        if obs.positive_evidence_eligible and obs.occupied_evidence > 0.0:
            w_occ = max(0.20, obs.camera_quality_score) * (0.40 + 0.60 * obs.instant_effective_visible_ratio) * ped_pen
            occ_items.append((obs, w_occ))
        if obs.negative_evidence_eligible and obs.free_evidence > 0.0:
            w_free = obs.camera_quality_score * (0.30 + 0.70 * obs.instant_effective_visible_ratio) * ped_pen
            free_items.append((obs, w_free))

    fused_occ = (
        _clamp01(sum(w * o.occupied_evidence for o, w in occ_items) / sum(w for _, w in occ_items))
        if occ_items
        else 0.0
    )
    fused_free = (
        _clamp01(sum(w * o.free_evidence for o, w in free_items) / sum(w for _, w in free_items))
        if free_items
        else 0.0
    )

    occ_claims = [(o, w) for o, w in occ_items if o.occupied_evidence >= config.occupy_enter_threshold]
    free_claims = [(o, w) for o, w in free_items if o.free_evidence >= config.free_enter_threshold]

    has_contradiction = False
    contradiction_details: list[str] = []
    reasons: list[str] = []
    primary_camera_id: str | None = None
    unknown_reason = UnknownReasonCode.NONE

    if occ_claims and free_claims:
        best_occ_obs, best_occ_w = max(occ_claims, key=lambda it: it[1])
        best_free_obs, best_free_w = max(free_claims, key=lambda it: it[1])
        min_rel_w = config.reliable_camera_threshold * 0.60

        if best_occ_w >= min_rel_w and best_free_w >= min_rel_w:
            has_contradiction = True
            contradiction_details.append(
                f"{best_occ_obs.camera_id} reporta OCCUPIED (ev={best_occ_obs.occupied_evidence:.2f}, "
                f"vis={best_occ_obs.instant_effective_visible_ratio:.2f}) vs "
                f"{best_free_obs.camera_id} reporta FREE (ev={best_free_obs.free_evidence:.2f}, "
                f"vis={best_free_obs.instant_effective_visible_ratio:.2f})"
            )
            occ_strength = best_occ_w * fused_occ
            free_strength = best_free_w * fused_free
            if abs(occ_strength - free_strength) < config.contradiction_dominance_margin:
                instant_status = OccupancyStatus.UNKNOWN
                unknown_reason = UnknownReasonCode.CAMERA_CONTRADICTION
                reasons.append("contradicción entre cámaras fiables -> abstención UNKNOWN")
            elif occ_strength > free_strength:
                instant_status = OccupancyStatus.OCCUPIED
                primary_camera_id = best_occ_obs.camera_id
                reasons.append(f"contradicción resuelta a favor de {best_occ_obs.camera_id} (mayor fiabilidad)")
            else:
                instant_status = OccupancyStatus.FREE
                primary_camera_id = best_free_obs.camera_id
                reasons.append(f"contradicción resuelta a favor de {best_free_obs.camera_id} (mayor fiabilidad)")
        else:
            # Una cámara confiable domina sobre una cámara de baja calidad.
            if best_occ_w >= best_free_w:
                instant_status = OccupancyStatus.OCCUPIED
                primary_camera_id = best_occ_obs.camera_id
                reasons.append(f"cámara {best_occ_obs.camera_id} domina sobre evidencia débil de {best_free_obs.camera_id}")
            else:
                instant_status = OccupancyStatus.FREE
                primary_camera_id = best_free_obs.camera_id
                reasons.append(f"cámara {best_free_obs.camera_id} domina sobre evidencia débil de {best_occ_obs.camera_id}")
    elif fused_occ >= config.occupy_enter_threshold:
        instant_status = OccupancyStatus.OCCUPIED
        if occ_items:
            primary_camera_id = max(occ_items, key=lambda it: it[1])[0].camera_id
        reasons.append(f"evidencia de ocupación ({fused_occ:.2f})")
    elif free_claims and fused_free >= config.free_enter_threshold:
        instant_status = OccupancyStatus.FREE
        primary_camera_id = max(free_claims, key=lambda it: it[1])[0].camera_id
        reasons.append(f"espacio visible sin vehículos ({fused_free:.2f})")
    else:
        instant_status = OccupancyStatus.UNKNOWN
        best_obs = max(synced, key=lambda o: o.camera_quality_score)
        primary_camera_id = best_obs.camera_id
        unknown_reason = best_obs.unknown_reason_code
        if unknown_reason == UnknownReasonCode.NONE:
            unknown_reason = UnknownReasonCode.LOW_CAMERA_OR_VISIBILITY_QUALITY
        reasons.append("evidencia insuficiente para decidir")

    all_evs = tuple(ev for obs in synced for ev in obs.vehicle_evidences)
    all_ped_evs = tuple(pev for obs in synced for pev in obs.pedestrian_evidences)
    max_q = max(obs.camera_quality_score * (0.4 + 0.6 * obs.instant_effective_visible_ratio) for obs in synced)
    contributing = tuple(obs.camera_id for obs in synced)
    best_synced = max(synced, key=lambda o: o.instant_effective_visible_ratio)
    any_shields = (instant_status == OccupancyStatus.UNKNOWN) and any(
        o.pedestrian_shields_vehicle for o in synced
    )

    return FusedSpaceObservation(
        global_space_id=global_space_id,
        timestamp=timestamp,
        frame_id=frame_id,
        instant_status=instant_status,
        occupied_score=fused_occ,
        free_score=fused_free,
        evidence_quality_score=_clamp01(max_q),
        has_contradiction=has_contradiction,
        contradiction_details=tuple(contradiction_details),
        contributing_cameras=contributing,
        discarded_cameras=tuple(discarded),
        vehicle_evidences=all_evs,
        reasons=tuple(reasons),
        pedestrian_evidences=all_ped_evs,
        pedestrian_occluded_ratio=best_synced.pedestrian_occluded_ratio,
        vehicle_occluded_ratio=best_synced.vehicle_occluded_ratio,
        pedestrian_shields_vehicle=any_shields,
        primary_camera_id=primary_camera_id,
        unknown_reason_code=unknown_reason,
    )
