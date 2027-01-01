"""Estabilizador temporal con histéresis basada en frames y segundos (Fase 5)."""

from dataclasses import dataclass
import logging
import math

from app.occupancy.occupancy_models import (
    FusedSpaceObservation,
    OccupancyConfig,
    OccupancyStatus,
    ParkingSpaceState,
    SpaceDiagnosticSnapshot,
    StateTransitionEvent,
    UnknownReasonCode,
    VehicleMatchRole,
)
from app.tracking.tracking_models import TrackState

logger = logging.getLogger(__name__)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class _SpaceTemporalMemory:
    confirmed_status: OccupancyStatus = OccupancyStatus.UNKNOWN
    ema_occ: float = 0.0
    ema_free: float = 0.0
    occ_streak_frames: int = 0
    occ_first_ts: float | None = None
    free_streak_frames: int = 0
    free_first_ts: float | None = None
    unknown_grace_count: int = 0
    pedestrian_pause_start_ts: float | None = None
    last_confirmed_non_unknown_status: OccupancyStatus | None = None
    last_timestamp: float | None = None
    last_reliable_timestamp: float | None = None
    last_state: ParkingSpaceState | None = None


class TemporalStabilizer:
    """Estabiliza decisiones combinando persistencia en frames y duración real en segundos."""

    def __init__(self, config: OccupancyConfig) -> None:
        self.config = config
        self._memory: dict[str, _SpaceTemporalMemory] = {}

    def update_space(
        self,
        fused: FusedSpaceObservation,
        local_space_ids: tuple[tuple[str, str], ...],
        instant_effective_visibility: float,
        discarded_observations: tuple[str, ...] = (),
    ) -> tuple[ParkingSpaceState, StateTransitionEvent | None]:
        """Actualiza el estado temporal de un espacio rechazando timestamps inconsistentes."""
        gid = fused.global_space_id
        mem = self._memory.setdefault(gid, _SpaceTemporalMemory())

        # Validación de timestamp (no finitos o regresivos).
        if not math.isfinite(fused.timestamp):
            logger.warning("[%s] Timestamp no finito recibido: %s", gid, fused.timestamp)
            if mem.last_state is not None:
                return (mem.last_state, None)
            state = ParkingSpaceState(
                space_id=gid,
                local_space_ids=local_space_ids,
                status=OccupancyStatus.UNKNOWN,
                confidence=0.0,
                timestamp=0.0,
                frame_id=fused.frame_id,
                contributing_cameras=fused.contributing_cameras,
                contributing_vehicles=(),
                reasons=("timestamp inválido",),
                discarded_observations=discarded_observations,
                evidence_quality_score=0.0,
                evidence_sufficient=False,
                has_contradiction=False,
                contradiction_details=(),
                instant_effective_visibility=instant_effective_visibility,
                last_reliable_timestamp=None,
            )
            mem.last_state = state
            return (state, None)

        if mem.last_timestamp is not None and fused.timestamp < mem.last_timestamp - 1e-6:
            logger.warning(
                "[%s] Timestamp regresivo ignorado (actual=%.3f < previo=%.3f).",
                gid,
                fused.timestamp,
                mem.last_timestamp,
            )
            assert mem.last_state is not None
            return (mem.last_state, None)

        first_obs = mem.last_timestamp is None
        dt = 0.0 if first_obs else max(0.0, fused.timestamp - mem.last_timestamp)
        alpha = 1.0 if first_obs else (1.0 - math.exp(-max(dt, 1.0 / 30.0) / self.config.ema_tau_seconds))
        mem.last_timestamp = fused.timestamp

        prev_status = mem.confirmed_status
        parked_evs = [e for e in fused.vehicle_evidences if e.role == VehicleMatchRole.PARKED_CANDIDATE]
        has_active_parked = any(e.track_state == TrackState.ACTIVE for e in parked_evs)
        contributing_vehicles = tuple(sorted({(e.camera_id, e.track_id) for e in parked_evs}))

        reasons = list(fused.reasons)
        evidence_sufficient = True

        if fused.instant_status == OccupancyStatus.OCCUPIED:
            mem.pedestrian_pause_start_ts = None
            if mem.occ_streak_frames == 0 and mem.ema_occ < 0.5 * fused.occupied_score:
                mem.ema_occ = max(mem.ema_occ, 0.5 * fused.occupied_score)
            else:
                mem.ema_occ = alpha * fused.occupied_score + (1.0 - alpha) * mem.ema_occ
            mem.ema_free = (1.0 - alpha) * mem.ema_free
            mem.unknown_grace_count = 0

            mem.free_streak_frames = 0
            mem.free_first_ts = None
            if mem.occ_streak_frames == 0:
                mem.occ_first_ts = fused.timestamp
            mem.occ_streak_frames += 1
            occ_duration = fused.timestamp - (
                mem.occ_first_ts if mem.occ_first_ts is not None else fused.timestamp
            )

            can_enter_occ = (
                mem.occ_streak_frames >= self.config.min_frames_to_occupy
                and (self.config.min_frames_to_occupy <= 1 or occ_duration >= self.config.min_seconds_to_occupy)
                and mem.ema_occ >= self.config.occupy_enter_threshold
            )
            if can_enter_occ and (mem.confirmed_status == OccupancyStatus.OCCUPIED or has_active_parked):
                mem.confirmed_status = OccupancyStatus.OCCUPIED
                mem.last_confirmed_non_unknown_status = OccupancyStatus.OCCUPIED
                mem.last_reliable_timestamp = fused.timestamp
                reasons.append(f"ocupación confirmada ({mem.occ_streak_frames}f, {occ_duration:.1f}s)")
            elif mem.confirmed_status == OccupancyStatus.OCCUPIED:
                mem.last_reliable_timestamp = fused.timestamp
            elif mem.confirmed_status != OccupancyStatus.OCCUPIED:
                evidence_sufficient = False
                if (
                    mem.confirmed_status == OccupancyStatus.FREE
                    and has_active_parked
                    and fused.occupied_score >= self.config.occupy_enter_threshold
                    and mem.occ_streak_frames >= 2
                ):
                    mem.confirmed_status = OccupancyStatus.UNKNOWN
                    reasons.append(
                        "evidencia OCCUPIED contradice FREE previo; invalidando a UNKNOWN"
                    )
                elif not has_active_parked:
                    reasons.append("solo tracks LOST; no se inicia nueva ocupación")
                else:
                    reasons.append(
                        f"acumulando evidencia OCCUPIED ({mem.occ_streak_frames}/{self.config.min_frames_to_occupy}f, {occ_duration:.1f}/{self.config.min_seconds_to_occupy:.1f}s)"
                    )

        elif fused.instant_status == OccupancyStatus.FREE:
            mem.pedestrian_pause_start_ts = None
            mem.ema_free = alpha * fused.free_score + (1.0 - alpha) * mem.ema_free
            mem.ema_occ = (1.0 - alpha) * mem.ema_occ
            mem.unknown_grace_count = 0

            mem.occ_streak_frames = 0
            mem.occ_first_ts = None
            if mem.free_streak_frames == 0:
                mem.free_first_ts = fused.timestamp
            mem.free_streak_frames += 1
            free_duration = fused.timestamp - (
                mem.free_first_ts if mem.free_first_ts is not None else fused.timestamp
            )

            can_enter_free = (
                mem.free_streak_frames >= self.config.min_frames_to_free
                and (self.config.min_frames_to_free <= 1 or free_duration >= self.config.min_seconds_to_free)
                and mem.ema_free >= self.config.free_enter_threshold
                and (mem.confirmed_status != OccupancyStatus.OCCUPIED or mem.ema_occ < self.config.occupy_keep_threshold)
            )
            if can_enter_free:
                mem.confirmed_status = OccupancyStatus.FREE
                mem.last_confirmed_non_unknown_status = OccupancyStatus.FREE
                mem.last_reliable_timestamp = fused.timestamp
                reasons.append(f"disponibilidad confirmada ({mem.free_streak_frames}f, {free_duration:.1f}s)")
            elif mem.confirmed_status == OccupancyStatus.FREE:
                mem.last_reliable_timestamp = fused.timestamp
            elif mem.confirmed_status != OccupancyStatus.FREE:
                evidence_sufficient = False
                reasons.append(
                    f"acumulando evidencia FREE ({mem.free_streak_frames}/{self.config.min_frames_to_free}f, {free_duration:.1f}/{self.config.min_seconds_to_free:.1f}s)"
                )

        else:
            # UNKNOWN: NO acumula evidencia FREE ni OCCUPIED.
            # Si es una oclusión peatonal transitoria sin contradicción, pausamos brevemente la racha FREE.
            is_transient_ped_pause = False
            if (
                fused.unknown_reason_code == UnknownReasonCode.PEDESTRIAN_OCCLUSION
                and not fused.has_contradiction
                and fused.occupied_score < 0.25
            ):
                if mem.pedestrian_pause_start_ts is None:
                    mem.pedestrian_pause_start_ts = fused.timestamp
                pause_elapsed = fused.timestamp - mem.pedestrian_pause_start_ts
                if pause_elapsed <= self.config.max_pedestrian_streak_pause_seconds:
                    is_transient_ped_pause = True
                    if mem.free_first_ts is not None and dt > 0.0:
                        mem.free_first_ts += dt
            else:
                mem.pedestrian_pause_start_ts = None

            if not is_transient_ped_pause:
                mem.unknown_grace_count += 1
                if fused.has_contradiction or mem.unknown_grace_count > self.config.max_unknown_streak_grace_frames:
                    mem.occ_streak_frames = 0
                    mem.occ_first_ts = None
                    mem.free_streak_frames = 0
                    mem.free_first_ts = None
            evidence_sufficient = False

            if fused.has_contradiction:
                mem.confirmed_status = OccupancyStatus.UNKNOWN
                reasons.append("estado UNKNOWN por contradicción entre cámaras fiables")
            elif mem.confirmed_status != OccupancyStatus.UNKNOWN and mem.last_reliable_timestamp is not None:
                elapsed = fused.timestamp - mem.last_reliable_timestamp
                hold_limit = self.config.max_hold_without_evidence_seconds
                if (
                    mem.confirmed_status == OccupancyStatus.OCCUPIED
                    and (
                        fused.pedestrian_shields_vehicle
                        or fused.unknown_reason_code == UnknownReasonCode.PEDESTRIAN_OCCLUSION
                    )
                ):
                    hold_limit = max(hold_limit, self.config.max_pedestrian_occupied_hold_seconds)
                if elapsed <= hold_limit:
                    reasons.append(
                        f"estado previo retenido ante evidencia insuficiente ({elapsed:.1f}/{hold_limit:.1f}s)"
                    )
                else:
                    mem.confirmed_status = OccupancyStatus.UNKNOWN
                    reasons.append(
                        f"expiró retención sin evidencia fiable ({elapsed:.1f}s > {hold_limit:.1f}s)"
                    )

        # Solidez de evidencia (no es probabilidad calibrada).
        if mem.confirmed_status == OccupancyStatus.OCCUPIED:
            base_conf = max(mem.ema_occ, fused.occupied_score if fused.instant_status == OccupancyStatus.OCCUPIED else mem.ema_occ)
        elif mem.confirmed_status == OccupancyStatus.FREE:
            base_conf = max(mem.ema_free, fused.free_score if fused.instant_status == OccupancyStatus.FREE else mem.ema_free)
        else:
            base_conf = 0.0

        if mem.confirmed_status != OccupancyStatus.UNKNOWN and not evidence_sufficient and mem.last_reliable_timestamp is not None:
            elapsed = max(0.0, fused.timestamp - mem.last_reliable_timestamp)
            hold = max(1e-6, self.config.max_hold_without_evidence_seconds)
            decay = max(0.30, 1.0 - 0.55 * min(1.0, elapsed / hold))
            confidence = _clamp01(base_conf * decay)
        else:
            confidence = _clamp01(base_conf)

        # Diagnóstico estructurado por espacio.
        if mem.confirmed_status != OccupancyStatus.UNKNOWN:
            out_reason_code = UnknownReasonCode.NONE
        elif fused.has_contradiction:
            out_reason_code = UnknownReasonCode.CAMERA_CONTRADICTION
        elif fused.unknown_reason_code != UnknownReasonCode.NONE:
            out_reason_code = fused.unknown_reason_code
        elif mem.last_reliable_timestamp is not None and (
            fused.timestamp - mem.last_reliable_timestamp > self.config.max_hold_without_evidence_seconds
        ):
            out_reason_code = UnknownReasonCode.HOLD_EXPIRED_WITHOUT_EVIDENCE
        else:
            out_reason_code = UnknownReasonCode.INSUFFICIENT_WARMUP_EVIDENCE

        ped_raw_max = max((p.raw_bbox_overlap_ratio for p in fused.pedestrian_evidences), default=0.0)
        temporal_summary = (
            f"occ_racha={mem.occ_streak_frames}f free_racha={mem.free_streak_frames}f "
            f"unk_gracia={mem.unknown_grace_count}f"
        )
        diag = SpaceDiagnosticSnapshot(
            status=mem.confirmed_status,
            unknown_reason_code=out_reason_code,
            has_vehicle_evidence=bool(parked_evs),
            vehicle_occluded_ratio=fused.vehicle_occluded_ratio,
            pedestrian_count=len(fused.pedestrian_evidences),
            pedestrian_raw_bbox_overlap_ratio=ped_raw_max,
            pedestrian_occluded_ratio=fused.pedestrian_occluded_ratio,
            primary_camera_id=fused.primary_camera_id,
            remaining_visible_ratio=instant_effective_visibility,
            temporal_summary=temporal_summary,
            last_valid_status=mem.last_confirmed_non_unknown_status,
            last_valid_timestamp=mem.last_reliable_timestamp,
        )

        state = ParkingSpaceState(
            space_id=gid,
            local_space_ids=local_space_ids,
            status=mem.confirmed_status,
            confidence=confidence,
            timestamp=fused.timestamp,
            frame_id=fused.frame_id,
            contributing_cameras=fused.contributing_cameras,
            contributing_vehicles=contributing_vehicles,
            reasons=tuple(reasons),
            discarded_observations=discarded_observations,
            evidence_quality_score=fused.evidence_quality_score,
            evidence_sufficient=evidence_sufficient,
            has_contradiction=fused.has_contradiction,
            contradiction_details=fused.contradiction_details,
            instant_effective_visibility=instant_effective_visibility,
            last_reliable_timestamp=mem.last_reliable_timestamp,
            unknown_reason_code=out_reason_code,
            diagnostic=diag,
        )
        mem.last_state = state

        transition: StateTransitionEvent | None = None
        if mem.confirmed_status != prev_status:
            transition = StateTransitionEvent(
                global_space_id=gid,
                previous_status=prev_status,
                new_status=mem.confirmed_status,
                timestamp=fused.timestamp,
                frame_id=fused.frame_id,
                confidence=confidence,
                reason="; ".join(reasons[:2]),
            )
        return (state, transition)
