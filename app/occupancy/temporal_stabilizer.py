"""Estabilizador temporal con histéresis basada en frames y segundos (Fase 5)."""

from dataclasses import dataclass
import logging
import math

from app.occupancy.occupancy_models import (
    FusedSpaceObservation,
    OccupancyConfig,
    OccupancyStatus,
    ParkingSpaceState,
    StateTransitionEvent,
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
            mem.ema_occ = alpha * fused.occupied_score + (1.0 - alpha) * mem.ema_occ
            mem.ema_free = (1.0 - alpha) * mem.ema_free
            mem.last_reliable_timestamp = fused.timestamp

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
                reasons.append(f"ocupación confirmada ({mem.occ_streak_frames}f, {occ_duration:.1f}s)")
            elif mem.confirmed_status != OccupancyStatus.OCCUPIED:
                evidence_sufficient = False
                if not has_active_parked:
                    reasons.append("solo tracks LOST; no se inicia nueva ocupación")
                else:
                    reasons.append(
                        f"acumulando evidencia OCCUPIED ({mem.occ_streak_frames}/{self.config.min_frames_to_occupy}f, {occ_duration:.1f}/{self.config.min_seconds_to_occupy:.1f}s)"
                    )

        elif fused.instant_status == OccupancyStatus.FREE:
            mem.ema_free = alpha * fused.free_score + (1.0 - alpha) * mem.ema_free
            mem.ema_occ = (1.0 - alpha) * mem.ema_occ
            mem.last_reliable_timestamp = fused.timestamp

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
                reasons.append(f"disponibilidad confirmada ({mem.free_streak_frames}f, {free_duration:.1f}s)")
            elif mem.confirmed_status != OccupancyStatus.FREE:
                evidence_sufficient = False
                reasons.append(
                    f"acumulando evidencia FREE ({mem.free_streak_frames}/{self.config.min_frames_to_free}f, {free_duration:.1f}/{self.config.min_seconds_to_free:.1f}s)"
                )

        else:
            # UNKNOWN: NO acumula evidencia FREE ni OCCUPIED; reinicia rachas.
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
                if elapsed <= self.config.max_hold_without_evidence_seconds:
                    reasons.append(
                        f"estado previo retenido ante evidencia insuficiente ({elapsed:.1f}/{self.config.max_hold_without_evidence_seconds:.1f}s)"
                    )
                else:
                    mem.confirmed_status = OccupancyStatus.UNKNOWN
                    reasons.append(
                        f"expiró retención sin evidencia fiable ({elapsed:.1f}s > {self.config.max_hold_without_evidence_seconds:.1f}s)"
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
