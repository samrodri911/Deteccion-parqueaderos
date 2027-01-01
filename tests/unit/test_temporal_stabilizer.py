"""Pruebas unitarias deterministas para estabilización temporal e histéresis (Fase 5)."""

import math

from app.occupancy.occupancy_models import (
    FusedSpaceObservation,
    OccupancyConfig,
    OccupancyStatus,
    VehicleMatchRole,
    VehicleSpaceEvidence,
)
from app.occupancy.temporal_stabilizer import TemporalStabilizer
from app.tracking.tracking_models import TrackState


def _fused(
    status: OccupancyStatus,
    ts: float,
    fid: int,
    occ: float = 0.0,
    free: float = 0.0,
    track_state: TrackState = TrackState.ACTIVE,
    has_contradiction: bool = False,
) -> FusedSpaceObservation:
    evs = (
        (
            VehicleSpaceEvidence(
                "cam_1", 1, "car", 0.9, track_state,
                VehicleMatchRole.PARKED_CANDIDATE, True, 1.0, 0.8, False, False, 0.9,
            ),
        )
        if status == OccupancyStatus.OCCUPIED
        else ()
    )
    return FusedSpaceObservation(
        global_space_id="G1",
        timestamp=ts,
        frame_id=fid,
        instant_status=status,
        occupied_score=occ,
        free_score=free,
        evidence_quality_score=0.9,
        has_contradiction=has_contradiction,
        contradiction_details=("contradicción",) if has_contradiction else (),
        contributing_cameras=("cam_1",),
        discarded_cameras=(),
        vehicle_evidences=evs,
        reasons=(status.value,),
    )


def test_isolated_detection_does_not_occupy_and_persistent_confirms() -> None:
    cfg = OccupancyConfig(min_frames_to_occupy=3, min_seconds_to_occupy=0.6, min_frames_to_free=2, min_seconds_to_free=0.4)
    stab = TemporalStabilizer(cfg)
    locals_ref = (("cam_1", "S1"),)

    # Confirmar primero como FREE
    stab.update_space(_fused(OccupancyStatus.FREE, 0.0, 0, free=0.9), locals_ref, 1.0)
    st, _ = stab.update_space(_fused(OccupancyStatus.FREE, 0.5, 1, free=0.9), locals_ref, 1.0)
    assert st.status == OccupancyStatus.FREE

    # Detección aislada (1 frame) -> no debe cambiar a OCCUPIED
    st, _ = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 1.0, 2, occ=0.85), locals_ref, 1.0)
    assert st.status == OccupancyStatus.FREE

    # Persistente cumpliendo frames (3) y segundos (>= 0.6s) -> transiciona en t=1.6
    stab.update_space(_fused(OccupancyStatus.OCCUPIED, 1.2, 3, occ=0.85), locals_ref, 1.0)
    st, tr = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 1.6, 4, occ=0.88), locals_ref, 1.0)
    assert st.status == OccupancyStatus.OCCUPIED
    assert tr is not None and tr.new_status == OccupancyStatus.OCCUPIED


def test_unknown_holds_then_expires_and_never_accumulates_free() -> None:
    cfg = OccupancyConfig(
        min_frames_to_occupy=2, min_seconds_to_occupy=0.3,
        max_hold_without_evidence_seconds=2.0,
    )
    stab = TemporalStabilizer(cfg)
    locals_ref = (("cam_1", "S1"),)

    stab.update_space(_fused(OccupancyStatus.OCCUPIED, 0.0, 0, occ=0.9), locals_ref, 1.0)
    st, _ = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 0.4, 1, occ=0.9), locals_ref, 1.0)
    assert st.status == OccupancyStatus.OCCUPIED

    # Oclusión corta (1.0s <= 2.0s) -> retiene OCCUPIED con confianza atenuada
    st_hold, _ = stab.update_space(_fused(OccupancyStatus.UNKNOWN, 1.4, 2), locals_ref, 0.2)
    assert st_hold.status == OccupancyStatus.OCCUPIED
    assert st_hold.confidence < st.confidence

    # Oclusión prolongada (> 2.0s) -> pasa a UNKNOWN (NUNCA a FREE)
    st_exp, tr_exp = stab.update_space(_fused(OccupancyStatus.UNKNOWN, 3.0, 3), locals_ref, 0.2)
    assert st_exp.status == OccupancyStatus.UNKNOWN
    assert tr_exp is not None and tr_exp.new_status == OccupancyStatus.UNKNOWN

    # Múltiples UNKNOWN consecutivos nunca producen FREE
    for k in range(10):
        st_u, _ = stab.update_space(_fused(OccupancyStatus.UNKNOWN, 4.0 + k * 0.5, 4 + k), locals_ref, 0.1)
        assert st_u.status == OccupancyStatus.UNKNOWN


def test_lost_track_cannot_start_new_occupation() -> None:
    cfg = OccupancyConfig(min_frames_to_occupy=2, min_seconds_to_occupy=0.2)
    stab = TemporalStabilizer(cfg)
    locals_ref = (("cam_1", "S1"),)

    stab.update_space(_fused(OccupancyStatus.OCCUPIED, 0.0, 0, occ=0.9, track_state=TrackState.LOST), locals_ref, 1.0)
    st, _ = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 0.5, 1, occ=0.9, track_state=TrackState.LOST), locals_ref, 1.0)
    assert st.status == OccupancyStatus.UNKNOWN


def test_regressive_and_non_finite_timestamps_ignored_safely() -> None:
    cfg = OccupancyConfig(min_frames_to_free=1, min_seconds_to_free=0.0)
    stab = TemporalStabilizer(cfg)
    locals_ref = (("cam_1", "S1"),)

    st_ok, _ = stab.update_space(_fused(OccupancyStatus.FREE, 5.0, 10, free=0.9), locals_ref, 1.0)
    assert st_ok.status == OccupancyStatus.FREE

    st_back, tr_back = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 3.0, 11, occ=0.9), locals_ref, 1.0)
    assert st_back.status == OccupancyStatus.FREE
    assert tr_back is None

    st_nan, tr_nan = stab.update_space(_fused(OccupancyStatus.OCCUPIED, math.nan, 12, occ=0.9), locals_ref, 1.0)
    assert st_nan.status == OccupancyStatus.FREE
    assert tr_nan is None


def test_m1_opposite_evidence_invalidates_free_and_keeps_grace_streak() -> None:
    cfg = OccupancyConfig(
        min_frames_to_occupy=3,
        min_seconds_to_occupy=0.6,
        min_frames_to_free=2,
        min_seconds_to_free=0.4,
        max_unknown_streak_grace_frames=2,
    )
    stab = TemporalStabilizer(cfg)
    locals_ref = (("cam_1", "S1"),)

    stab.update_space(_fused(OccupancyStatus.FREE, 0.0, 0, free=0.9), locals_ref, 1.0)
    st_free, _ = stab.update_space(_fused(OccupancyStatus.FREE, 0.5, 1, free=0.9), locals_ref, 1.0)
    assert st_free.status == OccupancyStatus.FREE
    last_free_ts = st_free.last_reliable_timestamp

    # 1 frame OCCUPIED fuerte NO renueva last_reliable_timestamp de FREE
    st_o1, _ = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 1.0, 2, occ=0.90), locals_ref, 1.0)
    assert st_o1.last_reliable_timestamp == last_free_ts

    # 1 frame UNKNOWN breve NO reinicia la racha OCCUPIED (gracia = 2)
    stab.update_space(_fused(OccupancyStatus.UNKNOWN, 1.2, 3), locals_ref, 0.2)
    # 2.º frame OCCUPIED fuerte -> degrada FREE -> UNKNOWN mientras completa confirmación
    st_o2, _ = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 1.4, 4, occ=0.90), locals_ref, 1.0)
    assert st_o2.status == OccupancyStatus.UNKNOWN

    # 3.er frame OCCUPIED cumpliendo >=0.6s desde t=1.0 -> confirma OCCUPIED
    st_o3, tr_o3 = stab.update_space(_fused(OccupancyStatus.OCCUPIED, 1.7, 5, occ=0.90), locals_ref, 1.0)
    assert st_o3.status == OccupancyStatus.OCCUPIED
    assert tr_o3 is not None and tr_o3.new_status == OccupancyStatus.OCCUPIED
