"""Pruebas unitarias deterministas (escenarios sintéticos) para reglas de ocupación y fusión."""

import pytest

from app.calibration.calibration_models import ReferencePlaneSpec, default_destination_quad
from app.calibration.camera_calibrator import calibrate_camera
from app.calibration.coordinate_mapper import CoordinateMapper
from app.geometry.parking_space import GroundZone, ParkingSpace, SpaceOrigin, ZoneType
from app.occupancy.occupancy_models import (
    CameraFrameInput,
    OccupancyConfig,
    OccupancyStatus,
    VehicleMatchRole,
)
from app.occupancy.occupancy_rules import (
    TrackMotionTracker,
    evaluate_camera_frame_observations,
    fuse_camera_observations,
)
from app.tracking.tracking_models import TrackState, TrackedVehicle
from app.visibility.visibility_models import (
    CameraSpaceEvaluation,
    ImageQualityMetrics,
    ObservationQualityLevel,
    OcclusionMetrics,
    PerspectiveMetrics,
    TemporalQualityMetrics,
    VisibilityMetrics,
)
from shapely.geometry import Polygon


def _cal(cam_id: str = "cam_1", res: tuple[int, int] = (1000, 500)):
    w, h = res
    return calibrate_camera(
        camera_id=cam_id,
        reference_resolution=res,
        image_points=[(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))],
        plane_points=default_destination_quad(w, h),
        plane_spec=ReferencePlaneSpec(w, h),
    )


def _p4_eval(
    cam_id: str,
    space_id: str,
    score: float = 0.90,
    level: ObservationQualityLevel = ObservationQualityLevel.EXCELLENT,
    static_vis: float = 1.0,
) -> CameraSpaceEvaluation:
    return CameraSpaceEvaluation(
        camera_id=cam_id,
        local_space_id=space_id,
        global_space_id=f"{cam_id}:{space_id}",
        source_name="synthetic",
        frame_indices=(0,),
        camera_general_quality=None,
        visibility=VisibilityMetrics(1.0, False, 0.0, static_vis, static_vis, True, 0.0, SpaceOrigin.OBSERVED, True),
        occlusion=OcclusionMetrics(1.0 - static_vis, (), 0.0, 0.0, 0.0, 0.0, 0.0, 1),
        perspective=PerspectiveMetrics(15000.0, 100.0, 0.95, 0.5),
        image_quality=ImageQualityMetrics(150.0, 128.0, 35.0, 0.0, 0.0, 2.0),
        temporal=TemporalQualityMetrics(1, (0,), 0.0, 0.0, 0.0, 0.9),
        visibility_score=score,
        occlusion_score=score,
        perspective_score=score,
        image_quality_score=score,
        temporal_stability_score=score,
        overall_score=score,
        quality_level=level,
    )


def _setup_two_spaces_and_lane(cam_id: str = "cam_1"):
    res = (1000, 500)
    cal = _cal(cam_id, res)
    mapper = CoordinateMapper(cal)
    s1 = ParkingSpace("S1", cam_id, ((0.1, 0.2), (0.3, 0.2), (0.3, 0.5), (0.1, 0.5)), res)
    s2 = ParkingSpace("S2", cam_id, ((0.3, 0.2), (0.5, 0.2), (0.5, 0.5), (0.3, 0.5)), res)
    lane = GroundZone("LANE", cam_id, ZoneType.DRIVING_LANE, ((0.0, 0.52), (1.0, 0.52), (1.0, 0.85), (0.0, 0.85)), res)
    px_polys = {sp.space_id: Polygon(sp.to_pixel_polygon(res)) for sp in (s1, s2)}
    lane_polys = [Polygon(lane.to_plane_polygon(mapper))]
    return res, mapper, [s1, s2], px_polys, lane_polys


def test_parked_vehicle_and_visible_free_space() -> None:
    res, mapper, spaces, px_polys, lane_polys = _setup_two_spaces_and_lane()
    cfg = OccupancyConfig()
    mt = TrackMotionTracker(cfg)
    p4 = {("cam_1", "S1"): _p4_eval("cam_1", "S1"), ("cam_1", "S2"): _p4_eval("cam_1", "S2")}
    parked = TrackedVehicle(1, "cam_1", 2, "car", 0.92, (120.0, 110.0, 280.0, 240.0), 1, 0.0, res, TrackState.ACTIVE)

    obs = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 1, 0.0, (parked,)),
        spaces, px_polys, lane_polys, mapper, p4, mt, {}, cfg,
    )
    assert obs["S1"].instant_status == OccupancyStatus.OCCUPIED
    assert obs["S1"].vehicle_evidences[0].role == VehicleMatchRole.PARKED_CANDIDATE
    assert obs["S2"].instant_status == OccupancyStatus.FREE
    assert obs["S2"].negative_evidence_eligible is True


def test_passing_in_lane_distinguished_from_ambiguous_without_kinematics() -> None:
    res, mapper, spaces, px_polys, lane_polys = _setup_two_spaces_and_lane()
    cfg = OccupancyConfig()
    mt = TrackMotionTracker(cfg)
    p4 = {("cam_1", "S1"): _p4_eval("cam_1", "S1"), ("cam_1", "S2"): _p4_eval("cam_1", "S2")}

    # Frame 0: vehículo en carril pero SIN historia cinemática aún -> AMBIGUOUS_OVERLAP (no regla absoluta)
    v0 = TrackedVehicle(5, "cam_1", 2, "car", 0.90, (110.0, 180.0, 260.0, 310.0), 0, 0.0, res, TrackState.ACTIVE)
    obs0 = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (v0,)),
        spaces, px_polys, lane_polys, mapper, p4, mt, {}, cfg,
    )
    assert obs0["S1"].instant_status == OccupancyStatus.UNKNOWN
    assert obs0["S1"].vehicle_evidences[0].role == VehicleMatchRole.AMBIGUOUS_OVERLAP

    # Frame 1 (t=0.6s, desplazado +90px en X por el carril) -> PASSING_IN_LANE
    v1 = TrackedVehicle(5, "cam_1", 2, "car", 0.90, (200.0, 180.0, 350.0, 310.0), 18, 0.6, res, TrackState.ACTIVE)
    obs1 = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 18, 0.6, (v1,)),
        spaces, px_polys, lane_polys, mapper, p4, mt, {}, cfg,
    )
    assert obs1["S1"].instant_status != OccupancyStatus.OCCUPIED
    assert obs1["S1"].vehicle_evidences[0].role == VehicleMatchRole.PASSING_IN_LANE
    assert obs1["S1"].dynamic_occluded_ratio > 0.0


def test_boundary_straddling_does_not_duplicate_occupation() -> None:
    res, mapper, spaces, px_polys, lane_polys = _setup_two_spaces_and_lane()
    cfg = OccupancyConfig(host_dominance_margin=0.15)
    mt = TrackMotionTracker(cfg)
    p4 = {("cam_1", "S1"): _p4_eval("cam_1", "S1"), ("cam_1", "S2"): _p4_eval("cam_1", "S2")}
    # Centrado exactamente sobre la frontera x=300 entre S1 [100..300] y S2 [300..500]
    straddle = TrackedVehicle(3, "cam_1", 2, "car", 0.90, (220.0, 110.0, 380.0, 240.0), 0, 0.0, res, TrackState.ACTIVE)
    obs = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (straddle,)),
        spaces, px_polys, lane_polys, mapper, p4, mt, {}, cfg,
    )
    assert obs["S1"].instant_status != OccupancyStatus.OCCUPIED
    assert obs["S2"].instant_status != OccupancyStatus.OCCUPIED
    assert obs["S1"].vehicle_evidences[0].role == VehicleMatchRole.BOUNDARY_STRADDLING
    assert obs["S2"].vehicle_evidences[0].role == VehicleMatchRole.BOUNDARY_STRADDLING


def test_asymmetric_evidence_positive_allowed_low_quality_negative_blocked() -> None:
    res, mapper, spaces, px_polys, lane_polys = _setup_two_spaces_and_lane()
    cfg = OccupancyConfig(min_free_camera_score=0.60)
    mt = TrackMotionTracker(cfg)
    # Cámara de calidad moderada/baja (0.48 < 0.60)
    p4 = {
        ("cam_1", "S1"): _p4_eval("cam_1", "S1", score=0.48, level=ObservationQualityLevel.FAIR),
        ("cam_1", "S2"): _p4_eval("cam_1", "S2", score=0.48, level=ObservationQualityLevel.FAIR),
    }
    parked = TrackedVehicle(9, "cam_1", 2, "car", 0.93, (120.0, 110.0, 280.0, 240.0), 0, 0.0, res, TrackState.ACTIVE)
    obs = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (parked,)),
        spaces, px_polys, lane_polys, mapper, p4, mt, {}, cfg,
    )
    # Detección positiva geométricamente consistente SÍ aporta evidencia
    assert obs["S1"].positive_evidence_eligible is True
    assert obs["S1"].occupied_evidence > 0.5
    # Ausencia de detección en S2 con calidad baja NO declara FREE
    assert obs["S2"].negative_evidence_eligible is False
    assert obs["S2"].free_evidence == 0.0
    assert obs["S2"].instant_status == OccupancyStatus.UNKNOWN


def test_multicamera_fusion_consistent_contradictory_and_reliable_vs_weak() -> None:
    cfg = OccupancyConfig()
    res, mapper, spaces, px_polys, lane_polys = _setup_two_spaces_and_lane("cam_1")
    _, m2, s2, px2, l2 = _setup_two_spaces_and_lane("cam_2")

    p4_good_1 = {("cam_1", "S1"): _p4_eval("cam_1", "S1", score=0.92), ("cam_1", "S2"): _p4_eval("cam_1", "S2", score=0.92)}
    p4_good_2 = {("cam_2", "S1"): _p4_eval("cam_2", "S1", score=0.88), ("cam_2", "S2"): _p4_eval("cam_2", "S2", score=0.88)}
    p4_weak_2 = {("cam_2", "S1"): _p4_eval("cam_2", "S1", score=0.40, level=ObservationQualityLevel.POOR, static_vis=0.35),
                 ("cam_2", "S2"): _p4_eval("cam_2", "S2", score=0.40, level=ObservationQualityLevel.POOR, static_vis=0.35)}

    car1 = TrackedVehicle(1, "cam_1", 2, "car", 0.92, (120.0, 110.0, 280.0, 240.0), 0, 1.0, res, TrackState.ACTIVE)
    car2 = TrackedVehicle(1, "cam_2", 2, "car", 0.89, (120.0, 110.0, 280.0, 240.0), 0, 1.0, res, TrackState.ACTIVE)

    # 1. Dos cámaras consistentes -> normalizado en [0, 1], sin inflado aditivo
    o1 = evaluate_camera_frame_observations(CameraFrameInput("cam_1", 0, 1.0, (car1,)), spaces, px_polys, lane_polys, mapper, p4_good_1, TrackMotionTracker(cfg), {("cam_1", "S1"): "G1"}, cfg)["S1"]
    o2 = evaluate_camera_frame_observations(CameraFrameInput("cam_2", 0, 1.0, (car2,)), s2, px2, l2, m2, p4_good_2, TrackMotionTracker(cfg), {("cam_2", "S1"): "G1"}, cfg)["S1"]
    fused_ok = fuse_camera_observations("G1", [o1, o2], timestamp=1.0, frame_id=0, config=cfg)
    assert fused_ok.instant_status == OccupancyStatus.OCCUPIED
    assert fused_ok.has_contradiction is False
    assert 0.0 <= fused_ok.occupied_score <= 1.0
    assert fused_ok.occupied_score <= max(o1.occupied_evidence, o2.occupied_evidence) + 1e-6

    # 2. Dos cámaras fiables contradictorias -> UNKNOWN con explicación
    o2_free = evaluate_camera_frame_observations(CameraFrameInput("cam_2", 0, 1.0, ()), s2, px2, l2, m2, p4_good_2, TrackMotionTracker(cfg), {("cam_2", "S1"): "G1"}, cfg)["S1"]
    fused_contra = fuse_camera_observations("G1", [o1, o2_free], timestamp=1.0, frame_id=0, config=cfg)
    assert fused_contra.has_contradiction is True
    assert fused_contra.instant_status == OccupancyStatus.UNKNOWN
    assert len(fused_contra.contradiction_details) == 1

    # 3. Una cámara confiable y otra de mala calidad -> no invalida la confiable
    o2_weak = evaluate_camera_frame_observations(CameraFrameInput("cam_2", 0, 1.0, ()), s2, px2, l2, m2, p4_weak_2, TrackMotionTracker(cfg), {("cam_2", "S1"): "G1"}, cfg)["S1"]
    fused_asym = fuse_camera_observations("G1", [o1, o2_weak], timestamp=1.0, frame_id=0, config=cfg)
    assert fused_asym.instant_status == OccupancyStatus.OCCUPIED
    assert fused_asym.has_contradiction is False


def test_m3_stationary_high_overlap_requires_confirmed_stationary_and_outside_lane() -> None:
    cfg = OccupancyConfig(min_motion_eval_seconds=0.35, primary_contact_threshold=0.45)
    res, mapper, spaces, px_polys, lane_polys = _setup_two_spaces_and_lane("cam_1")
    p4 = {
        ("cam_1", "S1"): _p4_eval("cam_1", "S1"),
        ("cam_1", "S2"): _p4_eval("cam_1", "S2"),
    }

    # Auto cuya caja cubre casi todo S1 (100..300, 100..250) pero cuyo borde inferior
    # sobresale hacia y=266: con 5 puntos originales lower_band_left/right suman
    # 1.2/3.8 = 0.316 (en [0.30, 0.45)) y bbox_overlap=0.87.
    edge_car_t0 = TrackedVehicle(1, "cam_1", 2, "car", 0.90, (110.0, 105.0, 290.0, 266.0), 0, 0.0, res, TrackState.ACTIVE)
    edge_car_t1 = TrackedVehicle(1, "cam_1", 2, "car", 0.90, (110.0, 105.0, 290.0, 266.0), 5, 0.5, res, TrackState.ACTIVE)

    # 1. Cinemática insuficiente (solo t=0.0, ni is_moving ni is_stationary) -> NO promovido
    mt_short = TrackMotionTracker(cfg)
    obs_short = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (edge_car_t0,)),
        spaces, px_polys, lane_polys, mapper, p4, mt_short, {("cam_1", "S1"): "G1"}, cfg,
    )["S1"]
    assert all(e.role != VehicleMatchRole.PARKED_CANDIDATE for e in obs_short.vehicle_evidences)

    # 2. Confirmado estacionario (t=0.5s >= 0.35s) pero con centro inferior en DRIVING_LANE -> NO promovido
    mt_lane = TrackMotionTracker(cfg)
    evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (edge_car_t0,)),
        spaces, px_polys, lane_polys, mapper, p4, mt_lane, {("cam_1", "S1"): "G1"}, cfg,
    )
    obs_lane = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 5, 0.5, (edge_car_t1,)),
        spaces, px_polys, lane_polys, mapper, p4, mt_lane, {("cam_1", "S1"): "G1"}, cfg,
    )["S1"]
    assert all(e.role != VehicleMatchRole.PARKED_CANDIDATE for e in obs_lane.vehicle_evidences)

    # 3. Confirmado estacionario FUERA de carril (sin lane_polys) -> promovido a PARKED_CANDIDATE
    mt_ok = TrackMotionTracker(cfg)
    evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (edge_car_t0,)),
        spaces, px_polys, [], mapper, p4, mt_ok, {("cam_1", "S1"): "G1"}, cfg,
    )
    obs_ok = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 5, 0.5, (edge_car_t1,)),
        spaces, px_polys, [], mapper, p4, mt_ok, {("cam_1", "S1"): "G1"}, cfg,
    )["S1"]
    assert any(e.role == VehicleMatchRole.PARKED_CANDIDATE for e in obs_ok.vehicle_evidences)


def test_m6_shrunk_external_occluder_preserves_real_occlusion() -> None:
    res, mapper, spaces, px_polys, _ = _setup_two_spaces_and_lane("cam_1")
    p4 = {
        ("cam_1", "S1"): _p4_eval("cam_1", "S1"),
        ("cam_1", "S2"): _p4_eval("cam_1", "S2"),
    }
    # Auto estacionado en S1 cuya esquina derecha apenas roza S2 (borde vacío de BBox 2D).
    car_corner = TrackedVehicle(1, "cam_1", 2, "car", 0.90, (120.0, 120.0, 325.0, 240.0), 0, 0.0, res, TrackState.ACTIVE)
    cfg_shrink = OccupancyConfig(external_occluder_box_shrink_ratio=0.15)
    obs_s2 = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (car_corner,)),
        spaces, px_polys, [], mapper, p4, TrackMotionTracker(cfg_shrink), {("cam_1", "S1"): "G1", ("cam_1", "S2"): "G2"}, cfg_shrink,
    )["S2"]
    assert obs_s2.dynamic_occluded_ratio == 0.0
    assert obs_s2.instant_status == OccupancyStatus.FREE

    # Auto estacionado cubriendo realmente el centro de S2 -> oclusión sigue descontando visibilidad.
    car_big = TrackedVehicle(2, "cam_1", 2, "car", 0.90, (100.0, 100.0, 460.0, 245.0), 0, 0.0, res, TrackState.ACTIVE)
    obs_s2_real = evaluate_camera_frame_observations(
        CameraFrameInput("cam_1", 0, 0.0, (car_big,)),
        spaces, px_polys, [], mapper, p4, TrackMotionTracker(cfg_shrink), {("cam_1", "S1"): "G1", ("cam_1", "S2"): "G2"}, cfg_shrink,
    )["S2"]
    assert obs_s2_real.dynamic_occluded_ratio > 0.30
