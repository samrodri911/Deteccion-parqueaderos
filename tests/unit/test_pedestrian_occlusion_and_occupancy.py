"""Pruebas unitarias y de integración para peatones, oclusiones contextuales y ocupación (P8).

Cubre los 17 escenarios obligatorios:
  1. Persona fuera de todos los espacios.
  2. Persona en un carril de circulación.
  3. Persona cerca de una plaza sin ocultarla.
  4. Persona cruzando una plaza.
  5. Persona ocultando parcialmente una plaza.
  6. Persona ocultando completamente una plaza.
  7. Persona junto a un vehículo.
  8. Persona superpuesta con un vehículo (y supresión de falso fantasma vehicular en detector).
  9. Vehículo estacionado con personas alrededor.
 10. Persona detenida delante de un espacio ocultándolo más allá de la retención.
 11. Persona que desaparece de la escena.
 12. Varias personas agrupadas alrededor/sobre una plaza.
 13. Oclusión fuerte por persona en Cámara A + evidencia limpia en Cámara B.
 14. Vehículo que entra mientras hay peatones.
 15. Vehículo que sale mientras hay peatones.
 16. Pérdida temporal del detector vehicular con peatón tapando al vehículo estacionado.
 17. Desconexión / pérdida de sincronización y reconexión de cámara.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.calibration.calibration_models import (
    CalibrationStatus,
    CameraCalibration,
    ReferencePlaneSpec,
)
from app.common.enums import ColorSpace, SourceType
from app.common.exceptions import ConfigurationError, TrackingError
from app.common.models.frame import FrameTiming, ProcessedFrame
from app.detection.detection_models import (
    DetectorConfig,
    PedestrianDetection,
    VehicleDetection,
)
from app.detection.yolo_detector import YOLODetector
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.parking_space import GroundZone, ParkingSpace, SpaceOrigin, ZoneType
from app.occupancy.occupancy_engine import OccupancyEngine
from app.occupancy.occupancy_models import (
    CameraFrameInput,
    OccupancyConfig,
    OccupancyStatus,
    UnknownReasonCode,
)
from app.tracking.bytetrack_tracker import ByteTrackTracker
from app.tracking.tracking_models import TrackState, TrackedPedestrian, TrackedVehicle
from app.visibility.visibility_models import (
    CameraSpaceEvaluation,
    CorrespondenceType,
    ImageQualityMetrics,
    ObservationQualityLevel,
    OcclusionMetrics,
    PerspectiveMetrics,
    PhysicalSpaceMapping,
    SpaceCameraRef,
    TemporalQualityMetrics,
    VisibilityMetrics,
)

RES = (1000, 1000)


def _identity_cal(cam_id: str) -> CameraCalibration:
    return CameraCalibration(
        camera_id=cam_id,
        reference_resolution=RES,
        image_points_normalized=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
        plane_points=((0.0, 0.0), (1000.0, 0.0), (1000.0, 1000.0), (0.0, 1000.0)),
        plane_spec=ReferencePlaneSpec(output_width=1000, output_height=1000),
        homography_matrix=np.eye(3, dtype=np.float64),
        inverse_homography_matrix=np.eye(3, dtype=np.float64),
        status=CalibrationStatus.VALID,
    )


def _make_space(cam_id: str, sid: str, box_norm: tuple[float, float, float, float]) -> ParkingSpace:
    x1, y1, x2, y2 = box_norm
    return ParkingSpace(
        space_id=sid,
        camera_id=cam_id,
        polygon_normalized=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        reference_resolution=RES,
        origin=SpaceOrigin.OBSERVED,
    )


def _make_eval(cam_id: str, sid: str, score: float = 0.88, gid: str | None = None) -> CameraSpaceEvaluation:
    return CameraSpaceEvaluation(
        camera_id=cam_id,
        local_space_id=sid,
        global_space_id=gid or f"{cam_id}:{sid}",
        source_name="test",
        frame_indices=(0,),
        camera_general_quality=None,
        visibility=VisibilityMetrics(1.0, False, 0.0, 1.0, 1.0, True, 0.0, SpaceOrigin.OBSERVED, True),
        occlusion=OcclusionMetrics(0.0, (), 0.0, 0.0, 0.0, 0.0, 0.0, 1),
        perspective=PerspectiveMetrics(10000.0, 100.0, 1.0, 0.5),
        image_quality=ImageQualityMetrics(120.0, 120.0, 40.0, 0.0, 0.0, 2.0),
        temporal=TemporalQualityMetrics(1, (0,), 0.0, 0.0, 0.0, 0.9),
        visibility_score=score,
        occlusion_score=score,
        perspective_score=score,
        image_quality_score=score,
        temporal_stability_score=score,
        overall_score=score,
        quality_level=ObservationQualityLevel.EXCELLENT if score >= 0.80 else ObservationQualityLevel.GOOD,
    )


def _veh(
    cam_id: str,
    tid: int,
    bbox: tuple[float, float, float, float],
    ts: float,
    fid: int,
    state: TrackState = TrackState.ACTIVE,
    conf: float = 0.90,
) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=tid,
        camera_id=cam_id,
        class_id=2,
        class_name="car",
        confidence=conf,
        bbox=bbox,
        frame_id=fid,
        timestamp=ts,
        frame_resolution=RES,
        track_state=state,
    )


def _ped(
    cam_id: str,
    tid: int,
    bbox: tuple[float, float, float, float],
    ts: float,
    fid: int,
    *,
    dwell: float = 0.0,
    stationary: bool = False,
    conf: float = 0.85,
) -> TrackedPedestrian:
    return TrackedPedestrian(
        track_id=tid,
        camera_id=cam_id,
        confidence=conf,
        bbox=bbox,
        frame_id=fid,
        timestamp=ts,
        frame_resolution=RES,
        track_state=TrackState.ACTIVE,
        first_seen_timestamp=max(0.0, ts - dwell),
        dwell_seconds=dwell,
        displacement_px=0.0 if stationary else 40.0,
        speed_px_per_sec=0.0 if stationary else 20.0,
        is_stationary=stationary,
    )


def _build_single_cam_engine(
    cam_id: str = "cam_a",
    with_lane: bool = True,
    cfg: OccupancyConfig | None = None,
) -> tuple[OccupancyEngine, str]:
    sp = _make_space(cam_id, "S1", (0.20, 0.30, 0.40, 0.50))  # px: x=[200,400], y=[300,500]
    zones = (
        [
            GroundZone(
                zone_id="lane_1",
                camera_id=cam_id,
                zone_type=ZoneType.DRIVING_LANE,
                polygon_normalized=((0.0, 0.52), (1.0, 0.52), (1.0, 0.85), (0.0, 0.85)),
                reference_resolution=RES,
            )
        ]
        if with_lane
        else []
    )
    geom = CameraGeometryConfig(cam_id, RES, _identity_cal(cam_id), [sp], zones)
    p4 = {(cam_id, "S1"): _make_eval(cam_id, "S1")}
    return OccupancyEngine(cfg or OccupancyConfig(), [geom], p4), f"{cam_id}:S1"


def _warmup_free(engine: OccupancyEngine, cam_id: str, gid: str) -> None:
    for i in range(6):
        ts = i * 0.4
        st = engine.process_timestep({cam_id: CameraFrameInput(cam_id, i, ts)}, ts, i)[gid]
    assert st.status == OccupancyStatus.FREE


def _warmup_occupied(engine: OccupancyEngine, cam_id: str, gid: str, start_i: int = 0) -> None:
    for i in range(start_i, start_i + 6):
        ts = i * 0.4
        st = engine.process_timestep(
            {cam_id: CameraFrameInput(cam_id, i, ts, tracked_vehicles=(_veh(cam_id, 1, (215, 315, 385, 485), ts, i),))},
            ts,
            i,
        )[gid]
    assert st.status == OccupancyStatus.OCCUPIED


def test_detector_rejects_person_in_vehicle_allowed_classes() -> None:
    with pytest.raises(ConfigurationError):
        DetectorConfig(allowed_classes=(0, 2, 3, 5, 7))


def test_vehicle_tracker_rejects_person_detection() -> None:
    tracker = ByteTrackTracker()
    bad_det = VehicleDetection("cam_a", 0, 0.0, 0, "person", 0.9, (10, 10, 50, 100), RES)
    with pytest.raises(TrackingError):
        tracker.update([bad_det], 0, 0.0, RES, "cam_a")


def test_scenario_01_02_03_outside_lane_and_near_pedestrian_keep_free() -> None:
    engine, gid = _build_single_cam_engine()
    _warmup_free(engine, "cam_a", gid)

    # 1: fuera de todos los espacios
    st = engine.process_timestep(
        {"cam_a": CameraFrameInput("cam_a", 10, 4.0, tracked_pedestrians=(_ped("cam_a", 1, (700, 400, 740, 520), 4.0, 10),))},
        4.0, 10,
    )[gid]
    assert st.status == OccupancyStatus.FREE
    assert st.diagnostic is not None and st.diagnostic.pedestrian_occluded_ratio == 0.0

    # 2: en carril de circulación (pies y=600)
    st = engine.process_timestep(
        {"cam_a": CameraFrameInput("cam_a", 11, 4.4, tracked_pedestrians=(_ped("cam_a", 2, (260, 470, 320, 600), 4.4, 11),))},
        4.4, 11,
    )[gid]
    assert st.status == OccupancyStatus.FREE
    assert st.diagnostic is not None and st.diagnostic.pedestrian_occluded_ratio == 0.0

    # 3: cerca sin ocultar (esquina superior toca ligeramente el polígono)
    st = engine.process_timestep(
        {"cam_a": CameraFrameInput("cam_a", 12, 4.8, tracked_pedestrians=(_ped("cam_a", 3, (385, 470, 445, 580), 4.8, 12),))},
        4.8, 12,
    )[gid]
    assert st.status == OccupancyStatus.FREE
    assert st.diagnostic is not None and st.diagnostic.pedestrian_occluded_ratio == 0.0


def test_scenario_04_05_crossing_and_partial_occlusion_never_occupy_or_unknown() -> None:
    engine, gid = _build_single_cam_engine()
    _warmup_free(engine, "cam_a", gid)

    # 4 & 5: persona cruzando parcialmente la plaza (silueta < 25 % del cajón)
    for k in range(3):
        ts = 4.0 + k * 0.4
        st = engine.process_timestep(
            {"cam_a": CameraFrameInput("cam_a", 10 + k, ts, tracked_pedestrians=(_ped("cam_a", 4, (270, 330, 330, 470), ts, 10 + k, dwell=0.4 * k, stationary=False),))},
            ts, 10 + k,
        )[gid]
        assert st.status == OccupancyStatus.FREE
        assert st.contributing_vehicles == ()


def test_scenario_06_10_11_full_occlusion_transitions_unknown_and_recovers() -> None:
    cfg = OccupancyConfig(max_hold_without_evidence_seconds=1.5, max_pedestrian_occupied_hold_seconds=1.5)
    engine, gid = _build_single_cam_engine(cfg=cfg)
    # 6: persona/grupo muy cercano tapando prácticamente toda la plaza desde el inicio
    big_ped = _ped("cam_a", 5, (195, 290, 405, 520), 0.0, 0, dwell=4.0, stationary=True)
    st = engine.process_timestep(
        {"cam_a": CameraFrameInput("cam_a", 0, 0.0, tracked_pedestrians=(big_ped,))},
        0.0, 0,
    )[gid]
    assert st.status == OccupancyStatus.UNKNOWN
    assert st.unknown_reason_code == UnknownReasonCode.PEDESTRIAN_OCCLUSION

    # 11: al desaparecer el peatón, el espacio vuelve a evaluarse y se confirma FREE
    for i in range(1, 7):
        ts = i * 0.4
        st = engine.process_timestep({"cam_a": CameraFrameInput("cam_a", i, ts)}, ts, i)[gid]
    assert st.status == OccupancyStatus.FREE

    # 10: persona detenida ocultando completamente el cajón por más de la ventana de retención
    for i in range(7, 16):
        ts = i * 0.4
        p = _ped("cam_a", 6, (190, 290, 410, 520), ts, i, dwell=5.0, stationary=True)
        st = engine.process_timestep({"cam_a": CameraFrameInput("cam_a", i, ts, tracked_pedestrians=(p,))}, ts, i)[gid]
    assert st.status == OccupancyStatus.UNKNOWN
    assert st.unknown_reason_code == UnknownReasonCode.PEDESTRIAN_OCCLUSION


def test_scenario_07_08_09_12_vehicle_with_people_and_ghost_suppression() -> None:
    # 8a: supresión de fantasma vehicular vertical sobre peatón en YOLODetector (single-pass)
    class _FakeTensor:
        def __init__(self, d): self._a = np.asarray(d, dtype=np.float32)
        def cpu(self): return self
        def numpy(self): return self._a
    class _Boxes:
        def __init__(self, b, c, k): self.xyxy, self.conf, self.cls, self._n = _FakeTensor(b), _FakeTensor(c), _FakeTensor(k), len(c)
        def __len__(self): return self._n
    mock = MagicMock()
    mock.model = SimpleNamespace(end2end=False)
    mock.names = {0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    mock.predict.return_value = [SimpleNamespace(boxes=_Boxes(
        [[100, 100, 145, 220], [102, 104, 143, 218]],  # person + phantom vertical motorcycle
        [0.88, 0.25],
        [0, 3],
    ))]
    det = YOLODetector(DetectorConfig(device="cpu", detect_pedestrians=True, confidence_threshold=0.10), _model=mock)
    pf = ProcessedFrame("cam_a", "t", SourceType.VIDEO_FILE, 0, 0.0, np.zeros((300, 300, 3), np.uint8), np.zeros((300, 300, 3), np.uint8), (300, 300), (300, 300), ColorSpace.BGR, FrameTiming(1.0, 1.0))
    batch = det.detect_scene(pf)
    assert len(batch.pedestrians) == 1
    assert len(batch.vehicles) == 0  # fantasma suprimido
    assert mock.predict.call_count == 1  # UNA sola inferencia YOLO

    # 7, 9 y 12: vehículo estacionado rodeado de varias personas -> OCCUPIED con solo track vehicular
    engine, gid = _build_single_cam_engine()
    _warmup_occupied(engine, "cam_a", gid)
    group = (
        _ped("cam_a", 10, (190, 330, 240, 460), 3.0, 10, dwell=2.0),
        _ped("cam_a", 11, (220, 320, 280, 470), 3.0, 10, dwell=2.0),
        _ped("cam_a", 12, (340, 330, 395, 480), 3.0, 10, dwell=2.0),
    )
    st = engine.process_timestep(
        {"cam_a": CameraFrameInput("cam_a", 10, 3.0, tracked_vehicles=(_veh("cam_a", 1, (215, 315, 385, 485), 3.0, 10),), tracked_pedestrians=group)},
        3.0, 10,
    )[gid]
    assert st.status == OccupancyStatus.OCCUPIED
    assert st.contributing_vehicles == (("cam_a", 1),)
    assert st.diagnostic is not None and st.diagnostic.pedestrian_count >= 2


def test_scenario_13_multicam_clean_camera_resolves_pedestrian_occlusion() -> None:
    sp_a = _make_space("cam_a", "A1", (0.20, 0.30, 0.40, 0.50))
    sp_b = _make_space("cam_b", "B1", (0.20, 0.30, 0.40, 0.50))
    g_a = CameraGeometryConfig("cam_a", RES, _identity_cal("cam_a"), [sp_a], [])
    g_b = CameraGeometryConfig("cam_b", RES, _identity_cal("cam_b"), [sp_b], [])
    mapping = PhysicalSpaceMapping(
        global_space_id="LOT_01",
        camera_refs=(SpaceCameraRef("cam_a", "A1"), SpaceCameraRef("cam_b", "B1")),
        correspondence_type=CorrespondenceType.EXPLICIT_SHARED,
    )
    p4 = {
        ("cam_a", "A1"): _make_eval("cam_a", "A1", score=0.88, gid="LOT_01"),
        ("cam_b", "B1"): _make_eval("cam_b", "B1", score=0.88, gid="LOT_01"),
    }
    engine = OccupancyEngine(OccupancyConfig(), [g_a, g_b], p4, mappings=[mapping])

    # Cámara A completamente tapada por un peatón cercano; Cámara B limpia y libre.
    for i in range(6):
        ts = i * 0.4
        big_p = _ped("cam_a", 9, (190, 290, 410, 520), ts, i, dwell=5.0, stationary=True)
        st = engine.process_timestep(
            {
                "cam_a": CameraFrameInput("cam_a", i, ts, tracked_pedestrians=(big_p,)),
                "cam_b": CameraFrameInput("cam_b", i, ts),
            },
            ts,
            i,
        )["LOT_01"]
    assert st.status == OccupancyStatus.FREE
    assert st.diagnostic is not None and st.diagnostic.primary_camera_id == "cam_b"


def test_scenario_14_15_vehicle_enter_and_exit_with_pedestrians_present() -> None:
    engine, gid = _build_single_cam_engine()
    _warmup_free(engine, "cam_a", gid)

    # 14: entra vehículo mientras peatón camina en carril
    lane_ped = lambda t, fid: _ped("cam_a", 20, (260, 480, 320, 610), t, fid)
    for i in range(6, 12):
        ts = i * 0.4
        st = engine.process_timestep(
            {"cam_a": CameraFrameInput("cam_a", i, ts, tracked_vehicles=(_veh("cam_a", 7, (215, 315, 385, 485), ts, i),), tracked_pedestrians=(lane_ped(ts, i),))},
            ts, i,
        )[gid]
    assert st.status == OccupancyStatus.OCCUPIED

    # 15: sale vehículo con peatón aún en carril -> pasa a FREE
    for i in range(12, 22):
        ts = i * 0.4
        st = engine.process_timestep(
            {"cam_a": CameraFrameInput("cam_a", i, ts, tracked_pedestrians=(lane_ped(ts, i),))},
            ts, i,
        )[gid]
    assert st.status == OccupancyStatus.FREE


def test_scenario_16_17_shielded_occupied_hold_and_camera_reconnect() -> None:
    cfg = OccupancyConfig(max_hold_without_evidence_seconds=2.0, max_pedestrian_occupied_hold_seconds=6.0)
    engine, gid = _build_single_cam_engine(cfg=cfg)
    _warmup_occupied(engine, "cam_a", gid)

    # 16: pérdida temporal del detector vehicular mientras un peatón tapa la plaza ocupada
    # -> retiene OCCUPIED (NUNCA falso FREE), y si supera 6 s pasa a UNKNOWN
    for i in range(6, 14):
        ts = i * 0.4  # t=2.4..5.2 (<= 6.0 s desde t=2.0)
        p = _ped("cam_a", 30, (230, 300, 370, 500), ts, i, dwell=3.0, stationary=True)
        st = engine.process_timestep({"cam_a": CameraFrameInput("cam_a", i, ts, tracked_pedestrians=(p,))}, ts, i)[gid]
        assert st.status == OccupancyStatus.OCCUPIED

    # 17: desconexión (pérdida de sincronización) -> UNKNOWN, luego reconexión -> recupera FREE
    ts_stale = 20.0
    st_off = engine.process_timestep({}, ts_stale, 99)[gid]
    assert st_off.status == OccupancyStatus.UNKNOWN

    for i in range(6):
        ts = ts_stale + 0.5 + i * 0.4
        st_rec = engine.process_timestep({"cam_a": CameraFrameInput("cam_a", 100 + i, ts)}, ts, 100 + i)[gid]
    assert st_rec.status == OccupancyStatus.FREE
