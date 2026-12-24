"""Pruebas unitarias controladas para puntuación, fusión y selección multicámara (Fase 4)."""

import cv2
import numpy as np
import pytest

from app.calibration.calibration_models import (
    CalibrationStatus,
    CameraCalibration,
    ReferencePlaneSpec,
    default_destination_quad,
)
from app.calibration.camera_calibrator import calibrate_camera
from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    CameraSelectionService,
    MultiCameraEvaluator,
)
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.parking_space import GroundZone, ParkingSpace, ZoneType
from app.visibility.visibility_models import (
    CorrespondenceType,
    EvaluationConfig,
    ObservationQualityLevel,
    PhysicalSpaceMapping,
    SelectionConfidence,
    SpaceCameraRef,
)


def _textured_frame(brightness: int = 130, blur: bool = False, size: tuple[int, int] = (640, 360)) -> np.ndarray:
    w, h = size
    img = np.full((h, w, 3), brightness, dtype=np.uint8)
    for y in range(0, h, 16):
        for x in range(0, w, 16):
            delta = 40 if ((x // 16) + (y // 16)) % 2 == 0 else -40
            val = int(np.clip(brightness + delta, 0, 255))
            img[y : y + 16, x : x + 16] = val
    if blur:
        img = cv2.GaussianBlur(img, (15, 15), 5.0)
    return img


def _cal(cam_id: str, res: tuple[int, int] = (640, 360)) -> CameraCalibration:
    w, h = res
    return calibrate_camera(
        camera_id=cam_id,
        reference_resolution=res,
        image_points=[(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))],
        plane_points=default_destination_quad(w, h),
        plane_spec=ReferencePlaneSpec(w, h),
    )


def test_multicamera_selection_picks_best_camera_per_space() -> None:
    # Escenario controlado con 3 cámaras compartiendo 3 espacios físicos explícitos.
    res = (640, 360)
    clear_frames = [(i, _textured_frame(130)) for i in range(4)]

    # cam_1: excelente en P1, ocluida por poste en P2, muy borrosa en general? No:
    # usamos cam_1 con poste en P2, cam_2 con poste en P1, cam_3 borrosa en P1/P2 pero despejada en P3.
    sp_p1_c1 = ParkingSpace("A01", "cam_1", ((0.1, 0.2), (0.35, 0.2), (0.35, 0.6), (0.1, 0.6)), res)
    sp_p2_c1 = ParkingSpace("A02", "cam_1", ((0.4, 0.2), (0.65, 0.2), (0.65, 0.6), (0.4, 0.6)), res)
    obs_c1_p2 = GroundZone("POLE1", "cam_1", ZoneType.OBSTACLE, ((0.4, 0.2), (0.65, 0.2), (0.65, 0.58), (0.4, 0.58)), res)

    sp_p1_c2 = ParkingSpace("S1", "cam_2", ((0.1, 0.2), (0.35, 0.2), (0.35, 0.6), (0.1, 0.6)), res)
    obs_c2_p1 = GroundZone("WALL1", "cam_2", ZoneType.OBSTACLE, ((0.1, 0.2), (0.35, 0.2), (0.35, 0.58), (0.1, 0.58)), res)
    sp_p2_c2 = ParkingSpace("S2", "cam_2", ((0.4, 0.2), (0.65, 0.2), (0.65, 0.6), (0.4, 0.6)), res)

    sp_p1_c3 = ParkingSpace("X1", "cam_3", ((0.1, 0.2), (0.35, 0.2), (0.35, 0.6), (0.1, 0.6)), res)
    sp_p2_c3 = ParkingSpace("X2", "cam_3", ((0.4, 0.2), (0.65, 0.2), (0.65, 0.6), (0.4, 0.6)), res)

    mappings = [
        PhysicalSpaceMapping(
            global_space_id="PHYS_01",
            camera_refs=(
                SpaceCameraRef("cam_1", "A01"),
                SpaceCameraRef("cam_2", "S1"),
                SpaceCameraRef("cam_3", "X1"),
            ),
            correspondence_type=CorrespondenceType.EXPLICIT_SHARED,
        ),
        PhysicalSpaceMapping(
            global_space_id="PHYS_02",
            camera_refs=(
                SpaceCameraRef("cam_1", "A02"),
                SpaceCameraRef("cam_2", "S2"),
                SpaceCameraRef("cam_3", "X2"),
            ),
            correspondence_type=CorrespondenceType.EXPLICIT_SHARED,
        ),
    ]

    blurry_frames = [(i, _textured_frame(130, blur=True)) for i in range(4)]
    inputs = [
        CameraEvaluationInput(CameraGeometryConfig("cam_1", res, _cal("cam_1"), [sp_p1_c1, sp_p2_c1], [obs_c1_p2]), "c1", clear_frames),
        CameraEvaluationInput(CameraGeometryConfig("cam_2", res, _cal("cam_2"), [sp_p1_c2, sp_p2_c2], [obs_c2_p1]), "c2", clear_frames),
        CameraEvaluationInput(CameraGeometryConfig("cam_3", res, _cal("cam_3"), [sp_p1_c3, sp_p2_c3], []), "c3", blurry_frames),
    ]

    evaluator = MultiCameraEvaluator()
    selector = CameraSelectionService()
    grouped = evaluator.evaluate_all(inputs, mappings=mappings)
    selections = selector.select_all(grouped, mappings=mappings)

    assert selections["PHYS_01"].selected_camera_id == "cam_1"
    assert selections["PHYS_02"].selected_camera_id == "cam_2"
    assert selections["PHYS_01"].margin_over_second is not None and selections["PHYS_01"].margin_over_second > 0.0
    assert len(selections["PHYS_01"].alternatives) == 2


def test_same_local_id_without_explicit_mapping_is_not_merged() -> None:
    res = (640, 360)
    frames = [(0, _textured_frame())]
    sp1 = ParkingSpace("A01", "cam_a", ((0.2, 0.2), (0.4, 0.2), (0.4, 0.6), (0.2, 0.6)), res)
    sp2 = ParkingSpace("A01", "cam_b", ((0.2, 0.2), (0.4, 0.2), (0.4, 0.6), (0.2, 0.6)), res)
    inputs = [
        CameraEvaluationInput(CameraGeometryConfig("cam_a", res, _cal("cam_a"), [sp1]), "a", frames),
        CameraEvaluationInput(CameraGeometryConfig("cam_b", res, _cal("cam_b"), [sp2]), "b", frames),
    ]
    grouped = MultiCameraEvaluator().evaluate_all(inputs, mappings=None)
    assert "cam_a:A01" in grouped
    assert "cam_b:A01" in grouped
    assert len(grouped) == 2


def test_abstention_when_no_camera_meets_threshold() -> None:
    res = (640, 360)
    very_bad_frames = [(i, np.full((360, 640, 3), 2, dtype=np.uint8)) for i in range(3)]
    sp = ParkingSpace("S1", "cam_dark", ((0.1, 0.1), (0.15, 0.1), (0.15, 0.15), (0.1, 0.15)), res)
    obs = GroundZone("O1", "cam_dark", ZoneType.OBSTACLE, ((0.1, 0.1), (0.15, 0.1), (0.15, 0.145), (0.1, 0.145)), res)

    cfg = EvaluationConfig(min_selection_score=0.65)
    grouped = MultiCameraEvaluator(cfg).evaluate_all(
        [CameraEvaluationInput(CameraGeometryConfig("cam_dark", res, _cal("cam_dark"), [sp], [obs]), "dark", very_bad_frames)]
    )
    sel = CameraSelectionService(cfg).select_all(grouped)["cam_dark:S1"]
    assert sel.has_reliable_camera is False
    assert sel.selected_camera_id is None
    assert sel.selection_confidence == SelectionConfidence.NONE


def test_insufficient_data_and_missing_calibration() -> None:
    res = (640, 360)
    sp = ParkingSpace("S1", "cam_x", ((0.2, 0.2), (0.4, 0.2), (0.4, 0.6), (0.2, 0.6)), res)

    # Sin fotogramas -> INSUFFICIENT_DATA
    ev_empty = MultiCameraEvaluator().evaluate_camera(
        CameraEvaluationInput(CameraGeometryConfig("cam_x", res, _cal("cam_x"), [sp]), "x", [])
    )[0]
    assert ev_empty.quality_level == ObservationQualityLevel.INSUFFICIENT_DATA

    # Sin calibración válida con require_valid_calibration=True -> INSUFFICIENT_DATA
    frames = [(0, _textured_frame())]
    invalid_cal = CameraCalibration(
        "cam_x", res, (), (), ReferencePlaneSpec(640, 360), None, None, status=CalibrationStatus.INVALID
    )
    ev_strict = MultiCameraEvaluator(EvaluationConfig(require_valid_calibration=True)).evaluate_camera(
        CameraEvaluationInput(CameraGeometryConfig("cam_x", res, invalid_cal, [sp]), "x", frames)
    )[0]
    assert ev_strict.quality_level == ObservationQualityLevel.INSUFFICIENT_DATA

    # Con require_valid_calibration=False -> penalizada pero evaluable
    ev_soft = MultiCameraEvaluator(EvaluationConfig(require_valid_calibration=False)).evaluate_camera(
        CameraEvaluationInput(CameraGeometryConfig("cam_x", res, invalid_cal, [sp]), "x", frames)
    )[0]
    assert ev_soft.quality_level != ObservationQualityLevel.INSUFFICIENT_DATA
    assert ev_soft.visibility_score < 0.80


def test_temporal_stability_rewards_consistent_frames() -> None:
    res = (640, 360)
    sp = ParkingSpace("S1", "cam_t", ((0.2, 0.2), (0.5, 0.2), (0.5, 0.7), (0.2, 0.7)), res)
    stable_frames = [(i, _textured_frame(130)) for i in range(6)]
    flicker_frames = [(i, _textured_frame(20 if i % 2 == 0 else 235)) for i in range(6)]

    ev_stable = MultiCameraEvaluator().evaluate_camera(
        CameraEvaluationInput(CameraGeometryConfig("cam_t", res, _cal("cam_t"), [sp]), "s", stable_frames)
    )[0]
    ev_flicker = MultiCameraEvaluator().evaluate_camera(
        CameraEvaluationInput(CameraGeometryConfig("cam_t", res, _cal("cam_t"), [sp]), "f", flicker_frames)
    )[0]
    assert ev_stable.temporal_stability_score > ev_flicker.temporal_stability_score
    assert ev_stable.overall_score > ev_flicker.overall_score
