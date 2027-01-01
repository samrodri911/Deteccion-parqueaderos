"""Pruebas unitarias del módulo externo de diagnóstico de precisión (Etapa 1)."""

from pathlib import Path

from app.diagnostics.geometry_auditor import audit_camera_geometry
from app.diagnostics.metrics_and_causes import (
    classify_discrepancy_causes,
    compute_classification_metrics,
    compute_decorrelated_metrics,
    summarize_causes,
)
from app.diagnostics.models import (
    DiagnosticCause,
    GeometryDiagnosticCategory,
    OccupancyImpactLevel,
)
from app.geometry.geometry_manager import load_camera_geometry


def test_confusion_matrix_and_no_unknown_inflation() -> None:
    pairs = [
        ("FREE", "FREE"),
        ("FREE", "UNKNOWN"),
        ("OCCUPIED", "FREE"),
        ("OCCUPIED", "OCCUPIED"),
        ("UNKNOWN", "UNKNOWN"),
    ]
    m = compute_classification_metrics(pairs)
    assert m["total_labeled"] == 5
    assert m["correct_3class"] == 3
    assert m["accuracy_3class"] == 0.6
    assert m["decided_ground_truth_count"] == 4
    assert m["decided_accuracy_penalizing_unknown"] == 0.5
    assert m["abstention_rate_on_decided"] == 0.25
    assert m["selective_accuracy_when_answered"] == round(2 / 3, 4)


def test_decorrelated_metrics_groups_episodes_and_spaces() -> None:
    evaluated = [
        {"camera_id": "c1", "space_id": "A1", "manual_status": "FREE", "diagnosis": {"match": True}},
        {"camera_id": "c1", "space_id": "A1", "manual_status": "FREE", "diagnosis": {"match": True}},
        {"camera_id": "c1", "space_id": "A2", "manual_status": "OCCUPIED", "diagnosis": {"match": False}},
        {"camera_id": "c2", "space_id": "B1", "manual_status": "OCCUPIED", "diagnosis": {"match": True}},
    ]
    cam_metrics = {
        "c1": {"accuracy_3class": 2 / 3, "decided_accuracy_penalizing_unknown": 2 / 3},
        "c2": {"accuracy_3class": 1.0, "decided_accuracy_penalizing_unknown": 1.0},
    }
    d = compute_decorrelated_metrics(evaluated, cam_metrics)
    assert d["unique_episodes_count"] == 3
    assert d["unique_physical_spaces_evaluated"] == 3
    assert d["episode_mean_accuracy"] == round(2 / 3, 4)
    assert d["macro_camera_accuracy_3class"] == round((2 / 3 + 1.0) / 2, 4)


def test_classify_stabilizer_free_hold_latency() -> None:
    space_trace = {
        "final_status": "FREE",
        "instant_status": "OCCUPIED",
        "occupied_evidence": 0.94,
        "free_evidence": 0.0,
        "stabilizer_memory": {"ema_occ": 0.52, "ema_free": 0.42, "occ_streak_frames": 4},
        "vehicle_evidences": [{"track_id": 23, "role": "parked_candidate", "contact_inside_ratio": 1.0, "bbox_overlap_ratio": 0.64}],
        "untracked_prod_hits": [],
        "low_conf_only_hits": [],
        "p4_pixel_area": 17000.0,
        "p4_quality_level": "excellent",
        "dynamic_occluded_ratio": 0.0,
        "static_visible_ratio": 1.0,
    }
    ann = {"manual_status": "OCCUPIED", "has_occlusion": False, "space_visibility": "full"}
    diag = classify_discrepancy_causes(space_trace, None, ann)
    assert not diag["match"]
    assert diag["primary_cause"] == DiagnosticCause.OCCUPANCY_STABILIZER_FREE_HOLD_LATENCY.value
    assert diag["attribution_basis"] == "demonstrated_by_trace"
    assert diag["origin_stage"] == "Fase 5 - Estabilizador Temporal"


def test_classify_untracked_detection() -> None:
    space_trace = {
        "final_status": "FREE",
        "instant_status": "FREE",
        "occupied_evidence": 0.0,
        "free_evidence": 0.85,
        "stabilizer_memory": {"ema_occ": 0.0, "ema_free": 0.85, "occ_streak_frames": 0},
        "vehicle_evidences": [],
        "untracked_prod_hits": [{"class_name": "car", "confidence": 0.47, "overlap_ratio": 0.62}],
        "low_conf_only_hits": [],
        "p4_pixel_area": 600.0,
        "p4_quality_level": "excellent",
        "dynamic_occluded_ratio": 0.0,
        "static_visible_ratio": 1.0,
    }
    ann = {"manual_status": "OCCUPIED", "has_occlusion": False, "space_visibility": "distant_low_res"}
    diag = classify_discrepancy_causes(space_trace, None, ann)
    assert diag["primary_cause"] == DiagnosticCause.TRACKING_UNINITIALIZED_OR_LOST.value
    assert diag["secondary_cause"] == DiagnosticCause.VISIBILITY_OPTIMISTIC_SCORE_INFLATION.value
    assert diag["attribution_basis"] == "demonstrated_by_trace"


def test_geometry_auditor_distinguishes_closing_artifact_and_zones() -> None:
    geom_path = Path("data/configurations/parking_006_geometry.yaml")
    geom = load_camera_geometry(geom_path)
    records = audit_camera_geometry(geom)
    assert len(records) == len(geom.spaces)
    by_id = {r.space_id: r for r in records}
    # M4: tras retirar AMB_LEFT_FAR, S13 ya no tiene conflicto con zonas heredadas
    assert not any("AMB_LEFT_FAR" in z for z in by_id["S13"].zone_conflicts)
    # Artefacto de cierre de 5 vértices sin solapamiento grave NO debe clasificarse como incorrect_polygon_annotation
    assert by_id["S12"].image_polygon_accuracy == "accurate_with_closing_vertex_artifact"
    assert by_id["S12"].primary_category != GeometryDiagnosticCategory.INCORRECT_POLYGON_ANNOTATION
    valid_cats = set(GeometryDiagnosticCategory)
    assert all(r.primary_category in valid_cats for r in records)


def test_summarize_causes_counts() -> None:
    cases = [
        {"camera_id": "c1", "space_id": "A1", "diagnosis": {"match": True, "primary_cause": "none_correct", "secondary_cause": None, "error_type": "correct", "origin_stage": "Ninguna", "attribution_basis": "verified_match"}},
        {"camera_id": "c1", "space_id": "A2", "diagnosis": {"match": False, "primary_cause": "detection_missed_vehicle", "secondary_cause": None, "error_type": "false_free", "origin_stage": "Fase 2 - Detección (YOLO)", "attribution_basis": "contextual_correlation"}},
    ]
    s = summarize_causes(cases)
    assert s["total_cases_evaluated"] == 2
    assert s["total_errors"] == 1
    assert s["by_primary_cause"] == {"detection_missed_vehicle": 1}
    assert s["by_attribution_basis"] == {"contextual_correlation": 1}
