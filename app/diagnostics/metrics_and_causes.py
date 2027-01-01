"""Métricas (incluyendo ajuste por correlación) y atribución rigurosa de causas."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from app.diagnostics.models import DiagnosticCause, SpaceGeometryAuditRecord

LABELS_ORDER = ("FREE", "OCCUPIED", "UNKNOWN")


def compute_classification_metrics(pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Calcula matriz 3×3 y métricas sin usar ``UNKNOWN`` para inflar precisión."""
    matrix: dict[str, dict[str, int]] = {
        gt: {pred: 0 for pred in LABELS_ORDER} for gt in LABELS_ORDER
    }
    for gt, pred in pairs:
        if gt in matrix and pred in matrix[gt]:
            matrix[gt][pred] += 1

    total = sum(sum(row.values()) for row in matrix.values())
    correct_3 = sum(matrix[lbl][lbl] for lbl in LABELS_ORDER)
    acc_3 = (correct_3 / total) if total > 0 else 0.0

    per_class: dict[str, dict[str, Any]] = {}
    for lbl in LABELS_ORDER:
        tp = matrix[lbl][lbl]
        fp = sum(matrix[g][lbl] for g in LABELS_ORDER if g != lbl)
        fn = sum(matrix[lbl][p] for p in LABELS_ORDER if p != lbl)
        support = tp + fn
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    decided_gt = [(g, p) for g, p in pairs if g in ("FREE", "OCCUPIED")]
    n_decided = len(decided_gt)
    decided_correct = sum(1 for g, p in decided_gt if g == p)
    decided_abstain = sum(1 for _g, p in decided_gt if p == "UNKNOWN")
    decided_answered = [(g, p) for g, p in decided_gt if p in ("FREE", "OCCUPIED")]
    answered_correct = sum(1 for g, p in decided_answered if g == p)

    return {
        "total_labeled": total,
        "correct_3class": correct_3,
        "accuracy_3class": round(acc_3, 4),
        "confusion_matrix_3x3": matrix,
        "per_class": per_class,
        "decided_ground_truth_count": n_decided,
        "decided_accuracy_penalizing_unknown": round((decided_correct / n_decided) if n_decided > 0 else 0.0, 4),
        "abstention_rate_on_decided": round((decided_abstain / n_decided) if n_decided > 0 else 0.0, 4),
        "selective_accuracy_when_answered": round(
            (answered_correct / len(decided_answered)) if decided_answered else 0.0, 4
        ),
        "answered_count": len(decided_answered),
    }


def compute_decorrelated_metrics(
    evaluated_cases: list[dict[str, Any]],
    cam_metrics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Calcula métricas ajustadas para no inflar observaciones correlacionadas."""
    episodes: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    unique_spaces: dict[tuple[str, str], list[bool]] = defaultdict(list)

    for rec in evaluated_cases:
        ok = bool(rec["diagnosis"]["match"])
        episodes[(rec["camera_id"], rec["space_id"], rec["manual_status"])].append(ok)
        unique_spaces[(rec["camera_id"], rec["space_id"])].append(ok)

    n_ep = len(episodes)
    ep_mean_acc = sum(sum(v) / len(v) for v in episodes.values()) / n_ep if n_ep else 0.0
    ep_strict_acc = sum(1.0 for v in episodes.values() if all(v)) / n_ep if n_ep else 0.0

    n_sp = len(unique_spaces)
    sp_mean_acc = sum(sum(v) / len(v) for v in unique_spaces.values()) / n_sp if n_sp else 0.0
    sp_strict_acc = sum(1.0 for v in unique_spaces.values() if all(v)) / n_sp if n_sp else 0.0

    n_cams = len(cam_metrics)
    macro_acc_3 = sum(m["accuracy_3class"] for m in cam_metrics.values()) / n_cams if n_cams else 0.0
    macro_dec_acc = (
        sum(m["decided_accuracy_penalizing_unknown"] for m in cam_metrics.values()) / n_cams
        if n_cams
        else 0.0
    )

    return {
        "total_frame_space_observations": len(evaluated_cases),
        "unique_episodes_count": n_ep,
        "episode_mean_accuracy": round(ep_mean_acc, 4),
        "episode_strict_accuracy": round(ep_strict_acc, 4),
        "unique_physical_spaces_evaluated": n_sp,
        "space_mean_accuracy": round(sp_mean_acc, 4),
        "space_strict_accuracy": round(sp_strict_acc, 4),
        "macro_camera_accuracy_3class": round(macro_acc_3, 4),
        "macro_camera_decided_accuracy": round(macro_dec_acc, 4),
        "note": (
            "Los episodios agrupan (camera_id, space_id, manual_status) para evitar contar "
            "múltiples veces frames estáticos correlacionados del mismo estado."
        ),
    }


def classify_discrepancy_causes(
    space_trace: dict[str, Any],
    geom_audit: SpaceGeometryAuditRecord | None,
    annotation: dict[str, Any],
) -> dict[str, Any]:
    """Determina etapa de origen, causa primaria, secundaria y base de atribución."""
    gt = annotation["manual_status"]
    pred = space_trace["final_status"]
    if gt == pred:
        return {
            "match": True,
            "error_type": "correct",
            "origin_stage": "Ninguna (acierto)",
            "primary_cause": DiagnosticCause.NONE_CORRECT.value,
            "secondary_cause": None,
            "attribution_basis": "verified_match",
            "final_symptom": f"correct_{pred.lower()}",
            "explanation": f"Coincide con etiqueta manual ({gt}).",
        }

    symptom = f"gt_{gt}_pred_{pred}"
    occ_ev = float(space_trace.get("occupied_evidence", 0.0))
    free_ev = float(space_trace.get("free_evidence", 0.0))
    inst = space_trace.get("instant_status", "UNKNOWN")
    mem = space_trace.get("stabilizer_memory") or {}
    ema_occ = float(mem.get("ema_occ", 0.0))
    ema_free = float(mem.get("ema_free", 0.0))
    occ_streak = int(mem.get("occ_streak_frames", 0))
    evs = space_trace.get("vehicle_evidences", [])
    untracked_hits = space_trace.get("untracked_prod_hits", [])
    low_conf_hits = space_trace.get("low_conf_only_hits", [])
    p4_area = float(space_trace.get("p4_pixel_area", 0.0))
    p4_level = space_trace.get("p4_quality_level", "unknown")
    zone_conflicts = list(geom_audit.zone_conflicts) if geom_audit else []
    dyn_occ = float(space_trace.get("dynamic_occluded_ratio", 0.0))
    stat_vis = float(space_trace.get("static_visible_ratio", 1.0))

    parked_evs = [e for e in evs if e.get("role") == "parked_candidate"]
    strad_evs = [e for e in evs if e.get("role") == "boundary_straddling"]
    ext_evs = [e for e in evs if e.get("role") == "external_occluder"]
    has_amb_zone = any("ambiguous_area" in z for z in zone_conflicts)
    has_lane_zone = any("driving_lane" in z for z in zone_conflicts)

    primary = DiagnosticCause.UNDETERMINED
    secondary: DiagnosticCause | None = None
    origin_stage = "Indeterminado"
    basis = "insufficient_evidence"
    explanation = "No hay evidencia suficiente para atribuir la discrepancia con certeza."

    if gt == "OCCUPIED" and pred in ("FREE", "UNKNOWN"):
        if inst == "OCCUPIED" or (parked_evs and occ_ev >= 0.52):
            primary = DiagnosticCause.OCCUPANCY_STABILIZER_FREE_HOLD_LATENCY
            origin_stage = "Fase 5 - Estabilizador Temporal"
            basis = "demonstrated_by_trace"
            secondary = (
                DiagnosticCause.TRACKING_ID_SWITCH_OR_FRAGMENTATION
                if occ_streak <= 2
                else DiagnosticCause.VISIBILITY_OPTIMISTIC_SCORE_INFLATION
                if pred == "FREE"
                else None
            )
            explanation = (
                f"Evidencia instantánea OCCUPIED fuerte (occ_ev={occ_ev:.2f}, ema_occ={ema_occ:.2f}, "
                f"ema_free={ema_free:.2f}, racha_occ={occ_streak}f), pero el estabilizador mantuvo {pred}."
            )
        elif strad_evs:
            primary = DiagnosticCause.GEOMETRY_BBOX_PARALLAX_CONTACT_BIAS
            secondary = DiagnosticCause.OCCUPANCY_STRADDLING_HARD_CAP
            origin_stage = "Fase 3→5 - Proyección BBox y Puntos de Contacto"
            basis = "demonstrated_by_trace"
            best = max(strad_evs, key=lambda e: e["contact_inside_ratio"])
            explanation = (
                f"Vehículo #{best['track_id']} clasificado boundary_straddling "
                f"(contact_ratio={best['contact_inside_ratio']:.2f}, bbox_overlap={best['bbox_overlap_ratio']:.2f}); "
                f"tope de occ_ev impide superar 0.52."
            )
        elif ext_evs and max(e["contact_inside_ratio"] for e in ext_evs) >= 0.15:
            primary = DiagnosticCause.GEOMETRY_BBOX_PARALLAX_CONTACT_BIAS
            secondary = DiagnosticCause.OCCUPANCY_HOST_DISAMBIGUATION
            origin_stage = "Fase 3→5 - Proyección BBox y Puntos de Contacto"
            basis = "demonstrated_by_trace"
            best = max(ext_evs, key=lambda e: e["contact_inside_ratio"])
            explanation = (
                f"Vehículo #{best['track_id']} degradado a external_occluder "
                f"(contact_ratio={best['contact_inside_ratio']:.2f}, notes='{best['notes']}')."
            )
        elif untracked_hits:
            primary = DiagnosticCause.TRACKING_UNINITIALIZED_OR_LOST
            origin_stage = "Fase 2 - Seguimiento (ByteTrack)"
            basis = "demonstrated_by_trace"
            secondary = (
                DiagnosticCause.VISIBILITY_OPTIMISTIC_SCORE_INFLATION
                if (pred == "FREE" and p4_area < 900.0)
                else None
            )
            best = max(untracked_hits, key=lambda d: d["confidence"])
            explanation = (
                f"YOLO detectó {best['class_name']} (conf={best['confidence']:.2f}, overlap={best['overlap_ratio']:.2f}) "
                f"pero ByteTrack no creó track activo (bloqueo típico por new_track_thresh=0.60)."
            )
        elif low_conf_hits:
            primary = DiagnosticCause.DETECTION_LOW_CONF_FILTERED
            origin_stage = "Fase 2 - Detección (YOLO)"
            basis = "demonstrated_by_trace"
            secondary = (
                DiagnosticCause.VISIBILITY_OPTIMISTIC_SCORE_INFLATION
                if (pred == "FREE" and p4_area < 900.0)
                else None
            )
            best = max(low_conf_hits, key=lambda d: d["confidence"])
            explanation = (
                f"Vehículo detectado solo con baja confianza ({best['confidence']:.2f} < 0.25) "
                f"en banda diagnóstica [0.10, 0.25)."
            )
        elif not evs:
            if p4_area >= 1200.0 and not annotation.get("has_occlusion"):
                primary = DiagnosticCause.UNDETERMINED
                origin_stage = "Indeterminado"
                basis = "insufficient_evidence"
                explanation = (
                    f"Sin detección YOLO (ni a conf=0.10) pese a área suficiente ({p4_area:.0f} px²) "
                    f"y sin oclusión declarada; requiere inspección adicional."
                )
            else:
                primary = DiagnosticCause.DETECTION_MISSED_VEHICLE
                origin_stage = "Fase 2 - Detección (YOLO)"
                basis = "contextual_correlation"
                if pred == "FREE" and p4_area < 900.0:
                    secondary = DiagnosticCause.VISIBILITY_OPTIMISTIC_SCORE_INFLATION
                    explanation = (
                        f"YOLO no detectó el vehículo (ni a conf=0.10). Además Fase 4 calificó el espacio "
                        f"como {p4_level} pese a baja resolución ({p4_area:.0f} px²), permitiendo FREE."
                    )
                elif has_amb_zone:
                    secondary = DiagnosticCause.GEOMETRY_OUTDATED_GROUND_ZONE
                    explanation = (
                        f"YOLO no detectó el vehículo y el polígono solapa zona ambigua ({', '.join(zone_conflicts)})."
                    )
                else:
                    secondary = (
                        DiagnosticCause.VISIBILITY_TRUE_PHYSICAL_OCCLUSION
                        if annotation.get("has_occlusion")
                        else None
                    )
                    explanation = f"YOLO no detectó el vehículo (area={p4_area:.0f} px², visibilidad={annotation.get('space_visibility')})."
        else:
            primary = DiagnosticCause.GEOMETRY_BBOX_PARALLAX_CONTACT_BIAS
            origin_stage = "Fase 3→5 - Proyección BBox y Puntos de Contacto"
            basis = "contextual_correlation"
            explanation = f"Existen evidencias asociadas {[e['role'] for e in evs]} pero no confirmaron ocupación."

    elif gt == "FREE" and pred == "UNKNOWN":
        if has_amb_zone and stat_vis < 0.60:
            primary = DiagnosticCause.GEOMETRY_OUTDATED_GROUND_ZONE
            origin_stage = "Fase 3 - Geometría / Zonas"
            basis = "demonstrated_by_trace"
            explanation = (
                f"Espacio vacío bloqueado en UNKNOWN porque solapa zona ambigua heredada "
                f"({', '.join(zone_conflicts)}; static_vis={stat_vis:.2f} < 0.60)."
            )
        elif has_lane_zone and (ext_evs or strad_evs):
            primary = DiagnosticCause.GEOMETRY_OUTDATED_GROUND_ZONE
            secondary = DiagnosticCause.VISIBILITY_BBOX_DYNAMIC_OCCLUSION_OVERESTIMATE
            origin_stage = "Fase 3 - Geometría / Zonas"
            basis = "demonstrated_by_trace"
            explanation = f"Espacio vacío solapa carril heredado ({', '.join(zone_conflicts)}) con interferencia dinámica."
        elif dyn_occ >= 0.25 and ext_evs:
            primary = DiagnosticCause.VISIBILITY_BBOX_DYNAMIC_OCCLUSION_OVERESTIMATE
            origin_stage = "Fase 4→5 - Visibilidad y Oclusión Dinámica"
            basis = "demonstrated_by_trace"
            secondary = (
                DiagnosticCause.VISIBILITY_TRUE_PHYSICAL_OCCLUSION
                if annotation.get("has_occlusion")
                else None
            )
            explanation = (
                f"Cajas 2D de vehículos vecinos ({[e['track_id'] for e in ext_evs]}) descuentan "
                f"{dyn_occ * 100:.0f}% de visibilidad instantánea, impidiendo declarar FREE."
            )
        elif strad_evs:
            primary = DiagnosticCause.GEOMETRY_BBOX_PARALLAX_CONTACT_BIAS
            origin_stage = "Fase 3→5 - Proyección BBox y Puntos de Contacto"
            basis = "demonstrated_by_trace"
            explanation = (
                f"Vehículo vecino ({[e['track_id'] for e in strad_evs]}) cae parcialmente sobre el límite "
                f"(boundary_straddling) e impide declarar FREE."
            )
        elif annotation.get("has_occlusion"):
            primary = DiagnosticCause.VISIBILITY_TRUE_PHYSICAL_OCCLUSION
            origin_stage = "Escena Real (Oclusión física)"
            basis = "contextual_correlation"
            explanation = "Oclusión física parcial declarada en referencia manual; abstención conservadora."
        else:
            primary = DiagnosticCause.UNDETERMINED
            origin_stage = "Indeterminado"
            basis = "insufficient_evidence"
            explanation = f"Motivos descartados: {space_trace.get('discarded_reasons', [])}"

    elif gt == "FREE" and pred == "OCCUPIED":
        if parked_evs:
            primary = DiagnosticCause.GEOMETRY_POLYGON_ANNOTATION
            secondary = DiagnosticCause.GEOMETRY_BBOX_PARALLAX_CONTACT_BIAS
            origin_stage = "Fase 3 - Geometría / Zonas"
            basis = "contextual_correlation"
            best = max(parked_evs, key=lambda e: e["association_score"])
            explanation = (
                f"Falso ocupado: vehículo #{best['track_id']} asociado como parked_candidate "
                f"(assoc={best['association_score']:.2f}, contact={best['contact_inside_ratio']:.2f})."
            )
        else:
            primary = DiagnosticCause.OCCUPANCY_STABILIZER_FREE_HOLD_LATENCY
            origin_stage = "Fase 5 - Estabilizador Temporal"
            basis = "demonstrated_by_trace"
            explanation = f"Espacio retenido en OCCUPIED por estabilizador temporal (ema_occ={ema_occ:.2f})."

    elif gt == "UNKNOWN" and pred in ("FREE", "OCCUPIED"):
        if pred == "FREE" and p4_area < 900.0:
            primary = DiagnosticCause.VISIBILITY_OPTIMISTIC_SCORE_INFLATION
            origin_stage = "Fase 4→5 - Visibilidad y Oclusión Dinámica"
            basis = "demonstrated_by_trace"
            explanation = f"Humano marcó UNKNOWN, pero Fase 4 otorgó {p4_level} ({p4_area:.0f} px²) permitiendo FREE."
        elif pred == "OCCUPIED" and parked_evs:
            primary = DiagnosticCause.GEOMETRY_BBOX_PARALLAX_CONTACT_BIAS
            origin_stage = "Fase 3→5 - Proyección BBox y Puntos de Contacto"
            basis = "contextual_correlation"
            explanation = f"Humano marcó UNKNOWN por oclusión/duda, pero #{parked_evs[0]['track_id']} confirmó OCCUPIED."
        else:
            primary = DiagnosticCause.UNDETERMINED
            origin_stage = "Indeterminado"
            basis = "insufficient_evidence"
            explanation = f"Etiqueta humana UNKNOWN vs predicción {pred} (free_ev={free_ev:.2f}, occ_ev={occ_ev:.2f})."

    error_type = (
        "false_free"
        if (gt == "OCCUPIED" and pred == "FREE")
        else "false_occupied"
        if (gt == "FREE" and pred == "OCCUPIED")
        else "conservative_unknown_on_occupied"
        if (gt == "OCCUPIED" and pred == "UNKNOWN")
        else "conservative_unknown_on_free"
        if (gt == "FREE" and pred == "UNKNOWN")
        else "decided_on_human_unknown"
    )
    return {
        "match": False,
        "error_type": error_type,
        "origin_stage": origin_stage,
        "primary_cause": primary.value,
        "secondary_cause": secondary.value if secondary is not None else None,
        "attribution_basis": basis,
        "final_symptom": symptom,
        "explanation": explanation,
    }


def summarize_causes(case_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Agrega conteos de causas primarias, secundarias, etapas y base de atribución."""
    errors = [r for r in case_records if not r["diagnosis"]["match"]]
    prim = Counter(r["diagnosis"]["primary_cause"] for r in errors)
    sec = Counter(r["diagnosis"]["secondary_cause"] for r in errors if r["diagnosis"]["secondary_cause"])
    etypes = Counter(r["diagnosis"]["error_type"] for r in errors)
    stages = Counter(r["diagnosis"].get("origin_stage", "Indeterminado") for r in errors)
    basis = Counter(r["diagnosis"].get("attribution_basis", "insufficient_evidence") for r in errors)
    by_cam = Counter(r["camera_id"] for r in errors)
    by_space = Counter(f"{r['camera_id']}:{r['space_id']}" for r in errors)
    return {
        "total_cases_evaluated": len(case_records),
        "total_errors": len(errors),
        "by_error_type": dict(etypes.most_common()),
        "by_origin_stage": dict(stages.most_common()),
        "by_attribution_basis": dict(basis.most_common()),
        "by_primary_cause": dict(prim.most_common()),
        "by_secondary_cause": dict(sec.most_common()),
        "errors_by_camera": dict(by_cam.most_common()),
        "top_problematic_spaces": dict(by_space.most_common(20)),
    }
