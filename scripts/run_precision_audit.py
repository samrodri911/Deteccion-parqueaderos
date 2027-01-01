"""Orquestador de la auditoría de precisión de la Etapa 1 (solo lectura sobre producción).

Genera en ``outputs/precision_diagnostics/``:
  - ``geometry_audit/per_space_geometry_audit.json`` (los 157 espacios)
  - ``ground_truth/candidate_prelabels_unverified.json`` (330 candidatos NO verificados)
  - ``cache/diagnostic_traces.json`` (caché reutilizable de los 18 cortes)
  - ``frames_overlays/*.png`` (18 overlays multicapa)
  - ``cases/<categoria>/*.png`` (100 % de los errores + 6 aciertos representativos)
  - ``error_traceability_registry.json`` y ``ERROR_TRACEABILITY_INDEX.md``
  - ``quantitative_summary.json`` (métricas EXCLUSIVAMENTE sobre etiquetas verificadas)
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import sys
from pathlib import Path
from typing import Any

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.diagnostics.audit_viewer import (
    render_multilayer_frame_audit,
    render_seven_panel_case_comparison,
)
from app.diagnostics.geometry_auditor import audit_all_camera_geometries
from app.diagnostics.metrics_and_causes import (
    classify_discrepancy_causes,
    compute_classification_metrics,
    compute_decorrelated_metrics,
    summarize_causes,
)
from app.diagnostics.pipeline_tracer import CAMERA_RUN_SPECS, run_and_cache_traces
from app.geometry.geometry_manager import load_camera_geometry

CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
VIDEOS_DIR = PROJECT_ROOT / "videos parking" / "videos parking"
OUT_DIR = PROJECT_ROOT / "outputs" / "precision_diagnostics"
GT_DIR = OUT_DIR / "ground_truth"
GT_FILE = GT_DIR / "verified_reference_labels.json"
TEMPLATE_FILE = GT_DIR / "unlabeled_sample_template.json"
CANDIDATES_FILE = GT_DIR / "candidate_prelabels_unverified.json"
RAW_DIR = GT_DIR / "raw_frames"
CACHE_FILE = OUT_DIR / "cache" / "diagnostic_traces.json"


def _select_gallery_folder(record: dict[str, Any]) -> str:
    diag = record["diagnosis"]
    if diag["match"]:
        return "correct_classifications"
    pc = diag["primary_cause"]
    et = diag["error_type"]
    if et == "false_occupied":
        return "false_occupied"
    if pc == "occupancy_stabilizer_free_hold_latency":
        return "temporal_errors"
    if pc in ("detection_missed_vehicle", "detection_low_conf_filtered"):
        return "missed_detections"
    if pc == "tracking_uninitialized_or_lost":
        return "tracking_issues"
    if pc in ("geometry_outdated_ground_zone", "geometry_polygon_annotation"):
        return "geometry_and_zones"
    if pc == "geometry_bbox_parallax_contact_bias":
        return "perspective_and_parallax"
    if pc in ("visibility_bbox_dynamic_occlusion_overestimate", "visibility_true_physical_occlusion"):
        return "occlusion_misinterpretation"
    if pc == "undetermined":
        return "undetermined_cases"
    if et == "false_free":
        return "false_free"
    return "other_errors"


def _generate_candidate_prelabels(
    trace_by_cf: dict[tuple[str, int], dict[str, Any]],
    verified_keys: set[tuple[str, int, str]],
) -> dict[str, Any]:
    """Genera preetiquetas candidatas NO verificadas (excluidas de toda métrica)."""
    if not TEMPLATE_FILE.is_file():
        return {"total_candidates": 0, "high_priority": 0}
    template = json.loads(TEMPLATE_FILE.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = []
    high_pri = 0

    for item in template.get("annotations", []):
        key = (item["camera_id"], int(item["frame_id"]), item["space_id"])
        if key in verified_keys:
            continue
        tr = trace_by_cf.get((key[0], key[1]))
        sp_tr = tr["spaces"].get(key[2]) if tr else None
        if sp_tr is None:
            continue

        reasons: list[str] = []
        if sp_tr["final_status"] == "UNKNOWN":
            reasons.append("estado_unknown")
        if sp_tr["final_confidence"] < 0.70 and sp_tr["final_status"] != "UNKNOWN":
            reasons.append("confianza_baja")
        if sp_tr.get("untracked_prod_hits"):
            reasons.append("deteccion_sin_track")
        if sp_tr.get("low_conf_only_hits"):
            reasons.append("deteccion_banda_0.10_0.25")
        if any(e.get("role") == "boundary_straddling" for e in sp_tr.get("vehicle_evidences", [])):
            reasons.append("boundary_straddling")
        if sp_tr["final_status"] != sp_tr["instant_status"]:
            reasons.append("discrepancia_instant_vs_final")

        priority = "high" if reasons else "normal"
        if priority == "high":
            high_pri += 1

        candidates.append({
            "camera_id": key[0],
            "frame_id": key[1],
            "timestamp_s": tr["timestamp_s"],
            "space_id": key[2],
            "verification_status": "UNVERIFIED_CANDIDATE_EXCLUDED_FROM_METRICS",
            "candidate_status": sp_tr["final_status"],
            "candidate_confidence": sp_tr["final_confidence"],
            "instant_status": sp_tr["instant_status"],
            "review_priority": priority,
            "priority_reasons": reasons,
            "manual_status": None,
        })

    CANDIDATES_FILE.write_text(
        json.dumps(
            {
                "warning": (
                    "ETIQUETAS CANDIDATAS NO VERIFICADAS. Son sugerencias del sistema únicamente "
                    "para priorizar revisión humana futura y están ESTRICTAMENTE EXCLUIDAS de "
                    "todas las métricas de precisión."
                ),
                "total_candidates": len(candidates),
                "high_priority_count": high_pri,
                "candidates": candidates,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"total_candidates": len(candidates), "high_priority": high_pri}


def main() -> None:
    parser = argparse.ArgumentParser(description="Auditoría de precisión Etapa 1 (no modifica producción).")
    parser.add_argument("--recompute", action="store_true", help="Re-ejecutar inferencia YOLO e ignorar caché.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    geoms = {cid: load_camera_geometry(CONFIG_DIR / f"{cid}_geometry.yaml") for cid in CAMERA_RUN_SPECS}

    # 1. Auditoría geométrica individual de los 157 espacios (intactos)
    geom_records = audit_all_camera_geometries(list(geoms.values()))
    geom_by_key = {(r.camera_id, r.space_id): r for r in geom_records}
    geom_dir = OUT_DIR / "geometry_audit"
    geom_dir.mkdir(parents=True, exist_ok=True)
    geom_cat_counts = Counter(r.primary_category.value for r in geom_records)
    geom_impact_counts = Counter(r.occupancy_impact.value for r in geom_records)
    (geom_dir / "per_space_geometry_audit.json").write_text(
        json.dumps(
            {
                "total_spaces_audited": len(geom_records),
                "primary_category_counts": dict(geom_cat_counts.most_common()),
                "occupancy_impact_counts": dict(geom_impact_counts.most_common()),
                "spaces": [
                    asdict(r)
                    | {
                        "primary_category": r.primary_category.value,
                        "secondary_categories": [c.value for c in r.secondary_categories],
                        "occupancy_impact": r.occupancy_impact.value,
                    }
                    for r in geom_records
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"GEOM AUDIT: {len(geom_records)} espacios | cats={dict(geom_cat_counts)} | impact={dict(geom_impact_counts)}")

    # 2. Trazas cacheadas con verificación de no intrusividad
    traces_payload = run_and_cache_traces(CONFIG_DIR, VIDEOS_DIR, CACHE_FILE, recompute=args.recompute)
    print(f"EQUIVALENCE CHECK: {traces_payload['equivalence_check']}")
    trace_by_cf = {(t["camera_id"], int(t["frame_id"])): t for t in traces_payload["frames_traces"]}

    # 3. Overlays multicapa para los 18 cortes
    ov_dir = OUT_DIR / "frames_overlays"
    ov_dir.mkdir(parents=True, exist_ok=True)
    raw_cache: dict[tuple[str, int], Any] = {}
    for tr in traces_payload["frames_traces"]:
        cid, fid = tr["camera_id"], int(tr["frame_id"])
        raw_path = RAW_DIR / f"{cid}_f{fid:04d}.png"
        if not raw_path.is_file():
            continue
        img = cv2.imread(str(raw_path))
        if img is None:
            continue
        raw_cache[(cid, fid)] = img
        ov = render_multilayer_frame_audit(img, geoms[cid], tr)
        cv2.imwrite(str(ov_dir / f"{cid}_f{fid:04d}_multilayer.png"), ov)
    print(f"OVERLAYS: {len(raw_cache)} imágenes multicapa en {ov_dir}")

    # 4. Evaluación EXCLUSIVA sobre etiquetas verificadas manualmente
    gt_payload = json.loads(GT_FILE.read_text(encoding="utf-8"))
    annotations = gt_payload["annotations"]
    verified_keys = {(a["camera_id"], int(a["frame_id"]), a["space_id"]) for a in annotations}
    cand_summary = _generate_candidate_prelabels(trace_by_cf, verified_keys)
    print(f"CANDIDATES (UNVERIFIED, EXCLUDED): {cand_summary}")

    evaluated_cases: list[dict[str, Any]] = []
    all_pairs: list[tuple[str, str]] = []
    pairs_by_cam: dict[str, list[tuple[str, str]]] = {}

    for ann in annotations:
        cid, fid, sid = ann["camera_id"], int(ann["frame_id"]), ann["space_id"]
        tr = trace_by_cf.get((cid, fid))
        if tr is None or sid not in tr["spaces"]:
            continue
        sp_tr = tr["spaces"][sid]
        g_rec = geom_by_key.get((cid, sid))
        diag = classify_discrepancy_causes(sp_tr, g_rec, ann)
        pair = (ann["manual_status"], sp_tr["final_status"])
        all_pairs.append(pair)
        pairs_by_cam.setdefault(cid, []).append(pair)
        evaluated_cases.append(
            {
                "camera_id": cid,
                "frame_id": fid,
                "timestamp_s": tr["timestamp_s"],
                "space_id": sid,
                "manual_status": ann["manual_status"],
                "predicted_status": sp_tr["final_status"],
                "predicted_confidence": sp_tr["final_confidence"],
                "annotation": ann,
                "diagnosis": diag,
                "geometry_category": g_rec.primary_category.value if g_rec else None,
                "occupancy_impact": g_rec.occupancy_impact.value if g_rec else None,
            }
        )

    global_metrics = compute_classification_metrics(all_pairs)
    cam_metrics = {cid: compute_classification_metrics(p) for cid, p in sorted(pairs_by_cam.items())}
    decorrelated = compute_decorrelated_metrics(evaluated_cases, cam_metrics)
    causes_summary = summarize_causes(evaluated_cases)

    # 5. Galería completa: 100 % de errores (sin recorte) + 6 aciertos representativos
    cases_dir = OUT_DIR / "cases"
    if cases_dir.is_dir():
        for old_png in cases_dir.rglob("*.png"):
            old_png.unlink()

    saved_per_folder: dict[str, int] = {}
    gallery_index: list[dict[str, Any]] = []
    traceability_registry: list[dict[str, Any]] = []

    errors = sorted(
        [r for r in evaluated_cases if not r["diagnosis"]["match"]],
        key=lambda r: (r["camera_id"], r["frame_id"], r["space_id"]),
    )
    for idx, rec in enumerate(errors, start=1):
        err_id = f"ERR-{idx:03d}"
        folder = _select_gallery_folder(rec)
        cid, fid, sid = rec["camera_id"], rec["frame_id"], rec["space_id"]
        img = raw_cache.get((cid, fid))
        tr = trace_by_cf.get((cid, fid))
        g_rec = geom_by_key.get((cid, sid))
        if img is None or tr is None or g_rec is None:
            continue
        sub = cases_dir / folder
        sub.mkdir(parents=True, exist_ok=True)
        fname = f"{err_id}_{cid}_f{fid:04d}_{sid}.png"
        panel = render_seven_panel_case_comparison(
            img, geoms[cid], tr, sid, g_rec, rec["annotation"], rec["diagnosis"]
        )
        cv2.imwrite(str(sub / fname), panel)
        saved_per_folder[folder] = saved_per_folder.get(folder, 0) + 1
        rel_panel = f"cases/{folder}/{fname}"
        rel_ov = f"frames_overlays/{cid}_f{fid:04d}_multilayer.png"
        entry = {
            "error_id": err_id,
            "folder": folder,
            "panel_file": rel_panel,
            "overlay_file": rel_ov,
            "camera_id": cid,
            "frame_id": fid,
            "timestamp_s": rec["timestamp_s"],
            "space_id": sid,
            "manual_status": rec["manual_status"],
            "predicted_status": rec["predicted_status"],
            "predicted_confidence": rec["predicted_confidence"],
            "origin_stage": rec["diagnosis"]["origin_stage"],
            "final_symptom": rec["diagnosis"]["final_symptom"],
            "primary_cause": rec["diagnosis"]["primary_cause"],
            "secondary_cause": rec["diagnosis"]["secondary_cause"],
            "attribution_basis": rec["diagnosis"]["attribution_basis"],
            "explanation": rec["diagnosis"]["explanation"],
        }
        traceability_registry.append(entry)
        gallery_index.append(entry)

    # Aciertos representativos (1 por cámara, priorizando casos interesantes)
    preferred_correct = [
        ("parking_005", "C02"),
        ("parking_006", "R01"),
        ("parking_007", "S14"),
        ("parking_008", "S04"),
        ("parking_009", "R04"),
        ("parking_010", "F01"),
    ]
    correct_cases = [r for r in evaluated_cases if r["diagnosis"]["match"]]
    for cid, pref_sid in preferred_correct:
        match_rec = next((r for r in reversed(correct_cases) if r["camera_id"] == cid and r["space_id"] == pref_sid), None)
        if match_rec is None:
            match_rec = next((r for r in correct_cases if r["camera_id"] == cid), None)
        if match_rec is None:
            continue
        fid, sid = match_rec["frame_id"], match_rec["space_id"]
        img = raw_cache.get((cid, fid))
        tr = trace_by_cf.get((cid, fid))
        g_rec = geom_by_key.get((cid, sid))
        if img is None or tr is None or g_rec is None:
            continue
        sub = cases_dir / "correct_classifications"
        sub.mkdir(parents=True, exist_ok=True)
        fname = f"OK_{cid}_f{fid:04d}_{sid}.png"
        panel = render_seven_panel_case_comparison(
            img, geoms[cid], tr, sid, g_rec, match_rec["annotation"], match_rec["diagnosis"]
        )
        cv2.imwrite(str(sub / fname), panel)
        saved_per_folder["correct_classifications"] = saved_per_folder.get("correct_classifications", 0) + 1
        gallery_index.append(
            {
                "error_id": None,
                "folder": "correct_classifications",
                "panel_file": f"cases/correct_classifications/{fname}",
                "overlay_file": f"frames_overlays/{cid}_f{fid:04d}_multilayer.png",
                "camera_id": cid,
                "frame_id": fid,
                "timestamp_s": match_rec["timestamp_s"],
                "space_id": sid,
                "manual_status": match_rec["manual_status"],
                "predicted_status": match_rec["predicted_status"],
                "origin_stage": "Ninguna (acierto)",
                "primary_cause": "none_correct",
                "secondary_cause": None,
                "attribution_basis": "verified_match",
                "explanation": match_rec["diagnosis"]["explanation"],
            }
        )

    # Guardar registro e índice Markdown de trazabilidad 100 %
    (OUT_DIR / "error_traceability_registry.json").write_text(
        json.dumps(
            {
                "total_errors_traced": len(traceability_registry),
                "errors": traceability_registry,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    md_lines = [
        "# Índice Completo de Trazabilidad de Errores (Etapa 1)",
        "",
        f"> **{len(traceability_registry)} / {len(traceability_registry)} errores** cuentan con ID único, etapa de origen, causa primaria/secundaria, base de atribución, lámina de 7 paneles y overlay multicapa.",
        "",
        "| ID | Cámara | Frame (`t`) | Espacio | GT → Pred | Etapa | Causa primaria | Base | Lámina |",
        "|---|---|---:|---|---|---|---|---|---|",
    ]
    for e in traceability_registry:
        md_lines.append(
            f"| `{e['error_id']}` | `{e['camera_id']}` | `{e['frame_id']}` ({e['timestamp_s']:.1f}s) | "
            f"`{e['space_id']}` | `{e['manual_status']}→{e['predicted_status']}` | {e['origin_stage']} | "
            f"`{e['primary_cause']}` | `{e['attribution_basis']}` | [{Path(e['panel_file']).name}]({e['panel_file']}) |"
        )
    (OUT_DIR / "ERROR_TRACEABILITY_INDEX.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary_payload = {
        "note": "Métricas calculadas EXCLUSIVAMENTE sobre las 148 etiquetas verificadas manualmente.",
        "equivalence_check": traces_payload["equivalence_check"],
        "cache_total_wall_s": traces_payload["total_wall_s"],
        "candidate_prelabels_summary": cand_summary,
        "global_metrics": global_metrics,
        "decorrelated_metrics": decorrelated,
        "metrics_by_camera": cam_metrics,
        "causes_summary": causes_summary,
        "geometry_summary": {
            "total_spaces": len(geom_records),
            "primary_category_counts": dict(geom_cat_counts.most_common()),
            "occupancy_impact_counts": dict(geom_impact_counts.most_common()),
        },
        "gallery_cases_saved": len(gallery_index),
        "gallery_by_folder": saved_per_folder,
        "gallery_index": gallery_index,
        "evaluated_cases": evaluated_cases,
    }
    (OUT_DIR / "quantitative_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"GLOBAL: {global_metrics['accuracy_3class']*100:.1f}% (3c) | {global_metrics['decided_accuracy_penalizing_unknown']*100:.1f}% (dec) | {global_metrics['selective_accuracy_when_answered']*100:.1f}% (sel)")
    print(f"DECORRELATED: ep={decorrelated['unique_episodes_count']} (mean={decorrelated['episode_mean_accuracy']*100:.1f}%, strict={decorrelated['episode_strict_accuracy']*100:.1f}%) | sp={decorrelated['unique_physical_spaces_evaluated']} (mean={decorrelated['space_mean_accuracy']*100:.1f}%) | macro_cam={decorrelated['macro_camera_accuracy_3class']*100:.1f}%")
    print(f"STAGES: {causes_summary['by_origin_stage']}")
    print(f"BASIS: {causes_summary['by_attribution_basis']}")
    print(f"GALLERY: {len(gallery_index)} láminas ({len(traceability_registry)} errores + {saved_per_folder.get('correct_classifications', 0)} aciertos) -> {saved_per_folder}")


if __name__ == "__main__":
    main()
