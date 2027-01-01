"""Evaluación experimental de la Etapa 2 (M0..M6) sobre las 6 cámaras reales.

No modifica ningún archivo en ``data/configurations/`` ni en ``videos parking/``.
Todas las salidas se escriben en ``outputs/stage2_semiauto_geometry/``.
"""

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from shapely.geometry import Polygon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.calibration.calibration_advisor import diagnose_camera_calibration
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.geometry_validator import (
    GeometryValidatorConfig,
    validate_geometry_detailed,
)
from app.geometry.line_detector import (
    LineDetectorConfig,
    detect_parking_lines,
)
from app.geometry.parking_space import ValidationSeverity
from app.geometry.row_generator import propose_row_from_band
from app.geometry.snapping import SnapConfig, compute_snap_point
from app.geometry.versioning import verify_canonical_integrity
from app.visualization.geometry_viewer import (
    render_calibration_diagnosis_overlay,
    render_detected_lines_overlay,
    render_proposals_overlay,
    render_spaces_overlay,
)

RAW_FRAMES = {
    "parking_005": "outputs/precision_diagnostics/ground_truth/raw_frames/parking_005_f0060.png",
    "parking_006": "outputs/precision_diagnostics/ground_truth/raw_frames/parking_006_f0100.png",
    "parking_007": "outputs/precision_diagnostics/ground_truth/raw_frames/parking_007_f0045.png",
    "parking_008": "outputs/precision_diagnostics/ground_truth/raw_frames/parking_008_f0150.png",
    "parking_009": "outputs/precision_diagnostics/ground_truth/raw_frames/parking_009_f0132.png",
    "parking_010": "outputs/precision_diagnostics/ground_truth/raw_frames/parking_010_f0184.png",
}

# Filas físicas contiguas reales en orden espacial de inicio a fin (2 filas por cámara).
PHYSICAL_ROWS: dict[str, list[tuple[str, list[str]]]] = {
    "parking_005": [
        (
            "A_superior",
            ["S34", "A01", "A02", "A03", "A04", "A05", "A06", "A07", "A08", "A09", "S30", "S32", "S33", "S35", "S36"],
        ),
        ("B_central", ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08"]),
    ],
    "parking_006": [
        ("R_diagonal", ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08"]),
        ("L_izquierda", ["L01", "L02", "L03"]),
    ],
    "parking_007": [
        ("M_media_baja", ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10", "S11"]),
        ("T_superior_lejana", [f"S{i:02d}" for i in range(33, 50)]),
    ],
    "parking_008": [
        ("T_trasera_oblicua", ["S09", "S10", "S11", "S12", "S13", "S14", "S15", "S16"]),
        ("F_frontal", ["S05", "S04", "F02", "F03", "S03"]),
    ],
    "parking_009": [
        ("L_izquierda", ["L01", "L02", "L03", "L04", "L05", "L06"]),
        ("R_derecha_ocluida", ["R01", "R02", "R03", "R04", "R05", "R06", "S13"]),
    ],
    "parking_010": [
        ("F_principal_curva", ["F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "S09", "S10", "S11", "S12"]),
        ("R_isla_derecha", ["S13", "S14", "S15", "S16", "S17"]),
    ],
}

OUT_DIR = Path("outputs/stage2_semiauto_geometry")
PANELS_DIR = OUT_DIR / "panels"
MANIFEST_PATH = OUT_DIR / "backups/baseline_157_manifest.json"


def _angular_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _edge_alignment_rate(
    segments,
    spaces,
    resolution: tuple[int, int],
    angle_tol_deg: float = 8.0,
    dist_tol_px: float = 14.0,
) -> float:
    if not spaces or not segments:
        return 0.0
    total_edges = 0
    aligned = 0
    for sp in spaces:
        pts = sp.to_pixel_polygon(resolution)
        n = len(pts)
        for i in range(n):
            p1, p2 = pts[i], pts[(i + 1) % n]
            length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
            if length < 15.0:
                continue
            total_edges += 1
            ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
            mx, my = 0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])
            for seg in segments:
                if _angular_diff(ang, seg.angle_deg) > angle_tol_deg:
                    continue
                if math.hypot(mx - seg.midpoint_px[0], my - seg.midpoint_px[1]) <= max(dist_tol_px, 0.5 * seg.length_px):
                    aligned += 1
                    break
    return float(aligned / total_edges) if total_edges else 0.0


def _polygon_iou(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    pa = Polygon(a)
    pb = Polygon(b)
    if not pa.is_valid:
        pa = pa.buffer(0)
    if not pb.is_valid:
        pb = pb.buffer(0)
    if pa.area <= 1e-6 or pb.area <= 1e-6:
        return 0.0
    inter = float(pa.intersection(pb).area)
    union = float(pa.union(pb).area)
    return inter / union if union > 1e-9 else 0.0


def _centroid(pts: list[tuple[float, float]]) -> tuple[float, float]:
    p = Polygon(pts)
    if not p.is_valid:
        p = p.buffer(0)
    return (float(p.centroid.x), float(p.centroid.y))


def _extract_rails_from_ordered_row(
    row_spaces,
    resolution: tuple[int, int],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Deriva rieles no cruzados proyectando vértices sobre eje ``u`` y normal ``n``."""
    polys = [sp.to_pixel_polygon(resolution) for sp in row_spaces]
    c_start = _centroid(polys[0])
    c_end = _centroid(polys[-1])
    dx = c_end[0] - c_start[0]
    dy = c_end[1] - c_start[1]
    norm = max(1e-6, math.hypot(dx, dy))
    ux, uy = dx / norm, dy / norm
    nx, ny = -uy, ux

    def split_sides(pts: list[tuple[float, float]]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        cx, cy = _centroid(pts)
        neg = [p for p in pts if (p[0] - cx) * nx + (p[1] - cy) * ny < 0.0]
        pos = [p for p in pts if (p[0] - cx) * nx + (p[1] - cy) * ny >= 0.0]
        if not neg:
            neg = pts[:2]
        if not pos:
            pos = pts[2:] or pts[:2]
        return neg, pos

    neg_s, pos_s = split_sides(polys[0])
    neg_e, pos_e = split_sides(polys[-1])
    r1_start = min(neg_s, key=lambda p: (p[0] - c_start[0]) * ux + (p[1] - c_start[1]) * uy)
    r2_start = min(pos_s, key=lambda p: (p[0] - c_start[0]) * ux + (p[1] - c_start[1]) * uy)
    r1_end = max(neg_e, key=lambda p: (p[0] - c_end[0]) * ux + (p[1] - c_end[1]) * uy)
    r2_end = max(pos_e, key=lambda p: (p[0] - c_end[0]) * ux + (p[1] - c_end[1]) * uy)

    if len(polys) >= 10:
        mid_idx = len(polys) // 2
        c_mid = _centroid(polys[mid_idx])
        neg_m, pos_m = split_sides(polys[mid_idx])
        r1_mid = (
            float(sum(p[0] for p in neg_m) / len(neg_m)),
            float(sum(p[1] for p in neg_m) / len(neg_m)),
        )
        r2_mid = (
            float(sum(p[0] for p in pos_m) / len(pos_m)),
            float(sum(p[1] for p in pos_m) / len(pos_m)),
        )
        return [r1_start, r1_mid, r1_end], [r2_start, r2_mid, r2_end]

    return [r1_start, r1_end], [r2_start, r2_end]


def _score_proposals(proposals, manual_polys):
    accept_direct = 0
    accept_minor = 0
    reject_cnt = 0
    ious = []
    for prop in proposals:
        p_poly = prop.space.to_pixel_polygon(prop.space.reference_resolution)
        best_iou = max((_polygon_iou(p_poly, mp) for mp in manual_polys), default=0.0)
        ious.append(best_iou)
        if best_iou >= 0.65 and prop.validation_severity != ValidationSeverity.ERROR:
            accept_direct += 1
        elif best_iou >= 0.40:
            accept_minor += 1
        else:
            reject_cnt += 1
    return {
        "proposals_generated": len(proposals),
        "mean_iou_vs_manual": round(float(np.mean(ious)) if ious else 0.0, 3),
        "accept_without_edit": accept_direct,
        "accept_with_minor_edit": accept_minor,
        "reject_or_redraw": reject_cnt,
    }


def _draw_polyline(img: np.ndarray, pts, color: tuple[int, int, int], thickness: int = 2) -> None:
    arr = np.asarray([(int(round(x)), int(round(y))) for x, y in pts], dtype=np.int32)
    cv2.polylines(img, [arr], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def _label_panel(img: np.ndarray, title: str, target_w: int = 800, target_h: int = 450) -> np.ndarray:
    resized = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (target_w, 30), (20, 20, 20), -1)
    cv2.putText(resized, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 1, cv2.LINE_AA)
    return resized


def main() -> int:
    PANELS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {
        "cameras": {},
        "totals": {},
        "abstention_test": {},
        "opencv_lsd_note": (
            "En opencv-python==5.1.0.95, cv2.createLineSegmentDetector.detect()[0] "
            "devuelve un array 2D (N, 4) en vez de (N, 1, 4) como en OpenCV 4.x; "
            "line_detector._normalize_lines_array lo normaliza con .reshape(-1, 4)."
        ),
    }

    val_counts_total: Counter[str] = Counter()
    cal_flag_counts_total: Counter[str] = Counter()
    lines_only_tot = Counter()
    assisted_tot = Counter()
    total_manual_row_spaces = 0
    total_snap_tested = 0
    total_snap_rejected_guard = 0
    manual_clicks_tot = 0
    semi_clicks_assisted_tot = 0

    vcfg = GeometryValidatorConfig()
    snap_cfg = SnapConfig(enabled=True, tolerance_screen_px=12.0, min_resulting_edge_px=5.0)

    for cam_id, frame_rel in RAW_FRAMES.items():
        cfg_path = Path("data/configurations") / f"{cam_id}_geometry.yaml"
        cfg = load_camera_geometry(cfg_path)
        frame = cv2.imread(frame_rel)
        if frame is None:
            raise RuntimeError(f"No se pudo leer fotograma real: {frame_rel}")
        res = (frame.shape[1], frame.shape[0])
        spaces_by_id = {sp.space_id: sp for sp in cfg.spaces}

        # 1. Validación M5 y Diagnóstico M6.
        v_report = validate_geometry_detailed(cfg, vcfg)
        c_diag = diagnose_camera_calibration(cfg)
        val_counts_total.update(v_report.counts_by_status)
        for sd in c_diag.space_diagnoses:
            for fl in sd.flags:
                cal_flag_counts_total[fl.value] += 1

        # 2. Comparativa M2: LSD+CLAHE/TopHat vs Canny+HoughLinesP.
        lsd_res = detect_parking_lines(frame, LineDetectorConfig(method="lsd"))
        hough_res = detect_parking_lines(frame, LineDetectorConfig(method="hough"))
        lsd_align = _edge_alignment_rate(lsd_res.segments, cfg.spaces, res)
        hough_align = _edge_alignment_rate(hough_res.segments, cfg.spaces, res)

        # 3. Evaluación M3 sobre las 2 filas físicas reales (modo solo líneas vs modo asistido).
        rows_eval = []
        vis_proposals = []
        vis_rails = []
        for row_name, id_list in PHYSICAL_ROWS[cam_id]:
            row_spaces = [spaces_by_id[sid] for sid in id_list if sid in spaces_by_id]
            if len(row_spaces) < 2:
                continue
            f_rail, b_rail = _extract_rails_from_ordered_row(row_spaces, res)
            manual_polys = [sp.to_pixel_polygon(res) for sp in row_spaces]
            total_manual_row_spaces += len(row_spaces)

            t0 = time.perf_counter()
            res_lines_only = propose_row_from_band(
                camera_id=cam_id,
                resolution=res,
                front_rail_px=f_rail,
                back_rail_px=b_rail,
                line_result=lsd_res,
                existing_spaces=(),
                calibration=cfg.calibration,
                expected_count=None,
                dedup_iou_thresh=1.1,
                id_prefix="P",
            )
            ms_lines_only = (time.perf_counter() - t0) * 1000.0
            sc_lines_only = _score_proposals(res_lines_only.proposals, manual_polys)
            sc_lines_only["elapsed_ms"] = round(ms_lines_only, 1)
            sc_lines_only["requires_user_intervention"] = res_lines_only.requires_user_intervention
            sc_lines_only["detected_dividers"] = res_lines_only.detected_divider_count
            sc_lines_only["inferred_dividers"] = res_lines_only.inferred_divider_count

            t1 = time.perf_counter()
            res_assisted = propose_row_from_band(
                camera_id=cam_id,
                resolution=res,
                front_rail_px=f_rail,
                back_rail_px=b_rail,
                line_result=lsd_res,
                seed_spaces=[row_spaces[0]],
                existing_spaces=(),
                calibration=cfg.calibration,
                expected_count=len(row_spaces),
                dedup_iou_thresh=1.1,
                id_prefix="A",
            )
            ms_assisted = (time.perf_counter() - t1) * 1000.0
            sc_assisted = _score_proposals(res_assisted.proposals, manual_polys)
            sc_assisted["elapsed_ms"] = round(ms_assisted, 1)
            sc_assisted["requires_user_intervention"] = res_assisted.requires_user_intervention
            sc_assisted["detected_dividers"] = res_assisted.detected_divider_count
            sc_assisted["inferred_dividers"] = res_assisted.inferred_divider_count

            manual_clicks = 4 * len(row_spaces)
            band_clicks = 2 * len(f_rail)  # 4 clics recta / 6 clics curva
            semi_clicks_assisted = (
                band_clicks
                + 2 * sc_assisted["accept_with_minor_edit"]
                + 4 * sc_assisted["reject_or_redraw"]
            )
            manual_clicks_tot += manual_clicks
            semi_clicks_assisted_tot += semi_clicks_assisted

            for k in ("proposals_generated", "accept_without_edit", "accept_with_minor_edit", "reject_or_redraw"):
                lines_only_tot[k] += sc_lines_only[k]
                assisted_tot[k] += sc_assisted[k]

            vis_proposals.extend(res_assisted.proposals)
            vis_rails.append((f_rail, b_rail))
            rows_eval.append(
                {
                    "row_name": row_name,
                    "manual_row_spaces": len(row_spaces),
                    "rail_points_per_side": len(f_rail),
                    "lines_only": sc_lines_only,
                    "assisted_seed_and_count": sc_assisted,
                    "manual_clicks_est": manual_clicks,
                    "semiauto_clicks_assisted_est": semi_clicks_assisted,
                }
            )

        # 4. Verificación M4 snapping y guarda antideformación.
        snap_hits = 0
        snap_guard_blocks = 0
        for sp in cfg.spaces[:10]:
            pts = sp.to_pixel_polygon(res)
            if len(pts) < 3:
                continue
            probe = (pts[0][0] + 4.0, pts[0][1] + 4.0)
            sr = compute_snap_point(
                probe,
                zoom_scale=1.0,
                config=snap_cfg,
                neighbor_polygons_px=[pts],
                detected_segments=lsd_res.segments,
                intersections_px=lsd_res.intersections_px,
                active_polygon_px=pts,
                editing_vertex_index=1,
            )
            total_snap_tested += 1
            if sr.snapped:
                snap_hits += 1
            if sr.rejected_reason is not None:
                snap_guard_blocks += 1
                total_snap_rejected_guard += 1

        # 5. Generar panel visual 2x2 actualizado.
        p_orig = render_spaces_overlay(frame, cfg.spaces)
        p_lines = render_detected_lines_overlay(frame, list(lsd_res.segments))
        p_props = render_proposals_overlay(frame, list(vis_proposals), res)
        for f_r, b_r in vis_rails:
            _draw_polyline(p_props, f_r, (0, 255, 255), thickness=2)
            _draw_polyline(p_props, b_r, (0, 200, 255), thickness=2)
        p_diag = render_calibration_diagnosis_overlay(render_spaces_overlay(frame, cfg.spaces), c_diag)

        mean_iou_a = float(
            np.mean([r["assisted_seed_and_count"]["mean_iou_vs_manual"] for r in rows_eval])
        ) if rows_eval else 0.0
        n_prop_a = sum(r["assisted_seed_and_count"]["proposals_generated"] for r in rows_eval)

        top = np.hstack([
            _label_panel(p_orig, f"{cam_id} | Original ({len(cfg.spaces)} espacios, {len(cfg.zones)} zonas)"),
            _label_panel(p_lines, f"M2 LSD+TopHat ({lsd_res.merged_count} seg, {lsd_res.elapsed_ms:.0f} ms)"),
        ])
        bot = np.hstack([
            _label_panel(p_props, f"M3 2 filas reales (asist.): {n_prop_a} PROPOSED | IoU med={mean_iou_a:.2f}"),
            _label_panel(
                p_diag,
                f"M5/M6 V:{v_report.counts_by_status['valid']} I:{v_report.counts_by_status['info']} "
                f"W:{v_report.counts_by_status['warning']} E:{v_report.counts_by_status['error']} | "
                f"Hull:{c_diag.spaces_inside_hull_ratio*100:.0f}%",
            ),
        ])
        panel = np.vstack([top, bot])
        panel_path = PANELS_DIR / f"{cam_id}_stage2_panel.png"
        cv2.imwrite(str(panel_path), panel)

        results["cameras"][cam_id] = {
            "resolution": list(res),
            "space_count": len(cfg.spaces),
            "zone_count": len(cfg.zones),
            "m5_validation": {
                "overall_status": v_report.overall_status.value,
                "counts_by_status": v_report.counts_by_status,
                "issue_count": len(v_report.issues),
            },
            "m6_calibration": {
                "calibration_point_count": c_diag.calibration_point_count,
                "validation_point_count": c_diag.validation_point_count,
                "hull_area_ratio_of_frame": round(c_diag.hull_area_ratio_of_frame, 3),
                "spaces_inside_hull_ratio": round(c_diag.spaces_inside_hull_ratio, 3),
                "max_val_reproj_px": c_diag.max_val_reproj_px,
                "camera_flags": [f.value for f in c_diag.camera_flags],
                "space_flag_counts": dict(
                    Counter(fl.value for sd in c_diag.space_diagnoses for fl in sd.flags)
                ),
            },
            "m2_line_comparison": {
                "lsd": {
                    "elapsed_ms": round(lsd_res.elapsed_ms, 1),
                    "raw_count": lsd_res.raw_count,
                    "merged_count": lsd_res.merged_count,
                    "edge_alignment_rate": round(lsd_align, 3),
                },
                "hough": {
                    "elapsed_ms": round(hough_res.elapsed_ms, 1),
                    "raw_count": hough_res.raw_count,
                    "merged_count": hough_res.merged_count,
                    "edge_alignment_rate": round(hough_align, 3),
                },
            },
            "m3_physical_rows": rows_eval,
            "m4_snap_guard": {
                "probes_tested": min(10, len(cfg.spaces)),
                "snaps_accepted": snap_hits,
                "unsafe_snaps_blocked": snap_guard_blocks,
            },
            "panel_path": str(panel_path),
        }

    # Prueba explícita de abstención sin evidencia visual.
    blank = np.full((360, 640, 3), 75, dtype=np.uint8)
    blank_lines = detect_parking_lines(blank, LineDetectorConfig(method="lsd"))
    abst = propose_row_from_band(
        camera_id="blank_test",
        resolution=(640, 360),
        front_rail_px=[(60.0, 120.0), (580.0, 120.0)],
        back_rail_px=[(60.0, 260.0), (580.0, 260.0)],
        line_result=blank_lines,
    )
    results["abstention_test"] = {
        "requires_user_intervention": abst.requires_user_intervention,
        "proposals_generated": len(abst.proposals),
        "reason": abst.intervention_reason,
    }

    integrity = verify_canonical_integrity(MANIFEST_PATH)
    results["totals"] = {
        "total_spaces_verified": integrity.total_spaces,
        "total_zones_verified": integrity.total_zones,
        "canonical_integrity_intact": integrity.is_intact,
        "physical_rows_evaluated": 12,
        "manual_row_spaces_evaluated": total_manual_row_spaces,
        "m5_counts_by_status": dict(val_counts_total),
        "m6_space_flag_counts": dict(cal_flag_counts_total),
        "m3_lines_only": dict(lines_only_tot),
        "m3_assisted_seed_and_count": dict(assisted_tot),
        "manual_clicks_est_total": manual_clicks_tot,
        "semiauto_clicks_assisted_est_total": semi_clicks_assisted_tot,
        "click_reduction_pct": round(
            (1.0 - semi_clicks_assisted_tot / max(1, manual_clicks_tot)) * 100.0, 1
        ),
        "m4_snap_probes": total_snap_tested,
        "m4_unsafe_snaps_blocked": total_snap_rejected_guard,
    }

    metrics_path = OUT_DIR / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results["totals"], indent=2, ensure_ascii=False))
    print(f"Métricas guardadas en: {metrics_path}")
    print(f"Paneles visuales en: {PANELS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
