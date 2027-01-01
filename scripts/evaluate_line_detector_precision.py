"""Evaluación comparativa Antes vs Después (Bloques 1 y 2) sobre las 6 cámaras reales.

No modifica ``data/configurations/`` ni ``videos parking/``.
Todas las salidas se escriben en ``outputs/stage2_line_precision_audit/``.
"""

from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.line_detector import LineDetectorConfig, detect_parking_lines
from app.geometry.line_filtering import (
    ConfidenceTier,
    LineFilterConfig,
    LineRejectionReason,
)
from app.geometry.parking_space import ValidationSeverity
from app.geometry.row_generator import propose_row_from_band
from app.geometry.versioning import verify_canonical_integrity
from app.visualization.geometry_viewer import (
    render_perspective_families_overlay,
    render_proposals_overlay,
    render_rejected_lines_overlay,
)
from scripts.evaluate_stage2_geometry import (
    PHYSICAL_ROWS,
    RAW_FRAMES,
    _extract_rails_from_ordered_row,
    _polygon_iou,
)

OUT_DIR = Path("outputs/stage2_line_precision_audit")
PANELS_DIR = OUT_DIR / "final_panels"
MANIFEST_PATH = Path("outputs/stage2_semiauto_geometry/backups/baseline_157_manifest.json")


def _ang_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _segment_metrics(segs, spaces, res):
    polys = []
    edges = []
    for sp in spaces:
        pts = sp.to_pixel_polygon(res)
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        polys.append(p)
        for i in range(len(pts)):
            p1, p2 = pts[i], pts[(i + 1) % len(pts)]
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 12.0:
                ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 180.0
                edges.append((LineString([p1, p2]), ang))
    parking_roi = unary_union(polys).buffer(18.0)

    tp = 0
    fp_in_roi = 0
    fp_out_roi = 0
    for s in segs:
        sl = LineString([s.p1_px, s.p2_px])
        matched = any(
            _ang_diff(s.angle_deg, ea) <= 8.0
            and (sl.distance(el) <= 12.0 or el.distance(Point(s.midpoint_px)) <= 12.0)
            for el, ea in edges
        )
        if matched:
            tp += 1
        elif parking_roi.covers(Point(s.midpoint_px)):
            fp_in_roi += 1
        else:
            fp_out_roi += 1
    return {
        "total": len(segs),
        "tp_aligned": tp,
        "fp_in_roi": fp_in_roi,
        "fp_out_roi": fp_out_roi,
    }


def _score_row(proposals, manual_polys):
    acc_dir = 0
    acc_min = 0
    rej = 0
    ious = []
    tiers = Counter()
    for p in proposals:
        tiers[p.confidence_tier.value] += 1
        pp = p.space.to_pixel_polygon(p.space.reference_resolution)
        best = max((_polygon_iou(pp, mp) for mp in manual_polys), default=0.0)
        ious.append(best)
        if best >= 0.65 and p.validation_severity != ValidationSeverity.ERROR:
            acc_dir += 1
        elif best >= 0.40:
            acc_min += 1
        else:
            rej += 1
    return {
        "proposals": len(proposals),
        "accept_without_edit": acc_dir,
        "accept_with_minor_edit": acc_min,
        "reject_or_redraw": rej,
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 3),
        "tiers": dict(tiers),
    }


def _panel_tile(img: np.ndarray, title: str, w: int = 800, h: int = 450) -> np.ndarray:
    r = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    cv2.rectangle(r, (0, 0), (w, 30), (18, 18, 18), -1)
    cv2.putText(r, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return r


def main() -> int:
    PANELS_DIR.mkdir(parents=True, exist_ok=True)

    base_fcfg = LineFilterConfig(
        enable_photometric_filter=False,
        enable_conservative_bridging=False,
        enable_perspective_families=False,
    )
    new_fcfg = LineFilterConfig(
        enable_photometric_filter=True,
        enable_conservative_bridging=True,
        enable_perspective_families=True,
    )

    report: dict[str, object] = {"cameras": {}, "totals": {}}
    base_seg_tot = Counter()
    new_seg_tot = Counter()
    rej_tot = Counter()
    base_lines_only_tot = Counter()
    new_lines_only_tot = Counter()
    new_assisted_tot = Counter()
    tier_tot = Counter()
    abst_new_lines_only = 0

    for cam_id, frame_rel in RAW_FRAMES.items():
        cfg = load_camera_geometry(Path("data/configurations") / f"{cam_id}_geometry.yaml")
        img = cv2.imread(frame_rel)
        if img is None:
            raise RuntimeError(f"No se pudo leer {frame_rel}")
        res = (img.shape[1], img.shape[0])
        spaces_by_id = {sp.space_id: sp for sp in cfg.spaces}

        # Comparativa detector de líneas: Antes (base sin filtro) vs Después (B1+B2)
        d_base = detect_parking_lines(img, LineDetectorConfig(method="lsd"), filter_config=base_fcfg)
        d_new = detect_parking_lines(
            img,
            LineDetectorConfig(method="lsd"),
            exclusion_zones=cfg.zones,
            filter_config=new_fcfg,
        )
        m_base = _segment_metrics(d_base.segments, cfg.spaces, res)
        m_new = _segment_metrics(d_new.segments, cfg.spaces, res)
        base_seg_tot.update(m_base)
        new_seg_tot.update(m_new)
        rej_counts = Counter(r.reason.value for r in d_new.rejected_segments)
        rej_tot.update(rej_counts)

        row_results = []
        vis_proposals = []
        vis_accepted_divs = []
        vis_rejected_divs = []
        vis_rails = []

        for row_name, id_list in PHYSICAL_ROWS[cam_id]:
            row_spaces = [spaces_by_id[sid] for sid in id_list if sid in spaces_by_id]
            f_rail, b_rail = _extract_rails_from_ordered_row(row_spaces, res)
            manual_polys = [sp.to_pixel_polygon(res) for sp in row_spaces]

            # Antes (solo líneas sobre detector base, sin filtrado B1/B2)
            r_base = propose_row_from_band(
                camera_id=cam_id, resolution=res, front_rail_px=f_rail, back_rail_px=b_rail,
                line_result=d_base, calibration=cfg.calibration, expected_count=None,
                dedup_iou_thresh=1.1, filter_cfg=base_fcfg,
            )
            sc_base = _score_row(r_base.proposals, manual_polys)

            # Después (solo líneas sobre detector B1+B2 + DP 1D)
            t0 = time.perf_counter()
            r_new_lo = propose_row_from_band(
                camera_id=cam_id, resolution=res, front_rail_px=f_rail, back_rail_px=b_rail,
                line_result=d_new, calibration=cfg.calibration, expected_count=None,
                dedup_iou_thresh=1.1, filter_cfg=new_fcfg,
            )
            ms_lo = (time.perf_counter() - t0) * 1000.0
            sc_new_lo = _score_row(r_new_lo.proposals, manual_polys)
            sc_new_lo["abstention"] = r_new_lo.requires_user_intervention
            sc_new_lo["dp_rejected"] = len(r_new_lo.rejected_dividers)
            sc_new_lo["elapsed_ms"] = round(ms_lo, 1)
            if r_new_lo.requires_user_intervention:
                abst_new_lines_only += 1

            # Después (asistido: 1 semilla + conteo)
            t1 = time.perf_counter()
            r_new_as = propose_row_from_band(
                camera_id=cam_id, resolution=res, front_rail_px=f_rail, back_rail_px=b_rail,
                line_result=d_new, seed_spaces=[row_spaces[0]], calibration=cfg.calibration,
                expected_count=len(row_spaces), dedup_iou_thresh=1.1, filter_cfg=new_fcfg,
            )
            ms_as = (time.perf_counter() - t1) * 1000.0
            sc_new_as = _score_row(r_new_as.proposals, manual_polys)
            sc_new_as["dp_rejected"] = len(r_new_as.rejected_dividers)
            sc_new_as["elapsed_ms"] = round(ms_as, 1)

            for k in ("proposals", "accept_without_edit", "accept_with_minor_edit", "reject_or_redraw"):
                base_lines_only_tot[k] += sc_base[k]
                new_lines_only_tot[k] += sc_new_lo[k]
                new_assisted_tot[k] += sc_new_as[k]
            tier_tot.update(sc_new_as["tiers"])

            vis_proposals.extend(r_new_lo.proposals)
            vis_accepted_divs.extend(r_new_lo.accepted_dividers_px)
            vis_rejected_divs.extend(r_new_lo.rejected_dividers)
            vis_rails.append((f_rail, b_rail))

            row_results.append({
                "row_name": row_name,
                "manual_spaces": len(row_spaces),
                "before_lines_only": sc_base,
                "after_lines_only": sc_new_lo,
                "after_assisted": sc_new_as,
            })

        # Panel visual 3x2 (6 vistas requeridas por el usuario)
        v1 = img.copy()
        for s in d_base.segments:
            cv2.line(v1, tuple(map(int, s.p1_px)), tuple(map(int, s.p2_px)), (0, 220, 255), 1, cv2.LINE_AA)

        v2 = img.copy()
        tmap = {
            ConfidenceTier.HIGH: (0, 235, 130),
            ConfidenceTier.MEDIUM: (0, 210, 255),
            ConfidenceTier.LOW: (0, 120, 255),
        }
        for s in d_new.segments:
            cv2.line(v2, tuple(map(int, s.p1_px)), tuple(map(int, s.p2_px)), tmap[s.confidence_tier], 2 if s.confidence_tier == ConfidenceTier.HIGH else 1, cv2.LINE_AA)

        all_rej = [*d_new.rejected_segments, *vis_rejected_divs]
        v3 = render_rejected_lines_overlay(img, all_rej)
        v4 = render_perspective_families_overlay(img, list(d_new.segments), list(d_new.families))

        v5 = img.copy()
        for f_r, b_r in vis_rails:
            cv2.polylines(v5, [np.asarray([(int(x), int(y)) for x, y in f_r], dtype=np.int32)], False, (0, 255, 255), 2)
            cv2.polylines(v5, [np.asarray([(int(x), int(y)) for x, y in b_r], dtype=np.int32)], False, (0, 200, 255), 2)
        for p1, p2 in vis_accepted_divs:
            cv2.line(v5, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), (0, 255, 120), 2, cv2.LINE_AA)
        for rd in vis_rejected_divs:
            cv2.line(v5, (int(rd.p1_px[0]), int(rd.p1_px[1])), (int(rd.p2_px[0]), int(rd.p2_px[1])), (0, 0, 255), 2, cv2.LINE_AA)

        v6 = render_proposals_overlay(img, list(vis_proposals), res)

        grid = np.vstack([
            np.hstack([
                _panel_tile(v1, f"1. Antes: {m_base['total']} seg (TP={m_base['tp_aligned']}, FP_in={m_base['fp_in_roi']})"),
                _panel_tile(v2, f"2. Aceptados B1+B2: {m_new['total']} seg (TP={m_new['tp_aligned']}, FP_in={m_new['fp_in_roi']})"),
            ]),
            np.hstack([
                _panel_tile(v3, f"3. Descartes ({len(all_rej)}): rojo=grieta, nar=escalon, mag=zona, cian=DP"),
                _panel_tile(v4, f"4. Familias proyectivas P^2 ({len(d_new.families)} familias)"),
            ]),
            np.hstack([
                _panel_tile(v5, f"5. Divisores DP: verde={len(vis_accepted_divs)}, rojo={len(vis_rejected_divs)} rech."),
                _panel_tile(v6, f"6. Propuestas PROPOSED ({len(vis_proposals)}) [H/M/L]"),
            ]),
        ])
        panel_path = PANELS_DIR / f"{cam_id}_precision_panel.png"
        cv2.imwrite(str(panel_path), grid)

        report["cameras"][cam_id] = {
            "resolution": list(res),
            "before_segments": m_base,
            "after_segments": m_new,
            "elapsed_ms_before": round(d_base.elapsed_ms, 1),
            "elapsed_ms_after": round(d_new.elapsed_ms, 1),
            "families_count": len(d_new.families),
            "rejected_by_reason": dict(rej_counts),
            "rows": row_results,
            "panel_path": str(panel_path),
        }

    integrity = verify_canonical_integrity(MANIFEST_PATH)
    stage2_baseline_path = Path("outputs/stage2_semiauto_geometry/evaluation_metrics.json")
    stage2_baseline_totals = {}
    if stage2_baseline_path.is_file():
        s2_data = json.loads(stage2_baseline_path.read_text(encoding="utf-8"))
        stage2_baseline_totals = {
            "m3_lines_only": s2_data.get("totals", {}).get("m3_lines_only", {}),
            "m3_assisted_seed_and_count": s2_data.get("totals", {}).get("m3_assisted_seed_and_count", {}),
        }

    report["totals"] = {
        "canonical_integrity_intact": integrity.is_intact,
        "total_spaces_verified": integrity.total_spaces,
        "total_zones_verified": integrity.total_zones,
        "stage2_original_baseline": stage2_baseline_totals,
        "before_segments": dict(base_seg_tot),
        "after_segments": dict(new_seg_tot),
        "rejected_by_reason": dict(rej_tot),
        "before_lines_only_dp_ablation": dict(base_lines_only_tot),
        "after_lines_only": dict(new_lines_only_tot),
        "after_lines_only_abstentions": abst_new_lines_only,
        "after_assisted": dict(new_assisted_tot),
        "after_assisted_tiers": dict(tier_tot),
    }

    out_json = OUT_DIR / "before_after_metrics.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report["totals"], indent=2, ensure_ascii=False))
    print(f"Métricas: {out_json}")
    print(f"Paneles: {PANELS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
