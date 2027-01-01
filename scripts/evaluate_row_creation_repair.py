"""Evaluación comparativa R6: genera paneles de 9 vistas y ANTES vs DESPUÉS para 7 cámaras."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.geometry.assistant_session import AssistantSession, AssistantStage
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.line_filtering import LineRejectionReason
from app.geometry.row_detector import RowReadinessStatus

OUT_DIR = Path("outputs/row_creation_repair")
BEFORE_DIR = OUT_DIR / "before"
PANELS_DIR = OUT_DIR / "panels"
ARTIFACT_DIR = Path(
    r"C:\Users\User\.gemini\antigravity\brain\44003b0e-c7c9-41bf-9168-77d352370d32"
)
VIDEOS_DIR = Path("videos parking/videos parking")
CONFIG_DIR = Path("data/configurations")

CAMERAS: list[tuple[str, Path | None]] = [
    ("parking_005", CONFIG_DIR / "parking_005_geometry.yaml"),
    ("parking_006", CONFIG_DIR / "parking_006_geometry.yaml"),
    ("parking_007", CONFIG_DIR / "parking_007_geometry.yaml"),
    ("parking_008", CONFIG_DIR / "parking_008_geometry.yaml"),
    ("parking_009", CONFIG_DIR / "parking_009_geometry.yaml"),
    ("parking_010", CONFIG_DIR / "parking_010_geometry.yaml"),
    ("parking_022", Path("outputs/stage4_ux_redesign/drafts/parking_022_draft.yaml")),
]

_REJ_COLORS = {
    LineRejectionReason.OUTSIDE_SEARCH_ROI: (110, 110, 110),
    LineRejectionReason.INSIDE_EXCLUDED_GROUND_ZONE: (200, 90, 200),
    LineRejectionReason.DARK_CRACK_OR_JOINT: (40, 40, 235),
    LineRejectionReason.ASYMMETRIC_STEP_EDGE: (30, 155, 255),
    LineRejectionReason.TOO_SHORT_AFTER_CLIP: (140, 140, 140),
    LineRejectionReason.INCOMPATIBLE_PERSPECTIVE_FAMILY: (255, 190, 60),
    LineRejectionReason.CONTEXTUAL_ROW_REJECTION: (0, 210, 255),
}

_FAM_COLORS = [
    (255, 180, 50),
    (80, 235, 120),
    (120, 120, 255),
    (235, 100, 220),
]


def _find_video(camera_id: str) -> Path | None:
    for ext in (".mp4", ".avi", ".mov", ".mkv"):
        cand = VIDEOS_DIR / f"{camera_id}{ext}"
        if cand.is_file():
            return cand
    return None


def _tile(img: np.ndarray, title: str, tw: int = 560, th: int = 330) -> np.ndarray:
    resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.rectangle(resized, (0, 0), (tw, 28), (16, 20, 28), -1)
    cv2.putText(
        resized,
        title,
        (9, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 245, 252),
        1,
        cv2.LINE_AA,
    )
    return resized


def main() -> int:
    PANELS_DIR.mkdir(parents=True, exist_ok=True)
    before_path = OUT_DIR / "baseline_before_metrics.json"
    before_by_id = {}
    if before_path.is_file():
        for rec in json.loads(before_path.read_text(encoding="utf-8")):
            before_by_id[rec["camera_id"]] = rec

    comparison: list[dict] = []

    for cid, yaml_path in CAMERAS:
        vpath = _find_video(cid)
        if vpath is None:
            continue
        cap = cv2.VideoCapture(str(vpath))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            continue

        zones = ()
        ref_spaces = []
        if yaml_path is not None and yaml_path.is_file():
            geom = load_camera_geometry(yaml_path)
            zones = tuple(geom.zones)
            ref_spaces = list(geom.spaces)

        t0 = time.perf_counter()
        session = AssistantSession(
            reference_image=frame,
            camera_id=cid,
            output_yaml=PANELS_DIR / f"{cid}_after_draft.yaml",
            initial_zones=zones,
            draft_dir=PANELS_DIR,
        )
        session.go_to_stage(AssistantStage.STAGE_2_CALIBRATION)
        session.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        lr = session.line_result
        rd = session.row_detection
        res = session.resolution
        roi_pts = session.search_roi.to_pixel_polygon(res) if session.search_roi else []

        # --- 9 vistas diagnósticas ---
        v1 = frame.copy()

        v2 = frame.copy()
        if roi_pts:
            cv2.polylines(v2, [np.asarray(roi_pts, dtype=np.int32)], True, (255, 220, 40), 3, cv2.LINE_AA)
        for z in zones:
            zpts = np.asarray(z.to_pixel_polygon(res), dtype=np.int32)
            cv2.polylines(v2, [zpts], True, (70, 90, 240), 2, cv2.LINE_AA)

        v3 = frame.copy()
        for seg in lr.segments:
            cv2.line(v3, (int(seg.p1_px[0]), int(seg.p1_px[1])), (int(seg.p2_px[0]), int(seg.p2_px[1])), (255, 200, 60), 1, cv2.LINE_AA)

        v4 = frame.copy()
        for rseg in lr.rejected_segments:
            col = _REJ_COLORS.get(rseg.reason, (120, 120, 120))
            cv2.line(v4, (int(rseg.p1_px[0]), int(rseg.p1_px[1])), (int(rseg.p2_px[0]), int(rseg.p2_px[1])), col, 1, cv2.LINE_AA)

        v5 = frame.copy()
        for seg in lr.segments:
            col = _FAM_COLORS[seg.family_id % len(_FAM_COLORS)] if seg.family_id >= 0 else (120, 120, 120)
            cv2.line(v5, (int(seg.p1_px[0]), int(seg.p1_px[1])), (int(seg.p2_px[0]), int(seg.p2_px[1])), col, 2, cv2.LINE_AA)

        v6 = frame.copy()
        for r in (rd.rows if rd else ()):
            cv2.line(v6, (int(r.front_rail_px[0][0]), int(r.front_rail_px[0][1])), (int(r.front_rail_px[1][0]), int(r.front_rail_px[1][1])), (80, 240, 120), 3, cv2.LINE_AA)
            cv2.line(v6, (int(r.back_rail_px[0][0]), int(r.back_rail_px[0][1])), (int(r.back_rail_px[1][0]), int(r.back_rail_px[1][1])), (255, 190, 50), 3, cv2.LINE_AA)

        v7 = frame.copy()
        for r in (rd.rows if rd else ()):
            if r.row_generation:
                for pf, pb in r.row_generation.accepted_dividers_px:
                    cv2.line(v7, (int(pf[0]), int(pf[1])), (int(pb[0]), int(pb[1])), (80, 240, 120), 2, cv2.LINE_AA)
                for rej_d in r.row_generation.rejected_dividers:
                    cv2.line(v7, (int(rej_d.p1_px[0]), int(rej_d.p1_px[1])), (int(rej_d.p2_px[0]), int(rej_d.p2_px[1])), (50, 60, 240), 1, cv2.LINE_AA)

        v8 = frame.copy()
        for r in (rd.rows if rd else ()):
            col = (
                (75, 225, 110)
                if r.readiness == RowReadinessStatus.READY_TO_ACCEPT
                else ((55, 195, 255) if r.readiness == RowReadinessStatus.NEEDS_REVIEW else (80, 80, 230))
            )
            band = np.asarray([r.front_rail_px[0], r.front_rail_px[1], r.back_rail_px[1], r.back_rail_px[0]], dtype=np.int32)
            ov = v8.copy()
            cv2.fillPoly(ov, [band], col)
            cv2.addWeighted(ov, 0.25, v8, 0.75, 0.0, v8)
            cv2.polylines(v8, [band], True, col, 2, cv2.LINE_AA)
            cx, cy = int(np.mean(band[:, 0])), int(np.mean(band[:, 1]))
            cv2.putText(v8, f"{r.row_id} ({r.estimated_stall_count})", (cx - 28, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        v9 = frame.copy()
        # Referencia operativa manual (trazo fino gris) + propuestas nuevas (verde/ámbar)
        for sp in ref_spaces:
            pts = np.asarray(sp.to_pixel_polygon(res), dtype=np.int32)
            cv2.polylines(v9, [pts], True, (200, 200, 200), 1, cv2.LINE_AA)
        for r in (rd.rows if rd else ()):
            col = (75, 225, 110) if r.readiness == RowReadinessStatus.READY_TO_ACCEPT else (55, 195, 255)
            for p in r.proposals:
                pts = np.asarray(p.space.to_pixel_polygon(res), dtype=np.int32)
                cv2.polylines(v9, [pts], True, col, 2, cv2.LINE_AA)

        row1 = np.hstack([_tile(v1, "1. Original"), _tile(v2, "2. Auto-ROI + GroundZones"), _tile(v3, f"3. Segmentos ({len(lr.segments)})")])
        row2 = np.hstack([_tile(v4, f"4. Descartados ({len(lr.rejected_segments)})"), _tile(v5, f"5. Familias ({len(lr.families)})"), _tile(v6, "6. Rieles de filas")])
        row3 = np.hstack([_tile(v7, "7. Divisores acept./desc."), _tile(v8, f"8. Filas ({len(rd.rows) if rd else 0})"), _tile(v9, "9. Espacios vs. ref.")])
        panel_9 = np.vstack([row1, row2, row3])
        p9_path = PANELS_DIR / f"{cid}_9view_panel.png"
        cv2.imwrite(str(p9_path), panel_9)

        # Comparativo ANTES vs DESPUÉS
        before_img_path = BEFORE_DIR / f"{cid}_before_rows.png"
        if before_img_path.is_file():
            b_img = cv2.imread(str(before_img_path))
            if b_img is not None:
                comp = np.hstack([_tile(b_img, f"{cid} — ANTES", 680, 410), _tile(v8, f"{cid} — DESPUES", 680, 410)])
                cv2.imwrite(str(PANELS_DIR / f"{cid}_before_vs_after.png"), comp)

        if cid in ("parking_006", "parking_007", "parking_022"):
            shutil.copy2(p9_path, ARTIFACT_DIR / f"r6_{cid}_9view.png")
            bva = PANELS_DIR / f"{cid}_before_vs_after.png"
            if bva.is_file():
                shutil.copy2(bva, ARTIFACT_DIR / f"r6_{cid}_before_vs_after.png")

        roi_y_min = min((p[1] for p in roi_pts), default=0.0) / session.height
        roi_y_max = max((p[1] for p in roi_pts), default=float(session.height)) / session.height
        after_rows = len(rd.rows) if rd else 0
        after_ready = sum(1 for r in (rd.rows if rd else ()) if r.readiness == RowReadinessStatus.READY_TO_ACCEPT)
        after_stalls = sum(r.estimated_stall_count for r in (rd.rows if rd else ()))
        after_obs = sum(r.observed_divider_count for r in (rd.rows if rd else ()))
        after_inf = sum(r.inferred_divider_count for r in (rd.rows if rd else ()))

        bef = before_by_id.get(cid, {})
        item = {
            "camera_id": cid,
            "ref_spaces": len(ref_spaces),
            "before": {
                "kept_segments": bef.get("kept_segments"),
                "rejected_segments": bef.get("rejected_segments"),
                "roi_y": bef.get("roi_y_norm_range"),
                "rows": bef.get("rows_proposed"),
                "ready_rows": bef.get("rows_ready"),
                "stalls": bef.get("total_stalls"),
                "elapsed_ms": bef.get("elapsed_ms"),
            },
            "after": {
                "kept_segments": len(lr.segments),
                "rejected_segments": len(lr.rejected_segments),
                "roi_y": [round(roi_y_min, 3), round(roi_y_max, 3)],
                "rows": after_rows,
                "ready_rows": after_ready,
                "stalls": after_stalls,
                "obs_div": after_obs,
                "inf_div": after_inf,
                "elapsed_ms": round(elapsed_ms, 1),
            },
        }
        comparison.append(item)
        print(
            f"[R6] {cid}: rows {bef.get('rows_proposed')}->{after_rows} | "
            f"stalls {bef.get('total_stalls')}->{after_stalls} (ref={len(ref_spaces)}) | "
            f"rej {bef.get('rejected_segments')}->{len(lr.rejected_segments)} | "
            f"roi_y {bef.get('roi_y_norm_range')}->{item['after']['roi_y']} | {elapsed_ms:.0f}ms"
        )

    (OUT_DIR / "comparison_metrics.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Saved outputs/row_creation_repair/comparison_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
