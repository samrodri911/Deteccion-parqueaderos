"""Captura métricas y vistas ANTES de las correcciones R1-R7 en las 7 cámaras reales."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.geometry.assistant_session import AssistantSession, AssistantStage
from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.row_detector import RowReadinessStatus
from app.geometry.versioning import verify_canonical_integrity

OUT_DIR = Path("outputs/row_creation_repair")
BEFORE_DIR = OUT_DIR / "before"
MANIFEST_PATH = Path("outputs/stage2_semiauto_geometry/backups/baseline_157_manifest.json")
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


def _find_video(camera_id: str) -> Path | None:
    for ext in (".mp4", ".avi", ".mov", ".mkv"):
        cand = VIDEOS_DIR / f"{camera_id}{ext}"
        if cand.is_file():
            return cand
    return None


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BEFORE_DIR.mkdir(parents=True, exist_ok=True)

    integrity = verify_canonical_integrity(MANIFEST_PATH)
    (OUT_DIR / "integrity_manifest_check_before.json").write_text(
        json.dumps(
            {
                "manifest_path": str(integrity.manifest_path),
                "is_intact": integrity.is_intact,
                "checked_files": integrity.checked_files,
                "total_spaces": integrity.total_spaces,
                "total_zones": integrity.total_zones,
                "violations": list(integrity.violations),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert integrity.is_intact, f"Integridad canónica rota: {integrity.violations}"

    records: list[dict] = []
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
        ref_spaces = 0
        if yaml_path is not None and yaml_path.is_file():
            geom = load_camera_geometry(yaml_path)
            zones = tuple(geom.zones)
            ref_spaces = len(geom.spaces)

        t0 = time.perf_counter()
        session = AssistantSession(
            reference_image=frame,
            camera_id=cid,
            output_yaml=BEFORE_DIR / f"{cid}_before_tmp.yaml",
            initial_zones=zones,
            draft_dir=BEFORE_DIR,
        )
        session.go_to_stage(AssistantStage.STAGE_2_CALIBRATION)
        session.go_to_stage(AssistantStage.STAGE_3_ROW_DETECTION)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        lr = session.line_result
        rd = session.row_detection
        roi_pts = session.search_roi.to_pixel_polygon(session.resolution) if session.search_roi else []
        roi_y_min = min((p[1] for p in roi_pts), default=0.0)
        roi_y_max = max((p[1] for p in roi_pts), default=float(session.height))

        rows_data = []
        total_stalls = 0
        total_obs_div = 0
        total_inf_div = 0
        ready_rows = 0
        if rd is not None:
            for r in rd.rows:
                total_stalls += r.estimated_stall_count
                total_obs_div += r.observed_divider_count
                total_inf_div += r.inferred_divider_count
                if r.readiness == RowReadinessStatus.READY_TO_ACCEPT:
                    ready_rows += 1
                rows_data.append(
                    {
                        "row_id": r.row_id,
                        "readiness": r.readiness.value,
                        "active": r.row_id in session.active_row_ids,
                        "stalls": r.estimated_stall_count,
                        "obs_div": r.observed_divider_count,
                        "inf_div": r.inferred_divider_count,
                        "front_rail_px": [list(p) for p in r.front_rail_px],
                        "back_rail_px": [list(p) for p in r.back_rail_px],
                    }
                )

        # Guardar imagen visual "ANTES" de filas detectadas + ROI
        vis = frame.copy()
        if roi_pts:
            cv2.polylines(vis, [np.asarray(roi_pts, dtype=np.int32)], True, (255, 220, 40), 2, cv2.LINE_AA)
        for r in (rd.rows if rd else ()):
            col = (
                (75, 225, 110)
                if r.readiness == RowReadinessStatus.READY_TO_ACCEPT
                else ((55, 195, 255) if r.readiness == RowReadinessStatus.NEEDS_REVIEW else (80, 80, 230))
            )
            band = np.asarray([r.front_rail_px[0], r.front_rail_px[1], r.back_rail_px[1], r.back_rail_px[0]], dtype=np.int32)
            ov = vis.copy()
            cv2.fillPoly(ov, [band], col)
            cv2.addWeighted(ov, 0.25, vis, 0.75, 0.0, vis)
            cv2.polylines(vis, [band], True, col, 2, cv2.LINE_AA)
            cx = int(np.mean(band[:, 0]))
            cy = int(np.mean(band[:, 1]))
            cv2.putText(vis, f"{r.row_id} ({r.estimated_stall_count})", (cx - 26, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(BEFORE_DIR / f"{cid}_before_rows.png"), vis)

        rec = {
            "camera_id": cid,
            "resolution": list(session.resolution),
            "ref_spaces": ref_spaces,
            "raw_segments": lr.raw_count,
            "kept_segments": len(lr.segments),
            "rejected_segments": len(lr.rejected_segments),
            "families": len(lr.families),
            "roi_y_norm_range": [round(roi_y_min / session.height, 3), round(roi_y_max / session.height, 3)],
            "cal_abstained": bool(session.calibration_grid.abstained) if session.calibration_grid else True,
            "rows_proposed": len(rows_data),
            "rows_ready": ready_rows,
            "rows_active": len(session.active_row_ids),
            "total_stalls": total_stalls,
            "total_obs_div": total_obs_div,
            "total_inf_div": total_inf_div,
            "elapsed_ms": round(elapsed_ms, 1),
            "rows": rows_data,
        }
        records.append(rec)
        print(
            f"[BEFORE] {cid}: segs={len(lr.segments)} (rej={len(lr.rejected_segments)}) "
            f"fams={len(lr.families)} roi_y={rec['roi_y_norm_range']} "
            f"rows={len(rows_data)} (ready={ready_rows}) stalls={total_stalls} "
            f"obs_div={total_obs_div} inf_div={total_inf_div} {elapsed_ms:.0f}ms"
        )

    (OUT_DIR / "baseline_before_metrics.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Saved baseline_before_metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
