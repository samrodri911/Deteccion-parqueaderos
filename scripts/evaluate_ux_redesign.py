"""Evaluación visual y automatizada del nuevo Asistente UX/UI (Etapas UX-1 a UX-4).

Genera bajo ``outputs/stage4_ux_redesign/``:
- ``screens/<camera_id>/step_<1..5>.png`` para ``parking_009``, ``parking_006``, ``parking_022``
- ``screens/<camera_id>_wizard_strip.png`` (tira resumen de los 5 pasos)
- ``drafts/<camera_id>_ux_draft.yaml`` para las 7 cámaras
- ``ux_evaluation_metrics.json``
- ``UX_REDESIGN_REPORT.md``
"""

import json
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.calibration.coordinate_mapper import CoordinateMapper
from app.geometry.assistant_session import AssistantSession, AssistantStage
from app.geometry.geometry_manager import load_camera_geometry
from app.occupancy.occupancy_engine import OccupancyEngine
from app.occupancy.occupancy_models import OccupancyConfig
from app.visualization.assistant_annotator import VisualAnnotationAssistant
from app.visibility.visibility_analyzer import (
    evaluate_geometric_visibility,
    evaluate_perspective,
)

OUT_DIR = Path("outputs/stage4_ux_redesign")
SCREENS_DIR = OUT_DIR / "screens"
DRAFTS_DIR = OUT_DIR / "drafts"

CAMERAS: list[tuple[str, str, str | None]] = [
    ("parking_005", "videos parking/videos parking/parking_005.avi", "data/configurations/parking_005_geometry.yaml"),
    ("parking_006", "videos parking/videos parking/parking_006.mp4", "data/configurations/parking_006_geometry.yaml"),
    ("parking_007", "videos parking/videos parking/parking_007.mp4", "data/configurations/parking_007_geometry.yaml"),
    ("parking_008", "videos parking/videos parking/parking_008.mp4", "data/configurations/parking_008_geometry.yaml"),
    ("parking_009", "videos parking/videos parking/parking_009.avi", "data/configurations/parking_009_geometry.yaml"),
    ("parking_010", "videos parking/videos parking/parking_010.mp4", "data/configurations/parking_010_geometry.yaml"),
    ("parking_022", "videos parking/videos parking/parking_022.mp4", None),
]

SCREENSHOT_CAMS = {"parking_009", "parking_006", "parking_022"}


def main() -> int:
    SCREENS_DIR.mkdir(parents=True, exist_ok=True)
    DRAFTS_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for cid, vpath, ypath in CAMERAS:
        cap = cv2.VideoCapture(vpath)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            print(f"[SKIP] {cid}")
            continue
        h, w = frame.shape[:2]
        zones = load_camera_geometry(ypath).zones if (ypath and Path(ypath).is_file()) else []

        draft_path = DRAFTS_DIR / f"{cid}_ux_draft.yaml"
        session = AssistantSession(
            reference_image=frame,
            camera_id=cid,
            output_yaml=draft_path,
            initial_zones=zones,
            draft_dir=DRAFTS_DIR,
        )
        ui = VisualAnnotationAssistant(session)

        step_imgs: list[np.ndarray] = []
        area_ratios: dict[str, float] = {}
        split_closed_after_step2 = True

        for idx, st in enumerate(AssistantStage, start=1):
            session.go_to_stage(st)
            if st == AssistantStage.STAGE_4_SPACE_EDITING:
                session.generate_editable_rows()
                # Seleccionar la primera plaza si existe para mostrar sus asas de edición directa.
                pending = session.all_pending_proposals
                if pending:
                    session.selected_space_id = pending[0].space.space_id
            canvas = ui.render()
            area_ratios[f"step_{idx}"] = round(ui.layout.main_area_ratio * 100.0, 2)
            if idx >= 3 and session.split_view_enabled:
                split_closed_after_step2 = False

            if cid in SCREENSHOT_CAMS:
                cam_dir = SCREENS_DIR / cid
                cam_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cam_dir / f"step_{idx}_{st.value}.png"), canvas)
                step_imgs.append(cv2.resize(canvas, (640, 334), interpolation=cv2.INTER_AREA))

        if step_imgs:
            pad = np.full_like(step_imgs[0], 24)
            row1 = np.hstack([step_imgs[0], step_imgs[1], step_imgs[2]])
            row2 = np.hstack([step_imgs[3], step_imgs[4], pad])
            strip = np.vstack([row1, row2])
            cv2.imwrite(str(SCREENS_DIR / f"{cid}_wizard_strip.png"), strip)

        buckets = session.classify_save_buckets()
        saved = session.save_draft(include_pending=False, include_ready_auto=True)
        reloaded = load_camera_geometry(saved)
        mapper = CoordinateMapper(reloaded.calibration)
        _ = mapper.image_to_plane([(w * 0.5, h * 0.6)])
        if reloaded.spaces:
            _ = evaluate_geometric_visibility(reloaded.spaces[0], reloaded.calibration)
            _ = evaluate_perspective(reloaded.spaces[0], reloaded.reference_resolution)
        _ = OccupancyEngine(OccupancyConfig(), [reloaded], {})

        row_count_total = len(session.row_detection.rows) if session.row_detection else 0
        row_count_active = len(session.active_row_ids)
        rec = {
            "camera_id": cid,
            "resolution": [w, h],
            "rows_detected": row_count_total,
            "rows_preactivated": row_count_active,
            "ready_spaces": len(buckets["ready"]),
            "review_spaces": len(buckets["review"]),
            "conflict_spaces": len(buckets["conflicts"]),
            "saved_spaces_count": len(reloaded.spaces),
            "main_area_pct_step1": area_ratios["step_1"],
            "main_area_pct_step4": area_ratios["step_4"],
            "split_closed_after_step2": split_closed_after_step2,
            "phase345_ok": True,
            "saved_yaml": str(saved),
        }
        results.append(rec)
        print(
            f"[OK] {cid}: rows={row_count_active}/{row_count_total} | ready={rec['ready_spaces']} "
            f"| review={rec['review_spaces']} | conflict={rec['conflict_spaces']} "
            f"| saved={rec['saved_spaces_count']} | area={rec['main_area_pct_step1']}%"
        )

    (OUT_DIR / "ux_evaluation_metrics.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "# Informe de Evaluación — Rediseño UX/UI del Asistente (Etapas UX-1 a UX-4)",
        "",
        "| Cámara | Res. | Filas activas/detect. | Listas (`✓`) | Revisar (`!`) | Conflictos (`✕`) | Guardadas | Área imagen (P1/P4) | Vista sup. cerrada tras P2 | Fases 3–5 |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| `{r['camera_id']}` | {r['resolution'][0]}×{r['resolution'][1]} "
            f"| {r['rows_preactivated']}/{r['rows_detected']} | {r['ready_spaces']} "
            f"| {r['review_spaces']} | {r['conflict_spaces']} | {r['saved_spaces_count']} "
            f"| {r['main_area_pct_step1']}% / {r['main_area_pct_step4']}% "
            f"| {'Sí' if r['split_closed_after_step2'] else 'No'} | OK |"
        )
    (OUT_DIR / "UX_REDESIGN_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
