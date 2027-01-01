"""Construye la muestra representativa (18 fotogramas en las 6 cámaras) y láminas neutras.

Las láminas generadas en ``outputs/precision_diagnostics/ground_truth/reference_sheets/``
muestran únicamente el fotograma original con contornos blancos finos e IDs de espacio,
SIN predicciones de YOLO, SIN estados de Fase 5 y SIN colores de ocupación.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.spatial_analyzer import polygon_center

CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
VIDEOS_DIR = PROJECT_ROOT / "videos parking" / "videos parking"
GT_DIR = PROJECT_ROOT / "outputs" / "precision_diagnostics" / "ground_truth"
SHEETS_DIR = GT_DIR / "reference_sheets"
RAW_FRAMES_DIR = GT_DIR / "raw_frames"

SAMPLE_FRAMES: dict[str, tuple[str, list[int]]] = {
    "parking_005": ("parking_005.avi", [60, 750, 1470]),
    "parking_006": ("parking_006.mp4", [100, 325, 550, 1150]),
    "parking_007": ("parking_007.mp4", [45, 450, 870]),
    "parking_008": ("parking_008.mp4", [150, 810, 1650]),
    "parking_009": ("parking_009.avi", [30, 132]),
    "parking_010": ("parking_010.mp4", [24, 96, 184]),
}


def _draw_neutral_sheet(image: np.ndarray, spaces: list, cam_id: str, frame_id: int, ts_s: float) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for sp in spaces:
        pts = np.asarray([(int(round(x)), int(round(y))) for x, y in sp.to_pixel_polygon((w, h))], dtype=np.int32)
        cv2.polylines(canvas, [pts], isClosed=True, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
        cx, cy = polygon_center(sp.to_pixel_polygon((w, h)))
        label = sp.space_id
        font_scale = 0.36 if w < 1000 else 0.44
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        tx = max(2, min(w - tw - 2, int(round(cx - tw / 2))))
        ty = max(th + 2, min(h - 2, int(round(cy + th / 2))))
        cv2.rectangle(canvas, (tx - 1, ty - th - 1), (tx + tw + 1, ty + 2), (0, 0, 0), -1)
        cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 0), 1, cv2.LINE_AA)
    header = np.full((30, w, 3), (20, 20, 20), dtype=np.uint8)
    cv2.putText(
        header,
        f"REFERENCIA NEUTRA (SIN PREDICCIONES) | {cam_id} | frame={frame_id} | t={ts_s:.2f}s | espacios={len(spaces)}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52 if w >= 1000 else 0.40,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack((header, canvas))


def main() -> None:
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    template_entries: list[dict] = []

    for cam_id, (video_name, frame_ids) in SAMPLE_FRAMES.items():
        video_path = VIDEOS_DIR / video_name
        geom = load_camera_geometry(CONFIG_DIR / f"{cam_id}_geometry.yaml")
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        try:
            for fid in frame_ids:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
                ok, frame = cap.read()
                if not ok or frame is None:
                    print(f"[WARN] {cam_id} frame={fid} no pudo leerse")
                    continue
                ts_s = round(fid / fps, 3)
                raw_path = RAW_FRAMES_DIR / f"{cam_id}_f{fid:04d}.png"
                sheet_path = SHEETS_DIR / f"{cam_id}_f{fid:04d}_neutral.png"
                cv2.imwrite(str(raw_path), frame)
                sheet = _draw_neutral_sheet(frame, geom.spaces, cam_id, fid, ts_s)
                cv2.imwrite(str(sheet_path), sheet)
                manifest.append({
                    "camera_id": cam_id,
                    "video_name": video_name,
                    "frame_id": fid,
                    "timestamp_s": ts_s,
                    "declared_fps": round(fps, 3),
                    "resolution": list(geom.reference_resolution),
                    "spaces_count": len(geom.spaces),
                    "raw_frame": str(raw_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                    "neutral_sheet": str(sheet_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                })
                for sp in geom.spaces:
                    template_entries.append({
                        "camera_id": cam_id,
                        "video_name": video_name,
                        "frame_id": fid,
                        "timestamp_s": ts_s,
                        "space_id": sp.space_id,
                        "manual_status": None,
                        "space_visibility": None,
                        "has_occlusion": None,
                        "vehicles_present_description": "",
                        "scenario_tag": "",
                        "annotator": "",
                        "notes": "",
                    })
                print(f"SHEET {cam_id} f={fid:04d} (t={ts_s:.2f}s) -> {sheet_path.name}")
        finally:
            cap.release()

    (GT_DIR / "sample_manifest.json").write_text(
        json.dumps({"total_frames": len(manifest), "total_space_frame_pairs": len(template_entries), "frames": manifest}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (GT_DIR / "unlabeled_sample_template.json").write_text(
        json.dumps({
            "instructions": (
                "Completar manual_status con 'FREE', 'OCCUPIED' o 'UNKNOWN' inspeccionando únicamente "
                "reference_sheets/ o con scripts/label_ground_truth.py. NO derivar etiquetas de predicciones."
            ),
            "annotations": template_entries,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"DONE: {len(manifest)} láminas neutras, {len(template_entries)} pares (frame, espacio) en plantilla.")


if __name__ == "__main__":
    main()
