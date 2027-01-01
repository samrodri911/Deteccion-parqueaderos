"""Herramienta interactiva ligera (OpenCV) para etiquetar ground truth manualmente.

Muestra únicamente el fotograma original y los contornos de los espacios (SIN
predicciones del sistema). Permite ampliar ``verified_reference_labels.json``.

Controles:
  - Clic izquierdo sobre un espacio: seleccionarlo.
  - N / P o Tab: siguiente / anterior espacio.
  - F: marcar FREE   | O: marcar OCCUPIED   | U: marcar UNKNOWN
  - C: alternar has_occlusion (sí/no)
  - V: ciclar visibilidad (full -> partial -> occluded -> distant_low_res)
  - S: guardar cambios en verified_reference_labels.json
  - Q / ESC: salir (guarda si se presiona S antes)

Uso:
  .\.venv\Scripts\python.exe scripts\label_ground_truth.py --camera parking_006 --frame 100
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.geometry.geometry_manager import load_camera_geometry
from app.geometry.spatial_analyzer import polygon_center

CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
GT_DIR = PROJECT_ROOT / "outputs" / "precision_diagnostics" / "ground_truth"
LABELS_FILE = GT_DIR / "verified_reference_labels.json"
VIS_OPTIONS = ("full", "partial", "occluded", "distant_low_res")

_COLORS = {
    "FREE": (60, 210, 90),
    "OCCUPIED": (60, 70, 235),
    "UNKNOWN": (40, 200, 245),
    None: (220, 220, 220),
}


def _load_labels() -> dict:
    if LABELS_FILE.is_file():
        return json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    return {
        "note": "Etiquetas verificadas manualmente por inspección directa de fotogramas crudos.",
        "annotations": [],
    }


def _save_labels(payload: dict) -> None:
    LABELS_FILE.parent.mkdir(parents=True, exist_ok=True)
    LABELS_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Etiquetador manual de ground truth (sin predicciones).")
    parser.add_argument("--camera", required=True, help="Ej. parking_006")
    parser.add_argument("--frame", type=int, required=True, help="frame_id de sample_manifest.json")
    parser.add_argument("--annotator", default="manual_user", help="Nombre del anotador.")
    args = parser.parse_args()

    raw_path = GT_DIR / "raw_frames" / f"{args.camera}_f{args.frame:04d}.png"
    if not raw_path.is_file():
        raise FileNotFoundError(f"No existe {raw_path}. Ejecuta primero scripts/build_diagnostic_sample.py")

    geom = load_camera_geometry(CONFIG_DIR / f"{args.camera}_geometry.yaml")
    manifest = json.loads((GT_DIR / "sample_manifest.json").read_text(encoding="utf-8"))
    frame_meta = next(
        (m for m in manifest["frames"] if m["camera_id"] == args.camera and m["frame_id"] == args.frame),
        None,
    )
    video_name = frame_meta["video_name"] if frame_meta else args.camera
    ts_s = float(frame_meta["timestamp_s"]) if frame_meta else 0.0

    image = cv2.imread(str(raw_path))
    if image is None:
        raise RuntimeError(f"No se pudo leer {raw_path}")
    h, w = image.shape[:2]
    polys_px = {sp.space_id: Polygon(sp.to_pixel_polygon((w, h))) for sp in geom.spaces}
    space_ids = [sp.space_id for sp in geom.spaces]

    payload = _load_labels()
    by_key: dict[tuple[str, int, str], dict] = {
        (a["camera_id"], int(a["frame_id"]), a["space_id"]): a for a in payload.get("annotations", [])
    }

    selected_idx = 0
    win = f"Etiquetador GT [{args.camera} f={args.frame}]"

    def _get_or_init(sid: str) -> dict:
        key = (args.camera, args.frame, sid)
        if key not in by_key:
            by_key[key] = {
                "camera_id": args.camera,
                "video_name": video_name,
                "frame_id": args.frame,
                "timestamp_s": ts_s,
                "space_id": sid,
                "manual_status": None,
                "space_visibility": "full",
                "has_occlusion": False,
                "vehicles_present_description": "",
                "scenario_tag": "manual_review",
                "annotator": args.annotator,
                "notes": "",
            }
        return by_key[key]

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        nonlocal selected_idx
        if event == cv2.EVENT_LBUTTONDOWN:
            pt = Point(x, y)
            for idx, sid in enumerate(space_ids):
                if polys_px[sid].covers(pt):
                    selected_idx = idx
                    break

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, _on_mouse)

    while True:
        canvas = image.copy()
        sel_sid = space_ids[selected_idx]
        for idx, sp in enumerate(geom.spaces):
            key = (args.camera, args.frame, sp.space_id)
            rec = by_key.get(key)
            status = rec["manual_status"] if rec else None
            color = _COLORS.get(status, (220, 220, 220))
            pts = np.asarray([(int(round(x)), int(round(y))) for x, y in sp.to_pixel_polygon((w, h))], dtype=np.int32)
            thick = 3 if idx == selected_idx else 1
            cv2.polylines(canvas, [pts], True, (255, 255, 255) if idx == selected_idx else color, thick, cv2.LINE_AA)
            cx, cy = polygon_center(sp.to_pixel_polygon((w, h)))
            tag = status[0] if status else "-"
            cv2.putText(canvas, f"{sp.space_id}[{tag}]", (int(cx) - 18, int(cy) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

        rec = by_key.get((args.camera, args.frame, sel_sid))
        st_txt = rec["manual_status"] if rec else "SIN_ETIQUETA"
        vis_txt = rec["space_visibility"] if rec else "full"
        occ_txt = "SI" if (rec and rec["has_occlusion"]) else "NO"
        bar = np.full((52, w, 3), (24, 26, 30), dtype=np.uint8)
        cv2.putText(
            bar,
            f"Espacio: {sel_sid} ({selected_idx + 1}/{len(space_ids)}) | Estado: {st_txt} | Vis: {vis_txt} | Ocl: {occ_txt}",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA,
        )
        cv2.putText(
            bar,
            "F=FREE  O=OCCUPIED  U=UNKNOWN  V=Visibilidad  C=Oclusion  N/P/Tab=Mover  S=Guardar  Q=Salir",
            (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 210, 230), 1, cv2.LINE_AA,
        )
        cv2.imshow(win, np.vstack((bar, canvas)))
        key_code = cv2.waitKey(30) & 0xFF
        if key_code in (ord("q"), 27):
            break
        if key_code in (ord("n"), 9):
            selected_idx = (selected_idx + 1) % len(space_ids)
        elif key_code == ord("p"):
            selected_idx = (selected_idx - 1) % len(space_ids)
        elif key_code == ord("f"):
            _get_or_init(sel_sid)["manual_status"] = "FREE"
        elif key_code == ord("o"):
            _get_or_init(sel_sid)["manual_status"] = "OCCUPIED"
        elif key_code == ord("u"):
            _get_or_init(sel_sid)["manual_status"] = "UNKNOWN"
        elif key_code == ord("c"):
            r = _get_or_init(sel_sid)
            r["has_occlusion"] = not bool(r["has_occlusion"])
        elif key_code == ord("v"):
            r = _get_or_init(sel_sid)
            cur = r.get("space_visibility") or "full"
            r["space_visibility"] = VIS_OPTIONS[(VIS_OPTIONS.index(cur) + 1) % len(VIS_OPTIONS)] if cur in VIS_OPTIONS else "full"
        elif key_code == ord("s"):
            verified = [v for v in by_key.values() if v.get("manual_status") in ("FREE", "OCCUPIED", "UNKNOWN")]
            payload["annotations"] = sorted(verified, key=lambda a: (a["camera_id"], a["frame_id"], a["space_id"]))
            _save_labels(payload)
            print(f"Guardadas {len(verified)} etiquetas en {LABELS_FILE}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
