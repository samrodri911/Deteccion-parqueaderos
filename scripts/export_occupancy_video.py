"""Exporta un video MP4 anotado con el motor inteligente de ocupación (Fase 5).

Ejecuta detección/tracking/ocupación cada ``frame_step`` fotogramas (misma
lógica temporal que ``run_all_cameras_pipeline.py``) y renderiza el último
estado conocido en todos los fotogramas para producir un video fluido a la
velocidad real de la cámara.

Uso:
    .\.venv\Scripts\python.exe scripts\export_occupancy_video.py --camera parking_006
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector
from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    MultiCameraEvaluator,
    load_multicamera_evaluation_config,
    sample_video_frames,
)
from app.geometry.geometry_manager import load_camera_geometry
from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import CameraFrameInput
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig
from app.visualization.occupancy_viewer import (
    render_camera_occupancy_overlay,
    render_schematic_occupancy_map,
)

CONFIG_DIR = PROJECT_ROOT / "data" / "configurations"
VIDEOS_DIR = PROJECT_ROOT / "videos parking" / "videos parking"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "all_cameras_audit"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def _find_video(camera_id: str) -> Path:
    for ext in VIDEO_EXTENSIONS:
        candidate = VIDEOS_DIR / f"{camera_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No se encontró el video para '{camera_id}' en {VIDEOS_DIR}")


def _compose_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    target_h = left.shape[0]
    scale = target_h / max(1, right.shape[0])
    target_w = max(1, int(round(right.shape[1] * scale)))
    resized_right = cv2.resize(right, (target_w, target_h), interpolation=cv2.INTER_AREA)
    sep = np.full((target_h, 8, 3), (24, 26, 30), dtype=np.uint8)
    return np.hstack((left, sep, resized_right))


def export_video(
    camera_id: str,
    frame_step: int = 5,
    max_seconds: float | None = None,
    with_schematic: bool = True,
    show_window: bool = False,
    output_path: Path | None = None,
) -> Path:
    t0 = time.perf_counter()
    geom_path = CONFIG_DIR / f"{camera_id}_geometry.yaml"
    video_path = _find_video(camera_id)
    geom = load_camera_geometry(geom_path)
    assert geom.calibration is not None and geom.calibration.is_valid, f"{camera_id}: calibración inválida"

    eval_cfg, _ = load_multicamera_evaluation_config(CONFIG_DIR / "multicamera_evaluation.example.yaml")
    occ_cfg = load_occupancy_config(CONFIG_DIR / "occupancy_engine.example.yaml")

    samples, declared_fps = sample_video_frames(video_path, num_samples=eval_cfg.num_temporal_samples)
    evaluator = MultiCameraEvaluator(eval_cfg)
    cam_input = CameraEvaluationInput(geom, video_path.name, samples, declared_fps=declared_fps)
    p4_list = evaluator.evaluate_camera(cam_input)
    p4_map = {(ev.camera_id, ev.local_space_id): ev for ev in p4_list}

    detector = YOLODetector(
        DetectorConfig(model_path="models/yolo11s.pt", device="auto", confidence_threshold=0.10)
    )
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = output_path or (OUTPUT_DIR / f"{camera_id}_occupancy_demo.mp4")

    cam_cfg = CameraConfig(camera_id, camera_id, str(video_path), SourceType.VIDEO_FILE, frame_step=1)
    writer: cv2.VideoWriter | None = None
    frames_written = 0
    steps_processed = 0
    local_states: dict[str, Any] = {}
    last_tracked: list[Any] = []
    last_obs: dict[str, Any] = {}

    try:
        with OpenCVCameraSource(cam_cfg) as src:
            meta = src.get_metadata()
            fps = meta.declared_fps or declared_fps or 25.0
            eff_fps = compute_effective_frame_rate(fps, frame_step=frame_step)
            tracker = ByteTrackTracker(TrackerConfig(frame_rate=eff_fps))
            engine = OccupancyEngine(occ_cfg, [geom], p4_map, mappings=None)

            while True:
                raw = src.read_frame()
                if raw is None:
                    break
                ts = float(raw.frame_id) / float(fps)
                if max_seconds is not None and ts > max_seconds:
                    break

                if raw.frame_id % frame_step == 0 or not local_states:
                    processed = processor.process(raw)
                    dets = detector.detect(processed)
                    last_tracked = tracker.update(
                        dets, processed.frame_id, ts, processed.original_resolution, camera_id
                    )
                    lost = tracker.get_lost_tracks()
                    engine.process_timestep(
                        {
                            camera_id: CameraFrameInput(
                                camera_id, processed.frame_id, ts, tuple(last_tracked + lost), tuple(dets)
                            )
                        },
                        timestamp=ts,
                        frame_id=processed.frame_id,
                    )
                    cur_global = engine.get_current_states()
                    local_states = {sp.space_id: cur_global[f"{camera_id}:{sp.space_id}"] for sp in geom.spaces}
                    last_obs = {
                        lid: o
                        for (cid, lid), o in engine.get_last_camera_observations().items()
                        if cid == camera_id
                    }
                    steps_processed += 1

                cam_frame = render_camera_occupancy_overlay(
                    raw.image,
                    geom.spaces,
                    local_states,
                    tracked_vehicles=last_tracked,
                    camera_observations=last_obs,
                    zones=geom.zones,
                    timestamp=ts,
                )
                if with_schematic:
                    schematic_frame = render_schematic_occupancy_map(
                        geom.calibration,
                        geom.spaces,
                        local_states,
                        zones=geom.zones,
                        timestamp=ts,
                    )
                    out_frame = _compose_side_by_side(cam_frame, schematic_frame)
                else:
                    out_frame = cam_frame

                if writer is None:
                    h, w = out_frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_file), fourcc, float(fps), (w, h))
                    if not writer.isOpened():
                        raise RuntimeError(f"No se pudo abrir VideoWriter para {out_file}")

                writer.write(out_frame)
                frames_written += 1

                if show_window:
                    cv2.imshow(f"Ocupacion [{camera_id}] (q para salir)", out_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            transitions = engine.get_transition_history()
            free_to_occ = [
                tr
                for tr in transitions
                if tr.previous_status.value == "FREE" and tr.new_status.value == "OCCUPIED"
            ]
    finally:
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    size_mb = out_file.stat().st_size / (1024 * 1024) if out_file.exists() else 0.0
    print(
        f"DONE [{camera_id}] -> {out_file} | {frames_written} frames ({steps_processed} inferencias) | "
        f"{size_mb:.1f} MB | {elapsed:.1f}s"
    )
    print(f"Transiciones FREE -> OCCUPIED: {len(free_to_occ)}")
    for tr in free_to_occ:
        print(f"  - {tr.global_space_id} en t={tr.timestamp:.1f}s (conf={tr.confidence:.2f})")
    return out_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta video MP4 anotado de ocupación (Fase 5).")
    parser.add_argument("--camera", default="parking_006", help="ID de cámara (ej. parking_006).")
    parser.add_argument("--frame-step", type=int, default=5, help="Intervalo de inferencia YOLO.")
    parser.add_argument("--max-seconds", type=float, default=None, help="Duración máxima en segundos.")
    parser.add_argument("--no-schematic", action="store_true", help="Ocultar mapa esquemático lateral.")
    parser.add_argument("--show", action="store_true", help="Mostrar ventana en vivo mientras exporta.")
    parser.add_argument("--output", type=Path, default=None, help="Ruta del archivo MP4 de salida.")
    args = parser.parse_args()

    export_video(
        camera_id=args.camera,
        frame_step=args.frame_step,
        max_seconds=args.max_seconds,
        with_schematic=not args.no_schematic,
        show_window=args.show,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
