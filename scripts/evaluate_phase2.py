"""Evaluación reproducible de la Fase 2 sobre videos reales (sin modificar originales).

Ejecuta:
    1. Comparativa controlada de yolo11s.pt, yolo26n.pt y yolo26s.pt bajo idénticas
       condiciones (mismos videos, imgsz=640, conf=0.25, frame_step=2, max_frames=120).
    2. Comparativa GPU vs CPU sobre parking_006.mp4.
    3. Guarda reportes JSON en outputs/phase2_eval/ (ignorado en Git).

Nota: los videos no tienen anotaciones ground truth, por lo que únicamente se
reportan métricas de rendimiento y estabilidad de trayectorias (no Precision/Recall/mAP).
"""

from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.camera.camera_source import OpenCVCameraSource
from app.camera.frame_reader import FrameReader
from app.common.enums import SourceType
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig
from app.detection.yolo_detector import YOLODetector
from app.evaluation.metrics import PipelineMetricsTracker
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.tracking_models import TrackerConfig

MODELS = ("models/yolo11s.pt", "models/yolo26n.pt", "models/yolo26s.pt")
VIDEOS = (
    "videos parking/videos parking/parking_006.mp4",
    "videos parking/videos parking/parking_005.avi",
    "videos parking/videos parking/parking_003.avi",
    "videos parking/videos parking/parking_011.avi",
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase2_eval"


def _run_benchmark(
    model_path: str,
    video_path: str,
    device: str,
    max_frames: int = 120,
    frame_step: int = 2,
) -> dict[str, Any]:
    cam_cfg = CameraConfig(
        camera_id=Path(video_path).stem,
        name=Path(video_path).name,
        source=video_path,
        source_type=SourceType.VIDEO_FILE,
        frame_step=frame_step,
    )
    det_cfg = DetectorConfig(
        model_path=model_path,
        confidence_threshold=0.25,
        iou_threshold=0.45,
        imgsz=640,
        device=device,
        inference_interval=1,
    )
    processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
    detector = YOLODetector(det_cfg)
    metrics = PipelineMetricsTracker()

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with FrameReader(OpenCVCameraSource(cam_cfg)) as reader:
        meta = reader.get_metadata()
        effective_fps = compute_effective_frame_rate(
            source_fps=meta.declared_fps,
            frame_step=frame_step,
            inference_interval=1,
        )
        tracker = ByteTrackTracker(TrackerConfig(frame_rate=effective_fps))

        # Warmup de 1 frame para no sesgar inferencia GPU por compilación inicial.
        warmup_done = False
        for idx, raw_frame in enumerate(reader):
            processed = processor.process(raw_frame)
            if not warmup_done:
                _ = detector.detect(processed)
                warmup_done = True
                if device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                continue

            t_inf = time.perf_counter()
            dets = detector.detect(processed)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            inf_ms = (time.perf_counter() - t_inf) * 1000.0

            t_trk = time.perf_counter()
            tracked = tracker.update(
                detections=dets,
                frame_id=processed.frame_id,
                timestamp=processed.timestamp,
                frame_resolution=processed.original_resolution,
                camera_id=processed.camera_id,
            )
            trk_ms = (time.perf_counter() - t_trk) * 1000.0

            metrics.record(
                capture_ms=processed.timing.capture_ms,
                processing_ms=processed.timing.processing_ms,
                inference_ms=inf_ms,
                tracking_ms=trk_ms,
                detections=dets,
                tracked_vehicles=tracked,
                lost_count=len(tracker.get_lost_tracks()),
                removed_count=len(tracker.get_removed_tracks()),
            )
            if idx >= max_frames:
                break

    gpu_peak_mb: float | None = None
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

    summary = metrics.summary(gpu_peak_memory_mb=gpu_peak_mb)
    return {
        "model": Path(model_path).name,
        "end2end": detector.is_end2end,
        "video": Path(video_path).name,
        "device": detector.device,
        "resolution": list(meta.declared_resolution) if meta.declared_resolution else None,
        "declared_fps": meta.declared_fps,
        "frame_step": frame_step,
        "metrics": asdict(summary),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "note": (
            "Los videos evaluados no poseen anotaciones ground truth. "
            "Solo se reportan métricas de rendimiento y estabilidad de trayectorias."
        ),
        "environment": {
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "gpu_comparison": [],
        "cpu_comparison": [],
    }

    print("=== COMPARATIVA GPU (RTX 3060) ===")
    for model_path in MODELS:
        for video_path in VIDEOS:
            entry = _run_benchmark(model_path, video_path, device="cuda:0", max_frames=120, frame_step=2)
            report["gpu_comparison"].append(entry)
            m = entry["metrics"]
            print(
                f"{entry['model']:11s} | {entry['video']:15s} | "
                f"inf={m['inference_fps']:6.1f} FPS | trk={m['tracking_fps']:7.1f} FPS | "
                f"tot={m['pipeline_fps']:5.1f} FPS | dets/f={m['mean_detections_per_frame']:5.2f} | "
                f"ids={m['unique_track_ids']:3d} | dur={m['mean_track_length_frames']:5.1f} | "
                f"short(<3)={m['short_tracks_under_3_frames']:2d} | vram={m['gpu_peak_memory_mb']:.1f}MB"
            )

    print("\n=== COMPARATIVA CPU (parking_006.mp4, 40 frames) ===")
    for model_path in MODELS:
        entry = _run_benchmark(
            model_path,
            "videos parking/videos parking/parking_006.mp4",
            device="cpu",
            max_frames=40,
            frame_step=2,
        )
        report["cpu_comparison"].append(entry)
        m = entry["metrics"]
        print(
            f"{entry['model']:11s} | {entry['video']:15s} | "
            f"inf={m['inference_fps']:5.1f} FPS | trk={m['tracking_fps']:7.1f} FPS | "
            f"tot={m['pipeline_fps']:4.1f} FPS | dets/f={m['mean_detections_per_frame']:5.2f}"
        )

    out_path = OUTPUT_DIR / "phase2_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReporte guardado en: {out_path}")


if __name__ == "__main__":
    main()
