"""Punto de entrada CLI para pruebas y visualización (Fases 1 y 2)."""

import argparse
import logging
from pathlib import Path
import sys
import time

from app.camera.camera_source import OpenCVCameraSource
from app.camera.frame_reader import FrameReader
from app.common.enums import ColorSpace, SourceType
from app.common.exceptions import ParkingVisionError
from app.common.models.camera import CameraConfig
from app.config.logging_config import sanitize_source, setup_logging
from app.config.settings import ProcessingConfig, load_config
from app.detection.detection_models import DetectorConfig
from app.evaluation.metrics import PipelineMetricsTracker
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.tracking.tracking_models import TrackerConfig
from app.visualization.debug_viewer import VALID_VIEW_MODES, DebugViewer
from app.visualization.detection_viewer import DetectionViewer, ViewerConfig

logger = logging.getLogger(__name__)


def _infer_source_type(raw_source: str) -> tuple[str | int, SourceType]:
    """Infiere el tipo de fuente desde un argumento CLI."""
    if raw_source.isdigit():
        return int(raw_source), SourceType.WEBCAM
    lower = raw_source.lower()
    if lower.startswith(("rtsp://", "rtsps://", "http://", "https://")):
        return raw_source, SourceType.RTSP
    return raw_source, SourceType.VIDEO_FILE


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sistema de detección de parqueaderos — CLI Fases 1 y 2."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--source",
        help="Ruta de archivo de video, índice de webcam (ej. 0) o URL RTSP.",
    )
    source_group.add_argument(
        "--config",
        type=Path,
        help="Ruta al archivo YAML de configuración.",
    )

    # Opciones de Fase 1
    parser.add_argument("--camera-id", default="cam_01", help="ID de la fuente con --source.")
    parser.add_argument("--frame-step", type=int, default=None, help="Procesar 1 de cada N fotogramas.")
    parser.add_argument("--target-fps", type=float, default=None, help="Límite de FPS efectivos.")
    parser.add_argument("--pace-sleep", action="store_true", help="Usar sleep para respetar target-fps.")
    parser.add_argument("--no-grab-skip", action="store_true", help="Usar cap.read() al omitir por frame-step.")
    parser.add_argument("--width", type=int, default=None, help="Ancho objetivo de redimensionamiento.")
    parser.add_argument("--height", type=int, default=None, help="Alto objetivo de redimensionamiento.")
    parser.add_argument("--no-keep-aspect", action="store_true", help="No conservar relación de aspecto.")
    parser.add_argument("--color-space", choices=[cs.value for cs in ColorSpace], default=None)
    parser.add_argument("--blur", type=int, default=None, help="Kernel impar >= 3 para Gaussian blur.")
    parser.add_argument("--mode", choices=VALID_VIEW_MODES, default="side_by_side", help="Modo DebugViewer (Fase 1).")

    # Opciones de Fase 2
    parser.add_argument("--detect", action="store_true", help="Activar detección de vehículos con YOLO.")
    parser.add_argument("--track", action="store_true", help="Activar seguimiento con ByteTrack (incluye detección).")
    parser.add_argument("--model", default=None, help="Ruta al modelo YOLO (ej. models/yolo11s.pt).")
    parser.add_argument("--device", default=None, help="Dispositivo de inferencia (auto, cuda, cpu).")
    parser.add_argument("--conf", type=float, default=None, help="Umbral de confianza YOLO.")
    parser.add_argument("--iou", type=float, default=None, help="Umbral de IoU para NMS.")
    parser.add_argument("--imgsz", type=int, default=None, help="Tamaño de entrada para YOLO.")
    parser.add_argument("--inference-interval", type=int, default=None, help="Ejecutar YOLO cada N frames leídos.")
    parser.add_argument("--track-buffer", type=int, default=None, help="Buffer de ByteTrack (equivalente @30FPS).")

    # Control general
    parser.add_argument("--no-display", action="store_true", help="Ejecutar sin ventana gráfica.")
    parser.add_argument("--max-frames", type=int, default=None, help="Detener tras N fotogramas emitidos.")
    parser.add_argument("--log-level", default="INFO", help="Nivel de logging.")
    return parser


def _resolve_runtime_configs(
    args: argparse.Namespace,
) -> tuple[
    CameraConfig,
    ProcessingConfig,
    DetectorConfig | None,
    TrackerConfig | None,
    ViewerConfig,
    str,
    bool,
    bool,
]:
    if args.config is not None:
        app_cfg = load_config(args.config)
        if not app_cfg.cameras:
            raise ParkingVisionError("El archivo YAML no define ninguna cámara en 'cameras'.")
        base_cam = app_cfg.cameras[0]
        camera_cfg = CameraConfig(
            camera_id=base_cam.camera_id,
            name=base_cam.name,
            source=base_cam.source,
            source_type=base_cam.source_type,
            frame_step=args.frame_step if args.frame_step is not None else base_cam.frame_step,
            target_fps=args.target_fps if args.target_fps is not None else base_cam.target_fps,
            pace_sleep=True if args.pace_sleep else base_cam.pace_sleep,
            use_grab_skip=False if args.no_grab_skip else base_cam.use_grab_skip,
            max_reconnect_attempts=base_cam.max_reconnect_attempts,
            reconnect_delay_seconds=base_cam.reconnect_delay_seconds,
        )
        base_proc = app_cfg.processing
        proc_cfg = ProcessingConfig(
            resize_width=args.width if args.width is not None else base_proc.resize_width,
            resize_height=args.height if args.height is not None else base_proc.resize_height,
            keep_aspect_ratio=False if args.no_keep_aspect else base_proc.keep_aspect_ratio,
            color_space=(
                ColorSpace(args.color_space)
                if args.color_space is not None
                else base_proc.color_space
            ),
            gaussian_blur_kernel=args.blur if args.blur is not None else base_proc.gaussian_blur_kernel,
            brightness_beta=base_proc.brightness_beta,
            contrast_alpha=base_proc.contrast_alpha,
        )
        base_det = app_cfg.detection
        base_trk = app_cfg.tracking
        viewer_cfg = app_cfg.visualization if app_cfg.visualization is not None else ViewerConfig()
        log_level = args.log_level or app_cfg.log_level
    else:
        source_val, source_type = _infer_source_type(args.source)
        camera_cfg = CameraConfig(
            camera_id=args.camera_id,
            name=args.camera_id,
            source=source_val,
            source_type=source_type,
            frame_step=args.frame_step if args.frame_step is not None else 1,
            target_fps=args.target_fps,
            pace_sleep=args.pace_sleep,
            use_grab_skip=not args.no_grab_skip,
        )
        proc_cfg = ProcessingConfig(
            resize_width=args.width,
            resize_height=args.height,
            keep_aspect_ratio=not args.no_keep_aspect,
            color_space=ColorSpace(args.color_space) if args.color_space else ColorSpace.BGR,
            gaussian_blur_kernel=args.blur,
        )
        base_det = None
        base_trk = None
        viewer_cfg = ViewerConfig()
        log_level = args.log_level

    enable_tracking = bool(args.track or base_trk is not None)
    enable_detection = bool(args.detect or enable_tracking or base_det is not None)

    det_cfg: DetectorConfig | None = None
    if enable_detection:
        ref = base_det if base_det is not None else DetectorConfig()
        det_cfg = DetectorConfig(
            model_path=args.model if args.model is not None else ref.model_path,
            confidence_threshold=args.conf if args.conf is not None else ref.confidence_threshold,
            iou_threshold=args.iou if args.iou is not None else ref.iou_threshold,
            imgsz=args.imgsz if args.imgsz is not None else ref.imgsz,
            device=args.device if args.device is not None else ref.device,
            allowed_classes=ref.allowed_classes,
            inference_interval=(
                args.inference_interval
                if args.inference_interval is not None
                else ref.inference_interval
            ),
        )

    trk_cfg: TrackerConfig | None = None
    if enable_tracking:
        ref_t = base_trk if base_trk is not None else TrackerConfig()
        trk_cfg = TrackerConfig(
            track_high_thresh=ref_t.track_high_thresh,
            track_low_thresh=ref_t.track_low_thresh,
            new_track_thresh=ref_t.new_track_thresh,
            match_thresh=ref_t.match_thresh,
            track_buffer=args.track_buffer if args.track_buffer is not None else ref_t.track_buffer,
            frame_rate=ref_t.frame_rate,
            fuse_score=ref_t.fuse_score,
        )

    return camera_cfg, proc_cfg, det_cfg, trk_cfg, viewer_cfg, log_level, enable_detection, enable_tracking


def _run_phase1(
    args: argparse.Namespace,
    camera_cfg: CameraConfig,
    proc_cfg: ProcessingConfig,
) -> int:
    processor = FrameProcessor(ImageProcessor(proc_cfg))
    total_processing_ms = 0.0
    processed_count = 0

    source = OpenCVCameraSource(camera_cfg)
    with FrameReader(source) as reader:
        viewer = None if args.no_display else DebugViewer(mode=args.mode)
        try:
            for raw_frame in reader:
                processed = processor.process(raw_frame)
                processed_count += 1
                total_processing_ms += processed.timing.processing_ms

                if viewer is not None:
                    stats = reader.get_stats()
                    if not viewer.show(processed, effective_fps=stats.effective_fps):
                        logger.info("Ejecución detenida por el usuario.")
                        break

                if args.max_frames is not None and processed_count >= args.max_frames:
                    break
        finally:
            if viewer is not None:
                viewer.close()

        meta = reader.get_metadata()
        stats = reader.get_stats()
        mean_proc_ms = total_processing_ms / processed_count if processed_count > 0 else 0.0
        logger.info(
            "Resumen | camera_id=%s | estado=%s | res_declarada=%s | res_medida=%s | "
            "fps_declarados=%s | fps_efectivos=%.2f | emitidos=%d | "
            "omitidos_step=%d | descartados_fps=%d | cap_ms=%.2f | proc_ms=%.2f",
            meta.camera_id,
            meta.status.value,
            meta.declared_resolution,
            meta.measured_resolution,
            f"{meta.declared_fps:.2f}" if meta.declared_fps is not None else None,
            stats.effective_fps,
            stats.frames_emitted,
            stats.frames_skipped_by_step,
            stats.frames_dropped_by_fps,
            stats.mean_capture_ms,
            mean_proc_ms,
        )
    return 0


def _run_phase2(
    args: argparse.Namespace,
    camera_cfg: CameraConfig,
    proc_cfg: ProcessingConfig,
    det_cfg: DetectorConfig,
    trk_cfg: TrackerConfig | None,
    viewer_cfg: ViewerConfig,
) -> int:
    # Importaciones diferidas para no cargar torch/ultralytics en modo Fase 1.
    from app.detection.yolo_detector import YOLODetector
    from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate

    processor = FrameProcessor(ImageProcessor(proc_cfg))
    detector = YOLODetector(det_cfg)
    metrics = PipelineMetricsTracker()

    source = OpenCVCameraSource(camera_cfg)
    with FrameReader(source) as reader:
        meta = reader.get_metadata()
        tracker: ByteTrackTracker | None = None
        if trk_cfg is not None:
            effective_fps = compute_effective_frame_rate(
                source_fps=meta.declared_fps,
                frame_step=camera_cfg.frame_step,
                inference_interval=det_cfg.inference_interval,
                fallback_fps=trk_cfg.frame_rate,
            )
            synced_cfg = TrackerConfig(
                track_high_thresh=trk_cfg.track_high_thresh,
                track_low_thresh=trk_cfg.track_low_thresh,
                new_track_thresh=trk_cfg.new_track_thresh,
                match_thresh=trk_cfg.match_thresh,
                track_buffer=trk_cfg.track_buffer,
                frame_rate=effective_fps,
                fuse_score=trk_cfg.fuse_score,
            )
            tracker = ByteTrackTracker(synced_cfg)

        viewer = None if args.no_display else DetectionViewer(config=viewer_cfg)
        last_items: list = []
        processed_count = 0

        try:
            for raw_frame in reader:
                processed = processor.process(raw_frame)
                processed_count += 1

                t_inf = time.perf_counter()
                detections = detector.detect(processed)
                did_infer = detector.last_did_infer
                inf_ms = (time.perf_counter() - t_inf) * 1000.0 if did_infer else None

                trk_ms: float | None = None
                tracked = []
                lost_count = 0
                removed_count = 0
                if did_infer and tracker is not None:
                    t_trk = time.perf_counter()
                    tracked = tracker.update(
                        detections=detections,
                        frame_id=processed.frame_id,
                        timestamp=processed.timestamp,
                        frame_resolution=processed.original_resolution,
                        camera_id=processed.camera_id,
                    )
                    trk_ms = (time.perf_counter() - t_trk) * 1000.0
                    lost_count = len(tracker.get_lost_tracks())
                    removed_count = len(tracker.get_removed_tracks())
                    last_items = tracked
                elif did_infer:
                    last_items = detections

                metrics.record(
                    capture_ms=processed.timing.capture_ms,
                    processing_ms=processed.timing.processing_ms,
                    inference_ms=inf_ms,
                    tracking_ms=trk_ms,
                    detections=detections if did_infer else (),
                    tracked_vehicles=tracked,
                    lost_count=lost_count,
                    removed_count=removed_count,
                )

                if viewer is not None:
                    summary = metrics.summary()
                    fps_info = {
                        "capture_fps": summary.capture_fps,
                        "inference_fps": summary.inference_fps,
                        "tracking_fps": summary.tracking_fps,
                        "pipeline_fps": summary.pipeline_fps,
                    }
                    if not viewer.show(processed, last_items, fps_info=fps_info):
                        logger.info("Ejecución detenida por el usuario.")
                        break

                if args.max_frames is not None and processed_count >= args.max_frames:
                    break
        finally:
            if viewer is not None:
                viewer.close()

        gpu_peak_mb: float | None = None
        if detector.device.startswith("cuda"):
            try:
                import torch

                if torch.cuda.is_available():
                    gpu_peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            except ImportError:
                pass

        summary = metrics.summary(gpu_peak_memory_mb=gpu_peak_mb)
        logger.info(
            "Resumen Fase 2 | camera_id=%s | modelo=%s | device=%s | frames=%d | "
            "fps_cap=%.1f | fps_inf=%.1f | fps_trk=%.1f | fps_total=%.1f | "
            "dets_prom=%.2f | clases=%s | ids_unicos=%d | dur_media=%.1f | vram_pico_mb=%s",
            camera_cfg.camera_id,
            detector.model_name,
            detector.device,
            summary.frames_processed,
            summary.capture_fps,
            summary.inference_fps,
            summary.tracking_fps,
            summary.pipeline_fps,
            summary.mean_detections_per_frame,
            summary.detections_by_class,
            summary.unique_track_ids,
            summary.mean_track_length_frames,
            f"{summary.gpu_peak_memory_mb:.1f}" if summary.gpu_peak_memory_mb is not None else "N/A",
        )
    return 0


def run(argv: list[str] | None = None) -> int:
    """Ejecuta el CLI de Fase 1 o Fase 2 según los argumentos recibidos."""
    args = _build_parser().parse_args(argv)
    try:
        (
            camera_cfg,
            proc_cfg,
            det_cfg,
            trk_cfg,
            viewer_cfg,
            log_level,
            enable_detection,
            _enable_tracking,
        ) = _resolve_runtime_configs(args)
    except ParkingVisionError as exc:
        setup_logging(args.log_level)
        logger.error("Error de configuración: %s", exc)
        return 1

    setup_logging(log_level)
    logger.info(
        "Iniciando pipeline | camera_id=%s | origen=%s | frame_step=%d | target_fps=%s | fase2=%s",
        camera_cfg.camera_id,
        sanitize_source(camera_cfg.source),
        camera_cfg.frame_step,
        camera_cfg.target_fps,
        enable_detection,
    )

    try:
        if enable_detection and det_cfg is not None:
            return _run_phase2(args, camera_cfg, proc_cfg, det_cfg, trk_cfg, viewer_cfg)
        return _run_phase1(args, camera_cfg, proc_cfg)
    except ParkingVisionError as exc:
        logger.error("Error durante la ejecución: %s", exc)
        return 1
    except KeyboardInterrupt:
        logger.info("Interrupción por teclado recibida. Recursos liberados.")
        return 0


if __name__ == "__main__":
    sys.exit(run())
