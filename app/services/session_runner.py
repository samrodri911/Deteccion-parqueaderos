"""Orquestación concurrente de sesiones de detección en tiempo real (Fase 6).

- Reutiliza un único ``YOLODetector`` protegido por lock (``inference_interval=1``;
  el muestreo se controla por cámara mediante ``frame_step``).
- Aísla ``OpenCVCameraSource``, ``ByteTrackTracker`` y ``OccupancyEngine`` por sesión.
- Emite eventos ligeros JSON a WebSockets usando ``loop.call_soon_threadsafe`` sin
  bloquear jamás el event loop de FastAPI.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
import logging
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from app.api.schemas import (
    CameraRuntimeHealthDTO,
    OccupancySummaryDTO,
    SessionStateDTO,
    SpaceOccupancyDTO,
    TransitionEventDTO,
    WebSocketEnvelopeDTO,
)
from app.camera.camera_source import OpenCVCameraSource
from app.common.enums import SourceType
from app.common.exceptions import ParkingVisionError
from app.common.models.camera import CameraConfig
from app.config.settings import ProcessingConfig
from app.detection.detection_models import DetectorConfig, SceneDetectionBatch
from app.detection.yolo_detector import YOLODetector
from app.fusion.camera_fusion import (
    CameraEvaluationInput,
    MultiCameraEvaluator,
    load_multicamera_evaluation_config,
    sample_video_frames,
)
from app.geometry.geometry_manager import CameraGeometryConfig, load_camera_geometry
from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import CameraFrameInput, OccupancyConfig, OccupancyStatus
from app.processing.frame_processor import FrameProcessor
from app.processing.image_processor import ImageProcessor
from app.services.persistence import CANONICAL_CONFIG_DIR, AppPersistence, CameraRecord, utc_now_iso
from app.services.source_service import encode_jpeg
from app.tracking.bytetrack_tracker import ByteTrackTracker, compute_effective_frame_rate
from app.tracking.pedestrian_tracker import PedestrianTracker
from app.tracking.tracking_models import TrackerConfig

logger = logging.getLogger(__name__)

_STATUS_LABEL_ES = {
    OccupancyStatus.FREE.value: "Libre",
    OccupancyStatus.OCCUPIED.value: "Ocupado",
    OccupancyStatus.UNKNOWN.value: "Sin evidencia suficiente",
}

_BOX_COLOR_BGR = (255, 195, 55)


class SharedDetectorPool:
    """Singleton diferido y seguro entre hilos para ``YOLODetector``."""

    def __init__(self, model_path: str = "models/yolo11s.pt") -> None:
        self.model_path = model_path
        self._detector: YOLODetector | None = None
        self._init_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    def get_or_load(self) -> YOLODetector:
        with self._init_lock:
            if self._detector is None:
                self._detector = YOLODetector(
                    DetectorConfig(
                        model_path=self.model_path,
                        device="auto",
                        confidence_threshold=0.10,
                        inference_interval=1,
                        detect_pedestrians=True,
                        pedestrian_confidence_threshold=0.25,
                    )
                )
            return self._detector

    def detect_scene_threadsafe(self, processed_frame) -> SceneDetectionBatch:
        det = self.get_or_load()
        with self._infer_lock:
            return det.detect_scene(processed_frame)

    def detect_threadsafe(self, processed_frame) -> list:
        return list(self.detect_scene_threadsafe(processed_frame).vehicles)

    @property
    def is_loaded(self) -> bool:
        return self._detector is not None


class WebSocketHub:
    """Registro thread-safe de clientes WebSocket por instalación."""

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._clients: dict[str, set[Any]] = {}
        self._lock = threading.Lock()

    def set_event_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def register(self, installation_id: str, websocket: Any) -> None:
        with self._lock:
            self._clients.setdefault(installation_id, set()).add(websocket)

    def unregister(self, installation_id: str, websocket: Any) -> None:
        with self._lock:
            peers = self._clients.get(installation_id)
            if peers:
                peers.discard(websocket)
                if not peers:
                    self._clients.pop(installation_id, None)

    def publish_from_thread(self, installation_id: str, envelope: WebSocketEnvelopeDTO) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with self._lock:
            peers = list(self._clients.get(installation_id, ()))
        if not peers:
            return
        text = envelope.model_dump_json()

        async def _send_all() -> None:
            dead: list[Any] = []
            for ws in peers:
                try:
                    await ws.send_text(text)
                except Exception:
                    dead.append(ws)
            if dead:
                with self._lock:
                    cur = self._clients.get(installation_id)
                    if cur:
                        for d in dead:
                            cur.discard(d)

        try:
            loop.call_soon_threadsafe(lambda: asyncio.create_task(_send_all()))
        except RuntimeError:
            pass


@dataclass
class _CameraWorkerCtx:
    record: CameraRecord
    geometry: CameraGeometryConfig
    source: OpenCVCameraSource | None = None
    processor: FrameProcessor | None = None
    tracker: ByteTrackTracker | None = None
    pedestrian_tracker: PedestrianTracker | None = None
    fps: float = 25.0
    frame_idx: int = 0
    frames_read_total: int = 0
    media_elapsed_sec: float = 0.0
    ts_offset: float = 0.0
    last_raw_ts: float = 0.0
    frames_processed: int = 0
    inference_ms: float = 0.0
    processing_fps: float = 0.0
    capture_fps: float = 0.0
    last_vehicles: list[Any] = field(default_factory=list)
    last_pedestrians: list[Any] = field(default_factory=list)
    latest_frame_bgr: np.ndarray | None = None
    latest_jpeg: bytes | None = None
    status: str = "starting"
    last_error: str | None = None
    finished: bool = False


class InstallationSessionWorker:
    """Hilo de procesamiento dedicado para una instalación (parqueadero)."""

    def __init__(
        self,
        *,
        installation_id: str,
        persistence: AppPersistence,
        detector_pool: SharedDetectorPool,
        ws_hub: WebSocketHub,
    ) -> None:
        self.installation_id = installation_id
        self.persistence = persistence
        self.detector_pool = detector_pool
        self.ws_hub = ws_hub

        self._lifecycle_lock = threading.RLock()
        self._data_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None

        self.status: str = "stopped"
        self.started_at: str | None = None
        self.updated_at: str = utc_now_iso()
        self.run_id: str | None = None
        self.frame_step: int = 5
        self.loop_video: bool = True
        self.show_vehicle_boxes: bool = True

        self._camera_ctxs: dict[str, _CameraWorkerCtx] = {}
        self._latest_state_dto: SessionStateDTO | None = None
        self._transitions: deque[TransitionEventDTO] = deque(maxlen=100)
        self._errors: deque[str] = deque(maxlen=30)

    def is_active(self) -> bool:
        return self.status in ("starting", "running", "paused") and (
            self._thread is not None and self._thread.is_alive()
        )

    def _record_error(self, message: str) -> None:
        logger.warning("[session:%s] %s", self.installation_id, message)
        with self._data_lock:
            self._errors.appendleft(message)
            self.updated_at = utc_now_iso()
        self.ws_hub.publish_from_thread(
            self.installation_id,
            WebSocketEnvelopeDTO(
                event="error_event",
                timestamp=utc_now_iso(),
                payload={"message": message},
            ),
        )

    def _build_idle_state_dto(self) -> SessionStateDTO:
        cams = self.persistence.list_cameras(self.installation_id)
        cam_dtos: list[CameraRuntimeHealthDTO] = []
        space_dtos: list[SpaceOccupancyDTO] = []
        for c in cams:
            has_cal = False
            sp_count = 0
            if c.geometry_yaml_path and Path(c.geometry_yaml_path).is_file():
                try:
                    geom = load_camera_geometry(c.geometry_yaml_path)
                    has_cal = geom.calibration is not None and geom.calibration.is_valid
                    sp_count = len(geom.spaces)
                    for sp in geom.spaces:
                        px_poly = sp.to_pixel_polygon(geom.reference_resolution)
                        space_dtos.append(
                            SpaceOccupancyDTO(
                                global_space_id=f"{c.camera_id}:{sp.space_id}",
                                local_space_id=sp.space_id,
                                camera_id=c.camera_id,
                                status="UNKNOWN",
                                status_label_es=_STATUS_LABEL_ES["UNKNOWN"],
                                evidence_solidity_score=0.0,
                                instant_visibility=0.0,
                                contributing_cameras=[],
                                associated_track_ids=[],
                                polygon_normalized=[(round(x, 5), round(y, 5)) for x, y in sp.polygon_normalized],
                                polygon_px=[(round(x, 1), round(y, 1)) for x, y in px_poly],
                                reason_es="La detección aún no ha iniciado para esta instalación.",
                            )
                        )
                except Exception:
                    pass
            cam_dtos.append(
                CameraRuntimeHealthDTO(
                    camera_id=c.camera_id,
                    name=c.name,
                    source_type=c.source_type.value,
                    status=c.status_hint,
                    width=c.width,
                    height=c.height,
                    has_valid_calibration=has_cal,
                    spaces_count=sp_count,
                    stream_url=f"/api/streams/cameras/{c.camera_id}/mjpeg",
                    snapshot_url=f"/api/streams/cameras/{c.camera_id}/snapshot.jpg",
                    last_error=c.last_error,
                )
            )
        total = len(space_dtos)
        summary = OccupancySummaryDTO(
            total_spaces=total,
            free_count=0,
            occupied_count=0,
            unknown_count=total,
            decided_spaces=0,
            occupancy_rate_over_decided=None,
            occupancy_rate_over_total=0.0,
        )
        with self._data_lock:
            errors = list(self._errors)
            transitions = list(self._transitions)
        if self.status == "error" and errors:
            default_reason = f"Error en la sesión: {errors[0]}"
        else:
            default_reason = "La detección aún no ha iniciado para esta instalación."
        for sp_dto in space_dtos:
            sp_dto.reason_es = default_reason
        return SessionStateDTO(
            installation_id=self.installation_id,
            status=self.status,  # type: ignore[arg-type]
            started_at=self.started_at,
            updated_at=utc_now_iso(),
            frame_step=self.frame_step,
            loop_video=self.loop_video,
            show_vehicle_boxes=self.show_vehicle_boxes,
            summary=summary,
            cameras=cam_dtos,
            spaces=space_dtos,
            recent_transitions=transitions,
            errors=errors,
        )

    def get_state_dto(self) -> SessionStateDTO:
        with self._data_lock:
            if self._latest_state_dto is not None and self.status in ("starting", "running", "paused"):
                return self._latest_state_dto
        return self._build_idle_state_dto()

    def get_latest_camera_jpeg(self, camera_id: str) -> bytes | None:
        with self._data_lock:
            ctx = self._camera_ctxs.get(camera_id)
            return ctx.latest_jpeg if ctx is not None else None

    def get_latest_camera_frame_bgr(self, camera_id: str) -> tuple[np.ndarray | None, list[Any]]:
        with self._data_lock:
            ctx = self._camera_ctxs.get(camera_id)
            if ctx is None:
                return None, []
            frame = ctx.latest_frame_bgr.copy() if ctx.latest_frame_bgr is not None else None
            vehicles = list(ctx.last_vehicles)
            return frame, vehicles

    def start(
        self,
        *,
        frame_step: int = 5,
        loop_video: bool = True,
        show_vehicle_boxes: bool = True,
    ) -> SessionStateDTO:
        with self._lifecycle_lock:
            if self.is_active():
                # Idempotente: evita iniciar dos hilos duplicados.
                return self.get_state_dto()

            cams = self.persistence.list_cameras(self.installation_id)
            ready_cams: list[tuple[CameraRecord, CameraGeometryConfig]] = []
            skipped_msgs: list[str] = []
            for c in cams:
                if not c.geometry_yaml_path or not Path(c.geometry_yaml_path).is_file():
                    skipped_msgs.append(f"{c.name}: falta calibración y espacios.")
                    continue
                try:
                    geom = load_camera_geometry(c.geometry_yaml_path)
                    if geom.calibration is None or not geom.calibration.is_valid:
                        skipped_msgs.append(f"{c.name}: calibración inválida.")
                        continue
                    if not geom.spaces:
                        skipped_msgs.append(f"{c.name}: no tiene espacios configurados.")
                        continue
                    ready_cams.append((c, geom))
                except Exception as exc:
                    skipped_msgs.append(f"{c.name}: error leyendo geometría ({exc}).")

            if not ready_cams:
                msg = (
                    "No hay cámaras listas para iniciar detección. "
                    "Configura al menos una cámara con calibración válida y espacios guardados."
                )
                if skipped_msgs:
                    msg = f"{msg} Detalle: {'; '.join(skipped_msgs)}"
                raise ParkingVisionError(msg)

            self.frame_step = max(1, int(frame_step))
            self.loop_video = bool(loop_video)
            self.show_vehicle_boxes = bool(show_vehicle_boxes)
            self._stop_event.clear()
            self._pause_event.clear()
            with self._data_lock:
                self._errors.clear()
                self._transitions.clear()
                for m in skipped_msgs:
                    self._errors.append(f"Cámara omitida: {m}")
                self._camera_ctxs = {
                    c.camera_id: _CameraWorkerCtx(record=c, geometry=g) for c, g in ready_cams
                }
                self.status = "starting"
                self.started_at = utc_now_iso()
                self.updated_at = self.started_at
                self._latest_state_dto = self._build_idle_state_dto()

            self.run_id = self.persistence.record_session_start(
                self.installation_id, self.frame_step, self.loop_video
            )
            self._thread = threading.Thread(
                target=self._run_loop,
                args=(ready_cams,),
                name=f"session-{self.installation_id}",
                daemon=True,
            )
            self._thread.start()
            self._publish_status_event()
            return self.get_state_dto()

    def pause(self) -> SessionStateDTO:
        with self._lifecycle_lock:
            if self.status == "running":
                self._pause_event.set()
                self.status = "paused"
                self.updated_at = utc_now_iso()
                with self._data_lock:
                    if self._latest_state_dto is not None:
                        self._latest_state_dto = self._latest_state_dto.model_copy(
                            update={"status": "paused", "updated_at": self.updated_at}
                        )
                self._publish_status_event()
            return self.get_state_dto()

    def resume(self) -> SessionStateDTO:
        with self._lifecycle_lock:
            if self.status == "paused":
                self._pause_event.clear()
                self.status = "running"
                self.updated_at = utc_now_iso()
                with self._data_lock:
                    if self._latest_state_dto is not None:
                        self._latest_state_dto = self._latest_state_dto.model_copy(
                            update={"status": "running", "updated_at": self.updated_at}
                        )
                self._publish_status_event()
            return self.get_state_dto()

    def stop(self) -> SessionStateDTO:
        with self._lifecycle_lock:
            self._stop_event.set()
            self._pause_event.clear()
            thr = self._thread
            if thr is not None and thr.is_alive():
                thr.join(timeout=8.0)
            self._thread = None
            if self.run_id is not None:
                self.persistence.record_session_stop(self.run_id, status="stopped")
                self.run_id = None
            self.status = "stopped"
            self.updated_at = utc_now_iso()
            with self._data_lock:
                self._latest_state_dto = None
                for ctx in self._camera_ctxs.values():
                    if ctx.source is not None:
                        try:
                            ctx.source.close()
                        except Exception:
                            pass
                        ctx.source = None
            self._publish_status_event()
            return self.get_state_dto()

    def restart(self) -> SessionStateDTO:
        with self._lifecycle_lock:
            fs, lv, sb = self.frame_step, self.loop_video, self.show_vehicle_boxes
            self.stop()
            return self.start(frame_step=fs, loop_video=lv, show_vehicle_boxes=sb)

    def _publish_status_event(self) -> None:
        self.ws_hub.publish_from_thread(
            self.installation_id,
            WebSocketEnvelopeDTO(
                event="session_status",
                timestamp=utc_now_iso(),
                payload={"status": self.status, "installation_id": self.installation_id},
            ),
        )

    def _draw_vehicle_boxes(
        self,
        image: np.ndarray,
        tracked: list[Any],
        pedestrians: list[Any] | None = None,
    ) -> np.ndarray:
        if not tracked and not pedestrians:
            return image
        canvas = image.copy()
        for tv in tracked:
            x1, y1, x2, y2 = (int(round(v)) for v in tv.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), _BOX_COLOR_BGR, 2)
            label = f"#{tv.track_id} {tv.class_name}"
            cv2.rectangle(canvas, (x1, max(0, y1 - 18)), (x1 + len(label) * 7 + 8, y1), _BOX_COLOR_BGR, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (18, 22, 28),
                1,
                cv2.LINE_AA,
            )
        ped_color = (0, 200, 255)
        for ped in pedestrians or ():
            x1, y1, x2, y2 = (int(round(v)) for v in ped.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), ped_color, 1)
            label = f"P#{ped.track_id}"
            cv2.rectangle(canvas, (x1, max(0, y1 - 16)), (x1 + len(label) * 7 + 6, y1), ped_color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 3, max(11, y1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (18, 22, 28),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def _load_configs(self) -> tuple[Any, OccupancyConfig]:
        eval_yaml = CANONICAL_CONFIG_DIR / "multicamera_evaluation.example.yaml"
        occ_yaml = CANONICAL_CONFIG_DIR / "occupancy_engine.example.yaml"
        eval_cfg, _ = load_multicamera_evaluation_config(eval_yaml)
        occ_cfg = load_occupancy_config(occ_yaml) if occ_yaml.is_file() else OccupancyConfig()
        return eval_cfg, occ_cfg

    def _create_trackers(self, eff_fps: float) -> tuple[ByteTrackTracker, PedestrianTracker]:
        """Crea trackers aislados para una cámara usando la frecuencia efectiva de muestreo."""
        safe_eff = max(0.5, float(eff_fps))
        veh_tracker = ByteTrackTracker(TrackerConfig(frame_rate=safe_eff))
        ped_tracker = PedestrianTracker(
            TrackerConfig(
                track_high_thresh=0.30,
                track_low_thresh=0.10,
                new_track_thresh=0.30,
                match_thresh=0.75,
                track_buffer=20,
                frame_rate=safe_eff,
            )
        )
        return veh_tracker, ped_tracker

    def _open_camera_ctx(self, ctx: _CameraWorkerCtx, eff_fps: float) -> None:
        runtime_src = ctx.record.resolved_source()
        cfg = CameraConfig(
            camera_id=ctx.record.camera_id,
            name=ctx.record.name,
            source=runtime_src,
            source_type=ctx.record.source_type,
            frame_step=1,
            max_reconnect_attempts=2,
            reconnect_delay_seconds=0.5,
        )
        src = OpenCVCameraSource(cfg)
        src.open()
        ctx.source = src
        ctx.processor = FrameProcessor(ImageProcessor(ProcessingConfig()))
        meta = src.get_metadata()
        ctx.fps = float(meta.declared_fps) if (meta.declared_fps and meta.declared_fps > 0) else 25.0
        eff = eff_fps if eff_fps > 0 else compute_effective_frame_rate(ctx.fps, frame_step=self.frame_step)
        ctx.tracker, ctx.pedestrian_tracker = self._create_trackers(eff)
        ctx.status = "running"

    def _read_camera_synced_frame(
        self,
        ctx: _CameraWorkerCtx,
        target_session_ts: float,
        eff_fps: float,
    ) -> tuple[Any, float] | None:
        """Lee el siguiente fotograma de una cámara sincronizado con ``target_session_ts``."""
        if ctx.source is None:
            return None

        if ctx.record.source_type != SourceType.VIDEO_FILE:
            raw = ctx.source.read_frame()
            if raw is None:
                return None
            ctx.frames_read_total += 1
            ctx.media_elapsed_sec = target_session_ts
            ctx.last_raw_ts = target_session_ts
            return raw, target_session_ts

        safe_fps = max(1.0, ctx.fps)
        if ctx.frames_processed == 0:
            raw = ctx.source.read_frame()
            if raw is None:
                ctx.finished = True
                ctx.status = "eof"
                return None
            ctx.frames_read_total = 0
            ctx.media_elapsed_sec = 0.0
            ctx.last_raw_ts = 0.0
            return raw, 0.0

        target_total = int(round(target_session_ts * safe_fps))
        steps_to_read = target_total - ctx.frames_read_total
        if steps_to_read <= 0:
            # Esta cámara tiene menor FPS que el reloj global; esperar al siguiente sub-ciclo.
            return None

        max_steps = max(self.frame_step * 4, int(round(safe_fps)))
        steps_to_read = min(steps_to_read, max_steps)

        raw = None
        for _ in range(steps_to_read):
            if self._stop_event.is_set():
                return None
            grabbed = ctx.source.read_frame()
            if grabbed is None:
                if self.loop_video:
                    try:
                        ctx.source.close()
                        ctx.frame_idx = 0
                        self._open_camera_ctx(ctx, eff_fps)
                        grabbed = ctx.source.read_frame()
                    except Exception as exc:
                        ctx.finished = True
                        ctx.status = "error"
                        ctx.last_error = str(exc)
                        self._record_error(f"[{ctx.record.name}] Error al reiniciar video: {exc}")
                        return None
                    if grabbed is None:
                        ctx.finished = True
                        ctx.status = "eof"
                        return None
                else:
                    ctx.finished = True
                    ctx.status = "eof"
                    return None
            ctx.frames_read_total += 1
            raw = grabbed

        if raw is None:
            return None

        ts = float(ctx.frames_read_total) / safe_fps
        ctx.media_elapsed_sec = ts
        ctx.last_raw_ts = ts
        return raw, ts

    def _run_loop(self, ready_cams: list[tuple[CameraRecord, CameraGeometryConfig]]) -> None:
        ctxs = list(self._camera_ctxs.values())
        try:
            eval_cfg, occ_cfg = self._load_configs()
            evaluator = MultiCameraEvaluator(eval_cfg)
            p4_map: dict[tuple[str, str], Any] = {}
            geoms: list[CameraGeometryConfig] = []

            for ctx in ctxs:
                if self._stop_event.is_set():
                    return
                try:
                    self._open_camera_ctx(ctx, 25.0)
                    # Evaluar visibilidad estática (Fase 4) sin bloquear en exceso.
                    if ctx.record.source_type == SourceType.VIDEO_FILE:
                        samples, dec_fps = sample_video_frames(
                            Path(str(ctx.record.resolved_source())),
                            num_samples=min(6, eval_cfg.num_temporal_samples),
                        )
                    else:
                        first_frame = ctx.source.read_frame() if ctx.source is not None else None
                        samples = [first_frame.image] if first_frame is not None else []
                        dec_fps = ctx.fps
                    if samples:
                        p4_list = evaluator.evaluate_camera(
                            CameraEvaluationInput(ctx.geometry, ctx.record.name, samples, declared_fps=dec_fps)
                        )
                        for ev in p4_list:
                            p4_map[(ev.camera_id, ev.local_space_id)] = ev
                        geoms.append(ctx.geometry)
                    else:
                        ctx.status = "error"
                        ctx.last_error = "No se obtuvieron fotogramas iniciales."
                        self._record_error(f"[{ctx.record.name}] {ctx.last_error}")
                except Exception as exc:
                    ctx.status = "error"
                    ctx.last_error = str(exc)
                    self._record_error(f"[{ctx.record.name}] No se pudo abrir la fuente: {exc}")

            if not geoms:
                self.status = "error"
                self._publish_status_event()
                return

            engine = OccupancyEngine(occ_cfg, geoms, p4_map, mappings=None)
            seen_transition_count = 0

            has_live = any(c.record.source_type != SourceType.VIDEO_FILE for c in ctxs)
            ref_fps = max((c.fps for c in ctxs if c.fps > 0), default=25.0)
            nominal_dt = max(0.04, min(1.0, float(self.frame_step) / max(1.0, ref_fps)))
            for ctx in ctxs:
                eff_fps = min(max(1.0, ctx.fps), 1.0 / nominal_dt)
                ctx.tracker, ctx.pedestrian_tracker = self._create_trackers(eff_fps)

            with self._data_lock:
                self.status = "running"
                self.updated_at = utc_now_iso()
            self._publish_status_event()

            global_step = 0
            session_ts = 0.0
            wall_prev = time.perf_counter()
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.1)
                    wall_prev = time.perf_counter()
                    continue

                t_cycle_start = time.perf_counter()
                if has_live:
                    if global_step > 0:
                        session_ts += max(0.0, t_cycle_start - wall_prev)
                    wall_prev = t_cycle_start
                else:
                    if global_step > 0:
                        session_ts += nominal_dt

                frame_inputs: dict[str, CameraFrameInput] = {}
                any_active = False

                for ctx in ctxs:
                    if ctx.finished or ctx.source is None or ctx.processor is None or ctx.tracker is None:
                        continue
                    any_active = True

                    eff_fps = min(max(1.0, ctx.fps), 1.0 / nominal_dt)
                    synced = self._read_camera_synced_frame(ctx, session_ts, eff_fps)
                    if self._stop_event.is_set():
                        break
                    if synced is None:
                        continue

                    raw, ts = synced

                    processed = ctx.processor.process(raw)
                    t_inf = time.perf_counter()
                    scene_batch = self.detector_pool.detect_scene_threadsafe(processed)
                    ctx.inference_ms = (time.perf_counter() - t_inf) * 1000.0

                    dets = list(scene_batch.vehicles)
                    ped_dets = list(scene_batch.pedestrians)
                    tracked = ctx.tracker.update(
                        dets,
                        processed.frame_id,
                        ts,
                        processed.original_resolution,
                        ctx.record.camera_id,
                    )
                    lost = ctx.tracker.get_lost_tracks()
                    tracked_peds = (
                        ctx.pedestrian_tracker.update(
                            ped_dets,
                            processed.frame_id,
                            ts,
                            processed.original_resolution,
                            ctx.record.camera_id,
                        )
                        if ctx.pedestrian_tracker is not None
                        else []
                    )
                    ctx.last_vehicles = list(tracked)
                    ctx.last_pedestrians = list(tracked_peds)

                    display_img = (
                        self._draw_vehicle_boxes(raw.image, tracked, tracked_peds)
                        if self.show_vehicle_boxes
                        else raw.image
                    )
                    jpeg = encode_jpeg(display_img, quality=76)

                    with self._data_lock:
                        ctx.latest_frame_bgr = raw.image.copy()
                        ctx.latest_jpeg = jpeg
                        ctx.frames_processed += 1

                    frame_inputs[ctx.record.camera_id] = CameraFrameInput(
                        camera_id=ctx.record.camera_id,
                        frame_id=processed.frame_id,
                        timestamp=ts,
                        tracked_vehicles=tuple(tracked + lost),
                        raw_detections=tuple(dets),
                        tracked_pedestrians=tuple(tracked_peds),
                        raw_pedestrians=tuple(ped_dets),
                    )

                if not any_active:
                    break

                global_step += 1
                engine.process_timestep(frame_inputs, timestamp=session_ts, frame_id=global_step)
                cycle_elapsed = max(1e-3, time.perf_counter() - t_cycle_start)
                for ctx in ctxs:
                    if ctx.record.camera_id in frame_inputs:
                        ctx.processing_fps = 1.0 / cycle_elapsed
                        ctx.capture_fps = min(ctx.fps, ctx.processing_fps * self.frame_step)

                all_transitions = engine.get_transition_history()
                if len(all_transitions) > seen_transition_count:
                    new_events = all_transitions[seen_transition_count:]
                    seen_transition_count = len(all_transitions)
                    for ev in new_events:
                        cid = ev.global_space_id.split(":", 1)[0]
                        lid = ev.global_space_id.split(":", 1)[1] if ":" in ev.global_space_id else ev.global_space_id
                        te = TransitionEventDTO(
                            global_space_id=ev.global_space_id,
                            local_space_id=lid,
                            camera_id=cid,
                            previous_status=ev.previous_status.value,
                            new_status=ev.new_status.value,
                            timestamp=round(float(ev.timestamp), 2),
                            evidence_solidity_score=round(float(ev.confidence), 3),
                            reason_es=ev.reason,
                        )
                        with self._data_lock:
                            self._transitions.appendleft(te)
                        self.ws_hub.publish_from_thread(
                            self.installation_id,
                            WebSocketEnvelopeDTO(
                                event="transition_event",
                                timestamp=utc_now_iso(),
                                payload=te.model_dump(),
                            ),
                        )

                state_dto = self._snapshot_engine_state(engine, ctxs)
                with self._data_lock:
                    self._latest_state_dto = state_dto
                    self.updated_at = state_dto.updated_at
                self.ws_hub.publish_from_thread(
                    self.installation_id,
                    WebSocketEnvelopeDTO(
                        event="occupancy_tick",
                        timestamp=state_dto.updated_at,
                        payload=state_dto.model_dump(),
                    ),
                )

                # Pequeño pacing para no saturar CPU cuando se procesa un video local rápido.
                elapsed = time.perf_counter() - t_cycle_start
                target_period = 0.14 if self.frame_step >= 3 else 0.08
                if elapsed < target_period:
                    time.sleep(target_period - elapsed)
        except Exception as exc:
            logger.exception("Error crítico en sesión %s", self.installation_id)
            self.status = "error"
            self._record_error(f"Error en el motor de detección: {exc}")
            self._publish_status_event()
        finally:
            for ctx in ctxs:
                if ctx.source is not None:
                    try:
                        ctx.source.close()
                    except Exception:
                        pass
                    ctx.source = None
            if not self._stop_event.is_set() and self.status != "error":
                self.status = "stopped"
                self.updated_at = utc_now_iso()
                self._publish_status_event()

    def _snapshot_engine_state(
        self,
        engine: OccupancyEngine,
        ctxs: list[_CameraWorkerCtx],
    ) -> SessionStateDTO:
        cur = engine.get_current_states()
        spaces_dto: list[SpaceOccupancyDTO] = []
        free_c = occ_c = unk_c = 0
        for ctx in ctxs:
            geom = ctx.geometry
            for sp in geom.spaces:
                gid = f"{ctx.record.camera_id}:{sp.space_id}"
                st = cur.get(gid)
                px_poly = sp.to_pixel_polygon(geom.reference_resolution)
                if st is None:
                    status_val = OccupancyStatus.UNKNOWN.value
                    solidity = 0.0
                    vis = 0.0
                    contrib: list[str] = []
                    tracks: list[int] = []
                    reason = "Esperando primera evaluación del espacio."
                    last_chg = None
                    frames_in = 0
                    secs_in = 0.0
                else:
                    status_val = st.status.value
                    solidity = float(st.confidence)
                    vis = float(st.instant_effective_visibility)
                    contrib = list(st.contributing_cameras)
                    tracks = [int(tid) for _, tid in st.contributing_vehicles]
                    reason = "; ".join(st.reasons) if st.reasons else "Estado estabilizado por el motor."
                    last_chg = round(float(st.last_reliable_timestamp), 2) if st.last_reliable_timestamp is not None else None
                    frames_in = 0
                    secs_in = (
                        round(max(0.0, float(st.timestamp) - float(st.last_reliable_timestamp)), 2)
                        if st.last_reliable_timestamp is not None
                        else 0.0
                    )

                if status_val == OccupancyStatus.FREE.value:
                    free_c += 1
                elif status_val == OccupancyStatus.OCCUPIED.value:
                    occ_c += 1
                else:
                    unk_c += 1

                spaces_dto.append(
                    SpaceOccupancyDTO(
                        global_space_id=gid,
                        local_space_id=sp.space_id,
                        camera_id=ctx.record.camera_id,
                        status=status_val,  # type: ignore[arg-type]
                        status_label_es=_STATUS_LABEL_ES[status_val],
                        evidence_solidity_score=round(solidity, 3),
                        instant_visibility=round(vis, 3),
                        contributing_cameras=contrib,
                        associated_track_ids=tracks,
                        polygon_normalized=[(round(x, 5), round(y, 5)) for x, y in sp.polygon_normalized],
                        polygon_px=[(round(x, 1), round(y, 1)) for x, y in px_poly],
                        reason_es=reason,
                        last_change_timestamp=last_chg,
                        frames_in_current_state=frames_in,
                        seconds_in_current_state=secs_in,
                        unknown_reason_code=(st.unknown_reason_code.value if st is not None else "none"),
                        pedestrian_count=(st.diagnostic.pedestrian_count if (st is not None and st.diagnostic is not None) else 0),
                    )
                )

        total = len(spaces_dto)
        decided = free_c + occ_c
        summary = OccupancySummaryDTO(
            total_spaces=total,
            free_count=free_c,
            occupied_count=occ_c,
            unknown_count=unk_c,
            decided_spaces=decided,
            occupancy_rate_over_decided=round((occ_c / decided) * 100.0, 1) if decided > 0 else None,
            occupancy_rate_over_total=round((occ_c / total) * 100.0, 1) if total > 0 else 0.0,
        )

        cams_dto = [
            CameraRuntimeHealthDTO(
                camera_id=ctx.record.camera_id,
                name=ctx.record.name,
                source_type=ctx.record.source_type.value,
                status=ctx.status,
                width=ctx.record.width,
                height=ctx.record.height,
                capture_fps=round(ctx.capture_fps, 1),
                processing_fps=round(ctx.processing_fps, 1),
                inference_ms=round(ctx.inference_ms, 1),
                frames_processed=ctx.frames_processed,
                active_vehicles_count=len(ctx.last_vehicles),
                active_pedestrians_count=len(ctx.last_pedestrians),
                has_valid_calibration=True,
                spaces_count=len(ctx.geometry.spaces),
                stream_url=f"/api/streams/cameras/{ctx.record.camera_id}/mjpeg",
                snapshot_url=f"/api/streams/cameras/{ctx.record.camera_id}/snapshot.jpg",
                last_error=ctx.last_error,
            )
            for ctx in ctxs
        ]

        with self._data_lock:
            transitions = list(self._transitions)
            errors = list(self._errors)

        return SessionStateDTO(
            installation_id=self.installation_id,
            status=self.status,  # type: ignore[arg-type]
            started_at=self.started_at,
            updated_at=utc_now_iso(),
            frame_step=self.frame_step,
            loop_video=self.loop_video,
            show_vehicle_boxes=self.show_vehicle_boxes,
            summary=summary,
            cameras=cams_dto,
            spaces=spaces_dto,
            recent_transitions=transitions,
            errors=errors,
        )


class SessionManager:
    """Administrador global de workers por instalación."""

    def __init__(
        self,
        persistence: AppPersistence,
        ws_hub: WebSocketHub,
        model_path: str = "models/yolo11s.pt",
    ) -> None:
        self.persistence = persistence
        self.ws_hub = ws_hub
        self.detector_pool = SharedDetectorPool(model_path=model_path)
        self._workers: dict[str, InstallationSessionWorker] = {}
        self._lock = threading.RLock()

    def get_worker(self, installation_id: str) -> InstallationSessionWorker:
        with self._lock:
            worker = self._workers.get(installation_id)
            if worker is None:
                worker = InstallationSessionWorker(
                    installation_id=installation_id,
                    persistence=self.persistence,
                    detector_pool=self.detector_pool,
                    ws_hub=self.ws_hub,
                )
                self._workers[installation_id] = worker
            return worker

    def status_map(self) -> dict[str, str]:
        with self._lock:
            return {iid: w.status for iid, w in self._workers.items()}

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for w in self._workers.values() if w.is_active())

    def get_camera_runtime(
        self,
        camera_id: str,
    ) -> tuple[bool, np.ndarray | None, bytes | None, list[Any], dict[str, dict[str, Any]]]:
        with self._lock:
            for worker in self._workers.values():
                if camera_id in worker._camera_ctxs and worker.status in ("running", "paused", "starting"):
                    frame_bgr, vehicles = worker.get_latest_camera_frame_bgr(camera_id)
                    jpeg = worker.get_latest_camera_jpeg(camera_id)
                    state_dto = worker.get_state_dto()
                    st_map = {
                        sp.global_space_id: {
                            "status": sp.status,
                            "evidence_solidity_score": sp.evidence_solidity_score,
                        }
                        for sp in state_dto.spaces
                        if sp.camera_id == camera_id
                    }
                    return True, frame_bgr, jpeg, vehicles, st_map
        return False, None, None, [], {}

    def stop_and_remove(self, installation_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(installation_id, None)
        if worker is not None:
            worker.stop()

    def shutdown_all(self) -> None:
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for w in workers:
            w.stop()
