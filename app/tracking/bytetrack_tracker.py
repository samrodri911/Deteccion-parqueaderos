"""Implementación desacoplada de seguimiento con ByteTrack (Ultralytics 8.4.x).

Encapsula completamente ``BYTETracker`` y los objetos ``STrack`` internos para
que ningún módulo externo dependa de Ultralytics.

Detalles verificados en ``ultralytics==8.4.251``:
    - ``BYTETracker.__init__(args)`` NO recibe ``frame_rate`` y asigna
      ``self.max_frames_lost = args.track_buffer`` directamente en número de
      llamadas a ``update()``.
    - Para preservar la misma duración real de oclusión en segundos cuando el
      sistema muestrea 1 de cada ``N`` fotogramas, esta clase calcula una sola vez:
      ``effective_max_frames_lost = max(1, round((track_buffer / 30.0) * frame_rate))``.
    - ``BYTETracker.update(results, img=None)`` espera un objeto NumPy-backed con
      atributos ``xywh``, ``conf``, ``cls``, soporte ``len()`` e indexado booleano.
"""

import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
from ultralytics.trackers.basetrack import TrackState as UltraTrackState
from ultralytics.trackers.byte_tracker import BYTETracker

from app.common.exceptions import TrackingError
from app.detection.detection_models import COCO_VEHICLE_CLASSES, VehicleDetection
from app.tracking.tracker import BaseTracker
from app.tracking.tracking_models import TrackState, TrackedVehicle, TrackerConfig

logger = logging.getLogger(__name__)


def compute_effective_frame_rate(
    source_fps: float | None,
    frame_step: int = 1,
    inference_interval: int = 1,
    fallback_fps: float = 30.0,
) -> float:
    """Calcula la frecuencia efectiva de actualización del tracker (Hz)."""
    base_fps = source_fps if (source_fps is not None and source_fps > 0) else fallback_fps
    divisor = max(1, frame_step) * max(1, inference_interval)
    return base_fps / float(divisor)


def compute_effective_max_frames_lost(track_buffer: int, frame_rate: float) -> int:
    """Convierte ``track_buffer`` (en frames equivalentes a 30 FPS) a llamadas de ``update()``."""
    duration_seconds = track_buffer / 30.0
    return max(1, int(round(duration_seconds * frame_rate)))


class _DetectionBatchAdapter:
    """Adaptador NumPy que expone la interfaz mínima esperada por ``BYTETracker.update()``."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, mask: Any) -> "_DetectionBatchAdapter":
        return _DetectionBatchAdapter(
            xywh=self.xywh[mask],
            conf=self.conf[mask],
            cls=self.cls[mask],
        )


def _to_bytetrack_input(detections: list[VehicleDetection]) -> _DetectionBatchAdapter:
    """Convierte ``list[VehicleDetection]`` al formato ``(xywh, conf, cls)`` en NumPy."""
    if not detections:
        return _DetectionBatchAdapter(
            xywh=np.empty((0, 4), dtype=np.float32),
            conf=np.empty((0,), dtype=np.float32),
            cls=np.empty((0,), dtype=np.float32),
        )

    xywh = np.empty((len(detections), 4), dtype=np.float32)
    conf = np.empty((len(detections),), dtype=np.float32)
    cls = np.empty((len(detections),), dtype=np.float32)

    for idx, det in enumerate(detections):
        cx, cy = det.center
        xywh[idx] = (cx, cy, det.width, det.height)
        conf[idx] = det.confidence
        cls[idx] = float(det.class_id)

    return _DetectionBatchAdapter(xywh=xywh, conf=conf, cls=cls)


def _clamp_bbox(
    raw_xyxy: tuple[float, float, float, float],
    frame_resolution: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    """Asegura que la caja predicha por Kalman esté dentro del fotograma original."""
    orig_w, orig_h = frame_resolution
    x1 = max(0.0, min(float(orig_w), raw_xyxy[0]))
    y1 = max(0.0, min(float(orig_h), raw_xyxy[1]))
    x2 = max(0.0, min(float(orig_w), raw_xyxy[2]))
    y2 = max(0.0, min(float(orig_h), raw_xyxy[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def _map_state(ultra_state: int) -> TrackState:
    if ultra_state == UltraTrackState.Tracked:
        return TrackState.ACTIVE
    if ultra_state == UltraTrackState.Lost:
        return TrackState.LOST
    return TrackState.REMOVED


class ByteTrackTracker(BaseTracker):
    """Envoltorio aislado por sesión sobre ``ultralytics.trackers.byte_tracker.BYTETracker``."""

    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config if config is not None else TrackerConfig()
        self._effective_max_frames_lost = compute_effective_max_frames_lost(
            track_buffer=self.config.track_buffer,
            frame_rate=self.config.frame_rate,
        )
        self._tracker = self._create_internal_tracker()
        self._internal_to_session_id: dict[int, int] = {}
        self._next_session_id: int = 1
        self._class_names: dict[int, str] = dict(COCO_VEHICLE_CLASSES)
        self._last_lost: list[TrackedVehicle] = []
        self._last_removed: list[TrackedVehicle] = []

        logger.info(
            "ByteTrack inicializado | frame_rate=%.2fHz | track_buffer_30fps=%d | "
            "max_frames_lost_efectivo=%d (%.2fs) | high=%.2f | low=%.2f | new=%.2f | match=%.2f",
            self.config.frame_rate,
            self.config.track_buffer,
            self._effective_max_frames_lost,
            self.config.track_buffer / 30.0,
            self.config.track_high_thresh,
            self.config.track_low_thresh,
            self.config.new_track_thresh,
            self.config.match_thresh,
        )

    @property
    def effective_max_frames_lost(self) -> int:
        """Número real de actualizaciones toleradas sin detección antes de expirar."""
        return self._effective_max_frames_lost

    def _create_internal_tracker(self) -> BYTETracker:
        # Escalamos UNA sola vez porque BYTETracker (8.4.251) hace:
        # self.max_frames_lost = args.track_buffer
        args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=self.config.track_high_thresh,
            track_low_thresh=self.config.track_low_thresh,
            new_track_thresh=self.config.new_track_thresh,
            track_buffer=self._effective_max_frames_lost,
            match_thresh=self.config.match_thresh,
            fuse_score=self.config.fuse_score,
        )
        return BYTETracker(args)

    def _map_session_id(self, internal_id: int) -> int:
        """Asigna IDs persistentes aislados por instancia sin tocar contadores globales."""
        session_id = self._internal_to_session_id.get(internal_id)
        if session_id is None:
            session_id = self._next_session_id
            self._next_session_id += 1
            self._internal_to_session_id[internal_id] = session_id
        return session_id

    def _strack_to_vehicle(
        self,
        strack: Any,
        camera_id: str,
        frame_id: int,
        timestamp: float,
        frame_resolution: tuple[int, int],
        forced_state: TrackState | None = None,
    ) -> TrackedVehicle | None:
        tlbr = strack.xyxy
        bbox = _clamp_bbox(
            (float(tlbr[0]), float(tlbr[1]), float(tlbr[2]), float(tlbr[3])),
            frame_resolution=frame_resolution,
        )
        if bbox is None:
            return None

        class_id = int(strack.cls)
        class_name = self._class_names.get(class_id, f"class_{class_id}")
        confidence = max(0.0, min(1.0, float(strack.score)))
        session_id = self._map_session_id(int(strack.track_id))
        state = forced_state if forced_state is not None else _map_state(int(strack.state))

        return TrackedVehicle(
            track_id=session_id,
            camera_id=camera_id,
            class_id=class_id,
            class_name=class_name,
            confidence=confidence,
            bbox=bbox,
            frame_id=frame_id,
            timestamp=timestamp,
            frame_resolution=frame_resolution,
            track_state=state,
        )

    def update(
        self,
        detections: list[VehicleDetection],
        frame_id: int,
        timestamp: float,
        frame_resolution: tuple[int, int],
        camera_id: str,
    ) -> list[TrackedVehicle]:
        """Actualiza ByteTrack con detecciones y retorna vehículos activos (``ACTIVE``)."""
        for det in detections:
            if det.class_id == 0:
                raise TrackingError(
                    "Las detecciones de personas (class_id=0) no pueden ingresar a "
                    "ByteTrackTracker de vehículos."
                )
            self._class_names.setdefault(det.class_id, det.class_name)

        adapter = _to_bytetrack_input(detections)
        try:
            output = self._tracker.update(adapter)
        except Exception as exc:
            raise TrackingError(
                f"Error actualizando ByteTrack en camera_id='{camera_id}', "
                f"frame_id={frame_id}: {exc}"
            ) from exc

        active: list[TrackedVehicle] = []
        for row in output:
            # Formato retornado por BYTETracker.update(): [x1, y1, x2, y2, track_id, score, cls, idx]
            bbox = _clamp_bbox(
                (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                frame_resolution=frame_resolution,
            )
            if bbox is None:
                continue

            internal_id = int(row[4])
            confidence = max(0.0, min(1.0, float(row[5])))
            class_id = int(row[6])
            class_name = self._class_names.get(class_id, f"class_{class_id}")
            session_id = self._map_session_id(internal_id)

            active.append(
                TrackedVehicle(
                    track_id=session_id,
                    camera_id=camera_id,
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox=bbox,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    frame_resolution=frame_resolution,
                    track_state=TrackState.ACTIVE,
                )
            )

        # Estados reales adicionales expuestos por BYTETracker (sin filtrar objetos STrack).
        lost_vehicles: list[TrackedVehicle] = []
        for st in self._tracker.lost_stracks:
            tv = self._strack_to_vehicle(
                st,
                camera_id=camera_id,
                frame_id=frame_id,
                timestamp=timestamp,
                frame_resolution=frame_resolution,
                forced_state=TrackState.LOST,
            )
            if tv is not None:
                lost_vehicles.append(tv)
        self._last_lost = lost_vehicles

        removed_frame = getattr(self._tracker, "removed_stracks_frame", [])
        removed_vehicles: list[TrackedVehicle] = []
        for st in removed_frame:
            tv = self._strack_to_vehicle(
                st,
                camera_id=camera_id,
                frame_id=frame_id,
                timestamp=timestamp,
                frame_resolution=frame_resolution,
                forced_state=TrackState.REMOVED,
            )
            if tv is not None:
                removed_vehicles.append(tv)
        self._last_removed = removed_vehicles

        return active

    def get_lost_tracks(self) -> list[TrackedVehicle]:
        """Retorna una copia de las trayectorias en estado ``LOST``."""
        return list(self._last_lost)

    def get_removed_tracks(self) -> list[TrackedVehicle]:
        """Retorna una copia de las trayectorias pasadas a ``REMOVED`` en el último paso."""
        return list(self._last_removed)

    def reset(self) -> None:
        """Reinicia el estado interno de esta instancia sin afectar otros trackers."""
        self._tracker = self._create_internal_tracker()
        self._internal_to_session_id.clear()
        self._next_session_id = 1
        self._last_lost = []
        self._last_removed = []
