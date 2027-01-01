"""Seguimiento aislado de peatones (COCO ID 0) mediante instancia dedicada de ByteTrack.

Nunca comparte estado ni identificadores con ``ByteTrackTracker`` de vehículos.
Calcula permanencia (``dwell_seconds``) y desplazamiento para distinguir
personas que cruzan rápidamente de personas detenidas frente a un espacio.
"""

from collections import deque
from collections.abc import Sequence
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from app.common.exceptions import TrackingError
from app.detection.detection_models import COCO_PERSON_CLASS_ID, PedestrianDetection
from app.tracking.bytetrack_tracker import compute_effective_max_frames_lost
from app.tracking.tracking_models import TrackState, TrackedPedestrian, TrackerConfig


class _PedestrianBatchAdapter:
    """Adaptador NumPy compatible con ``BYTETracker.update()``."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return int(len(self.conf))

    def __getitem__(self, mask: Any) -> "_PedestrianBatchAdapter":
        return _PedestrianBatchAdapter(
            xywh=self.xywh[mask],
            conf=self.conf[mask],
            cls=self.cls[mask],
        )


def _to_adapter(detections: Sequence[PedestrianDetection]) -> _PedestrianBatchAdapter:
    if not detections:
        return _PedestrianBatchAdapter(
            xywh=np.empty((0, 4), dtype=np.float32),
            conf=np.empty((0,), dtype=np.float32),
            cls=np.empty((0,), dtype=np.float32),
        )
    xywh = np.empty((len(detections), 4), dtype=np.float32)
    conf = np.empty((len(detections),), dtype=np.float32)
    cls = np.empty((len(detections),), dtype=np.float32)
    for i, det in enumerate(detections):
        cx, cy = det.center
        xywh[i] = (cx, cy, det.width, det.height)
        conf[i] = det.confidence
        cls[i] = float(COCO_PERSON_CLASS_ID)
    return _PedestrianBatchAdapter(xywh=xywh, conf=conf, cls=cls)


def _clamp_bbox(
    raw_xyxy: tuple[float, float, float, float],
    frame_resolution: tuple[int, int],
) -> tuple[float, float, float, float] | None:
    orig_w, orig_h = frame_resolution
    x1 = max(0.0, min(float(orig_w), raw_xyxy[0]))
    y1 = max(0.0, min(float(orig_h), raw_xyxy[1]))
    x2 = max(0.0, min(float(orig_w), raw_xyxy[2]))
    y2 = max(0.0, min(float(orig_h), raw_xyxy[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


class _PedestrianKinematics:
    __slots__ = ("first_seen_ts", "samples")

    def __init__(self, timestamp: float, foot: tuple[float, float]) -> None:
        self.first_seen_ts = timestamp
        self.samples: deque[tuple[float, tuple[float, float]]] = deque([(timestamp, foot)])


class PedestrianTracker:
    """Tracker de peatones aislado por cámara con cinemática corta."""

    def __init__(
        self,
        config: TrackerConfig | None = None,
        *,
        stationary_min_seconds: float = 3.0,
        motion_window_seconds: float = 2.0,
    ) -> None:
        self.config = config if config is not None else TrackerConfig(
            track_high_thresh=0.30,
            track_low_thresh=0.10,
            new_track_thresh=0.30,
            match_thresh=0.75,
            track_buffer=20,
            frame_rate=30.0,
        )
        self.stationary_min_seconds = max(0.5, float(stationary_min_seconds))
        self.motion_window_seconds = max(0.5, float(motion_window_seconds))
        self._effective_max_frames_lost = compute_effective_max_frames_lost(
            track_buffer=self.config.track_buffer,
            frame_rate=self.config.frame_rate,
        )
        self._tracker = self._create_internal_tracker()
        self._internal_to_ped_id: dict[int, int] = {}
        self._next_ped_id: int = 1
        self._kinematics: dict[int, _PedestrianKinematics] = {}

    def _create_internal_tracker(self) -> BYTETracker:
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

    def _map_id(self, internal_id: int) -> int:
        ped_id = self._internal_to_ped_id.get(internal_id)
        if ped_id is None:
            ped_id = self._next_ped_id
            self._next_ped_id += 1
            self._internal_to_ped_id[internal_id] = ped_id
        return ped_id

    def update(
        self,
        detections: Sequence[PedestrianDetection],
        frame_id: int,
        timestamp: float,
        frame_resolution: tuple[int, int],
        camera_id: str,
    ) -> list[TrackedPedestrian]:
        """Actualiza trayectorias de peatones y retorna ``TrackedPedestrian`` activos."""
        for det in detections:
            if det.class_id != COCO_PERSON_CLASS_ID:
                raise TrackingError(
                    f"PedestrianTracker solo acepta class_id={COCO_PERSON_CLASS_ID} "
                    f"(recibido: {det.class_id})."
                )

        adapter = _to_adapter(detections)
        try:
            output = self._tracker.update(adapter)
        except Exception as exc:
            raise TrackingError(
                f"Error actualizando PedestrianTracker en camera_id='{camera_id}', "
                f"frame_id={frame_id}: {exc}"
            ) from exc

        active: list[TrackedPedestrian] = []
        seen_ids: set[int] = set()
        for row in output:
            bbox = _clamp_bbox(
                (float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                frame_resolution=frame_resolution,
            )
            if bbox is None:
                continue
            ped_id = self._map_id(int(row[4]))
            confidence = max(0.0, min(1.0, float(row[5])))
            foot = ((bbox[0] + bbox[2]) / 2.0, bbox[3])
            height = max(1.0, bbox[3] - bbox[1])

            kin = self._kinematics.get(ped_id)
            if kin is None:
                kin = _PedestrianKinematics(timestamp, foot)
                self._kinematics[ped_id] = kin
            else:
                if timestamp >= kin.samples[-1][0]:
                    kin.samples.append((timestamp, foot))
                cutoff = timestamp - self.motion_window_seconds
                while len(kin.samples) > 2 and kin.samples[0][0] < cutoff:
                    kin.samples.popleft()

            dwell = max(0.0, timestamp - kin.first_seen_ts)
            t0, p0 = kin.samples[0]
            t1, p1 = kin.samples[-1]
            dt = max(0.0, t1 - t0)
            disp = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
            speed = (disp / dt) if dt > 1e-6 else 0.0
            is_stationary = (
                dwell >= self.stationary_min_seconds
                and disp <= max(18.0, 0.35 * height)
            )

            seen_ids.add(ped_id)
            active.append(
                TrackedPedestrian(
                    track_id=ped_id,
                    camera_id=camera_id,
                    confidence=confidence,
                    bbox=bbox,
                    frame_id=frame_id,
                    timestamp=timestamp,
                    frame_resolution=frame_resolution,
                    track_state=TrackState.ACTIVE,
                    first_seen_timestamp=kin.first_seen_ts,
                    dwell_seconds=dwell,
                    displacement_px=disp,
                    speed_px_per_sec=speed,
                    is_stationary=is_stationary,
                )
            )

        # Podar memoria cinemática de peatones que ya salieron de escena.
        cutoff_stale = timestamp - max(self.motion_window_seconds * 3.0, 6.0)
        stale_ids = [
            pid
            for pid, kin in self._kinematics.items()
            if pid not in seen_ids and kin.samples[-1][0] < cutoff_stale
        ]
        for pid in stale_ids:
            self._kinematics.pop(pid, None)

        return active

    def reset(self) -> None:
        self._tracker = self._create_internal_tracker()
        self._internal_to_ped_id.clear()
        self._next_ped_id = 1
        self._kinematics.clear()
