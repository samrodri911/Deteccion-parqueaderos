"""Pruebas unitarias e integración real para ByteTrackTracker (Ultralytics 8.4.x)."""

import pytest
from ultralytics.trackers.basetrack import BaseTrack

from app.detection.detection_models import VehicleDetection
from app.tracking.bytetrack_tracker import (
    ByteTrackTracker,
    compute_effective_frame_rate,
    compute_effective_max_frames_lost,
)
from app.tracking.tracking_models import TrackState, TrackedVehicle, TrackerConfig


def _make_det(
    frame_id: int,
    x1: float,
    y1: float,
    w: float = 100.0,
    h: float = 60.0,
    conf: float = 0.9,
    class_id: int = 2,
    class_name: str = "car",
    camera_id: str = "cam_01",
    res: tuple[int, int] = (1280, 720),
    timestamp: float = 0.0,
) -> VehicleDetection:
    return VehicleDetection(
        camera_id=camera_id,
        frame_id=frame_id,
        timestamp=timestamp,
        class_id=class_id,
        class_name=class_name,
        confidence=conf,
        bbox=(x1, y1, x1 + w, y1 + h),
        frame_resolution=res,
    )


def test_effective_frame_rate_and_buffer_scaling_no_double_scale() -> None:
    assert compute_effective_frame_rate(30.0, frame_step=1, inference_interval=1) == pytest.approx(30.0)
    assert compute_effective_frame_rate(30.0, frame_step=3, inference_interval=1) == pytest.approx(10.0)
    assert compute_effective_frame_rate(30.0, frame_step=3, inference_interval=2) == pytest.approx(5.0)
    assert compute_effective_frame_rate(None, frame_step=2, inference_interval=1, fallback_fps=20.0) == pytest.approx(10.0)

    # track_buffer=30 @30FPS == 1.0 segundo de oclusión tolerada.
    assert compute_effective_max_frames_lost(track_buffer=30, frame_rate=30.0) == 30
    assert compute_effective_max_frames_lost(track_buffer=30, frame_rate=10.0) == 10
    assert compute_effective_max_frames_lost(track_buffer=30, frame_rate=5.0) == 5


def test_persistent_track_id_and_real_contract() -> None:
    tracker = ByteTrackTracker(TrackerConfig(frame_rate=30.0, track_buffer=30))
    ids_seen: set[int] = set()
    last_tracked: list[TrackedVehicle] = []

    for f in range(10):
        det = _make_det(frame_id=f, x1=100.0 + f * 5.0, y1=200.0, timestamp=f / 30.0)
        tracked = tracker.update([det], f, f / 30.0, (1280, 720), "cam_01")
        assert len(tracked) == 1
        tv = tracked[0]
        assert isinstance(tv, TrackedVehicle)
        assert tv.track_state == TrackState.ACTIVE
        assert tv.camera_id == "cam_01"
        assert tv.frame_resolution == (1280, 720)
        assert tv.bottom_center[1] == pytest.approx(tv.bbox[3])
        ids_seen.add(tv.track_id)
        last_tracked = tracked

    assert ids_seen == {1}
    assert last_tracked[0].track_id == 1


@pytest.mark.parametrize("frame_step", [1, 3, 6])
def test_same_occlusion_duration_survives_across_sampling_rates(frame_step: int) -> None:
    """Una oclusión real de 0.6s debe sobrevivir con track_buffer=30 (1.0s) en cualquier muestreo."""
    source_fps = 30.0
    effective_fps = compute_effective_frame_rate(source_fps, frame_step=frame_step)
    tracker = ByteTrackTracker(TrackerConfig(frame_rate=effective_fps, track_buffer=30))
    dt = 1.0 / effective_fps

    # Fase visible inicial (4 actualizaciones en la misma posición)
    initial_id = None
    step_idx = 0
    for _ in range(4):
        tracked = tracker.update(
            [_make_det(frame_id=step_idx * frame_step, x1=300.0, y1=250.0, timestamp=step_idx * dt)],
            step_idx * frame_step,
            step_idx * dt,
            (1280, 720),
            "cam_01",
        )
        assert len(tracked) == 1
        initial_id = tracked[0].track_id
        step_idx += 1

    # Oclusión real de 0.6 segundos (< 1.0 s tolerado por track_buffer=30).
    lost_updates = int(round(0.6 * effective_fps))
    saw_lost = False
    for _ in range(lost_updates):
        tracked = tracker.update([], step_idx * frame_step, step_idx * dt, (1280, 720), "cam_01")
        assert tracked == []
        if tracker.get_lost_tracks():
            saw_lost = True
            assert all(t.track_state == TrackState.LOST for t in tracker.get_lost_tracks())
        step_idx += 1
    assert saw_lost is True

    # Reaparición: debe conservar el mismo track_id.
    recovered = tracker.update(
        [_make_det(frame_id=step_idx * frame_step, x1=300.0, y1=250.0, timestamp=step_idx * dt)],
        step_idx * frame_step,
        step_idx * dt,
        (1280, 720),
        "cam_01",
    )
    assert len(recovered) == 1
    assert recovered[0].track_id == initial_id
    assert recovered[0].track_state == TrackState.ACTIVE


def test_track_expires_to_removed_after_buffer() -> None:
    tracker = ByteTrackTracker(TrackerConfig(frame_rate=10.0, track_buffer=15))  # 5 updates
    assert tracker.effective_max_frames_lost == 5

    for f in range(3):
        tracker.update([_make_det(frame_id=f, x1=200.0, y1=200.0)], f, f * 0.1, (1280, 720), "cam_01")

    removed_seen = False
    for f in range(3, 12):
        tracker.update([], f, f * 0.1, (1280, 720), "cam_01")
        if tracker.get_removed_tracks():
            removed_seen = True
            assert all(t.track_state == TrackState.REMOVED for t in tracker.get_removed_tracks())
            break
    assert removed_seen is True


def test_multiple_trackers_are_isolated_and_do_not_mutate_global_counter() -> None:
    global_count_before = getattr(BaseTrack, "_count", 0)
    tracker_a = ByteTrackTracker(TrackerConfig(frame_rate=30.0))
    tracker_b = ByteTrackTracker(TrackerConfig(frame_rate=30.0))

    res_a = tracker_a.update([_make_det(0, 100.0, 100.0, camera_id="cam_a")], 0, 0.0, (1280, 720), "cam_a")
    res_b = tracker_b.update([_make_det(0, 400.0, 300.0, camera_id="cam_b")], 0, 0.0, (1280, 720), "cam_b")

    assert res_a[0].track_id == 1
    assert res_b[0].track_id == 1
    assert res_a[0].camera_id == "cam_a"
    assert res_b[0].camera_id == "cam_b"

    tracker_a.reset()
    res_a2 = tracker_a.update([_make_det(1, 100.0, 100.0, camera_id="cam_a")], 1, 0.03, (1280, 720), "cam_a")
    res_b2 = tracker_b.update([_make_det(1, 400.0, 300.0, camera_id="cam_b")], 1, 0.03, (1280, 720), "cam_b")
    assert res_a2[0].track_id == 1
    assert res_b2[0].track_id == 1

    assert getattr(BaseTrack, "_count", 0) == global_count_before
