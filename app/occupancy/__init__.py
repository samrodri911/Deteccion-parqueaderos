"""Motor inteligente de ocupación de espacios (Fase 5)."""

from app.occupancy.occupancy_engine import OccupancyEngine, load_occupancy_config
from app.occupancy.occupancy_models import (
    CameraFrameInput,
    CameraSpaceObservation,
    FusedSpaceObservation,
    OccupancyConfig,
    OccupancyError,
    OccupancyStatus,
    ParkingSpaceState,
    StateTransitionEvent,
    TrackKinematicSnapshot,
    VehicleMatchRole,
    VehicleSpaceEvidence,
)
from app.occupancy.occupancy_rules import (
    TrackMotionTracker,
    evaluate_camera_frame_observations,
    fuse_camera_observations,
)
from app.occupancy.temporal_stabilizer import TemporalStabilizer

__all__ = [
    "CameraFrameInput",
    "CameraSpaceObservation",
    "FusedSpaceObservation",
    "OccupancyConfig",
    "OccupancyEngine",
    "OccupancyError",
    "OccupancyStatus",
    "ParkingSpaceState",
    "StateTransitionEvent",
    "TemporalStabilizer",
    "TrackKinematicSnapshot",
    "TrackMotionTracker",
    "VehicleMatchRole",
    "VehicleSpaceEvidence",
    "evaluate_camera_frame_observations",
    "fuse_camera_observations",
    "load_occupancy_config",
]
