"""Orquestador del motor inteligente de ocupación con geometrías pre-indexadas (Fase 5)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from shapely.geometry import Polygon
import yaml

from app.calibration.coordinate_mapper import CoordinateMapper
from app.common.exceptions import ConfigurationError
from app.geometry.geometry_manager import CameraGeometryConfig
from app.geometry.parking_space import ZoneType
from app.occupancy.occupancy_models import (
    CameraFrameInput,
    CameraSpaceObservation,
    OccupancyConfig,
    OccupancyError,
    ParkingSpaceState,
    StateTransitionEvent,
)
from app.occupancy.occupancy_rules import (
    TrackMotionTracker,
    evaluate_camera_frame_observations,
    fuse_camera_observations,
)
from app.occupancy.temporal_stabilizer import TemporalStabilizer
from app.visibility.visibility_models import CameraSpaceEvaluation, PhysicalSpaceMapping


def load_occupancy_config(yaml_path: str | Path) -> OccupancyConfig:
    """Carga los parámetros configurables del motor de ocupación desde YAML."""
    path = Path(yaml_path)
    if not path.is_file():
        raise ConfigurationError(f"Archivo de configuración de ocupación no encontrado: '{path}'.")
    try:
        with path.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Error al parsear YAML '{path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigurationError(f"'{path}' debe contener un diccionario raíz.")

    allowed = {f for f in OccupancyConfig.__dataclass_fields__}
    kwargs = {k: v for k, v in raw.items() if k in allowed}
    return OccupancyConfig(**kwargs)


class OccupancyEngine:
    """Combina detecciones seguidas, geometría (Fase 3) y visibilidad (Fase 4).

    No importa YOLO, OpenCV ni Ultralytics: consume únicamente estructuras
    tipadas ya producidas por las fases anteriores.
    """

    def __init__(
        self,
        config: OccupancyConfig,
        geometries: Sequence[CameraGeometryConfig],
        phase4_evaluations: Mapping[tuple[str, str], CameraSpaceEvaluation],
        mappings: Sequence[PhysicalSpaceMapping] | None = None,
    ) -> None:
        self.config = config
        self._phase4_evals = dict(phase4_evaluations)
        self._motion_tracker = TrackMotionTracker(config)
        self._stabilizer = TemporalStabilizer(config)

        # Mapeo explícito: nunca fusionar espacios por coincidencia de nombre.
        self._local_to_global: dict[tuple[str, str], str] = {}
        if mappings:
            for mapping in mappings:
                for ref in mapping.camera_refs:
                    self._local_to_global[(ref.camera_id, ref.local_space_id)] = mapping.global_space_id

        # Pre-indexación de geometrías y mappers por cámara.
        self._geometries: dict[str, CameraGeometryConfig] = {}
        self._mappers: dict[str, CoordinateMapper] = {}
        self._space_px_polys: dict[str, dict[str, Polygon]] = {}
        self._lane_plane_polys: dict[str, list[Polygon]] = {}
        self._global_to_locals: dict[str, list[tuple[str, str]]] = {}

        for geom in geometries:
            cam_id = geom.camera_id
            if geom.calibration is None or not geom.calibration.is_valid:
                raise OccupancyError(
                    f"[{cam_id}] OccupancyEngine requiere una calibración válida en CameraGeometryConfig."
                )
            mapper = CoordinateMapper(geom.calibration)
            self._geometries[cam_id] = geom
            self._mappers[cam_id] = mapper
            self._space_px_polys[cam_id] = {
                sp.space_id: Polygon(sp.to_pixel_polygon(geom.reference_resolution))
                for sp in geom.spaces
            }
            self._lane_plane_polys[cam_id] = [
                Polygon(zone.to_plane_polygon(mapper))
                for zone in geom.zones
                if zone.zone_type == ZoneType.DRIVING_LANE
            ]
            for sp in geom.spaces:
                gid = self._local_to_global.get((cam_id, sp.space_id), f"{cam_id}:{sp.space_id}")
                self._global_to_locals.setdefault(gid, []).append((cam_id, sp.space_id))

        self._last_cam_obs: dict[tuple[str, str], CameraSpaceObservation] = {}
        self._current_states: dict[str, ParkingSpaceState] = {}
        self._transition_history: list[StateTransitionEvent] = []

    def process_timestep(
        self,
        camera_inputs: Mapping[str, CameraFrameInput],
        timestamp: float,
        frame_id: int = 0,
    ) -> dict[str, ParkingSpaceState]:
        """Procesa observaciones de una o varias cámaras en un instante temporal."""
        # 1. Evaluar cada cámara recibida.
        for cam_id, frame_input in camera_inputs.items():
            if cam_id not in self._geometries:
                continue
            geom = self._geometries[cam_id]
            prior_local = {
                sp.space_id: self._current_states[
                    self._local_to_global.get((cam_id, sp.space_id), f"{cam_id}:{sp.space_id}")
                ].status
                for sp in geom.spaces
                if self._local_to_global.get((cam_id, sp.space_id), f"{cam_id}:{sp.space_id}")
                in self._current_states
            }
            obs_map = evaluate_camera_frame_observations(
                frame_input=frame_input,
                spaces=geom.spaces,
                space_px_polys=self._space_px_polys[cam_id],
                driving_lane_plane_polys=self._lane_plane_polys[cam_id],
                mapper=self._mappers[cam_id],
                phase4_evals=self._phase4_evals,
                motion_tracker=self._motion_tracker,
                local_to_global=self._local_to_global,
                config=self.config,
                prior_confirmed_statuses=prior_local,
            )
            for local_id, obs in obs_map.items():
                self._last_cam_obs[(cam_id, local_id)] = obs

        # 2. Fusionar y estabilizar temporalmente cada espacio físico.
        for gid, local_refs in self._global_to_locals.items():
            obs_list = [
                self._last_cam_obs[ref]
                for ref in local_refs
                if ref in self._last_cam_obs
            ]
            # Para espacios monocámara sin mapeo compartido, si la cámara entregó
            # fotograma en este ciclo, evaluarla contra su propio timestamp para evitar
            # falsos descartes por deriva de reloj con otra cámara independiente.
            # Si la cámara NO entregó fotograma en este ciclo, usar el timestamp global
            # para detectar desconexión/ausencia temporal y transicionar a UNKNOWN.
            eval_ts = timestamp
            if len(local_refs) == 1:
                only_cam_id, _ = local_refs[0]
                if only_cam_id in camera_inputs:
                    eval_ts = float(camera_inputs[only_cam_id].timestamp)

            fused = fuse_camera_observations(
                global_space_id=gid,
                observations=obs_list,
                timestamp=eval_ts,
                frame_id=frame_id,
                config=self.config,
            )
            max_eff_vis = max(
                (o.instant_effective_visible_ratio for o in obs_list),
                default=0.0,
            )
            discarded = tuple(
                dict.fromkeys(
                    [r for o in obs_list for r in o.discarded_reasons]
                    + [f"{cid}: {why}" for cid, why in fused.discarded_cameras]
                )
            )
            state, transition = self._stabilizer.update_space(
                fused=fused,
                local_space_ids=tuple(local_refs),
                instant_effective_visibility=max_eff_vis,
                discarded_observations=discarded,
            )
            self._current_states[gid] = state
            if transition is not None:
                self._transition_history.append(transition)

        return dict(self._current_states)

    def get_current_states(self) -> dict[str, ParkingSpaceState]:
        """Retorna una copia del estado actual de todos los espacios."""
        return dict(self._current_states)

    def get_transition_history(self) -> tuple[StateTransitionEvent, ...]:
        """Retorna el historial cronológico de cambios de estado confirmados."""
        return tuple(self._transition_history)

    def get_last_camera_observations(self) -> dict[tuple[str, str], CameraSpaceObservation]:
        """Retorna la última observación generada por cada par ``(camera_id, local_space_id)``."""
        return dict(self._last_cam_obs)
