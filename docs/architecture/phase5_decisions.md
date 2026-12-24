# Decisiones Arquitectónicas — Fase 5 (Motor Inteligente de Ocupación)

Este documento registra la arquitectura, algoritmo, parámetros iniciales, resultados reales y limitaciones de la Fase 5, cumpliendo `AGENTS.md` §14.8.

---

## 1. Arquitectura y desacoplamiento

El motor vive en `app/occupancy/` y **no importa OpenCV, PyTorch ni Ultralytics**:
- `occupancy_models.py`: `OccupancyError`, `OccupancyStatus` (`FREE`, `OCCUPIED`, `UNKNOWN`), `VehicleMatchRole`, `OccupancyConfig`, `TrackKinematicSnapshot`, `VehicleSpaceEvidence`, `CameraFrameInput`, `CameraSpaceObservation`, `FusedSpaceObservation`, `StateTransitionEvent`, `ParkingSpaceState`.
- `occupancy_rules.py`: `TrackMotionTracker` (trayectorias cortas por `(camera_id, track_id)`), asociación geométrica con desambiguación de espacio anfitrión, visibilidad instantánea, ponderación asimétrica con Fase 4 y fusión multicámara normalizada.
- `temporal_stabilizer.py`: máquina de estados por espacio con EMA dependiente del tiempo, histéresis por **frames y segundos**, retención acotada ante evidencia insuficiente y decaimiento seguro a `UNKNOWN`.
- `occupancy_engine.py`: `OccupancyEngine` (pre-indexación de polígonos, zonas y evaluaciones de Fase 4) y `load_occupancy_config()`.
- `app/visualization/occupancy_viewer.py`: overlays `[F]`/`[O]`/`[?]`, mapa esquemático del suelo y línea de tiempo temporal (cumple `AGENTS.md` §12.3).

Las **Fases 1, 2, 3 y 4** permanecieron completamente intactas durante esta fase.

---

## 2. Flujo de decisión

```text
TrackedVehicle (Fase 2) + CameraGeometryConfig (Fase 3)
   └─ CoordinateMapper.project_vehicles()  →  VehicleProjectionBatch
   └─ TrackMotionTracker                   →  desplazamiento / velocidad en el plano
   └─ evaluate_camera_frame_observations() →  rol geométrico + visibilidad instantánea + evidencia asimétrica con Fase 4
   └─ fuse_camera_observations()           →  consenso normalizado + contradicciones
   └─ TemporalStabilizer.update_space()    →  ParkingSpaceState (FREE | OCCUPIED | UNKNOWN)
```

---

## 3. Decisiones clave implementadas

1. **Circulación en carril como señal, no regla absoluta:** `PASSING_IN_LANE` requiere evidencia cinemática (`is_moving` basado en desplazamiento/velocidad en `motion_window_seconds`). Si un vehículo cae en `DRIVING_LANE` pero aún no tiene historia suficiente (`age < min_motion_eval_seconds`), se clasifica como `AMBIGUOUS_OVERLAP`.
2. **Desambiguación de espacio anfitrión:** cuando un vehículo intersecta varios espacios, se asigna `PARKED_CANDIDATE` a un único espacio únicamente si supera al segundo por `host_dominance_margin` (por defecto `0.15`); en los vecinos pasa a `EXTERNAL_OCCLUDER`. Si el margen es insuficiente, ambos quedan `BOUNDARY_STRADDLING` sin duplicar ocupaciones.
3. **Evidencia positiva y negativa asimétrica:** una detección geométricamente consistente aporta evidencia positiva incluso con calidad de cámara moderada (ponderada por `0.45 + 0.55 * max(0.25, score)`). En cambio, declarar `FREE` exige simultáneamente calidad suficiente (`>= min_free_camera_score`), visibilidad efectiva instantánea (`>= min_effective_visibility_for_free`) y ausencia de solapamientos ambiguos.
4. **Visibilidad estática vs instantánea:** `instant_effective_visible_ratio = max(0, static_visible_ratio - dynamic_occluded_ratio)`, descontando dinámicamente la unión Shapely de las intersecciones en píxeles de vehículos `PASSING_IN_LANE`, `EXTERNAL_OCCLUDER` y `UnprojectableVehicle`.
5. **Fusión multicámara normalizada:** promedio ponderado acotado en `[0, 1]` (nunca suma aditiva), exigiendo `PhysicalSpaceMapping` explícito y sincronización `|Δt| <= max_sync_time_delta_seconds`. Ante contradicción entre dos cámaras fiables (`OCCUPIED` vs `FREE`), se registra `has_contradiction=True` con sus detalles y el estado pasa a `UNKNOWN` si ninguna domina por `contradiction_dominance_margin`.
6. **Estabilización temporal (frames + segundos):** combina `min_frames_to_*` y `min_seconds_to_*`, soporta FPS variables y timestamps irregulares, impide iniciar ocupaciones con solo tracks `LOST`, descarta `REMOVED`, ignora timestamps regresivos o no finitos y jamás permite que observaciones `UNKNOWN` acumulen evidencia `FREE`.

---

## 4. Parámetros iniciales configurables (`data/configurations/occupancy_engine.example.yaml`)

Todos los parámetros son hipótesis iniciales de partida configurables sin modificar código:
- Detección/tracks: `min_detection_confidence=0.30`, `lost_track_weight_factor=0.50`, `max_lost_track_grace_seconds=1.0`.
- Pesos de asociación: `contact=0.50`, `point_inside=0.25`, `bbox_overlap=0.15`, `confidence=0.10`.
- Geometría: `primary_contact_threshold=0.45`, `boundary_contact_threshold=0.20`, `min_parked_association_score=0.48`, `host_dominance_margin=0.15`.
- Cinemática: `motion_window_seconds=1.5`, `min_motion_eval_seconds=0.35`, `min_moving_displacement_plane=35.0`, `min_moving_speed_plane_per_sec=40.0`, `max_stationary_displacement_plane=18.0`.
- Fase 4 asimétrico: `min_free_camera_score=0.55`, `min_effective_visibility_for_free=0.60`, `max_ambiguous_overlap_for_free=0.20`.
- Temporal: `ema_tau_seconds=1.0`, `occupy_enter_threshold=0.52`, `occupy_keep_threshold=0.38`, `free_enter_threshold=0.58`, `min_frames_to_occupy=3` (`0.6 s`), `min_frames_to_free=4` (`1.2 s`), `max_hold_without_evidence_seconds=5.0`.

---

## 5. Resultados reales (`outputs/phase5_audit/`, sin ground truth)

Ejecutado con `frame_step=5` (~5–6 FPS efectivos) sobre los videos completos:

- **`parking_005.avi` (25 espacios, 300 pasos, 50.0 s, `15.40 ms/step` motor):**
  - Final: **`FREE=20`**, **`OCCUPIED=3`** (`C02 #3`, `C06 #2`, `D02 #1`), **`UNKNOWN=2`** (`B03`, `B07` ocluidos tras `#3` y `#2`).
  - `B08` permaneció `UNKNOWN` mientras el auto parcial del borde derecho (`#4 DESC`) interfirió, y pasó a `FREE` al desaparecer en `t ≈ 38 s`.
  - Transiciones confirmadas: `23`.
- **`parking_006.mp4` (11 espacios, 243 pasos, 48.7 s, `20.22 ms/step` motor):**
  - Estado inicial (`t = 4.0 s`): `OCCUPIED=5` (`R02..R05`, `R08`), `FREE=5` (`L01..L03`, `R01`, `R07`), `UNKNOWN=1` (`R06*` ocluido tras `#5`).
  - Tráfico en `LANE_CENTER`: `71` frames con vehículos clasificados como `PASSING_IN_LANE` (`CARRIL`, p. ej. `#8` en `t = 7.0 s`) sin generar ocupaciones falsas en `L03` ni `R01`.
  - Estado final (`t = 48.5 s`): **`FREE=2`** (`L01`, `R07`), **`OCCUPIED=7`** (`R01 #12`, `R02 #4`, `R03 #1`, `R04 #2`, `R05 #5`, `R08 #3`, `L03 #15`), **`UNKNOWN=2`** (`L02` ocluido parcialmente por `#15`, `R06*`).
  - Transiciones confirmadas: `13`.

No se reportan Precision, Recall ni F1 por ausencia de ground truth anotado; se entrega `outputs/phase5_audit/manual_review_sample_template.json` para revisión humana.

---

## 6. Limitaciones conocidas

- `confidence` representa **solidez de la evidencia disponible**, no una probabilidad calibrada estadísticamente.
- La validación multicámara con cámaras compartiendo el mismo espacio físico sigue siendo determinista/sintética (`tests/unit/test_occupancy_rules.py`) hasta calibrar cámaras MEVA en Fase 3.
- Las oclusiones severas desde el frame 0 (`B03`, `B07` en `parking_005`; `R06*` en `parking_006`; `L02` tras estacionar `#15`) se mantienen honestamente en `UNKNOWN` ante falta de evidencia visual.
