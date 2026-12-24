# Decisiones Arquitectónicas — Fase 2 (Detección YOLO y Seguimiento ByteTrack)

Este documento registra las decisiones técnicas, mediciones reales y limitaciones de la Fase 2, cumpliendo `AGENTS.md` §14.8.

---

## 1. Selección del modelo YOLO (comparativa real controlada)

Se evaluaron **`yolo11s.pt`**, **`yolo26n.pt`** y **`yolo26s.pt`** bajo **idénticas condiciones** (`imgsz=640`, `conf=0.25`, `iou=0.45`, `frame_step=2`, 120 frames tras 1 de warmup en GPU; 40 frames en CPU). Los pesos se encuentran en `models/` y fueron descargados desde Ultralytics `v8.4.0`.

> **Hallazgo técnico sobre NMS:** en los pesos `v8.4.0` instalados con `ultralytics==8.4.251`, los tres modelos reportan `model.end2end = False` y `head.end2end = False`, y el parámetro `iou` modifica efectivamente las detecciones (en `parking_006.mp4` frame 0: `yolo26n` pasa de 6 dets con `iou=0.1` a 18 con `iou=0.9`; `yolo26s` pasa de 6 a 12). Por ello, `YOLODetector` **solo** omite `iou` cuando `getattr(model.model, "end2end", False)` es `True`.

### Resultados en GPU (`NVIDIA GeForce RTX 3060`, 12 GB VRAM, `torch==2.14.1+cu126`)

| Modelo | Video | Resolución | Inf FPS | Trk FPS | Total FPS | Dets/f | IDs únicos | Dur. media (f) | Cortos (<3) | VRAM pico |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`yolo11s.pt`** | `parking_006.mp4` | 1214×640 | **60.3** | 1187.2 | **52.8** | 9.12 | 8 | 94.9 | **0** | 92.1 MB |
| **`yolo11s.pt`** | `parking_005.avi` | 1920×1080 | 48.1 | 1870.8 | 38.4 | 4.00 | **3** | **120.0** | **0** | 94.1 MB |
| **`yolo11s.pt`** | `parking_003.avi` | 1920×1080 | **54.9** | 1673.8 | **45.4** | 5.00 | **4** | **120.0** | **0** | 94.9 MB |
| **`yolo11s.pt`** | `parking_011.avi` | 1280×720 | **55.1** | 2082.6 | **49.4** | 2.95 | 6 | 32.5 | **0** | 94.0 MB |
| `yolo26n.pt` | `parking_006.mp4` | 1214×640 | 49.7 | 1404.3 | 45.2 | 8.47 | 7 | 91.6 | 0 | **64.4 MB** |
| `yolo26n.pt` | `parking_005.avi` | 1920×1080 | 42.6 | 1858.8 | 35.0 | 4.00 | 3 | 120.0 | 0 | 72.4 MB |
| `yolo26n.pt` | `parking_003.avi` | 1920×1080 | 44.6 | 1888.7 | 38.2 | 4.00 | 4 | 90.8 | 0 | 76.5 MB |
| `yolo26n.pt` | `parking_011.avi` | 1280×720 | 59.9 | 2302.2 | 53.8 | 2.56 | 5 | 39.6 | 0 | 55.3 MB |
| `yolo26s.pt` | `parking_006.mp4` | 1214×640 | 53.9 | 1324.2 | 48.5 | 8.35 | 7 | 108.1 | 0 | 100.6 MB |
| `yolo26s.pt` | `parking_005.avi` | 1920×1080 | 53.3 | 1816.4 | 41.9 | 4.00 | 4 | 105.5 | 0 | 138.8 MB |
| `yolo26s.pt` | `parking_003.avi` | 1920×1080 | 36.8 | 1714.2 | 32.2 | 5.00 | 4 | 120.0 | 0 | 174.3 MB |
| `yolo26s.pt` | `parking_011.avi` | 1280×720 | 47.0 | 1946.2 | 42.9 | 3.68 | 9 | 28.3 | 1 | 94.0 MB |

### Resultados en CPU (`parking_006.mp4`, 40 frames)

| Modelo | Inf FPS | Trk FPS | Total FPS | Dets/f |
|---|---:|---:|---:|---:|
| `yolo11s.pt` | 20.5 | 1030.5 | 19.5 | 9.22 |
| **`yolo26n.pt`** | **36.4** | 1287.2 | **33.7** | 8.12 |
| `yolo26s.pt` | 19.9 | 1092.9 | 19.0 | 8.40 |

### Decisión final de modelo
- **Modelo por defecto:** **`yolo11s.pt`**. Fue el más rápido en GPU en 3 de 4 videos, mantuvo consumo de VRAM estable (~92–95 MB) y logró **0 trayectorias cortas (`<3` frames)** en los 4 videos, con duraciones máximas de 120/120 frames en `parking_005.avi` y `parking_003.avi`.
- **Alternativa recomendada para entornos solo-CPU:** **`yolo26n.pt`** (36.4 inf FPS / 33.7 total FPS, +78% más rápido que `yolo11s.pt` en CPU), seleccionable por configuración YAML sin modificar código.
- Reporte completo en JSON: `outputs/phase2_eval/phase2_benchmark.json` (generado por `scripts/evaluate_phase2.py`).

---

## 2. Integración desacoplada de ByteTrack y capa adaptadora

Inspeccionando el código fuente real de `ultralytics==8.4.251`:
- `BYTETracker.__init__(self, args)` **no** recibe `frame_rate` y asigna `self.max_frames_lost = args.track_buffer`.
- `BYTETracker.update(results, img=None)` espera un objeto respaldado por NumPy con atributos `xywh`, `conf`, `cls`, `len()` e indexado booleano.
- Retorna un `np.ndarray` de forma `(N, 8)`: `[x1, y1, x2, y2, track_id, score, cls, idx]`.
- El solver de asignación lineal requiere `lap>=0.5.12` (instalado explícitamente como `lap==0.5.14` en `.venv` para evitar autoinstalaciones en runtime).

**Solución:** `_DetectionBatchAdapter` y `_to_bytetrack_input()` dentro de `app/tracking/bytetrack_tracker.py` traducen nuestros `VehicleDetection` al formato exacto esperado y convierten las salidas a `TrackedVehicle`. Ningún objeto `BYTETracker` ni `STrack` sale de ese módulo.

---

## 3. Sincronización temporal sin doble escalado

- `track_buffer` se define en frames equivalentes a 30 FPS (`30` ≈ 1.0 s).
- La frecuencia efectiva de actualización es:
  `effective_frame_rate = source_fps / (frame_step * inference_interval)`
- `ByteTrackTracker` calcula **una sola vez**:
  `effective_max_frames_lost = max(1, round((track_buffer / 30.0) * frame_rate))`
  y lo pasa como `args.track_buffer` a `BYTETracker`.
- En fotogramas omitidos por `frame_step` o `inference_interval` **no** se llama a `tracker.update([])`.
- Validado con pruebas reales de oclusión de 0.6 s bajo `frame_step=1`, `3` y `6`.

---

## 4. Aislamiento por cámara / sesión

Aunque `ultralytics==8.4.251` ya usa iteradores de ID por instancia (`self._ids.__next__`), `ByteTrackTracker` mantiene además su propio diccionario privado `_internal_to_session_id` y contador `_next_session_id = 1` **sin tocar** `BaseTrack._count` ni `BaseTrack.reset_id()`. Cada cámara/sesión posee IDs únicos y deterministas (`1, 2, 3, ...`) completamente independientes.

---

## 5. Estados de seguimiento reales

Mapeados directamente de `ultralytics.trackers.basetrack.TrackState`:
- `ACTIVE` ← `TrackState.Tracked` (devuelto por `update()`).
- `LOST` ← `TrackState.Lost` (`get_lost_tracks()`, leído de `tracker.lost_stracks`).
- `REMOVED` ← `TrackState.Removed` (`get_removed_tracks()`, leído de `tracker.removed_stracks_frame`).

---

## 6. Licenciamiento (AGPL-3.0)

- `ultralytics==8.4.251` y los pesos oficiales (`yolo11s.pt`, `yolo26n.pt`, `yolo26s.pt`) se distribuyen bajo **licencia dual AGPL-3.0 / comercial**.
- **Implicaciones:** AGPL-3.0 exige publicar bajo la misma licencia el código fuente de cualquier obra derivada o servicio expuesto en red (incluyendo backend API/web en fases futuras). **No** se asume exención automática por uso interno o experimental.
- **Mitigación arquitectónica:** `BaseDetector` desacopla el resto del sistema de Ultralytics; ante una comercialización cerrada, es posible adquirir una licencia comercial de Ultralytics o sustituir `YOLODetector` por un modelo con licencia permisiva (MIT/Apache-2.0).

---

## 7. Limitaciones y ausencia de ground truth

- Los 11 videos reales de `videos parking/videos parking/` **no incluyen anotaciones ground truth** (cajas COCO ni archivos MOT). Por lo tanto, no se reportan `Precision`, `Recall`, `mAP`, `MOTA` ni `IDF1` sobre esos videos.
- `app/evaluation/metrics.py` implementa y prueba unitariamente `compute_iou` y `evaluate_frame_detections` para cuando se incorporen anotaciones de referencia.
- Para evaluación manual reproducible: ejecutar `app.main --config data\configurations\phase2.example.yaml --track`, revisar visualmente falsos positivos, vehículos omitidos, cambios de `track_id` y oclusiones usando la pausa (`Space`/`p`).
- Clases con baja frecuencia o confusión ocasional en el video real (p. ej. `parking_011.avi` mostró detecciones esporádicas `bus: 1`, `motorcycle: 2` en `yolo11s` y `motorcycle: 15` en `yolo26s` que requieren verificación visual manual).
