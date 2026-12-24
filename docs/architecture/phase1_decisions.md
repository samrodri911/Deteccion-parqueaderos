# Decisiones Arquitectónicas — Fase 1 (Captura y Procesamiento con OpenCV)

Este documento registra las decisiones técnicas relevantes adoptadas durante la Fase 1, siguiendo las directrices de `AGENTS.md` §14.8.

---

## 1. Contratos de datos con `dataclasses` sin acoplamiento a OpenCV

- **Problema:** Los módulos futuros (Fase 2: YOLO y ByteTrack) necesitan consumir fotogramas con metadatos claros sin depender de `cv2.VideoCapture`, rutas locales ni lógica de reconexión.
- **Decisión:** Definir `CameraConfig`, `VideoMetadata`, `FrameTiming`, `RawFrame` y `ProcessedFrame` como `@dataclass` en `app/common/models/` sin importar `cv2`.
- **Alternativas consideradas:** Pydantic (descartado para el hot-path por sobrecarga innecesaria en cada fotograma con `np.ndarray`) y diccionarios sin tipar (descartados por menor claridad y mantenibilidad).
- **Limitaciones:** La validación se hace explícitamente en `__post_init__` y en el cargador de configuración.
- **Impacto en otras fases:** La Fase 2 puede consumir `ProcessedFrame` directamente, independientemente del origen (`video_file`, `webcam`, `rtsp`).

---

## 2. Propiedad y mutabilidad de arrays NumPy en `ProcessedFrame`

- **Problema:** En OpenCV, muchas funciones devuelven la misma referencia del array cuando la operación es identidad (por ejemplo, `resize` al mismo tamaño o conversión `BGR -> BGR`). Una mutación posterior sobre `processed_image` (p. ej. dibujar cajas en Fase 2) podría corromper `original_image`.
- **Decisión:** `ImageProcessor.process()` ejecuta transformaciones encadenadas y solo realiza `image.copy()` al final si `result is image`.
- **Resultado:** Cero copias redundantes cuando al menos una transformación ya creó un nuevo buffer, y garantía estricta de que modificar `processed_image` nunca altera `original_image`.

---

## 3. Separación entre `frame_step` y `target_fps`

- **Problema:** Mezclar muestreo por índice y limitación temporal en un único parámetro produce resultados confusos y dependientes de la velocidad del hardware.
- **Decisión:**
  - `frame_step` (muestreo por índice): emite 1 de cada `N` fotogramas (`0, N, 2N, ...`), omitiendo `N - 1` fotogramas con `source.skip_frame()`. Determinista en archivos de video.
  - `target_fps` (límite de frecuencia temporal): garantiza un intervalo mínimo de `1.0 / target_fps` segundos usando `time.monotonic()`.
    - `pace_sleep=False` (por defecto): descarta fotogramas que lleguen antes del intervalo mínimo (evita latencia acumulada en cámaras en vivo).
    - `pace_sleep=True`: espera el tiempo restante con `time.sleep()` (útil para reproducir videos locales a cadencia controlada).
  - Cuando ambos están activos, primero se aplica `frame_step` y después `target_fps`, registrándolo en el log.

---

## 4. Evaluación experimental de `cap.grab()` frente a `cap.read()`

- **Problema:** No asumir que `cap.grab()` siempre es más rápido al omitir fotogramas con `frame_step`.
- **Decisión:** Hacer el mecanismo configurable mediante `CameraConfig.use_grab_skip` (por defecto `True`) y medir sobre videos reales del proyecto (`frame_step=5`, Python 3.11.9, `opencv-python==5.1.0.95`, Windows):

| Video | Resolución | Frames (emitidos / omitidos) | `cap.read()` (`use_grab_skip=False`) | `cap.grab()` (`use_grab_skip=True`) | Mejora tiempo total |
|---|---:|---:|---:|---:|---:|
| `parking_006.mp4` | 1214x640 | 243 / 971 | 1.184 s (212.1 FPS ef.) | 0.462 s (573.5 FPS ef.) | **2.56x** (-61%) |
| `parking_005.avi` | 1920x1080 | 300 / 1200 | 3.510 s (86.6 FPS ef.) | 2.325 s (131.0 FPS ef.) | **1.51x** (-34%) |

- **Observación:** El tiempo individual `mean_cap_ms` del fotograma emitido aumenta ligeramente con `grab()` (`0.92 -> 1.32 ms` en MP4 y `2.22 -> 3.41 ms` en AVI) porque el backend difiere parte del trabajo hasta `read()`. Aun así, el tiempo total de recorrido cae significativamente, justificando `use_grab_skip=True` como valor por defecto configurable.
- **Limitaciones:** Los resultados pueden variar con codecs inter-frame largos (p. ej. GOP grandes en RTSP/H.265) o backends distintos.

---

## 5. Reconexión RTSP básica y sanitización de credenciales

- **Problema:** Las cámaras IP pueden desconectarse temporalmente y las URLs RTSP suelen incluir credenciales que no deben filtrarse en logs.
- **Decisión:**
  - En `VIDEO_FILE`, un fallo de `read()` indica `EOF` limpio (`return None`).
  - En `RTSP`/`WEBCAM`, se ejecuta una reconexión secuencial básica controlada por `max_reconnect_attempts` y `reconnect_delay_seconds`. Si se agotan los intentos, se marca `CameraStatus.ERROR` y se lanza `CameraDisconnectedError`.
  - `sanitize_source()` enmascara `usuario:contraseña` antes de escribir URLs en logs (`rtsp://***:***@host/...`).

---

## 6. Separación entre configuración YAML y secretos `.env`

- **Decisión:** Los parámetros operativos (fuentes no sensibles, `frame_step`, `target_fps`, preprocesamiento) residen en YAML (`data/configurations/`). Las credenciales y URLs RTSP sensibles residen en `.env` (ignorado en `.gitignore`) y se referencian mediante `${NOMBRE_VARIABLE}`.

---

## 7. `CameraManager` sencillo sin concurrencia prematura

- **Decisión:** `CameraManager` administra múltiples fuentes de forma secuencial e independiente, aislando errores de apertura o lectura por cámara (`open_all()`, `read_all()`, `close_all()`).
- **Limitaciones:** No utiliza hilos ni procesos todavía. Cuando se conecten múltiples cámaras RTSP reales en fases posteriores y se midan latencias bloqueantes, se evaluará captura con hilos y colas acotadas (`AGENTS.md` §7.3).
