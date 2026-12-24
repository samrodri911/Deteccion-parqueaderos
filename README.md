# Sistema Inteligente de Detección de Espacios en Parqueaderos

Plataforma modular de visión artificial para monitoreo de parqueaderos reales con cámaras convencionales.

> **Estado actual:** **Fases 1, 2 y 3 completadas** (captura OpenCV + detección YOLO / seguimiento ByteTrack + calibración, perspectiva y geometría de espacios con Shapely).  
> La evaluación multicámara de visibilidad, clasificación de ocupación (`FREE`/`OCCUPIED`/`UNKNOWN`), API y frontend corresponden a fases posteriores. Consulta [AGENTS.md](AGENTS.md) para el plan general y las reglas arquitectónicas.
>
> **Nota de licencia:** `ultralytics` y los pesos oficiales YOLO11/YOLO26 usan licencia dual **AGPL-3.0 / comercial** (ver [phase2_decisions.md](docs/architecture/phase2_decisions.md)).

---

## Requisitos e instalación

1. Crear el entorno virtual en la raíz del proyecto (PowerShell):

   ```powershell
   python -m venv .venv
   ```

2. Instalar dependencias dentro de `.venv`:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   ```

   *(Para producción sin `pytest`, usar `requirements.txt`.)*

3. (Opcional) Si utilizarás cámaras IP RTSP con credenciales, copia `.env.example` a `.env` y define las variables sensibles. Nunca subas `.env` al repositorio.

---

## Uso rápido (CLI de la Fase 1)

### Video local con visualización comparativa

```powershell
.\.venv\Scripts\python.exe -m app.main --source "videos parking\videos parking\parking_006.mp4" --width 640
```

Controles de la ventana `DebugViewer`:
- `Space` o `p`: pausar / reanudar.
- `m`: alternar modo (`side_by_side`, `original`, `processed`).
- `q` o `ESC`: salir limpiamente.

### Modo headless (sin ventana gráfica) con métricas

```powershell
.\.venv\Scripts\python.exe -m app.main --source "videos parking\videos parking\parking_006.mp4" --width 640 --color-space rgb --frame-step 5 --no-display --max-frames 50
```

### Usando archivo de configuración YAML (Fase 1)

```powershell
.\.venv\Scripts\python.exe -m app.main --config data\configurations\cameras.example.yaml --no-display --max-frames 50
```

### Detección y seguimiento con YOLO + ByteTrack (Fase 2)

```powershell
# Con ventana de visualización (controles: Space/p pausa, l etiquetas, q/ESC salir)
.\.venv\Scripts\python.exe -m app.main --config data\configurations\phase2.example.yaml

# Modo rápido por CLI sin ventana (GPU automática o --device cpu)
.\.venv\Scripts\python.exe -m app.main --source "videos parking\videos parking\parking_006.mp4" --track --frame-step 2 --no-display --max-frames 60

# Comparativa reproducible de modelos (GPU y CPU)
.\.venv\Scripts\python.exe scripts\evaluate_phase2.py
```

### Parámetros útiles del CLI

- `--frame-step N`: muestreo por índice (emite 1 de cada `N` fotogramas).
- `--target-fps F`: límite temporal de frecuencia de emisión.
- `--pace-sleep`: con `--target-fps`, espera con `sleep` en lugar de descartar fotogramas tempranos.
- `--no-grab-skip`: usa `cap.read()` en lugar de `cap.grab()` al omitir fotogramas por `--frame-step`.
- `--width`, `--height`, `--no-keep-aspect`: redimensionamiento.
- `--color-space {bgr,rgb,gray}`: espacio de color de `processed_image`.
- `--blur K`: filtro gaussiano opcional (entero impar >= 3).
- `--mode {side_by_side,original,processed}`: modo inicial de visualización.

### Calibración, polígonos y geometría (Fase 3)

```powershell
# Herramienta interactiva OpenCV para definir espacios y puntos de calibración
.\.venv\Scripts\python.exe scripts\annotate_parking.py --source "videos parking\videos parking\parking_006.mp4" --camera-id parking_006 --output outputs\parking_006_geometry.yaml

# Demostración reproducible sobre dos videos reales (parking_006.mp4 y parking_005.avi)
.\.venv\Scripts\python.exe scripts\demo_phase3.py
```

Controles de `PolygonAnnotator`:
- Clic izquierdo: añadir vértice (polígono) o punto del plano del suelo (calibración).
- Clic derecho / `u`: deshacer último punto.
- `c` / `Enter`: cerrar polígono (≥3 vértices).
- `d`: eliminar último polígono; `e`: activar/desactivar último polígono.
- `k`: alternar modo `POLIGONOS` ↔ `CALIBRACION`.
- `w`: previsualizar vista superior aproximada.
- `s`: validar y guardar en YAML; `q` / `ESC`: salir.

---

## Pruebas automatizadas

Las pruebas usan videos sintéticos pequeños generados en `tmp_path` y mocks (no requieren webcam ni cámaras IP):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Estructura actual del proyecto

```text
app/
├── main.py                      # CLI de prueba y visualización (Fase 1)
├── common/                      # Enums, excepciones y modelos sin dependencia de cv2
├── config/                      # Carga YAML/.env y logging con sanitización RTSP
├── camera/                      # CameraSource, FrameReader y CameraManager
├── processing/                  # Transformaciones OpenCV y FrameProcessor
└── visualization/               # DebugViewer desacoplado
data/configurations/
└── cameras.example.yaml         # Ejemplo de configuración general
docs/architecture/
└── phase1_decisions.md          # Decisiones técnicas y benchmark de cap.grab()
tests/
├── conftest.py                  # Fixtures de videos sintéticos
├── unit/                        # Pruebas unitarias
└── integration/                 # Prueba end-to-end del pipeline
```

---

## Contrato de salida para la Fase 3 (Calibración y geometría)

El tracker entrega objetos `TrackedVehicle` (`app/tracking/tracking_models.py`) independientes de OpenCV y Ultralytics:

- `track_id`, `camera_id`, `class_id`, `class_name`, `confidence`, `track_state` (`active` / `lost` / `removed`)
- `bbox` `(x1, y1, x2, y2)` en píxeles del fotograma original (con clamping válido)
- `center` `((x1 + x2) / 2, (y1 + y2) / 2)` y `bottom_center` `((x1 + x2) / 2, y2)`
- `width`, `height`, `frame_id`, `timestamp`, `frame_resolution` `(orig_width, orig_height)`
